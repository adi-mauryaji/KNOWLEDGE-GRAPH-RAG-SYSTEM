"""The HTTP seam for per-tenant quotas (ADR-043): the only place a 429 is decided.

This file is the mirror image of api/tenancy.py, and the two differ on purpose:

- tenancy fails CLOSED. A deployment that cannot verify a key answers 503, because serving
  one tenant's corpus under another tenant's credential is worse than serving nobody.
- quotas fail OPEN. A deployment that cannot count answers the request and logs the reason,
  because a counter outage must not become an availability outage. A quota is a fairness
  device; it is not what keeps tenants apart.

Only the two routes that spend real resources are counted - `/chat`, which makes an LLM call,
and `/upload`, which starts a pipeline. The reads are not counted, so a UI listing documents
can never exhaust the budget that protects answering.
"""
import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from api.tenancy import TenantId
from core.ports import UsageStore
from core.quota import Budget, budgets_for, retry_after, window_start
from utils.config import Settings, get_settings

logger = logging.getLogger(__name__)

CHAT = "chat"
UPLOAD = "upload"


def budgets(bucket: str, settings: Settings) -> list[Budget]:
    if bucket == CHAT:
        return budgets_for(CHAT, settings.QUOTA_CHAT_PER_MINUTE, settings.QUOTA_CHAT_PER_DAY)
    if bucket == UPLOAD:
        return budgets_for(UPLOAD, settings.QUOTA_UPLOAD_PER_MINUTE, settings.QUOTA_UPLOAD_PER_DAY)
    raise ValueError(f"unknown quota bucket {bucket!r}: {CHAT} | {UPLOAD}")


async def charge(request: Request, tenant_id: str, bucket: str) -> None:
    """Counts one `bucket` operation against `tenant_id`; raises 429 if it is over budget.

    A refused request has already consumed its slot in the narrower window. That is
    deliberate: it costs one atomic statement instead of a lock, and it means hammering a
    closed door does not reset anything. It also means a tenant refused by the DAILY budget
    spent a minute slot, which is reported as the day's `Retry-After` either way.
    """
    settings = get_settings()
    if not settings.QUOTA_ENABLED:
        return
    store: UsageStore | None = getattr(request.app.state, "usage", None)
    if store is None:
        logger.warning("quotas are enabled but no usage store is wired; serving uncounted")
        return

    now = datetime.now(timezone.utc)
    for budget in budgets(bucket, settings):
        try:
            count = await store.increment(tenant_id, budget.bucket, budget.window_seconds,
                                          window_start(now, budget.window_seconds))
        except Exception:
            # Fail open, and say so loudly enough to alert on.
            logger.exception("quota counter unavailable for tenant %s bucket %s; serving uncounted",
                             tenant_id, bucket)
            return
        if count > budget.limit:
            seconds = retry_after(now, budget.window_seconds)
            logger.info("quota exceeded: tenant=%s %s count=%d", tenant_id, budget.describe(), count)
            raise HTTPException(
                status_code=429,
                detail=f"quota exceeded: {budget.describe()}. Retry in {seconds}s.",
                headers={"Retry-After": str(seconds)},
            )


def charges(bucket: str):
    """A dependency that charges `bucket` to the request's tenant and returns the tenant.

    Returning the tenant is what keeps a route from depending on BOTH this and `TenantId`:
    a handler that took the quota dependency and then resolved the tenant separately could
    drift into charging one tenant and serving another.
    """
    async def dependency(request: Request, tenant_id: TenantId) -> str:
        await charge(request, tenant_id, bucket)
        return tenant_id
    return dependency


ChatQuota = Annotated[str, Depends(charges(CHAT))]
UploadQuota = Annotated[str, Depends(charges(UPLOAD))]


def prune_before(now: datetime, settings: Settings) -> datetime:
    return now.astimezone(timezone.utc) - timedelta(hours=settings.QUOTA_RETAIN_HOURS)
