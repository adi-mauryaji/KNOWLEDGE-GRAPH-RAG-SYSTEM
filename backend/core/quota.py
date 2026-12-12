"""Per-tenant request budgets: the window arithmetic, with no storage and no HTTP (ADR-003).

ADR-041 made a request's tenant its API key; this is what makes the key countable. The
asymmetry with auth is deliberate and runs through the whole file:

- Auth is a security boundary, so it fails CLOSED - a deployment that cannot check a key
  answers 503 rather than serving the default tenant (api/tenancy.py).
- A quota is a fairness device, not a boundary. It fails OPEN: if the counter store is
  unreachable the request is served and the failure is logged, because turning a counter
  outage into a full outage is the worse trade. A quota that fails closed would make the
  deployment less available than having no quota at all.

Fixed windows, not sliding. A fixed window admits a burst across the boundary - up to 2x
the limit in two adjacent seconds - and the alternative needs either a per-request sorted
set or a leaky bucket with a timestamp read, both of which are a second round trip on the
hot path. The burst is bounded and stated; the extra read would be paid by every request.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

MINUTE = 60
DAY = 86_400


@dataclass(frozen=True)
class Budget:
    """One ceiling: how many `bucket` operations a tenant may do per `window_seconds`."""
    bucket: str
    window_seconds: int
    limit: int

    @property
    def window_name(self) -> str:
        return {MINUTE: "minute", DAY: "day"}.get(self.window_seconds,
                                                  f"{self.window_seconds}s")

    def describe(self) -> str:
        return f"{self.limit} {self.bucket} requests a {self.window_name}"


def window_start(now: datetime, window_seconds: int) -> datetime:
    """The start of the fixed window `now` falls in, to the second and in UTC.

    Truncating from the epoch rather than from midnight means every process agrees on the
    boundary without sharing a clock origin, and a day window starts at 00:00:00 UTC.
    """
    now = now.astimezone(timezone.utc)
    epoch_seconds = int(now.timestamp())
    return datetime.fromtimestamp(epoch_seconds - epoch_seconds % window_seconds,
                                  tz=timezone.utc)


def retry_after(now: datetime, window_seconds: int) -> int:
    """Whole seconds until the window resets, never 0 - `Retry-After: 0` invites a hot loop."""
    ends = window_start(now, window_seconds) + timedelta(seconds=window_seconds)
    return max(1, int((ends - now.astimezone(timezone.utc)).total_seconds()))


def budgets_for(bucket: str, per_minute: int, per_day: int) -> list[Budget]:
    """The ceilings to check for one bucket, narrowest window first.

    Narrowest first so the `Retry-After` a client is told is the soonest moment it could
    succeed, and so a tenant over its daily budget is not told to come back in a minute.
    A limit of 0 or less means "not enforced" and is left out rather than refusing
    everything, so one budget can be switched off without switching off the other.
    """
    return [b for b in (Budget(bucket, MINUTE, per_minute), Budget(bucket, DAY, per_day))
            if b.limit > 0]
