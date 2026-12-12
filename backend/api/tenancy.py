"""Tenant of the current request (ADR-003 item 1, ADR-041).

`tenant_id` has been threaded through every adapter, table, Qdrant payload and Neo4j node
since ADR-003, but until now this function handed the same tenant to everyone: the isolation
was real and the identity was not, so two clients of one deployment shared one corpus. The
tenant now comes from an API key, and this stays the only place that decides it - six route
handlers take `TenantId` and none of them knows how it was resolved.

Two rules, and the second is the reason this file is careful:

- No credential at all, with AUTH_REQUIRED false, is the default tenant. That is what keeps
  the single-user demo, the eval harness and the suite working, and what lets auth be turned
  on without a migration of anybody's documents.
- A credential that cannot be resolved is 401, whatever AUTH_REQUIRED says. Falling back to
  the default tenant for a key with a typo in it - or because the deployment was built
  without a key store - would serve one tenant's corpus under another tenant's credential,
  and it would do it silently.
"""
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from core.ports import ApiKeyStore
from utils.config import get_settings

# auto_error=False because HTTPBearer's own refusal is a 403 without a WWW-Authenticate
# header, and "I do not know who you are" is a 401 with one. Declaring the scheme is still
# worth it: /docs grows an Authorize button, and a client reads the scheme from the schema.
bearer = HTTPBearer(auto_error=False, description="An API key: kgr_<prefix>_<secret>")

CHALLENGE = {"WWW-Authenticate": "Bearer"}


async def get_tenant_id(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    settings = get_settings()
    key = credentials.credentials if credentials else None

    if key is None:
        # HTTPBearer returns None for Basic, for a bare token and for an empty one alike.
        # A claim to be someone that cannot be checked is not the same as no claim at all.
        if request.headers.get("authorization"):
            raise HTTPException(status_code=401, headers=CHALLENGE,
                                detail="unsupported credentials: Authorization: Bearer <api key>")
        if settings.AUTH_REQUIRED:
            raise HTTPException(status_code=401, detail="an API key is required",
                                headers=CHALLENGE)
        return settings.DEFAULT_TENANT_ID

    store: ApiKeyStore | None = getattr(request.app.state, "api_keys", None)
    if store is None:
        # Fail closed: a deployment that cannot check keys must not answer as if it had.
        raise HTTPException(status_code=503, detail="this deployment cannot verify API keys")

    tenant_id = await store.tenant_for_key(key)
    if tenant_id is None:
        raise HTTPException(status_code=401, detail="unknown or revoked API key",
                            headers=CHALLENGE)
    return tenant_id


TenantId = Annotated[str, Depends(get_tenant_id)]
