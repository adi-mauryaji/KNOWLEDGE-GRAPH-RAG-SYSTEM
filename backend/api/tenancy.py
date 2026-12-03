"""Tenant of the current request (ADR-003: tenant_id on every record from day 1)."""
from typing import Annotated

from fastapi import Depends

from utils.config import get_settings


def get_tenant_id() -> str:
    """Every request belongs to the default tenant until auth arrives (ADR-003, Phase 3)."""
    return get_settings().DEFAULT_TENANT_ID


TenantId = Annotated[str, Depends(get_tenant_id)]
