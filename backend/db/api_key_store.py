"""Postgres adapter for the ApiKeyStore port: one short transaction per call."""
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.api_keys import ApiKeyInfo, matches, mint, prefix_of
from core.ids import uuid7
from db.models import ApiKeyRow


def _to_info(row: ApiKeyRow) -> ApiKeyInfo:
    return ApiKeyInfo(prefix=row.prefix, tenant_id=row.tenant_id, label=row.label,
                      created_at=row.created_at, revoked_at=row.revoked_at)


class PostgresApiKeyStore:

    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    async def tenant_for_key(self, key: str) -> str | None:
        """One indexed read per authenticated request, and no cache on purpose: a cache
        would keep a revoked key working until the process restarts, which is the one thing
        revocation exists to prevent. If the read ever shows up in a profile, the answer is
        a short TTL with the expiry stated in the ADR, not an unbounded dict."""
        prefix = prefix_of(key)
        if prefix is None:
            return None
        async with self.sessions() as session:
            rows = (await session.scalars(select(ApiKeyRow).where(
                ApiKeyRow.prefix == prefix, ApiKeyRow.revoked_at.is_(None)))).all()
        # normally one row; more than one only if two keys ever shared a prefix
        for row in rows:
            if matches(key, row.key_hash):
                return row.tenant_id
        return None

    async def create(self, tenant_id: str, label: str = "") -> str:
        minted = mint()
        async with self.sessions.begin() as session:
            session.add(ApiKeyRow(id=uuid7(), tenant_id=tenant_id, prefix=minted.prefix,
                                  key_hash=minted.key_hash, label=label))
        return minted.key

    async def revoke(self, prefix: str) -> bool:
        """False when the prefix is unknown OR already revoked: the caller asked for a state
        change and did not get one, and an operator revoking a key wants to know which."""
        async with self.sessions.begin() as session:
            result = await session.execute(
                update(ApiKeyRow)
                .where(ApiKeyRow.prefix == prefix, ApiKeyRow.revoked_at.is_(None))
                .values(revoked_at=func.now()))
        return result.rowcount > 0

    async def list_keys(self, tenant_id: str | None = None) -> list[ApiKeyInfo]:
        """Revoked keys included: an operator auditing access needs to see what was once
        issued, and the key is not in the row to leak."""
        query = select(ApiKeyRow).order_by(ApiKeyRow.created_at)
        if tenant_id is not None:
            query = query.where(ApiKeyRow.tenant_id == tenant_id)
        async with self.sessions() as session:
            rows = (await session.scalars(query)).all()
        return [_to_info(row) for row in rows]
