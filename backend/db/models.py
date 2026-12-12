"""Postgres tables. Postgres is the system of record; Qdrant and Neo4j are
indexes derived from it (ADR-003). Every table carries tenant_id."""
import uuid
from datetime import datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, Integer, MetaData, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION = {
    "pk": "%(table_name)s_pkey",
    "fk": "%(table_name)s_%(column_0_name)s_fkey",
    "ck": "%(table_name)s_%(constraint_name)s_check",
    "uq": "%(table_name)s_%(column_0_name)s_key",
}


def is_app_object(name, type_, parent_names) -> bool:
    """Alembic autogenerate filter: Procrastinate's procrastinate_* objects belong to its own migrations"""
    return not (name or "").startswith("procrastinate_")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("status in ('processing', 'completed', 'failed')", name="status"),
        Index("documents_tenant_id_uploaded_at_idx", "tenant_id", "uploaded_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(Text)
    filename: Mapped[str] = mapped_column(Text)
    file_hash: Mapped[str] = mapped_column(Text, server_default="")
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    total_pages: Mapped[int] = mapped_column(Integer, server_default="0")
    total_chunks: Mapped[int] = mapped_column(Integer, server_default="0")
    entities_extracted: Mapped[int] = mapped_column(Integer, server_default="0")
    relationships_extracted: Mapped[int] = mapped_column(Integer, server_default="0")
    status: Mapped[str] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ChunkRow(Base):
    __tablename__ = "chunks"
    # leading document_id also serves the foreign key (cascade deletes, joins)
    __table_args__ = (Index("chunks_document_id_chunk_index_idx", "document_id", "chunk_index"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    tenant_id: Mapped[str] = mapped_column(Text)
    chunk_index: Mapped[int] = mapped_column(Integer)
    page_number: Mapped[int] = mapped_column(Integer, server_default="0")
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int | None] = mapped_column(Integer)


class IngestionStageRow(Base):
    __tablename__ = "ingestion_stages"
    __table_args__ = (
        CheckConstraint("stage in ('parse', 'chunk', 'embed', 'extract')", name="stage"),
        CheckConstraint("status in ('pending', 'running', 'done', 'failed', 'skipped')", name="status"),
    )

    # primary key (document_id, stage) also serves the foreign key
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    stage: Mapped[str] = mapped_column(Text, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ApiKeyRow(Base):
    """One API key, as a hash. The key itself is never stored (core/api_keys.py)."""
    __tablename__ = "api_keys"
    # The prefix is a lookup handle, not a secret, and NOT unique: two rows behind one
    # prefix (1 in 2**48) would just mean `tenant_for_key` compares the hash of each, so
    # there is nothing to guard against - and a unique index here would instead turn that
    # collision into a failed `create`. The hash is what must be unique.
    __table_args__ = (Index("api_keys_prefix_idx", "prefix"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(Text)
    prefix: Mapped[str] = mapped_column(Text)
    key_hash: Mapped[str] = mapped_column(Text, unique=True)
    label: Mapped[str] = mapped_column(Text, server_default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UsageCounterRow(Base):
    """One tenant's count of one operation in one fixed window (ADR-043).

    The primary key IS the identity of a window, which is what makes the increment a single
    atomic `INSERT ... ON CONFLICT DO UPDATE ... RETURNING` instead of a read and a write.
    No surrogate id: there is nothing else to reference it by, and a uuid here would let two
    rows describe the same window.
    """
    __tablename__ = "usage_counters"
    # Pruning scans by window_start, and every lookup is by the full key, so one index on
    # window_start is the whole access pattern beyond the primary key.
    __table_args__ = (Index("usage_counters_window_start_idx", "window_start"),)

    tenant_id: Mapped[str] = mapped_column(Text, primary_key=True)
    bucket: Mapped[str] = mapped_column(Text, primary_key=True)
    window_seconds: Mapped[int] = mapped_column(Integer, primary_key=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, server_default="0")
