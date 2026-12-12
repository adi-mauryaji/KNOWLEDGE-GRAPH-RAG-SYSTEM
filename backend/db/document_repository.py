"""Postgres adapter for the DocumentRepository port: one short transaction per call."""
import uuid

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.ports import INGESTION_STAGES
from db.models import ChunkRow, DocumentRow, IngestionStageRow
from models.document import Chunk, DocumentMetadata

_FIELDS = (
    "filename", "file_hash", "file_size_bytes", "total_pages", "total_chunks",
    "entities_extracted", "relationships_extracted", "status", "error_message", "processed_at",
)


def _to_meta(row: DocumentRow) -> DocumentMetadata:
    return DocumentMetadata(doc_id=str(row.id), uploaded_at=row.uploaded_at,
                            **{f: getattr(row, f) for f in _FIELDS})


class PostgresDocumentRepository:

    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    async def add(self, meta: DocumentMetadata, tenant_id: str) -> None:
        doc_id = uuid.UUID(meta.doc_id)
        async with self.sessions.begin() as session:
            session.add(DocumentRow(id=doc_id, tenant_id=tenant_id, uploaded_at=meta.uploaded_at,
                                    **{f: getattr(meta, f) for f in _FIELDS}))
            await session.flush()
            session.add_all([
                IngestionStageRow(document_id=doc_id, stage=stage, tenant_id=tenant_id, status="pending")
                for stage in INGESTION_STAGES
            ])

    async def get(self, doc_id: str, tenant_id: str) -> DocumentMetadata | None:
        async with self.sessions() as session:
            row = await session.scalar(select(DocumentRow).where(
                DocumentRow.id == uuid.UUID(doc_id), DocumentRow.tenant_id == tenant_id))
        return _to_meta(row) if row else None

    async def find_by_hash(self, file_hash: str, tenant_id: str) -> DocumentMetadata | None:
        """Oldest match first, so a tenant that somehow holds two copies is always pointed
        at the same one - a newest-first answer would move under a repeated upload."""
        if not file_hash:
            return None
        async with self.sessions() as session:
            row = await session.scalar(select(DocumentRow)
                                       .where(DocumentRow.tenant_id == tenant_id,
                                              DocumentRow.file_hash == file_hash)
                                       .order_by(DocumentRow.uploaded_at.asc())
                                       .limit(1))
        return _to_meta(row) if row else None

    async def list_for_tenant(self, tenant_id: str) -> list[DocumentMetadata]:
        async with self.sessions() as session:
            rows = await session.scalars(select(DocumentRow)
                                         .where(DocumentRow.tenant_id == tenant_id)
                                         .order_by(DocumentRow.uploaded_at.desc()))
            return [_to_meta(row) for row in rows]

    async def update(self, meta: DocumentMetadata, tenant_id: str) -> None:
        async with self.sessions.begin() as session:
            await session.execute(update(DocumentRow)
                                  .where(DocumentRow.id == uuid.UUID(meta.doc_id),
                                         DocumentRow.tenant_id == tenant_id)
                                  .values(**{f: getattr(meta, f) for f in _FIELDS}))

    async def delete(self, doc_id: str, tenant_id: str) -> bool:
        """Chunks and stages go with the document (ON DELETE CASCADE)"""
        async with self.sessions.begin() as session:
            deleted = await session.scalar(delete(DocumentRow)
                                           .where(DocumentRow.id == uuid.UUID(doc_id),
                                                  DocumentRow.tenant_id == tenant_id)
                                           .returning(DocumentRow.id))
        return deleted is not None

    async def replace_chunks(self, doc_id: str, chunks: list[Chunk], tenant_id: str) -> None:
        """One transaction: a re-run of the chunk stage never leaves old and new chunks side by side"""
        async with self.sessions.begin() as session:
            await session.execute(delete(ChunkRow).where(ChunkRow.document_id == uuid.UUID(doc_id),
                                                         ChunkRow.tenant_id == tenant_id))
            if not chunks:
                return
            await session.execute(insert(ChunkRow), [
                {"id": uuid.UUID(c.chunk_id), "document_id": uuid.UUID(c.doc_id), "tenant_id": tenant_id,
                 "chunk_index": c.chunk_index, "page_number": c.page_number, "text": c.text,
                 "token_count": c.token_count}
                for c in chunks
            ])

    async def list_chunks(self, doc_id: str, tenant_id: str) -> list[Chunk]:
        async with self.sessions() as session:
            rows = (await session.execute(
                select(ChunkRow, DocumentRow.filename)
                .join(DocumentRow, DocumentRow.id == ChunkRow.document_id)
                .where(ChunkRow.document_id == uuid.UUID(doc_id), ChunkRow.tenant_id == tenant_id)
                .order_by(ChunkRow.chunk_index)
            )).all()
        return [
            Chunk(chunk_id=str(row.id), doc_id=doc_id, text=row.text, page_number=row.page_number,
                  chunk_index=row.chunk_index, chunk_total=len(rows), filename=filename,
                  token_count=row.token_count)
            for row, filename in rows
        ]

    async def set_stage(self, doc_id: str, stage: str, status: str, error: str | None = None) -> None:
        values: dict = {"status": status, "error": error}
        if status == "running":
            values.update(started_at=func.now(), finished_at=None)
        elif status != "pending":
            values["finished_at"] = func.now()
        async with self.sessions.begin() as session:
            await session.execute(update(IngestionStageRow)
                                  .where(IngestionStageRow.document_id == uuid.UUID(doc_id),
                                         IngestionStageRow.stage == stage)
                                  .values(**values))

    async def get_stages(self, doc_id: str) -> dict[str, tuple[str, str | None]]:
        async with self.sessions() as session:
            rows = await session.execute(
                select(IngestionStageRow.stage, IngestionStageRow.status, IngestionStageRow.error)
                .where(IngestionStageRow.document_id == uuid.UUID(doc_id)))
            return {stage: (status, error) for stage, status, error in rows}
