import asyncio
import datetime
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import UploadFile

from core.ports import DocumentRepository, Extractor, GraphWriter, Parser, VectorIndex
from ingestion.text_cleaner import TextCleaner
from ingestion.chunker import Chunker
from models.document import DocumentMetadata, Chunk
from models.chat import DocumentUploadResponse
from utils.logger import get_logger

logger = get_logger(__name__)


class IngestionService:
    """Orchestrates the PDF → Postgres + Qdrant + Neo4j ingestion pipeline"""

    def __init__(self, parser: Parser, chunker: Chunker, vector_index: VectorIndex,
                 extractor: Extractor, graph_writer: GraphWriter, repository: DocumentRepository,
                 upload_dir: str, skip_extraction: bool = False, cleaner: TextCleaner | None = None):
        self.parser = parser
        self.cleaner = cleaner or TextCleaner()
        self.chunker = chunker
        self.vector_index = vector_index
        self.extractor = extractor
        self.graph_writer = graph_writer
        self.repository = repository
        self.upload_dir = upload_dir
        self.skip_extraction = skip_extraction

    async def process_document(self, file: UploadFile, doc_id: str, tenant_id: str) -> DocumentUploadResponse:
        """Full pipeline: save → parse → clean → chunk → embed+store → extract → graph.
        Every stage's status is recorded in Postgres."""
        start = time.time()
        filename = file.filename or "document.pdf"

        # 1. Save uploaded file
        upload_dir = Path(self.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / f"{doc_id}_{filename}"

        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        logger.info(f"[{doc_id}] Saved file: {filename} ({len(content)} bytes)")

        meta = DocumentMetadata(
            doc_id=doc_id, filename=filename, file_hash="",
            file_size_bytes=len(content), total_pages=0, status="processing",
        )
        await self.repository.add(meta, tenant_id)

        try:
            # 2. Load PDF + clean
            async with self._stage(doc_id, "parse"):
                documents = self.parser.load(str(file_path), doc_id)
                meta.total_pages = len(documents)
                meta.file_hash = self.parser.compute_hash(str(file_path))
                for doc in documents:
                    doc.text = self.cleaner.clean(doc.text)

            # 3. Chunk; the chunks are kept in Postgres (system of record)
            async with self._stage(doc_id, "chunk"):
                nodes = self.chunker.chunk(documents)
                chunks = [
                    Chunk(
                        doc_id=doc_id, text=node.text,
                        page_number=int(node.metadata.get("page_label", 0) or 0),
                        chunk_index=node.metadata.get("chunk_index", i),
                        chunk_total=len(nodes), filename=filename,
                    )
                    for i, node in enumerate(nodes)
                ]
                meta.total_chunks = len(chunks)
                await self.repository.add_chunks(chunks, tenant_id)

            # 4. Embed + Store in Qdrant
            async with self._stage(doc_id, "embed"):
                self.vector_index.upsert_chunks([c.model_dump() for c in chunks])
            logger.info(f"[{doc_id}] Stored {len(chunks)} chunks in Qdrant")

            # 5. Entity extraction + Graph
            if self.skip_extraction:
                await self.repository.set_stage(doc_id, "extract", "skipped")
            else:
                async with self._stage(doc_id, "extract"):
                    total_entities, total_rels = await self._extract_and_build_graph(chunks, doc_id)
                meta.entities_extracted = total_entities
                meta.relationships_extracted = total_rels

            # 6. Mark complete
            meta.status = "completed"
            meta.processed_at = datetime.datetime.now(datetime.timezone.utc)
            await self.repository.update(meta, tenant_id)
            elapsed_ms = int((time.time() - start) * 1000)
            logger.info(f"[{doc_id}] Ingestion complete in {elapsed_ms}ms")

            return DocumentUploadResponse(
                doc_id=doc_id, filename=filename, status="completed",
                chunks_created=meta.total_chunks, entities_extracted=meta.entities_extracted,
                message=f"Processed {meta.total_pages} pages into {meta.total_chunks} chunks",
            )

        except Exception as e:
            meta.status = "failed"
            meta.error_message = str(e)
            await self.repository.update(meta, tenant_id)
            logger.error(f"[{doc_id}] Ingestion failed: {e}", exc_info=True)
            raise

    @asynccontextmanager
    async def _stage(self, doc_id: str, stage: str):
        """Record a stage as running, then done, or failed with its error"""
        await self.repository.set_stage(doc_id, stage, "running")
        try:
            yield
        except Exception as e:
            await self.repository.set_stage(doc_id, stage, "failed", str(e))
            raise
        await self.repository.set_stage(doc_id, stage, "done")

    async def _extract_and_build_graph(self, chunks: list[Chunk], doc_id: str) -> tuple[int, int]:
        """Extract entities from all chunks concurrently (max 5 at a time), write to Neo4j"""
        semaphore = asyncio.Semaphore(5)
        total_entities, total_rels = 0, 0

        async def extract_one(chunk: Chunk):
            nonlocal total_entities, total_rels
            async with semaphore:
                result = await asyncio.to_thread(self.extractor.extract, chunk.text, chunk.chunk_id)
                if result.entities:
                    await asyncio.to_thread(
                        self.graph_writer.build_from_extraction,
                        result.entities, result.relationships, doc_id, chunk.chunk_id,
                    )
                    total_entities += len(result.entities)
                    total_rels += len(result.relationships)

        await asyncio.gather(*[extract_one(c) for c in chunks])
        return total_entities, total_rels

    async def list_documents(self, tenant_id: str) -> list[DocumentMetadata]:
        return await self.repository.list_for_tenant(tenant_id)

    async def delete_document(self, doc_id: str, tenant_id: str) -> bool:
        if await self.repository.get(doc_id, tenant_id) is None:
            return False

        # derived indexes first, so a failure leaves the record for a retry
        self.vector_index.delete_document(doc_id)
        self.graph_writer.delete_document_graph(doc_id)
        await self.repository.delete(doc_id, tenant_id)
        logger.info(f"Deleted document {doc_id}")
        return True
