import asyncio
import datetime
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from fastapi import UploadFile

from core.ports import (INGESTION_STAGES, BlobStore, DocumentRepository, Extractor, GraphWriter, JobQueue,
                        Parser, VectorIndex)
from ingestion.citations import front_matter, scan_document
from ingestion.legal_citations import scan_opinion
from ingestion.reference_filter import looks_like_reference_list
from ingestion.text_cleaner import TextCleaner
from ingestion.chunker import Chunker
from core.errors import DuplicateDocument
from core.file_hash import content_hash
from models.document import DocumentMetadata, DocumentStatus, Chunk, StageStatus
from models.chat import DocumentUploadResponse
from utils.logger import get_logger

logger = get_logger(__name__)


def document_key(tenant_id: str, doc_id: str) -> str:
    """Blob key of an uploaded PDF; the user's filename stays out of paths"""
    return f"{tenant_id}/{doc_id}.pdf"


@dataclass
class StageRun:
    """Lets a stage that succeeded still record a warning (e.g. some chunks failed)"""
    note: str | None = None


class IngestionService:
    """Upload → job queue → worker pipeline into Postgres + Qdrant + Neo4j"""

    def __init__(self, parser: Parser, chunker: Chunker, vector_index: VectorIndex,
                 extractor: Extractor, graph_writer: GraphWriter, repository: DocumentRepository,
                 job_queue: JobQueue, blob_store: BlobStore, skip_extraction: bool = False,
                 extraction_concurrency: int = 5, cleaner: TextCleaner | None = None,
                 skip_references: bool = False, reference_markers: int = 3):
        self.parser = parser
        self.cleaner = cleaner or TextCleaner()
        self.chunker = chunker
        self.vector_index = vector_index
        self.extractor = extractor
        self.graph_writer = graph_writer
        self.repository = repository
        self.job_queue = job_queue
        self.blob_store = blob_store
        self.skip_extraction = skip_extraction
        self.extraction_concurrency = extraction_concurrency
        self.skip_references = skip_references
        self.reference_markers = reference_markers

    async def accept_upload(self, file: UploadFile, doc_id: str, tenant_id: str) -> DocumentUploadResponse:
        """Record the document, store the file, queue the pipeline; returns before any processing"""
        # display name only: a name like "../../x.pdf" keeps its last part and never reaches a path
        filename = Path(file.filename or "").name or "document.pdf"
        content = await file.read()

        # The fingerprint is taken here, from the bytes already in hand, and NOT after
        # parsing as it used to be (ADR-044). A hash that only exists once the worker has
        # parsed the file cannot answer "do I already have this?" before the work is done -
        # which is why the column has been written and never read since ADR-008.
        digest = content_hash(content)
        existing = await self.repository.find_by_hash(digest, tenant_id)
        if existing is not None:
            logger.info(f"[{doc_id}] Duplicate of {existing.doc_id}; nothing stored")
            raise DuplicateDocument(existing.doc_id, existing.filename, digest)

        meta = DocumentMetadata(
            doc_id=doc_id, filename=filename, file_hash=digest,
            file_size_bytes=len(content), total_pages=0, status="processing",
        )
        await self.repository.add(meta, tenant_id)
        try:
            await self.blob_store.put(document_key(tenant_id, doc_id), content)
            logger.info(f"[{doc_id}] Stored file: {filename} ({len(content)} bytes)")
            job_id = await self.job_queue.enqueue_ingestion(doc_id, tenant_id)
        except Exception as e:
            meta.status, meta.error_message = "failed", f"upload could not be stored or queued: {e}"
            await self.repository.update(meta, tenant_id)
            raise
        logger.info(f"[{doc_id}] Queued as job {job_id}")
        return DocumentUploadResponse(
            doc_id=doc_id, filename=filename, status="queued", job_id=job_id,
            message="Queued for processing. The document list shows its progress.",
        )

    async def run_pipeline(self, doc_id: str, tenant_id: str) -> None:
        """parse → chunk → embed → extract. Runs in the worker; a retry skips stages already done."""
        meta = await self.repository.get(doc_id, tenant_id)
        if meta is None:
            logger.info(f"[{doc_id}] Document was deleted before processing; nothing to do")
            return
        start = time.time()
        done = {stage for stage, (status, _) in (await self.repository.get_stages(doc_id)).items()
                if status == "done"}
        meta.status, meta.error_message = "processing", None
        await self.repository.update(meta, tenant_id)

        try:
            if "chunk" in done:
                chunks = await self.repository.list_chunks(doc_id, tenant_id)
            else:
                # 1. Load PDF + clean
                async with self._stage(doc_id, "parse"):
                    async with self.blob_store.local_copy(document_key(tenant_id, doc_id)) as file_path:
                        documents = await asyncio.to_thread(self._parse, file_path, doc_id)
                        meta.total_pages = len(documents)
                        # file_hash is set at upload (ADR-044) and not recomputed here:
                        # two places writing one column is two chances for them to disagree.

                # 2. Chunk; the chunks are kept in Postgres (system of record)
                async with self._stage(doc_id, "chunk"):
                    chunks = await asyncio.to_thread(self._chunk, documents, doc_id, meta.filename)
                    meta.total_chunks = len(chunks)
                    await self.repository.replace_chunks(doc_id, chunks, tenant_id)
                await self.repository.update(meta, tenant_id)

            # 3. Embed + store in Qdrant (upsert by chunk id, safe to repeat)
            if "embed" not in done:
                async with self._stage(doc_id, "embed"):
                    await asyncio.to_thread(self.vector_index.upsert_chunks, [c.model_dump() for c in chunks], tenant_id)
                logger.info(f"[{doc_id}] Stored {len(chunks)} chunks in Qdrant")
                if await self._deleted_meanwhile(doc_id, tenant_id):
                    return

            # 4. Citations (MERGE, safe to repeat). Deliberately outside the extract stage and
            # before its skip branch: it needs no LLM, so it must still run when extraction is
            # skipped or has exhausted the provider's quota. It has no stage row of its own
            # because `ingestion_stages.stage` is a CHECK constraint over the four stages and
            # adding a fifth needs a migration (ROADMAP).
            await self._record_citations(chunks, doc_id, tenant_id)
            if await self._deleted_meanwhile(doc_id, tenant_id):
                return

            # 5. Entity extraction + graph (MERGE, safe to repeat)
            if self.skip_extraction:
                await self.repository.set_stage(doc_id, "extract", "skipped")
            elif "extract" not in done:
                async with self._stage(doc_id, "extract") as run:
                    entities, rels, errors, skipped = await self._extract_and_build_graph(
                        chunks, doc_id, tenant_id)
                    attempted = len(chunks) - skipped
                    if attempted and len(errors) == attempted:
                        raise RuntimeError(f"extraction failed for all {attempted} chunks: {errors[0]}")
                    notes = []
                    if errors:
                        notes.append(f"extraction failed for {len(errors)} of {attempted} chunks: {errors[0]}")
                    if skipped:
                        notes.append(f"{skipped} of {len(chunks)} chunks skipped as reference list")
                    if notes:
                        run.note = " · ".join(notes)
                        logger.warning(f"[{doc_id}] {run.note}")
                meta.entities_extracted, meta.relationships_extracted = entities, rels
                if await self._deleted_meanwhile(doc_id, tenant_id):
                    return

            meta.status = "completed"
            meta.processed_at = datetime.datetime.now(datetime.timezone.utc)
            await self.repository.update(meta, tenant_id)
            logger.info(f"[{doc_id}] Ingestion complete in {int((time.time() - start) * 1000)}ms")

        except Exception as e:
            meta.status, meta.error_message = "failed", str(e)
            await self.repository.update(meta, tenant_id)
            logger.error(f"[{doc_id}] Ingestion failed: {e}", exc_info=True)
            raise

    async def _deleted_meanwhile(self, doc_id: str, tenant_id: str) -> bool:
        """The document was deleted while this run worked: remove what the run wrote, then stop"""
        if await self.repository.get(doc_id, tenant_id) is not None:
            return False
        logger.info(f"[{doc_id}] Deleted during processing; removing its vectors and graph data")
        await asyncio.to_thread(self.vector_index.delete_document, doc_id)
        await asyncio.to_thread(self.graph_writer.delete_document_graph, doc_id)
        return True

    def _parse(self, file_path: Path, doc_id: str) -> list:
        documents = self.parser.load(str(file_path), doc_id)
        for doc in documents:
            doc.text = self.cleaner.clean(doc.text)
        return documents

    def _chunk(self, documents: list, doc_id: str, filename: str) -> list[Chunk]:
        nodes = self.chunker.chunk(documents)
        return [
            Chunk(
                doc_id=doc_id, text=node.text,
                page_number=node.metadata.get("page_index", 0),
                chunk_index=node.metadata.get("chunk_index", i),
                chunk_total=len(nodes), filename=filename,
            )
            for i, node in enumerate(nodes)
        ]

    @asynccontextmanager
    async def _stage(self, doc_id: str, stage: str):
        """Record a stage as running, then done (with an optional note) or failed with its error"""
        await self.repository.set_stage(doc_id, stage, "running")
        run = StageRun()
        try:
            yield run
        except Exception as e:
            await self.repository.set_stage(doc_id, stage, "failed", str(e))
            raise
        await self.repository.set_stage(doc_id, stage, "done", run.note)

    async def _record_citations(self, chunks: list[Chunk], doc_id: str, tenant_id: str) -> int:
        """Find the document's own identifiers and the ones it cites, and write them to the graph.

        Returns how many in-corpus citation edges resolve for the tenant afterwards — a total,
        not this document's share, because ingesting one document can resolve edges that older
        documents were already waiting on.

        The whole document is scanned for the works it cites, deliberately including the
        chunks `reference_filter` flags. That filter exists to keep bibliography noise out of
        the ENTITY extractor; for citations the bibliography is the point. Restricting the scan
        to flagged chunks cost 7 of 70 known in-corpus edges measured over the golden corpus
        (90% recall against 100% for the whole document), because a reference entry can sit in
        a chunk that carries fewer than the threshold's markers. Scanning everything also picks
        up a DOI printed in body prose or a figure caption, which is still a reference to that
        work. The document's own ids cannot leak in this way: they come only from the front
        matter and `scan_document` subtracts them from what it cites.

        The front matter is the document's first page (see `citations.front_matter`), where
        arXiv stamps its id and a journal prints its DOI - and, for a court opinion, where
        its caption is, which is the only identifier 8 of 11 of them carry (ADR-020).
        """
        ordered = sorted(chunks, key=lambda c: c.chunk_index)
        front = front_matter([(c.page_number, c.text) for c in ordered])
        body = "\n".join(c.text for c in ordered)
        scan = scan_document(front, body)
        # Legal citations are a second, independent pass (ADR-020). A court opinion has no
        # arXiv id or DOI, so the academic extractor finds nothing in it; the two never
        # compete for the same document and their keys share one `:Work` space.
        legal = scan_opinion(front, body)
        own = sorted({w.key for w in scan.own} | ({legal.own} if legal.own else set()))
        cited = sorted({w.key for w in scan.cites} | set(legal.cites))
        resolved = await asyncio.to_thread(self.graph_writer.record_citations,
                                           doc_id, tenant_id, own, cited)
        logger.info(f"[{doc_id}] Citations: identifies as {own or 'nothing'}, cites "
                    f"{len(cited)} works; {resolved} in-corpus citation edges now resolve")
        return resolved

    async def _extract_and_build_graph(self, chunks: list[Chunk], doc_id: str,
                                      tenant_id: str) -> tuple[int, int, list[str], int]:
        """Extract entities from the prose chunks concurrently, write to Neo4j.

        Returns entity and relationship counts, the per-chunk errors, and how many chunks were
        skipped as bibliography. A skipped chunk is registered in the graph as skipped so it does
        not later read as a lost extraction, and it stays in Qdrant either way.
        """
        to_extract, to_skip = chunks, []
        if self.skip_references:
            to_extract, to_skip = [], []
            for chunk in chunks:
                target = to_skip if looks_like_reference_list(chunk.text, self.reference_markers) else to_extract
                target.append(chunk)
            for chunk in to_skip:
                await asyncio.to_thread(self.graph_writer.mark_chunk_skipped,
                                        doc_id, chunk.chunk_id, tenant_id, "reference list")
            if to_skip:
                logger.info(f"[{doc_id}] Skipping entity extraction on {len(to_skip)} of "
                            f"{len(chunks)} chunks that read as a reference list")

        semaphore = asyncio.Semaphore(self.extraction_concurrency)
        total_entities, total_rels, errors = 0, 0, []

        async def extract_one(chunk: Chunk):
            nonlocal total_entities, total_rels
            async with semaphore:
                result = await asyncio.to_thread(self.extractor.extract, chunk.text, chunk.chunk_id)
                if result.error:
                    errors.append(result.error)
                if result.entities:
                    await asyncio.to_thread(
                        self.graph_writer.build_from_extraction,
                        result.entities, result.relationships, doc_id, chunk.chunk_id, tenant_id,
                    )
                    total_entities += len(result.entities)
                    total_rels += len(result.relationships)

        await asyncio.gather(*[extract_one(c) for c in to_extract])
        return total_entities, total_rels, errors, len(to_skip)

    async def list_documents(self, tenant_id: str) -> list[DocumentMetadata]:
        return await self.repository.list_for_tenant(tenant_id)

    async def document_status(self, doc_id: str, tenant_id: str) -> DocumentStatus | None:
        meta = await self.repository.get(doc_id, tenant_id)
        if meta is None:
            return None
        stages = await self.repository.get_stages(doc_id)
        return DocumentStatus(
            document=meta,
            stages=[StageStatus(stage=s, status=stages[s][0], error=stages[s][1])
                    for s in INGESTION_STAGES if s in stages],
            job=await self.job_queue.latest_job(doc_id),
        )

    async def delete_document(self, doc_id: str, tenant_id: str) -> bool:
        if await self.repository.get(doc_id, tenant_id) is None:
            return False

        # derived data and the file first, the record last, so a failure leaves the record for a retry
        self.vector_index.delete_document(doc_id)
        self.graph_writer.delete_document_graph(doc_id)
        await self.blob_store.delete(document_key(tenant_id, doc_id))
        await self.repository.delete(doc_id, tenant_id)
        logger.info(f"Deleted document {doc_id}")
        return True
