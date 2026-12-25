"""Extract entities for a corpus that is already ingested, and write them to the graph (ADR-042).

The 44 documents were ingested twice with `SKIP_EXTRACTION=true`, because the extract stage
was the only one that needed an LLM and the free tier priced it at six days. Their chunks,
vectors and citations are all in place; only the entity graph is empty. Re-uploading to fix
that would re-parse, re-chunk and re-embed 4024 chunks and change every doc_id (a golden-set
question names one), so this runs the missing stage alone, over the chunks Postgres already
holds, with the SAME filter and the same graph writes the pipeline uses.

    python backfill_graph.py --dry-run            # what it would do, no model, no writes
    python backfill_graph.py                      # every document missing its entities
    python backfill_graph.py --doc <id> --force    # one document again, from scratch

Interruptible: the graph writes are MERGEs, the per-document stage row is updated as it
goes, and a chunk that already has MENTIONS is skipped on the next run, so a Ctrl-C costs
at most the chunk in flight.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from bootstrap import build_services
from graph.neo4j_client import get_neo4j_session
from ingestion.reference_filter import looks_like_reference_list
from models.document import Chunk, DocumentMetadata
from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def extracted_chunk_ids(doc_id: str, tenant_id: str) -> set[str]:
    """Chunks of this document the graph already holds entities or a deliberate skip for.

    Both count as done: `mark_chunk_skipped` is how the pipeline records "this is a
    bibliography, not a loss" (L-016), and re-running it would waste a forward pass.
    """
    with get_neo4j_session() as session:
        rows = session.run("""
            CYPHER 25
            MATCH (c:Chunk {documentId: $doc_id, tenantId: $tenant_id})
            WHERE c.extractionSkipped = true OR EXISTS { (c)-[:MENTIONS]->(:Entity) }
            RETURN c.id AS id
        """, doc_id=doc_id, tenant_id=tenant_id)
        return {r["id"] for r in rows}


def graph_counts(tenant_id: str) -> dict[str, int]:
    with get_neo4j_session() as session:
        record = session.run("""
            CYPHER 25
            RETURN count { (c:Chunk {tenantId: $tenant_id}) } AS chunks,
                   count { (e:Entity {tenantId: $tenant_id}) } AS entities,
                   count { (:Chunk {tenantId: $tenant_id})-[:MENTIONS]->(:Entity) } AS mentions
        """, tenant_id=tenant_id).single()
        return {k: int(record[k]) for k in ("chunks", "entities", "mentions")} if record else {}


class Backfill:

    def __init__(self, services, settings, args):
        self.services = services
        self.ingestion = services.ingestion
        self.repository = services.ingestion.repository
        self.graph = services.graph_store
        self.extractor = services.ingestion.extractor
        self.settings = settings
        self.args = args
        self.started = time.perf_counter()
        self.done_chunks = 0
        self.planned_chunks = 0

    # ── planning ─────────────────────────────────────────────────────────────────────────
    async def plan(self, tenant: str) -> list[tuple[DocumentMetadata, list[Chunk], int]]:
        """Per document: the chunks to extract, and how many are skipped as bibliography."""
        documents = await self.repository.list_for_tenant(tenant)
        if self.args.doc:
            documents = [d for d in documents if d.doc_id in set(self.args.doc)]
        work = []
        for meta in sorted(documents, key=lambda d: d.filename):
            chunks = await self.repository.list_chunks(meta.doc_id, tenant)
            already = set() if self.args.force else extracted_chunk_ids(meta.doc_id, tenant)
            todo, skip = [], 0
            for chunk in chunks:
                if chunk.chunk_id in already:
                    continue
                if (self.settings.EXTRACTION_SKIP_REFERENCES
                        and looks_like_reference_list(chunk.text,
                                                      self.settings.EXTRACTION_REFERENCE_MARKERS)):
                    skip += 1
                else:
                    todo.append(chunk)
            if todo or skip:
                work.append((meta, todo, skip))
        if self.args.limit:
            work = work[:self.args.limit]
        self.planned_chunks = sum(len(todo) for _, todo, _ in work)
        return work

    # ── running ──────────────────────────────────────────────────────────────────────────
    async def run_document(self, meta: DocumentMetadata, todo: list[Chunk],
                           skip: int, tenant: str) -> dict:
        await self.repository.set_stage(meta.doc_id, "extract", "running")
        entities = relationships = errors = 0
        names: set[str] = set()
        for chunk in todo:
            result = await asyncio.to_thread(self.extractor.extract, chunk.text, chunk.chunk_id)
            if result.error:
                errors += 1
                logger.warning(f"[{meta.doc_id}] chunk {chunk.chunk_id}: {result.error}")
            if result.entities:
                await asyncio.to_thread(self.graph.build_from_extraction, result.entities,
                                        result.relationships, meta.doc_id, chunk.chunk_id, tenant)
                entities += len(result.entities)
                relationships += len(result.relationships)
                names.update(e.name for e in result.entities)
            self.done_chunks += 1
            self.report(meta.filename)
        for chunk in await self.bibliography(meta, tenant):
            await asyncio.to_thread(self.graph.mark_chunk_skipped, meta.doc_id,
                                    chunk.chunk_id, tenant, "reference list")

        # Counts on the document row are cumulative over the corpus's history, so a backfill
        # adds to what the first run recorded rather than claiming to be the whole truth.
        meta.entities_extracted += entities
        meta.relationships_extracted += relationships
        await self.repository.update(meta, tenant)
        status = "failed" if errors and not entities else "done"
        await self.repository.set_stage(meta.doc_id, "extract", status,
                                        f"{errors} chunks failed" if errors else None)
        return {"doc_id": meta.doc_id, "filename": meta.filename, "chunks": len(todo),
                "skipped_bibliography": skip, "entities": entities, "distinct_names": len(names),
                "relationships": relationships, "errors": errors, "stage": status}

    async def bibliography(self, meta: DocumentMetadata, tenant: str) -> list[Chunk]:
        """The chunks this run deliberately did not extract, so the graph records the decision"""
        if not self.settings.EXTRACTION_SKIP_REFERENCES:
            return []
        already = extracted_chunk_ids(meta.doc_id, tenant)
        return [c for c in await self.repository.list_chunks(meta.doc_id, tenant)
                if c.chunk_id not in already
                and looks_like_reference_list(c.text, self.settings.EXTRACTION_REFERENCE_MARKERS)]

    def report(self, filename: str) -> None:
        if self.args.quiet or self.done_chunks % self.args.every:
            return
        elapsed = time.perf_counter() - self.started
        rate = self.done_chunks / elapsed
        left = (self.planned_chunks - self.done_chunks) / rate if rate else 0
        print(f"  {self.done_chunks}/{self.planned_chunks} chunks · "
              f"{rate:.2f} chunks/s · {elapsed / 60:.1f} min spent · "
              f"{left / 60:.0f} min left · {filename[:38]}", flush=True)


async def backfill(args) -> int:
    settings = get_settings()
    tenant = args.tenant or settings.DEFAULT_TENANT_ID
    services = build_services(settings)
    try:
        runner = Backfill(services, settings, args)
        work = await runner.plan(tenant)
        before = graph_counts(tenant)
        print(f"tenant {tenant!r} · {len(work)} documents · {runner.planned_chunks} chunks to "
              f"extract · extractor {settings.EXTRACTION_PROVIDER}")
        print(f"graph before: {before}")
        for meta, todo, skip in work:
            print(f"  {meta.filename[:50]:50s} {len(todo):4d} chunks "
                  f"({skip} bibliography)")
        if args.dry_run:
            print("--dry-run: nothing extracted, nothing written")
            return 0
        if not work:
            print("nothing to do: every chunk already has entities or a recorded skip")
            return 0

        # `warm` is on the Extractor port now, so this no longer has to ask whether the
        # adapter has one - the LLM adapter's is a no-op and prints a 0.0 s it earned.
        started = time.perf_counter()
        await asyncio.to_thread(runner.extractor.warm)
        print(f"extractor warm in {time.perf_counter() - started:.1f}s")
        runner.started = time.perf_counter()

        per_document = []
        for meta, todo, skip in work:
            result = await runner.run_document(meta, todo, skip, tenant)
            per_document.append(result)
            print(f"  DONE {result['filename'][:44]:44s} "
                  f"{result['entities']:5d} entities ({result['distinct_names']} names), "
                  f"{result['errors']} errors", flush=True)

        after = graph_counts(tenant)
        elapsed = time.perf_counter() - runner.started
        print(f"\n{runner.done_chunks} chunks in {elapsed / 60:.1f} min "
              f"({runner.done_chunks / elapsed:.2f} chunks/s)")
        print(f"graph after: {after}")
        if args.json:
            Path(args.json).write_text(json.dumps({
                "tenant": tenant, "provider": settings.EXTRACTION_PROVIDER,
                "model": getattr(runner.extractor, "extraction_model", "unknown"),
                "threshold": getattr(runner.extractor, "threshold", None),
                "max_entities_per_chunk": getattr(runner.extractor, "max_entities", None),
                "chunks": runner.done_chunks, "seconds": round(elapsed, 1),
                "graph_before": before, "graph_after": after,
                "documents": per_document,
            }, indent=2))
            print(f"wrote {args.json}")
        return 0
    finally:
        await services.engine.dispose()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tenant", default=None, help="default: DEFAULT_TENANT_ID")
    ap.add_argument("--doc", action="append", default=None, help="only this doc_id (repeatable)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N documents")
    ap.add_argument("--force", action="store_true",
                    help="re-extract chunks the graph already has entities for")
    ap.add_argument("--dry-run", action="store_true", help="plan only: no model load, no writes")
    ap.add_argument("--every", type=int, default=25, help="progress line every N chunks")
    ap.add_argument("--json", type=Path, default=None, help="write a run summary here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    return asyncio.run(backfill(args))


if __name__ == "__main__":
    sys.exit(main())
