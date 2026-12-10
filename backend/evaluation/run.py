"""Score retrieval on the golden set: `python -m evaluation.run` from backend/.

Needs Qdrant and Neo4j running with the corpus the golden set refers to; Postgres and the LLM are
not touched, so a run makes no API calls and costs nothing. `--list-corpus` prints the ingested
documents, which is how the expectations in the golden set are written.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from bootstrap import build_retrieval_stack
from evaluation.golden_set import DEFAULT_PATH, EXAMPLE_PATH, GoldenQuestion, GoldenSet
from evaluation.harness import evaluate
from evaluation.metrics import score_ranking
from evaluation.report import (as_json, format_document_reach, format_misses,
                              format_per_question, format_table)
from evaluation.strategies import Knobs, Ranking
from graph.neo4j_client import get_driver, get_neo4j_session
from utils.config import Settings, get_settings
from vector_store.qdrant_client import get_qdrant_client, init_qdrant


def _ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in raw.split(",") if part.strip())
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError(f"expected comma-separated positive integers, got {raw!r}")
    return values


def _floats(raw: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in raw.split(",") if part.strip())
    if not values or any(v < 0 for v in values):
        raise argparse.ArgumentTypeError(f"expected comma-separated non-negative numbers, got {raw!r}")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="python -m evaluation.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", type=Path, default=DEFAULT_PATH, help=f"golden set JSON (default {DEFAULT_PATH.name})")
    parser.add_argument("--cutoffs", type=_ints, default=(1, 3, 5), help="k values to score at (default 1,3,5)")
    parser.add_argument("--rrf-k", type=_ints, default=(settings.RRF_K,),
                        help=f"RRF k values, one fused row each (default {settings.RRF_K})")
    parser.add_argument("--min-score", type=float, default=settings.MIN_RELEVANCE_SCORE,
                        help=f"dense score threshold (default {settings.MIN_RELEVANCE_SCORE})")
    parser.add_argument("--graph-weight", type=_floats, default=(settings.RRF_WEIGHT_GRAPH,),
                        help=f"RRF weight(s) on the graph list, a fused row each; 0 leaves it out "
                             f"(default {settings.RRF_WEIGHT_GRAPH:g})")
    parser.add_argument("--no-graph", action="store_true", help="skip the graph retriever")
    parser.add_argument("--no-citations", action="store_true",
                        help="skip the citation expansion and its fused rows")
    parser.add_argument("--citation-weight", type=_floats, default=(settings.RRF_WEIGHT_CITATION,),
                        help="RRF weight on the citation list; a fused row per value "
                             f"(default {settings.RRF_WEIGHT_CITATION})")
    parser.add_argument("--citation-hops", type=int, default=settings.CITATION_MAX_HOPS,
                        help="resolved citations to follow from a seed document "
                             f"(default {settings.CITATION_MAX_HOPS}; a second hop adds 81 "
                             "document pairs to the corpus's 91, measured 2026-12-10)")
    parser.add_argument("--no-rerank", action="store_true", help="skip the configured reranker's row")
    parser.add_argument("--pool", type=int,
                        help="how deep each retriever goes (default: the production rule, "
                             "max(largest cutoff * 4, 20))")
    parser.add_argument("--tenant", help="tenant to query (default: the golden set's, else DEFAULT_TENANT_ID)")
    parser.add_argument("--per-question", action="store_true", help="also print every question's scores")
    parser.add_argument("--json", type=Path, help="write the full result to this file")
    parser.add_argument("--quiet", action="store_true", help="no progress lines")
    parser.add_argument("--list-corpus", action="store_true", help="list the ingested documents and exit")
    return parser.parse_args(argv)


def load_golden(path: Path) -> GoldenSet:
    """Read and validate before anything connects, and report a bad file without a traceback."""
    if not path.exists():
        hint = f"copy {EXAMPLE_PATH.name} to {DEFAULT_PATH.name} and point it at your own documents"
        raise SystemExit(f"no golden set at {path}: {hint}, or pass --golden")
    try:
        return GoldenSet.load(path)
    except ValidationError as error:
        raise SystemExit(f"{path} is not a valid golden set:\n{error}") from None
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON: {error}") from None


def tenant_filter(tenant_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))])


def scan_documents(client: QdrantClient, collection: str, tenant_id: str) -> dict[tuple[str, str], int]:
    """Chunk count per (filename, doc_id) actually stored for the tenant"""
    documents: dict[tuple[str, str], int] = {}
    offset = None
    while True:
        points, offset = client.scroll(collection_name=collection, scroll_filter=tenant_filter(tenant_id),
                                       with_payload=["filename", "doc_id"], limit=256, offset=offset)
        for point in points:
            payload = point.payload or {}
            key = (str(payload.get("filename", "")), str(payload.get("doc_id", "")))
            documents[key] = documents.get(key, 0) + 1
        if offset is None:
            break
    return documents


def list_corpus(client: QdrantClient, collection: str, tenant_id: str) -> str:
    """Ingested documents, for writing `filename` / `doc_id` expectations."""
    documents = scan_documents(client, collection, tenant_id)
    if not documents:
        return f"collection {collection} holds no chunks for tenant {tenant_id}"
    lines = [f"{len(documents)} documents in {collection} for tenant {tenant_id}:"]
    lines += [f"  {chunks:5d} chunks · {filename} · doc_id {doc_id}"
              for (filename, doc_id), chunks in sorted(documents.items())]
    return "\n".join(lines)


def graph_coverage(documents: dict[tuple[str, str], int], tenant_id: str) -> str:
    """Share of each document's chunks that reached the graph, and why the rest did not.

    A chunk whose extraction failed (a rate limit, a bad JSON reply) is still searchable
    by dense and BM25 but has no node in Neo4j, so it is invisible to the graph retriever.
    Nothing downstream can tell that apart from a graph retriever that ranks badly: on
    2026-12-05 the graph list was scored, twice, on a document that had 13 of its 94
    chunks in the graph (ADR-014). The header says so now.

    A chunk skipped on purpose — a bibliography entry, `EXTRACTION_SKIP_REFERENCES` —
    also has no entities, so it is counted and named separately. Without that split a
    deliberate skip reads as a loss, which is the same confusion one layer up (L-016).
    """
    with get_neo4j_session() as session:
        rows = {
            str(record["doc_id"]): (int(record["with_entities"]), int(record["skipped"]))
            for record in session.run("""
                CYPHER 25
                MATCH (d:Document {tenantId: $tenant_id})-[:HAS_CHUNK]->(c:Chunk)
                RETURN d.id AS doc_id,
                       count(DISTINCT CASE WHEN (c)-[:MENTIONS]->(:Entity) THEN c END) AS with_entities,
                       count(DISTINCT CASE WHEN c.extractionSkipped THEN c END) AS skipped
            """, tenant_id=tenant_id)
        }

    stored = sum(documents.values())
    in_graph = sum(rows.get(doc_id, (0, 0))[0] for _, doc_id in documents)
    skipped_total = sum(rows.get(doc_id, (0, 0))[1] for _, doc_id in documents)
    head = f"graph coverage: {in_graph} of {stored} chunks have entities ({_percent(in_graph, stored)})"
    if skipped_total:
        head += f", {skipped_total} skipped as reference list"
    lines = [head]
    unexplained = 0
    for (filename, doc_id), chunks in sorted(documents.items()):
        covered, skipped = rows.get(doc_id, (0, 0))
        missing = chunks - covered - skipped
        unexplained += max(0, missing)
        note = f" · {skipped} skipped" if skipped else ""
        flag = "" if missing <= 0 else f"   <-- {missing} chunks missing from the graph"
        lines.append(f"  {covered:5d} / {chunks:<5d} {_percent(covered, chunks):>5} · {filename}{note}{flag}")
    if unexplained:
        lines.append("  a thin graph reads as a weak graph retriever: check the extract stage note "
                     "(GET /api/v1/document/{doc_id}) before trusting any graph number below")
    return "\n".join(lines)


def _percent(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.0f}%" if whole else "n/a"


def _progress(total: int, knobs: Knobs) -> object:
    done = 0

    def report(question: GoldenQuestion, rankings: list[Ranking]) -> None:
        nonlocal done
        done += 1
        last = rankings[-1]
        score = score_ranking(question.match_ranking(last.chunks), len(question.relevant), knobs.max_k)
        print(f"[{done:>{len(str(total))}}/{total}] {question.id} · {last.strategy}"
              f" recall@{knobs.max_k} {score.recall:.2f}", file=sys.stderr)

    return report


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings: Settings = get_settings()

    # the golden set is read and validated first, so a typo in it does not need a running service
    golden = None
    tenant_id = args.tenant or settings.DEFAULT_TENANT_ID
    if not args.list_corpus:
        golden = load_golden(args.golden)
        tenant_id = args.tenant or golden.tenant_id or settings.DEFAULT_TENANT_ID

    await init_qdrant()  # refuses to run on an embedding dimension the collection does not hold
    client = get_qdrant_client()

    if args.list_corpus:
        print(list_corpus(client, settings.COLLECTION_NAME, tenant_id))
        return 0

    assert golden is not None
    documents = scan_documents(client, settings.COLLECTION_NAME, tenant_id)
    chunks = sum(documents.values())
    if not chunks:
        raise SystemExit(f"no chunks for tenant {tenant_id} in {settings.COLLECTION_NAME}: ingest the corpus first")

    knobs = Knobs(cutoffs=args.cutoffs, min_score=args.min_score, rrf_ks=args.rrf_k,
                  graph_weights=args.graph_weight, use_graph=not args.no_graph,
                  citation_weights=args.citation_weight, use_citations=not args.no_citations,
                  rerank=not args.no_rerank, pool_depth=args.pool,
                  citation_hops=args.citation_hops)
    stack = build_retrieval_stack(settings)
    if stack.citations is not None:
        # Set on the built retriever rather than through the settings, so one run can be
        # compared against another by its flag and the JSON records which depth it was.
        stack.citations.max_hops = knobs.citation_hops
    if knobs.use_graph:
        get_driver().verify_connectivity()
        if not args.quiet:
            print(graph_coverage(documents, tenant_id))

    evaluation = await evaluate(golden, stack.vector_index, stack.graph_store, stack.reranker,
                                tenant_id=tenant_id, knobs=knobs,
                                progress=None if args.quiet else _progress(len(golden.questions), knobs),  # type: ignore[arg-type]
                                citations=None if args.no_citations else stack.citations)

    print(f"\n{format_table(evaluation)}\n\n{format_misses(evaluation)}")
    reach = format_document_reach(evaluation)
    if reach:
        print(f"\n{reach}")
    if args.per_question:
        print(f"\n{format_per_question(evaluation)}")
    if args.json:
        args.json.write_text(json.dumps(as_json(evaluation, str(args.golden)), indent=2), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
