"""Does a second citation hop change what the expansion returns for this question?

ADR-025 measured two hops as worse and left the question of whether the second hop can earn
its place. `citation_pairs.py` answers half of it - which document pairs only two hops reach -
and this answers the other half, which is the half that decides: a two-hop-only PAIR does not
make a two-hop-only QUESTION. The expansion is seeded on the best dense documents, so if any
seed is one hop from the far document, the second hop is redundant however far apart the pair
is in the graph (ADR-033, measured on `h01-olmstead-to-smith`).

So this runs the real `CitationRetriever.expand` at each hop count and prints what came back,
per document and page. No LLM call, no judge, no scoring: retrieval only, and the embedder is
local. Read it before a candidate question goes anywhere near the 500-a-day quota.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bootstrap import build_retrieval_stack, build_services      # noqa: E402
from evaluation.golden_set import DEFAULT_PATH, GoldenSet        # noqa: E402
from models.document import RetrievedChunk                       # noqa: E402
from utils.config import get_settings                            # noqa: E402

HOPS = (1, 2)
SEED_POOL = 40  # the dense depth the expansion is seeded from in the production path


def by_document(chunks: list[RetrievedChunk], names: dict[str, str]) -> dict[str, list[int]]:
    """Returned pages per document, best document first. Insertion order is the expansion's."""
    out: dict[str, list[int]] = {}
    for chunk in chunks:
        out.setdefault(names.get(chunk.doc_id, chunk.doc_id), []).append(chunk.page_number)
    return out


def identical(first: list[RetrievedChunk], second: list[RetrievedChunk]) -> bool:
    """Same chunks in the same order. Chunk ids, because a page can hold several chunks."""
    return [c.chunk_id for c in first] == [c.chunk_id for c in second]


def verdict(first: list[RetrievedChunk], second: list[RetrievedChunk]) -> str:
    """What the probe is for: whether the second hop earned anything for this question."""
    if identical(first, second):
        return ("SECOND HOP CHANGES NOTHING - identical chunks in identical order. A seed is "
                "already one hop from everything two hops reach, so this question does not "
                "test the second hop whatever the pair's graph distance says (ADR-033).")
    added = {c.chunk_id for c in second} - {c.chunk_id for c in first}
    return (f"second hop adds {len(added)} chunk(s) the first did not return. Whether that "
            f"helps is recall's question, not this probe's - score it with "
            f"`evaluation.run --citation-hops 2`.")


async def probe(golden: GoldenSet, settings, quiet: bool = False) -> int:
    stack = build_retrieval_stack(settings)
    if stack.citations is None:
        print("CITATION_EXPANSION is off, so there is no expansion to probe.")
        return 1
    citations = stack.citations
    services = build_services(settings)
    try:
        tenant_id = golden.tenant_id or settings.DEFAULT_TENANT_ID
        documents = await services.ingestion.repository.list_for_tenant(tenant_id)
        names = {d.doc_id: d.filename for d in documents}
        print(f"seed_documents={citations.seed_documents} "
              f"expand_documents={citations.expand_documents} "
              f"chunks_per_document={citations.chunks_per_document} "
              f"min_score={citations.min_score} · {len(documents)} documents, tenant {tenant_id}")
        original = citations.max_hops
        for question in golden.questions:
            dense = stack.vector_index.search(question.question, top_k=SEED_POOL,
                                              tenant_id=tenant_id, doc_ids=question.doc_ids)
            seeds = citations.seeds(dense)
            print(f"\n{question.id} · seeds {[names.get(d, d) for d in seeds]}")
            if not quiet:
                for expectation in question.relevant:
                    print(f"    expects: {expectation.describe()}")
            returned: dict[int, list[RetrievedChunk]] = {}
            for hops in HOPS:
                citations.max_hops = hops
                returned[hops] = citations.expand(question.question, dense,
                                                  len(question.relevant) * 5, tenant_id,
                                                  question.doc_ids)
                pages = by_document(returned[hops], names)
                print(f"  max_hops={hops}: {len(returned[hops])} chunks from {len(pages)} documents")
                for filename, numbers in pages.items():
                    print(f"    {filename:34s} pages {numbers}")
            citations.max_hops = original
            print(f"  -> {verdict(returned[HOPS[0]], returned[HOPS[1]])}")
        return 0
    finally:
        await services.engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--quiet", action="store_true", help="omit the expectations")
    args = parser.parse_args()
    return asyncio.run(probe(GoldenSet.load(args.golden), get_settings(), args.quiet))


if __name__ == "__main__":
    raise SystemExit(main())
