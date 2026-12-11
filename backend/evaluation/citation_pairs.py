"""Document pairs the citation graph joins at two hops and not at one: candidates for questions.

ADR-025 built multi-hop citation retrieval, measured it as a LOSS, and named the reason the
measurement could not have gone the other way: the 14 cross-document questions were written
from measured ONE-hop pairs, so no expectation in the corpus sits two hops apart. A fair test
of the second hop needs questions written from pairs that only the second hop reaches, and
this lists them.

It asks the shipped port rather than Cypher of its own (`CitationSearch.related_documents`
at `max_hops` 1 and 2, difference taken), so the pairs are exactly what the retriever would
reach and not what a hand-written query thinks it would. Unordered pairs: `a <-> b` once.

Counting note, because the figures differ from ADR-025's: that entry counted **91 / +81 / +52**
document hops with a direct Cypher count, which is directed and includes both orders. This is
**unordered pairs reachable at two hops but not one**, through the port's own limits, and on
2026-12-10's graph it is **53**. Neither figure is wrong; they count different things, and a
question needs an unordered pair.

    python -m evaluation.citation_pairs
    python -m evaluation.citation_pairs --out evaluation/citation_pairs_2hop.txt

Needs Neo4j and Postgres. No embedding, no LLM call, Rs 0.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bootstrap import build_services                             # noqa: E402
from graph.neo4j_graph_store import Neo4jGraphStore              # noqa: E402
from utils.config import get_settings                            # noqa: E402

# Above the corpus's reach at either depth, so the difference is the graph's and not the limit's.
REACH_LIMIT = 100


async def filenames(settings) -> dict[str, str]:
    services = build_services(settings)
    try:
        documents = await services.ingestion.repository.list_for_tenant(
            settings.DEFAULT_TENANT_ID)
        return {d.doc_id: d.filename for d in documents}
    finally:
        await services.engine.dispose()


def only_at_two_hops(store: Neo4jGraphStore, doc_ids: list[str],
                     tenant_id: str) -> set[frozenset[str]]:
    def reach(hops: int) -> dict[str, set[str]]:
        return {d: {r[0] for r in store.related_documents([d], tenant_id, limit=REACH_LIMIT,
                                                          max_hops=hops)}
                for d in doc_ids}

    one, two = reach(1), reach(2)
    return {frozenset((d, other)) for d in doc_ids for other in two[d] - one[d]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    settings = get_settings()
    names = asyncio.run(filenames(settings))
    pairs = only_at_two_hops(Neo4jGraphStore(), sorted(names), settings.DEFAULT_TENANT_ID)

    named = sorted(tuple(sorted(names.get(d, d) for d in pair)) for pair in pairs)
    lines = [f"{len(names)} documents · {len(named)} unordered pairs reachable at two hops "
             f"and NOT at one", ""]
    lines += [f"{a} <-> {b}" for a, b in named]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
