"""Document pairs the citation graph joins at two hops and not at one: candidates for questions.

ADR-025 built multi-hop citation retrieval, measured it as a LOSS, and named the reason the
measurement could not have gone the other way: the 14 cross-document questions were written
from measured ONE-hop pairs, so no expectation in the corpus sits two hops apart. A fair test
of the second hop needs questions written from pairs that only the second hop reaches, and
this lists them.

It asks the shipped port rather than Cypher of its own (`CitationSearch.related_documents`
at `max_hops` 1 and 2, difference taken), so the pairs are exactly what the retriever would
reach and not what a hand-written query thinks it would. Unordered pairs: `a <-> b` once.

**A pair here is NOT by itself a 2-hop question (ADR-033), and the tool says so because I
read it the other way first.** The expansion is seeded on dense's best DOCUMENTS, so the second
hop is redundant whenever a seed is already one hop from the far document. Measured on this
graph: **all 53 pairs are bridged by an ingested document**, a median of 4 of them, so for every
pair there is a seed set that makes the second hop earn nothing - and `CITATION_SEED_DOCUMENTS`
is 3. Screen a candidate with `evaluation.hop_probe` before it costs a single call.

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


def bridges(pair: frozenset[str], one_hop: dict[str, set[str]]) -> set[str]:
    """Ingested documents C with a <-> C and C <-> b, both at one hop.

    These are what makes a two-hop-only pair useless as a question on its own: the citation
    expansion seeds on documents, so a seed that is one of these reaches the far document in
    ONE hop and the second hop adds nothing (ADR-033).
    """
    a, b = sorted(pair)
    return {c for c, reach in one_hop.items() if a in reach and b in reach} - {a, b}


def one_hop_reach(store: Neo4jGraphStore, doc_ids: list[str],
                  tenant_id: str) -> dict[str, set[str]]:
    return {d: {r[0] for r in store.related_documents([d], tenant_id, limit=REACH_LIMIT,
                                                      max_hops=1)}
            for d in doc_ids}


def bridge_summary(pairs: set[frozenset[str]], one_hop: dict[str, set[str]]) -> str:
    """One line, because the count alone is what misled me: 53 pairs sounds like 53 questions."""
    counts = sorted(len(bridges(pair, one_hop)) for pair in pairs)
    if not counts:
        return "no pairs, so no bridges"
    bridged = sum(1 for c in counts if c)
    median = counts[len(counts) // 2]
    return (f"bridged by an ingested document: {bridged} of {len(counts)} "
            f"(bridges per pair: min {counts[0]}, median {median}, max {counts[-1]}). "
            f"A pair whose bridge dense can seed on does NOT test the second hop - "
            f"screen with evaluation.hop_probe (ADR-033).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    settings = get_settings()
    names = asyncio.run(filenames(settings))
    store = Neo4jGraphStore()
    pairs = only_at_two_hops(store, sorted(names), settings.DEFAULT_TENANT_ID)

    named = sorted(tuple(sorted(names.get(d, d) for d in pair)) for pair in pairs)
    lines = [f"{len(names)} documents · {len(named)} unordered pairs reachable at two hops "
             f"and NOT at one", ""]
    lines.append(bridge_summary(pairs, one_hop_reach(store, sorted(names),
                                                     settings.DEFAULT_TENANT_ID)))
    lines.append("")
    lines += [f"{a} <-> {b}" for a, b in named]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
