"""Candidate scoring formulas for the graph retriever, compared without changing it.

`Neo4jGraphStore.search` decides a chunk's score, and before ADR-046 that score was
`sum(weight)` over the matched entities a chunk mentions - a full-text score on the entity's
NAME, which cannot see how much of the corpus that entity covers. This tool reads the raw
(entity, score, df, chunk) rows out of Neo4j once per question and then ranks them in
Python, so a dozen candidate formulas can be compared in one pass with no edit to the
production Cypher and no run costing anything (Rs 0, no LLM, no writes).

Why it exists as a tool and not a scratch script: the ADR-046 decision rests on rejecting
nine formulas, and a rejected lever is only durable if the next reader can re-measure it.
`evaluation/graph_scoring_sweep_2026-12-13.json` is this tool's output.

Each variant is a weight function over one (entity, chunk) row plus a tie-break:

  weight   what one matched entity contributes to one chunk it mentions
  break    how chunks on an equal score are ordered - `id` is the shipped uuid7, which is
           creation time, which is the order the PDFs happened to be uploaded in

The columns: recall/mrr/hit at `AT` over a pool of `POOL` (what `evaluation.run` uses),
`tied` the share of the pool sharing its score with another chunk, and `luck` how many
questions would score differently under the best ordering inside their tie groups.

    python -m evaluation.graph_scoring [--golden <set> ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Callable

from bootstrap import build_retrieval_stack
from evaluation.golden_set import GoldenQuestion, GoldenSet
from evaluation.graph_ties import TIE_EPSILON, tie_groups
from evaluation.metrics import score_ranking
from evaluation.run import DEFAULT_PATH
from graph.neo4j_client import get_neo4j_session
from graph.neo4j_graph_store import FULLTEXT_CANDIDATES, MAX_MATCHED_ENTITIES, lucene_query
from retrieval.hybrid_retriever import HybridRetriever
from utils.config import get_settings

AT = 10
POOL = HybridRetriever.pool_size(AT)

# The same entity selection the adapter makes, with df and the chunk's own mention count
# added. df is corpus-wide, exactly as the shipped query computes it.
RAW = """
CYPHER 25
MATCH (e:Entity)
SEARCH e IN (FULLTEXT INDEX entity_name_fulltext FOR $lucene LIMIT $search_limit) SCORE AS score
WHERE e.tenantId = $tenant_id
WITH e, score ORDER BY score DESC LIMIT $max_entities
MATCH (c:Chunk)-[:MENTIONS]->(e)
WHERE $doc_ids IS NULL OR c.documentId IN $doc_ids
RETURN elementId(e) AS eid, e.name AS name, score,
       COUNT { (:Chunk)-[:MENTIONS]->(e) } AS df,
       c.id AS chunk_id, COUNT { (c)-[:MENTIONS]->(:Entity) } AS chunk_mentions
"""

Weight = Callable[[dict, int], float]


def _idf(row: dict, corpus: int) -> float:
    return row["score"] * math.log(1 + corpus / row["df"])


# label -> (weight, tie-break). Measured 2026-12-13 on the 44-document corpus; the verdicts
# are in ADR-046, and "SHIPPED" marks the one the adapter now implements.
VARIANTS: dict[str, tuple[Weight, str]] = {
    "A  sum(weight), id            (the pre-046 formula)": (lambda r, n: r["score"], "id"),
    "B  * log(1+N/df), id          SHIPPED":               (_idf, "id"),
    "F  / log(e+df), id":           (lambda r, n: r["score"] / math.log(math.e + r["df"]), "id"),
    "G  / sqrt(df), id":            (lambda r, n: r["score"] / math.sqrt(r["df"]), "id"),
    "C  sum(weight), coverage":     (lambda r, n: r["score"], "coverage"),
    "E  * log(1+N/df), coverage":   (_idf, "coverage"),
    "D  * log(1+N/df) / mentions, id": (
        lambda r, n: _idf(r, n) / max(1, r["chunk_mentions"]), "id"),
    "H  / log(e+df), coverage":     (lambda r, n: r["score"] / math.log(math.e + r["df"]), "coverage"),
    "J  * log(1+N/df), specificity":   (_idf, "specificity"),
    "K  * log(1+N/df), specificity+coverage": (_idf, "specificity+coverage"),
    "L  sum(weight), specificity":  (lambda r, n: r["score"], "specificity"),
}

BREAKS: dict[str, Callable[[dict, dict, dict], Callable[[str], tuple]]] = {
    "id": lambda agg, cover, mentions: lambda c: (-agg[c], c),
    "coverage": lambda agg, cover, mentions: lambda c: (-agg[c], -cover[c], c),
    "specificity": lambda agg, cover, mentions: lambda c: (-agg[c], mentions[c], c),
    "specificity+coverage": lambda agg, cover, mentions: lambda c: (-agg[c], mentions[c], -cover[c], c),
}


def rows_for(question: GoldenQuestion, tenant_id: str) -> list[dict]:
    with get_neo4j_session() as session:
        return session.run(RAW, lucene=lucene_query(question.question), tenant_id=tenant_id,
                           doc_ids=question.doc_ids or None,
                           max_entities=MAX_MATCHED_ENTITIES,
                           search_limit=FULLTEXT_CANDIDATES).data()


def aggregate(rows: list[dict], weight: Weight, corpus: int) -> tuple[dict, dict, dict]:
    agg: dict[str, float] = {}
    cover: dict[str, set[str]] = {}
    mentions: dict[str, int] = {}
    for row in rows:
        cid = row["chunk_id"]
        agg[cid] = agg.get(cid, 0.0) + weight(row, corpus)
        cover.setdefault(cid, set()).add(row["eid"])
        mentions[cid] = row["chunk_mentions"]
    return agg, {c: len(v) for c, v in cover.items()}, mentions


def score_variant(golden: GoldenSet, raw: dict[str, list[dict]], corpus: int,
                  weight: Weight, break_name: str, index) -> dict:
    recalls, mrrs, hits, tied, total, luck = [], [], [], 0, 0, 0
    for question in golden.questions:
        agg, cover, mentions = aggregate(raw[question.id], weight, corpus)
        ordered = sorted(agg, key=BREAKS[break_name](agg, cover, mentions))[:POOL]
        by_id = {c.chunk_id: c for c in index.fetch_by_ids(ordered)}
        matches = [frozenset(i for i, e in enumerate(question.relevant)
                             if (chunk := by_id.get(cid)) is not None and e.matches(chunk))
                   for cid in ordered]
        shipped = score_ranking(matches, len(question.relevant), AT)
        recalls.append(shipped.recall)
        mrrs.append(shipped.mrr)
        hits.append(shipped.hit)
        groups = tie_groups([agg[c] for c in ordered])
        tied += sum(len(g) for g in groups if len(g) > 1)
        total += len(ordered)
        best = [m for g in groups for m in sorted((matches[i] for i in g), key=lambda m: not m)]
        if score_ranking(best, len(question.relevant), AT).recall - shipped.recall > TIE_EPSILON:
            luck += 1
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {f"recall{AT}": mean(recalls), f"mrr{AT}": mean(mrrs), f"hit{AT}": mean(hits),
            "tied_share": tied / total if total else 0.0, "questions_decided_by_luck": luck}


def run_set(path: Path, tenant: str | None) -> dict:
    settings = get_settings()
    golden = GoldenSet.load(path)
    tenant_id = tenant or golden.tenant_id or settings.DEFAULT_TENANT_ID
    stack = build_retrieval_stack(settings)
    with get_neo4j_session() as session:
        counted = session.run("MATCH (c:Chunk {tenantId: $t}) RETURN count(c) AS n",
                              t=tenant_id).single()
    corpus = counted["n"] if counted else 0
    if not corpus:
        raise SystemExit(f"no chunks for tenant {tenant_id} in Neo4j: ingest the corpus first")
    raw = {q.id: rows_for(q, tenant_id) for q in golden.questions}

    print(f"\n{golden.name}: {len(golden.questions)} questions, pool {POOL}, "
          f"scored at {AT}, corpus {corpus} chunks\n")
    print(f"{'variant':52s} {'recall':>7s} {'mrr':>7s} {'hit':>7s} {'tied':>7s} {'luck':>5s}")
    out = {}
    for label, (weight, break_name) in VARIANTS.items():
        r = score_variant(golden, raw, corpus, weight, break_name, stack.vector_index)
        out[label] = r
        print(f"{label:52s} {r[f'recall{AT}']:7.3f} {r[f'mrr{AT}']:7.3f} {r[f'hit{AT}']:7.3f} "
              f"{r['tied_share']:7.3f} {r['questions_decided_by_luck']:5d}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", type=Path, nargs="+", default=[DEFAULT_PATH],
                        help=f"golden sets to sweep (default {DEFAULT_PATH.name})")
    parser.add_argument("--tenant", help="tenant to query (default: the set's, else DEFAULT_TENANT_ID)")
    parser.add_argument("--json", type=Path, help="write every variant's figures to this file")
    args = parser.parse_args(argv)

    results = {str(path): run_set(path, args.tenant) for path in args.golden}
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
