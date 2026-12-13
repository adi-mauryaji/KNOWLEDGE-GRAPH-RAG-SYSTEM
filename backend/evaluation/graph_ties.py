"""How much of the graph retriever's ranking is a coin toss, and what that costs.

`graph_diagnostics` answers "is there anything in the graph to rank" (D1-D8). This answers
the next question: of what the graph DOES return, how much is actually ranked?

`Neo4jGraphStore.search` scores a chunk by `sum(weight)` over the matched entities it
mentions and orders by `score DESC, chunk_id`. `chunk_id` is a uuid7, so it is creation
time: every tie is broken by INGESTION ORDER, which is not a relevance signal. 68% of this
corpus's entities sit in exactly one chunk, so most chunks score from a single entity's
full-text score, and two entities matching the same question word with the same name length
score identically. The result is large tie groups decided by which PDF was uploaded first.

This tool measures three things, with no LLM call and no writes (Rs 0, repeatable):

  ties    the share of returned chunks whose score is shared with another returned chunk
  bound   recall@`at` under the WORST, SHIPPED and BEST ordering inside each tie group - the
          shipped figure is luck somewhere between the other two, and the spread is the
          cost the tie-break carries
  spread  distinct scores per question, so a question returning 10 chunks at 2 scores is
          visible rather than averaged away

The graph is asked for `pool_size(at)` chunks, exactly as `evaluation.run` asks it, and
scored at `at`. That matters: recall@10 over a list of 10 is the same whatever the order,
so a bound can only be read on the pool the retriever actually fetches - 40 at k=10 - where
reordering a tie group can carry a passage into or out of the top ten.

The bound reuses `Expectation.matches` and `metrics.score_ranking`, so it scores passages
exactly as `evaluation.run` does and cannot drift from the shipped numbers.

    python -m evaluation.graph_ties [--golden <set>] [--top-k 10] [--json out.json]

Gate, fixed BEFORE the change that this tool exists to judge (2026-12-13, ADR-046). The
recorded 2026-12-12 baseline on the GLiNER graph is tied share 0.767 (30-q) and 0.729
(cross-doc), with 30/30 and 14/14 questions affected:

  G1  tied share            < 0.40 on BOTH sets          (the claim: ties must fall)
  G2  shipped recall@at     >= the baseline's shipped     (do no harm to the graph row)
  G3  worst-case recall@at  >= the baseline's shipped     (what is left to luck cannot cost
                                                           more than today's luck already
                                                           gives)

`--baseline <an earlier --json>` is how G2/G3 are meant to be read, so the gate is
arithmetic: run this tool before the change, keep the JSON, pass it after. RECORDED below
is only a fallback, and its figures were taken at top_k=10 rather than at pool depth.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from bootstrap import build_retrieval_stack
from core.ports import GraphSearch, VectorIndex
from evaluation.golden_set import GoldenQuestion, GoldenSet
from evaluation.metrics import score_ranking
from evaluation.run import DEFAULT_PATH
from retrieval.hybrid_retriever import HybridRetriever
from utils.config import get_settings

# --- gate, fixed before the measurement (see the module docstring) ---------------------
T_TIED_SHARE = 0.40
# The pre-ADR-046 rows at pool depth, kept so a run with no --baseline still has a verdict.
# `graph_ties_2026-12-13_before.json` in this directory is the same measurement as a file.
RECORDED = {
    "golden_set.json": {"tied_share": 0.912, "shipped": 0.483},
    "golden_set_corpus.json": {"tied_share": 0.877, "shipped": 0.071},
}
TIE_EPSILON = 1e-9  # two float scores this close are the same score


@dataclass(frozen=True)
class QuestionTies:
    """One question's graph list, and what the tie-break is deciding in it."""
    id: str
    returned: int
    distinct_scores: int
    tied: int               # chunks sharing their score with another returned chunk
    largest_group: int
    expected: int
    recall_worst: float
    recall_shipped: float
    recall_best: float

    @property
    def decided_by_luck(self) -> bool:
        return self.recall_worst != self.recall_best


def tie_groups(scores: list[float]) -> list[list[int]]:
    """Ranks grouped by equal score, in the order returned.

    Equality is by `TIE_EPSILON` rather than `==` because the scores are sums of floats:
    two chunks reached by the same entity can differ in the last bit and still be one tie
    group for every purpose that matters.
    """
    groups: list[list[int]] = []
    for i, s in enumerate(scores):
        if groups and abs(s - scores[groups[-1][0]]) <= TIE_EPSILON:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def reorder(matches: list[frozenset[int]], groups: list[list[int]],
            relevant_first: bool) -> list[frozenset[int]]:
    """The same list with each tie group sorted by relevance - the best or worst luck."""
    out: list[frozenset[int]] = []
    for group in groups:
        ranked = sorted((matches[i] for i in group), key=lambda m: not m if relevant_first else bool(m))
        out.extend(ranked)
    return out


def measure_question(q: GoldenQuestion, chunk_ids: list[str], scores: list[float],
                     matches: list[frozenset[int]], k: int) -> QuestionTies:
    groups = tie_groups(scores)
    tied = sum(len(g) for g in groups if len(g) > 1)
    return QuestionTies(
        id=q.id,
        returned=len(chunk_ids),
        distinct_scores=len(groups),
        tied=tied,
        largest_group=max((len(g) for g in groups), default=0),
        expected=len(q.relevant),
        recall_worst=score_ranking(reorder(matches, groups, False), len(q.relevant), k).recall,
        recall_shipped=score_ranking(matches, len(q.relevant), k).recall,
        recall_best=score_ranking(reorder(matches, groups, True), len(q.relevant), k).recall,
    )


def graph_ranking(q: GoldenQuestion, graph: GraphSearch, index: VectorIndex,
                  tenant_id: str, top_k: int) -> tuple[list[str], list[float], list[frozenset[int]]]:
    """The graph list for one question, hydrated and scored against its expectations."""
    hits = graph.search(q.question, top_k, q.doc_ids, tenant_id)
    chunk_ids = [cid for cid, _ in hits]
    by_id = {c.chunk_id: c for c in index.fetch_by_ids(chunk_ids)}
    matches = []
    for cid in chunk_ids:
        chunk = by_id.get(cid)
        matches.append(frozenset(
            i for i, e in enumerate(q.relevant) if chunk is not None and e.matches(chunk)))
    return chunk_ids, [s for _, s in hits], matches


def summarise(rows: list[QuestionTies], k: int) -> dict:
    returned = sum(r.returned for r in rows) or 1
    n = len(rows) or 1
    return {
        "k": k,
        "questions": len(rows),
        "chunks_returned": sum(r.returned for r in rows),
        "tied_share": sum(r.tied for r in rows) / returned,
        "questions_with_a_tie": sum(1 for r in rows if r.tied),
        "questions_decided_by_luck": sum(1 for r in rows if r.decided_by_luck),
        "largest_tie_group": max((r.largest_group for r in rows), default=0),
        "median_distinct_scores": sorted(r.distinct_scores for r in rows)[len(rows) // 2] if rows else 0,
        f"recall{k}_worst": sum(r.recall_worst for r in rows) / n,
        f"recall{k}_shipped": sum(r.recall_shipped for r in rows) / n,
        f"recall{k}_best": sum(r.recall_best for r in rows) / n,
    }


def verdict(summary: dict, baseline: dict, k: int) -> list[tuple[str, bool, str]]:
    """G1-G3 as booleans, so the gate is arithmetic."""
    shipped, worst = summary[f"recall{k}_shipped"], summary[f"recall{k}_worst"]
    return [
        ("G1 tied share < %.2f" % T_TIED_SHARE, summary["tied_share"] < T_TIED_SHARE,
         f"{summary['tied_share']:.3f} (baseline {baseline['tied_share']:.3f})"),
        (f"G2 shipped recall@{k} >= baseline", shipped >= baseline["shipped"] - TIE_EPSILON,
         f"{shipped:.3f} (baseline {baseline['shipped']:.3f})"),
        (f"G3 worst-case recall@{k} >= baseline shipped", worst >= baseline["shipped"] - TIE_EPSILON,
         f"{worst:.3f} (baseline {baseline['shipped']:.3f})"),
    ]


def format_report(golden: GoldenSet, rows: list[QuestionTies], summary: dict,
                  checks: list[tuple[str, bool, str]], k: int) -> str:
    out = [f"{golden.name}: {summary['questions']} questions, "
           f"{summary['chunks_returned']} chunks returned by the graph at pool={summary['pool']}, "
           f"scored at k={k}",
           "",
           f"  tied share                {summary['tied_share']:.3f} "
           f"({sum(r.tied for r in rows)} of {summary['chunks_returned']} chunks)",
           f"  questions with a tie      {summary['questions_with_a_tie']} of {summary['questions']}",
           f"  questions decided by luck {summary['questions_decided_by_luck']} of {summary['questions']}"
           "   (worst and best orderings score differently)",
           f"  largest tie group         {summary['largest_tie_group']}",
           f"  median distinct scores    {summary['median_distinct_scores']} per question",
           "",
           f"  recall@{k}  worst {summary[f'recall{k}_worst']:.3f} | "
           f"shipped {summary[f'recall{k}_shipped']:.3f} | best {summary[f'recall{k}_best']:.3f}",
           ""]
    luck = [r for r in rows if r.decided_by_luck]
    if luck:
        out.append("  decided by the tie-break: " + ", ".join(
            f"{r.id} ({r.recall_worst:.2f}-{r.recall_best:.2f})" for r in luck))
        out.append("")
    for name, ok, detail in checks:
        out.append(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return "\n".join(out)


async def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", type=Path, default=DEFAULT_PATH,
                        help=f"golden set JSON (default {DEFAULT_PATH.name})")
    parser.add_argument("--at", type=int, default=10,
                        help="cutoff to score recall at (default 10, the shipped slot count)")
    parser.add_argument("--pool", type=int,
                        help="how many chunks to ask the graph for (default: pool_size(at), 40 at k=10)")
    parser.add_argument("--tenant", help="tenant to query (default: the golden set's, else DEFAULT_TENANT_ID)")
    parser.add_argument("--baseline", type=Path,
                        help="an earlier --json run to read G2/G3 against, instead of the recorded row")
    parser.add_argument("--json", type=Path, help="write the full result to this file")
    args = parser.parse_args(argv)

    golden = GoldenSet.load(args.golden)
    tenant_id = args.tenant or golden.tenant_id or settings.DEFAULT_TENANT_ID
    stack = build_retrieval_stack(settings)

    pool = args.pool or HybridRetriever.pool_size(args.at)
    rows = [measure_question(q, *graph_ranking(q, stack.graph_store, stack.vector_index,
                                               tenant_id, pool), k=args.at)
            for q in golden.questions]
    summary = summarise(rows, args.at)
    summary["pool"] = pool

    if args.baseline:
        earlier = json.loads(args.baseline.read_text(encoding="utf-8"))["summary"]
        baseline = {"tied_share": earlier["tied_share"], "shipped": earlier[f"recall{args.at}_shipped"]}
    else:
        baseline = RECORDED.get(args.golden.name, {"tied_share": 1.0, "shipped": 0.0})
    checks = verdict(summary, baseline, args.at)

    print(format_report(golden, rows, summary, checks, args.at))
    if args.json:
        args.json.write_text(json.dumps({
            "golden_set": str(args.golden), "tenant": tenant_id, "at": args.at, "pool": pool,
            "summary": summary, "baseline": baseline,
            "gate": [{"check": c, "pass": ok, "detail": d} for c, ok, d in checks],
            "questions": [asdict(r) for r in rows],
        }, indent=2), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
