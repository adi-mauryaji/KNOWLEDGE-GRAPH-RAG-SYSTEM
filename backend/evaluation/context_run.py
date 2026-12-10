"""What the token ceiling costs the prompt, measured without an LLM call.

ADR-027 set `MAX_CONTEXT_TOKENS` to 4000 on cross-document evidence alone: its two
30-question arms died on the free tier's 500-requests-a-day cap (ADR-028), and that is the set
where the ceiling actually binds - 12 of 30 questions exceeded it. So the default rests on the
set where it never binds, which is the gap this closes as far as it can be closed for Rs 0.

An answer-level arm measures two things: whether the expected passage reaches the PROMPT, and
whether the model then cites it. The first needs no LLM. This measures it, and only the second
is owed to a quota reset.

The design makes the budget the only variable: retrieval runs ONCE per question with the
ceiling lifted, and every candidate budget is then applied to that same ranked list. Two arms
that re-retrieve cannot be compared this way - ADR-027 found that raising `top_k` also raises
`pool_size`, which changes what the reranker reads (its mechanism 1).

    python -m evaluation.context_run                                  # 30-question set
    python -m evaluation.context_run --golden evaluation/golden_set_corpus.json
    python -m evaluation.context_run --budgets 4000 8000 --out /tmp/ctx.json

Needs Qdrant and Neo4j up. ~3 s a question on this machine, all of it the cross-encoder.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bootstrap import build_retrieval_stack                      # noqa: E402
from evaluation.golden_set import GoldenSet                      # noqa: E402
from retrieval.context_builder import ContextBuilder             # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever          # noqa: E402
from utils.config import get_settings                            # noqa: E402

# Lifted far above any observed context so the ranked list reaches the builder whole; the
# arms below then truncate that one list. 2026-12-10's widest recorded context was 39 420
# characters, about 9900 estimated tokens.
UNCAPPED = 10 ** 9

DEFAULT_BUDGETS = [4000, 6000, 8000, 12000, 16000]


async def measure(retriever: HybridRetriever, golden: GoldenSet, top_k: int,
                  budgets: list[int], tenant_id: str, quiet: bool = True) -> dict:
    """The retriever is passed in so this is testable without Qdrant, Neo4j and a reranker."""
    # Keep the real builder to restore it, so this cannot leave a retriever it shares with
    # anything else holding a lifted ceiling.
    original = retriever.context_builder
    retriever.context_builder = ContextBuilder(UNCAPPED)

    per_question = []
    try:
        for i, question in enumerate(golden.questions, start=1):
            if not quiet:
                print(f"  [{i}/{len(golden.questions)}] {question.id}", file=sys.stderr)
            retrieval = await retriever.retrieve(question.question, top_k=top_k, doc_ids=None,
                                                 tenant_id=tenant_id)
            ranked = retrieval.chunks
            in_ranked = [e for e in question.relevant
                         if any(e.matches(c) for c in ranked)]

            arms = {}
            for budget in budgets:
                built = ContextBuilder(budget).build(ranked)
                in_prompt = [e for e in in_ranked if any(e.matches(c) for c in built.chunks)]
                arms[str(budget)] = {
                    "chunks_in_prompt": len(built.chunks),
                    "dropped": built.dropped,
                    "estimated_tokens": built.estimated_tokens,
                    "expectations_in_prompt": len(in_prompt),
                    # The passages the ceiling alone costs: retrieved, ranked, never shown.
                    "lost_to_the_ceiling": [e.describe() for e in in_ranked
                                            if e not in in_prompt],
                }
            per_question.append({
                "question_id": question.id,
                "expectations": len(question.relevant),
                "chunks_ranked": len(ranked),
                "expectations_in_ranked": len(in_ranked),
                "arms": arms,
            })
    finally:
        retriever.context_builder = original

    totals = {
        "questions": len(per_question),
        "expectations": sum(q["expectations"] for q in per_question),
        "expectations_in_ranked": sum(q["expectations_in_ranked"] for q in per_question),
        "arms": {
            str(b): {
                "expectations_in_prompt": sum(q["arms"][str(b)]["expectations_in_prompt"]
                                              for q in per_question),
                "questions_truncated": sum(1 for q in per_question
                                           if q["arms"][str(b)]["dropped"]),
                "chunks_dropped": sum(q["arms"][str(b)]["dropped"] for q in per_question),
            } for b in budgets
        },
    }
    return {"golden_set": {"name": golden.name, "questions": len(golden.questions)},
            "tenant_id": tenant_id,
            "knobs": {"top_k": top_k, "budgets": budgets, "llm_calls": 0},
            "totals": totals, "questions": per_question}


def report(result: dict) -> None:
    t = result["totals"]
    print(f"\n{t['questions']} questions · {t['expectations']} expectations · "
          f"{t['expectations_in_ranked']} in the ranked top {result['knobs']['top_k']}")
    print(f"\n{'budget':>8}  {'in prompt':>10}  {'lost to ceiling':>16}  "
          f"{'questions cut':>14}  {'chunks dropped':>15}")
    for budget, arm in t["arms"].items():
        lost = t["expectations_in_ranked"] - arm["expectations_in_prompt"]
        print(f"{budget:>8}  {arm['expectations_in_prompt']:>10}  {lost:>16}  "
              f"{arm['questions_truncated']:>14}  {arm['chunks_dropped']:>15}")
    widest = max(t["arms"], key=lambda b: int(b))
    gain = t["arms"][widest]["expectations_in_prompt"] - t["arms"][min(t["arms"], key=lambda b: int(b))]["expectations_in_prompt"]
    print(f"\nRaising the ceiling to {widest} puts {gain} more expected passage(s) in the "
          f"prompt. Whether the model CITES them needs an answer-level run (ADR-028: quota).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden", default="evaluation/golden_set.json")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    ap.add_argument("--tenant", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    try:
        golden = GoldenSet.load(args.golden)
    except (FileNotFoundError, ValidationError) as e:
        raise SystemExit(f"could not load {args.golden}: {e}")

    tenant_id = args.tenant or golden.tenant_id or get_settings().DEFAULT_TENANT_ID
    retriever = build_retrieval_stack(get_settings()).retriever
    result = asyncio.run(measure(retriever, golden, args.top_k, sorted(args.budgets),
                                 tenant_id, args.quiet))
    report(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
