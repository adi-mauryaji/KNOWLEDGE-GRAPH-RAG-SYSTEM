"""Re-score a recorded answer run under the document-level standard, without an LLM call.

ADR-024's `cited` asks whether the answer carried the marker of the passage the golden set
CHOSE. ADR-027 found the limit of that at `x08`: the answer was right, and the marker it
carried named a near-duplicate passage, so a correct answer was scored a miss - and the fall in
`cited / in-context` that ADR-027 measured is therefore partly attribution and not
comprehension. `evaluation/answer_metrics.py` now reports both standards, but every figure this
project has recorded predates that, and re-answering the questions would cost 90 generate calls
a set against a 500-a-day cap (ADR-028).

It does not have to. A run's answers are stored verbatim, and retrieval is deterministic: the
same query over the same index returns the same ranked list, so the marker-to-chunk mapping can
be rebuilt and the stored answer re-scored against it. No generate call, Rs 0.

That rests on determinism, so the determinism is CHECKED rather than assumed: every re-derived
strict figure must equal the one the run recorded. If any differs, the index has moved under the
run and the comparison is refused instead of reported.

    python -m evaluation.rescore evaluation/answer_2026-12-10_corpus.json
    python -m evaluation.rescore evaluation/answer_2026-12-10_slotsC_corpus.json --out x.json

Needs Qdrant and Neo4j up. ~3 s a question, all of it the cross-encoder.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bootstrap import build_retrieval_stack                      # noqa: E402
from evaluation.answer_metrics import evidence_use               # noqa: E402
from evaluation.golden_set import GoldenSet                      # noqa: E402
from retrieval.context_builder import ContextBuilder             # noqa: E402
from retrieval.hybrid_retriever import HybridRetriever           # noqa: E402
from core.text_match import normalise                           # noqa: E402
from services.citation_check import CitationChecker              # noqa: E402
from utils.config import get_settings                            # noqa: E402

# The runs recorded before `max_context_tokens` was a setting all ran at the value hardcoded
# in `ContextBuilder` at the time (ADR-027).
LEGACY_BUDGET = 4000

# Matched on a substring of the run's recorded `golden_set.name`, because the two sets name
# themselves differently from their filenames ("corpus cross-document v1", "Digital Twin
# papers ... draft v2") and a run must be re-scored against the set it actually used.
GOLDEN_FOR = {
    "cross-document": "golden_set_corpus.json",
    "Digital Twin papers": "golden_set.json",
}


def golden_path(run: dict, override: str | None) -> Path:
    if override:
        return Path(override)
    name = run["golden_set"]["name"]
    for known, filename in GOLDEN_FOR.items():
        if known in name:
            return Path(__file__).with_name(filename)
    raise SystemExit(f"cannot tell which golden set '{name}' is: pass --golden")


def _snippet(chunk, limit: int = 240) -> str:
    return " ".join(chunk.text.split())[:limit]


def _evidence(question, shown, report) -> list[dict]:
    """Per disagreement: the passage the set chose, and the sibling the answer credited."""
    cited = set(report.valid)
    out = []
    for expectation, document in zip(question.relevant, question.expectation_documents):
        positions = [i for i, c in enumerate(shown, start=1) if expectation.matches(c)]
        if not positions or cited.intersection(positions) or document is None:
            continue
        siblings = [i for i, c in enumerate(shown, start=1)
                    if i in cited and document in (c.doc_id, normalise(c.filename))]
        if not siblings:
            continue
        out.append({
            "expectation": expectation.describe(),
            "chosen_marker": positions[0],
            "chosen_text": _snippet(shown[positions[0] - 1]),
            "credited_marker": siblings[0],
            "credited_text": _snippet(shown[siblings[0] - 1]),
        })
    return out


async def rescore(retriever: HybridRetriever, golden: GoldenSet, run: dict,
                  tenant_id: str, quiet: bool, evidence: bool = False) -> dict:
    top_k = run["knobs"]["top_k"]
    budget = run["knobs"].get("max_context_tokens", LEGACY_BUDGET)
    retriever.context_builder = ContextBuilder(budget)
    checker = CitationChecker()
    recorded = {q["question_id"]: q for q in run["questions"]}

    rows, drift = [], []
    for i, question in enumerate(golden.questions, start=1):
        was = recorded.get(question.id)
        if was is None:
            continue
        if not quiet:
            print(f"  [{i}/{len(golden.questions)}] {question.id}", file=sys.stderr)

        retrieval = await retriever.retrieve(question.question, top_k=top_k, doc_ids=None,
                                             tenant_id=tenant_id)
        shown = retrieval.prompt_chunks
        report = checker.check(was["answer"], shown)
        use = evidence_use(question, shown, report)

        # The determinism check: the strict figures must reproduce what the run recorded.
        if (use.retrieved, use.cited) != (was["evidence"]["retrieved"], was["evidence"]["cited"]):
            drift.append({"question_id": question.id,
                          "recorded": [was["evidence"]["retrieved"], was["evidence"]["cited"]],
                          "rebuilt": [use.retrieved, use.cited]})
        rows.append({
            "question_id": question.id,
            "expectations": use.total,
            "in_context": use.retrieved,
            "cited": use.cited,
            "cited_documents": use.cited_documents,
            "misattributed": use.misattributed,
            "right_document_wrong_passage": use.misattributed_passages,
            # For each disagreement, the two chunks side by side. A count says the standards
            # disagree; only the text says whether the golden set picked one of several
            # passages that state the same thing, or the model credited the wrong thing.
            "evidence": _evidence(question, shown, report) if evidence else [],
        })
    return {"rows": rows, "drift": drift,
            "knobs": {"top_k": top_k, "max_context_tokens": budget, "llm_calls": 0}}


def report(result: dict, source: str) -> int:
    rows, drift = result["rows"], result["drift"]
    print(f"\n{source} · {len(rows)} questions re-scored at "
          f"top_k={result['knobs']['top_k']}, budget={result['knobs']['max_context_tokens']}, "
          f"0 LLM calls")

    if drift:
        print(f"\nREFUSED: retrieval no longer reproduces {len(drift)} of this run's recorded "
              f"figures, so the stored answers cannot be re-scored against it.")
        for d in drift[:5]:
            print(f"  {d['question_id']}: recorded in-context/cited {d['recorded']}, "
                  f"rebuilt {d['rebuilt']}")
        print("\nThe index has moved since the run (a re-ingest, a chunk-size change). "
              "Re-answer the set instead; this tool cannot stand in for that.")
        return 1

    in_context = sum(r["in_context"] for r in rows)
    cited = sum(r["cited"] for r in rows)
    at_document = sum(r["cited_documents"] for r in rows)
    print(f"determinism check PASSED: every strict figure reproduced\n")
    print(f"in context {in_context} · cited {cited} "
          f"({cited / in_context:.3f} of in-context)" if in_context else "in context 0")
    print(f"cited at document level {at_document} "
          f"({at_document / in_context:.3f} of in-context)" if in_context else "")
    print(f"right document, wrong passage: {at_document - cited}")

    affected = [r for r in rows if r["misattributed"]]
    if affected:
        print("\nthe questions the strict standard scores as ignored and the weaker one credits:")
        for r in affected:
            for passage in r["right_document_wrong_passage"]:
                print(f"  {r['question_id']}: {passage}")
    else:
        print("\nNo question changes verdict: on this run `cited` is not measuring "
              "attribution, and ADR-024's strict figure stands as recorded.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", help="a recorded answer_*.json")
    ap.add_argument("--golden", default=None, help="override the golden set the run names")
    ap.add_argument("--tenant", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--evidence", action="store_true",
                    help="record the chosen and credited chunks for each disagreement")
    args = ap.parse_args()

    run = json.loads(Path(args.run).read_text())
    golden = GoldenSet.load(golden_path(run, args.golden))
    tenant_id = args.tenant or run.get("tenant_id") or get_settings().DEFAULT_TENANT_ID

    retriever = build_retrieval_stack(get_settings()).retriever
    result = asyncio.run(rescore(retriever, golden, run, tenant_id, args.quiet,
                                 args.evidence))
    code = report(result, Path(args.run).name)
    if args.out and code == 0:
        Path(args.out).write_text(json.dumps({"source_run": Path(args.run).name, **result},
                                             indent=1))
        print(f"\nwrote {args.out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
