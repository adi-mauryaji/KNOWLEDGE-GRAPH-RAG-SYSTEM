"""Score the ANSWER on the golden set: `python -m evaluation.answer_run` from backend/.

`evaluation.run` scores retrieval and costs nothing. This runs the whole production path -
`ChatService.answer_query`, the same call the API makes - so it DOES spend LLM calls: one per
question to answer, plus two per question to judge unless `--no-judge` is given. On the Gemini
free tier that is Rs 0 and rate-limited, which is what `--rpm` paces.

What it measures, and why the two halves are reported apart:

  evidence  deterministic, no judge. Of the passages the golden set names, how many reached the
            answer's context (`retr`) and how many the answer actually CITED (`cited`). The gap
            is `ignored`: passages the model was handed and did not use. ADR-022 closed the
            retrieval and reranking levers and named LLM-level answer assembly as one of the
            shapes still untried; this column is how that claim becomes a number.

  judged    faithfulness and answer relevancy, model-graded (ADR-003 item 9). The judge is the
            same model family that wrote the answer, so it is likelier to accept that answer's
            reasoning than an independent grader would. Treat these as a signal whose CHANGES
            mean more than their level, never as ground truth. An unparseable judge scores None
            and is counted as unjudged, not as a failure.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import ValidationError

from bootstrap import build_retrieval_stack
from core.llm_retry import acall_with_retry
from core.rate_limiter import RateLimiter
from evaluation.answer_metrics import AnswerJudge, EvidenceUse, evidence_use
from evaluation.golden_set import DEFAULT_PATH, GoldenQuestion, GoldenSet
from llm.llm_factory import get_llm
from services.chat_service import NO_ANSWER, ChatService
from utils.config import get_settings

_REFUSALS = (NO_ANSWER.lower(), "don't have enough information", "do not have enough information")


@dataclass
class QuestionResult:
    question_id: str
    spans_documents: int
    refused: bool
    elapsed_ms: float
    evidence: EvidenceUse
    citation_ok: bool
    out_of_range: list[int]
    weak_support: list[int]
    uncited_sentences: int
    # Tagged `control` in the golden set: a question nothing can answer, where refusing is right.
    control: bool = False
    faithfulness: float | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    relevancy: float | None = None
    answer: str = ""


def _mean(values: list[float]) -> float | None:
    """None, not 0.0, when nothing scored: an absent measure is not a failing one."""
    return sum(values) / len(values) if values else None


def _is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(marker in low for marker in _REFUSALS)


async def score_question(service: ChatService, question: GoldenQuestion,
                         judge: AnswerJudge | None, top_k: int, tenant_id: str,
                         limiter: RateLimiter, retries: int, max_wait: float) -> QuestionResult:
    # The ANSWER is paced by the same limiter as the judge, and against the same quota: three
    # calls a question, all three spaced. Pacing only the judge's two was what made a run die.
    # The timer is INSIDE the paced call, so `elapsed_ms` is the system's latency and not the
    # limiter's wait: a run at 15 rpm sleeps up to 4 s a call, and timing around that reported
    # 9792 ms a question for a system that answers in 6380.
    timed: dict[str, float] = {}

    async def answer():
        started = time.perf_counter()
        try:
            return await service.answer_query(query=question.question, tenant_id=tenant_id,
                                              doc_ids=question.doc_ids, top_k=top_k)
        finally:
            timed["ms"] = (time.perf_counter() - started) * 1000

    result = await acall_with_retry(answer, limiter=limiter, retries=retries,
                                    max_wait=max_wait, label="answer")
    elapsed = timed["ms"]

    report = result.citation_report
    # `result.chunks` is now what the PROMPT held, so an expectation whose chunk the context
    # budget dropped counts as not-in-context, which is what it was.
    use = evidence_use(question, result.chunks, report)
    scored = QuestionResult(
        question_id=question.id, spans_documents=question.spans_documents(),
        control="control" in question.tags,
        refused=_is_refusal(result.answer), elapsed_ms=elapsed, evidence=use,
        citation_ok=report.ok, out_of_range=report.out_of_range,
        weak_support=report.weak_support, uncited_sentences=len(report.uncited_sentences),
        answer=result.answer,
    )
    if judge is not None and result.chunks:
        scored.faithfulness, scored.unsupported_claims = await judge.faithfulness(
            answer=result.answer, context=result.context)
        scored.relevancy = await judge.relevancy(question=question.question, answer=result.answer)
    return scored


def summarise(results: list[QuestionResult]) -> dict:
    total = sum(r.evidence.total for r in results)
    retrieved = sum(r.evidence.retrieved for r in results)
    cited = sum(r.evidence.cited for r in results)
    cited_documents = sum(r.evidence.cited_documents for r in results)
    # A control asks something the golden set says nothing can answer, so refusing it IS the
    # right answer - and the relevancy judge, which asks whether the answer addresses the
    # question, scores that 0. Controls are reported on refusing instead. Their expectations
    # stay in the evidence rates, where an unreachable passage reads as a miss, as it does in
    # `evaluation/run.py`.
    controls = [r for r in results if r.control]
    judged = [r for r in results if not r.control]
    return {
        "questions": len(results),
        "expectations": total,
        "in_context": retrieved,
        "cited": cited,
        # Micro-averaged over expectations, so a question with three passages weighs three.
        "cited_of_expected": (cited / total) if total else None,
        "cited_of_in_context": (cited / retrieved) if retrieved else None,
        "ignored_in_context": retrieved - cited,
        # The same count at the weaker standard: the answer credited the expectation's
        # DOCUMENT, by its own marker or another of that document's chunks. The gap between
        # the two is attribution rather than comprehension, and it grows with the number of
        # near-duplicate passages in the context - which is exactly where ADR-027's lever
        # operated, so a wide arm must be read with both figures (ADR-030).
        "cited_documents": cited_documents,
        "cited_documents_of_in_context": (cited_documents / retrieved) if retrieved else None,
        "misattributed": cited_documents - cited,
        "refused": sum(1 for r in results if r.refused),
        "citation_ok": sum(1 for r in results if r.citation_ok),
        "invented_markers": sum(len(r.out_of_range) for r in results),
        "faithfulness": _mean([r.faithfulness for r in results if r.faithfulness is not None]),
        "faithfulness_judged": sum(1 for r in results if r.faithfulness is not None),
        "relevancy": _mean([r.relevancy for r in judged if r.relevancy is not None]),
        "relevancy_judged": sum(1 for r in judged if r.relevancy is not None),
        "controls": len(controls),
        "controls_refused": sum(1 for r in controls if r.refused),
        "ms_per_question": _mean([r.elapsed_ms for r in results]),
    }


def print_report(golden: GoldenSet, results: list[QuestionResult], summary: dict) -> None:
    print(f"\n{golden.name} · {len(results)} questions answered through the production path\n")
    head = f"{'question':44s}{'docs':>5s}{'expect':>7s}{'in-ctx':>7s}{'cited':>6s}{'+doc':>5s}{'faith':>7s}{'rel':>5s}{'cites':>7s}"
    print(head)
    for r in results:
        faith = "-" if r.faithfulness is None else f"{r.faithfulness:.2f}"
        rel = "-" if r.relevancy is None else f"{r.relevancy:.0f}"
        flags = "ok" if r.citation_ok else ",".join(
            filter(None, [f"bad{r.out_of_range}" if r.out_of_range else "",
                          f"weak{r.weak_support}" if r.weak_support else ""]))
        if r.refused:
            flags = "refused" if not r.control else "ctl-ok"
        # `+doc`: passages whose document the answer credited while missing the chosen
        # passage. Anything above 0 is the metric's artefact, not the model's failure.
        extra = f"+{r.evidence.misattributed}" if r.evidence.misattributed else "-"
        print(f"{r.question_id:44s}{r.spans_documents:5d}{r.evidence.total:7d}"
              f"{r.evidence.retrieved:7d}{r.evidence.cited:6d}{extra:>5s}"
              f"{faith:>7s}{rel:>5s}{flags:>7s}")

    s = summary
    def pct(v): return "-" if v is None else f"{v:.3f}"
    print(f"\nexpected passages {s['expectations']} · in context {s['in_context']} "
          f"· cited {s['cited']} · IGNORED in context {s['ignored_in_context']}")
    print(f"cited / expected {pct(s['cited_of_expected'])} "
          f"· cited / in-context {pct(s['cited_of_in_context'])}")
    print(f"right document, wrong passage {s['misattributed']} "
          f"· cited-at-document / in-context {pct(s['cited_documents_of_in_context'])}")
    print(f"faithfulness {pct(s['faithfulness'])} (judged {s['faithfulness_judged']}) "
          f"· relevancy {pct(s['relevancy'])} (judged {s['relevancy_judged']})")
    if s["controls"]:
        print(f"controls refused {s['controls_refused']}/{s['controls']} "
              f"· a control's right answer is a refusal, so it is kept out of relevancy")
    print(f"citation ok {s['citation_ok']}/{s['questions']} · invented markers "
          f"{s['invented_markers']} · refused {s['refused']} "
          f"· {s['ms_per_question']:.0f} ms a question")
    print("\nThe judge is the same model family that wrote the answers: its CHANGES carry more "
          "than its level.")


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        golden = GoldenSet.load(args.golden)
    except (FileNotFoundError, ValidationError) as e:
        raise SystemExit(f"could not load {args.golden}: {e}")

    questions = golden.questions[:args.limit] if args.limit else golden.questions
    tenant_id = args.tenant or golden.tenant_id or settings.DEFAULT_TENANT_ID

    stack = build_retrieval_stack(settings)
    # The stack's telemetry, so the service's own spans share a question's trace with the
    # retrieval stages. Without it a run traced retrieval and nothing after it.
    service = ChatService(stack.retriever, get_llm(), telemetry=stack.telemetry)
    # One limiter for the answers and the judge alike: one API key, one quota, one schedule.
    limiter = RateLimiter(args.rpm)
    retries, max_wait = settings.EXTRACTION_RETRIES, settings.EXTRACTION_RETRY_MAX_WAIT
    judge = None if args.no_judge else AnswerJudge(get_llm(), limiter, retries, max_wait)

    calls = len(questions) * (1 if args.no_judge else 3)
    if not args.quiet:
        print(f"{len(questions)} questions, top_k={args.top_k}, ~{calls} LLM calls at "
              f"{args.rpm} rpm -> about {calls / max(args.rpm, 1):.1f} min", file=sys.stderr)

    results = []
    for i, question in enumerate(questions, start=1):
        if not args.quiet:
            print(f"  [{i}/{len(questions)}] {question.id}", file=sys.stderr)
        results.append(await score_question(service, question, judge, args.top_k, tenant_id,
                                            limiter, retries, max_wait))

    summary = summarise(results)
    print_report(golden, results, summary)

    if args.json:
        args.json.write_text(json.dumps({
            "golden_set": {"name": golden.name, "path": str(args.golden),
                           "questions": len(questions)},
            "tenant_id": tenant_id,
            "knobs": {"top_k": args.top_k, "judge": not args.no_judge, "rpm": args.rpm,
                      # The context's ceiling belongs in the record: at top_k=10 it already
                      # dropped ranked chunks on 12 of 30 questions, so a run that does not
                      # state it cannot be compared with one at a different width.
                      "max_context_tokens": settings.MAX_CONTEXT_TOKENS,
                      "chat_model": settings.GEMINI_CHAT_MODEL,
                      "judge_is_the_same_model_family": not args.no_judge},
            "summary": summary,
            "questions": [asdict(r) for r in results],
        }, indent=2))
        print(f"\nwritten to {args.json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", type=Path, default=DEFAULT_PATH)
    # 10, not the API's 5: a cross-document question needs both of its passages in the context
    # before the answer can cite both, and at 5 the second is usually outside it.
    parser.add_argument("--top-k", type=int, default=10, help="chunks in the context (default 10)")
    parser.add_argument("--tenant", help="tenant to query (default: the golden set's)")
    parser.add_argument("--no-judge", action="store_true",
                        help="skip faithfulness and relevancy; still answers, so still 1 call a question")
    parser.add_argument("--limit", type=int, help="only the first N questions, for a smoke run")
    parser.add_argument("--rpm", type=int, default=get_settings().EXTRACTION_RPM,
                        help="requests a minute ceiling for the judge")
    parser.add_argument("--json", type=Path, help="write the full result here")
    parser.add_argument("--quiet", action="store_true")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
