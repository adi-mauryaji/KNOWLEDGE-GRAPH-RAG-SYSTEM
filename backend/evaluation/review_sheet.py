"""The golden sets as a review sheet, so the human's open Phase 2 item is one sitting's work.

Every number this project reports rests on expectations a model wrote (ADR-012, ADR-015), and
the ROADMAP has carried "review the golden sets question by question" as the human's item since
then. Reading two JSON files question by question is the reason it has not happened: the
question, its expectations, what retrieval did with them and what the model actually answered
live in three different files.

So this joins them. For each question: the expectations as written, whether retrieval reached
each one, whether the answer cited it, and the answer itself - because the case worth catching
is the one where the metric says MISS and the answer is right anyway (`x08`, ADR-027), and the
one where the expectation is phrased in a way no honest retrieval could match.

Reads only recorded runs. No LLM call, no quota, Rs 0.

    python -m evaluation.review_sheet                     # writes evaluation/GOLDEN_SET_REVIEW.md
    python -m evaluation.review_sheet --out /tmp/x.md
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent

# The runs the sheet reads. Named explicitly rather than globbed for "latest", because a review
# has to say which configuration it is reviewing, and a new run must not silently change it.
SETS = [
    {
        "title": "Cross-document set · 14 questions",
        "golden": "golden_set_corpus.json",
        "retrieval": "eval_2026-12-10_slots_corpus.json",
        "answer": "answer_2026-12-10_corpus.json",
        "why": ("Written from measured one-hop citation pairs (ADR-015). These are the questions "
                "that need two documents, and the set every quality claim since 2026-12-08 rests on."),
    },
    {
        "title": "Single-document set · 30 questions",
        "golden": "golden_set.json",
        "retrieval": "eval_2026-12-10_chunk390_old30.json",
        "answer": "answer_2026-12-10_old30.json",
        "why": ("Claude-written over the three Digital Twin papers (ADR-012). `q16` names a `doc_id` "
                "that changes on any re-upload, and `q17-control-unanswerable` MUST keep scoring nothing."),
    },
]

RERANKED = "rerank"            # the row that ships; the primitive rows are diagnostics


@dataclass
class QuestionView:
    """One question, joined across the golden set and the two recorded runs."""
    id: str
    question: str
    tags: list[str]
    notes: str
    expectations: list[dict]
    found_indices: set[int]          # expectation indices retrieval reached, reranked row
    max_k: int
    in_context: int | None
    cited: int | None
    uncited: list[str]
    refused: bool | None
    control: bool
    answer: str


def load(name: str) -> dict:
    path = HERE / name
    if not path.exists():
        raise SystemExit(f"missing run: {path}")
    return json.loads(path.read_text())


def shipped_row(retrieval: dict) -> dict:
    rows = [s for s in retrieval["strategies"] if RERANKED in s["strategy"]]
    if not rows:
        raise SystemExit(f"no reranked row in the retrieval run: this sheet reviews what ships")
    return rows[-1]


def build(spec: dict) -> tuple[list[QuestionView], dict]:
    golden = load(spec["golden"])
    retrieval = load(spec["retrieval"])
    answer = load(spec["answer"])

    row = shipped_row(retrieval)
    found = {q["question_id"]: set(q["found"]) for q in row["questions"]}
    max_k = max(int(k) for k in row["averages"])
    answers = {q["question_id"]: q for q in answer["questions"]}

    views = []
    for q in golden["questions"]:
        a = answers.get(q["id"], {})
        evidence = a.get("evidence", {})
        views.append(QuestionView(
            id=q["id"], question=q["question"], tags=q.get("tags", []), notes=q.get("notes", ""),
            expectations=q["relevant"],
            found_indices=found.get(q["id"], set()), max_k=max_k,
            in_context=evidence.get("retrieved"), cited=evidence.get("cited"),
            uncited=evidence.get("uncited", []),
            refused=a.get("refused"), control=bool(a.get("control")),
            answer=(a.get("answer") or "").strip(),
        ))
    return views, {"retrieval": retrieval, "answer": answer, "row": row["strategy"]}


def expectation_line(index: int, exp: dict, view: QuestionView) -> str:
    # Three shapes exist in the two sets: a filename, a raw `doc_id` (only `q16`, which the
    # ROADMAP flags because a re-upload changes it), and neither (the control question, whose
    # phrase is not supposed to be anywhere in the corpus).
    where = exp.get("filename") or (f"doc_id {exp['doc_id']}" if exp.get("doc_id")
                                    else "any document")
    if exp.get("page") is not None:
        where += f" p.{exp['page']}"
    phrases = " / ".join(f'"{p}"' for p in exp.get("must_contain", []))
    reached = "reached" if index in view.found_indices else "**NOT reached**"
    return f"  {index + 1}. `{where}` · {phrases} — retrieval: {reached} within top {view.max_k}"


def render(spec: dict, views: list[QuestionView], meta: dict) -> str:
    out = [f"## {spec['title']}", "", spec["why"], "",
           f"Runs read: retrieval `{spec['retrieval']}` (row `{meta['row']}`), "
           f"answers `{spec['answer']}` (knobs: "
           f"{json.dumps(meta['answer']['knobs'], sort_keys=True)}).", ""]

    totals = {"questions": len(views),
              "expectations": sum(len(v.expectations) for v in views),
              "reached": sum(len(v.found_indices) for v in views),
              "cited": sum(v.cited or 0 for v in views)}
    out += [f"**{totals['questions']} questions · {totals['expectations']} expectations · "
            f"{totals['reached']} reached by retrieval · {totals['cited']} cited in the answer.**", ""]

    for v in views:
        tags = " ".join(f"`{t}`" for t in v.tags)
        out += [f"### {v.id}", "", f"**Q:** {v.question}", f"\nTags: {tags}" if tags else ""]
        if v.notes:
            out += [f"\nSet author's note: {v.notes}"]
        out += ["", "Expectations as written:"]
        out += [expectation_line(i, e, v) for i, e in enumerate(v.expectations)]

        if v.in_context is None:
            out += ["", "_No answer-level record for this question in the run above._"]
        else:
            line = (f"\nAnswer level: **{v.in_context} of {len(v.expectations)} in context, "
                    f"{v.cited} cited**")
            if v.refused:
                line += " · the model REFUSED"
            if v.control:
                line += " · control question, refusing is the right answer"
            out += [line]
            for u in v.uncited:
                out += [f"  - in context and NOT cited: {u}"]
            if v.answer:
                body = v.answer.replace("\n", " ")[:600]
                out += ["", f"> {body}{'…' if len(v.answer) > 600 else ''}"]

        out += ["", "Your call: `[ ] fair as written` · `[ ] reword an expectation` · "
                    "`[ ] drop the question` · notes:", "", "---", ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "GOLDEN_SET_REVIEW.md"))
    args = ap.parse_args()

    parts = ["# Golden-set review sheet",
             "",
             "The human's open Phase 2 item (ROADMAP): review both golden sets question by "
             "question. A mis-stated expectation makes every number this project reports lie, "
             "and both sets were written by Claude (ADR-012, ADR-015).",
             "",
             "**What to look for, in order of how much damage it does:**",
             "",
             "1. An expectation whose `must_contain` phrase is not what the document actually "
             "says the answer is — the metric then scores a correct answer as a miss.",
             "2. A question that cannot be answered *as asked* from the corpus, yet is not "
             "marked as a control.",
             "3. A question answerable from ONE document while the set counts it as "
             "cross-document (or the reverse).",
             "4. An expectation whose phrase appears in many near-duplicate passages, so "
             "crediting one particular chunk is arbitrary (this is ADR-027's `x08`).",
             "",
             "Generated by `python -m evaluation.review_sheet` from recorded runs only — no LLM "
             "call, no quota.",
             ""]

    for spec in SETS:
        views, meta = build(spec)
        parts += [render(spec, views, meta), ""]

    out = Path(args.out)
    out.write_text("\n".join(parts))
    print(f"wrote {out} ({len(out.read_text().splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
