"""Turns an Evaluation into the table printed on the terminal and the JSON kept for comparison."""
from __future__ import annotations

from dataclasses import asdict

from evaluation.harness import Evaluation

_NAME_WIDTH = 22


def format_table(evaluation: Evaluation) -> str:
    """One row per strategy: recall at every cutoff, then MRR, hit rate, precision at the largest."""
    knobs, max_k = evaluation.knobs, evaluation.knobs.max_k
    lines = [
        f"golden set: {evaluation.golden.name} · {len(evaluation.golden.questions)} questions"
        f" · tenant {evaluation.tenant_id}",
        f"knobs: cutoffs {','.join(str(k) for k in knobs.cutoffs)} · pool {knobs.pool}"
        f" · min_score {knobs.min_score} · rrf k {','.join(str(k) for k in knobs.rrf_ks)}"
        f" · graph {'on' if knobs.use_graph else 'off'}"
        + (f" (weight {','.join(format(w, 'g') for w in knobs.graph_weights)})"
           if knobs.graph_weights != (1.0,) else "")
        + f" · reranker {evaluation.reranker}",
        "",
    ]
    cross_document = max((s.connection_questions for s in evaluation.strategies), default=0)
    header = "strategy".ljust(_NAME_WIDTH) + "".join(f"recall@{k}".rjust(10) for k in knobs.cutoffs)
    header += f"mrr@{max_k}".rjust(9) + f"hit@{max_k}".rjust(9) + f"p@{max_k}".rjust(9)
    if cross_document:
        header += f"conn@{max_k}".rjust(10)
    header += "reach".rjust(8) + "ms/q".rjust(8)
    lines.append(header)
    for strategy in evaluation.strategies:
        row = strategy.strategy.ljust(_NAME_WIDTH)
        row += "".join(f"{strategy.averages[k].recall:10.2f}" for k in knobs.cutoffs)
        top = strategy.averages[max_k]
        row += f"{top.mrr:9.2f}{top.hit:9.2f}{top.precision:9.2f}"
        if cross_document:
            connection = strategy.connection_averages.get(max_k)
            row += ("-" if connection is None else f"{connection:.2f}").rjust(10)
        row += str(strategy.beyond_pool_questions).rjust(8)
        row += f"{strategy.ms_per_question:8.1f}"
        lines.append(row)
    lines += [
        "",
        f"recall@k: of the passages a question expects, how many are in the top k. mrr@{max_k}: 1/rank of the"
        " first relevant chunk.",
        "ms/q: each retriever timed on its own (the API runs the three concurrently); a fused row times"
        " fusion, hydration and reranking.",
        "only the dense row is cut by min_score; BM25 and the graph are not. A +rerank row equal to its"
        " fused row means the reranker changed nothing.",
        f"reach: questions where an expected passage in the top {max_k} is one the dense, BM25 and graph"
        " lists did not hold AT ALL - a reach rather than a re-ranking of what was already there."
        " recall@k counts the two the same (ADR-021).",
    ]
    if cross_document:
        lines.append(
            f"conn@{max_k}: of the {cross_document} questions whose answer spans more than one document,"
            " the share where the top k reached EVERY one of them. Binary per question, never half:"
            " half a connection is no connection, which is what recall@k hides.")
    return "\n".join(lines)


def format_misses(evaluation: Evaluation) -> str:
    """The passages no strategy reached: usually a stale golden set or a document never ingested."""
    unreachable = evaluation.unreachable()
    if not unreachable:
        return f"every expected passage was found by at least one strategy within the top {evaluation.knobs.max_k}."
    by_id = {q.id: q for q in evaluation.golden.questions}
    lines = [f"passages no strategy found within the top {evaluation.knobs.max_k}:"]
    for question_id, indexes in unreachable.items():
        question = by_id[question_id]
        for index in indexes:
            lines.append(f"  {question_id} · {question.relevant[index].describe()}")
    return "\n".join(lines)


def format_document_reach(evaluation: Evaluation) -> str:
    """For each cross-document question, the documents no strategy retrieved at all.

    connection@k is strict - it wants a relevant passage from every document - so a 0.0 does
    not say which of two very different things went wrong. A document absent from every
    strategy's top k is a connection failure, and the thing a citation-aware hop exists to
    fix. A document that was retrieved while its expected passage was missed is a ranking
    problem inside a document that was already found.
    """
    max_k = evaluation.knobs.max_k
    lines: list[str] = []
    any_gap = False
    for question in evaluation.golden.questions:
        needed = {d for d in question.expectation_documents if d}
        if len(needed) < 2:
            continue
        reached: set[str] = set()
        for strategy in evaluation.strategies:
            for scored in strategy.questions:
                if scored.question_id == question.id:
                    reached |= set(scored.documents_reached)
        missing = sorted(needed - reached)
        if missing:
            any_gap = True
            lines.append(f"  {question.id} · never retrieved {len(missing)} of "
                         f"{len(needed)}: {', '.join(missing)}")
        else:
            lines.append(f"  {question.id} · all {len(needed)} documents retrieved; "
                         "the expected passages are what was missed")
    if not lines:
        return ""
    head = ("documents a cross-document question needs, against what any strategy retrieved "
            f"within the top {max_k}:")
    if not any_gap:
        lines.append("  every needed document was retrieved by some strategy: "
                     "no connection here is out of reach.")
    return head + "\n" + "\n".join(lines)


def format_per_question(evaluation: Evaluation) -> str:
    max_k = evaluation.knobs.max_k
    lines = []
    for question in evaluation.golden.questions:
        lines.append(f'{question.id} "{question.question}" ({len(question.relevant)} expected)')
        for strategy in evaluation.strategies:
            for scored in strategy.questions:
                if scored.question_id != question.id:
                    continue
                score = scored.scores[max_k]
                lines.append(f"  {strategy.strategy.ljust(_NAME_WIDTH)}"
                             f"recall@{max_k} {score.recall:.2f}  mrr {score.mrr:.2f}"
                             f"  retrieved {scored.retrieved}")
    return "\n".join(lines)


def as_json(evaluation: Evaluation, golden_path: str) -> dict:
    """Keep a run next to the commit it scored: the numbers a later change is compared against."""
    return {
        "golden_set": {"name": evaluation.golden.name, "path": golden_path,
                       "questions": len(evaluation.golden.questions)},
        "tenant_id": evaluation.tenant_id,
        "reranker": evaluation.reranker,
        "knobs": asdict(evaluation.knobs) | {"pool": evaluation.knobs.pool},
        "strategies": [
            {
                "strategy": strategy.strategy,
                "ms_per_question": round(strategy.ms_per_question, 1),
                "averages": {str(k): asdict(score) for k, score in strategy.averages.items()},
                "connection_averages": {str(k): value for k, value
                                        in strategy.connection_averages.items()},
                "cross_document_questions": strategy.connection_questions,
                "questions": [
                    {"question_id": scored.question_id, "retrieved": scored.retrieved,
                     "found": sorted(scored.found), "elapsed_ms": round(scored.elapsed_ms, 1),
                     "scores": {str(k): asdict(score) for k, score in scored.scores.items()},
                     "connection": {str(k): value for k, value in scored.connection.items()},
                     "documents_reached": sorted(scored.documents_reached)}
                    for scored in strategy.questions
                ],
            }
            for strategy in evaluation.strategies
        ],
        "unreachable": evaluation.unreachable(),
    }
