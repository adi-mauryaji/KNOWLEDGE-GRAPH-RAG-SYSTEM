"""Reciprocal rank fusion (Cormack et al. 2009): rank-based, so scores on different scales
(cosine, BM25, graph) need no normalising. score(d) = sum over lists of w_list / (k + rank),
every weight 1.0 by default (plain RRF). Weights exist because a list that ranks badly otherwise
reaches rank 1 on agreement alone (ADR-012)."""


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60,
                           weights: dict[str, float] | None = None) -> list[tuple[str, float, set[str]]]:
    """rankings: retriever name -> ids best first. Returns (id, score, retrievers that found it), best first.

    weights: retriever name -> weight, missing names count 1.0. A weight of 0 leaves that list out
    altogether, so it contributes no candidates either.
    """
    scores: dict[str, float] = {}
    found_by: dict[str, set[str]] = {}
    for name, ids in rankings.items():
        weight = 1.0 if weights is None else weights.get(name, 1.0)
        if weight == 0.0:
            continue
        for rank, item in enumerate(dict.fromkeys(ids), start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
            found_by.setdefault(item, set()).add(name)
    return sorted(((item, score, found_by[item]) for item, score in scores.items()),
                  key=lambda x: (-x[1], x[0]))
