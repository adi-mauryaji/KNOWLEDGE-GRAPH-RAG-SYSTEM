"""Reciprocal rank fusion (Cormack et al. 2009): rank-based, so scores on different scales
(cosine, BM25, graph) need no normalising. score(d) = sum over lists of 1 / (k + rank)."""


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float, set[str]]]:
    """rankings: retriever name -> ids best first. Returns (id, score, retrievers that found it), best first."""
    scores: dict[str, float] = {}
    found_by: dict[str, set[str]] = {}
    for name, ids in rankings.items():
        for rank, item in enumerate(dict.fromkeys(ids), start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            found_by.setdefault(item, set()).add(name)
    return sorted(((item, score, found_by[item]) for item, score in scores.items()),
                  key=lambda x: (-x[1], x[0]))
