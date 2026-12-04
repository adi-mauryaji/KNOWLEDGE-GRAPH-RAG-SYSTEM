"""Retrieval evaluation harness (Phase 2 step 1, ADR-003).

`python -m evaluation.run` scores dense, BM25, graph and fused retrieval on the golden set,
so RRF k, the reranker and every later retrieval change can be judged on numbers.
Retrieval only: no LLM is called, so a run costs nothing.
"""
