"""The context the LLM reads, and exactly which chunks its citation markers index into.

Two things were wrong here and both were invisible. The budget was a hardcoded 4000 tokens
that no setting could reach, and **it binds**: measured 2026-12-10 at top_k=10, 12 of the
30-question set's questions exceeded it and 13 chunks never reached the prompt, while the
cross-document set (median 2956 estimated tokens) never came close. And nothing reported which
chunks were dropped, so `[10]` could be resolved against a chunk the model was never shown -
counted as a valid citation by `services/citation_check.py` and as "in context" by
`evaluation/answer_metrics.py`.

So `build` returns the chunks it used, in marker order, and they are what everything
downstream of the prompt reads. `Retrieval.chunks` stays the ranked top_k, because that is
retrieval's output and the evaluation harness scores it.
"""
from dataclasses import dataclass, field

from models.document import RetrievedChunk


@dataclass(frozen=True)
class Context:
    """What the model will read. `chunks[0]` is marker `[1]`: the order IS the numbering."""
    text: str = ""
    chunks: list[RetrievedChunk] = field(default_factory=list)
    estimated_tokens: int = 0
    dropped: int = 0            # retrieved, ranked, and still never shown to the model


class ContextBuilder:
    """Formats chunks into the prompt's context, within a token budget.

    The budget is estimated at 4 characters a token rather than tokenized. It is a ceiling on
    a prompt whose model counts tokens itself, so an estimate that errs high costs a little
    context and an estimate that errs low costs nothing - and tokenizing every chunk of every
    query to refine a ceiling would be the only reason this class needed a tokenizer at all.
    """

    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens

    def build(self, chunks: list[RetrievedChunk]) -> Context:
        """The context, and the chunks it holds.

        A chunk that does not fit is SKIPPED and the ones after it are still considered: the
        old code `break`ed, so one long passage discarded every shorter relevant passage behind
        it. Markers are then contiguous over what was kept, because a marker is an index into
        the context and a gap would make `[n]` mean two different things.
        """
        kept: list[RetrievedChunk] = []
        parts: list[str] = []
        used = 0
        dropped = 0

        for chunk in chunks:
            tokens = len(chunk.text) // 4
            if used + tokens > self.max_tokens:
                dropped += 1
                continue
            kept.append(chunk)
            parts.append(f"[{len(kept)}] Source: {chunk.filename} | Page: {chunk.page_number}\n"
                         f"{chunk.text}")
            used += tokens

        return Context(text="\n\n---\n\n".join(parts), chunks=kept,
                       estimated_tokens=used, dropped=dropped)
