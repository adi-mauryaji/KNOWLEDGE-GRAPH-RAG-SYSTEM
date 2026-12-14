"""Ask: a question against the corpus, answered with citations.

This page used to call `POST /chat` and hold a spinner for the whole answer -
about eight seconds on this stack, during which nothing was on screen. The
streaming endpoint built in ADR-045 existed and no client used it. It does
now, and the order the events arrive in is the point: the passages the answer
will be built from appear *before* the first word of the answer, so the reader
can see what was retrieved while it is still being written.
"""

from __future__ import annotations

from typing import Any, Literal

import streamlit as st

from utils.api_client import explain
from utils.data import client, completed, documents

# The retrievers, in the order they appear in the backend's breakdown. The
# colours are the theme's semantic ramps, not raw hex, so they follow the
# light/dark switch.
BadgeColour = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray", "primary"]

RETRIEVER_COLOUR: dict[str, BadgeColour] = {
    "vector": "blue",
    "keyword": "green",
    "graph": "violet",
    "citation": "orange",
}

st.title("Ask")

if "messages" not in st.session_state:
    st.session_state.messages = []

docs = completed(documents())
if not docs:
    st.caption("No document has finished ingesting yet, so there is nothing to search.")
    st.stop()

by_name = {d["filename"]: d["doc_id"] for d in docs}

with st.sidebar:
    st.subheader("Scope", icon=":material/filter_list:")
    chosen = st.multiselect(
        "Limit the search to",
        options=sorted(by_name),
        placeholder=f"All {len(by_name)} documents",
        help="Leave empty to search the whole corpus.",
    )
    top_k = st.slider(
        "Passages to retrieve", min_value=1, max_value=20, value=5,
        help="How many passages are put in front of the model. More is not better: "
             "measured on this corpus, widening it reaches more evidence and the answer "
             "cites less of it.",
    )
doc_ids = [by_name[n] for n in chosen] or None


def show_retrieval(payload: dict[str, Any]) -> None:
    """What was retrieved, rendered the moment the `sources` event lands."""
    breakdown = payload.get("retrieval_breakdown") or {}
    row = st.container(horizontal=True, vertical_alignment="center")
    row.caption(f"{payload.get('chunks_retrieved', 0)} passages in the prompt")
    for name, count in breakdown.items():
        if count:
            row.badge(f"{name} {count}", color=RETRIEVER_COLOUR.get(name, "gray"))


def show_citations(citations: list[dict], check: dict | None) -> None:
    if not citations:
        return
    with st.expander(f"{len(citations)} cited passage(s)", icon=":material/format_quote:"):
        for c in citations:
            st.markdown(
                f"**[{c['citation_number']}]** {c['filename']} · page {c['page_number']} · "
                f"found by {c['source_type']} · score {c['score']:.2f}"
            )
            st.caption(c["text_snippet"])
    # Only reported when it fails. A sound answer does not need to announce that
    # its citations were checked - the check is the default, not an achievement.
    if check and not check.get("ok", True):
        problems = []
        if check.get("out_of_range"):
            problems.append(f"markers pointing at nothing: {check['out_of_range']}")
        if check.get("weak_support"):
            problems.append(f"markers whose passage shares no content word: {check['weak_support']}")
        st.warning("; ".join(problems), icon=":material/warning:", title="Citation check failed")


if not st.session_state.messages:
    # Without this the page is a title and eight hundred pixels of nothing. It
    # says what the answer will contain, so the wait is legible before it starts.
    with st.container(border=True):
        st.markdown(
            f"Three retrievers run over {len(by_name)} documents at once - dense vectors, "
            "BM25 keywords and the entity graph - the citation graph then pulls in what "
            "the best hits reference, and a cross-encoder reranks the pool. The answer "
            "quotes the passages it used, numbered, and every marker is checked against "
            "them before you see it."
        )
        st.caption("Roughly eight seconds end to end. The passages appear first, the answer after.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("retrieval"):
            show_retrieval(message["retrieval"])
        st.markdown(message["content"])
        show_citations(message.get("citations") or [], message.get("check"))

if prompt := st.chat_input("Ask a question about the corpus"):
    # Bound to its own name: `pieces()` below closes over it, and a closure does
    # not carry the walrus's narrowing from `str | None` to `str`.
    question: str = prompt
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # Claimed before the stream starts so the sources can be written into it
        # from inside the generator, above the answer that follows.
        retrieval_slot = st.container()
        received: dict[str, Any] = {}

        def pieces():
            for event, payload in client().chat_stream(question, doc_ids, top_k):
                if event == "sources":
                    received["retrieval"] = payload
                    with retrieval_slot:
                        show_retrieval(payload)
                elif event == "delta":
                    yield payload["text"]
                elif event in ("done", "error"):
                    received[event] = payload

        try:
            answer = st.write_stream(pieces())
        except Exception as error:  # noqa: BLE001 - shown to the user
            st.error(explain(error), icon=":material/error:",
                     title="The question could not be answered")
        else:
            if "error" in received:
                st.error(received["error"].get("detail", "the answer stopped early"),
                         icon=":material/error:", title="The answer stopped early")
            done = received.get("done") or {}
            # `done.answer` is authoritative; the deltas are the same text, but a
            # dropped frame would otherwise be invisible.
            text = done.get("answer") or (answer if isinstance(answer, str) else "")
            citations = done.get("citations") or []
            check = done.get("citation_check")
            show_citations(citations, check)
            st.session_state.messages.append({
                "role": "assistant",
                "content": text,
                "retrieval": received.get("retrieval"),
                "citations": citations,
                "check": check,
            })

with st.sidebar:
    if st.session_state.messages and st.button(
        "Clear conversation", icon=":material/delete_sweep:", width="stretch"
    ):
        st.session_state.messages = []
        st.rerun()
    st.caption(
        "Nothing is sent back with the next question: each one is answered from the "
        "corpus alone, so the thread above is a record, not context."
    )
