"""Overview: what is in the corpus right now, and how a question is answered.

The page this replaced opened with a green "Backend connected" banner, which
was the loudest thing on the screen and told the reader nothing they could
act on. Connection state is handled in `app.py` now: if the API is down no
page renders, and if it is up the fact is not worth a banner. What belongs
here instead is the state of the corpus and an honest account of the
retrieval path, because that is what someone opening this app wants to know.
"""

import pandas as pd
import streamlit as st

from utils.data import completed, documents

st.title("Knowledge graph RAG")
st.caption(
    "Ask questions across a corpus of papers and court opinions. Every answer carries "
    "citations back to the page the claim came from."
)

docs = documents()
done = completed(docs)
chunks = sum(d.get("total_chunks") or 0 for d in docs)
entities = sum(d.get("entities_extracted") or 0 for d in docs)
pages = sum(d.get("total_pages") or 0 for d in docs)
pending = len(docs) - len(done)

# Columns rather than a horizontal container: these must share a width to read
# as one row of cards, which is the case st.columns is for. `border=True` on
# the metric itself does the framing - no wrapper container needed.
corpus = st.columns(5)
corpus[0].metric("Documents", f"{len(docs):,}", border=True)
corpus[1].metric("Pages", f"{pages:,}", border=True)
corpus[2].metric("Indexed chunks", f"{chunks:,}", border=True)
corpus[3].metric(
    # Deliberately NOT "Entities". The API's per-document `entities_extracted`
    # counts mentions inside that document, so summing it across the corpus
    # counts an entity once per document it appears in: this corpus sums to
    # 45,241 against 17,639 distinct `:Entity` nodes in Neo4j. Labelling that
    # figure "Entities" would overstate the graph by a factor of two and a half.
    "Entity mentions",
    f"{entities:,}",
    border=True,
    help=(
        "Mentions found across all documents. An entity named in several documents "
        "is counted once per document, so this is larger than the number of distinct "
        "entities in the graph."
    ),
)
corpus[4].metric("Still ingesting", f"{pending:,}", border=True)

if pending:
    st.caption(
        f"{pending} document(s) have not finished ingesting and cannot be searched yet. "
        "The Documents page shows where each one is."
    )

st.header("How a question is answered")

path = st.columns(3)
with path[0]:
    with st.container(border=True, height="stretch"):
        st.subheader("Search", icon=":material/search:")
        st.markdown(
            "Three retrievers run at once: dense vectors, BM25 keywords, and the "
            "entity graph. A fourth follows citations between documents."
        )
with path[1]:
    with st.container(border=True, height="stretch"):
        st.subheader("Rank", icon=":material/sort:")
        st.markdown(
            "Their results are merged by reciprocal rank fusion, then a cross-encoder "
            "rereads the top candidates against the question and reorders them."
        )
with path[2]:
    with st.container(border=True, height="stretch"):
        st.subheader("Answer", icon=":material/format_quote:")
        st.markdown(
            "The model answers only from the passages it was given, and each marker "
            "is checked against the text it points at before the answer is shown."
        )

st.page_link(
    "app_pages/chat.py",
    label="Ask a question",
    icon=":material/forum:",
    help="Put a question to the whole corpus and watch the passages arrive first.",
)

st.header("What is in the corpus")
st.caption(
    "One point per document: how many passages it was split into, against how many "
    "entity mentions the extractor found in it. The two rise together, but not at one "
    "rate - a document that sits below the rest is prose the extractor finds few named "
    "things in, and the entity retriever has correspondingly little to match on there."
)
st.scatter_chart(
    pd.DataFrame(
        [
            {
                "Passages": d.get("total_chunks") or 0,
                "Entity mentions": d.get("entities_extracted") or 0,
                "Document": d.get("filename"),
            }
            for d in done
        ]
    ),
    x="Passages",
    y="Entity mentions",
    height=320,
    alt="Each document's passage count against its entity-mention count",
)
