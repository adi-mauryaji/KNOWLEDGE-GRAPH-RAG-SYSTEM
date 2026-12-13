"""Documents: add a PDF, and see what the corpus currently holds.

The list used to be a `st.write` loop, which printed one line of bold-and-dash
text per document. At 44 documents that is 44 lines of prose with no column to
scan down and no way to sort, and the failures were indistinguishable from the
successes until you read each line. It is a table now, which is what it always
was.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.api_client import explain
from utils.data import client, documents, forget_documents

STATUS_LABEL = {
    "completed": "Indexed",
    "processing": "Ingesting",
    "pending": "Queued",
    "failed": "Failed",
}

st.title("Documents")
st.caption(
    "Ingestion runs in the background: a PDF is parsed, chunked, embedded and read "
    "for entities before it can be searched."
)

with st.container(border=True):
    uploaded = st.file_uploader(
        "PDF to add to the corpus",
        type=["pdf"],
        help="Parsed, chunked and embedded in the background. Large files take longer.",
    )
    if uploaded is not None and st.button("Add to corpus", type="primary", icon=":material/upload_file:"):
        with st.spinner(f"Uploading {uploaded.name}…"):
            try:
                result = client().upload_document(uploaded.read(), uploaded.name)
            except Exception as error:  # noqa: BLE001 - surfaced to the user
                st.error(explain(error), icon=":material/error:", title="Upload failed")
            else:
                # The list is cached for 15s; after an upload that wait would look
                # like the upload did nothing, so drop it immediately.
                forget_documents()
                st.success(
                    f"`{result['doc_id']}` is queued. It appears below as Ingesting, "
                    "then Indexed once the graph and vectors are written.",
                    icon=":material/check_circle:",
                    title=result.get("message") or "Accepted",
                )

docs = documents()

if not docs:
    st.caption("Nothing uploaded yet. Add a PDF above to start the corpus.")
    st.stop()

failed = [d for d in docs if d.get("status") == "failed"]
if failed:
    with st.expander(f"{len(failed)} document(s) failed to ingest", icon=":material/error:"):
        for d in failed:
            st.markdown(f"**{d['filename']}** — {d.get('error_message') or 'no error message recorded'}")

header = st.container(horizontal=True, vertical_alignment="bottom")
header.subheader(f"{len(docs)} in the corpus")
if header.button("Refresh", icon=":material/refresh:"):
    forget_documents()
    st.rerun()

table = pd.DataFrame(
    [
        {
            "Document": d.get("filename"),
            "Status": STATUS_LABEL.get(d.get("status", ""), d.get("status", "unknown")),
            "Chunks": d.get("total_chunks") or 0,
            "Mentions": d.get("entities_extracted") or 0,
            "Id": d.get("doc_id"),
        }
        for d in docs
    ]
)

st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=560,
    alt="The documents in the corpus, with ingestion status, chunk and mention counts",
    column_config={
        "Document": st.column_config.TextColumn(width="large"),
        "Status": st.column_config.TextColumn(width="small"),
        "Chunks": st.column_config.NumberColumn(
            format="%d", help="Passages this document was split into"
        ),
        "Mentions": st.column_config.NumberColumn(
            format="%d", help="Entity mentions the extractor found in this document"
        ),
        "Id": st.column_config.TextColumn(
            width="medium",
            help="Uploading the same file again is refused; delete the document first to re-ingest it",
        ),
    },
)
