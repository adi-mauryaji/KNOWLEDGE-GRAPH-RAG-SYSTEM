"""Documents: add a PDF, see what ingestion did to it, and remove it.

The list used to be a `st.write` loop, which printed one line of bold-and-dash
text per document. At 44 documents that is 44 lines of prose with no column to
scan down and no way to sort, and the failures were indistinguishable from the
successes until you read each line. It is a table now, which is what it always
was.

Two endpoints the backend has always exposed had no caller here, and their
absence showed. `GET /document/{id}` carries the status of each ingestion
stage, so a failed document could say *which* stage failed instead of only
that something did. And `DELETE /document/{id}` is the instruction the backend
itself gives when a re-upload is refused (ADR-044) - the UI printed that
sentence and offered no way to follow it. Both are row actions now.
"""

from __future__ import annotations

from typing import Any, Literal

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

# The cell values of the actions column, and so the labels a click reports back.
DETAILS = ":material/manage_search: Details"
DELETE = ":material/delete: Delete"

# The five stage outcomes Postgres allows (CHECK constraint on the stage table).
# Typed against st.badge's own literal, so a colour it would reject is a type
# error here rather than a runtime one on a screen nobody opens often.
BadgeColour = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray", "primary"]

STAGE_COLOUR: dict[str, BadgeColour] = {
    "done": "green",
    "failed": "red",
    "running": "blue",
    "pending": "gray",
    "skipped": "orange",
}


@st.dialog("Ingestion detail", width="large")
def show_detail(doc_id: str, filename: str) -> None:
    """The per-stage record behind one document.

    Ingestion is five stages and a job that runs them; the list endpoint flattens
    all of that into one word. When a document reads Failed, this is the only
    screen that says where.
    """
    st.caption(filename)
    try:
        detail = client().document_status(doc_id)
    except Exception as error:  # noqa: BLE001 - surfaced to the user
        st.error(explain(error), icon=":material/error:", title="Could not read this document")
        return

    meta: dict[str, Any] = detail.get("document") or {}
    stages: list[dict[str, Any]] = detail.get("stages") or []
    job: dict[str, Any] | None = detail.get("job")

    st.subheader("Stages", icon=":material/conveyor_belt:")
    if not stages:
        st.caption("No stage has been recorded for this document yet.")
    for stage in stages:
        status = str(stage.get("status") or "unknown")
        row = st.container(horizontal=True, vertical_alignment="center")
        row.markdown(f"**{stage.get('stage', 'unknown')}**")
        row.badge(status, color=STAGE_COLOUR.get(status, "gray"))
        if stage.get("error"):
            st.caption(f":material/error: {stage['error']}")

    if job:
        st.caption(
            f"Job {job.get('id')} · {job.get('status')} · "
            f"{job.get('attempts', 0)} attempt(s)"
        )

    st.subheader("File", icon=":material/description:")
    size = meta.get("file_size_bytes") or 0
    st.table(
        {
            "Document id": str(meta.get("doc_id") or doc_id),
            "Pages": f"{meta.get('total_pages') or 0:,}",
            "Chunks": f"{meta.get('total_chunks') or 0:,}",
            "Entity mentions": f"{meta.get('entities_extracted') or 0:,}",
            "Size": f"{size / 1_048_576:.2f} MB",
            # MD5 of the bytes. It is what a second upload of the same file is
            # matched against, which is why the UI shows it rather than hiding it.
            "File hash": str(meta.get("file_hash") or "-"),
            "Uploaded": str(meta.get("uploaded_at") or "-"),
            "Finished": str(meta.get("processed_at") or "-"),
        },
        border="horizontal",
    )
    if meta.get("error_message"):
        st.error(str(meta["error_message"]), icon=":material/error:", title="Recorded error")


@st.dialog("Delete this document?")
def confirm_delete(doc_id: str, filename: str) -> None:
    """A delete is irreversible and silent at the API, so it is confirmed here."""
    st.markdown(
        f"**{filename}** will be removed from Postgres, Qdrant and Neo4j. Its passages "
        "stop being searchable at once, and answers already on screen keep citing pages "
        "that no longer exist."
    )
    st.caption(f"Document id {doc_id}")

    buttons = st.container(horizontal=True)
    if buttons.button("Delete", type="primary", icon=":material/delete:"):
        try:
            client().delete_document(doc_id)
        except Exception as error:  # noqa: BLE001 - surfaced to the user
            st.error(explain(error), icon=":material/error:", title="Delete failed")
            return
        forget_documents()
        st.session_state.deleted = filename
        st.rerun()
    if buttons.button("Keep it"):
        st.rerun()


def row_action(ids: list[str], names: list[str]) -> None:
    """Record which action was clicked on which row.

    A callback cannot draw, and a dialog can only be opened from the script body,
    so the click is stored and read at the bottom of this file. The row's id and
    name come in through `args` rather than from a closure over the table: the
    callback that fires belongs to the run that drew the table, and passing them
    makes that explicit instead of relying on it.
    """
    click = st.session_state.get("doc_action")
    if not click:
        return
    row = int(click["row"])
    st.session_state.pending_action = (str(click["label"]), ids[row], names[row])


st.title("Documents")
st.caption(
    "Ingestion runs in the background: a PDF is parsed, chunked, embedded and read "
    "for entities before it can be searched."
)

if deleted := st.session_state.pop("deleted", None):
    st.toast(f"{deleted} was deleted.", icon=":material/delete:")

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
        st.caption("Details on a row shows which stage failed.")

header = st.container(horizontal=True, vertical_alignment="bottom")
header.subheader(f"{len(docs)} in the corpus")
if header.button("Refresh", icon=":material/refresh:"):
    forget_documents()
    st.rerun()

ids = [str(d.get("doc_id")) for d in docs]
names = [str(d.get("filename")) for d in docs]

table = pd.DataFrame(
    [
        {
            "Document": d.get("filename"),
            "Status": STATUS_LABEL.get(d.get("status", ""), d.get("status", "unknown")),
            "Chunks": d.get("total_chunks") or 0,
            "Mentions": d.get("entities_extracted") or 0,
            "Id": d.get("doc_id"),
            "Actions": [DETAILS, DELETE],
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
        "Actions": st.column_config.ButtonColumn(
            width="small",
            help="The ingestion record for this document, or remove it from all three stores",
            on_click=row_action,
            args=(ids, names),
            key="doc_action",
        ),
    },
)

# Read after the table is drawn: the callback above runs before this script does,
# so by now the click of the previous run is waiting here.
if action := st.session_state.pop("pending_action", None):
    label, doc_id, filename = action
    if label == DELETE:
        confirm_delete(doc_id, filename)
    else:
        show_detail(doc_id, filename)
