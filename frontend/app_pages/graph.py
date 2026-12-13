"""Graph: the entities the extractor found, and what connects them.

The page was titled "Knowledge Graph Visualization" and reported "Total
Relationships" underneath a drawing that, with the shipped extractor, has
none: GLiNER finds entities and has no relation head (ADR-042). Rendering a
hundred unconnected dots and labelling the count 0 without saying why reads
as a broken feature rather than a deliberate one. It says why now, and shows
the thing that is actually there - the entity inventory - instead of
pretending the edges are coming.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.graph_viz import build_graph_html
from utils.data import client, completed, documents

st.title("Graph")
st.caption(
    "Entities are extracted per chunk and stored in Neo4j as "
    "`(:Chunk)-[:MENTIONS]->(:Entity)`, which is what the graph retriever searches."
)

docs = completed(documents())
scope = {"Whole corpus": None} | {d["filename"]: d["doc_id"] for d in docs}

controls = st.container(horizontal=True, vertical_alignment="bottom")
chosen = controls.selectbox("Document", list(scope), help="Entities from one document, or all of them.")
draw = controls.button("Draw graph", type="primary", icon=":material/hub:")

if not draw:
    st.caption("Pick a scope and draw. Large scopes take a moment to lay out.")
    st.stop()

with st.spinner("Reading the graph…"):
    data = client().get_graph(scope[chosen])

nodes, edges = data.get("nodes") or [], data.get("edges") or []

if not nodes:
    st.info(
        "No entities are stored for this scope. Either the document was ingested with "
        "`SKIP_EXTRACTION`, or the graph has not been backfilled for it.",
        icon=":material/info:",
    )
    st.stop()

counts = st.columns(2)
counts[0].metric("Entities", f"{len(nodes):,}", border=True)
counts[1].metric(
    "Relationships", f"{len(edges):,}", border=True,
    help="Entity-to-entity edges. The default extractor (GLiNER) finds entities only.",
)

if not edges:
    st.info(
        "The shipped extractor finds entities but no relationships between them, so the "
        "nodes below are unconnected. Relationship edges need `EXTRACTION_PROVIDER=llm` "
        "at ingestion time. The separate citation graph between documents is unaffected.",
        icon=":material/info:",
        title="No entity-to-entity edges, and that is expected",
    )

by_type = (
    pd.DataFrame([{"Type": n.get("type") or "unknown"} for n in nodes])
    .value_counts("Type").rename("Entities").reset_index()
)
st.bar_chart(
    by_type, x="Type", y="Entities", horizontal=True, height=220,
    alt="Number of entities of each type in the selected scope",
)

# pyvis writes a standalone document, so it goes in an iframe rather than
# st.html: that keeps its vis-network CSS and JS out of the app's own DOM. The
# markup is passed straight through - the old version wrote it to a temp file
# and handed st.iframe the path, which st.iframe reads as a URL, so the frame
# fetched a page the server does not have and drew nothing.
dark = (getattr(st.context.theme, "type", "light") == "dark")
st.iframe(
    build_graph_html(data, dark=dark),
    height=640,
    alt=f"Force-directed layout of {len(nodes)} entities, coloured by type",
)
