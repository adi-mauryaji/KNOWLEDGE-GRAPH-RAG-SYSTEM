"""Graph: the entities the extractor found, and what connects them.

The page was titled "Knowledge Graph Visualization" and reported "Total
Relationships" underneath a drawing that, with the shipped extractor, has
none: GLiNER finds entities and has no relation head (ADR-042). Rendering a
hundred unconnected dots and labelling the count 0 without saying why reads
as a broken feature rather than a deliberate one. It says why now, and shows
the thing that is actually there - the entity inventory - instead of
pretending the edges are coming.

Two things were still missing. `GET /graph` takes `entity_type` and `limit`
and the page sent neither, so every draw was the same arbitrary hundred
entities with no way to ask for more or for one kind. And the drawing lived
only inside the `if` that drew it, so any later interaction - the theme
toggle, a sidebar click - erased it. The request is kept in session state
now, and the fetch and the layout are cached against it.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.graph_viz import build_graph_html
from utils.data import client, completed, documents

ANY_TYPE = "Any type"


@st.cache_data(ttl=60, show_spinner=False)
def subgraph(doc_id: str | None, entity_type: str | None, limit: int) -> dict:
    """One read of Neo4j per distinct request. Cached because the page redraws on
    every interaction and the drawing has to survive that without re-querying."""
    return client().get_graph(doc_id, entity_type, limit)


@st.cache_data(ttl=60, show_spinner=False)
def drawing(doc_id: str | None, entity_type: str | None, limit: int, dark: bool) -> str:
    """The pyvis document for a request. The layout is the expensive half - a few
    hundred nodes is a second of Python and the better part of a megabyte of
    markup - so it is keyed on the request and the appearance, nothing else."""
    return build_graph_html(subgraph(doc_id, entity_type, limit), dark=dark)


st.title("Graph")
st.caption(
    "Entities are extracted per chunk and stored in Neo4j as "
    "`(:Chunk)-[:MENTIONS]->(:Entity)`, which is what the graph retriever searches."
)

docs = completed(documents())
scope = {"Whole corpus": None} | {d["filename"]: d["doc_id"] for d in docs}

# Grown from what has been drawn, because no endpoint lists the types in use and
# a filtered draw only ever returns the one type asked for. Empty on a first
# visit, which is why the control below always offers "Any type" first.
known_types: set[str] = st.session_state.setdefault("entity_types", set())

controls = st.container(horizontal=True, vertical_alignment="bottom")
chosen = controls.selectbox("Document", list(scope), help="Entities from one document, or all of them.")
chosen_type = controls.selectbox(
    "Entity type",
    [ANY_TYPE, *sorted(known_types)],
    help="Filtered in Neo4j, not in the browser, so the limit below applies after it. "
         "No endpoint lists the types in use, so they are learned from what has been "
         "drawn: this fills in after the first draw.",
)
limit = controls.slider(
    "Entities to draw", min_value=25, max_value=300, value=100, step=25,
    help="The corpus holds far more than this. The layout runs in the browser, "
         "so a larger number is slower to settle and harder to read.",
)
draw = controls.button("Draw graph", type="primary", icon=":material/hub:")

if draw:
    st.session_state.graph_request = (
        scope[chosen],
        None if chosen_type == ANY_TYPE else chosen_type,
        limit,
    )

request = st.session_state.get("graph_request")
if request is None:
    st.caption("Pick a scope and draw. Large scopes take a moment to lay out.")
    st.stop()

doc_id, entity_type, drawn_limit = request

with st.spinner("Reading the graph…"):
    data = subgraph(doc_id, entity_type, drawn_limit)

nodes, edges = data.get("nodes") or [], data.get("edges") or []

if not nodes:
    st.info(
        "No entities are stored for this scope. Either the document was ingested with "
        "`SKIP_EXTRACTION`, or the graph has not been backfilled for it.",
        icon=":material/info:",
    )
    st.stop()

# The type control is built at the top of this script, before this draw was
# read, so a type first seen here cannot appear in it until the script runs
# again. Rerunning now is what makes the filter usable right after the first
# draw rather than one interaction later; both the fetch and the layout are
# cached, so the second pass does no work, and the guard makes it happen once.
drawn_types = {str(n.get("type")) for n in nodes if n.get("type")}
if not drawn_types <= known_types:
    known_types.update(drawn_types)
    st.rerun()

counts = st.columns(3)
counts[0].metric("Entities drawn", f"{len(nodes):,}", border=True,
                 help="The limit above is a cap, not a target: a narrow scope has fewer.")
counts[1].metric(
    "Relationships", f"{len(edges):,}", border=True,
    help="Entity-to-entity edges. The default extractor (GLiNER) finds entities only.",
)
counts[2].metric("Types", f"{len({n.get('type') for n in nodes}):,}", border=True)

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
    drawing(doc_id, entity_type, drawn_limit, dark),
    height=640,
    alt=f"Force-directed layout of {len(nodes)} entities, coloured by type",
)

# A canvas cannot be searched or read out, and at a hundred labels it cannot
# really be read at all. The same nodes as a table can be both.
with st.expander(f"{len(nodes):,} entities as a table", icon=":material/table_rows:"):
    st.dataframe(
        pd.DataFrame(
            [{"Entity": n.get("name"), "Type": n.get("type") or "unknown"} for n in nodes]
        ),
        hide_index=True,
        width="stretch",
        height=320,
        alt="Every entity in the drawing above, with its type",
    )
