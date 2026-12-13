"""Render the entity graph with pyvis.

pyvis draws into its own HTML document and knows nothing about the Streamlit
theme, so every colour here has to be passed in. `theme.md` names
`st.context.theme.type` as the way to read the active appearance for exactly
this case - a third-party piece that ignores theme tokens - and the page does
that and hands the answer down.

The previous palette was the stock tutorial set (#FF6B6B, #4ECDC4, #45B7D1 …)
on a hardcoded #0e1117 background, which was Streamlit's old dark default: on
a light theme the graph came out as a dark rectangle punched into a white
page. These hues are the same ones `chartCategoricalColors` uses in
.streamlit/config.toml, so the graph belongs to the same drawing as the rest.
"""

from __future__ import annotations

from pyvis.network import Network

# Ordered to match the five entity types the extractor produces. Kept in step
# with chartCategoricalColors in .streamlit/config.toml - if one changes, change
# both, or the graph stops matching every other coloured thing in the app.
TYPE_COLORS_LIGHT = {
    "Person": "#15616D",
    "Organization": "#C2703D",
    "Technology": "#4E5D8A",
    "Concept": "#6E8A3C",
    "Location": "#9A4F6B",
}
TYPE_COLORS_DARK = {
    "Person": "#5EC8BE",
    "Organization": "#E09A6B",
    "Technology": "#8E9BC9",
    "Concept": "#A3BE6E",
    "Location": "#D08BA6",
}

_SURFACE = {
    # background, node label, edge
    False: ("#FFFFFF", "#15202B", "#C9D1D4"),
    True: ("#0F1419", "#E6EBEF", "#2E3B44"),
}


def build_graph_html(graph_data: dict, dark: bool = False) -> str:
    """Build a pyvis network and return it as one self-contained HTML document.

    The document carries vis-network's JS and CSS inline (`cdn_resources`), for
    two reasons. pyvis's default, `local`, emits `<script src="lib/...">` and
    copies that `lib/` tree next to the working directory: inside an iframe
    those relative paths resolve against the Streamlit server, which serves no
    `lib/`, so the canvas stayed empty and the app silently littered the repo
    root. `remote` would fix the paths by fetching vis-network from a CDN on
    every draw; inline needs no network at all. (pyvis's template still links
    Bootstrap from jsdelivr for the select and filter menus, which this graph
    does not enable - if that link fails the drawing is unaffected.)

    Returns the HTML itself rather than a path, because `st.iframe` reads a
    `str` only as a URL or as markup - never as a file on disk.
    """
    background, label, edge_colour = _SURFACE[bool(dark)]
    palette = TYPE_COLORS_DARK if dark else TYPE_COLORS_LIGHT
    unknown = palette["Concept"]

    net = Network(height="620px", width="100%", bgcolor=background, directed=False,
                  cdn_resources="in_line")

    for node in graph_data["nodes"]:
        if node["id"] is None:
            continue
        net.add_node(
            node["id"],
            label=node["name"],
            title=f"{node['name']} · {node.get('type', 'unknown')}",
            color=palette.get(node.get("type", ""), unknown),
            size=18,
        )

    for edge in graph_data["edges"]:
        if edge["source"] is not None and edge["target"] is not None:
            net.add_edge(edge["source"], edge["target"],
                         label=edge.get("type", ""), color=edge_colour)

    # Font colour goes through options rather than Network(font_color=...): the
    # constructor argument is typed as a bool, so passing a colour there is a
    # type error for a value pyvis happens to accept at runtime.
    net.set_options("""
    {
      "nodes": {
        "font": {"color": "%s", "size": 13, "face": "IBM Plex Sans, sans-serif"},
        "borderWidth": 0
      },
      "edges": {"color": {"color": "%s"}, "smooth": false},
      "physics": {
        "forceAtlas2Based": {"gravitationalConstant": -50, "springLength": 200},
        "solver": "forceAtlas2Based"
      }
    }
    """ % (label, edge_colour))

    return net.generate_html(notebook=False)
