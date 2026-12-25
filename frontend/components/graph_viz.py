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

import html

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


#: pyvis's own switch, mirrored. `Network.generate_html` scans every node title
#: and, on the FIRST one containing this substring, renders the whole document
#: with its `tooltip_link` template instead of vis-network's popup
#: (pyvis/network.py:450-460, case-sensitive `if "href" in title`).
_PYVIS_LINK_TOOLTIP_TRIGGER = "href"


def _tooltip_is_an_html_sink(titles: list[str]) -> bool:
    """Whether pyvis will put these titles into `innerHTML` rather than `innerText`.

    An entity name comes from the text of an uploaded PDF, so it is attacker-
    influenced data heading for a browser, and the two pyvis tooltip templates
    want opposite things from it:

    * vis-network's own popup sets `this.frame.innerText = t` (verified in the
      bundled vis-9.1.2: the file contains no `innerHTML` at all). Text is inert
      there, and must be RAW - `innerText` does not decode entities, so an escaped
      `&amp;` would be displayed literally. On this corpus that is not
      hypothetical: 81 of 17 639 entities are names like "Howard & Ruder" and
      "Le & Mikolov".
    * pyvis's `tooltip_link` template sets `popup.innerHTML = nodeData[0].title`
      (templates/template.html:506). There the title MUST be escaped: `innerHTML`
      will not run a bare `<script>`, but it fires `<img onerror>` / `<svg onload>`
      on insertion, and Streamlit serves this document in a `srcDoc` iframe
      sandboxed `allow-same-origin allow-scripts`, so the frame is not a boundary -
      the script would run with the Streamlit app's own origin.

    Escaping unconditionally is safe but breaks those 81 tooltips; escaping never
    is a stored XSS. So the decision mirrors pyvis's own predicate, and it is a
    whole-document decision because pyvis's scan is: any title, all titles.

    Escaping cannot dodge the trigger, which is why this function exists rather
    than a sanitiser: "Ahrefs" is an ordinary Organization and `html.escape`
    leaves its letters alone. Both branches are pinned by
    tests/test_graph_viz_escaping.py, so a pyvis change fails loudly instead of
    quietly moving the sink.
    """
    return any(_PYVIS_LINK_TOOLTIP_TRIGGER in title for title in titles)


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

    nodes = [n for n in graph_data["nodes"] if n["id"] is not None]
    titles = [f"{n['name']} · {n.get('type', 'unknown')}" for n in nodes]
    escape = _tooltip_is_an_html_sink(titles)

    for node, title in zip(nodes, titles):
        net.add_node(
            node["id"],
            label=node["name"],
            # `label` needs no escaping: vis-network draws labels on canvas, and
            # `font.multi: "html"` is never set in the options below. The title
            # is the one value here that can reach HTML - see
            # `_tooltip_is_an_html_sink` for when, and why this is conditional.
            title=html.escape(title) if escape else title,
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
