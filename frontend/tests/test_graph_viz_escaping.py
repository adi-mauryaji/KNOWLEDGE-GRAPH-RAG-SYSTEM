"""The graph drawing must not carry an entity name into HTML unescaped.

Why this file exists, because the reason is not visible from the code it guards:

An entity name is extracted by GLiNER (or an LLM) from the text of an uploaded
PDF, so it is attacker-influenced data that reaches a browser. Three facts about
the libraries turn an unescaped tooltip into script execution, and all three were
read in the installed packages rather than assumed:

1. `pyvis/network.py:453` scans EVERY node title for the substring "href" and, on
   the first hit, switches the whole document to its `tooltip_link` template.
2. That template does `popup.innerHTML = nodeData[0].title` (templates/template.html:506).
   `innerHTML` will not run a bare <script>, but it fires `<img onerror>` and
   `<svg onload>` the moment the markup is inserted - i.e. on hover.
3. Streamlit renders this document with `st.iframe` as `srcDoc`, sandboxed
   `allow-forms allow-modals allow-popups allow-popups-to-escape-sandbox
   allow-same-origin allow-scripts allow-downloads`. `allow-same-origin` with
   `allow-scripts` means the frame is NOT a boundary: script there runs with the
   Streamlit app's own origin, reaching localStorage, cookies and the websocket.

**Read the DECODED title, never the document text.** The first version of this
file asserted `"<svg onload=" not in html` and would have passed against the
vulnerable code, which is worse than having no test. Jinja's `tojson`
(htmlsafe_json_dumps) escapes `<` to `\\u003c` when it embeds the node list, so
the raw markup never appears in the document source either way. What differs is
the JavaScript string VALUE at runtime - `\\u003c` decodes back to a real `<` -
and that value is what `innerHTML` is handed. So `titles()` below parses the
embedded JSON and the assertions read the decoded string, which is the thing the
browser actually sees. Verified both ways: against an unescaped title the decoded
value is `a<svg onload=alert(1)>b`; against the shipped code it is
`a&lt;svg onload=alert(1)&gt;b`.

**What escaping does and does not do, measured rather than reasoned.** It was
tempting to claim escaping also removes the "href" trigger. It does not:
`html.escape` leaves ordinary letters alone, so an entity named "Ahrefs" still
flips the document into the innerHTML template. Escaping makes the flip
harmless, not impossible. Escape the CONTENT; do not try to dodge the trigger.

**Why the escaping is conditional.** The two tooltip templates want opposite
things: vis-network's popup uses `innerText`, which does not decode entities, so
an escaped `&amp;` is DISPLAYED as "&amp;" there - and 81 of this corpus's
17 639 entities are names like "Howard & Ruder". pyvis's link template uses
`innerHTML`, where raw text is an XSS. So `_tooltip_is_an_html_sink` mirrors
pyvis's predicate and escapes exactly when pyvis will use the HTML sink. These
tests pin BOTH branches; if pyvis changes its trigger, they fail rather than
quietly leaving a sink unescaped.
"""

from __future__ import annotations

import json
import re

from components.graph_viz import build_graph_html

_NODES = re.compile(r"nodes = new vis\.DataSet\((\[.*?\])\);", re.S)


def titles(document: str) -> list[str]:
    """The node titles as the browser will hold them, decoded out of the document.

    Asserting on `document` directly tests the wrong layer - see the module
    docstring. If the embedding ever stops being JSON this raises rather than
    silently returning nothing for every assertion to pass against.
    """
    match = _NODES.search(document)
    assert match, "could not find the embedded node list; the test is reading the wrong thing"
    return [node["title"] for node in json.loads(match.group(1))]


def graph(*names: str) -> dict:
    """A subgraph shaped like `GraphSearch.subgraph` returns one, no edges."""
    return {
        "nodes": [{"id": str(i), "name": n, "type": "Technology"}
                  for i, n in enumerate(names)],
        "edges": [],
    }


PAYLOAD = "a<svg onload=alert(1)>b"


def test_a_payload_alone_does_not_reach_an_html_sink():
    """With no "href" anywhere, pyvis uses vis-network's `innerText` popup, so the
    title is inert as raw text and is left raw so it displays correctly.

    `a<svg onload=alert(1)>b` is chosen because it survives `clean_name` in
    gliner_extractor.py byte-identical: it starts and ends on a word character so
    the edge-junk strip takes nothing, it is 2 whitespace-words, and it holds a
    letter. The name filter is not a defence and this test does not pretend it is.
    """
    document = build_graph_html(graph(PAYLOAD), dark=False)

    assert "popup.innerHTML" not in document, \
        "pyvis used its HTML tooltip without a trigger - the escape condition is now wrong"
    assert titles(document)[0].startswith(PAYLOAD), \
        "the title was escaped into the innerText branch, where entities display literally"


def test_the_payload_is_escaped_once_any_node_flips_the_document():
    """The case that matters. pyvis's "href" scan is global and breaks on the first
    hit, so the node carrying the payload need not be the node carrying the
    trigger - and `Ahrefs` is an ordinary Organization whose letters `html.escape`
    does not touch, so the flip cannot be dodged. What makes it safe is that every
    title in the document is escaped once the sink becomes HTML."""
    document = build_graph_html(graph("Ahrefs", PAYLOAD), dark=False)

    assert "popup.innerHTML" in document, \
        "pyvis stopped flipping on 'href' - re-check whether this guard is still needed"
    assert all("<svg" not in t for t in titles(document)), \
        "the payload reached the innerHTML sink as live markup"
    assert any(t.startswith("a&lt;svg onload=alert(1)&gt;b") for t in titles(document)), \
        "the name was dropped or mangled rather than escaped"


def test_an_ampersand_displays_as_itself_in_the_ordinary_case():
    """The regression the conditional exists to prevent. `innerText` does not
    decode entities, so escaping here would show "Howard &amp; Ruder" to the
    reader. 81 of this corpus's 17 639 entities are names of exactly this shape."""
    document = build_graph_html(graph("Howard & Ruder", "AT&T"), dark=False)

    assert "popup.innerHTML" not in document
    assert [t.split(" · ")[0] for t in titles(document)] == ["Howard & Ruder", "AT&T"], \
        "an ordinary ampersand was escaped into the innerText branch"


def test_an_ampersand_is_escaped_exactly_once_when_the_sink_is_html():
    """And in the HTML branch the same name must be escaped - once, not twice, or
    the reader sees "&amp;amp;"."""
    document = build_graph_html(graph("Ahrefs", "Howard & Ruder"), dark=False)

    assert "popup.innerHTML" in document
    escaped = [t for t in titles(document) if t.startswith("Howard")]
    assert escaped == ["Howard &amp; Ruder · Technology"], f"got {escaped!r}"


def test_the_safe_tooltip_branch_is_what_ships_for_an_ordinary_corpus():
    """Without a 'href' anywhere, the document stays on vis-network's own popup,
    which sets `innerText` and holds no innerHTML at all. If pyvis ever changes
    which branch is the default, this fails rather than going quiet."""
    document = build_graph_html(graph("BERT", "Google", "Digital Twin"), dark=False)

    assert "popup.innerHTML" not in document
    assert [t.split(" · ")[0] for t in titles(document)] == ["BERT", "Google", "Digital Twin"]
