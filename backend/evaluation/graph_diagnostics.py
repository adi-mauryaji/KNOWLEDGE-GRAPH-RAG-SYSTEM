"""Step 0: does the graph hold cross-document structure at all?

Seven measurements (D1-D7) against the live Neo4j graph, with thresholds fixed BEFORE the
run so the verdict is mechanical. The project has repeatedly explained a weak graph after
the fact; this answers the prior question instead - is there anything in the graph for a
retriever to find, or has every retrieval number been measuring an empty room?

Reads only. No LLM call, no writes, so a run is Rs 0 and repeatable.

    python -m evaluation.graph_diagnostics [--json out.json] [--tenant default]
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict

from evaluation.run import scan_documents
from graph.neo4j_client import get_neo4j_session
from utils.config import get_settings
from vector_store.qdrant_client import get_qdrant_client

# --- thresholds, fixed before the measurement (see the 2026-12-08 session) -------------
T_SHARED_EMPTY = 50        # < this many multi-document entities -> the graph has nothing
T_SHARED_RICH = 200        # > this -> the graph is populated, the problem is ranking
T_HUB_FRACTION = 0.30      # top entity in > 30% of chunks -> name-match retrieval is doomed
T_CONNECTED_GOOD = 0.66    # GraphRAG-Bench: corpora where graphs pay off
T_CONNECTED_SPARSE = 0.40  # GraphRAG-Bench: corpora too sparse for graphs to help
HUB_DEGREE_SKIP = 200      # entities above this degree are reported, not path-expanded
MAX_PAIRS = 3_000_000


def loose_key(name: str) -> str:
    """Aggressive canonical form, to estimate what entity resolution would merge.

    Deliberately cheap and stdlib-only: lowercase, drop accents and punctuation, drop a
    parenthetical, drop a trailing plural 's'. This UNDER-estimates (it cannot see
    "DT" = "Digital Twin"), so the number it reports is a floor, not a guess.
    """
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = " ".join(s.split())
    return re.sub(r"\b(\w{4,})s\b", r"\1", s)


def fetch(tenant: str) -> dict:
    with get_neo4j_session() as s:
        chunks = {r["id"]: r["doc"] for r in s.run(
            "CYPHER 25 MATCH (c:Chunk) WHERE c.tenantId = $t "
            "RETURN c.id AS id, c.documentId AS doc", t=tenant)}
        skipped_row = s.run(
            "CYPHER 25 MATCH (c:Chunk) WHERE c.tenantId = $t AND c.extractionSkipped "
            "RETURN count(c) AS n", t=tenant).single()
        skipped = int(skipped_row["n"]) if skipped_row else 0
        ents = {r["eid"]: {"name": r["name"], "type": r["type"], "chunks": r["chunks"]}
                for r in s.run(
                    "CYPHER 25 MATCH (e:Entity) WHERE e.tenantId = $t "
                    "OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e) "
                    "RETURN elementId(e) AS eid, e.name AS name, e.type AS type, "
                    "collect(c.id) AS chunks", t=tenant)}
        per_doc = [dict(r) for r in s.run(
            "CYPHER 25 MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) WHERE d.tenantId = $t "
            "OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity) "
            "RETURN d.id AS doc, count(DISTINCT c) AS chunks, "
            "count(DISTINCT CASE WHEN c.extractionSkipped THEN c END) AS skipped, "
            "count(DISTINCT CASE WHEN e IS NOT NULL THEN c END) AS covered "
            "ORDER BY chunks DESC", t=tenant)]
        doc_nodes = (s.run(
            "CYPHER 25 MATCH (d:Document {tenantId: $t}) RETURN count(d) AS n",
            t=tenant).single() or {"n": 0})["n"]
        citations = dict(s.run("""
            CYPHER 25
            MATCH (w:Work {tenantId: $t})
            OPTIONAL MATCH (:Document)-[c:CITES]->(w)
            RETURN count(DISTINCT w) AS works, count(c) AS cites
        """, t=tenant).single() or {"works": 0, "cites": 0})
        citations["doc_to_doc"] = (s.run("""
            CYPHER 25
            MATCH (a:Document {tenantId: $t})-[:CITES]->(:Work)-[:IS_DOCUMENT]->(b:Document)
            WHERE a <> b RETURN count(*) AS n
        """, t=tenant).single() or {"n": 0})["n"]
        citations["cocitation_pairs"] = (s.run("""
            CYPHER 25
            MATCH (a:Document {tenantId: $t})-[:CITES]->(w:Work)<-[:CITES]-(b:Document)
            WHERE a.id < b.id AND NOT EXISTS { (w)-[:IS_DOCUMENT]->(:Document) }
            RETURN count(DISTINCT [a.id, b.id]) AS n
        """, t=tenant).single() or {"n": 0})["n"]
        citations["unidentified_documents"] = (s.run("""
            CYPHER 25
            MATCH (d:Document {tenantId: $t})
            WHERE coalesce(d.workKeys, []) = []
            RETURN count(d) AS n
        """, t=tenant).single() or {"n": 0})["n"]
        edges = [(r["a"], r["b"], r["type"], r["cids"] or []) for r in s.run(
            "CYPHER 25 MATCH (a:Entity)-[r]->(b:Entity) "
            "WHERE a.tenantId = $t AND b.tenantId = $t "
            "RETURN elementId(a) AS a, elementId(b) AS b, type(r) AS type, "
            "r.chunkIds AS cids", t=tenant)]
    stored: dict[str, int] = {}
    stored_error = None
    try:
        settings = get_settings()
        for (filename, doc_id), n in scan_documents(
                get_qdrant_client(), settings.COLLECTION_NAME, tenant).items():
            stored[doc_id] = n
    except Exception as exc:                      # Qdrant down: say so, do not guess
        stored_error = str(exc)[:120]
    return {"chunks": chunks, "skipped": skipped, "entities": ents,
            "edges": edges, "per_doc": per_doc, "stored": stored,
            "stored_error": stored_error, "citations": citations,
            "document_nodes": doc_nodes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", default="default")
    ap.add_argument("--json")
    args = ap.parse_args()

    g = fetch(args.tenant)
    chunks, ents, edges = g["chunks"], g["entities"], g["edges"]
    if not ents:
        print("no entities for tenant " + args.tenant + " - nothing to diagnose")
        return 1

    docs_of = {eid: {chunks[c] for c in e["chunks"] if c in chunks} for eid, e in ents.items()}
    n_docs = g["document_nodes"]
    docs_with_chunks = len({d for d in chunks.values() if d})
    R: dict = {"tenant": args.tenant, "documents": n_docs,
               "documents_with_chunks": docs_with_chunks, "chunks": len(chunks),
               "chunks_skipped_as_references": g["skipped"],
               "entities": len(ents), "entity_entity_edges": len(edges)}

    gaps = []
    for d in g["per_doc"]:
        authoritative = g["stored"].get(d["doc"], d["chunks"])
        missing = authoritative - d["skipped"] - d["covered"]
        if missing > 0:
            gaps.append({"doc": d["doc"], "chunks_in_graph": d["chunks"],
                         "chunks_stored": authoritative, "skipped": d["skipped"],
                         "covered": d["covered"], "missing": missing})
    R["coverage_gaps"] = gaps
    R["chunks_stored_total"] = sum(g["stored"].values()) or None
    R["qdrant_unreachable"] = g["stored_error"]
    print(f"corpus: {n_docs} :Document nodes ({docs_with_chunks} with chunks in the graph) · "
          f"{len(chunks)} chunks ({g['skipped']} skipped as references) · "
          f"{len(ents)} entities · {len(edges)} edges")
    if n_docs > docs_with_chunks:
        print(f"  NOTE: {n_docs - docs_with_chunks} documents have no :Chunk node. :Chunk and "
              "HAS_CHUNK are written by entity extraction, so a document ingested with "
              "SKIP_EXTRACTION reaches the graph as a :Document with citations and nothing else.\n")
    else:
        print()

    if g["stored_error"]:
        print(f"  WARNING: Qdrant unreachable ({g['stored_error']}), so graph completeness "
              "could not be checked and D1/D3 carry no verdict.\n")
    if gaps:
        print("  INCOMPLETE GRAPH: " + "; ".join(
            f"{d['doc'][:12]} has {d['covered']} covered + {d['skipped']} skipped of "
            f"{d['chunks_stored']} stored chunks, {d['missing']} missing" for d in gaps))
        print("  -> D1 and D3 are biased LOW; the structural findings (D4, D5) are not.\n")

    # D1 - how many entities span more than one document?
    spread = Counter(len(d) for d in docs_of.values())
    shared = sum(n for k, n in spread.items() if k >= 2)
    R["D1_document_spread"] = dict(sorted(spread.items()))
    R["D1_entities_in_2plus_documents"] = shared
    print("D1  entity document-spread:  " +
          " · ".join(f"{k} doc{'s' if k > 1 else ''}: {v}" for k, v in sorted(spread.items())))
    print(f"    entities in 2+ documents: {shared} of {len(ents)} "
          f"({shared / len(ents):.1%})")

    # D3 - what would entity resolution add? (floor estimate)
    groups = defaultdict(list)
    for eid, e in ents.items():
        groups[loose_key(e["name"])].append(eid)
    merged_shared, merge_gain = 0, 0
    for k, members in groups.items():
        if len(members) < 2:
            continue
        merge_gain += len(members) - 1
        union = set().union(*(docs_of[m] for m in members))
        if len(union) >= 2 and not any(len(docs_of[m]) >= 2 for m in members):
            merged_shared += 1
    R["D3_duplicate_entities_mergeable"] = merge_gain
    R["D3_new_shared_entities_after_merge"] = merged_shared
    R["D3_shared_after_merge"] = shared + merged_shared
    print(f"\nD3  alias blindness (floor): {merge_gain} entities are duplicates of another "
          f"under a loose key")
    print(f"    entity resolution would newly make {merged_shared} entities cross-document "
          f"-> shared becomes {shared + merged_shared}")

    # D2 - which entities are actually shared, and are they useful?
    shared_list = sorted(((len(docs_of[e]), len(ents[e]["chunks"]), ents[e]["name"],
                           ents[e]["type"]) for e in ents if len(docs_of[e]) >= 2),
                         reverse=True)
    R["D2_top_shared_entities"] = [{"name": n, "type": t, "documents": d, "chunks": c}
                                   for d, c, n, t in shared_list[:40]]
    print("\nD2  shared entities, most-spread first:")
    for d, c, n, t in shared_list[:15]:
        print(f"    {d} docs · {c:4} chunks · {t:12} · {n[:60]}")
    if not shared_list:
        print("    NONE - every entity belongs to exactly one document")

    # D4 - relationships whose evidence spans documents
    cross_rel = sum(1 for _, _, _, cids in edges
                    if len({chunks[c] for c in cids if c in chunks}) > 1)
    endpoint_cross = sum(1 for a, b, _, _ in edges if docs_of[a] and docs_of[b]
                         and not (docs_of[a] & docs_of[b]))
    R["D4_edges_with_evidence_in_2plus_documents"] = cross_rel
    R["D4_edges_whose_endpoints_share_no_document"] = endpoint_cross
    print(f"\nD4  edges with evidence in 2+ documents: {cross_rel} of {len(edges)}")
    print(f"    edges whose two endpoints share no document: {endpoint_cross}")

    # D5 - hubs
    by_chunks = sorted(((len(e["chunks"]), e["name"], e["type"]) for e in ents.values()),
                       reverse=True)
    top_frac = by_chunks[0][0] / len(chunks) if chunks else 0.0
    R["D5_top_entities"] = [{"name": n, "type": t, "chunks": c} for c, n, t in by_chunks[:20]]
    R["D5_top_entity_chunk_fraction"] = round(top_frac, 4)
    print("\nD5  most-mentioned entities (hub check):")
    for c, n, t in by_chunks[:12]:
        print(f"    {c:4} chunks ({c / len(chunks):5.1%}) · {t:12} · {n[:55]}")

    # D6 - connectivity, comparable to GraphRAG-Bench appendix E
    deg = Counter()
    for a, b, _, _ in edges:
        deg[a] += 1
        deg[b] += 1
    connected = sum(1 for e in ents if deg[e] > 0)
    prop = connected / len(ents)
    total_chars_proxy = len(chunks) * 512  # chunk_size is 512 tokens
    R["D6_connected_entity_proportion"] = round(prop, 4)
    R["D6_avg_degree"] = round(sum(deg.values()) / len(ents), 3)
    R["D6_avg_degree_per_1k_tokens"] = round(sum(deg.values()) / (total_chars_proxy / 1000), 3)
    print(f"\nD6  non-isolated entities: {connected} of {len(ents)} ({prop:.1%})")
    print(f"    avg degree {R['D6_avg_degree']} · per 1k tokens {R['D6_avg_degree_per_1k_tokens']}")
    print(f"    GraphRAG-Bench reference: {T_CONNECTED_SPARSE:.0%} = too sparse for graphs, "
          f"{T_CONNECTED_GOOD:.0%} = graphs pay off")

    # D7 - A-B-C bridges across documents (Swanson closed-discovery shape)
    adj = defaultdict(set)
    for a, b, _, _ in edges:
        adj[a].add(b)
        adj[b].add(a)
    hubs = [e for e in adj if len(adj[e]) > HUB_DEGREE_SKIP]
    bridges, pairs, capped = set(), 0, False
    for b, nbrs in adj.items():
        if len(nbrs) > HUB_DEGREE_SKIP:
            continue
        ns = sorted(nbrs)
        for i, a in enumerate(ns):
            for c in ns[i + 1:]:
                pairs += 1
                if pairs > MAX_PAIRS:
                    capped = True
                    break
                if docs_of[a] and docs_of[c] and not (docs_of[a] & docs_of[c]):
                    bridges.add((a, c))
            if capped:
                break
        if capped:
            break
    R["D7_cross_document_bridge_pairs"] = len(bridges)
    R["D7_pairs_examined"] = pairs
    R["D7_hub_entities_skipped"] = [{"name": ents[h]["name"], "degree": len(adj[h])}
                                    for h in sorted(hubs, key=lambda x: -len(adj[x]))[:10]]
    R["D7_capped"] = capped
    print(f"\nD7  A-B-C pairs in different documents, connected through a shared neighbour: "
          f"{len(bridges)}")
    print(f"    ({pairs:,} candidate pairs examined{', CAPPED' if capped else ''}; "
          f"{len(hubs)} hub entities above degree {HUB_DEGREE_SKIP} skipped)")
    if bridges:
        print("    examples:")
        for a, c in list(sorted(bridges, key=lambda p: ents[p[0]]["name"]))[:5]:
            print(f"      {ents[a]['name'][:34]:34} <-> {ents[c]['name'][:34]}")

    # D8 - citation structure (ADR-017): the edge type that CAN cross a document
    cit = g["citations"]
    R["D8_citations"] = dict(cit)
    print(f"\nD8  citations: {cit['works']} :Work nodes · {cit['cites']} CITES edges")
    print(f"    document -> document (cited work is ingested): {cit['doc_to_doc']}")
    print(f"    co-citation pairs (two documents, one ABSENT shared work): "
          f"{cit['cocitation_pairs']}")
    print(f"    documents carrying no identifier of their own (can cite, cannot be cited): "
          f"{cit['unidentified_documents']} of {n_docs}")

    # --- mechanical verdicts ----------------------------------------------------------
    v = []
    eff_shared = shared + merged_shared
    if (gaps or g["stored_error"]) and eff_shared < T_SHARED_EMPTY:
        v.append(("D1/D3", "INCONCLUSIVE - graph is incomplete",
                  f"{eff_shared} shared entities is under the {T_SHARED_EMPTY} threshold, but "
                  f"{sum(d['missing'] for d in gaps)} stored chunks never reached the graph, "
                  "so this number is biased low. "
                  "Re-measure after completing the graph before concluding anything from D1."))
    elif eff_shared < T_SHARED_EMPTY:
        v.append(("D1/D3", "GRAPH IS EMPTY of cross-document structure",
                  f"{eff_shared} shared entities even after merging aliases, under {T_SHARED_EMPTY}. "
                  "Every graph retrieval number so far was measuring an empty room."))
    elif eff_shared > T_SHARED_RICH:
        v.append(("D1/D3", "GRAPH IS POPULATED - the problem is ranking, not existence",
                  f"{eff_shared} shared entities, over {T_SHARED_RICH}. "
                  "A traversal-based retriever (HippoRAG shape) is justified."))
    else:
        v.append(("D1/D3", "INCONCLUSIVE", f"{eff_shared} shared entities, between "
                  f"{T_SHARED_EMPTY} and {T_SHARED_RICH}."))

    if top_frac > T_HUB_FRACTION:
        v.append(("D5", "NAME-MATCH RETRIEVAL IS DOOMED BY DESIGN",
                  f"'{by_chunks[0][1]}' is in {top_frac:.1%} of all chunks, over "
                  f"{T_HUB_FRACTION:.0%}. Any question containing that word matches most of the "
                  "corpus, so no RRF weight can rescue the current retriever."))
    else:
        v.append(("D5", "no single dominating hub",
                  f"top entity covers {top_frac:.1%} of chunks, under {T_HUB_FRACTION:.0%}."))

    if prop < T_CONNECTED_SPARSE:
        v.append(("D6", "CORPUS TOO SPARSE FOR A GRAPH",
                  f"{prop:.1%} connected, below the {T_CONNECTED_SPARSE:.0%} that "
                  "GraphRAG-Bench calls too sparse. Scaling the corpus is a precondition, "
                  "not an optimisation."))
    elif prop >= T_CONNECTED_GOOD:
        v.append(("D6", "connectivity is in the range where graphs pay off",
                  f"{prop:.1%} connected, at or above {T_CONNECTED_GOOD:.0%}."))
    else:
        v.append(("D6", "connectivity is middling",
                  f"{prop:.1%} connected, between {T_CONNECTED_SPARSE:.0%} and "
                  f"{T_CONNECTED_GOOD:.0%}."))

    if endpoint_cross == 0:
        v.append(("D4", "NO EDGE CAN BRIDGE TWO DOCUMENTS - ARCHITECTURAL, NOT DATA",
                  f"0 of {len(edges)} relationships join entities from different documents. "
                  "Relationships are extracted inside one chunk, so both endpoints always come "
                  "from the same document by construction. The graph can only bridge documents "
                  "through shared entity NODES, never through an edge - and re-ingesting more "
                  "text cannot change that."))
    else:
        v.append(("D4", f"{endpoint_cross} edges join entities from different documents", ""))

    if not bridges:
        v.append(("D7", "NOTHING TO DISCOVER",
                  "no entity pair in different documents is joined through a shared neighbour. "
                  "The project's stated purpose has no material to work on in this corpus."))
    else:
        v.append(("D7", f"{len(bridges)} cross-document bridges exist",
                  "the connections the project promises are present in the graph; "
                  "whether retrieval surfaces them is a separate question."))

    cross_doc_total = cit["doc_to_doc"] + cit["cocitation_pairs"]
    if cross_doc_total == 0 and endpoint_cross == 0:
        v.append(("D8", "THE GRAPH HOLDS NO CROSS-DOCUMENT EDGE OF ANY KIND",
                  "no entity edge can cross a document (D4) and no citation edge does either. "
                  "Nothing in the graph connects two documents; the project's purpose has no "
                  "material here."))
    elif cross_doc_total:
        v.append(("D8", f"{cross_doc_total} cross-document citation connections exist",
                  f"{cit['doc_to_doc']} document-to-document citations and "
                  f"{cit['cocitation_pairs']} co-citation pairs, against {endpoint_cross} "
                  "entity edges that cross a document. Citations carry what entities cannot; "
                  "whether retrieval uses them is a separate question."))

    R["verdicts"] = [{"measurement": a, "verdict": b, "detail": c} for a, b, c in v]
    print("\n" + "=" * 78 + "\nVERDICTS (thresholds fixed before the run)\n" + "=" * 78)
    for a, b, c in v:
        print(f"  [{a}] {b}\n        {c}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(R, f, indent=2)
        print(f"\njson -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
