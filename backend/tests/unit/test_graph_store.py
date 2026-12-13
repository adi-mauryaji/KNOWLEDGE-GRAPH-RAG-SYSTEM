"""Graph model v2 on a real Neo4j (2025.01+). Each test uses its own tenant and removes its
documents afterwards; skipped when Neo4j is not reachable."""
import uuid

import pytest

from core.ids import uuid7
from graph.neo4j_graph_store import Neo4jGraphStore, entity_key, lucene_query
from models.graph import Entity, Relationship


def test_entity_key_normalises_case_and_spaces():
    assert entity_key("  Mountain   View ") == entity_key("mountain view") == "mountain view"


def test_lucene_query_keeps_words_only():
    assert lucene_query('who CREATED "BERT"? (AND) a*b:c') == "who created bert and"
    assert lucene_query("?? !") == ""


@pytest.fixture
def store():
    from graph.neo4j_client import get_driver, init_neo4j
    try:
        get_driver().verify_connectivity()
    except Exception as e:
        pytest.skip(f"Neo4j not reachable: {e}")
    init_neo4j()
    yield Neo4jGraphStore()


def ents(*names):
    types = {"BERT": "Technology", "Transformer": "Technology", "Google": "Organization", "Qdrant": "Technology"}
    return [Entity(name=n, type=types.get(n, "Concept")) for n in names]


@pytest.mark.integration
def test_a_rare_entity_outranks_a_hub_one_and_the_document_filter_does_not_reprice_it(store):
    """ADR-046: the chunk score is `sum(weight * log(1 + N/df))`, not `sum(weight)`.

    Both entity names are two tokens holding `zebra` once, so the full-text index scores the
    names identically and the OLD formula gave all six chunks the same score - leaving the
    order to `chunk_id`, which is creation time. The rare entity's chunk is written LAST here
    on purpose, so under the old tie-break it came last and under IDF it comes first.
    """
    import math

    tenant = f"t-{uuid.uuid4()}"
    doc_hub, doc_rare = str(uuid7()), str(uuid7())
    hub_chunks = [str(uuid7()) for _ in range(5)]
    rare_chunk = str(uuid7())
    try:
        for chunk in hub_chunks:  # df 5
            store.build_from_extraction([Entity(name="zebra habitat", type="Concept")], [],
                                        doc_hub, chunk, tenant)
        store.build_from_extraction([Entity(name="zebra crossing", type="Concept")], [],
                                    doc_rare, rare_chunk, tenant)  # df 1, newest chunk_id

        hits = dict(store.search("zebra", 10, None, tenant))
        assert set(hits) == {rare_chunk, *hub_chunks}
        # the singleton wins, although its chunk_id sorts last of the six
        assert max(hits, key=lambda c: (hits[c], c)) == rare_chunk
        # and it wins by the ratio the formula predicts: N=6, so log(7)/log(1+6/5)
        expected = math.log(1 + 6 / 1) / math.log(1 + 6 / 5)
        assert hits[rare_chunk] / hits[hub_chunks[0]] == pytest.approx(expected, rel=0.02)
        # the five hub chunks share a score, so IDF separates entities and not chunks
        assert len({round(hits[c], 9) for c in hub_chunks}) == 1

        # df is corpus-wide: narrowing to one document changes WHICH chunks come back, never
        # what an entity is worth, so a returned chunk keeps the score it had unfiltered
        filtered = dict(store.search("zebra", 10, [doc_hub], tenant))
        assert set(filtered) == set(hub_chunks)
        assert filtered[hub_chunks[0]] == pytest.approx(hits[hub_chunks[0]], rel=1e-9)
    finally:
        for doc in (doc_hub, doc_rare):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_write_search_filter_and_delete(store):
    tenant, other = f"t-{uuid.uuid4()}", f"t-{uuid.uuid4()}"
    doc_a, doc_b, doc_other = (str(uuid7()) for _ in range(3))
    a1, a2, b1, o1 = (str(uuid7()) for _ in range(4))
    try:
        store.build_from_extraction(ents("BERT", "Google"), [Relationship(source="BERT", target="Google", type="CREATED_BY")],
                                    doc_a, a1, tenant)
        store.build_from_extraction(ents("BERT", "Transformer"), [Relationship(source="BERT", target="Transformer", type="USES")],
                                    doc_a, a2, tenant)
        store.build_from_extraction(ents("bert", "Qdrant"), [], doc_b, b1, tenant)  # same entity, other spelling
        store.build_from_extraction(ents("BERT"), [], doc_other, o1, other)

        # lowercase question still finds the entity (issue 5); chunks mentioning BERT rank first
        hits = store.search("who created bert", 10, None, tenant)
        assert {c for c, _ in hits} == {a1, a2, b1}
        # document filter applies on the graph path too (issue 5)
        assert {c for c, _ in store.search("bert", 10, [doc_b], tenant)} == {b1}
        # a neighbour's chunk is found through the relationship, at a lower score
        google = dict(store.search("google", 10, None, tenant))
        assert google[a1] > google.get(a2, 0) > 0
        # tenants never see each other
        assert {c for c, _ in store.search("bert", 10, None, other)} == {o1}

        view = store.subgraph(tenant)
        assert sorted(n["name"] for n in view["nodes"]) == ["BERT", "Google", "Qdrant", "Transformer"]
        assert sorted(e["type"] for e in view["edges"]) == ["CREATED_BY", "USES"]
        assert sorted(n["name"] for n in store.subgraph(tenant, doc_id=doc_b)["nodes"]) == ["BERT", "Qdrant"]

        # deleting doc_a removes its evidence: both relationships go, BERT stays (doc_b mentions it)
        store.delete_document_graph(doc_a)
        view = store.subgraph(tenant)
        assert sorted(n["name"] for n in view["nodes"]) == ["BERT", "Qdrant"]
        assert view["edges"] == []
        assert {c for c, _ in store.search("bert", 10, None, tenant)} == {b1}
    finally:
        for doc in (doc_a, doc_b, doc_other):
            store.delete_document_graph(doc)
    assert store.subgraph(tenant)["nodes"] == [] and store.subgraph(other)["nodes"] == []


@pytest.mark.integration
def test_shared_relationship_keeps_evidence_from_the_other_document(store):
    tenant = f"t-{uuid.uuid4()}"
    doc_a, doc_b = str(uuid7()), str(uuid7())
    a1, b1 = str(uuid7()), str(uuid7())
    rel = [Relationship(source="BERT", target="Google", type="CREATED_BY")]
    try:
        store.build_from_extraction(ents("BERT", "Google"), rel, doc_a, a1, tenant)
        store.build_from_extraction(ents("BERT", "Google"), rel, doc_b, b1, tenant)
        store.delete_document_graph(doc_a)
        assert [e["type"] for e in store.subgraph(tenant)["edges"]] == ["CREATED_BY"]
    finally:
        store.delete_document_graph(doc_a)
        store.delete_document_graph(doc_b)


# --- citations (ADR-016): the cross-document edge an entity graph cannot represent -------

def _cite_counts(tenant):
    """(document->document citation edges, co-citation bridges through an absent work)"""
    from graph.neo4j_client import get_neo4j_session
    with get_neo4j_session() as session:
        pairs = [(r["a"], r["b"]) for r in session.run("""
            CYPHER 25
            MATCH (a:Document {tenantId: $t})-[:CITES]->(:Work)-[:IS_DOCUMENT]->(b:Document)
            WHERE a <> b RETURN a.id AS a, b.id AS b ORDER BY a, b""", t=tenant)]
        bridges = [(r["a"], r["b"], r["w"]) for r in session.run("""
            CYPHER 25
            MATCH (a:Document {tenantId: $t})-[:CITES]->(w:Work)<-[:CITES]-(b:Document)
            WHERE a.id < b.id AND NOT EXISTS { (w)-[:IS_DOCUMENT]->(:Document) }
            RETURN a.id AS a, b.id AS b, w.key AS w ORDER BY a, b""", t=tenant)]
    return pairs, bridges


def _works(tenant):
    from graph.neo4j_client import get_neo4j_session
    with get_neo4j_session() as session:
        return [r["k"] for r in session.run(
            "CYPHER 25 MATCH (w:Work {tenantId: $t}) RETURN w.key AS k ORDER BY k", t=tenant)]


@pytest.mark.integration
def test_citations_resolve_retroactively_and_bridge_through_an_absent_work(store):
    """The property that matters: a citation edge crosses documents, and resolution is not
    order-dependent — ingesting B has to resolve the A->B edge that A alone could not."""
    tenant = f"t-{uuid.uuid4()}"
    a, b, c = (str(uuid7()) for _ in range(3))
    absent = "arxiv:2000.00009"
    try:
        # A cites B (ingested later) and a work never ingested
        assert store.record_citations(a, tenant, ["arxiv:1000.00001"],
                                      ["arxiv:1000.00002", absent]) == 0
        # ingesting B resolves the edge A was already waiting on
        assert store.record_citations(b, tenant, ["arxiv:1000.00002"], [absent]) == 1
        # C carries no identifier of its own — it can still cite
        assert store.record_citations(c, tenant, [], ["arxiv:1000.00001"]) == 2

        pairs, bridges = _cite_counts(tenant)
        # compared as sets: uuid7 ids are time-ordered but not monotonic inside one
        # millisecond, so the Cypher ORDER BY is not a property worth asserting
        assert set(pairs) == {(a, b), (c, a)}
        assert {frozenset((x, y)) for x, y, _ in bridges} == {frozenset((a, b))}, \
            "two documents citing one absent work is a bridge"
        assert [w for _, _, w in bridges] == [absent]
        assert set(_works(tenant)) == {"arxiv:1000.00001", "arxiv:1000.00002", absent}
    finally:
        for doc in (a, b, c):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_a_document_never_cites_itself_in_the_graph(store):
    tenant, doc = f"t-{uuid.uuid4()}", str(uuid7())
    try:
        assert store.record_citations(doc, tenant, ["arxiv:1000.00003"], ["arxiv:1000.00003"]) == 0
        pairs, _ = _cite_counts(tenant)
        assert pairs == []
    finally:
        store.delete_document_graph(doc)


@pytest.mark.integration
def test_recording_citations_twice_is_idempotent(store):
    tenant = f"t-{uuid.uuid4()}"
    a, b = str(uuid7()), str(uuid7())
    try:
        store.record_citations(a, tenant, ["arxiv:1000.00004"], ["arxiv:1000.00005"])
        store.record_citations(b, tenant, ["arxiv:1000.00005"], [])
        first, _ = _cite_counts(tenant)
        store.record_citations(a, tenant, ["arxiv:1000.00004"], ["arxiv:1000.00005"])
        again, _ = _cite_counts(tenant)
        assert first == again == [(a, b)]
        assert _works(tenant) == ["arxiv:1000.00005"]
    finally:
        for doc in (a, b):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_deleting_a_document_leaves_no_citation_residue(store):
    """A :Work only its deleted citer pointed at must go; one another document still cites stays."""
    tenant = f"t-{uuid.uuid4()}"
    a, b = str(uuid7()), str(uuid7())
    try:
        store.record_citations(a, tenant, [], ["arxiv:1000.00006", "arxiv:1000.00007"])
        store.record_citations(b, tenant, [], ["arxiv:1000.00007"])
        store.delete_document_graph(a)
        assert _works(tenant) == ["arxiv:1000.00007"], "a's exclusive work is gone, b's stays"
    finally:
        store.delete_document_graph(b)


@pytest.mark.integration
def test_related_documents_hops_both_ways_and_never_back_to_the_seed(store):
    """The retriever does not know which end of a citation dense search found, so the hop has
    to work from either. Seeds are excluded, or the expansion would return what it started on."""
    tenant = f"t-{uuid.uuid4()}"
    a, b = (str(uuid7()) for _ in range(2))
    try:
        store.record_citations(a, tenant, ["arxiv:1000.00001"], ["arxiv:1000.00002"])
        store.record_citations(b, tenant, ["arxiv:1000.00002"], [])

        forward = store.related_documents([a], tenant)
        assert [(doc, how) for doc, _, how in forward] == [(b, ["cites"])]

        backward = store.related_documents([b], tenant)
        assert [(doc, how) for doc, _, how in backward] == [(a, ["cited_by"])]

        # both seeds together: each is the other's only relation, so nothing is left to return
        assert store.related_documents([a, b], tenant) == []
        assert store.related_documents([], tenant) == []
    finally:
        for doc in (a, b):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_a_second_hop_reaches_a_document_no_single_citation_edge_connects(store):
    """a cites b, b cites c: c is two hops from a and one citation edge cannot say so.

    This is the kyllo -> smith-v-maryland -> us-v-miller shape, which the live corpus has, and
    the corpus-wide figure that justifies the depth: 91 document pairs at one hop, 81 more at
    exactly two (2026-12-10). Default stays 1 hop, so the depth has to be asked for.
    """
    tenant = f"t-{uuid.uuid4()}"
    a, b, c = (str(uuid7()) for _ in range(3))
    try:
        store.record_citations(a, tenant, ["arxiv:3000.00001"], ["arxiv:3000.00002"])
        store.record_citations(b, tenant, ["arxiv:3000.00002"], ["arxiv:3000.00003"])
        store.record_citations(c, tenant, ["arxiv:3000.00003"], [])

        one_hop = {doc: how for doc, _, how in store.related_documents([a], tenant)}
        assert set(one_hop) == {b}, "c is out of reach at the default depth"

        two_hops = {doc: (weight, how) for doc, weight, how
                    in store.related_documents([a], tenant, max_hops=2)}
        assert set(two_hops) == {b, c}
        assert two_hops[c][1] == ["cites@2"], "the chain names its length"
        assert two_hops[c][0] == pytest.approx(1.0), "a hop farther is worth half of 2.0"
        assert two_hops[b][0] > two_hops[c][0], "the nearer document still ranks first"

        # and from the far end, because the retriever does not know which end it found
        backward = {doc: how for doc, _, how in store.related_documents([c], tenant, max_hops=2)}
        assert backward == {b: ["cited_by"], a: ["cited_by@2"]}
    finally:
        for doc in (a, b, c):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_the_hop_depth_is_validated_not_interpolated(store):
    """The depth is formatted into the query text, because Neo4j rejects a parameter in a
    quantifier bound. So it is clamped, and a caller cannot put anything but an int there."""
    from graph.neo4j_graph_store import Neo4jGraphStore

    assert "{1,1}" in Neo4jGraphStore._related_documents_cypher(0)
    assert "{1,1}" in Neo4jGraphStore._related_documents_cypher(-5)
    assert "{1,3}" in Neo4jGraphStore._related_documents_cypher(99)
    with pytest.raises((TypeError, ValueError)):
        Neo4jGraphStore._related_documents_cypher("2; MATCH (n) DETACH DELETE n")  # type: ignore[arg-type]


@pytest.mark.integration
def test_co_citation_weight_falls_as_more_documents_cite_the_shared_work(store):
    """Sharing a work almost nobody cites says more than sharing Adam. Measured on the corpus,
    583 of 743 cited works have a single citing document and the works shared by four or more
    are datasets and optimizers, so the weight is 1/citers."""
    tenant = f"t-{uuid.uuid4()}"
    a, b, c, d = (str(uuid7()) for _ in range(4))
    rare, common = "arxiv:2000.00001", "arxiv:2000.00002"
    try:
        store.record_citations(a, tenant, ["arxiv:1000.00001"], [rare, common])
        store.record_citations(b, tenant, ["arxiv:1000.00002"], [rare])
        store.record_citations(c, tenant, ["arxiv:1000.00003"], [common])
        store.record_citations(d, tenant, ["arxiv:1000.00004"], [common])

        related = {doc: (weight, how) for doc, weight, how in store.related_documents([a], tenant)}
        assert set(related) == {b, c, d}
        # `rare` has 2 citing documents, `common` has 3
        assert related[b][0] == pytest.approx(1 / 2)
        assert related[c][0] == pytest.approx(1 / 3) == related[d][0]
        assert related[b][0] > related[c][0], "the rarer shared work must weigh more"
        assert all(how == ["co_cited"] for _, how in related.values())
    finally:
        for doc in (a, b, c, d):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_a_direct_citation_outranks_a_few_shared_works_but_not_many(store):
    """Where the two kinds of evidence cross over. A direct citation is 2.0 and a work shared
    with one other document is 1/2, so four shared works tie and five win. That is intended:
    llama.pdf and chinchilla.pdf share five works and their direct edge is written as a title
    the extractor cannot read, so co-citation is the only way x08's pair is reachable."""
    tenant = f"t-{uuid.uuid4()}"
    seed, cited, shared = (str(uuid7()) for _ in range(3))
    try:
        def works(n):
            return [f"arxiv:2000.0000{i}" for i in range(1, n + 1)]

        # three shared works: the direct citation still wins
        store.record_citations(seed, tenant, ["arxiv:1000.00001"], ["arxiv:1000.00002"] + works(3))
        store.record_citations(cited, tenant, ["arxiv:1000.00002"], [])
        store.record_citations(shared, tenant, ["arxiv:1000.00003"], works(3))

        related = store.related_documents([seed], tenant)
        assert [doc for doc, _, _ in related] == [cited, shared]
        assert related[0][1] == pytest.approx(2.0) and related[1][1] == pytest.approx(3 / 2)
        assert related[0][2] == ["cites"] and related[1][2] == ["co_cited"]

        # five, and co-citation overtakes it - the crossover, pinned rather than assumed
        store.record_citations(seed, tenant, ["arxiv:1000.00001"], ["arxiv:1000.00002"] + works(5))
        store.record_citations(shared, tenant, ["arxiv:1000.00003"], works(5))
        overtaken = store.related_documents([seed], tenant)
        assert [doc for doc, _, _ in overtaken] == [shared, cited]
        assert overtaken[0][1] == pytest.approx(5 / 2)
    finally:
        for doc in (seed, cited, shared):
            store.delete_document_graph(doc)
