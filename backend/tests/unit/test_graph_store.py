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
