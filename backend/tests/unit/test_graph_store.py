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
