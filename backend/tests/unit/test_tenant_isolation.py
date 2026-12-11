"""Nothing written under one tenant is visible to another, on the LIVE adapters.

ADR-003 item 10 asked for a contract test per port, and @5b07cf6 delivered that for shape:
every port has an adapter and the adapter satisfies the Protocol. Tenant scoping is a
different kind of claim - it is about data, so a fake cannot answer it - and the ROADMAP
carried it as explicitly NOT written. The individual adapters did each have a tenant test
(`test_document_repository`, `test_qdrant_index`, `test_graph_store`), but `CitationSearch`
had none at all, which is the port that reaches OTHER documents: a leak there puts another
tenant's text in a user's answer.

Two things these are built to avoid:

- **Vacuous passing.** A cross-tenant assertion also passes when the setup wrote nothing, so
  every test here asserts the POSITIVE case in the same breath: the owning tenant does see
  its own row/point/node. An empty result on both sides fails.
- **Resting on an implicit invariant.** `_RELATED_*`'s co-citation branch counts citers with
  `MATCH (:Document)-[:CITES]->(w)` and checks `IS_DOCUMENT` with no tenant filter at all.
  That is safe ONLY because a `:Work` is keyed `(tenantId, key)`, so a Work reachable from
  this tenant's document belongs to this tenant. The weight test below uses the SAME work key
  in both tenants, so if Work identity ever stops carrying the tenant, it fails here rather
  than in someone's answer.

Skipped when the service is unreachable. Each test uses fresh random tenants and cleans up.
"""
from __future__ import annotations

import uuid

import pytest

from core.ids import uuid7
from graph.neo4j_graph_store import Neo4jGraphStore


@pytest.fixture
def store():
    from graph.neo4j_client import get_driver, init_neo4j
    try:
        get_driver().verify_connectivity()
    except Exception as e:
        pytest.skip(f"Neo4j not reachable: {e}")
    init_neo4j()
    yield Neo4jGraphStore()


def tenants() -> tuple[str, str]:
    return f"t-{uuid.uuid4()}", f"t-{uuid.uuid4()}"


@pytest.mark.integration
def test_the_citation_hop_never_returns_another_tenants_document(store):
    """Both tenants cite the SAME work keys, which is the arrangement that would leak if the
    hop filtered only the seed's tenant. Each must see its own partner and nothing else."""
    mine, yours = tenants()
    a, b, x, y = (str(uuid7()) for _ in range(4))
    try:
        store.record_citations(a, mine, ["arxiv:3000.00001"], ["arxiv:3000.00002"])
        store.record_citations(b, mine, ["arxiv:3000.00002"], [])
        store.record_citations(x, yours, ["arxiv:3000.00001"], ["arxiv:3000.00002"])
        store.record_citations(y, yours, ["arxiv:3000.00002"], [])

        assert [d for d, _, _ in store.related_documents([a], mine)] == [b], "sees its own"
        assert [d for d, _, _ in store.related_documents([x], yours)] == [y], "and only its own"
    finally:
        for doc in (a, b, x, y):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_a_second_hop_never_bridges_through_another_tenants_document(store):
    """The claim `_related_documents_cypher`'s docstring makes in words, asserted in data:
    "a bridge through another tenant's document would be a leak, not a connection"."""
    mine, yours = tenants()
    near, far, bridge = (str(uuid7()) for _ in range(3))
    try:
        store.record_citations(near, mine, ["arxiv:3100.00001"], ["arxiv:3100.00002"])
        # the only thing that could join `near` to `far` is a document of the OTHER tenant
        store.record_citations(bridge, yours, ["arxiv:3100.00002"], ["arxiv:3100.00003"])
        store.record_citations(far, mine, ["arxiv:3100.00003"], [])

        assert store.related_documents([near], mine, max_hops=2) == [], "no foreign bridge"

        # not vacuous: the same chain inside ONE tenant does reach two hops
        store.delete_document_graph(bridge)
        store.record_citations(bridge, mine, ["arxiv:3100.00002"], ["arxiv:3100.00003"])
        reached = {d for d, _, _ in store.related_documents([near], mine, max_hops=2)}
        assert reached == {bridge, far}, "the chain works when every link is the tenant's own"
    finally:
        for doc in (near, far, bridge):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_the_co_citation_weight_does_not_count_another_tenants_citers(store):
    """`1.0 / citers` is counted by a subquery with NO tenant filter, and the only reason that
    is sound is that a `:Work` is keyed (tenantId, key). Same key in both tenants, so this
    fails the day that stops being true - the weight would fall from 1/2 towards 1/5."""
    mine, yours = tenants()
    a, b = (str(uuid7()) for _ in range(2))
    theirs = [str(uuid7()) for _ in range(3)]
    shared = "arxiv:3200.00009"  # never ingested by anyone, so it stays an absent Work
    try:
        store.record_citations(a, mine, ["arxiv:3200.00001"], [shared])
        store.record_citations(b, mine, ["arxiv:3200.00002"], [shared])
        alone = {d: w for d, w, _ in store.related_documents([a], mine)}
        assert alone == pytest.approx({b: 0.5}), "two citers of an absent work: 1/2"

        for i, doc in enumerate(theirs):
            store.record_citations(doc, yours, [f"arxiv:3200.0010{i}"], [shared])

        assert {d: w for d, w, _ in store.related_documents([a], mine)} == pytest.approx(alone), \
            "three more citers in the other tenant changed nothing"
    finally:
        for doc in (a, b, *theirs):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_a_citation_is_not_resolved_by_another_tenants_document(store):
    """Resolution is retroactive (ADR-017), and retroactive across tenants would be the same
    leak arriving later: the edge appears when the other tenant happens to ingest."""
    mine, yours = tenants()
    citing, owner_elsewhere, owner_here = (str(uuid7()) for _ in range(3))
    key = "arxiv:3300.00007"
    try:
        assert store.record_citations(citing, mine, ["arxiv:3300.00001"], [key]) == 0
        # the other tenant ingests the cited work: must NOT resolve my edge
        store.record_citations(owner_elsewhere, yours, [key], [])
        assert store.related_documents([citing], mine) == [], "still unresolved"

        # not vacuous: my own tenant ingesting it does resolve the edge
        store.record_citations(owner_here, mine, [key], [])
        assert [d for d, _, _ in store.related_documents([citing], mine)] == [owner_here]
    finally:
        for doc in (citing, owner_elsewhere, owner_here):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_the_hop_refuses_to_cross_tenants_even_when_a_work_is_shared(store):
    """A guard rather than a discriminator, and it is worth saying which it is.

    Everything above is carried by ONE invariant: `record_citations` merges
    `(:Work {tenantId, key})`, so a Work reachable from this tenant's document is this
    tenant's. Verified by mutation - drop the tenantId from that MERGE and all four fail.

    This plants what `record_citations` cannot, one Work cited by two tenants, and asserts the
    hop still refuses to cross. **No single-filter mutation breaks it**, which is itself the
    finding: in Cypher a quantified group's last node is JUXTAPOSED with the node written
    after it, so `_RELATED_HEAD`'s `(d:Document {tenantId: $tenant})` and `_RELATED_MID`'s
    `(b:Document {tenantId: $tenant})` are two filters on ONE node. Removing either alone
    changes nothing - measured, not assumed - so they are redundant by construction rather
    than untested. The filter that does carry its own weight is the one on the hop's
    INTERMEDIATE document, and the chain test below is what gives it teeth.

    Raw Cypher on purpose: the point is a graph the writer would never produce, to check that
    the reader does not depend on it.
    """
    from graph.neo4j_client import get_neo4j_session

    mine, yours = tenants()
    a, foreign = (str(uuid7()) for _ in range(2))
    key = "arxiv:3400.00042"
    try:
        with get_neo4j_session() as session:
            session.run("""
                CYPHER 25
                MERGE (w:Work {tenantId: $mine, key: $key})
                MERGE (a:Document {id: $a}) SET a.tenantId = $mine, a.workKeys = []
                MERGE (f:Document {id: $f}) SET f.tenantId = $yours, f.workKeys = [$key]
                MERGE (a)-[:CITES]->(w)
                MERGE (f)-[:CITES]->(w)
                MERGE (w)-[:IS_DOCUMENT]->(f)
                """, mine=mine, yours=yours, a=a, f=foreign, key=key)

            # the corrupt state really is in place, or this test proves nothing
            shared = session.run("""
                CYPHER 25
                MATCH (d:Document)-[:CITES]->(w:Work {tenantId: $mine, key: $key})
                RETURN collect(DISTINCT d.tenantId) AS ts""", mine=mine, key=key).single()
            assert shared is not None and sorted(shared["ts"]) == sorted([mine, yours]), \
                "one Work, cited by two tenants"

        assert store.related_documents([a], mine) == [], "resolved hop stays inside the tenant"
        assert store.related_documents([a], mine, max_hops=2) == [], "and at two hops"
    finally:
        with get_neo4j_session() as session:
            session.run("""
                CYPHER 25
                MATCH (w:Work {tenantId: $mine, key: $key}) DETACH DELETE w""",
                mine=mine, key=key)
        for doc in (a, foreign):
            store.delete_document_graph(doc)


@pytest.mark.integration
def test_a_two_hop_chain_whose_middle_document_is_another_tenants_is_not_a_connection(store):
    """The one test that gives `_RELATED_*`'s INTERMEDIATE Document filters teeth.

    The test above plants a shared Work and still cannot distinguish them, because Cypher
    juxtaposes the quantified group's last node with `b`, and `b` is filtered anyway - so at
    one hop the intermediate filter has nothing of its own to do. It takes a chain:

        a (mine) -> W1 -> mid (YOURS) -> W2 -> b (mine)

    Both ends are mine, so the final filter passes; only the filter on the hop's intermediate
    document can refuse this. Verified by mutation: drop `{tenantId: $tenant}` from the
    group's documents in `_RELATED_HEAD` and this test fails while every other one passes.

    Planted with raw Cypher, because `record_citations` keys a Work by tenant and therefore
    cannot build a chain that crosses one.
    """
    from graph.neo4j_client import get_neo4j_session

    mine, yours = tenants()
    a, mid, b = (str(uuid7()) for _ in range(3))
    k1, k2 = "arxiv:3500.00001", "arxiv:3500.00002"
    try:
        with get_neo4j_session() as session:
            session.run("""
                CYPHER 25
                MERGE (w1:Work {tenantId: $mine, key: $k1})
                MERGE (w2:Work {tenantId: $mine, key: $k2})
                MERGE (a:Document {id: $a})   SET a.tenantId = $mine,  a.workKeys = []
                MERGE (m:Document {id: $mid}) SET m.tenantId = $yours, m.workKeys = [$k1]
                MERGE (b:Document {id: $b})   SET b.tenantId = $mine,  b.workKeys = [$k2]
                MERGE (a)-[:CITES]->(w1)
                MERGE (w1)-[:IS_DOCUMENT]->(m)
                MERGE (m)-[:CITES]->(w2)
                MERGE (w2)-[:IS_DOCUMENT]->(b)
                """, mine=mine, yours=yours, a=a, mid=mid, b=b, k1=k1, k2=k2)

            planted = session.run("""
                CYPHER 25
                MATCH (:Document {id: $a})-[:CITES]->(:Work)-[:IS_DOCUMENT]->(m:Document)
                      -[:CITES]->(:Work)-[:IS_DOCUMENT]->(e:Document)
                RETURN m.tenantId AS mid, e.id AS end""", a=a).single()
            assert planted is not None, "the chain is in the graph, or this proves nothing"
            assert planted["mid"] == yours and planted["end"] == b, "and its middle is foreign"

        assert store.related_documents([a], mine, max_hops=2) == [], \
            "both ends are mine, but the only path between them runs through another tenant"
    finally:
        with get_neo4j_session() as session:
            session.run("""
                CYPHER 25
                MATCH (w:Work {tenantId: $mine}) WHERE w.key IN [$k1, $k2]
                DETACH DELETE w""", mine=mine, k1=k1, k2=k2)
        for doc in (a, mid, b):
            store.delete_document_graph(doc)
