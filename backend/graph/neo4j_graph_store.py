"""Neo4j adapter for the GraphWriter and GraphSearch ports: graph model v2 (ADR-003 decision 7).

(:Document {id, tenantId})-[:HAS_CHUNK]->(:Chunk {id, documentId, tenantId})-[:MENTIONS]->
(:Entity {tenantId, key, name, type}); entities are linked by typed relationships
(USES, CREATED_BY, ...) whose `chunkIds` list is the evidence. Entities are unique per
(tenantId, key), where key is the normalised name. Requires Neo4j 2026.09+ (Cypher 25, SEARCH on full-text indexes).
"""
import re
from typing import LiteralString

from graph.neo4j_client import get_neo4j_session
from models.graph import Entity, Relationship

SCHEMA: list[LiteralString] = [
    # graph v1 schema (unique Entity.name across all tenants) goes away
    "DROP CONSTRAINT entity_name_unique IF EXISTS",
    "DROP INDEX entity_type IF EXISTS",
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT entity_tenant_key IF NOT EXISTS FOR (e:Entity) REQUIRE (e.tenantId, e.key) IS UNIQUE",
    "CREATE INDEX chunk_document_id IF NOT EXISTS FOR (c:Chunk) ON (c.documentId)",
    "CREATE FULLTEXT INDEX entity_name_fulltext IF NOT EXISTS FOR (e:Entity) ON EACH [e.name]",
]

NEIGHBOR_WEIGHT = 0.5  # a chunk that mentions a neighbour of a matched entity counts half
MAX_MATCHED_ENTITIES = 10
# SEARCH applies its LIMIT before the tenant filter, so ask the full-text index for more
FULLTEXT_CANDIDATES = 200


def entity_key(name: str) -> str:
    return " ".join(name.lower().split())


def lucene_query(text: str) -> str:
    """Words of the question as a Lucene OR query; drops operators and special characters"""
    words = [w.lower() for w in re.findall(r"\w+", text) if len(w) > 1]
    return " ".join(dict.fromkeys(words))


class Neo4jGraphStore:

    def build_from_extraction(self, entities: list[Entity], relationships: list[Relationship],
                              doc_id: str, chunk_id: str, tenant_id: str) -> None:
        """One write transaction per chunk: document, chunk, mentions, evidence-carrying relationships"""
        ents = [{"key": entity_key(e.name), "name": e.name, "type": e.type} for e in entities]
        rels = [{"source": entity_key(r.source), "target": entity_key(r.target), "type": r.type}
                for r in relationships]

        def write(tx):
            tx.run("""
                CYPHER 25
                MERGE (d:Document {id: $doc_id}) ON CREATE SET d.tenantId = $tenant_id
                MERGE (c:Chunk {id: $chunk_id}) ON CREATE SET c.documentId = $doc_id, c.tenantId = $tenant_id
                MERGE (d)-[:HAS_CHUNK]->(c)
                WITH c
                UNWIND $entities AS ent
                MERGE (e:Entity {tenantId: $tenant_id, key: ent.key})
                  ON CREATE SET e.name = ent.name, e.type = ent.type
                MERGE (c)-[:MENTIONS]->(e)
            """, doc_id=doc_id, chunk_id=chunk_id, tenant_id=tenant_id, entities=ents).consume()
            # relationship types come from a closed, validated set (models/graph.py)
            tx.run("""
                CYPHER 25
                UNWIND $rels AS rel
                MATCH (a:Entity {tenantId: $tenant_id, key: rel.source})
                MATCH (b:Entity {tenantId: $tenant_id, key: rel.target})
                MERGE (a)-[r:$(rel.type)]->(b)
                SET r.chunkIds = CASE WHEN $chunk_id IN coalesce(r.chunkIds, []) THEN r.chunkIds
                                      ELSE coalesce(r.chunkIds, []) + $chunk_id END
            """, rels=rels, chunk_id=chunk_id, tenant_id=tenant_id).consume()

        with get_neo4j_session() as session:
            session.execute_write(write)

    def mark_chunk_skipped(self, doc_id: str, chunk_id: str, tenant_id: str, reason: str) -> None:
        """Record a chunk whose extraction was skipped on purpose, so it is not read as a loss.

        Without this a deliberate skip and a failed extraction look identical from the graph —
        both leave the chunk with no entities — which is the confusion L-015 was written about.
        """

        def write(tx):
            tx.run("""
                CYPHER 25
                MERGE (d:Document {id: $doc_id}) ON CREATE SET d.tenantId = $tenant_id
                MERGE (c:Chunk {id: $chunk_id}) ON CREATE SET c.documentId = $doc_id, c.tenantId = $tenant_id
                SET c.extractionSkipped = true, c.extractionSkippedReason = $reason
                MERGE (d)-[:HAS_CHUNK]->(c)
            """, doc_id=doc_id, chunk_id=chunk_id, tenant_id=tenant_id, reason=reason).consume()

        with get_neo4j_session() as session:
            session.execute_write(write)

    def delete_document_graph(self, doc_id: str) -> None:
        """Remove the document's chunks and their evidence; drop relationships and entities nothing supports"""

        def delete(tx):
            chunk_ids = tx.run("""
                CYPHER 25
                MATCH (:Document {id: $doc_id})-[:HAS_CHUNK]->(c:Chunk) RETURN collect(c.id) AS ids
            """, doc_id=doc_id).single()["ids"]
            tx.run("""
                CYPHER 25
                MATCH (c:Chunk)-[:MENTIONS]->(:Entity)-[r]-(:Entity)
                WHERE c.id IN $chunk_ids AND any(x IN r.chunkIds WHERE x IN $chunk_ids)
                WITH DISTINCT r
                SET r.chunkIds = [x IN r.chunkIds WHERE NOT x IN $chunk_ids]
                WITH r WHERE size(r.chunkIds) = 0
                DELETE r
            """, chunk_ids=chunk_ids).consume()
            tx.run("""
                CYPHER 25
                OPTIONAL MATCH (c:Chunk) WHERE c.id IN $chunk_ids
                OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity)
                WITH collect(DISTINCT e) AS entities, collect(DISTINCT c) AS chunks
                FOREACH (c IN chunks | DETACH DELETE c)
                WITH entities
                UNWIND entities AS e
                WITH e WHERE NOT EXISTS { (:Chunk)-[:MENTIONS]->(e) }
                DETACH DELETE e
            """, chunk_ids=chunk_ids).consume()
            tx.run("CYPHER 25 MATCH (d:Document {id: $doc_id}) DETACH DELETE d", doc_id=doc_id).consume()

        with get_neo4j_session() as session:
            session.execute_write(delete)

    def search(self, query: str, top_k: int, doc_ids: list[str] | None,
               tenant_id: str) -> list[tuple[str, float]]:
        """Entities whose names match the question (full-text, any case) → chunks that mention them
        or their neighbours, restricted to the tenant and the selected documents"""
        lucene = lucene_query(query)
        if not lucene:
            return []
        with get_neo4j_session() as session:
            records = session.run("""
                CYPHER 25
                MATCH (e:Entity)
                SEARCH e IN (FULLTEXT INDEX entity_name_fulltext FOR $lucene LIMIT $search_limit)
                SCORE AS score
                WHERE e.tenantId = $tenant_id
                WITH e, score ORDER BY score DESC LIMIT $max_entities
                CALL (e, score) {
                  RETURN e AS hit, score AS weight
                  UNION
                  MATCH (e)--(n:Entity)
                  RETURN n AS hit, score * $neighbor_weight AS weight
                }
                MATCH (c:Chunk)-[:MENTIONS]->(hit)
                WHERE $doc_ids IS NULL OR c.documentId IN $doc_ids
                RETURN c.id AS chunk_id, sum(weight) AS score
                ORDER BY score DESC, chunk_id LIMIT $limit
            """, lucene=lucene, tenant_id=tenant_id, doc_ids=doc_ids or None, limit=top_k,
                 max_entities=MAX_MATCHED_ENTITIES, neighbor_weight=NEIGHBOR_WEIGHT, search_limit=FULLTEXT_CANDIDATES)
            return [(r["chunk_id"], r["score"]) for r in records]

    def subgraph(self, tenant_id: str, doc_id: str | None = None, entity_type: str | None = None,
                 limit: int = 100) -> dict:
        with get_neo4j_session() as session:
            record = session.run("""
                CYPHER 25
                MATCH (e:Entity {tenantId: $tenant_id})
                WHERE ($entity_type IS NULL OR e.type = $entity_type)
                  AND ($doc_id IS NULL OR EXISTS { (:Document {id: $doc_id})-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(e) })
                WITH e LIMIT $limit
                WITH collect(e) AS nodes
                RETURN [n IN nodes | {id: elementId(n), name: n.name, type: n.type}] AS nodes,
                       COLLECT {
                         UNWIND nodes AS a
                         MATCH (a)-[r]->(b:Entity) WHERE b IN nodes
                         RETURN {source: elementId(a), target: elementId(b), type: type(r)}
                       } AS edges
            """, tenant_id=tenant_id, doc_id=doc_id, entity_type=entity_type, limit=limit).single()
        return {"nodes": record["nodes"], "edges": record["edges"]} if record else {"nodes": [], "edges": []}
