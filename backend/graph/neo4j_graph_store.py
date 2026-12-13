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
    # citations (ADR-016): a :Work is a cited work, ingested or not
    "CREATE CONSTRAINT work_tenant_key IF NOT EXISTS FOR (w:Work) REQUIRE (w.tenantId, w.key) IS UNIQUE",
    "CREATE INDEX document_work_keys IF NOT EXISTS FOR (d:Document) ON (d.workKeys)",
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

    def record_citations(self, doc_id: str, tenant_id: str, own_keys: list[str],
                         cited_keys: list[str]) -> int:
        """`(:Document)-[:CITES]->(:Work)`, plus `(:Work)-[:IS_DOCUMENT]->(:Document)` where the
        cited work is itself ingested. Returns how many in-corpus citation edges now resolve.

        A `:Work` is created for every cited identifier, ingested or not, and that is the point:
        two documents citing the same ABSENT work is a real connection between them
        (co-citation), and it is exactly the bridge an entity graph cannot represent, because
        entity relationships never leave the chunk they were extracted from (ADR-016, D4).

        Resolution runs over the whole tenant rather than this document alone, because a
        document ingested today is cited by documents ingested yesterday: without the second
        pass those edges would stay unresolved until something re-ingested the older files.
        """

        def write(tx):
            tx.run("""
                CYPHER 25
                MERGE (d:Document {id: $doc_id}) ON CREATE SET d.tenantId = $tenant_id
                SET d.workKeys = $own_keys
            """, doc_id=doc_id, tenant_id=tenant_id, own_keys=own_keys).consume()
            if cited_keys:
                tx.run("""
                    CYPHER 25
                    MATCH (d:Document {id: $doc_id})
                    UNWIND $cited_keys AS key
                    MERGE (w:Work {tenantId: $tenant_id, key: key})
                    MERGE (d)-[:CITES]->(w)
                """, doc_id=doc_id, tenant_id=tenant_id, cited_keys=cited_keys).consume()
            # link every Work that names an ingested document, in both directions of time
            tx.run("""
                CYPHER 25
                MATCH (w:Work {tenantId: $tenant_id})
                MATCH (d:Document {tenantId: $tenant_id})
                WHERE w.key IN coalesce(d.workKeys, [])
                MERGE (w)-[:IS_DOCUMENT]->(d)
            """, tenant_id=tenant_id).consume()
            return tx.run("""
                CYPHER 25
                MATCH (a:Document {tenantId: $tenant_id})-[:CITES]->(:Work)-[:IS_DOCUMENT]->(b:Document)
                WHERE a <> b
                RETURN count(*) AS n
            """, tenant_id=tenant_id).single()

        with get_neo4j_session() as session:
            record = session.execute_write(write)
        return int(record["n"]) if record else 0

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
            # DETACH DELETE takes the document's CITES edges with it, which can leave a :Work
            # nothing cites any more — including one that only existed to point back at this
            # document. Those are dropped, so a delete leaves no citation residue.
            tx.run("CYPHER 25 MATCH (d:Document {id: $doc_id}) DETACH DELETE d", doc_id=doc_id).consume()
            tx.run("""
                CYPHER 25
                MATCH (w:Work)
                WHERE NOT EXISTS { (:Document)-[:CITES]->(w) }
                DETACH DELETE w
            """).consume()

        with get_neo4j_session() as session:
            session.execute_write(delete)

    # Co-citation weight is 1/(documents citing the shared work), so a work almost nobody
    # cites counts for more than one everybody cites. Measured on the 41-document corpus:
    # 583 of 743 cited works are cited by exactly one document, and the works shared by four
    # or more are overwhelmingly datasets and optimizers - Adam, TriviaQA, ARC, RACE, GELU,
    # SQuAD. Sharing Adam is the citation-side twin of the "Digital Twin" hub in D5: shared
    # methodology, not shared subject.
    #
    # A direct citation scores 2.0, so it outranks co-citation on up to four works shared with
    # two documents each - and NOT more than that, deliberately. An earlier version of this
    # comment claimed a direct citation always wins and a test disproved it: five rare shared
    # works total 2.5. Letting that win is the right behaviour here, because the strongest
    # paper pair in the measured corpus is exactly that shape - llama.pdf and chinchilla.pdf
    # share five works and the direct edge between them is one the extractor cannot see (it is
    # written as a title, not an arXiv id), so x08 is reachable by co-citation alone.
    # Neo4j rejects a parameter in a quantifier bound - `{1,$max}` is a syntax error - so the
    # depth is chosen from these literal fragments and concatenated. Concatenating
    # LiteralStrings yields a LiteralString, which is the only thing the driver's `run` accepts:
    # the depth therefore CANNOT carry caller text, and the type checker enforces it rather
    # than a comment promising a validated f-string.
    _MAX_HOPS = 3
    _HOP_BOUND: dict[int, LiteralString] = {1: "{1,1}", 2: "{1,2}", 3: "{1,3}"}

    _RELATED_HEAD: LiteralString = """
    CYPHER 25
    MATCH (a:Document {tenantId: $tenant}) WHERE a.id IN $ids
    CALL (a) {
      MATCH (a)
            ((:Document {tenantId: $tenant})-[:CITES]->(:Work)
             -[:IS_DOCUMENT]->(d:Document {tenantId: $tenant}))"""
    _RELATED_MID: LiteralString = """
            (b:Document {tenantId: $tenant})
      WITH b, min(size(d)) AS hops
      RETURN b AS b, 2.0 / hops AS w,
             CASE WHEN hops = 1 THEN 'cites' ELSE 'cites@' + toString(hops) END AS how
      UNION ALL
      MATCH (a)
            ((d:Document {tenantId: $tenant})<-[:IS_DOCUMENT]-(:Work)
             <-[:CITES]-(:Document {tenantId: $tenant}))"""
    _RELATED_TAIL: LiteralString = """
            (b:Document {tenantId: $tenant})
      WITH b, min(size(d)) AS hops
      RETURN b AS b, 2.0 / hops AS w,
             CASE WHEN hops = 1 THEN 'cited_by' ELSE 'cited_by@' + toString(hops) END AS how
      UNION ALL
      MATCH (a)-[:CITES]->(w:Work)<-[:CITES]-(b:Document {tenantId: $tenant})
      WHERE NOT EXISTS { (w)-[:IS_DOCUMENT]->(:Document) }
      CALL (w) { MATCH (:Document)-[:CITES]->(w) RETURN count(*) AS citers }
      RETURN b AS b, 1.0 / citers AS w, 'co_cited' AS how
    }
    WITH b, sum(w) AS weight, collect(DISTINCT how) AS hows
    WHERE NOT b.id IN $ids
    RETURN b.id AS doc_id, weight, hows ORDER BY weight DESC, doc_id LIMIT $limit
    """

    @classmethod
    def _related_documents_cypher(cls, max_hops: int) -> LiteralString:
        """The citation hop, out to `max_hops` resolved citations.

        A resolved hop is two relationships - `CITES` to a Work, `IS_DOCUMENT` back to a
        Document - so depth counts DOCUMENTS, not relationships. Measured on the live
        44-document corpus (2026-12-10): 91 pairs at 1 hop, 81 MORE at exactly 2, 52 more at
        3. The second hop nearly doubles the reach, and it is what joins kyllo-v-us-2001 to
        us-v-miller-1976 through smith-v-maryland-1979 - a chain no single edge expresses.

        Weight is 2.0 / hops, taken after `min`, so a hop farther is worth half and the
        shortest distance decides. Fusion reads rank and not score.

        The intermediate documents are tenant-scoped too: a bridge through another tenant's
        document would be a leak, not a connection.
        """
        bound = cls._HOP_BOUND[max(1, min(int(max_hops), cls._MAX_HOPS))]
        return cls._RELATED_HEAD + bound + cls._RELATED_MID + bound + cls._RELATED_TAIL

    def related_documents(self, doc_ids: list[str], tenant_id: str, limit: int = 20,
                          max_hops: int = 1) -> list[tuple[str, float, list[str]]]:
        """Documents connected to these by citation, best first (port: CitationSearch).

        This is the hop no entity edge can make. D4 measured 0 of 692 entity relationships
        joining two documents, because a relationship is extracted inside one chunk and both
        its endpoints therefore share a document by construction. A citation is the opposite:
        it is only interesting when it leaves the document.
        """
        if not doc_ids:
            return []
        with get_neo4j_session() as session:
            return [(r["doc_id"], float(r["weight"]), list(r["hows"]))
                    for r in session.run(self._related_documents_cypher(max_hops),
                                         tenant=tenant_id, ids=list(doc_ids), limit=limit)]

    def search(self, query: str, top_k: int, doc_ids: list[str] | None,
               tenant_id: str) -> list[tuple[str, float]]:
        """Entities whose names match the question (full-text, any case) → chunks that mention
        them or their neighbours, restricted to the tenant and the selected documents.

        A chunk's score is `sum(weight * idf)` over the matched entities it mentions, where
        the full-text score says how well the NAME matched the question and the IDF says how
        discriminating that entity is across the corpus (ADR-046).

        The IDF is why this is not just `sum(weight)`. The full-text index scores an entity's
        name as a document of its own, so it cannot see how much of the corpus an entity
        covers: on the live graph `digital twin` (mentioned in 111 chunks) and `Digital-Twin`
        (1 chunk) both score 5.6028 for the same question, and eight further variants tie at
        4.6539. Without IDF a hub entity's hundred chunks and a singleton's one arrive with
        identical weight, so the ordering between them falls through to `chunk_id` - a uuid7,
        which is creation time, which is the order the PDFs happened to be uploaded in.

        `log(1 + N/df)` is the textbook form and `N` is counted in this query rather than
        cached, so a newly ingested document is reflected at once and two identical calls
        cannot disagree. Measured at +4 ms on a 12 ms stage (ADR-039 prices a whole question
        at 3.4-3.8 s). `1/log(e+df)` needs no `N` and scored the same recall, but lower mrr
        on both golden sets, so the cheaper form was not worth its loss.
        """
        lucene = lucene_query(query)
        if not lucene:
            return []
        with get_neo4j_session() as session:
            records = session.run("""
                CYPHER 25
                CALL () { MATCH (c:Chunk {tenantId: $tenant_id}) RETURN count(c) AS corpus }
                MATCH (e:Entity)
                SEARCH e IN (FULLTEXT INDEX entity_name_fulltext FOR $lucene LIMIT $search_limit)
                SCORE AS score
                WHERE e.tenantId = $tenant_id
                WITH corpus, e, score ORDER BY score DESC LIMIT $max_entities
                CALL (e, score) {
                  RETURN e AS hit, score AS weight
                  UNION
                  MATCH (e)--(n:Entity)
                  RETURN n AS hit, score * $neighbor_weight AS weight
                }
                // df is corpus-wide on purpose: a request's document filter must change WHICH
                // chunks come back, never what an entity is worth.
                WITH corpus, hit, weight, COUNT { (:Chunk)-[:MENTIONS]->(hit) } AS df
                MATCH (c:Chunk)-[:MENTIONS]->(hit)
                WHERE $doc_ids IS NULL OR c.documentId IN $doc_ids
                RETURN c.id AS chunk_id,
                       sum(weight * log(1 + toFloat(corpus) / df)) AS score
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
