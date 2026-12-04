from contextlib import contextmanager

from neo4j import GraphDatabase

from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
    return _driver


def init_neo4j() -> None:
    driver = get_driver()
    driver.verify_connectivity()
    from graph.neo4j_graph_store import SCHEMA
    with driver.session() as session:
        for statement in SCHEMA:
            session.run(statement).consume()
    logger.info("Neo4j connected, graph v2 schema ready")


@contextmanager
def get_neo4j_session():
    with get_driver().session() as session:
        yield session
