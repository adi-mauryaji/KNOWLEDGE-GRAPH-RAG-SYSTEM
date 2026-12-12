"""Wait until Qdrant, Neo4j and Postgres can serve a request, then exit 0.

A TCP connect is not enough. Neo4j opens the bolt port before its auth database is
usable, and `main.py`'s lifespan has no retry: `init_qdrant`, `init_neo4j` and
`check_schema` either work on the first try or the container dies. So each service is
checked the way the app checks it - Qdrant's `/readyz`, the driver's
`verify_connectivity()`, a real Postgres connection.

Credentials and hosts come from `utils.config.Settings`, so there is one source of
truth; the entrypoint puts /app on PYTHONPATH for that import. Nothing here prints a
URL or a password: a wait that fails says which service and which host:port, no more.

Usage: python wait_for_services.py [--timeout SECONDS]
"""
import argparse
import sys
import time
import urllib.error
import urllib.request

from utils.config import get_settings

RETRY_EVERY = 2.0


def qdrant_ready(settings) -> None:
    url = f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}/readyz"
    with urllib.request.urlopen(url, timeout=4) as response:
        if response.status != 200:
            raise RuntimeError(f"/readyz answered {response.status}")


def neo4j_ready(settings) -> None:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
    )
    try:
        driver.verify_connectivity()
    finally:
        driver.close()


def postgres_ready(settings) -> None:
    import psycopg

    url = settings.database_url.set(drivername="postgresql")
    with psycopg.connect(url.render_as_string(hide_password=False), connect_timeout=4) as conn:
        conn.execute("SELECT 1")


def wait(name: str, where: str, check, settings, deadline: float) -> bool:
    """Retry `check` until it stops raising or the deadline passes."""
    last = ""
    while time.monotonic() < deadline:
        try:
            check(settings)
        except Exception as error:  # every adapter raises its own type
            last = f"{type(error).__name__}: {error}"
            print(f"  waiting for {name} at {where} ...", flush=True)
            time.sleep(RETRY_EVERY)
        else:
            print(f"  {name} ready at {where}", flush=True)
            return True
    print(f"ERROR {name} at {where} did not become ready: {last}", file=sys.stderr)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="seconds to wait per service (Neo4j needs ~30-60s cold)")
    args = parser.parse_args()
    settings = get_settings()

    # POSTGRES_URL, when set, wins over the POSTGRES_HOST/PORT fields, so the
    # address is read back off the URL the app will actually dial.
    postgres = settings.database_url
    checks = (
        ("Qdrant", f"{settings.QDRANT_HOST}:{settings.QDRANT_PORT}", qdrant_ready),
        ("Neo4j", settings.NEO4J_URI, neo4j_ready),
        ("Postgres", f"{postgres.host}:{postgres.port}", postgres_ready),
    )
    for name, where, check in checks:
        if not wait(name, where, check, settings, time.monotonic() + args.timeout):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
