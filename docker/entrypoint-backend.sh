#!/bin/sh
# The API has no startup retry: main.py's lifespan calls init_qdrant, init_neo4j and
# check_schema once each, and check_schema refuses to start on an out-of-date schema.
# So the container waits for the databases and migrates before the app is imported.
#
# RUN_MIGRATIONS=false for every process after the first: two `alembic upgrade heads`
# running at the same time fight over the same tables.
set -e

python /usr/local/bin/wait_for_services.py --timeout "${WAIT_TIMEOUT:-180}"

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
    echo "  alembic upgrade heads"
    alembic upgrade heads
fi

exec "$@"
