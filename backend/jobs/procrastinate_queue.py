"""Procrastinate adapter for the JobQueue port, the ingestion task and the
stalled-job sweeper (ADR-006). Jobs live in Postgres next to the data."""
import procrastinate
from sqlalchemy.engine import URL

from models.document import JobInfo
from utils.logger import get_logger

logger = get_logger(__name__)

NAMESPACE = "kgrag"
INGEST_TASK = f"{NAMESPACE}:ingest_document"

# 3 attempts, 30 s then 60 s apart: long enough for a per-minute free-tier quota to reset
INGEST_RETRY = procrastinate.RetryStrategy(max_attempts=3, wait=30, linear_wait=30)


async def ingest_document(context: procrastinate.JobContext, doc_id: str, tenant_id: str) -> None:
    """Runs the pipeline; stages already done in an earlier attempt are skipped"""
    ingestion = context.additional_context["ingestion"]
    await ingestion.run_pipeline(doc_id, tenant_id)


async def prune_usage_counters(context: procrastinate.JobContext, timestamp: int) -> None:
    """Drops closed quota windows (ADR-043). Hourly, not per minute: a minute window is
    1440 rows a day per tenant per bucket, so the table grows slowly and a delete that
    scans an index once an hour is cheaper than one that runs 60 times for nothing.

    A deployment with quotas off still runs this, and it is then a no-op against an empty
    table - cheaper than making the schedule depend on a setting the worker would have to
    re-read, and it also cleans up after quotas are switched back off."""
    from datetime import datetime, timezone
    from api.quotas import prune_before
    from utils.config import get_settings
    usage = context.additional_context.get("usage")
    if usage is None:
        return
    cutoff = prune_before(datetime.now(timezone.utc), get_settings())
    dropped = await usage.prune(cutoff)
    if dropped:
        logger.info(f"Pruned {dropped} closed quota window(s) before {cutoff.isoformat()}")


async def retry_stalled_jobs(context: procrastinate.JobContext, timestamp: int) -> None:
    """A worker that died mid-job stops sending heartbeats; put its jobs back in the queue"""
    manager = context.app.job_manager
    for job in await manager.get_stalled_jobs():
        logger.warning(f"Retrying stalled job {job.id} ({job.task_name})")
        await manager.retry_job(job)


def create_queue_app(database_url: URL) -> procrastinate.App:
    conninfo = database_url.set(drivername="postgresql").render_as_string(hide_password=False)
    app = procrastinate.App(connector=procrastinate.PsycopgConnector(conninfo=conninfo))
    # Registered per app: a shared Blueprint is mutated by add_tasks_from (names get the
    # namespace again, tasks bind to the last app), which broke a second app in one process
    app.task(name=INGEST_TASK, queue="ingestion", retry=INGEST_RETRY, pass_context=True)(ingest_document)
    stalled = app.task(name=f"{NAMESPACE}:retry_stalled_jobs", queueing_lock="retry_stalled_jobs",
                       pass_context=True)(retry_stalled_jobs)
    app.periodic(cron="* * * * *")(stalled)
    prune = app.task(name=f"{NAMESPACE}:prune_usage_counters", queueing_lock="prune_usage_counters",
                     pass_context=True)(prune_usage_counters)
    app.periodic(cron="7 * * * *")(prune)
    return app


class ProcrastinateJobQueue:

    def __init__(self, app: procrastinate.App):
        self.app = app

    async def enqueue_ingestion(self, doc_id: str, tenant_id: str) -> int:
        # lock: one job per document runs at a time; queueing_lock: one waiting job per document
        deferrer = self.app.configure_task(INGEST_TASK, lock=doc_id, queueing_lock=doc_id)
        return await deferrer.defer_async(doc_id=doc_id, tenant_id=tenant_id)

    async def latest_job(self, doc_id: str) -> JobInfo | None:
        jobs = [job for job in await self.app.job_manager.list_jobs_async(lock=doc_id) if job.id is not None]
        if not jobs:
            return None
        job = max(jobs, key=lambda j: j.id or 0)
        return JobInfo(id=job.id or 0, status=str(job.status), attempts=job.attempts)
