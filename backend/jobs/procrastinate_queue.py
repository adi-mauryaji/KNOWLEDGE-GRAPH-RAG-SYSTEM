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
