from datetime import datetime

from .jobs import Activity, Job, JobKind, JobStatus, WorkerState

# ComfyUI starts and reads the models
LOAD_SECONDS = 15
# While there are no finished jobs to learn from
DEFAULT_SECONDS = {JobKind.ANIMATION: 60.0, JobKind.EDIT: 15.0}


def get_left_seconds(
    queue: list[Job], worker: WorkerState | None, usual_seconds: dict[JobKind, float | None], now: datetime
) -> dict[str, float]:
    """Returns when every job will be ready. The queue is in the order of work, the running one is first."""
    left = 0.0
    if worker and worker.activity == Activity.STARTING:
        left = max(0.0, LOAD_SECONDS - (now - worker.since).total_seconds())
    elif not worker or worker.activity in (Activity.IDLE, Activity.TAGGING):
        left = LOAD_SECONDS

    result = {}
    for job in queue:
        usual = usual_seconds[job.kind] or DEFAULT_SECONDS[job.kind]
        if job.status == JobStatus.RUNNING and job.started:
            left = max(0.0, usual - (now - job.started).total_seconds())
        else:
            left += usual
        result[job.id] = left
    return result
