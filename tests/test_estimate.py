from datetime import UTC, datetime, timedelta

from portrait_search.estimate import LOAD_SECONDS, get_left_seconds
from portrait_search.jobs import Activity, Job, JobKind, JobStatus, WorkerState

NOW = datetime(2026, 12, 14, tzinfo=UTC)
USUAL = {JobKind.ANIMATION: 50.0, JobKind.EDIT: None}


def make_job(id: str, kind: JobKind, started_ago: float | None = None) -> Job:
    started = NOW - timedelta(seconds=started_ago) if started_ago is not None else None
    status = JobStatus.RUNNING if started else JobStatus.QUEUED
    return Job(
        id=id, kind=kind, portrait_id="", request="", prompt="", seed=0, status=status, created=NOW, started=started
    )


def make_worker(activity: Activity, seconds: float) -> WorkerState:
    return WorkerState(seen=NOW, activity=activity, since=NOW - timedelta(seconds=seconds), done=0, total=0)


def test_jobs_wait_for_those_before_them() -> None:
    queue = [
        make_job("1", JobKind.ANIMATION, started_ago=20),
        make_job("2", JobKind.EDIT),
        make_job("3", JobKind.ANIMATION),
    ]
    left = get_left_seconds(queue, make_worker(Activity.ANIMATING, 20), USUAL, NOW)
    assert left == {"1": 30, "2": 45, "3": 95}


def test_model_has_to_be_loaded() -> None:
    queue = [make_job("1", JobKind.ANIMATION)]
    assert get_left_seconds(queue, make_worker(Activity.TAGGING, 100), USUAL, NOW) == {"1": 50 + LOAD_SECONDS}
    assert get_left_seconds(queue, make_worker(Activity.STARTING, 5), USUAL, NOW) == {"1": 50 + LOAD_SECONDS - 5}
    assert get_left_seconds(queue, make_worker(Activity.STARTING, 100), USUAL, NOW) == {"1": 50}
    assert get_left_seconds(queue, None, USUAL, NOW) == {"1": 50 + LOAD_SECONDS}


def test_late_job_is_almost_ready() -> None:
    queue = [make_job("1", JobKind.ANIMATION, started_ago=500)]
    assert get_left_seconds(queue, make_worker(Activity.ANIMATING, 500), USUAL, NOW) == {"1": 0}
