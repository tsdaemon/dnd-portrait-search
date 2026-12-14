import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

from portrait_search.jobs import Activity, Job, JobKind, JobStatus, JobStore


@pytest.fixture
def jobs(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "animations")


@pytest.fixture
def original(tmp_path: Path) -> Path:
    path = tmp_path / "Fulllength.png"
    Image.new("RGB", (692, 1024)).save(path)
    return path


def add(jobs: JobStore, original: Path, request: str) -> Job:
    return jobs.add(JobKind.ANIMATION, "portrait", original, request, request, seed=2**32 - 1, loop=True)


def claim(jobs: JobStore) -> Job:
    job = jobs.claim()
    assert job
    return job


def test_jobs_are_done_in_order(jobs: JobStore, original: Path) -> None:
    first, second = add(jobs, original, "first"), add(jobs, original, "second")
    assert claim(jobs).id == first.id
    assert claim(jobs).id == second.id
    assert jobs.claim() is None and not jobs.has_queued()
    jobs.return_lost_jobs()
    assert claim(jobs).id == first.id


def test_worker_state(jobs: JobStore) -> None:
    assert jobs.get_worker() is None
    jobs.set_activity(Activity.TAGGING, done=1, total=25)
    first = jobs.get_worker()
    jobs.set_activity(Activity.TAGGING, done=2, total=25)
    second = jobs.get_worker()
    assert first and second and second.is_alive
    assert (second.done, second.total) == (2, 25)
    assert first.since == second.since
    jobs.remove_worker()
    assert jobs.get_worker() is None


def test_usual_time(jobs: JobStore) -> None:
    assert jobs.get_usual_seconds(JobKind.ANIMATION) is None and jobs.get_seconds_per_portrait() is None
    jobs.add_tag_batch(datetime.now(UTC) - timedelta(seconds=50), portraits=25)
    assert jobs.get_seconds_per_portrait() == pytest.approx(2, abs=0.1)

    start = datetime(2026, 12, 13, tzinfo=UTC)
    for i, seconds in enumerate((50, 60, 600)):
        jobs.insert(
            Job(
                id=str(i),
                kind=JobKind.ANIMATION,
                portrait_id="portrait",
                request="",
                prompt="",
                loop=True,
                seed=0,
                status=JobStatus.DONE,
                created=start,
                started=start,
                finished=start + timedelta(seconds=seconds),
            )
        )
    assert jobs.get_usual_seconds(JobKind.ANIMATION) == 60
    assert jobs.get_usual_seconds(JobKind.EDIT) is None


def test_old_database_gets_new_columns(tmp_path: Path) -> None:
    with sqlite3.connect(tmp_path / "jobs.db") as connection:
        connection.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, portrait_id TEXT, request TEXT, prompt TEXT, loop INTEGER, "
            "seed INTEGER, status TEXT, error TEXT, created TEXT, started TEXT, finished TEXT)"
        )
        connection.execute(
            "INSERT INTO jobs VALUES ('1', 'p', '', '', 1, 0, 'done', NULL, '2026-12-13T00:00:00+00:00', NULL, NULL)"
        )
    job = JobStore(tmp_path).get("1")
    assert job and job.kind == JobKind.ANIMATION and job.source_job_id is None
