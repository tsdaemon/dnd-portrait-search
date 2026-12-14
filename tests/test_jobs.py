from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

from portrait_search.jobs import Activity, AnimationJob, JobStatus, JobStore


@pytest.fixture
def jobs(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "animations")


@pytest.fixture
def original(tmp_path: Path) -> Path:
    path = tmp_path / "Fulllength.png"
    Image.new("RGB", (692, 1024)).save(path)
    return path


def add(jobs: JobStore, original: Path, request: str) -> AnimationJob:
    return jobs.add("portrait", original, request, request, loop=True, seed=2**32 - 1)


def claim(jobs: JobStore) -> AnimationJob:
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
    assert jobs.get_usual_seconds() is None and jobs.get_seconds_per_portrait() is None
    jobs.add_tag_batch(datetime.now(UTC) - timedelta(seconds=50), portraits=25)
    assert jobs.get_seconds_per_portrait() == pytest.approx(2, abs=0.1)

    start = datetime(2026, 12, 13, tzinfo=UTC)
    for i, seconds in enumerate((50, 60, 600)):
        jobs.insert(
            AnimationJob(
                id=str(i),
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
    assert jobs.get_usual_seconds() == 60
