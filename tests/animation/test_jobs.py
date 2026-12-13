from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from PIL import Image

from portrait_search.animation.comfy import AnimationError, ComfyAnimator
from portrait_search.animation.jobs import AnimationJob, AnimationJobs, JobStatus
from portrait_search.animation.worker import run_job


@pytest.fixture
def jobs(tmp_path: Path) -> AnimationJobs:
    return AnimationJobs(tmp_path / "animations")


@pytest.fixture
def original(tmp_path: Path) -> Path:
    path = tmp_path / "Fulllength.png"
    Image.new("RGB", (692, 1024)).save(path)
    return path


def add(jobs: AnimationJobs, original: Path, request: str) -> AnimationJob:
    return jobs.add("portrait", original, request, request, loop=True, seed=2**32 - 1)


class FakeAnimator(ComfyAnimator):
    def __init__(self) -> None:
        pass

    def animate(self, image: Image.Image, prompt: str, seed: int = 0, loop: bool = True) -> bytes:
        match prompt:
            case "fail":
                raise AnimationError("Out of memory")
            case "crash":
                raise httpx.ConnectError("Connection refused")
        return f"{prompt} {image.size}".encode()


def claim(jobs: AnimationJobs) -> AnimationJob:
    job = jobs.claim()
    assert job
    return job


def test_jobs_are_done_in_order(jobs: AnimationJobs, original: Path) -> None:
    first, second = add(jobs, original, "first"), add(jobs, original, "second")
    assert claim(jobs).id == first.id
    assert claim(jobs).id == second.id
    assert jobs.claim() is None


def test_finished_and_failed_jobs(jobs: AnimationJobs, original: Path) -> None:
    good, bad = add(jobs, original, "good"), add(jobs, original, "fail")
    for _ in range(2):
        run_job(jobs, FakeAnimator(), claim(jobs))

    finished, failed = jobs.get(good.id), jobs.get(bad.id)
    assert finished and failed
    assert finished.status == JobStatus.DONE and finished.finished
    assert jobs.get_video(good.id).read_bytes() == b"good (692, 1024)"
    assert not jobs.get_input(good.id).exists()
    assert failed.status == JobStatus.FAILED and failed.error == "AnimationError: Out of memory"
    # THEN a failed job can be done again
    assert jobs.retry(bad.id)
    assert claim(jobs).id == bad.id
    assert jobs.get_input(bad.id).exists()


def test_job_returns_to_the_queue_after_a_crash(jobs: AnimationJobs, original: Path) -> None:
    job = add(jobs, original, "crash")
    with pytest.raises(httpx.ConnectError):
        run_job(jobs, FakeAnimator(), claim(jobs))
    assert jobs.claim() is None
    # WHEN the worker starts again
    jobs.return_lost_jobs()
    assert claim(jobs).id == job.id


def test_worker_and_usual_time(jobs: AnimationJobs) -> None:
    assert not jobs.is_worker_alive() and jobs.get_usual_seconds() is None
    jobs.report_worker()
    assert jobs.is_worker_alive()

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
