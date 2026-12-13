import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

# A worker reports every few seconds that it is alive. If it does not, its job returns to the queue
WORKER_TIMEOUT = timedelta(seconds=60)
DURATION_SAMPLE = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    portrait_id TEXT NOT NULL,
    request TEXT NOT NULL,
    prompt TEXT NOT NULL,
    loop INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    created TEXT NOT NULL,
    started TEXT,
    finished TEXT
);
CREATE INDEX IF NOT EXISTS jobs_by_portrait ON jobs (portrait_id, created);
CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs (status, created);
CREATE TABLE IF NOT EXISTS worker (id INTEGER PRIMARY KEY CHECK (id = 1), seen TEXT NOT NULL);
"""


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class AnimationJob(BaseModel):
    id: str
    portrait_id: str
    # What the user asked for, empty if the prompt was made from tags
    request: str
    # What the video model gets
    prompt: str
    # The last frame is the same as the first one
    loop: bool
    seed: int
    status: JobStatus = JobStatus.QUEUED
    error: str | None = None
    created: datetime
    started: datetime | None = None
    finished: datetime | None = None


class AnimationJobs:
    """
    The queue and the history of animations: one table in SQLite, and videos next to it.
    The site adds jobs, and the worker in its own container takes them one by one.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    def get_video(self, job_id: str) -> Path:
        return self.folder / "videos" / f"{job_id}.mp4"

    def get_input(self, job_id: str) -> Path:
        return self.folder / "inputs" / f"{job_id}.png"

    def add(self, portrait_id: str, original: Path, request: str, prompt: str, loop: bool, seed: int) -> AnimationJob:
        job = AnimationJob(
            id=uuid.uuid4().hex,
            portrait_id=portrait_id,
            request=request,
            prompt=prompt,
            loop=loop,
            seed=seed,
            created=datetime.now(UTC),
        )
        # The worker does not see folders of packs, so it gets a copy. It stays until the video is ready, for retries
        path = self.get_input(job.id)
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(original, path)
        self.insert(job)
        return job

    def insert(self, job: AnimationJob) -> None:
        row = job.model_dump(mode="json")
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO jobs ({', '.join(row)}) VALUES ({', '.join(f':{column}' for column in row)})", row
            )

    def get(self, job_id: str) -> AnimationJob | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return AnimationJob.model_validate(dict(row)) if row else None

    def get_all(self, portrait_id: str | None = None) -> list[AnimationJob]:
        """Returns jobs, the newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE :portrait_id IS NULL OR portrait_id = :portrait_id ORDER BY created DESC",
                {"portrait_id": portrait_id},
            ).fetchall()
        return [AnimationJob.model_validate(dict(row)) for row in rows]

    def claim(self) -> AnimationJob | None:
        """Takes the oldest job from the queue. Two workers never get the same one."""
        with self._connect() as connection:
            row = connection.execute(
                "UPDATE jobs SET status = 'running', started = ?, error = NULL WHERE id = "
                "(SELECT id FROM jobs WHERE status = 'queued' ORDER BY created LIMIT 1) RETURNING *",
                (_now(),),
            ).fetchone()
        return AnimationJob.model_validate(dict(row)) if row else None

    def finish(self, job_id: str, video: bytes) -> None:
        path = self.get_video(job_id)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(video)
        self._set_finished(job_id, JobStatus.DONE, None)
        self.get_input(job_id).unlink(missing_ok=True)

    def fail(self, job_id: str, error: str) -> None:
        self._set_finished(job_id, JobStatus.FAILED, error)

    def _set_finished(self, job_id: str, status: JobStatus, error: str | None) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status = ?, error = ?, finished = ? WHERE id = ?", (status, error, _now(), job_id)
            )

    def retry(self, job_id: str) -> bool:
        """Returns a failed job to the queue."""
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status = 'queued', error = NULL, started = NULL, finished = NULL "
                "WHERE id = ? AND status = 'failed'",
                (job_id,),
            )
        return cursor.rowcount > 0

    def delete(self, job_id: str) -> bool:
        """Deletes a job with its video, or cancels it if it is still in the queue. A running job can not be deleted."""
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM jobs WHERE id = ? AND status != 'running'", (job_id,))
        if not cursor.rowcount:
            return False
        self.get_video(job_id).unlink(missing_ok=True)
        self.get_input(job_id).unlink(missing_ok=True)
        return True

    def report_worker(self) -> None:
        with self._connect() as connection:
            connection.execute("INSERT OR REPLACE INTO worker (id, seen) VALUES (1, ?)", (_now(),))

    def is_worker_alive(self) -> bool:
        with self._connect() as connection:
            row = connection.execute("SELECT seen FROM worker").fetchone()
        return bool(row) and datetime.now(UTC) - datetime.fromisoformat(row["seen"]) < WORKER_TIMEOUT

    def return_lost_jobs(self) -> None:
        """There is only one worker, so when it starts, nobody is working on running jobs."""
        with self._connect() as connection:
            connection.execute("UPDATE jobs SET status = 'queued', started = NULL WHERE status = 'running'")

    def get_usual_seconds(self) -> float | None:
        """Returns how long the last animations took."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT started, finished FROM jobs WHERE status = 'done' AND started IS NOT NULL "
                "ORDER BY finished DESC LIMIT ?",
                (DURATION_SAMPLE,),
            ).fetchall()
        durations = sorted(
            (datetime.fromisoformat(row["finished"]) - datetime.fromisoformat(row["started"])).total_seconds()
            for row in rows
        )
        return durations[len(durations) // 2] if durations else None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.folder / "jobs.db", timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            # Lets the site read while the worker writes
            connection.execute("PRAGMA journal_mode = WAL")
            with connection:
                yield connection
        finally:
            connection.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()
