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
CREATE TABLE IF NOT EXISTS worker_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    seen TEXT NOT NULL,
    activity TEXT NOT NULL,
    since TEXT NOT NULL,
    done INTEGER NOT NULL,
    total INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tag_batches (started TEXT NOT NULL, finished TEXT NOT NULL, portraits INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tag_failures (portrait_id TEXT PRIMARY KEY, error TEXT NOT NULL, created TEXT NOT NULL);
"""

NEW_COLUMNS = {"kind": "TEXT NOT NULL DEFAULT 'animation'", "source_job_id": "TEXT"}


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Activity(StrEnum):
    IDLE = "idle"
    STARTING = "starting"
    ANIMATING = "animating"
    EDITING = "editing"
    TAGGING = "tagging"


class WorkerState(BaseModel):
    seen: datetime
    activity: Activity
    since: datetime
    # Progress of the current batch of portraits
    done: int
    total: int

    @property
    def is_alive(self) -> bool:
        return datetime.now(UTC) - self.seen < WORKER_TIMEOUT


class JobKind(StrEnum):
    ANIMATION = "animation"
    EDIT = "edit"


class Job(BaseModel):
    id: str
    kind: JobKind
    portrait_id: str
    # Finished edit that is used instead of the original portrait
    source_job_id: str | None = None
    # What the user asked for, empty if the prompt was made from tags
    request: str
    # What the model gets
    prompt: str
    # In an animation, the last frame is the same as the first one
    loop: bool = False
    seed: int
    status: JobStatus = JobStatus.QUEUED
    error: str | None = None
    created: datetime
    started: datetime | None = None
    finished: datetime | None = None


class JobStore:
    """
    Work for the GPU and its history, in SQLite. The site adds animations and edits to the queue, and the only worker
    takes them one by one, and tags portraits in batches in between. Results are files next to the database.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
            # Databases that were made before edits
            for column, definition in NEW_COLUMNS.items():
                if column not in columns:
                    connection.execute(f"ALTER TABLE jobs ADD COLUMN {column} {definition}")

    def get_result(self, job: Job) -> Path:
        if job.kind == JobKind.ANIMATION:
            return self.folder / "videos" / f"{job.id}.mp4"
        return self.folder / "images" / f"{job.id}.png"

    def get_input(self, job_id: str) -> Path:
        return self.folder / "inputs" / f"{job_id}.png"

    def add(
        self,
        kind: JobKind,
        portrait_id: str,
        image: Path,
        request: str,
        prompt: str,
        seed: int,
        loop: bool = False,
        source_job_id: str | None = None,
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex,
            kind=kind,
            portrait_id=portrait_id,
            source_job_id=source_job_id,
            request=request,
            prompt=prompt,
            loop=loop,
            seed=seed,
            created=datetime.now(UTC),
        )
        # A copy, because the image may be moved or deleted before the job starts. It stays until the result is ready
        path = self.get_input(job.id)
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(image, path)
        self.insert(job)
        return job

    def insert(self, job: Job) -> None:
        row = job.model_dump(mode="json")
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO jobs ({', '.join(row)}) VALUES ({', '.join(f':{column}' for column in row)})", row
            )

    def get(self, job_id: str) -> Job | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return Job.model_validate(dict(row)) if row else None

    def get_all(self, portrait_id: str | None = None) -> list[Job]:
        """Returns jobs, the newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE :portrait_id IS NULL OR portrait_id = :portrait_id ORDER BY created DESC",
                {"portrait_id": portrait_id},
            ).fetchall()
        return [Job.model_validate(dict(row)) for row in rows]

    def claim(self) -> Job | None:
        """Takes the oldest job from the queue. Two workers never get the same one."""
        with self._connect() as connection:
            row = connection.execute(
                "UPDATE jobs SET status = 'running', started = ?, error = NULL WHERE id = "
                "(SELECT id FROM jobs WHERE status = 'queued' ORDER BY created LIMIT 1) RETURNING *",
                (_now(),),
            ).fetchone()
        return Job.model_validate(dict(row)) if row else None

    def finish(self, job: Job, result: bytes) -> None:
        path = self.get_result(job)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(result)
        self._set_finished(job.id, JobStatus.DONE, None)
        self.get_input(job.id).unlink(missing_ok=True)

    def fail(self, job_id: str, error: str) -> None:
        self._set_finished(job_id, JobStatus.FAILED, error)

    def _set_finished(self, job_id: str, status: JobStatus, error: str | None) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status = ?, error = ?, finished = ? WHERE id = ?", (status, error, _now(), job_id)
            )

    def retry(self, job_id: str) -> bool:
        """Puts a failed job to the end of the queue."""
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status = 'queued', error = NULL, created = ?, started = NULL, finished = NULL "
                "WHERE id = ? AND status = 'failed'",
                (_now(), job_id),
            )
        return cursor.rowcount > 0

    def delete(self, job: Job) -> bool:
        """Deletes a job with its result, or cancels it if it is in the queue. A running job can not be deleted."""
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM jobs WHERE id = ? AND status != 'running'", (job.id,))
        if not cursor.rowcount:
            return False
        self.get_result(job).unlink(missing_ok=True)
        self.get_input(job.id).unlink(missing_ok=True)
        return True

    def report_worker(self) -> None:
        """Tells that the worker is alive."""
        with self._connect() as connection:
            connection.execute("UPDATE worker_state SET seen = ?", (_now(),))

    def set_activity(self, activity: Activity, done: int = 0, total: int = 0) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO worker_state (id, seen, activity, since, done, total) VALUES (1, :now, :activity, :now, "
                ":done, :total) ON CONFLICT (id) DO UPDATE SET seen = :now, done = :done, total = :total, "
                "since = CASE WHEN activity = :activity THEN since ELSE :now END, activity = :activity",
                {"now": _now(), "activity": activity.value, "done": done, "total": total},
            )

    def remove_worker(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM worker_state")

    def get_worker(self) -> WorkerState | None:
        with self._connect() as connection:
            row = connection.execute("SELECT seen, activity, since, done, total FROM worker_state").fetchone()
        return WorkerState.model_validate(dict(row)) if row else None

    def has_queued(self) -> bool:
        with self._connect() as connection:
            return bool(connection.execute("SELECT 1 FROM jobs WHERE status = 'queued' LIMIT 1").fetchone())

    def add_tag_batch(self, started: datetime, portraits: int) -> None:
        with self._connect() as connection:
            connection.execute("INSERT INTO tag_batches VALUES (?, ?, ?)", (started.isoformat(), _now(), portraits))

    def get_seconds_per_portrait(self) -> float | None:
        """Returns how long it took to tag a portrait in the last batches."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tag_batches ORDER BY finished DESC LIMIT ?", (DURATION_SAMPLE,)
            ).fetchall()
        portraits = sum(row["portraits"] for row in rows)
        seconds = sum(_get_seconds(row) for row in rows)
        return seconds / portraits if portraits else None

    def add_tag_failure(self, portrait_id: str, error: str) -> None:
        with self._connect() as connection:
            connection.execute("INSERT OR REPLACE INTO tag_failures VALUES (?, ?, ?)", (portrait_id, error, _now()))

    def get_tag_failures(self) -> dict[str, str]:
        """Returns errors by portrait. These portraits are not tagged again until the failures are cleared."""
        with self._connect() as connection:
            rows = connection.execute("SELECT portrait_id, error FROM tag_failures").fetchall()
        return {row["portrait_id"]: row["error"] for row in rows}

    def clear_tag_failures(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM tag_failures")

    def return_lost_jobs(self) -> None:
        """There is only one worker, so when it starts, nobody is working on running jobs."""
        with self._connect() as connection:
            connection.execute("UPDATE jobs SET status = 'queued', started = NULL WHERE status = 'running'")

    def get_usual_seconds(self, kind: JobKind) -> float | None:
        """Returns how long the last jobs took."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT started, finished FROM jobs WHERE status = 'done' AND started IS NOT NULL AND kind = ? "
                "ORDER BY finished DESC LIMIT ?",
                (kind.value, DURATION_SAMPLE),
            ).fetchall()
        durations = sorted(_get_seconds(row) for row in rows)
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


def _get_seconds(row: sqlite3.Row) -> float:
    return (datetime.fromisoformat(row["finished"]) - datetime.fromisoformat(row["started"])).total_seconds()
