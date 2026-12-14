import random
from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from portrait_search.catalog.encoder import Encoder, SiglipEncoder
from portrait_search.catalog.entities import CatalogPortrait, Pack, Setting, Style
from portrait_search.catalog.index import ANNOTATIONS_FILE_NAME, CatalogIndex, load_annotations
from portrait_search.catalog.search import CatalogSearch, Filters, SearchResult
from portrait_search.core.config import Config
from portrait_search.estimate import get_left_seconds
from portrait_search.generation import animation, editing
from portrait_search.jobs import Job, JobKind, JobStatus, JobStore, WorkerState

FRESH = {"Cache-Control": "no-cache"}
UNFINISHED = {JobStatus.QUEUED, JobStatus.RUNNING}
STATIC_FOLDER = Path(__file__).parent / "static"
PACK_SAMPLES = 6


class Page(StrEnum):
    PACKS = "packs"
    JOBS = "jobs"
    GALLERY = "gallery"


class Size(StrEnum):
    FULL = "full"
    MEDIUM = "medium"
    SMALL = "small"


SIZE_FILE_NAMES = {Size.FULL: "Fulllength.png", Size.MEDIUM: "Medium.png", Size.SMALL: "Small.png"}


class PortraitDetails(BaseModel):
    portrait: CatalogPortrait
    sizes: list[Size]
    # Animations and edits of this portrait, the newest first
    jobs: list[Job]
    # Ids of all the jobs that are running or waiting, in their order
    queue: list[str]
    # Seconds until each of them is ready
    left_seconds: dict[str, float]
    worker: WorkerState | None
    is_worker_alive: bool


class JobRequest(BaseModel):
    kind: JobKind
    # What should move or change. For an animation, it is made from tags and the description if it is empty
    prompt: str = Field(default="", max_length=1000)
    # A loop ends with the same picture, so there is less movement in it
    loop: bool = False
    # Finished edit to start from, instead of the original
    source_job_id: str | None = None


class JobWithPortrait(BaseModel):
    job: Job
    # Empty if the portrait is not in the catalog anymore
    portrait: CatalogPortrait | None


class JobProgress(BaseModel):
    queued: int
    running: int
    done: int
    failed: int
    usual_seconds: dict[JobKind, float | None]
    # Ids of jobs that are running or waiting, in their order, and seconds until each of them is ready
    queue: list[str]
    left_seconds: dict[str, float]


class TagFailure(BaseModel):
    portrait: CatalogPortrait
    error: str


class TagProgress(BaseModel):
    tagged: int
    total: int
    failures: list[TagFailure]
    usual_seconds: float | None


class Progress(BaseModel):
    worker: WorkerState | None
    is_worker_alive: bool
    jobs: JobProgress
    tags: TagProgress


class PackDetails(BaseModel):
    pack: Pack
    tagged: int
    # Ids of some portraits, to show what is inside
    samples: list[str]


class Game(BaseModel):
    name: str
    setting: Setting
    portraits: int


class FreshStaticFiles(StaticFiles):
    """Makes browsers check if the file has changed, otherwise pages get old styles after an update."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(FRESH)
        return response


def get_page(name: str) -> FileResponse:
    return FileResponse(STATIC_FOLDER / name, headers=FRESH)


def create_app(index: CatalogIndex, encoder: Encoder, jobs: JobStore, catalog_folder: Path) -> FastAPI:
    app = FastAPI(title="CRPG portrait search")
    catalog = CatalogSearch(index, encoder)
    portraits = {portrait.id: portrait for portrait in index.portraits}

    annotations_path = catalog_folder / ANNOTATIONS_FILE_NAME
    annotations_version = 0.0

    def refresh_tags() -> None:
        """The worker tags portraits while the site is running."""
        nonlocal annotations_version
        version = annotations_path.stat().st_mtime if annotations_path.exists() else 0
        if version != annotations_version:
            annotations_version = version
            index.annotate(load_annotations(catalog_folder))
            catalog.refresh()

    def get_original(portrait_id: str, size: Size) -> Path:
        return index.originals[portrait_id] / SIZE_FILE_NAMES[size]

    @app.get("/api/games")
    def games() -> list[Game]:
        result: dict[str, Game] = {}
        for portrait in index.portraits:
            game = result.setdefault(portrait.game, Game(name=portrait.game, setting=portrait.setting, portraits=0))
            game.portraits += 1
        return list(result.values())

    @app.get("/api/search")
    def search(
        q: str = Query(default="", max_length=300),
        setting: Setting | None = None,
        style: Style | None = None,
        game: str | None = None,
        pack: str | None = None,
        tag: list[str] = Query(default=[]),
        seed: int | None = None,
    ) -> SearchResult:
        refresh_tags()
        return catalog.search(q, Filters(setting=setting, style=style, game=game, pack=pack, tags=set(tag)), seed)

    @app.get("/api/packs")
    def packs() -> list[PackDetails]:
        refresh_tags()
        result = []
        for pack in index.packs:
            pack_portraits = [portrait for portrait in index.portraits if portrait.source_id == pack.id]
            step = max(1, len(pack_portraits) // PACK_SAMPLES)
            result.append(
                PackDetails(
                    pack=pack,
                    tagged=sum(portrait.is_tagged for portrait in pack_portraits),
                    samples=[portrait.id for portrait in pack_portraits[::step][:PACK_SAMPLES]],
                )
            )
        return result

    def get_usual_seconds() -> dict[JobKind, float | None]:
        return {kind: jobs.get_usual_seconds(kind) for kind in JobKind}

    def get_queue(worker: WorkerState | None) -> tuple[list[str], dict[str, float]]:
        # The running one was created before those that wait
        queue = sorted((job for job in jobs.get_all() if job.status in UNFINISHED), key=lambda job: job.created)
        left_seconds = get_left_seconds(queue, worker, get_usual_seconds(), datetime.now(UTC))
        return [job.id for job in queue], left_seconds

    @app.get("/api/progress")
    def progress() -> Progress:
        refresh_tags()
        counts = Counter(job.status for job in jobs.get_all())
        worker = jobs.get_worker()
        queue, left_seconds = get_queue(worker)
        return Progress(
            worker=worker,
            is_worker_alive=worker is not None and worker.is_alive,
            jobs=JobProgress(
                queued=counts[JobStatus.QUEUED],
                running=counts[JobStatus.RUNNING],
                done=counts[JobStatus.DONE],
                failed=counts[JobStatus.FAILED],
                usual_seconds=get_usual_seconds(),
                queue=queue,
                left_seconds=left_seconds,
            ),
            tags=TagProgress(
                tagged=sum(portrait.is_tagged for portrait in index.portraits),
                total=len(index.portraits),
                failures=[
                    TagFailure(portrait=portraits[portrait_id], error=error)
                    for portrait_id, error in jobs.get_tag_failures().items()
                    if portrait_id in portraits
                ],
                usual_seconds=jobs.get_seconds_per_portrait(),
            ),
        )

    @app.post("/api/tags/retry", status_code=202)
    def retry_tags() -> None:
        jobs.clear_tag_failures()

    @app.get("/api/portraits/{portrait_id}")
    def details(portrait_id: str) -> PortraitDetails:
        if portrait_id not in portraits:
            raise HTTPException(404, "Portrait not found")
        sizes = [size for size in Size if get_original(portrait_id, size).is_file()]
        worker = jobs.get_worker()
        queue, left_seconds = get_queue(worker)
        return PortraitDetails(
            portrait=portraits[portrait_id],
            sizes=sizes,
            jobs=jobs.get_all(portrait_id),
            queue=queue,
            left_seconds=left_seconds,
            worker=worker,
            is_worker_alive=worker is not None and worker.is_alive,
        )

    @app.post("/api/portraits/{portrait_id}/jobs", status_code=202)
    def add_job(portrait_id: str, request: JobRequest) -> Job:
        if portrait_id not in portraits:
            raise HTTPException(404, "Portrait not found")
        image = get_original(portrait_id, Size.FULL)
        if request.source_job_id:
            source = jobs.get(request.source_job_id)
            if not source or source.portrait_id != portrait_id or source.kind != JobKind.EDIT:
                raise HTTPException(404, "Changed portrait not found")
            image = jobs.get_result(source)
        if not image.is_file():
            raise HTTPException(404, "Image not found")

        text = request.prompt.strip()
        if request.kind == JobKind.EDIT:
            if not text:
                raise HTTPException(422, "Tell what to change")
            prompt = editing.get_prompt(text)
        else:
            prompt = text or animation.get_prompt(portraits[portrait_id])
        return jobs.add(
            request.kind,
            portrait_id,
            image,
            request=text,
            prompt=prompt,
            seed=random.randrange(2**32),
            loop=request.loop and request.kind == JobKind.ANIMATION,
            source_job_id=request.source_job_id,
        )

    @app.get("/api/jobs")
    def all_jobs() -> list[JobWithPortrait]:
        return [JobWithPortrait(job=job, portrait=portraits.get(job.portrait_id)) for job in jobs.get_all()]

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry(job_id: str) -> None:
        if not jobs.retry(job_id):
            raise HTTPException(409, "Only failed jobs can be retried")

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str) -> None:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        if not jobs.delete(job):
            raise HTTPException(409, "The job is running")

    @app.get("/results/{job_id}")
    def result(job_id: str) -> FileResponse:
        job = jobs.get(job_id)
        if not job or job.status != JobStatus.DONE or not jobs.get_result(job).is_file():
            raise HTTPException(404, "Result not found")
        return FileResponse(jobs.get_result(job))

    @app.get("/originals/{portrait_id}/{size}")
    def original(portrait_id: str, size: Size) -> FileResponse:
        if portrait_id not in portraits or not get_original(portrait_id, size).is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(get_original(portrait_id, size))

    @app.get("/portrait/{portrait_id}")
    def portrait_page(portrait_id: str) -> FileResponse:
        return get_page("portrait.html")

    @app.get("/{page}")
    def page(page: Page) -> FileResponse:
        return get_page(f"{page}.html")

    @app.get("/")
    def index_page() -> FileResponse:
        return get_page("index.html")

    app.mount("/static", FreshStaticFiles(directory=STATIC_FOLDER), name="static")
    app.mount("/thumbnails", StaticFiles(directory=catalog_folder / "thumbnails", check_dir=False), name="thumbnails")
    return app


def create_default_app() -> FastAPI:
    config = Config()
    index = CatalogIndex.load(config.catalog_folder)
    # Vectors are only comparable when they come from the same model
    encoder = SiglipEncoder(index.encoder_name)
    return create_app(index, encoder, JobStore(config.animations_folder), config.catalog_folder)
