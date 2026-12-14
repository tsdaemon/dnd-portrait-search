import random
from collections import Counter
from enum import StrEnum
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from portrait_search.animation.comfy import get_prompt
from portrait_search.catalog.encoder import Encoder, SiglipEncoder
from portrait_search.catalog.entities import CatalogPortrait, Pack, Setting, Style
from portrait_search.catalog.index import ANNOTATIONS_FILE_NAME, CatalogIndex, load_annotations
from portrait_search.catalog.search import CatalogSearch, Filters, SearchResult
from portrait_search.core.config import Config
from portrait_search.jobs import AnimationJob, JobStatus, JobStore, WorkerState

STATIC_FOLDER = Path(__file__).parent / "static"
PACK_SAMPLES = 6


class Page(StrEnum):
    PACKS = "packs"
    JOBS = "jobs"
    ANIMATIONS = "animations"


class Size(StrEnum):
    FULL = "full"
    MEDIUM = "medium"
    SMALL = "small"


SIZE_FILE_NAMES = {Size.FULL: "Fulllength.png", Size.MEDIUM: "Medium.png", Size.SMALL: "Small.png"}


class PortraitDetails(BaseModel):
    portrait: CatalogPortrait
    sizes: list[Size]
    # Finished animations and jobs, the newest first
    animations: list[AnimationJob]


class AnimationRequest(BaseModel):
    # What should happen, made from tags and the description if it is empty
    prompt: str = Field(default="", max_length=1000)
    # A loop ends with the same picture, so there is less movement in it
    loop: bool = True


class JobWithPortrait(BaseModel):
    job: AnimationJob
    # Empty if the portrait is not in the catalog anymore
    portrait: CatalogPortrait | None


class AnimationProgress(BaseModel):
    queued: int
    running: int
    done: int
    failed: int
    usual_seconds: float | None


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
    animations: AnimationProgress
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
    ) -> SearchResult:
        refresh_tags()
        return catalog.search(q, Filters(setting=setting, style=style, game=game, pack=pack, tags=set(tag)))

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
                    tagged=sum(portrait.description is not None for portrait in pack_portraits),
                    samples=[portrait.id for portrait in pack_portraits[::step][:PACK_SAMPLES]],
                )
            )
        return result

    @app.get("/api/progress")
    def progress() -> Progress:
        refresh_tags()
        counts = Counter(job.status for job in jobs.get_all())
        worker = jobs.get_worker()
        return Progress(
            worker=worker,
            is_worker_alive=worker is not None and worker.is_alive,
            animations=AnimationProgress(
                queued=counts[JobStatus.QUEUED],
                running=counts[JobStatus.RUNNING],
                done=counts[JobStatus.DONE],
                failed=counts[JobStatus.FAILED],
                usual_seconds=jobs.get_usual_seconds(),
            ),
            tags=TagProgress(
                tagged=sum(portrait.description is not None for portrait in index.portraits),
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
        return PortraitDetails(
            portrait=portraits[portrait_id],
            sizes=sizes,
            animations=jobs.get_all(portrait_id),
        )

    @app.post("/api/portraits/{portrait_id}/animations", status_code=202)
    def animate(portrait_id: str, request: AnimationRequest) -> AnimationJob:
        if portrait_id not in portraits or not get_original(portrait_id, Size.FULL).is_file():
            raise HTTPException(404, "Portrait not found")
        text = request.prompt.strip()
        return jobs.add(
            portrait_id,
            original=get_original(portrait_id, Size.FULL),
            request=text,
            prompt=text or get_prompt(portraits[portrait_id]),
            loop=request.loop,
            seed=random.randrange(2**32),
        )

    @app.get("/api/animations")
    def animations() -> list[JobWithPortrait]:
        return [JobWithPortrait(job=job, portrait=portraits.get(job.portrait_id)) for job in jobs.get_all()]

    @app.post("/api/animations/{job_id}/retry", status_code=202)
    def retry(job_id: str) -> None:
        if not jobs.retry(job_id):
            raise HTTPException(409, "Only failed animations can be retried")

    @app.delete("/api/animations/{job_id}", status_code=204)
    def delete_animation(job_id: str) -> None:
        if not jobs.get(job_id):
            raise HTTPException(404, "Animation not found")
        if not jobs.delete(job_id):
            raise HTTPException(409, "The animation is being made")

    @app.get("/animations/{job_id}")
    def animation(job_id: str) -> FileResponse:
        job = jobs.get(job_id)
        if not job or job.status != JobStatus.DONE or not jobs.get_video(job.id).is_file():
            raise HTTPException(404, "Animation not found")
        return FileResponse(jobs.get_video(job.id))

    @app.get("/originals/{portrait_id}/{size}")
    def original(portrait_id: str, size: Size) -> FileResponse:
        if portrait_id not in portraits or not get_original(portrait_id, size).is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(get_original(portrait_id, size))

    @app.get("/portrait/{portrait_id}")
    def portrait_page(portrait_id: str) -> FileResponse:
        return FileResponse(STATIC_FOLDER / "portrait.html")

    @app.get("/{page}")
    def page(page: Page) -> FileResponse:
        return FileResponse(STATIC_FOLDER / f"{page}.html")

    @app.get("/")
    def index_page() -> FileResponse:
        return FileResponse(STATIC_FOLDER / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_FOLDER), name="static")
    app.mount("/thumbnails", StaticFiles(directory=catalog_folder / "thumbnails", check_dir=False), name="thumbnails")
    return app


def create_default_app() -> FastAPI:
    config = Config()
    index = CatalogIndex.load(config.catalog_folder)
    # Vectors are only comparable when they come from the same model
    encoder = SiglipEncoder(index.encoder_name)
    return create_app(index, encoder, JobStore(config.animations_folder), config.catalog_folder)
