import random
from enum import StrEnum
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from portrait_search.animation.comfy import get_prompt
from portrait_search.animation.jobs import AnimationJob, AnimationJobs, JobStatus
from portrait_search.catalog.encoder import Encoder, SiglipEncoder
from portrait_search.catalog.entities import CatalogPortrait, Setting, Style
from portrait_search.catalog.index import CatalogIndex
from portrait_search.catalog.search import CatalogSearch, Filters, SearchResult
from portrait_search.core.config import Config

STATIC_FOLDER = Path(__file__).parent / "static"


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


class Queue(BaseModel):
    jobs: list[JobWithPortrait]
    is_worker_alive: bool
    usual_seconds: float | None


class Game(BaseModel):
    name: str
    setting: Setting
    portraits: int


def create_app(index: CatalogIndex, encoder: Encoder, animations: AnimationJobs, thumbnails: Path) -> FastAPI:
    app = FastAPI(title="CRPG portrait search")
    catalog = CatalogSearch(index, encoder)
    portraits = {portrait.id: portrait for portrait in index.portraits}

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
        tag: list[str] = Query(default=[]),
    ) -> SearchResult:
        return catalog.search(q, Filters(setting=setting, style=style, game=game, tags=set(tag)))

    @app.get("/api/portraits/{portrait_id}")
    def details(portrait_id: str) -> PortraitDetails:
        if portrait_id not in portraits:
            raise HTTPException(404, "Portrait not found")
        sizes = [size for size in Size if get_original(portrait_id, size).is_file()]
        return PortraitDetails(
            portrait=portraits[portrait_id],
            sizes=sizes,
            animations=animations.get_all(portrait_id),
        )

    @app.post("/api/portraits/{portrait_id}/animations", status_code=202)
    def animate(portrait_id: str, request: AnimationRequest) -> AnimationJob:
        if portrait_id not in portraits or not get_original(portrait_id, Size.FULL).is_file():
            raise HTTPException(404, "Portrait not found")
        text = request.prompt.strip()
        return animations.add(
            portrait_id,
            original=get_original(portrait_id, Size.FULL),
            request=text,
            prompt=text or get_prompt(portraits[portrait_id]),
            loop=request.loop,
            seed=random.randrange(2**32),
        )

    @app.get("/api/animations")
    def queue() -> Queue:
        return Queue(
            jobs=[JobWithPortrait(job=job, portrait=portraits.get(job.portrait_id)) for job in animations.get_all()],
            is_worker_alive=animations.is_worker_alive(),
            usual_seconds=animations.get_usual_seconds(),
        )

    @app.post("/api/animations/{job_id}/retry", status_code=202)
    def retry(job_id: str) -> None:
        if not animations.retry(job_id):
            raise HTTPException(409, "Only failed animations can be retried")

    @app.delete("/api/animations/{job_id}", status_code=204)
    def delete_animation(job_id: str) -> None:
        if not animations.get(job_id):
            raise HTTPException(404, "Animation not found")
        if not animations.delete(job_id):
            raise HTTPException(409, "The animation is being made")

    @app.get("/animations/{job_id}")
    def animation(job_id: str) -> FileResponse:
        job = animations.get(job_id)
        if not job or job.status != JobStatus.DONE or not animations.get_video(job.id).is_file():
            raise HTTPException(404, "Animation not found")
        return FileResponse(animations.get_video(job.id))

    @app.get("/animations")
    def animations_page() -> FileResponse:
        return FileResponse(STATIC_FOLDER / "animations.html")

    @app.get("/originals/{portrait_id}/{size}")
    def original(portrait_id: str, size: Size) -> FileResponse:
        if portrait_id not in portraits or not get_original(portrait_id, size).is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(get_original(portrait_id, size))

    @app.get("/portrait/{portrait_id}")
    def portrait_page(portrait_id: str) -> FileResponse:
        return FileResponse(STATIC_FOLDER / "portrait.html")

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC_FOLDER / "index.html")

    app.mount("/thumbnails", StaticFiles(directory=thumbnails), name="thumbnails")
    return app


def create_default_app() -> FastAPI:
    config = Config()
    index = CatalogIndex.load(config.catalog_folder)
    # Vectors are only comparable when they come from the same model
    animations = AnimationJobs(config.animations_folder)
    return create_app(index, SiglipEncoder(index.encoder_name), animations, config.catalog_folder / "thumbnails")
