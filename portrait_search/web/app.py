import random
from enum import StrEnum
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from portrait_search.animation.comfy import ComfyAnimator, get_prompt
from portrait_search.animation.jobs import AnimationJobs, AnimationStatus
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
    animation: AnimationStatus


class AnimationRequest(BaseModel):
    # What should happen, made from tags and the description if it is empty
    prompt: str = Field(default="", max_length=1000)
    # A loop ends with the same picture, so there is less movement in it
    loop: bool = True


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
            portrait=portraits[portrait_id], sizes=sizes, animation=animations.get_status(portrait_id)
        )

    @app.post("/api/portraits/{portrait_id}/animation", status_code=202)
    def animate(portrait_id: str, request: AnimationRequest) -> None:
        if portrait_id not in portraits or not get_original(portrait_id, Size.FULL).is_file():
            raise HTTPException(404, "Portrait not found")
        prompt = request.prompt.strip() or get_prompt(portraits[portrait_id])
        original = get_original(portrait_id, Size.FULL)
        animations.start(portrait_id, original, prompt, seed=random.randrange(2**32), loop=request.loop)

    @app.get("/animations/{portrait_id}")
    def animation(portrait_id: str) -> FileResponse:
        if portrait_id not in portraits or not animations.get_path(portrait_id).is_file():
            raise HTTPException(404, "Animation not found")
        # The file changes when the portrait is animated again
        return FileResponse(animations.get_path(portrait_id), headers={"Cache-Control": "no-cache"})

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
    animations = AnimationJobs(ComfyAnimator(config.comfyui_url), config.local_data_folder / "animations")
    return create_app(index, SiglipEncoder(index.encoder_name), animations, config.catalog_folder / "thumbnails")
