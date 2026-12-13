from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_search.animation.jobs import AnimationJobs
from portrait_search.catalog.entities import CatalogPortrait, Setting, Style
from portrait_search.catalog.index import CatalogIndex
from portrait_search.web.app import create_app
from tests.catalog.conftest import ColorEncoder


def portrait(id: str, game: str, setting: Setting, style: Style, tags: list[str]) -> CatalogPortrait:
    return CatalogPortrait(
        id=id,
        name=id,
        source_title="Pack",
        source_url="https://example.com",
        author=None,
        game=game,
        setting=setting,
        style=style,
        tags={"role": tags},
    )


@pytest.fixture
def jobs(tmp_path: Path) -> AnimationJobs:
    return AnimationJobs(tmp_path / "animations")


@pytest.fixture
def client(tmp_path: Path, jobs: AnimationJobs) -> TestClient:
    portraits = [
        portrait("a", "Kingmaker", Setting.FANTASY, Style.ANIME, ["archer"]),
        portrait("b", "Rogue Trader", Setting.SCIFI, Style.PAINTED, ["tech"]),
    ]
    pack = tmp_path / "pack"
    pack.mkdir()
    Image.new("RGB", (692, 1024)).save(pack / "Fulllength.png")
    (pack / "Small.png").write_bytes(b"small")
    (pack / "id").write_bytes(b"not a portrait")
    vectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    index = CatalogIndex("color", portraits, vectors, originals={"a": pack, "b": tmp_path / "deleted"})
    return TestClient(create_app(index, ColorEncoder(), jobs, tmp_path))


def test_search(client: TestClient) -> None:
    def search(**params: str) -> tuple[list[str], list[str]]:
        result = client.get("/api/search", params=params).json()
        return [p["id"] for p in result["exact"]], [p["id"] for p in result["similar"]]

    assert search(q="green") == ([], ["b"])
    assert search(q="green", setting="fantasy") == ([], [])
    assert search(q="red", style="anime") == ([], ["a"])
    assert search() == (["a", "b"], [])
    assert search(tag="archer") == (["a"], [])
    assert client.get("/api/search", params={"setting": "western"}).status_code == 422


def test_games_and_page(client: TestClient) -> None:
    assert client.get("/api/games").json() == [
        {"name": "Kingmaker", "setting": "fantasy", "portraits": 1},
        {"name": "Rogue Trader", "setting": "scifi", "portraits": 1},
    ]
    assert "CRPG portrait search" in client.get("/").text


def test_portrait_page_with_available_sizes(client: TestClient) -> None:
    details = client.get("/api/portraits/a").json()
    assert details["portrait"]["id"] == "a"
    assert details["sizes"] == ["full", "small"]
    assert client.get("/originals/a/full").headers["content-type"] == "image/png"
    assert client.get("/portrait/a").status_code == 200
    # THEN only portrait images are served
    assert client.get("/originals/a/medium").status_code == 404
    assert client.get("/originals/a/id").status_code == 422
    assert client.get("/originals/unknown/full").status_code == 404
    # THEN a portrait whose pack was deleted has no images
    assert client.get("/api/portraits/b").json()["sizes"] == []
    assert client.get("/api/portraits/unknown").status_code == 404


def test_animations(client: TestClient, jobs: AnimationJobs) -> None:
    # WHEN two animations are requested, with and without a prompt
    for request in ({"prompt": "the cloak moves", "loop": False}, {}):
        assert client.post("/api/portraits/a/animations", json=request).status_code == 202
    with_prompt, without_prompt = reversed(client.get("/api/portraits/a").json()["animations"])
    assert (with_prompt["prompt"], with_prompt["loop"], with_prompt["status"]) == ("the cloak moves", False, "queued")
    assert without_prompt["request"] == "" and "breathes" in without_prompt["prompt"]
    assert with_prompt["seed"] != without_prompt["seed"]
    assert client.get(f"/animations/{with_prompt['id']}").status_code == 404

    # WHEN the worker makes the first one, and can not make the second one
    for _ in range(2):
        job = jobs.claim()
        assert job
        jobs.finish(job.id, b"video") if job.request else jobs.fail(job.id, "Out of memory")
    queue = client.get("/api/animations").json()
    assert [(j["job"]["status"], j["job"]["error"]) for j in queue["jobs"]] == [
        ("failed", "Out of memory"),
        ("done", None),
    ]
    assert queue["jobs"][0]["portrait"]["id"] == "a"
    assert client.get(f"/animations/{with_prompt['id']}").content == b"video"

    # THEN the failed one can be retried, and not the finished one
    assert client.post(f"/api/animations/{without_prompt['id']}/retry").status_code == 202
    assert client.post(f"/api/animations/{with_prompt['id']}/retry").status_code == 409

    # THEN a running one can not be deleted, the others can
    assert jobs.claim()
    assert client.delete(f"/api/animations/{without_prompt['id']}").status_code == 409
    assert client.delete(f"/api/animations/{with_prompt['id']}").status_code == 204
    assert client.delete(f"/api/animations/{with_prompt['id']}").status_code == 404
    assert client.get(f"/animations/{with_prompt['id']}").status_code == 404

    # THEN a portrait without the original can not be animated
    assert client.post("/api/portraits/b/animations", json={}).status_code == 404
    assert "animations" in client.get("/animations").text
