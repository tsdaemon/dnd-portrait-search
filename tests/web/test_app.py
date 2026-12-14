from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx import Response
from PIL import Image

from portrait_search.catalog.entities import CatalogPortrait, Pack, Setting, Style
from portrait_search.catalog.index import CatalogIndex, save_annotations
from portrait_search.catalog.tagger import Annotation
from portrait_search.jobs import Activity, JobStore
from portrait_search.web.app import create_app
from tests.catalog.conftest import ColorEncoder


def portrait(id: str, game: str, setting: Setting, style: Style, tags: list[str]) -> CatalogPortrait:
    return CatalogPortrait(
        id=id,
        name=id,
        source_id=f"pack-{id}",
        source_title="Pack",
        source_url="https://example.com",
        author=None,
        game=game,
        setting=setting,
        style=style,
        tags={"role": tags},
    )


@pytest.fixture
def jobs(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "animations")


@pytest.fixture
def client(tmp_path: Path, jobs: JobStore) -> TestClient:
    portraits = [
        portrait("a", "Kingmaker", Setting.FANTASY, Style.ANIME, ["archer"]),
        portrait("b", "Rogue Trader", Setting.SCIFI, Style.PAINTED, ["tech"]),
    ]
    pack = tmp_path / "pack"
    pack.mkdir()
    Image.new("RGB", (692, 1024)).save(pack / "Fulllength.png")
    (pack / "Small.png").write_bytes(b"small")
    (pack / "id").write_bytes(b"not a portrait")
    packs = [
        Pack(id=f"pack-{p.id}", title=p.id, game=p.game, setting=p.setting, files=2, portraits=1) for p in portraits
    ]
    vectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    index = CatalogIndex("color", portraits, vectors, originals={"a": pack, "b": tmp_path / "deleted"}, packs=packs)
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
    assert search(pack="pack-b") == (["b"], [])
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


def add_job(client: TestClient, **request: object) -> Response:
    return client.post("/api/portraits/a/jobs", json=request)


def test_jobs(client: TestClient, jobs: JobStore) -> None:
    # WHEN two animations are requested, with and without a prompt
    assert add_job(client, kind="animation", prompt="the cloak moves").status_code == 202
    assert add_job(client, kind="animation", loop=True).status_code == 202
    details = client.get("/api/portraits/a").json()
    with_prompt, without_prompt = reversed(details["jobs"])
    assert (with_prompt["prompt"], with_prompt["loop"], with_prompt["status"]) == ("the cloak moves", False, "queued")
    assert without_prompt["request"] == "" and "breathes" in without_prompt["prompt"] and without_prompt["loop"]
    assert with_prompt["seed"] != without_prompt["seed"]
    assert details["queue"] == [with_prompt["id"], without_prompt["id"]]
    left = details["left_seconds"]
    assert 0 < left[with_prompt["id"]] < left[without_prompt["id"]]
    assert not details["is_worker_alive"]
    assert client.get(f"/results/{with_prompt['id']}").status_code == 404

    # WHEN the worker makes the first one, and can not make the second one
    for _ in range(2):
        job = jobs.claim()
        assert job
        jobs.finish(job, b"video") if job.request else jobs.fail(job.id, "Out of memory")
    all_jobs = client.get("/api/jobs").json()
    assert [(j["job"]["status"], j["job"]["error"]) for j in all_jobs] == [("failed", "Out of memory"), ("done", None)]
    assert all_jobs[0]["portrait"]["id"] == "a"
    assert client.get(f"/results/{with_prompt['id']}").content == b"video"

    # THEN the failed one can be retried, and not the finished one
    assert client.post(f"/api/jobs/{without_prompt['id']}/retry").status_code == 202
    assert client.post(f"/api/jobs/{with_prompt['id']}/retry").status_code == 409

    # THEN a running one can not be deleted, the others can
    assert jobs.claim()
    assert client.delete(f"/api/jobs/{without_prompt['id']}").status_code == 409
    assert client.delete(f"/api/jobs/{with_prompt['id']}").status_code == 204
    assert client.delete(f"/api/jobs/{with_prompt['id']}").status_code == 404
    assert client.get(f"/results/{with_prompt['id']}").status_code == 404

    # THEN a portrait without the original can not be animated
    assert client.post("/api/portraits/b/jobs", json={"kind": "animation"}).status_code == 404


def test_edit_and_continue_with_it(client: TestClient, jobs: JobStore) -> None:
    assert add_job(client, kind="edit", prompt=" ").status_code == 422
    edit = add_job(client, kind="edit", prompt="a red cloak", loop=True).json()
    assert edit["request"] == "a red cloak" and "Keep everything else" in edit["prompt"] and not edit["loop"]
    job = jobs.claim()
    assert job
    jobs.finish(job, b"changed")

    # WHEN the changed portrait is animated
    animation = add_job(client, kind="animation", source_job_id=edit["id"]).json()
    # THEN the worker gets it instead of the original
    assert jobs.get_input(animation["id"]).read_bytes() == b"changed"
    assert add_job(client, kind="edit", prompt="x", source_job_id=animation["id"]).status_code == 404
    other = client.post("/api/portraits/b/jobs", json={"kind": "animation", "source_job_id": edit["id"]})
    assert other.status_code == 404


def test_progress(client: TestClient, jobs: JobStore, tmp_path: Path) -> None:
    progress = client.get("/api/progress").json()
    assert (progress["is_worker_alive"], progress["worker"]) == (False, None)
    assert (progress["tags"]["tagged"], progress["tags"]["total"]) == (0, 2)

    # WHEN the worker tags one portrait, fails with another one, and there is an animation in the queue
    jobs.set_activity(Activity.TAGGING, done=1, total=2)
    save_annotations({"a": Annotation(description="An elf", tags={"race": ["elf"]}, checked=True)}, tmp_path)
    jobs.add_tag_failure("b", "Broken file")
    add_job(client, kind="animation")

    # THEN the site sees it without a restart
    progress = client.get("/api/progress").json()
    assert progress["is_worker_alive"] and progress["worker"]["activity"] == "tagging"
    assert progress["tags"]["tagged"] == 1
    assert [(f["portrait"]["id"], f["error"]) for f in progress["tags"]["failures"]] == [("b", "Broken file")]
    assert progress["jobs"]["queued"] == 1
    assert [p["id"] for p in client.get("/api/search", params={"tag": "elf"}).json()["exact"]] == ["a"]

    assert client.post("/api/tags/retry").status_code == 202
    save_annotations({}, tmp_path)
    assert client.get("/api/progress").json()["tags"]["tagged"] == 0
    assert client.get("/api/progress").json()["tags"]["failures"] == []


def test_packs_and_pages(client: TestClient) -> None:
    packs = client.get("/api/packs").json()
    assert [(p["pack"]["id"], p["samples"], p["tagged"]) for p in packs] == [("pack-a", ["a"], 0), ("pack-b", ["b"], 0)]
    for page in ("/packs", "/jobs", "/gallery", "/static/common.css"):
        response = client.get(page)
        assert (response.status_code, response.headers["cache-control"]) == (200, "no-cache")
    assert client.get("/unknown").status_code == 422
