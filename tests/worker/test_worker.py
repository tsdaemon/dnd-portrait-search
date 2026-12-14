import io
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from portrait_search.catalog.entities import CatalogPortrait, Setting, Style
from portrait_search.catalog.index import CatalogIndex, load_annotations, save_annotations
from portrait_search.catalog.tagger import Annotation, Tagger
from portrait_search.generation.comfy import ComfyClient, GenerationError, Workflow
from portrait_search.jobs import Job, JobKind, JobStatus, JobStore
from portrait_search.worker.engines import Engine, EngineError, EngineSwitch
from portrait_search.worker.worker import TAG_BATCH, Worker

PORTRAITS = TAG_BATCH + 5


class Engines:
    """Remembers what the worker did, and fails when asked."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.crash: set[str] = set()
        self.broken: set[str] = set()

    def use(self, name: str) -> None:
        if name in self.broken:
            raise EngineError(f"No {name}")
        self.log.append(name)


class FakeComfy(ComfyClient):
    """Returns the prompt instead of a video, and a blue picture for edits."""

    def __init__(self, engines: Engines) -> None:
        self.engines = engines

    def run(self, image: Image.Image, get_workflow: Callable[[str], Workflow]) -> bytes:
        workflow = get_workflow("name")
        if "positive" not in workflow:
            result = io.BytesIO()
            Image.new("RGB", image.size, (0, 0, 255)).save(result, "PNG")
            return result.getvalue()
        prompt = workflow["positive"]["inputs"]["text"]
        if prompt == "fail":
            raise GenerationError("Out of memory")
        if prompt in self.engines.crash:
            raise httpx.ConnectError("Connection refused")
        return prompt.encode()


class FakeTagger(Tagger):
    def __init__(self, engines: Engines) -> None:
        self.engines = engines

    def annotate(self, image: Image.Image) -> Annotation:
        if "tagger" in self.engines.crash:
            raise httpx.ReadTimeout("timed out")
        return Annotation(description="", tags={}, checked=True)

    def check(self, image: Image.Image, annotation: Annotation) -> Annotation:
        return annotation.model_copy(update={"checked": True})


@pytest.fixture
def engines() -> Engines:
    return Engines()


@pytest.fixture
def original(tmp_path: Path) -> Path:
    path = tmp_path / "pack/Fulllength.png"
    path.parent.mkdir()
    Image.new("RGB", (69, 102)).save(path)
    return path


@pytest.fixture
def catalog(tmp_path: Path, original: Path) -> Path:
    portraits = [
        CatalogPortrait(
            id=str(i),
            name=None,
            source_id="",
            source_title="",
            source_url=None,
            author=None,
            game="",
            setting=Setting.FANTASY,
            style=Style.PAINTED,
        )
        for i in range(PORTRAITS)
    ]
    folder = tmp_path / "catalog"
    folder.mkdir()
    originals = {portrait.id: original.parent for portrait in portraits}
    CatalogIndex("", portraits, np.zeros((PORTRAITS, 1), dtype=np.float32), originals, []).save(folder)
    return folder


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "animations")


@pytest.fixture
def worker(store: JobStore, catalog: Path, engines: Engines) -> Worker:
    return Worker(
        store,
        catalog,
        FakeComfy(engines),
        FakeTagger(engines),
        use_comfy=lambda: engines.use("comfy"),
        use_tagger=lambda: engines.use("tagger"),
        stop_engine=lambda: engines.log.append("stop"),
    )


def add(store: JobStore, image: Path, prompt: str, kind: JobKind = JobKind.ANIMATION) -> Job:
    return store.add(kind, "0", image, prompt, prompt, seed=1)


def test_animations_go_between_batches_of_tags(
    worker: Worker, store: JobStore, catalog: Path, engines: Engines, original: Path
) -> None:
    # GIVEN one batch is done, and then somebody asks for animations
    assert worker.step()
    assert len(load_annotations(catalog)) == TAG_BATCH
    good = add(store, original, "good")
    bad = add(store, original, "fail")
    # WHEN the worker continues
    assert worker.step()
    assert worker.step()
    assert not worker.step()
    # THEN every engine is started once for all its work
    assert engines.log == ["tagger", "comfy", "tagger"]
    assert len(load_annotations(catalog)) == PORTRAITS
    assert store.get_result(good).read_bytes() == b"good"
    failed = store.get(bad.id)
    assert failed and (failed.status, failed.error) == (JobStatus.FAILED, "GenerationError: Out of memory")


def test_crashed_animation_is_tried_again_once(
    worker: Worker, store: JobStore, engines: Engines, original: Path
) -> None:
    engines.crash.add("heavy")
    job = add(store, original, "heavy")
    worker.step()
    assert [j.status for j in store.get_all()] == [JobStatus.QUEUED]
    worker.step()
    assert [j.status for j in store.get_all()] == [JobStatus.FAILED]
    assert engines.log == ["comfy", "stop", "comfy", "stop"]
    assert store.get_input(job.id).exists()


def test_portrait_that_crashes_the_tagger_is_skipped(
    worker: Worker, store: JobStore, catalog: Path, engines: Engines
) -> None:
    engines.crash.add("tagger")
    worker.step()
    worker.step()
    assert list(store.get_tag_failures()) == ["0"]
    engines.crash.clear()
    while worker.step():
        pass
    assert len(load_annotations(catalog)) == PORTRAITS - 1


def test_engine_that_is_not_set_up(worker: Worker, store: JobStore, engines: Engines, original: Path) -> None:
    engines.broken = {"comfy", "tagger"}
    add(store, original, "good")
    for _ in range(10):
        worker.step()
    assert not worker.step()
    assert [job.error for job in store.get_all()] == ["No comfy"]
    assert len(store.get_tag_failures()) == PORTRAITS


def test_engine_switch(tmp_path: Path) -> None:
    def get_engine(name: str, port: int) -> Engine:
        command = (sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1")
        return Engine(name, command, f"http://127.0.0.1:{port}/", tmp_path / f"{name}.log")

    engines = EngineSwitch()
    first, second = get_engine("first", 18431), get_engine("second", 18432)
    engines.use(first)
    process = engines.process
    engines.use(first)
    assert process and engines.process is process
    engines.use(second)
    assert process.poll() is not None
    engines.stop()
    with pytest.raises(httpx.ConnectError):
        httpx.get(second.health_url)

    broken = Engine("broken", (sys.executable, "-c", "raise SystemExit(1)"), first.health_url, tmp_path / "broken.log")
    start = time.monotonic()
    with pytest.raises(EngineError, match="broken.log"):
        engines.use(broken)
    assert time.monotonic() - start < 30


def test_edit(worker: Worker, store: JobStore, original: Path) -> None:
    job = add(store, original, "make it blue", JobKind.EDIT)
    worker.step()
    with Image.open(store.get_result(job)) as result:
        assert result.size == (69, 102) and result.getpixel((0, 0)) == (0, 0, 255)


def test_old_tags_are_only_checked(worker: Worker, catalog: Path) -> None:
    save_annotations({"0": Annotation(description="Old", tags={"weapon": ["whip"]})}, catalog)
    worker.step()
    annotations = load_annotations(catalog)
    assert annotations["0"] == Annotation(description="Old", tags={"weapon": ["whip"]}, checked=True)


def test_tagging_stops_when_somebody_waits(
    worker: Worker, store: JobStore, catalog: Path, original: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    annotate = worker.tagger.annotate

    def annotate_and_ask_for_animation(image: Image.Image) -> Annotation:
        add(store, original, "good")
        return annotate(image)

    monkeypatch.setattr(worker.tagger, "annotate", annotate_and_ask_for_animation)
    worker.step()
    assert len(load_annotations(catalog)) == 1
    monkeypatch.setattr(worker.tagger, "annotate", annotate)
    worker.step()
    assert [job.status for job in store.get_all()] == [JobStatus.DONE]
