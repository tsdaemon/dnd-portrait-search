import io
import json

import httpx
import pytest
from PIL import Image

from portrait_search.catalog.entities import CatalogPortrait, Setting, Style
from portrait_search.generation import editing
from portrait_search.generation.animation import animate, get_prompt, get_size, get_workflow
from portrait_search.generation.comfy import ComfyClient, GenerationError


def make_portrait(tags: dict[str, list[str]]) -> CatalogPortrait:
    return CatalogPortrait(
        id="",
        name=None,
        source_id="",
        source_title="",
        source_url=None,
        author=None,
        game="",
        setting=Setting.FANTASY,
        style=Style.PAINTED,
        description="An archer.",
        tags=tags,
    )


def test_prompt_only_moves_what_is_in_the_portrait() -> None:
    prompt = get_prompt(make_portrait({"hair": ["red hair"], "feature": ["cloak"]}))
    assert "An archer." in prompt and "hair moves" in prompt and "cloak sways" in prompt
    assert "flames" not in prompt
    assert "hair moves" not in get_prompt(make_portrait({"hair": ["bald"]}))


@pytest.mark.parametrize("size", [(692, 1024), (1080, 1480), (100, 100)])
def test_size_keeps_proportions(size: tuple[int, int]) -> None:
    width, height = get_size(Image.new("RGB", size))
    assert width % 16 == height % 16 == 0
    assert width / height == pytest.approx(size[0] / size[1], rel=0.04)


def test_workflow_links_exist() -> None:
    workflow = get_workflow("image.png", "prompt", (480, 720), seed=1, loop=True)
    links = [v[0] for node in workflow.values() for v in node["inputs"].values() if isinstance(v, list)]
    assert links and set(links) <= set(workflow)
    assert workflow["video"]["inputs"]["end_image"] == ["image", 0]
    assert "end_image" not in get_workflow("image.png", "prompt", (480, 720), seed=1, loop=False)["video"]["inputs"]


def test_edit_workflow_links_exist() -> None:
    workflow = editing.get_workflow("image.png", "prompt", seed=1)
    links = [v[0] for node in workflow.values() for v in node["inputs"].values() if isinstance(v, list)]
    assert links and set(links) <= set(workflow)


def make_client(history: dict, content: bytes) -> ComfyClient:
    def answer(request: httpx.Request) -> httpx.Response:
        match request.url.path:
            case "/upload/image":
                return httpx.Response(200, json={"name": "uploaded.png"})
            case "/prompt":
                assert json.loads(request.content)["prompt"]["image"]["inputs"]["image"] == "uploaded.png"
                return httpx.Response(200, json={"prompt_id": "1"})
            case "/history/1":
                return httpx.Response(200, json={"1": history})
            case _:
                return httpx.Response(200, content=content)

    client = ComfyClient("http://test")
    client.client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(answer))
    return client


HISTORY = {"outputs": {"save": {"images": [{"filename": "a", "subfolder": "portraits", "type": "output"}]}}}


def test_animate() -> None:
    image = Image.new("RGB", (692, 1024))
    assert animate(make_client(HISTORY, b"video"), image, "prompt", seed=1, loop=False) == b"video"
    with pytest.raises(GenerationError, match="out of memory"):
        history = {"outputs": {}, "status": {"messages": "out of memory"}}
        animate(make_client(history, b""), image, "prompt", seed=1, loop=False)


def test_edit_returns_the_same_size() -> None:
    generated = io.BytesIO()
    Image.new("RGB", (832, 1248), (200, 0, 0)).save(generated, "PNG")
    result = editing.edit(make_client(HISTORY, generated.getvalue()), Image.new("RGB", (692, 1024)), "red", seed=1)
    assert Image.open(io.BytesIO(result)).size == (692, 1024)
    assert editing.get_prompt("Make it red.").startswith("Make it red. Keep everything else")
