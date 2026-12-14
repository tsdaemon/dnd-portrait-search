import json

import httpx
import pytest
from PIL import Image

from portrait_search.animation.comfy import AnimationError, ComfyAnimator, get_prompt, get_size, get_workflow
from portrait_search.catalog.entities import CatalogPortrait, Setting, Style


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


def make_animator(history: dict) -> ComfyAnimator:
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
                return httpx.Response(200, content=b"video " + request.url.params["filename"].encode())

    animator = ComfyAnimator("http://test")
    animator.client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(answer))
    return animator


def test_animate() -> None:
    file = {"filename": "a.mp4", "subfolder": "portraits", "type": "output"}
    image = Image.new("RGB", (692, 1024))
    assert make_animator({"outputs": {"save": {"images": [file]}}}).animate(image, "prompt") == b"video a.mp4"
    with pytest.raises(AnimationError, match="out of memory"):
        make_animator({"outputs": {}, "status": {"messages": "out of memory"}}).animate(image, "prompt")
