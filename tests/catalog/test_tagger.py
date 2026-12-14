import json
from typing import Any

import httpx
from PIL import Image

from portrait_search.catalog.colors import get_colors
from portrait_search.catalog.tagger import Annotation, Tagger, load_tag_groups


def test_annotate() -> None:
    requests: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 2:
            checks = {tag: {"really": "", "correct": tag != "whip"} for tag in ("sword", "whip")}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(checks)}}]})
        tags = {name: [] if group.multiple else list(group.tags)[0] for name, group in tagger.groups.items()}
        content = json.dumps(
            {"description": "An archer", **tags, "role": ["archer", "archer"], "weapon": ["sword", "whip"]}
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    tagger = Tagger("http://test")
    tagger.client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(answer))
    annotation = tagger.annotate(Image.new("RGB", (692, 1024)))

    assert annotation.description == "An archer"
    assert annotation.tags["role"] == ["archer"]
    assert annotation.tags["gender"] == ["female"]
    # THEN tags that the model did not confirm are removed
    assert annotation.tags["weapon"] == ["sword"] and annotation.checked
    assert len(requests) == 2
    # THEN the model sees the choices, and is not asked about colors
    prompt = requests[0]["messages"][0]["content"][1]["text"]
    assert "space marine" in prompt and "teal" not in prompt
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"])[0] == "description"
    assert Annotation.model_validate(annotation.model_dump()) == annotation


def test_tag_names_are_unique_between_groups() -> None:
    tags = [tag for group in load_tag_groups().values() for tag in group.tags]
    assert len(tags) == len(set(tags))


def test_get_colors() -> None:
    portrait = Image.new("RGB", (200, 300), (12, 12, 14))
    assert get_colors(portrait) == ["black"]
    # A red cloak is noticed on a dark portrait, and goes first
    portrait.paste((170, 20, 25), (70, 80, 130, 260))
    assert get_colors(portrait) == ["red", "black"]
    assert get_colors(Image.new("RGB", (200, 300), (110, 70, 40))) == ["brown"]
