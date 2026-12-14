import base64
import io
import json
from functools import cache
from pathlib import Path
from typing import Any

import httpx
import yaml
from PIL import Image
from pydantic import BaseModel

PROMPT = """This is a portrait of a character for a role-playing game. First look carefully and write a description in
two or three sentences: the face, hair and ears, what each hand holds, clothes, anything unusual, and the background.
Then choose tags that agree with your description. Do not choose a tag if you are not sure that it is in the picture:
an empty list is better than a wrong tag, and most lists have one tag or none.

"""
CHECK_PROMPT = """A list of things was guessed for this picture, and many guesses are wrong. For every guess, first
write what is really there in a few words (for example: a tail, a belt, a chain, a ribbon, nothing), then if the guess
is correct:
"""
MAX_IMAGE_SIZE = (768, 1024)


class Annotation(BaseModel):
    description: str
    # Tags by group
    tags: dict[str, list[str]]
    # Tags that the model was not sure about were removed
    checked: bool = False


class TagGroup(BaseModel):
    # Asked from the vision model. Tags of groups without a question come from elsewhere
    question: str | None = None
    multiple: bool
    # The model has to look again if these tags are right
    check: bool = False
    # Tags and beginnings of words that mean them in a query
    tags: dict[str, list[str]]


@cache
def load_tag_groups() -> dict[str, TagGroup]:
    groups = yaml.safe_load((Path(__file__).parent / "tags.yaml").read_text())
    return {name: TagGroup.model_validate(group) for name, group in groups.items()}


def get_schema(groups: dict[str, TagGroup]) -> dict[str, Any]:
    # The model writes the description first, tags are much more accurate after it
    properties: dict[str, Any] = {"description": {"type": "string", "maxLength": 700}}
    for name, group in groups.items():
        choice = {"type": "string", "enum": list(group.tags)}
        properties[name] = {"type": "array", "items": choice, "maxItems": 4} if group.multiple else choice
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class Tagger:
    """Asks a vision model behind an OpenAI-compatible API, like llama-server, to choose tags for a portrait."""

    def __init__(self, url: str, groups: dict[str, TagGroup] | None = None) -> None:
        self.client = httpx.Client(base_url=url, timeout=300)
        groups = groups or load_tag_groups()
        self.groups = {name: group for name, group in groups.items() if group.question}

    def annotate(self, image: Image.Image) -> Annotation:
        # The server only uses the schema to restrict the answer, the model has to see the choices in the prompt
        questions = "\n".join(
            f"- {name}: {group.question}. Choose from: {', '.join(group.tags)}" for name, group in self.groups.items()
        )
        answer = self._ask(image, PROMPT + questions, get_schema(self.groups))
        tags = {
            name: list(dict.fromkeys(answer[name])) if group.multiple else [answer[name]]
            for name, group in self.groups.items()
        }
        return self.check(image, Annotation(description=answer["description"], tags=tags))

    def check(self, image: Image.Image, annotation: Annotation) -> Annotation:
        """
        Removes tags that the model does not confirm. At first it sees whips in tails and ribbons, but not when
        it has to name the thing.
        """
        guesses = [tag for name, group in self.groups.items() if group.check for tag in annotation.tags.get(name, [])]
        if not guesses:
            return annotation.model_copy(update={"checked": True})
        guess = {
            "type": "object",
            "properties": {"really": {"type": "string", "maxLength": 60}, "correct": {"type": "boolean"}},
            "required": ["really", "correct"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {tag: guess for tag in guesses},
            "required": guesses,
            "additionalProperties": False,
        }
        answer = self._ask(image, CHECK_PROMPT + "\n".join(f"- {tag}" for tag in guesses), schema)
        wrong = {tag for tag in guesses if not answer[tag]["correct"]}
        tags = {name: [tag for tag in tags if tag not in wrong] for name, tags in annotation.tags.items()}
        return Annotation(description=annotation.description, tags=tags, checked=True)

    def _ask(self, image: Image.Image, text: str, schema: dict[str, Any]) -> dict[str, Any]:
        image = image.copy()
        image.thumbnail(MAX_IMAGE_SIZE)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        data = base64.b64encode(buffer.getvalue()).decode()
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                            {"type": "text", "text": text},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": 900,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
            },
        )
        response.raise_for_status()
        return json.loads(response.json()["choices"][0]["message"]["content"])
