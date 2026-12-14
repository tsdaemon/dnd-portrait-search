import io
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx
from PIL import Image

# Nodes by name, links between them are pairs of a name and a number of an output
Workflow = dict[str, dict[str, Any]]


class GenerationError(Exception):
    pass


def node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


class ComfyClient:
    def __init__(self, url: str, timeout: float = 1800) -> None:
        self.client = httpx.Client(base_url=url, timeout=60)
        self.timeout = timeout

    def run(self, image: Image.Image, get_workflow: Callable[[str], Workflow]) -> bytes:
        """Uploads the image, runs the workflow that is made for its name, and returns the file that was saved."""
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        files = {"image": (f"portrait-{uuid.uuid4().hex}.png", buffer.getvalue(), "image/png")}
        name = self._check(self.client.post("/upload/image", files=files))["name"]

        prompt_id = self._check(self.client.post("/prompt", json={"prompt": get_workflow(name)}))["prompt_id"]
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            history = self._check(self.client.get(f"/history/{prompt_id}")).get(prompt_id)
            if history:
                return self._download(history)
            time.sleep(0.5)
        raise GenerationError(f"The result was not ready in {self.timeout} seconds")

    def _download(self, history: dict[str, Any]) -> bytes:
        for output in history["outputs"].values():
            for file in [*output.get("images", []), *output.get("video", []), *output.get("videos", [])]:
                params = {"filename": file["filename"], "subfolder": file["subfolder"], "type": file["type"]}
                response = self.client.get("/view", params=params)
                response.raise_for_status()
                return response.content
        raise GenerationError(f"ComfyUI did not make anything: {history.get('status')}")

    @staticmethod
    def _check(response: httpx.Response) -> dict[str, Any]:
        if response.is_error:
            raise GenerationError(f"ComfyUI answered {response.status_code}: {response.text[:1000]}")
        return response.json()
