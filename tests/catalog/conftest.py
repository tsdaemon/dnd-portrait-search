from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from portrait_search.catalog.ai_filter import AIDetector
from portrait_search.catalog.encoder import Encoder, Vectors
from portrait_search.catalog.style import StyleClassifier


class ColorEncoder(Encoder):
    """Encodes images by their color, and texts by the color they name."""

    name = "color"
    COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        return self._normalize([image.getpixel((0, 0)) for image in images])

    def encode_texts(self, texts: list[str]) -> Vectors:
        return self._normalize([self.COLORS[text] for text in texts])

    def _normalize(self, colors: list[tuple[int, int, int]]) -> Vectors:
        vectors = np.array(colors, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class BlueIsAIDetector(AIDetector):
    def score(self, images: list[Image.Image]) -> list[float]:
        return [1.0 if image.getpixel((0, 0)) == (0, 0, 255) else 0.0 for image in images]


@pytest.fixture
def encoder() -> Encoder:
    return ColorEncoder()


@pytest.fixture
def detector() -> AIDetector:
    return BlueIsAIDetector()


@pytest.fixture
def styles(encoder: Encoder) -> StyleClassifier:
    return StyleClassifier(encoder, anime_prompts=["green"], painted_prompts=["red"])


@pytest.fixture
def make_portrait() -> Callable[[Path, tuple[int, int, int]], Path]:
    def make(folder: Path, color: tuple[int, int, int]) -> Path:
        folder.mkdir(parents=True)
        path = folder / "Fulllength.png"
        Image.new("RGB", (692, 1024), color).save(path)
        return path

    return make
