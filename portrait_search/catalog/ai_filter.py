import abc
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Image generators became widely available in the second half of 2022. Files that were last modified
# before that are trusted without the detector, because it mistakes some human paintings for AI.
GENERATORS_RELEASED = datetime(2022, 7, 1)
AI_SCORE_THRESHOLD = 0.5

# Text chunks that Stable Diffusion tools write to PNG files
GENERATOR_INFO_KEYS = {"parameters", "prompt", "workflow", "invokeai_metadata"}
# IPTC marker of fully generated media, written by DALL-E, Firefly, Imagen and others
GENERATED_MEDIA_MARKER = b"digitalsourcetype/trainedAlgorithmicMedia"


class AIDetector(abc.ABC):
    @abc.abstractmethod
    def score(self, images: list[Image.Image]) -> list[float]:
        """Returns probabilities from 0 to 1 that the images are AI-generated."""
        raise NotImplementedError()


class ClassifierAIDetector(AIDetector):
    def __init__(self, name: str, label: str = "artificial", batch_size: int = 16) -> None:
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForImageClassification.from_pretrained(name).to(self.device).eval()
        self.label_id = self.model.config.label2id[label]

    @torch.inference_mode()
    def score(self, images: list[Image.Image]) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i : i + self.batch_size], return_tensors="pt").to(self.device)
            scores.extend(self.model(**inputs).logits.softmax(-1)[:, self.label_id].tolist())
        return scores


def has_generator_metadata(path: Path) -> bool:
    with Image.open(path) as image:
        if GENERATOR_INFO_KEYS & image.info.keys():
            return True
    return GENERATED_MEDIA_MARKER in path.read_bytes()


def get_ai_scores(
    paths: list[Path], images: list[Image.Image], modified: list[float], detector: AIDetector
) -> list[float]:
    """Combines metadata, file dates and the detector into one score per image."""
    scores = [1.0 if has_generator_metadata(path) else 0.0 for path in paths]
    uncertain = [
        i for i, score in enumerate(scores) if score == 0 and datetime.fromtimestamp(modified[i]) >= GENERATORS_RELEASED
    ]
    if uncertain:
        for i, score in zip(uncertain, detector.score([images[i] for i in uncertain])):
            scores[i] = score
    return scores
