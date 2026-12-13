import abc

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from transformers import AutoTokenizer, SiglipImageProcessor, SiglipModel

Vectors = NDArray[np.float32]


class Encoder(abc.ABC):
    """Maps images and texts into the same vector space. Vectors are normalized."""

    name: str

    @abc.abstractmethod
    def encode_images(self, images: list[Image.Image]) -> Vectors:
        raise NotImplementedError()

    @abc.abstractmethod
    def encode_texts(self, texts: list[str]) -> Vectors:
        raise NotImplementedError()


class SiglipEncoder(Encoder):
    # SigLIP is trained on lowercased texts padded to this length, other padding degrades the results
    TEXT_LENGTH = 64

    def __init__(self, name: str, batch_size: int = 16) -> None:
        self.name = name
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.image_processor = SiglipImageProcessor.from_pretrained(name)
        self.model = SiglipModel.from_pretrained(name, torch_dtype=self.dtype).to(self.device).eval()

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> Vectors:
        batches = []
        for i in range(0, len(images), self.batch_size):
            pixels = self.image_processor(images=images[i : i + self.batch_size], return_tensors="pt")["pixel_values"]
            batches.append(self.model.get_image_features(pixel_values=pixels.to(self.device, self.dtype)))
        return self._normalize(torch.cat(batches))

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> Vectors:
        tokens = self.tokenizer(
            [text.lower() for text in texts],
            padding="max_length",
            max_length=self.TEXT_LENGTH,
            truncation=True,
            return_tensors="pt",
        )["input_ids"]
        return self._normalize(self.model.get_text_features(input_ids=tokens.to(self.device)))

    @staticmethod
    def _normalize(vectors: torch.Tensor) -> Vectors:
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()
