import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .ai_filter import AI_SCORE_THRESHOLD, AIDetector, get_ai_scores
from .encoder import Encoder, Vectors
from .entities import CatalogPortrait, Setting, Source, Style
from .style import StyleClassifier

PORTRAIT_FILE_NAME = "Fulllength.png"
THUMBNAIL_SIZE = (256, 384)
# Packs reuse the same art with a different crop, mirroring or compression
DUPLICATE_SIMILARITY = 0.97
BATCH_SIZE = 64
# Queries that have nothing in common with the catalog. Below the first value even the best portrait does not match,
# below the second one the query fits all portraits equally, like random letters do.
# Chosen for google/siglip2-base-patch16-384, check them again after changing the model
MIN_BEST_SIMILARITY = 0.05
MIN_SIMILARITY_SPREAD = 0.02


class CatalogIndex:
    """
    Portrait vectors and metadata, stored as plain files in a folder.
    Originals stay in the packs, the index only remembers their folders by portrait id.
    """

    def __init__(
        self, encoder_name: str, portraits: list[CatalogPortrait], vectors: Vectors, originals: dict[str, Path]
    ) -> None:
        if len(portraits) != len(vectors):
            raise ValueError(f"Got {len(portraits)} portraits, but {len(vectors)} vectors")
        self.encoder_name = encoder_name
        self.portraits = portraits
        self.vectors = vectors
        self.originals = originals

    def search(
        self,
        query: Vectors,
        setting: Setting | None = None,
        style: Style | None = None,
        game: str | None = None,
    ) -> list[CatalogPortrait]:
        """Returns portraits that match the query, the closest first. Filters only narrow the results."""
        similarities = self.vectors @ query
        # Similarities are only comparable within one query: the cutoff is halfway from an average portrait to the best
        best, average = similarities.max(), similarities.mean()
        if best < MIN_BEST_SIMILARITY or best - average < MIN_SIMILARITY_SPREAD:
            return []
        cutoff = (best + average) / 2
        result = []
        for i in np.argsort(-similarities):
            if similarities[i] < cutoff:
                break
            portrait = self.portraits[i]
            if setting and portrait.setting != setting:
                continue
            if style and portrait.style != style:
                continue
            if game and portrait.game != game:
                continue
            result.append(portrait)
        return result

    def save(self, folder: Path) -> None:
        np.save(folder / "vectors.npy", self.vectors)
        metadata = {"encoder": self.encoder_name, "portraits": [p.model_dump() for p in self.portraits]}
        (folder / "portraits.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        originals = {portrait_id: str(path) for portrait_id, path in self.originals.items()}
        (folder / "originals.json").write_text(json.dumps(originals, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, folder: Path) -> "CatalogIndex":
        metadata = json.loads((folder / "portraits.json").read_text())
        portraits = [CatalogPortrait.model_validate(p) for p in metadata["portraits"]]
        originals = {k: Path(v) for k, v in json.loads((folder / "originals.json").read_text()).items()}
        return cls(metadata["encoder"], portraits, np.load(folder / "vectors.npy"), originals)


@dataclass
class Candidate:
    id: str
    path: Path
    source: Source
    modified: float
    checked_by_human: bool


def build_index(
    sources: list[Source], encoder: Encoder, detector: AIDetector, style_classifier: StyleClassifier, folder: Path
) -> CatalogIndex:
    """
    Index portraits from all sources, except for AI-generated ones. Those are listed in rejected.json for a review.
    For duplicates, the source that is listed first gets the credit.
    """
    thumbnails = folder / "thumbnails"
    thumbnails.mkdir(parents=True, exist_ok=True)

    candidates = _find_portraits(sources)
    portraits: list[CatalogPortrait] = []
    vectors: list[Vectors] = []
    originals: dict[str, Path] = {}
    rejected: list[dict[str, str | float]] = []
    for start in tqdm(range(0, len(candidates), BATCH_SIZE), desc="Indexing portraits"):
        batch = candidates[start : start + BATCH_SIZE]
        images = [Image.open(candidate.path).convert("RGB") for candidate in batch]
        ai_scores = get_ai_scores([c.path for c in batch], images, [c.modified for c in batch], detector)
        for candidate, image, vector, ai_score in zip(batch, images, encoder.encode_images(images), ai_scores):
            if ai_score >= AI_SCORE_THRESHOLD and not candidate.checked_by_human:
                rejected.append({"sha1": candidate.id, "path": str(candidate.path), "ai_score": round(ai_score, 3)})
                continue
            if vectors and np.max(np.stack(vectors) @ vector) >= DUPLICATE_SIMILARITY:
                continue
            image.thumbnail(THUMBNAIL_SIZE)
            image.save(thumbnails / f"{candidate.id}.webp", quality=80)
            portraits.append(
                CatalogPortrait(
                    id=candidate.id,
                    name=_get_name(candidate.path.relative_to(candidate.source.path)),
                    source_title=candidate.source.title,
                    source_url=candidate.source.url,
                    author=candidate.source.author,
                    game=candidate.source.game,
                    setting=candidate.source.setting,
                    style=candidate.source.style or style_classifier.classify(vector),
                )
            )
            vectors.append(vector)
            originals[candidate.id] = candidate.path.resolve().parent

    (folder / "rejected.json").write_text(json.dumps(rejected, indent=2, ensure_ascii=False))
    if not portraits:
        raise ValueError("No portraits to index in the sources")

    # Portraits removed from the sources must not stay available
    indexed = {portrait.id for portrait in portraits}
    for thumbnail in thumbnails.glob("*.webp"):
        if thumbnail.stem not in indexed:
            thumbnail.unlink()

    index = CatalogIndex(encoder.name, portraits, np.stack(vectors), originals)
    index.save(folder)
    return index


def _find_portraits(sources: list[Source]) -> list[Candidate]:
    excluded = {file_hash for source in sources for file_hash in source.exclude}
    not_ai = {file_hash for source in sources for file_hash in source.not_ai}
    result: dict[str, Candidate] = {}
    for source in sources:
        if not source.path.is_dir():
            raise ValueError(f"Folder of the source {source.id} does not exist: {source.path}")
        for path in sorted(source.path.rglob(PORTRAIT_FILE_NAME)):
            file_hash = hashlib.sha1(path.read_bytes()).hexdigest()
            modified = path.stat().st_mtime
            if file_hash in excluded:
                continue
            if file_hash in result:
                # The oldest copy tells when the image was made
                result[file_hash].modified = min(result[file_hash].modified, modified)
                continue
            result[file_hash] = Candidate(file_hash, path, source, modified, checked_by_human=file_hash in not_ai)
    return list(result.values())


def _get_name(path: Path) -> str | None:
    """Top folder is usually a character name, but some packs only have numbers."""
    name = path.parts[0]
    return name if len(path.parts) > 1 and not name.isdigit() else None
