import hashlib
import io
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePath

import numpy as np
from PIL import Image
from tqdm import tqdm

from .ai_filter import AI_SCORE_THRESHOLD, AIDetector, get_ai_scores
from .colors import get_colors
from .encoder import Encoder, Vectors
from .entities import CatalogPortrait, Pack, Source
from .style import StyleClassifier
from .tagger import Annotation

PORTRAIT_FILE_NAME = "Fulllength.png"
ANNOTATIONS_FILE_NAME = "annotations.json"
# Twice as big as on the page, for screens with high pixel density
THUMBNAIL_SIZE = (512, 768)
# Full length portraits are 692 pixels wide. Some packs have an icon instead
MIN_WIDTH = 400
# Share of the height that empty bars above and below a wide picture may take
MAX_BARS = 0.4
BAR_TOLERANCE = 10
# Packs reuse the same art with a different crop, mirroring or compression
DUPLICATE_SIMILARITY = 0.97
BATCH_SIZE = 64
# A folder with more portraits is a category, not a character
MAX_VARIANTS = 20
# Names of folders like 0001, 301-2, F01, AA-WI-MS-F120 or male (12)
CODE = re.compile(r"^(\d+([-_ ]\d+)*|[A-Za-z]{0,2}\d+|[A-Z0-9]{2}(-[A-Z0-9]+){2,}|(fe)?male ?\(\d+\))$")
# Queries that have nothing in common with the catalog. Below the first value even the best portrait does not match,
# below the second one the query fits all portraits equally, like random letters do.
# Chosen for google/siglip2-base-patch16-384, check them again after changing the model
MIN_BEST_SIMILARITY = 0.05
MIN_SIMILARITY_SPREAD = 0.02


def load_annotations(folder: Path) -> dict[str, Annotation]:
    path = folder / ANNOTATIONS_FILE_NAME
    if not path.exists():
        return {}
    return {k: Annotation.model_validate(v) for k, v in json.loads(path.read_text()).items()}


def save_annotations(annotations: dict[str, Annotation], folder: Path) -> None:
    data = {k: v.model_dump() for k, v in annotations.items()}
    # The site may read the file at any moment, so replace it at once
    temporary = folder / f"{ANNOTATIONS_FILE_NAME}.new"
    temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    temporary.replace(folder / ANNOTATIONS_FILE_NAME)


class CatalogIndex:
    """
    Portrait vectors and metadata, stored as plain files in a folder.
    Originals stay in the packs, the index only remembers their folders by portrait id.
    """

    def __init__(
        self,
        encoder_name: str,
        portraits: list[CatalogPortrait],
        vectors: Vectors,
        originals: dict[str, Path],
        packs: list[Pack],
    ) -> None:
        if len(portraits) != len(vectors):
            raise ValueError(f"Got {len(portraits)} portraits, but {len(vectors)} vectors")
        self.encoder_name = encoder_name
        self.portraits = portraits
        self.vectors = vectors
        self.originals = originals
        self.packs = packs

    def get_similar(self, query: Vectors) -> list[CatalogPortrait]:
        """Returns portraits that are similar enough to the query, the closest first."""
        similarities = self.get_similarities(query)
        # Similarities are only comparable within one query: the cutoff is halfway from an average portrait to the best
        best, average = similarities.max(), similarities.mean()
        if best < MIN_BEST_SIMILARITY or best - average < MIN_SIMILARITY_SPREAD:
            return []
        cutoff = (best + average) / 2
        return [self.portraits[i] for i in np.argsort(-similarities) if similarities[i] >= cutoff]

    def get_similarities(self, query: Vectors) -> Vectors:
        return self.vectors @ query

    def save(self, folder: Path) -> None:
        np.save(folder / "vectors.npy", self.vectors)
        metadata = {"encoder": self.encoder_name, "portraits": [p.model_dump() for p in self.portraits]}
        (folder / "portraits.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        originals = {portrait_id: str(path) for portrait_id, path in self.originals.items()}
        (folder / "originals.json").write_text(json.dumps(originals, indent=2, ensure_ascii=False))
        packs = [pack.model_dump() for pack in self.packs]
        (folder / "packs.json").write_text(json.dumps(packs, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, folder: Path) -> "CatalogIndex":
        metadata = json.loads((folder / "portraits.json").read_text())
        portraits = [CatalogPortrait.model_validate(p) for p in metadata["portraits"]]
        originals = {k: Path(v) for k, v in json.loads((folder / "originals.json").read_text()).items()}
        packs_path = folder / "packs.json"
        packs = [Pack.model_validate(p) for p in json.loads(packs_path.read_text())] if packs_path.exists() else []
        index = cls(metadata["encoder"], portraits, np.load(folder / "vectors.npy"), originals, packs)
        index.annotate(load_annotations(folder))
        return index

    def annotate(self, annotations: dict[str, Annotation]) -> None:
        """Adds descriptions and tags. They are made by the worker, and stay after the index is built again."""
        for portrait in self.portraits:
            # A deleted annotation means that the portrait will be tagged again
            annotation = annotations.get(portrait.id)
            portrait.description = annotation.description if annotation else None
            portrait.is_tagged = annotation is not None and annotation.checked
            portrait.tags = (annotation.tags if annotation else {}) | {"color": portrait.tags.get("color", [])}


@dataclass
class Candidate:
    id: str
    path: Path
    name: str | None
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

    candidates, packs = _find_portraits(sources)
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
                packs[candidate.source.id].ai_generated += 1
                rejected.append({"sha1": candidate.id, "path": str(candidate.path), "ai_score": round(ai_score, 3)})
                continue
            if vectors and np.max(np.stack(vectors) @ vector) >= DUPLICATE_SIMILARITY:
                packs[candidate.source.id].duplicates += 1
                continue
            image.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
            image.save(thumbnails / f"{candidate.id}.webp", quality=90)
            portraits.append(
                CatalogPortrait(
                    id=candidate.id,
                    name=candidate.name,
                    source_id=candidate.source.id,
                    source_title=candidate.source.title,
                    source_url=candidate.source.url,
                    author=candidate.source.author,
                    game=candidate.source.game,
                    setting=candidate.source.setting,
                    style=candidate.source.style or style_classifier.classify(vector),
                    tags={"color": [color.value for color in get_colors(image)]},
                )
            )
            vectors.append(vector)
            originals[candidate.id] = candidate.path.resolve().parent
            packs[candidate.source.id].portraits += 1

    (folder / "rejected.json").write_text(json.dumps(rejected, indent=2, ensure_ascii=False))
    if not portraits:
        raise ValueError("No portraits to index in the sources")

    # Portraits removed from the sources must not stay available
    indexed = {portrait.id for portrait in portraits}
    for thumbnail in thumbnails.glob("*.webp"):
        if thumbnail.stem not in indexed:
            thumbnail.unlink()

    index = CatalogIndex(encoder.name, portraits, np.stack(vectors), originals, list(packs.values()))
    index.save(folder)
    return index


def _find_portraits(sources: list[Source]) -> tuple[list[Candidate], dict[str, Pack]]:
    excluded = {file_hash for source in sources for file_hash in source.exclude}
    not_ai = {file_hash for source in sources for file_hash in source.not_ai}
    result: dict[str, Candidate] = {}
    packs: dict[str, Pack] = {}
    for source in sources:
        if not source.path.is_dir():
            raise ValueError(f"Folder of the source {source.id} does not exist: {source.path}")
        paths = sorted(source.path.rglob(PORTRAIT_FILE_NAME))
        root = _get_root(paths, source.path) if paths else source.path
        folders = [path.parent.relative_to(root) for path in paths]
        portraits: Counter[PurePath] = Counter(parent for folder in folders for parent in (folder, *folder.parents))
        pack = packs[source.id] = Pack(**source.model_dump(include=set(Pack.model_fields)), files=len(paths))
        for path, folder in zip(paths, folders):
            content = path.read_bytes()
            file_hash = hashlib.sha1(content).hexdigest()
            modified = path.stat().st_mtime
            if file_hash in excluded:
                pack.excluded += 1
                continue
            with Image.open(io.BytesIO(content)) as image:
                if image.width < MIN_WIDTH or _get_bars(image) > MAX_BARS:
                    pack.low_resolution += 1
                    continue
            if file_hash in result:
                # The oldest copy tells when the image was made
                result[file_hash].modified = min(result[file_hash].modified, modified)
                pack.duplicates += 1
                continue
            name = _get_name(folder, portraits)
            checked_by_human = file_hash in not_ai
            result[file_hash] = Candidate(file_hash, path, name, source, modified, checked_by_human)
    return list(result.values()), packs


def _get_bars(image: Image.Image) -> float:
    """Returns which share of the height the bars take, 0 if there is no bar above or below the picture."""
    pixels = np.asarray(image.convert("RGB").resize((64, 128)), dtype=np.int16)
    bars = []
    for rows in (pixels, pixels[::-1]):
        is_empty = (np.abs(rows - rows[0, 0]) < BAR_TOLERANCE).all(axis=(1, 2))
        bars.append(int(np.argmin(is_empty)) / len(rows))
    return sum(bars) if min(bars) > MAX_BARS / 4 else 0


def _get_name(folder: PurePath, portraits: Counter[PurePath]) -> str | None:
    """
    Top folder is usually a character name, and folders inside are variants. But folders with many portraits are
    categories, and numbers and short codes are not names.
    """
    if not folder.parts or CODE.match(folder.name):
        return None
    level = 1
    while level < len(folder.parts) and portraits[PurePath(*folder.parts[:level])] > MAX_VARIANTS:
        level += 1
    # Mods with portraits of non-player characters need this prefix
    name = folder.parts[level - 1].removeprefix("CustomNpcPortraits - ")
    name = re.sub(r"\s*\d+$", "", name)
    return name or None


def _get_root(paths: list[Path], source: Path) -> Path:
    """Returns the folder that has all the portraits, archives often have one or several folders around them."""
    root = Path(os.path.commonpath([path.parent.parent for path in paths]))
    return root if root.is_relative_to(source) else source
