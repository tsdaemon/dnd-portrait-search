import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path, PurePath

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from portrait_search.catalog.ai_filter import AIDetector
from portrait_search.catalog.encoder import Encoder
from portrait_search.catalog.entities import CatalogPortrait, Setting, Source, Style
from portrait_search.catalog.index import THUMBNAIL_SIZE, CatalogIndex, _get_name, build_index, save_annotations
from portrait_search.catalog.style import StyleClassifier
from portrait_search.catalog.tagger import Annotation

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)
MakePortrait = Callable[[Path, tuple[int, int, int]], Path]


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


@pytest.fixture
def fantasy(tmp_path: Path) -> Source:
    path = tmp_path / "fantasy"
    path.mkdir()
    return Source(id="fantasy", title="Fantasy pack", game="Kingmaker", setting=Setting.FANTASY, path=path)


@pytest.fixture
def scifi(tmp_path: Path) -> Source:
    path = tmp_path / "scifi"
    path.mkdir()
    return Source(id="scifi", title="Sci-fi pack", game="Rogue Trader", setting=Setting.SCIFI, path=path)


def test_build_load_and_search(
    tmp_path: Path,
    fantasy: Source,
    scifi: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    # GIVEN a red and a green portrait in different settings
    make_portrait(fantasy.path / "Amiri", RED)
    make_portrait(scifi.path / scifi.path.name / "0001", GREEN)
    # WHEN the index is built and loaded again
    build_index([fantasy, scifi], encoder, detector, styles, tmp_path / "index")
    index = CatalogIndex.load(tmp_path / "index")
    red, green = encoder.encode_texts(["red", "green"])
    # THEN numeric folders are not used as names
    assert [p.name for p in index.portraits] == ["Amiri", None]
    # THEN only the portrait of the right color is found
    assert [p.source_title for p in index.get_similar(red)] == ["Fantasy pack"]
    assert [p.source_title for p in index.get_similar(green)] == ["Sci-fi pack"]
    # THEN colors are known without a vision model
    assert [p.tags for p in index.portraits] == [{"color": ["red"]}, {"color": ["green"]}]


@pytest.mark.parametrize(
    "similarities, expected",
    [
        ([0.10, 0.16, 0.04, 0.15, 0.05], ["1", "3"]),  # the cutoff is 0.13
        ([0.01, -0.02, -0.06, -0.07, -0.08], []),  # nothing matches
        ([0.078, 0.077, 0.076, 0.075, 0.074], []),  # everything matches equally
    ],
)
def test_search_cutoff(similarities: list[float], expected: list[str]) -> None:
    portraits = [
        CatalogPortrait(
            id=str(i),
            name=None,
            source_id="",
            source_title="",
            source_url=None,
            author=None,
            game="",
            setting=Setting.FANTASY,
            style=Style.PAINTED,
        )
        for i in range(len(similarities))
    ]
    index = CatalogIndex("", portraits, np.array(similarities, dtype=np.float32)[:, None], originals={}, packs=[])
    assert [p.id for p in index.get_similar(np.ones(1, dtype=np.float32))] == expected


def test_style_is_guessed_unless_source_sets_it(
    tmp_path: Path,
    fantasy: Source,
    scifi: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    make_portrait(fantasy.path / "Painted", RED)
    make_portrait(fantasy.path / "Anime", GREEN)
    make_portrait(scifi.path / "From anime pack", (255, 255, 0))
    scifi.style = Style.ANIME
    index = build_index([fantasy, scifi], encoder, detector, styles, tmp_path / "index")
    assert {p.name: p.style for p in index.portraits} == {
        "Painted": Style.PAINTED,
        "Anime": Style.ANIME,
        "From anime pack": Style.ANIME,
    }


def test_only_small_thumbnails_are_stored(
    tmp_path: Path,
    fantasy: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    red = make_portrait(fantasy.path / "Amiri", RED)
    build_index([fantasy], encoder, detector, styles, tmp_path / "index")

    images = list((tmp_path / "index").rglob("*.webp")) + list((tmp_path / "index").rglob("*.png"))
    assert [image.stem for image in images] == [sha1(red)]
    width, height = Image.open(images[0]).size
    assert width <= THUMBNAIL_SIZE[0] and height <= THUMBNAIL_SIZE[1]
    assert str(tmp_path) not in (tmp_path / "index/portraits.json").read_text()
    assert CatalogIndex.load(tmp_path / "index").originals == {sha1(red): red.parent}


def test_duplicates_are_credited_to_the_first_source(
    tmp_path: Path,
    fantasy: Source,
    scifi: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    make_portrait(fantasy.path / "Amiri", RED)
    make_portrait(scifi.path / "same file", RED)
    make_portrait(scifi.path / "almost the same", (250, 5, 5))
    index = build_index([fantasy, scifi], encoder, detector, styles, tmp_path / "index")
    assert [p.source_title for p in index.portraits] == ["Fantasy pack"]


def test_excluded_portrait_is_removed_with_its_thumbnail(
    tmp_path: Path,
    fantasy: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    red = make_portrait(fantasy.path / "Amiri", RED)
    green = make_portrait(fantasy.path / "Harrim", GREEN)
    build_index([fantasy], encoder, detector, styles, tmp_path / "index")
    # WHEN an author asked to remove a portrait, and the index is built again
    fantasy.exclude = {sha1(red)}
    index = build_index([fantasy], encoder, detector, styles, tmp_path / "index")
    assert [p.id for p in index.portraits] == [sha1(green)]
    assert [t.stem for t in (tmp_path / "index/thumbnails").iterdir()] == [sha1(green)]


def test_ai_generated_portraits_are_rejected(
    tmp_path: Path,
    fantasy: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    make_portrait(fantasy.path / "Amiri", RED)
    blue = make_portrait(fantasy.path / "Generated", BLUE)
    # GIVEN a portrait that the detector misses, but Stable Diffusion left its prompt there
    with_prompt = make_portrait(fantasy.path / "Prompted", GREEN)
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "masterpiece, best quality")
    Image.open(with_prompt).save(with_prompt, pnginfo=info)

    index = build_index([fantasy], encoder, detector, styles, tmp_path / "index")
    assert [p.name for p in index.portraits] == ["Amiri"]
    rejected = json.loads((tmp_path / "index/rejected.json").read_text())
    assert {r["sha1"] for r in rejected} == {sha1(blue), sha1(with_prompt)}


def test_detector_mistakes_are_avoided(
    tmp_path: Path,
    fantasy: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    blue = make_portrait(fantasy.path / "Painting", BLUE)
    make_portrait(fantasy.path / "Amiri", RED)
    # A portrait can be approved by hand
    approved = fantasy.model_copy(update={"not_ai": {sha1(blue)}})
    assert len(build_index([approved], encoder, detector, styles, tmp_path / "index").portraits) == 2
    # Portraits older than image generators are trusted
    old = datetime(2019, 5, 5).timestamp()
    os.utime(blue, (old, old))
    assert len(build_index([fantasy], encoder, detector, styles, tmp_path / "index").portraits) == 2


def test_annotations_stay_after_the_index_is_built_again(
    tmp_path: Path,
    fantasy: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    red = make_portrait(fantasy.path / "Amiri", RED)
    build_index([fantasy], encoder, detector, styles, tmp_path / "index")
    annotation = Annotation(description="A barbarian", tags={"role": ["barbarian"]})
    save_annotations({sha1(red): annotation}, tmp_path / "index")
    build_index([fantasy], encoder, detector, styles, tmp_path / "index")
    portrait = CatalogIndex.load(tmp_path / "index").portraits[0]
    assert portrait.description == "A barbarian"
    assert portrait.tags == {"role": ["barbarian"], "color": ["red"]}


@pytest.mark.parametrize(
    "folder, expected",
    [
        ("Amiri", "Amiri"),
        ("Svetlana Leveton/Alt 02", "Svetlana Leveton"),
        ("0001", None),
        ("F01", None),
        ("male/male (338)", None),
        ("Humans/0080", None),
        ("Aasimar/Wings/AA-WI-MS-F120", None),
        ("", None),
        ("People (DnD&PF)/Drizzt Do'Urden1", "Drizzt Do'Urden"),
    ],
)
def test_get_name(folder: str, expected: str | None) -> None:
    portraits = Counter({PurePath("People (DnD&PF)"): 100, PurePath("Svetlana Leveton"): 3})
    assert _get_name(PurePath(folder), portraits) == expected


def test_icons_instead_of_portraits_are_skipped(
    tmp_path: Path,
    fantasy: Source,
    encoder: Encoder,
    detector: AIDetector,
    styles: StyleClassifier,
    make_portrait: MakePortrait,
) -> None:
    make_portrait(fantasy.path / "Amiri", RED)
    icon = make_portrait(fantasy.path / "Kobold", GREEN)
    Image.new("RGB", (92, 120), GREEN).save(icon)
    # A wide picture with grey bars above and below it
    wide = Image.new("RGB", (692, 1024), (92, 90, 88))
    wide.paste(GREEN, (0, 267, 692, 740))
    wide.save(make_portrait(fantasy.path / "Wide", GREEN))
    index = build_index([fantasy], encoder, detector, styles, tmp_path / "index")
    assert [p.name for p in index.portraits] == ["Amiri"]
    assert (index.packs[0].files, index.packs[0].portraits, index.packs[0].low_resolution) == (3, 1, 2)
