import numpy as np
import pytest

from portrait_search.catalog.encoder import Encoder, Vectors
from portrait_search.catalog.entities import CatalogPortrait, Setting, Style
from portrait_search.catalog.index import CatalogIndex
from portrait_search.catalog.search import CatalogSearch, Filters
from portrait_search.catalog.tagger import load_tag_groups

ALL_TAGS = {name: list(group.tags) for name, group in load_tag_groups().items()}


class RecordingEncoder(Encoder):
    name = "recording"

    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode_images(self, images: list) -> Vectors:
        raise NotImplementedError()

    def encode_texts(self, texts: list[str]) -> Vectors:
        self.texts.extend(texts)
        return np.array([[1, 0]] * len(texts), dtype=np.float32)


def portrait(id: str, tags: dict[str, list[str]], setting: Setting = Setting.FANTASY) -> CatalogPortrait:
    return CatalogPortrait(
        id=id,
        name=None,
        source_id="",
        source_title="",
        source_url=None,
        author=None,
        game="",
        setting=setting,
        style=Style.PAINTED,
        tags=tags,
    )


def make_search(portraits: list[CatalogPortrait], similarities: list[float]) -> tuple[CatalogSearch, RecordingEncoder]:
    vectors = np.array([[s, 0] for s in similarities], dtype=np.float32)
    encoder = RecordingEncoder()
    return CatalogSearch(CatalogIndex("", portraits, vectors, {}, []), encoder), encoder


@pytest.mark.parametrize(
    "text, expected",
    [
        ("red-haired woman archer", {"red hair", "female", "archer"}),
        ("рудоволоса лучниця", {"red hair", "female", "archer"}),
        ("Гном-злодій", {"gnome", "rogue"}),
        ("гном злодій із кинджалами", {"gnome", "rogue", "dagger"}),
        ("elf with two swords", {"elf", "two swords"}),
        ("воїн з двома мечами", {"warrior", "two swords"}),
        ("чоловік з мечем і щитом", {"male", "sword", "shield"}),
        ("knight in a red cloak", {"knight", "red", "cloak"}),
        ("космодесантник", {"space marine"}),
        ("стара відьма", {"old", "female", "mage"}),
        ("некромант зі скелетами", {"necromancer", "undead"}),
        ("old man with a beard", {"old", "male", "beard"}),
        # Short beginnings do not match other words
        ("many orchards, furious mantle", set()),
        ("лисиця", set()),
        ("полковник", set()),
    ],
)
def test_parse(text: str, expected: set[str]) -> None:
    search, _ = make_search([portrait("all", ALL_TAGS)], [1])
    assert set(search.parse(text)) == expected


def test_exact_matches_are_first_then_similar() -> None:
    archer, elf = {"role": ["archer"]}, {"race": ["elf"]}
    search, _ = make_search(
        [
            portrait("archer", archer),
            portrait("elf archer", archer | elf),
            portrait("better elf archer", archer | elf),
            portrait("looks like it", {}),
            portrait("dwarf", {"race": ["dwarf"]}),
        ],
        similarities=[0.10, 0.01, 0.05, 0.20, 0.0],
    )
    result = search.search("elf archer", Filters())
    assert result.query_tags == ["elf", "archer"]
    # THEN portraits with both tags are found even if the image model disagrees
    assert [p.id for p in result.exact] == ["better elf archer", "elf archer"]
    assert [p.id for p in result.similar] == ["looks like it"]
    assert result.facets == {"race": {"elf": 2}, "role": {"archer": 2}}


def test_filters_narrow_everything() -> None:
    search, _ = make_search(
        [
            portrait("fantasy", {"role": ["mage"], "color": ["red"]}),
            portrait("scifi", {"role": ["mage"], "color": ["red", "blue"]}, Setting.SCIFI),
        ],
        similarities=[0.2, 0.2],
    )
    assert len(search.search("mage", Filters()).exact) == 2
    assert [p.id for p in search.search("mage", Filters(setting=Setting.SCIFI)).exact] == ["scifi"]
    assert [p.id for p in search.search("mage", Filters(tags={"red", "blue"})).exact] == ["scifi"]
    # THEN without a text all the portraits that match filters are found
    assert [p.id for p in search.search("", Filters(tags={"red"})).exact] == ["fantasy", "scifi"]


def test_image_model_gets_english_tags_for_other_languages() -> None:
    search, encoder = make_search([portrait("", ALL_TAGS)], [1])
    search.search("ельф", Filters())
    search.search("pretty elf", Filters())
    search.search("щось незрозуміле", Filters())
    assert encoder.texts == ["elf", "pretty elf", "щось незрозуміле"]


def test_tags_that_the_catalog_does_not_have() -> None:
    search, encoder = make_search([portrait("rogue", {"role": ["rogue"]})], [1])
    result = search.search("гном-злодій", Filters())
    assert (result.query_tags, result.missing_tags) == (["rogue"], ["gnome"])
    assert [p.id for p in result.exact] == ["rogue"]
    assert encoder.texts == ["gnome, rogue"]


def test_random_order() -> None:
    search, _ = make_search([portrait(str(i), {"color": ["red"]}) for i in range(20)], [0] * 20)
    ids = [[p.id for p in search.search("", Filters(), seed).exact] for seed in (1, 1, 2, None)]
    assert ids[0] == ids[1] != ids[2]
    assert sorted(ids[0]) == sorted(ids[2]) == sorted(ids[3]) and ids[3] == [str(i) for i in range(20)]
