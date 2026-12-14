import random
import re
from collections import Counter

from pydantic import BaseModel

from .encoder import Encoder
from .entities import CatalogPortrait, Setting, Style
from .index import CatalogIndex
from .tagger import TagGroup, load_tag_groups

# Longer endings usually belong to other words: "pol" in "pole", but not in "policeman"
MAX_ENDING = 4


class Filters(BaseModel):
    setting: Setting | None = None
    style: Style | None = None
    game: str | None = None
    pack: str | None = None
    tags: set[str] = set()

    def match(self, portrait: CatalogPortrait) -> bool:
        return (
            (self.setting is None or portrait.setting == self.setting)
            and (self.style is None or portrait.style == self.style)
            and (not self.game or portrait.game == self.game)
            and (not self.pack or portrait.source_id == self.pack)
            and self.tags <= portrait.all_tags
        )


class SearchResult(BaseModel):
    # Tags that were recognized in the text of the query
    query_tags: list[str]
    # Recognized tags that no portrait in the catalog has, they are ignored
    missing_tags: list[str]
    # Portraits with all of these tags, or all the portraits if there is no text
    exact: list[CatalogPortrait]
    # Portraits without some of the tags that still look similar
    similar: list[CatalogPortrait]
    # Number of found portraits by tag, by group
    facets: dict[str, dict[str, int]]


class CatalogSearch:
    def __init__(self, index: CatalogIndex, encoder: Encoder, groups: dict[str, TagGroup] | None = None) -> None:
        self.index = index
        self.encoder = encoder
        self.groups = groups or load_tag_groups()
        self.refresh()
        self.words: dict[tuple[str, ...], list[str]] = {}
        for group in self.groups.values():
            for tag, phrases in group.tags.items():
                for phrase in phrases:
                    self.words.setdefault(tuple(_get_words(phrase)), []).append(tag)

    def refresh(self) -> None:
        """Call it after portraits get new tags."""
        self.known_tags = {tag for portrait in self.index.portraits for tag in portrait.all_tags}

    def search(self, text: str, filters: Filters, seed: int | None = None) -> SearchResult:
        """Without a text, returns all the portraits that match the filters. A seed puts them in a random order."""
        text = text.strip()
        portraits = [portrait for portrait in self.index.portraits if filters.match(portrait)]
        if not text:
            if seed is not None:
                random.Random(seed).shuffle(portraits)
            return self._result([], [], portraits, [])

        recognized = self.parse(text)
        tags = [tag for tag in recognized if tag in self.known_tags]
        missing = [tag for tag in recognized if tag not in self.known_tags]
        # The image model is better at English, and tags are in English
        english = text if text.isascii() or not recognized else ", ".join(recognized)
        query = self.encoder.encode_texts([english])[0]
        similarities = dict(zip((p.id for p in self.index.portraits), self.index.get_similarities(query)))
        exact = [portrait for portrait in portraits if tags and set(tags) <= portrait.all_tags]
        exact.sort(key=lambda portrait: similarities[portrait.id], reverse=True)

        shown = {portrait.id for portrait in exact}
        similar = [p for p in self.index.get_similar(query) if filters.match(p) and p.id not in shown]
        return self._result(tags, missing, exact, similar)

    def parse(self, text: str) -> list[str]:
        """Finds tags that the text mentions. Longer phrases and words win: "two swords" is not "sword"."""
        tokens = _get_words(text)
        phrases = sorted(self.words, key=lambda phrase: (len(phrase), sum(map(len, phrase))), reverse=True)
        tags: list[str] = []
        i = 0
        while i < len(tokens):
            for phrase in phrases:
                part = tokens[i : i + len(phrase)]
                if len(part) == len(phrase) and all(map(_is_form_of, part, phrase)):
                    tags.extend(self.words[phrase])
                    i += len(phrase)
                    break
            else:
                i += 1
        return list(dict.fromkeys(tags))

    def _result(
        self, tags: list[str], missing: list[str], exact: list[CatalogPortrait], similar: list[CatalogPortrait]
    ) -> SearchResult:
        counts = Counter(tag for portrait in exact + similar for tag in portrait.all_tags)
        facets = {
            # Tags without words only tell that there is nothing to see, like a hidden hair color
            name: {tag: counts[tag] for tag, words in group.tags.items() if counts[tag] and words}
            for name, group in self.groups.items()
        }
        return SearchResult(
            query_tags=tags,
            missing_tags=missing,
            exact=exact,
            similar=similar,
            facets={name: tags for name, tags in facets.items() if tags},
        )


def _get_words(text: str) -> list[str]:
    # Hyphens separate words, so that "red-haired" and "red hair" are the same
    return re.findall(r"[\w'’]+", text.lower())


def _is_form_of(token: str, beginning: str) -> bool:
    if not token.startswith(beginning):
        return False
    ending = token[len(beginning) :]
    if beginning.isascii() and len(beginning) <= 3:
        return ending in ("", "s")
    return len(ending) <= MAX_ENDING
