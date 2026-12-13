import argparse
import time

import httpx
from PIL import Image
from tqdm import tqdm

from portrait_search.catalog.index import PORTRAIT_FILE_NAME, CatalogIndex, load_annotations, save_annotations
from portrait_search.catalog.tagger import Tagger
from portrait_search.core.config import Config

SERVER_START_TIMEOUT = 300


def tag_catalog(again: bool, limit: int | None) -> None:
    config = Config()
    wait_for_server(config.tagger_url)
    index = CatalogIndex.load(config.catalog_folder)
    tagger = Tagger(config.tagger_url)
    annotations = load_annotations(config.catalog_folder)
    portraits = [portrait for portrait in index.portraits if again or portrait.id not in annotations][:limit]
    for portrait in tqdm(portraits, desc="Tagging portraits"):
        image = Image.open(index.originals[portrait.id] / PORTRAIT_FILE_NAME).convert("RGB")
        annotations[portrait.id] = tagger.annotate(image)
        # Save after every portrait, so that the command can be stopped and continued
        save_annotations(annotations, config.catalog_folder)
    print(f"Tagged {len(portraits)} portraits, {len(annotations)} in total.")


def wait_for_server(url: str) -> None:
    deadline = time.monotonic() + SERVER_START_TIMEOUT
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=5).is_success:
                return
        except httpx.TransportError:
            pass
        time.sleep(1)
    raise TimeoutError(f"The model server at {url} did not start")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tag portraits of the catalog with a local vision model")
    parser.add_argument("--all", action="store_true", help="also tag portraits that already have tags")
    parser.add_argument("--limit", type=int, help="only tag this many portraits")
    args = parser.parse_args()
    tag_catalog(args.all, args.limit)
