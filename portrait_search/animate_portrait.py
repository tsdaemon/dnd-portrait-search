import argparse
import time
from pathlib import Path

from PIL import Image

from portrait_search.animation.comfy import ComfyAnimator, get_prompt
from portrait_search.catalog.index import PORTRAIT_FILE_NAME, CatalogIndex
from portrait_search.core.config import Config


def animate_portrait(portrait_id: str, output: Path, prompt: str | None, seed: int, loop: bool) -> None:
    config = Config()
    index = CatalogIndex.load(config.catalog_folder)
    portrait = next(portrait for portrait in index.portraits if portrait.id.startswith(portrait_id))
    image = Image.open(index.originals[portrait.id] / PORTRAIT_FILE_NAME)
    prompt = prompt or get_prompt(portrait)
    print(prompt)
    start = time.monotonic()
    output.write_bytes(ComfyAnimator(config.comfyui_url).animate(image, prompt, seed, loop))
    print(f"{output}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate one portrait with ComfyUI")
    parser.add_argument("portrait", help="id of the portrait or its beginning")
    parser.add_argument("output", type=Path, help="MP4 file to write")
    parser.add_argument("--prompt", help="what should happen, made from tags by default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-loop", action="store_true", help="let the last frame differ from the first one")
    args = parser.parse_args()
    animate_portrait(args.portrait, args.output, args.prompt, args.seed, not args.no_loop)
