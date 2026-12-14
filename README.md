# CRPG portrait search

Finds character portraits for CRPGs by a description in any language: "red-haired archer", "некромант зі скелетами".
Portraits come from mod packs on your disk, for fantasy games (Pathfinder: Kingmaker) and sci-fi ones (Rogue Trader).

Search results are small previews with a credit and a link to the page of the pack. A click on a preview opens the
portrait in all the sizes the pack has. Originals are served from the folders of the packs, and are never copied.

## Quick start

You need [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev/) and
[mprocs](https://github.com/pvolok/mprocs). A GPU is only needed for the worker, which tags, changes and animates
portraits. Without it, or without mprocs, run `task web`, and `task worker` in another terminal.

```bash
task setup   # install dependencies, create sources.yaml
task index   # build the catalog, downloads about 2.2 GB of models the first time
task dev     # the site on http://127.0.0.1:8765 and the worker, with mprocs
```

Before `task index`, list your unpacked packs in `sources.yaml`. `task` shows all the commands.

## Adding packs

Download archives of packs by hand, and put them without unpacking to the folder of their game in `PACKS_FOLDER`
(`.data/packs` by default), like `pathfinderwrathoftherighteous`. Then run `task packs`: it unpacks portraits with their
dates, adds packs to `sources.yaml` and indexes them. Restart the site after that, and the worker tags new portraits. The
[Packs](http://127.0.0.1:8765/packs) page shows all the packs with links, so you know what you already have. Zip and 7z work, rar needs `unrar`. The name of a Nexus
archive has its title and number of the mod, so do not rename it. Add authors to `sources.yaml` yourself.

## Sources

Every pack in `sources.yaml` has a folder, a game, a setting and a credit. [sources.example.yaml](sources.example.yaml)
describes all the fields. A portrait is any `Fulllength.png`, the format of Owlcat games. If a portrait is in several
packs, it is shown once, and the first pack in the list gets the credit. Images narrower than 400
pixels, and wide pictures with empty bars above and below, are skipped.

| Filter | Where it comes from |
| --- | --- |
| Setting: fantasy, sci-fi | `setting` of the pack |
| Style: painted, anime | `style` of the pack. If it is not set, the model guesses it for every portrait and can miss some anime |
| Game | `game` of the pack |
| Tags | A local vision model, see below |
| Colors | Counted from pixels, up to three main colors of a portrait |

## Worker

`task worker` does all the work for the GPU, one thing at a time, so models do not compete for the video memory.
Changes and animations go first, because somebody waits for them. In between it tags new portraits in batches of 25. It loads a model
only when there is work for it, and frees the GPU after a minute without work.

The [Jobs](http://127.0.0.1:8765/jobs) page shows the progress of everything, the queue and errors. The queue is in
`.data/animations/jobs.db` (SQLite), so it survives restarts, and a job that was lost in a crash returns to it. Logs of
the engines are in `.data/logs`.

## Tags

The worker tags portraits with a vision model in [llama.cpp](https://github.com/ggml-org/llama.cpp). The model writes a
short description of every new portrait, and chooses tags from [tags.yaml](portrait_search/catalog/tags.yaml): gender,
race, role, weapons, outfit, hair, background and so on. Qwen3.5 9B (Q4_K_M) takes about 7 GB of video memory and
2-3 seconds per portrait. 

The model often imagines weapons and small things, so it checks these tags in a second pass: it has to write what is
really there, and then confirm the tag. This removed a half of whips, which were tails, ribbons and chains.

Put paths to `.env` or `.env.local`:

```bash
LLAMA_SERVER=/path/to/llama-server
LLAMA_LIBS=/path/to/cuda/libraries  # if they are not installed in the system
TAGGER_MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
TAGGER_MMPROJ=/path/to/mmproj-F16.gguf
```

A query is searched by tags first: words in English and Ukrainian are matched with the vocabulary, so "рудоволоса
лучниця" means `red hair`, `female`, `archer`. Portraits with all of these tags go first, similar ones follow. Other
words only affect the similarity.

## Changes and animations

Two forms on the page of a portrait add jobs to the queue:

- **Change** edits the portrait by a description in any language, like "a red cloak, no helmet, at night". It takes
  about 12 seconds with Qwen-Image 2.1 Turbo. "Continue" under a changed portrait makes it the base for the next changes
  and animations.
- **Animate** makes a 4-second video with Wan 2.2. You can write what should move, otherwise it is chosen by tags. A
  seamless loop only has small movements, like breathing and wind.

Every result has a random seed and is kept until you delete it. The [Gallery](http://127.0.0.1:8765/gallery) page has all
of them, and it is marked that they are generated by AI. They are never added to the search.

The engine is [ComfyUI](https://github.com/Comfy-Org/ComfyUI) without its window. It needs 16 GB of video memory, 32 GB
of RAM, and these files in its model folders:

- [Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2), 38 GB: `wan2.2_i2v_{high,low}_noise_14B_fp8_scaled`,
  `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise`, `umt5_xxl_fp8_e4m3fn_scaled`, `wan_2.1_vae`
- [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), 17 GB, it has its own license:
  `qwen_image_2.1_turbo_int8_convrot`, `qwen3vl_8b_int8_convrot`, `qwen_image_2.1_vae_bf16`

```bash
COMFYUI_DIR=/path/to/ComfyUI     # the folder with main.py
COMFYUI_PYTHON=/path/to/python   # Python of this ComfyUI
COMFYUI_MODEL_PATHS='C:\path\to\extra_model_paths.yaml'  # optional
COMFYUI_OUTPUT='C:\path\to\output'                      # optional
```

In WSL, use ComfyUI and Python of Windows: a video takes 50 seconds on RTX 4080. The same ComfyUI in a Linux container
takes 100 seconds, because WSL reads Windows disks slowly, and models do not fit into the memory to stay there. Paths of
Windows have to be in single quotes.

## AI-generated images

They are left out of the catalog:

1. Images with metadata of a generator are rejected.
2. Files last modified before July 2022 are accepted, because image generators were not widely available yet.
3. Other images are checked by a [detector](https://huggingface.co/haywoodsloan/ai-image-detector-deploy).

On the packs it was tried on, the detector rejected all 92 portraits that were clearly generated, but also 11 of 103
portraits from before July 2022. So expect mistakes for new human art: look through `.data/catalog/rejected.json`, and
add good portraits to `not_ai` of their source. It is also better not to list packs that disclose AI use at all.

Unpack archives with a tool that keeps file dates, otherwise the second rule does not work.

## Rights of the authors

The site is made for personal use on your own computer. A mod page often is not the author of the art: many packs
collect images from other places. Before making the site public, get a permission for each pack, credit the artist where
it is possible, and remove the `/originals` route, so that only previews are available. To remove a portrait, add its SHA-1
(the file name of its preview) to `exclude`, and run `task index` again: the preview is deleted too.

Nexus Mods does not allow scraping, and public applications that use its API have to be registered. See its
[API policy](https://help.nexusmods.com/article/114-api-acceptable-use-policy) and
[terms](https://help.nexusmods.com/article/18-terms-of-service).

## How it works

- `portrait_search/catalog` encodes portraits with [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-384),
  and stores vectors, metadata and 512 px previews in `.data/catalog`.
- `search.py` finds tags in the query. Similar portraits are those whose vectors are closer to the best match than to an
  average portrait.
- `portrait_search/web` is the site and its API.
- `portrait_search/worker` switches between the engines, `portrait_search/jobs.py` is the queue, and
  `portrait_search/generation` has workflows for changes and animations.

Settings are environment variables or lines in `.env`, see `portrait_search/core/config.py`.

## Old pipeline

The first version (2023) described portraits with GPT-4 Vision, and searched in those descriptions. Its code, dataset
and notebooks are still here, with `legacy:` tasks. It needs MongoDB, an OpenAI key and a model that replaces
`gpt-4-vision-preview` in `portrait_search/open_ai/client.py`.

`task test` skips tests that need MongoDB, `task test:all` runs them in a temporary container.
