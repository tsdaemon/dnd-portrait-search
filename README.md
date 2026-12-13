# CRPG portrait search

Finds character portraits for CRPGs by a description in any language: "red-haired archer", "некромант зі скелетами".
Portraits come from mod packs on your disk, for fantasy games (Pathfinder: Kingmaker) and sci-fi ones (Rogue Trader).

Search results are small previews with a credit and a link to the page of the pack. A click on a preview opens the
portrait in all the sizes the pack has. Originals are served from the folders of the packs, and are never copied.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Task](https://taskfile.dev/). A GPU is optional.

```bash
task setup   # install dependencies, create sources.yaml
task index   # build the catalog, downloads about 2.2 GB of models the first time
task tags    # optional: describe and tag portraits with a local vision model
task web     # http://127.0.0.1:8765
```

Before `task index`, list your unpacked packs in `sources.yaml`. `task` shows all the commands.

## Sources

Every pack in `sources.yaml` has a folder, a game, a setting and a credit. [sources.example.yaml](sources.example.yaml)
describes all the fields. A portrait is any `Fulllength.png`, the format of Owlcat games. If a portrait is in several
packs, it is shown once, and the first pack in the list gets the credit.

| Filter | Where it comes from |
| --- | --- |
| Setting: fantasy, sci-fi | `setting` of the pack |
| Style: painted, anime | `style` of the pack. If it is not set, the model guesses it for every portrait and can miss some anime |
| Game | `game` of the pack |
| Tags | A local vision model, see below |
| Colors | Counted from pixels, up to three main colors of a portrait |

## Tags

`task tags` runs a vision model in [llama.cpp](https://github.com/ggml-org/llama.cpp) and stops it at the end. The model
writes a short description of every new portrait, and chooses tags from
[tags.yaml](portrait_search/catalog/tags.yaml): gender, race, role, weapons, outfit, hair, background and so on.
Qwen3.5 9B (Q4_K_M) takes about 7 GB of video memory and 2-3 seconds per portrait. The main tags are mostly right, but
expect an extra weapon or pointed ears here and there.

Put paths to `.env`:

```bash
LLAMA_SERVER=/path/to/llama-server
LLAMA_LIBS=/path/to/cuda/libraries  # if they are not installed in the system
TAGGER_MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf
TAGGER_MMPROJ=/path/to/mmproj-F16.gguf
```

A query is searched by tags first: words in English and Ukrainian are matched with the vocabulary, so "рудоволоса
лучниця" means `red hair`, `female`, `archer`. Portraits with all of these tags go first, similar ones follow. Other
words only affect the similarity.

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

Settings are environment variables or lines in `.env`, see `portrait_search/core/config.py`.

## Old pipeline

The first version (2023) described portraits with GPT-4 Vision, and searched in those descriptions. Its code, dataset
and notebooks are still here, with `legacy:` tasks. It needs MongoDB, an OpenAI key and a model that replaces
`gpt-4-vision-preview` in `portrait_search/open_ai/client.py`.

`task test` skips tests that need MongoDB, `task test:all` runs them in a temporary container.
