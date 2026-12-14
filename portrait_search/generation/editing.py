import io

from PIL import Image

from .comfy import ComfyClient, Workflow, node

# Without it the model sometimes changes what it was not asked to
KEEP = "Keep everything else the same: the face, the pose, the clothes, the background and the style of the painting."

# The model works best with about a megapixel, and with sides that are multiples of 32
PIXELS = 1024 * 1024
SIDE_STEP = 32

# The schedule that Qwen-Image 2.1 Turbo was distilled for
SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"


def get_prompt(request: str) -> str:
    return f"{request.rstrip(' .')}. {KEEP}"


def get_size(image: Image.Image) -> tuple[int, int]:
    scale = (PIXELS / (image.width * image.height)) ** 0.5
    width, height = (max(1, round(side * scale / SIDE_STEP)) * SIDE_STEP for side in image.size)
    return width, height


def get_workflow(image_name: str, prompt: str, seed: int) -> Workflow:
    """Qwen-Image 2.1 Turbo, distilled to 8 steps. The size of the result is the size of the image."""
    return {
        "unet": node("UNETLoader", unet_name="qwen_image_2.1_turbo_int8_convrot.safetensors", weight_dtype="default"),
        "model": node("QwenImage21Cache", model=["unet", 0], device="auto", dtype="default"),
        "clip": node(
            "CLIPLoader", clip_name="qwen3vl_8b_int8_convrot.safetensors", type="qwen_image", device="default"
        ),
        "vae": node("VAELoader", vae_name="qwen_image_2.1_vae_bf16.safetensors"),
        "image": node("LoadImage", image=image_name),
        "text": node(
            "TextEncodeQwenImage21",
            clip=["clip", 0],
            vae=["vae", 0],
            prompt=prompt,
            negative_prompt="",
            resolution=0,
            **{"images.image_1": ["image", 0]},
        ),
        "guider": node("CFGGuider", model=["model", 0], positive=["text", 0], negative=["text", 1], cfg=1.0),
        "noise": node("RandomNoise", noise_seed=seed),
        "sampler": node("KSamplerSelect", sampler_name="euler"),
        "sigmas": node("ManualSigmas", sigmas=SIGMAS),
        "sample": node(
            "SamplerCustomAdvanced",
            noise=["noise", 0],
            guider=["guider", 0],
            sampler=["sampler", 0],
            sigmas=["sigmas", 0],
            latent_image=["text", 2],
        ),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": node("SaveImage", images=["decode", 0], filename_prefix="portraits/edit"),
    }


def edit(client: ComfyClient, image: Image.Image, prompt: str, seed: int) -> bytes:
    """Returns a PNG image of the same size."""
    resized = image.convert("RGB").resize(get_size(image), Image.Resampling.LANCZOS)
    content = client.run(resized, lambda name: get_workflow(name, prompt, seed))
    buffer = io.BytesIO()
    Image.open(io.BytesIO(content)).convert("RGB").resize(image.size, Image.Resampling.LANCZOS).save(buffer, "PNG")
    return buffer.getvalue()
