import io
import time
import uuid
from typing import Any

import httpx
from PIL import Image

from portrait_search.catalog.entities import CatalogPortrait

# Wan 2.2 makes 16 frames per second, and needs 4n + 1 frames and sides that are multiples of 16
FRAME_RATE = 16
FRAMES = 65
PIXELS = 480 * 720
SIDE_STEP = 16

STEPS = 4
HIGH_NOISE_STEPS = 2
SHIFT = 5.0

# The default compression is too strong for paintings
CODEC = {
    "format": "mp4",
    "format.codec": "h264",
    "format.codec.encoding": "re-encode",
    "format.codec.encoding.crf": 14.0,
}

# What moves in a portrait, by its tags
MOTIONS = {
    "cloak": "the cloak sways in the wind",
    "fur": "the fur trembles in the wind",
    "fire": "flames flicker and sparks fly",
    "lightning": "lightning flashes and crackles",
    "ice": "frosty mist drifts",
    "magic": "the magic glows and swirls",
    "light": "the light pulses softly",
    "glowing eyes": "the eyes glow",
    "smoking": "smoke rises slowly",
    "wings": "the wings move slightly",
    "wolf or dog": "the animal breathes and turns its head slightly",
    "horse": "the horse breathes and moves its ears",
    "bird": "the bird turns its head and ruffles its feathers",
    "dragon": "the dragon breathes slowly",
    "forest": "leaves move in the background",
    "field": "the grass waves in the background",
    "snow": "snowflakes fall",
    "water": "the water ripples",
    "battlefield": "smoke drifts in the background",
}
HAIRLESS = {"bald", "hidden"}
NEGATIVE_PROMPT = (
    "photo, photorealistic, 3d render, style change, morphing, distorted face, deformed hands, extra fingers, "
    "extra limbs, new objects, text, subtitles, watermark, camera cut, zoom, fast motion, flickering, blurry"
)


class AnimationError(Exception):
    pass


def get_prompt(portrait: CatalogPortrait) -> str:
    motions = ["the character breathes calmly, blinks and looks at the viewer"]
    if portrait.tags.get("hair") and not HAIRLESS & portrait.all_tags:
        motions.append("the hair moves gently in the wind")
    motions.extend(motion for tag, motion in MOTIONS.items() if tag in portrait.all_tags)
    return (
        "Living painting, the style of the original painting stays the same, static camera. "
        f"{portrait.description or ''} "
        f"Subtle slow motion: {', '.join(motions)}. The pose, the face and the clothes do not change."
    )


def get_size(image: Image.Image) -> tuple[int, int]:
    scale = (PIXELS / (image.width * image.height)) ** 0.5
    width, height = (max(1, round(side * scale / SIDE_STEP)) * SIDE_STEP for side in image.size)
    return width, height


def get_workflow(image_name: str, prompt: str, size: tuple[int, int], seed: int, loop: bool) -> dict[str, Any]:
    """Wan 2.2 14B image to video with 4-step LoRAs. In a loop, the last frame is the same as the first one."""

    def node(class_type: str, **inputs: Any) -> dict[str, Any]:
        return {"class_type": class_type, "inputs": inputs}

    def get_model(noise: str) -> dict[str, dict[str, Any]]:
        return {
            f"{noise}_unet": node(
                "UNETLoader", unet_name=f"wan2.2_i2v_{noise}_noise_14B_fp8_scaled.safetensors", weight_dtype="default"
            ),
            f"{noise}_lora": node(
                "LoraLoaderModelOnly",
                model=[f"{noise}_unet", 0],
                lora_name=f"wan2.2_i2v_lightx2v_4steps_lora_v1_{noise}_noise.safetensors",
                strength_model=1.0,
            ),
            f"{noise}_model": node("ModelSamplingSD3", model=[f"{noise}_lora", 0], shift=SHIFT),
        }

    width, height = size
    sampler = {"steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}
    conditioning = {"positive": ["video", 0], "negative": ["video", 1]}
    frames = {"width": width, "height": height, "length": FRAMES, "batch_size": 1, "start_image": ["image", 0]}
    if loop:
        frames["end_image"] = ["image", 0]
    return {
        **get_model("high"),
        **get_model("low"),
        "clip": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan", device="default"),
        "vae": node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
        "image": node("LoadImage", image=image_name),
        "positive": node("CLIPTextEncode", clip=["clip", 0], text=prompt),
        "negative": node("CLIPTextEncode", clip=["clip", 0], text=NEGATIVE_PROMPT),
        "video": node(
            "WanFirstLastFrameToVideo" if loop else "WanImageToVideo",
            positive=["positive", 0],
            negative=["negative", 0],
            vae=["vae", 0],
            **frames,
        ),
        "high_sampler": node(
            "KSamplerAdvanced",
            model=["high_model", 0],
            latent_image=["video", 2],
            add_noise="enable",
            noise_seed=seed,
            start_at_step=0,
            end_at_step=HIGH_NOISE_STEPS,
            return_with_leftover_noise="enable",
            **sampler,
            **conditioning,
        ),
        "low_sampler": node(
            "KSamplerAdvanced",
            model=["low_model", 0],
            latent_image=["high_sampler", 0],
            add_noise="disable",
            noise_seed=0,
            start_at_step=HIGH_NOISE_STEPS,
            end_at_step=STEPS,
            return_with_leftover_noise="disable",
            **sampler,
            **conditioning,
        ),
        "decode": node("VAEDecode", samples=["low_sampler", 0], vae=["vae", 0]),
        "create": node("CreateVideo", images=["decode", 0], fps=FRAME_RATE),
        "save": node(
            "SaveVideo",
            video=["create", 0],
            filename_prefix="portraits/animation",
            **CODEC,
        ),
    }


class ComfyAnimator:
    def __init__(self, url: str, timeout: float = 1800) -> None:
        self.client = httpx.Client(base_url=url, timeout=60)
        self.timeout = timeout

    def animate(self, image: Image.Image, prompt: str, seed: int = 0, loop: bool = True) -> bytes:
        """Returns an MP4 video."""
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        files = {"image": (f"portrait-{uuid.uuid4().hex}.png", buffer.getvalue(), "image/png")}
        name = self._check(self.client.post("/upload/image", files=files))["name"]

        workflow = get_workflow(name, prompt, get_size(image), seed, loop)
        prompt_id = self._check(self.client.post("/prompt", json={"prompt": workflow}))["prompt_id"]
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            history = self._check(self.client.get(f"/history/{prompt_id}")).get(prompt_id)
            if history:
                return self._download(history)
            time.sleep(1)
        raise AnimationError(f"The animation was not ready in {self.timeout} seconds")

    def _download(self, history: dict[str, Any]) -> bytes:
        for output in history["outputs"].values():
            for file in [*output.get("images", []), *output.get("video", []), *output.get("videos", [])]:
                params = {"filename": file["filename"], "subfolder": file["subfolder"], "type": file["type"]}
                response = self.client.get("/view", params=params)
                response.raise_for_status()
                return response.content
        raise AnimationError(f"ComfyUI did not make a video: {history['status']}")

    @staticmethod
    def _check(response: httpx.Response) -> dict[str, Any]:
        if response.is_error:
            raise AnimationError(f"ComfyUI answered {response.status_code}: {response.text[:1000]}")
        return response.json()
