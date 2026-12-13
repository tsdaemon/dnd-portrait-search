import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path

from PIL import Image

from .comfy import ComfyAnimator

logger = logging.getLogger(__name__)


class AnimationStatus(StrEnum):
    NONE = "none"
    WAITING = "waiting"
    READY = "ready"
    FAILED = "failed"


class AnimationJobs:
    """Makes animations one by one in the background, the GPU has no memory for more. Keeps them as files."""

    def __init__(self, animator: ComfyAnimator, folder: Path) -> None:
        self.animator = animator
        self.folder = folder
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.statuses: dict[str, AnimationStatus] = {}

    def get_path(self, portrait_id: str) -> Path:
        return self.folder / f"{portrait_id}.mp4"

    def get_status(self, portrait_id: str) -> AnimationStatus:
        # While a new version is being made, the old one is still in the folder
        default = AnimationStatus.READY if self.get_path(portrait_id).exists() else AnimationStatus.NONE
        return self.statuses.get(portrait_id, default)

    def start(self, portrait_id: str, original: Path, prompt: str, seed: int, loop: bool) -> None:
        with self.lock:
            if self.get_status(portrait_id) == AnimationStatus.WAITING:
                return
            self.statuses[portrait_id] = AnimationStatus.WAITING
        self.executor.submit(self._run, portrait_id, original, prompt, seed, loop)

    def _run(self, portrait_id: str, original: Path, prompt: str, seed: int, loop: bool) -> None:
        try:
            video = self.animator.animate(Image.open(original), prompt, seed, loop)
            self.folder.mkdir(parents=True, exist_ok=True)
            self.get_path(portrait_id).write_bytes(video)
            self.statuses[portrait_id] = AnimationStatus.READY
        except Exception:
            logger.exception("Could not animate portrait %s", portrait_id)
            self.statuses[portrait_id] = AnimationStatus.FAILED
