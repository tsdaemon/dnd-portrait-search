import logging
import os
import threading
import time
from pathlib import Path

import httpx
from PIL import Image

from .comfy import ComfyAnimator
from .jobs import AnimationJob, AnimationJobs

logger = logging.getLogger(__name__)

POLL_SECONDS = 1
REPORT_SECONDS = 10
ENGINE_START_SECONDS = 300


def run_job(jobs: AnimationJobs, animator: ComfyAnimator, job: AnimationJob) -> None:
    logger.info("Started %s for portrait %s", job.id, job.portrait_id)
    try:
        with Image.open(jobs.get_input(job.id)) as image:
            video = animator.animate(image, job.prompt, job.seed, job.loop)
        jobs.finish(job.id, video)
        logger.info("Finished %s", job.id)
    except httpx.TransportError:
        # The engine crashed. Leave the job running and restart the container: the job returns to the queue
        logger.exception("The engine does not answer")
        raise
    except Exception as e:
        logger.exception("Failed %s", job.id)
        jobs.fail(job.id, f"{type(e).__name__}: {e}"[:2000])


def wait_for_engine(url: str) -> None:
    deadline = time.monotonic() + ENGINE_START_SECONDS
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/system_stats", timeout=5).is_success:
                return
        except httpx.TransportError:
            pass
        time.sleep(1)
    raise TimeoutError("The engine did not start")


def report_forever(jobs: AnimationJobs) -> None:
    while True:
        jobs.report_worker()
        time.sleep(REPORT_SECONDS)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    url = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
    jobs = AnimationJobs(Path(os.environ["ANIMATIONS_FOLDER"]))
    wait_for_engine(url)
    jobs.return_lost_jobs()
    threading.Thread(target=report_forever, args=(jobs,), daemon=True).start()
    logger.info("Waiting for jobs")
    animator = ComfyAnimator(url)
    while True:
        job = jobs.claim()
        if job:
            run_job(jobs, animator, job)
        else:
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
