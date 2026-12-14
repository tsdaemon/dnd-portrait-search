import fcntl
import logging
import signal
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
from PIL import Image

from portrait_search.catalog.index import PORTRAIT_FILE_NAME, CatalogIndex, load_annotations, save_annotations
from portrait_search.catalog.tagger import Tagger
from portrait_search.core.config import Config
from portrait_search.generation.animation import animate
from portrait_search.generation.comfy import ComfyClient
from portrait_search.generation.editing import edit
from portrait_search.jobs import Activity, Job, JobKind, JobStore

from .engines import Engine, EngineError, EngineSwitch

logger = logging.getLogger(__name__)

TAG_BATCH = 25
POLL_SECONDS = 2
REPORT_SECONDS = 10
# Without work, the video memory is released after this time
IDLE_SECONDS = 60
# An engine may crash because of something else on the computer, so the work is tried again
MAX_CRASHES = 2

TAGGER_PORT = 8766
COMFY_PORT = 8189

ACTIVITIES = {JobKind.ANIMATION: Activity.ANIMATING, JobKind.EDIT: Activity.EDITING}


class Worker:
    """
    Does all the work for the GPU, one thing at a time. Animations and edits go first, because somebody waits for them,
    and portraits are tagged in batches in between.
    """

    def __init__(
        self,
        store: JobStore,
        catalog: Path,
        comfy: ComfyClient,
        tagger: Tagger,
        use_comfy: Callable[[], None],
        use_tagger: Callable[[], None],
        stop_engine: Callable[[], None],
    ) -> None:
        self.store = store
        self.catalog = catalog
        self.comfy = comfy
        self.tagger = tagger
        self.use_comfy = use_comfy
        self.use_tagger = use_tagger
        self.stop_engine = stop_engine
        self.crashes: Counter[str] = Counter()

    def step(self) -> bool:
        """Returns if there was anything to do."""
        if self.store.has_queued():
            self._do_queue()
            return True
        return self._tag_batch()

    def _do_queue(self) -> None:
        self.store.set_activity(Activity.STARTING)
        try:
            self.use_comfy()
        except EngineError as e:
            # Waiting does not help, the engine is not set up
            logger.exception("ComfyUI did not start")
            while job := self.store.claim():
                self.store.fail(job.id, str(e))
            return
        while job := self.store.claim():
            if not self._do_job(job):
                return

    def _do_job(self, job: Job) -> bool:
        """Returns if the engine still works."""
        logger.info("Doing %s of portrait %s", job.kind, job.portrait_id)
        self.store.set_activity(ACTIVITIES[job.kind])
        try:
            with Image.open(self.store.get_input(job.id)) as image:
                if job.kind == JobKind.ANIMATION:
                    result = animate(self.comfy, image, job.prompt, job.seed, job.loop)
                else:
                    result = edit(self.comfy, image, job.prompt, job.seed)
            self.store.finish(job, result)
        except httpx.TransportError as e:
            logger.exception("ComfyUI crashed")
            self.crashes[job.id] += 1
            if self.crashes[job.id] >= MAX_CRASHES:
                self.store.fail(job.id, f"ComfyUI crashed: {e!r}")
            self.store.return_lost_jobs()
            # It may also hang, then it has to be stopped
            self.stop_engine()
            return False
        except Exception as e:
            logger.exception("Could not do %s of portrait %s", job.kind, job.portrait_id)
            self.store.fail(job.id, _describe(e))
        return True

    def _tag_batch(self) -> bool:
        if not (self.catalog / "portraits.json").exists():
            return False
        index = CatalogIndex.load(self.catalog)
        annotations = load_annotations(self.catalog)
        failures = self.store.get_tag_failures()
        checked = {portrait_id for portrait_id, annotation in annotations.items() if annotation.checked}
        skipped = checked | failures.keys()
        batch = [portrait.id for portrait in index.portraits if portrait.id not in skipped][:TAG_BATCH]
        if not batch:
            return False

        self.store.set_activity(Activity.STARTING)
        try:
            self.use_tagger()
        except EngineError as e:
            logger.exception("The tagging engine did not start")
            for portrait_id in batch:
                self.store.add_tag_failure(portrait_id, str(e))
            return True

        logger.info("Tagging %s portraits", len(batch))
        started = datetime.now(UTC)
        tagged = 0
        for i, portrait_id in enumerate(batch):
            # Somebody waits for a change or an animation, tags can be finished later
            if self.store.has_queued():
                break
            self.store.set_activity(Activity.TAGGING, done=i, total=len(batch))
            try:
                with Image.open(index.originals[portrait_id] / PORTRAIT_FILE_NAME) as image:
                    image = image.convert("RGB")  # type: ignore[assignment]
                    # Tags from older versions only have to be checked
                    annotation = annotations.get(portrait_id)
                    annotations[portrait_id] = (
                        self.tagger.check(image, annotation) if annotation else self.tagger.annotate(image)
                    )
                tagged += 1
            except httpx.TransportError as e:
                logger.exception("The tagging engine crashed")
                self.crashes[portrait_id] += 1
                if self.crashes[portrait_id] >= MAX_CRASHES:
                    self.store.add_tag_failure(portrait_id, f"The tagging engine crashed: {e!r}")
                self.stop_engine()
                break
            except Exception as e:
                logger.exception("Could not tag portrait %s", portrait_id)
                self.store.add_tag_failure(portrait_id, _describe(e))
        if tagged:
            save_annotations(annotations, self.catalog)
            self.store.add_tag_batch(started, tagged)
        return True


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:2000]


def _report_forever(store: JobStore) -> None:
    while True:
        store.report_worker()
        time.sleep(REPORT_SECONDS)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Stop the engine too when the worker is stopped, or when its terminal is closed
    for stop_signal in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(stop_signal, signal.default_int_handler)

    config = Config()
    store = JobStore(config.animations_folder)
    # The system releases the lock even if the worker is killed
    lock = open(config.animations_folder / "worker.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another worker is running")
    store.return_lost_jobs()
    store.set_activity(Activity.IDLE)
    threading.Thread(target=_report_forever, args=(store,), daemon=True).start()

    tagger_url, comfy_url = f"http://127.0.0.1:{TAGGER_PORT}", f"http://127.0.0.1:{COMFY_PORT}"
    logs = config.local_data_folder / "logs"
    tagger_engine = Engine(
        name="llama-server",
        command=("scripts/llama-server.sh", str(TAGGER_PORT)),
        health_url=f"{tagger_url}/health",
        log=logs / "llama-server.log",
    )
    comfy_engine = Engine(
        name="ComfyUI",
        command=("scripts/comfyui-server.sh", str(COMFY_PORT)),
        health_url=f"{comfy_url}/system_stats",
        log=logs / "comfyui.log",
    )
    engines = EngineSwitch()
    worker_loop = Worker(
        store,
        config.catalog_folder,
        ComfyClient(comfy_url),
        Tagger(tagger_url),
        use_comfy=lambda: engines.use(comfy_engine),
        use_tagger=lambda: engines.use(tagger_engine),
        stop_engine=engines.stop,
    )
    logger.info("Waiting for work")
    last_work = time.monotonic()
    try:
        while True:
            try:
                has_worked = worker_loop.step()
            except Exception:
                # For example, the catalog is being built again at this moment
                logger.exception("Unexpected error, trying again")
                has_worked = False
            if has_worked:
                last_work = time.monotonic()
                continue
            store.set_activity(Activity.IDLE)
            if time.monotonic() - last_work > IDLE_SECONDS:
                engines.stop()
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        logger.info("Stopping")
    finally:
        # The second signal must not interrupt this
        for stop_signal in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(stop_signal, signal.SIG_IGN)
        engines.stop()
        store.remove_worker()


if __name__ == "__main__":
    main()
