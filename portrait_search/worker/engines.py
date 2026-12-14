import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

START_SECONDS = 300
STOP_SECONDS = 30
# Windows gives the video memory back a bit later than the process stops
RELEASE_SECONDS = 3


class EngineError(Exception):
    pass


@dataclass(frozen=True)
class Engine:
    """A server with a model."""

    name: str
    command: tuple[str, ...]
    health_url: str
    log: Path


class EngineSwitch:
    """Runs one engine at a time: two do not fit into the video memory."""

    def __init__(self) -> None:
        self.current: Engine | None = None
        self.process: subprocess.Popen[bytes] | None = None

    def use(self, engine: Engine) -> None:
        if self.current == engine and self.process and self.process.poll() is None:
            return
        self.stop()
        logger.info("Starting %s", engine.name)
        engine.log.parent.mkdir(parents=True, exist_ok=True)
        with open(engine.log, "wb") as log:
            self.process = subprocess.Popen(engine.command, stdout=log, stderr=subprocess.STDOUT)
        self.current = engine
        self._wait(engine, self.process)

    def stop(self) -> None:
        if not self.process or not self.current:
            return
        if self.process.poll() is None:
            logger.info("Stopping %s", self.current.name)
            self.process.terminate()
            try:
                self.process.wait(STOP_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            time.sleep(RELEASE_SECONDS)
        self.current = self.process = None

    def _wait(self, engine: Engine, process: "subprocess.Popen[bytes]") -> None:
        deadline = time.monotonic() + START_SECONDS
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise EngineError(f"{engine.name} stopped while starting, see {engine.log}")
            try:
                if httpx.get(engine.health_url, timeout=5).is_success:
                    return
            except httpx.TransportError:
                pass
            time.sleep(1)
        self.stop()
        raise EngineError(f"{engine.name} did not start in {START_SECONDS} seconds, see {engine.log}")
