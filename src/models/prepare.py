"""Install a backend's packages and weights in the background.

viam-server gives resource construction only 2 minutes, so `new()` and
`reconfigure()` start a `Preparation` and return; services read `prep.result`
once `prep.state == "ready"`.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, Generic, List, Optional, TypeVar

from viam.logging import getLogger

from models.backend import is_frozen, is_jetson
from models.common import (
    find_bundled_checkpoint,
    free_gpu_memory,
    select_device,
    submit_inference,
    warm_up_inference,
)

LOGGER = getLogger(__name__)

T = TypeVar("T")

# run.sh exports SAM3_ROOT; inside a PyInstaller bundle __file__ is under _MEIPASS.
MODULE_ROOT = Path(os.environ.get("SAM3_ROOT") or Path(__file__).resolve().parents[2])

JETSON_TORCH_MESSAGE = "PyTorch on Jetson needs a JetPack build of torch installed by hand; use backend: onnx"

_LOCKS: Dict[str, threading.Lock] = {"onnx": threading.Lock(), "torch": threading.Lock()}


PROGRESS_LOG_SECONDS = 30.0
_PERCENT = re.compile(r"\s*\d+%$")


class NotReadyError(RuntimeError):
    pass


class PreparationError(RuntimeError):
    pass


def backend_installed(backend: str) -> bool:
    if is_frozen():
        return True
    modules = "osam, onnxruntime" if backend == "onnx" else "torch, sam3"
    proc = subprocess.run(
        [sys.executable, "-c", f"import {modules}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _run_logged(cmd: List[str], env: Dict[str, str], what: str) -> None:
    """Run cmd, log each output line at info, raise PreparationError with the tail."""
    tail: Deque[str] = deque(maxlen=20)
    # Progress bars redraw with \r, which would become one log line per update.
    env = {**env, "TQDM_DISABLE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(MODULE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None
    last_status, last_logged = "", 0.0
    for line in proc.stdout:
        line = line.rstrip("\n")
        # osam redraws "pulling <file> 42%" with \r and has no flag to stop it.
        status = _PERCENT.sub("", line)
        now = time.monotonic()
        if status != line and status == last_status and now - last_logged < PROGRESS_LOG_SECONDS:
            continue
        last_status, last_logged = status, now
        if line:
            tail.append(line)
            LOGGER.info(line)
    code = proc.wait()
    if code != 0:
        raise PreparationError(f"{what} failed (exit {code}):\n" + "\n".join(tail))


def install_backend(backend: str) -> None:
    if backend == "torch" and is_jetson():
        raise PreparationError(JETSON_TORCH_MESSAGE)
    env = dict(os.environ)
    extra = [str(Path.home() / ".local" / "bin"), str(Path.home() / ".cargo" / "bin")]
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    _run_logged([MODULE_ROOT / "setup.sh", backend], env, f"setup.sh {backend}")


def fetch_weights(backend: str, device: str) -> None:
    if backend == "onnx":
        osam = Path(sys.executable).with_name("osam")
        _run_logged([osam, "pull", "sam3", "--device", device], dict(os.environ), "osam pull")
        return
    if find_bundled_checkpoint():
        return
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        raise PreparationError(
            "checkpoints/sam3.pt is missing and HF_TOKEN is not set. Set HF_TOKEN on the "
            "module (CONFIGURE → module → Environment) to download facebook/sam3, "
            "or use backend: onnx."
        )
    env = dict(os.environ)
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    _run_logged([MODULE_ROOT / "download_checkpoint.sh"], env, "download_checkpoint.sh")


class _Cancelled(Exception):
    pass


class Preparation(Generic[T]):
    """Installs, downloads and loads one backend, and owns the loaded models.

    cancel() (backend switch, service close) stops it before the next step and
    releases whatever it loaded. warm_up and release run on the inference
    thread, so release comes after any call still using the models.
    """

    def __init__(
        self,
        backend: str,
        load: Callable[[str], T],
        *,
        warm_up: Optional[Callable[[T], object]] = None,
        release: Optional[Callable[[T], object]] = None,
        after: Optional["Preparation"] = None,
        installed: Callable[[str], bool] = backend_installed,
        install: Callable[[str], None] = install_backend,
        weights: Callable[[str, str], None] = fetch_weights,
        device: Callable[[str], str] = select_device,
    ) -> None:
        self.backend = backend
        self._load = load
        self._warm_up = warm_up
        self._release = release
        self._after = after  # the one this replaces: load once its models are gone
        self._cancelled = False
        self._state_lock = threading.Lock()
        self._unloaded = threading.Event()  # clear while models are loading or loaded
        self._unloaded.set()
        self._installed = installed
        self._install = install
        self._weights = weights
        self._device = device
        self.state = "installing"
        self.error = ""
        self.result: Optional[T] = None
        self._done = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, name=f"sam3-prepare-{self.backend}", daemon=True).start()

    def cancel(self) -> None:
        """Stop before the next step and release the models. Does not block."""
        with self._state_lock:
            self._cancelled = True
            loaded = self.state == "ready"
            self.state = "cancelled"
        if loaded:
            submit_inference(self._unload)

    def wait_unloaded(self) -> None:
        """Block until this preparation, and those it replaced, hold no models."""
        after = self._after
        if after is not None:
            after.wait_unloaded()
            self._after = None
        self._unloaded.wait()

    def _enter(self, state: str) -> None:
        with self._state_lock:
            if self._cancelled:
                raise _Cancelled()
            if state == "loading":
                self._unloaded.clear()
            self.state = state

    def _unload(self) -> None:
        """Runs on the inference thread."""
        try:
            result, self.result = self.result, None
            if self._release is not None and result is not None:
                self._release(result)
            del result
            free_gpu_memory()
        except Exception as err:
            LOGGER.warning(f"unloading the {self.backend} backend failed: {err}")
        finally:
            self._unloaded.set()

    def _warm_up_unless_cancelled(self) -> None:
        if not self._cancelled and self._warm_up is not None:
            self._warm_up(self.result)

    def _run(self) -> None:
        try:
            with _LOCKS[self.backend]:
                self._enter("installing")
                if not self._installed(self.backend):
                    self._install(self.backend)
                    # Packages just installed into this interpreter's venv.
                    importlib.invalidate_caches()
                dev = self._device(self.backend)
                self._enter("downloading weights")
                self._weights(self.backend, dev)
            if self._after is not None:
                self._after.wait_unloaded()
                self._after = None
            self._enter("loading")
            try:
                self.result = self._load(dev)
            except BaseException:
                self._unloaded.set()
                raise
            if not self._cancelled:
                # Queued before "ready", so the first real call waits behind it.
                warm_up_inference(self._warm_up_unless_cancelled, "the SAM3 image model")
            with self._state_lock:
                if not self._cancelled:
                    self.state = "ready"
                    return
            submit_inference(self._unload)
        except _Cancelled:
            LOGGER.debug(f"preparing the {self.backend} backend was cancelled")
        except Exception as err:
            with self._state_lock:
                if self._cancelled:
                    return
                self.error = str(err)
                self.state = "failed"
            LOGGER.error(f"preparing the {self.backend} backend failed: {err}")
        finally:
            self._done.set()

    def require_ready(self) -> None:
        state = self.state
        if state == "ready":
            return
        if state == "failed":
            raise NotReadyError(f"SAM3 could not prepare the {self.backend} backend: {self.error}")
        if state == "cancelled":
            raise NotReadyError(f"the {self.backend} backend was unloaded: the service closed or switched backend")
        raise NotReadyError(f"SAM3 is still preparing the {self.backend} backend ({state}); check status")

    def status(self) -> Dict[str, str]:
        return {"state": self.state, "error": self.error}

    def wait(self, timeout: Optional[float]) -> bool:
        return self._done.wait(timeout)
