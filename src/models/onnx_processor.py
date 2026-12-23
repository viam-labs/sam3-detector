"""SAM3 on ONNX Runtime via osam, shaped like sam3's Sam3Processor.

Both vision services only call `set_image` then `set_text_prompt` and read
`boxes` / `scores` / `masks` from the returned dict, so this stand-in is all
the ONNX backend needs. No torch or sam3 imports.
"""

from __future__ import annotations

import base64
import os
import threading
from typing import Callable, Dict, Optional

import numpy as np
from viam.logging import getLogger

LOGGER = getLogger(__name__)

MODEL = "sam3"

# A one-node ONNX model, y = x + x on one float, for _shrink_cuda_arena().
_TINY_MODEL = base64.b64decode(
    "CAgSADo1Cg4KAXgKAXgSAXkiA0FkZBIBZ1oPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCBAoAEBE="
)

# ponytail: one lock serializes sam3 + sam3-segments on the shared model;
# fine for a prototype, revisit if two services need concurrent throughput.
_LOCK = threading.Lock()


# One in-process osam runtime per device, shared by both services. Held while a
# client loads or closes, so two services starting together load one model, and
# a new load never overlaps the memory of one being closed.
_CLIENTS_LOCK = threading.Lock()
_CLIENTS: Dict[str, object] = {}
_USERS: Dict[str, int] = {}


def acquire_client(device: str):
    """Return the shared client for device, loading it for the first user."""
    with _CLIENTS_LOCK:
        if device not in _CLIENTS:
            _CLIENTS[device] = _create_client(device)
        _USERS[device] = _USERS.get(device, 0) + 1
        return _CLIENTS[device]


def release_client(device: str) -> None:
    """Undo one acquire_client(); the last user unloads the model."""
    with _CLIENTS_LOCK:
        _USERS[device] -= 1
        if _USERS[device] == 0:
            del _USERS[device]
            client = _CLIENTS.pop(device)
            with _LOCK:
                client.close()
            if device == "cuda":
                _shrink_cuda_arena()


def _shrink_cuda_arena() -> None:
    """Give the closed model's memory back to the GPU, for the torch backend.

    osam's sessions share one process-wide CUDA arena, which keeps their memory
    (about 3 GB) after they close. onnxruntime only shrinks an arena at the end
    of a run, so run a tiny model on it.
    """
    try:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.add_session_config_entry("session.use_env_allocators", "1")
        session = onnxruntime.InferenceSession(_TINY_MODEL, options, providers=["CUDAExecutionProvider"])
        run_options = onnxruntime.RunOptions()
        run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        session.run(None, {"x": np.ones(1, dtype=np.float32)}, run_options)
    except Exception as err:
        LOGGER.warning(
            f"could not return ONNX Runtime's GPU memory; it stays reserved until the module restarts: {err}"
        )


def _create_client(device: str):
    import onnxruntime
    import osam
    from loguru import logger

    # osam logs per-frame DEBUG lines and onnxruntime logs graph-optimizer
    # warnings at load; viam-server forwards stderr at error level.
    logger.disable("osam")
    onnxruntime.set_default_logger_severity(3)
    _match_threads_to_cpu_affinity(onnxruntime)
    client = osam.Client(device=device, in_process=True, auto_pull=False)
    try:
        client.load(MODEL, keep_alive=-1)
    except osam.types.NotPulledError as err:
        raise RuntimeError(
            f"osam could not load {MODEL!r} on {device}: {err}. Weights are pulled "
            f"by first_run.sh (`osam pull {MODEL} --device {device}`); delete "
            f".first_run_succeeded next to the module so it runs again."
        ) from err
    except Exception as err:
        raise RuntimeError(
            f"osam could not load {MODEL!r} on {device}: {err}. If device is cuda, "
            f"check the NVIDIA driver (>= 580 for CUDA 13), that libcuda.so.1 is on "
            f"LD_LIBRARY_PATH for viam-server, and that /dev/nvidiactl exists."
        ) from err
    return client


def _match_threads_to_cpu_affinity(onnxruntime) -> None:
    """Size onnxruntime's thread pools to the CPUs this process may use.

    By default onnxruntime starts a thread per host CPU and pins each to a core.
    In a cpuset smaller than the host (viam-server on a Jetson Thor gets 3 of
    14 cores) every pin fails with a pthread_setaffinity_np error, logged at
    error level. An explicit thread count skips the pinning. osam builds its
    own SessionOptions, so set the count on every session it creates.
    """
    if not hasattr(os, "sched_getaffinity"):  # macOS
        return
    threads = len(os.sched_getaffinity(0))
    base = onnxruntime.InferenceSession
    if threads >= (os.cpu_count() or threads) or hasattr(base, "_sam3_threads"):
        return

    class InferenceSession(base):
        _sam3_threads = threads

        def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
            if sess_options is None:
                sess_options = onnxruntime.SessionOptions()
            if sess_options.intra_op_num_threads == 0:
                sess_options.intra_op_num_threads = threads
            super().__init__(path_or_bytes, sess_options, *args, **kwargs)

    onnxruntime.InferenceSession = InferenceSession


class OsamProcessor:
    def __init__(self, client, confidence_threshold: float = 0.5, release: Optional[Callable[[], None]] = None):
        self._client = client
        self._release = release
        # Plain attribute: reconfigure() assigns it directly.
        self.confidence_threshold = confidence_threshold

    def close(self) -> None:
        """Drop this processor's use of the shared client. Safe to call twice."""
        with _LOCK:
            client, self._client = self._client, None
        if client is not None and self._release is not None:
            self._release()

    def set_image(self, pil) -> dict:
        return {"image": np.asarray(pil.convert("RGB"))}

    def set_text_prompt(self, label: str, state: dict) -> dict:
        image = state["image"]
        height, width = image.shape[:2]
        with _LOCK:
            if self._client is None:  # segment() on a closed client would load it again
                raise RuntimeError("this SAM3 processor was closed")
            annotations = self._client.segment(
                MODEL,
                image,
                texts=[label],
                score_threshold=self.confidence_threshold,
                # Every call: osam re-arms a 300 s unload timer otherwise.
                keep_alive=-1,
            )
        boxes, scores, masks = [], [], []
        for a in annotations:
            bb = a.bounding_box
            if bb is None:
                continue
            full = np.zeros((height, width), dtype=bool)
            if a.mask is not None:
                # osam crops each mask to its inclusive bounding box.
                full[bb.ymin : bb.ymax + 1, bb.xmin : bb.xmax + 1] = np.asarray(a.mask, dtype=bool)
            # continuous xyxy like Sam3Processor: right/bottom edge = last pixel + 1
            boxes.append([bb.xmin, bb.ymin, bb.xmax + 1, bb.ymax + 1])
            scores.append(a.score if a.score is not None else 1.0)
            masks.append(full)
        return {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            "scores": np.asarray(scores, dtype=np.float32),
            "masks": np.asarray(masks, dtype=bool).reshape(-1, height, width),
        }
