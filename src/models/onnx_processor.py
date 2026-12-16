"""SAM3 on ONNX Runtime via osam, shaped like sam3's Sam3Processor.

Both vision services only call `set_image` then `set_text_prompt` and read
`boxes` / `scores` / `masks` from the returned dict, so this stand-in is all
the ONNX backend needs. No torch or sam3 imports.
"""

from __future__ import annotations

import functools
import threading

import numpy as np

MODEL = "sam3"

# ponytail: one lock serializes sam3 + sam3-segments on the shared model;
# fine for a prototype, revisit if two services need concurrent throughput.
_LOCK = threading.Lock()


@functools.cache
def get_client(device: str):
    """One in-process osam runtime per device, shared by both services."""
    import onnxruntime
    import osam
    from loguru import logger

    # osam logs per-frame DEBUG lines and onnxruntime logs graph-optimizer
    # warnings at load; viam-server forwards stderr at error level.
    logger.disable("osam")
    onnxruntime.set_default_logger_severity(3)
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


class OsamProcessor:
    def __init__(self, client, confidence_threshold: float = 0.5):
        self._client = client
        # Plain attribute: reconfigure() assigns it directly.
        self.confidence_threshold = confidence_threshold

    def set_image(self, pil) -> dict:
        return {"image": np.asarray(pil.convert("RGB"))}

    def set_text_prompt(self, label: str, state: dict) -> dict:
        image = state["image"]
        height, width = image.shape[:2]
        with _LOCK:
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
