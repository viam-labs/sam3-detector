"""Load SAM3 image and video models onto the selected device.

The upstream `Sam3VideoPredictor` always calls `.cuda()`, which breaks CPU/MPS
fallback. We wrap `Sam3BasePredictor` and `build_sam3_video_model` so the same
GPU detection path as sam2-detector (cuda / mps / cpu) works here.

Weights are loaded once per process and shared by every resource. A machine
with a left and a right segmenter would otherwise hold two identical copies of
a multi-GB model on the same GPU.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

from viam.logging import getLogger

from models.accelerator import accelerator_guard
from models.common import (
    backend,
    resolve_checkpoint_path,
    sam3_amp_context,
    select_device,
    wrap_checkpoint_error,
    wrap_model_build_error,
)

LOGGER = getLogger(__name__)


# Keyed by device. Never unloaded: the weights live as long as the process.
_image_models: Dict[str, Any] = {}
_video_predictors: Dict[str, "DeviceAwareSam3VideoPredictor"] = {}


def _shared_image_model(device: str):
    """Return the SAM3 image model for `device`, loading it on first use."""
    with accelerator_guard():
        model = _image_models.get(device)
        if model is not None:
            LOGGER.debug(f"Reusing the SAM3 image model already loaded on {device}")
            return model

        from sam3.model_builder import build_sam3_image_model

        checkpoint_path = resolve_checkpoint_path()
        LOGGER.debug(f"Loading SAM3 image model (checkpoint={checkpoint_path}) on {device}")
        try:
            model = build_sam3_image_model(
                checkpoint_path=checkpoint_path,
                load_from_HF=False,
                device=device,
                eval_mode=True,
                enable_segmentation=True,
            )
        except Exception as err:
            raise wrap_model_build_error(err, device) from err
        _image_models[device] = model
        return model


def load_image_processor(device: str, confidence_threshold: float = 0.5):
    """Build a Sam3Processor on `device` around the shared SAM3 image model, or
    an OsamProcessor (ONNX Runtime via osam) when SAM3_BACKEND=onnx.

    The processor is per resource because it holds that resource's confidence
    threshold. Only the weights behind it are shared.
    """
    if backend() == "onnx":
        from models.onnx_processor import OsamProcessor, get_client

        return OsamProcessor(get_client(device), confidence_threshold=confidence_threshold)

    from sam3.model.sam3_image_processor import Sam3Processor

    with accelerator_guard():
        return Sam3Processor(
            _shared_image_model(device),
            device=device,
            confidence_threshold=confidence_threshold,
        )


class DeviceAwareSam3VideoPredictor:
    """Video predictor that honors cuda / mps / cpu instead of forcing CUDA.

    Request API matches the official predictor: `handle_request` /
    `handle_stream_request` with start_session, add_prompt, propagate_in_video,
    reset_session, close_session.
    """

    def __init__(self, device: str):
        from sam3.model.sam3_base_predictor import Sam3BasePredictor
        from sam3.model_builder import build_sam3_video_model

        checkpoint_path = resolve_checkpoint_path()
        LOGGER.debug(
            f"Loading SAM3 video model (checkpoint={checkpoint_path}) on {device}"
        )
        self.device = device
        self._base = Sam3BasePredictor()
        self._base.async_loading_frames = False
        self._base.video_loader_type = "cv2"
        try:
            self._base.model = build_sam3_video_model(
                checkpoint_path=checkpoint_path,
                load_from_HF=False,
                device=device,
            ).eval()
        except Exception as err:
            raise wrap_checkpoint_error(err) from err
        # Expose session bookkeeping used by Sam3BasePredictor helpers.
        self._all_inference_states = self._base._all_inference_states

    def handle_request(self, request: dict) -> dict:
        request_type = request.get("type")
        if request_type == "add_prompt":
            return self._add_prompt(request)
        return self._base.handle_request(request)

    def handle_stream_request(self, request: dict):
        with sam3_amp_context(self.device):
            yield from self._base.handle_stream_request(request)

    def _add_prompt(self, request: dict) -> dict:
        """Same as Sam3BasePredictor.add_prompt, with device-aware autocast."""
        import torch

        session = self._base._get_session(request["session_id"])
        inference_state = session["state"]
        self._base._extend_expiration_time(session)

        text = request.get("text", None)
        points = request.get("points", None)
        point_labels = request.get("point_labels", None)
        bounding_boxes = request.get("bounding_boxes", None)
        bounding_box_labels = request.get("bounding_box_labels", None)

        if points is not None and not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
        if point_labels is not None and not isinstance(point_labels, torch.Tensor):
            point_labels = torch.tensor(point_labels, dtype=torch.int32)
        if bounding_boxes is not None and not isinstance(bounding_boxes, torch.Tensor):
            bounding_boxes = torch.tensor(bounding_boxes, dtype=torch.float32)
        if bounding_box_labels is not None and not isinstance(
            bounding_box_labels, torch.Tensor
        ):
            bounding_box_labels = torch.tensor(bounding_box_labels, dtype=torch.int32)

        kwargs = dict(
            inference_state=inference_state,
            frame_idx=request["frame_index"],
            text_str=text,
            points=points,
            point_labels=point_labels,
            clear_old_points=request.get("clear_old_points", True),
            boxes_xywh=bounding_boxes,
            box_labels=bounding_box_labels,
            clear_old_boxes=request.get("clear_old_boxes", True),
            output_prob_thresh=request.get("output_prob_thresh", 0.5),
            rel_coordinates=request.get("rel_coordinates", True),
        )
        if request.get("obj_id") is not None:
            kwargs["obj_id"] = request["obj_id"]

        sig = inspect.signature(self._base.model.add_prompt)
        valid_params = set(sig.parameters.keys())
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}

        with torch.inference_mode():
            with sam3_amp_context(self.device):
                frame_idx, outputs = self._base.model.add_prompt(**filtered_kwargs)
        return {"frame_index": frame_idx, "outputs": outputs}


def load_video_predictor(device: str) -> Optional[Any]:
    """Return the video predictor for `device`, loading it on first use.

    One predictor serves every resource: each propagation runs in its own
    session, and `accelerator_guard` keeps sessions from interleaving.

    The official video I/O path still calls `.cuda()` in places despite the
    wrapper, so this can raise on mps/cpu; callers should fall back to the
    image processor if it does. A failed load is not cached.
    """
    with accelerator_guard():
        predictor = _video_predictors.get(device)
        if predictor is None:
            predictor = DeviceAwareSam3VideoPredictor(device=device)
            _video_predictors[device] = predictor
        else:
            LOGGER.debug(f"Reusing the SAM3 video model already loaded on {device}")
        return predictor


def video_predictor_supported(device: str) -> bool:
    """SAM3's video I/O still contains `.cuda()` calls unless frames are
    offloaded. We enable the video path on CUDA; image-processor fallback
    everywhere else (including MPS).
    """
    return device == "cuda" and backend() == "torch"


# Re-export so callers can `from models.loader import select_device`.
__all__ = [
    "load_image_processor",
    "load_video_predictor",
    "video_predictor_supported",
    "select_device",
]
