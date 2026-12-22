"""OsamProcessor: osam annotations → the Sam3Processor state dict."""

from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from models.boxes import detections_from_processor_state
from models.onnx_processor import OsamProcessor

W, H = 12, 10


class FakeClient:
    def __init__(self, annotations):
        self.annotations = annotations
        self.calls = []

    def segment(self, model, image, **kwargs):
        self.calls.append((model, image.shape, kwargs))
        return self.annotations


def ann(xmin, ymin, xmax, ymax, score):
    """osam masks are cropped to the inclusive bounding box."""
    return NS(
        bounding_box=NS(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax),
        score=score,
        mask=np.ones((ymax - ymin + 1, xmax - xmin + 1), dtype=bool),
    )


def run(annotations, threshold=0.5):
    client = FakeClient(annotations)
    proc = OsamProcessor(client, confidence_threshold=threshold)
    state = proc.set_text_prompt("cup", proc.set_image(Image.new("RGB", (W, H))))
    return client, proc, state


def test_boxes_scores_and_full_frame_masks():
    _, _, state = run([ann(2, 3, 5, 6, 0.9)])
    np.testing.assert_array_equal(state["boxes"], [[2, 3, 6, 7]])
    np.testing.assert_allclose(state["scores"], [0.9])
    assert state["masks"].shape == (1, H, W)
    assert state["masks"].dtype == bool
    assert state["masks"][0, 3:7, 2:6].all()
    assert state["masks"].sum() == 16


def test_box_touching_right_bottom_edges():
    _, _, state = run([ann(8, 7, W - 1, H - 1, 0.8)])
    assert state["masks"][0, H - 1, W - 1]
    assert state["masks"].sum() == 4 * 3


def test_empty_result_shapes():
    _, _, state = run([])
    assert state["boxes"].shape == (0, 4)
    assert state["scores"].shape == (0,)
    assert state["masks"].shape == (0, H, W)


def test_skips_annotation_without_box():
    _, _, state = run([NS(bounding_box=None, score=0.9, mask=None)])
    assert state["boxes"].shape == (0, 4)


def test_forwards_prompt_threshold_and_keep_alive():
    client, proc, _ = run([], threshold=0.5)
    model, shape, kwargs = client.calls[0]
    assert model == "sam3"
    assert shape == (H, W, 3)
    assert kwargs == {"texts": ["cup"], "score_threshold": 0.5, "keep_alive": -1}

    proc.confidence_threshold = 0.8
    proc.set_text_prompt("cup", proc.set_image(Image.new("RGB", (W, H))))
    assert client.calls[1][2]["score_threshold"] == 0.8


def test_state_feeds_existing_detection_parser():
    _, _, state = run([ann(2, 3, 5, 6, 0.9)])
    (det,) = detections_from_processor_state(state, "cup", min_score=0.5)
    assert (det.x_min, det.y_min, det.x_max, det.y_max) == (2, 3, 6, 7)
    assert det.class_name == "cup"
    assert abs(det.confidence - 0.9) < 1e-6


def test_one_pixel_wide_object_is_kept():
    _, _, state = run([ann(4, 2, 4, 5, 0.9)])
    (det,) = detections_from_processor_state(state, "cup", min_score=0.5)
    assert (det.x_min, det.x_max) == (4, 5)


# --- get_client: error classification and log quieting ---------------------


def _install_fakes(monkeypatch, load_exc):
    import sys
    import types

    from models.onnx_processor import get_client

    class NotPulledError(Exception):
        pass

    disabled = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def load(self, model, **kwargs):
            if load_exc is not None:
                raise (NotPulledError("not pulled") if load_exc == "notpulled" else load_exc)

    osam = types.ModuleType("osam")
    osam.Client = Client
    osam.types = types.ModuleType("osam.types")
    osam.types.NotPulledError = NotPulledError
    loguru = types.ModuleType("loguru")
    loguru.logger = types.SimpleNamespace(disable=disabled.append)
    monkeypatch.setitem(sys.modules, "osam", osam)
    monkeypatch.setitem(sys.modules, "osam.types", osam.types)
    monkeypatch.setitem(sys.modules, "loguru", loguru)
    ort = types.ModuleType("onnxruntime")
    ort.set_default_logger_severity = lambda level: disabled.append(("ort", level))

    class SessionOptions:
        intra_op_num_threads = 0

    class InferenceSession:
        def __init__(self, path_or_bytes, sess_options=None, providers=None):
            self.options, self.providers = sess_options, providers

    ort.SessionOptions = SessionOptions
    ort.InferenceSession = InferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    get_client.cache_clear()
    return get_client, disabled


def test_get_client_not_pulled_points_at_first_run(monkeypatch):
    import pytest

    get_client, _ = _install_fakes(monkeypatch, "notpulled")
    try:
        with pytest.raises(RuntimeError) as ei:
            get_client("cpu")
    finally:
        get_client.cache_clear()
    assert "osam pull sam3 --device cpu" in str(ei.value)
    assert ".first_run_succeeded" in str(ei.value)


def test_get_client_other_failure_points_at_cuda(monkeypatch):
    import pytest

    get_client, _ = _install_fakes(monkeypatch, RuntimeError("CUDAExecutionProvider failed"))
    try:
        with pytest.raises(RuntimeError) as ei:
            get_client("cuda")
    finally:
        get_client.cache_clear()
    msg = str(ei.value)
    assert "CUDAExecutionProvider failed" in msg
    assert "LD_LIBRARY_PATH" in msg and "driver" in msg
    assert ".first_run_succeeded" not in msg


def test_get_client_success_quiets_osam_logs(monkeypatch):
    get_client, disabled = _install_fakes(monkeypatch, None)
    try:
        client = get_client("cpu")
    finally:
        get_client.cache_clear()
    assert client is not None
    # osam DEBUG lines and onnxruntime graph-optimizer warnings both reach
    # viam-server's stderr, which logs them at error level.
    assert disabled == ["osam", ("ort", 3)]


def _client_with_cpus(monkeypatch, allowed, host):
    import os

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(allowed)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: host)
    get_client, _ = _install_fakes(monkeypatch, None)
    try:
        get_client("cuda")
    finally:
        get_client.cache_clear()
    import sys

    return sys.modules["onnxruntime"]


def test_threads_match_cpuset_smaller_than_host(monkeypatch):
    ort = _client_with_cpus(monkeypatch, allowed=3, host=14)
    # osam passes its own options; the NMS session passes none.
    assert ort.InferenceSession("m", ort.SessionOptions(), providers=["x"]).options.intra_op_num_threads == 3
    assert ort.InferenceSession("nms").options.intra_op_num_threads == 3
    explicit = ort.SessionOptions()
    explicit.intra_op_num_threads = 1
    assert ort.InferenceSession("m", explicit).options.intra_op_num_threads == 1
    assert ort.InferenceSession("m", providers=["x"]).providers == ["x"]


def test_threads_left_alone_when_all_cpus_allowed(monkeypatch):
    ort = _client_with_cpus(monkeypatch, allowed=14, host=14)
    assert ort.InferenceSession("m").options is None
