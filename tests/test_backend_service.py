"""Sam3 prepares its backend in the background and reads the result once ready."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from viam.components.camera import Camera

import models.backend as backend_mod
import models.sam3 as sam3_mod
import models.sam3_segments as seg_mod
from models.prepare import NotReadyError
from models.sam3 import Sam3
from models.sam3_segments import Sam3Segments


class _Str:
    def __init__(self, s):
        self.string_value = s
        self.number_value = 0
        self.bool_value = False


class FakePrep:
    made = []

    def __init__(self, backend, load, *, warm_up, release, after):
        self.warm_up, self.release, self.after = warm_up, release, after
        self.cancels = 0
        self.backend = backend
        self.load = load
        self.state = "installing"
        self.error = ""
        self.result = None
        self.starts = 0
        FakePrep.made.append(self)

    def start(self):
        self.starts += 1

    def cancel(self):
        self.cancels += 1

    def finish(self, result):
        self.result = result
        self.state = "ready"

    def fail(self, msg):
        self.error = msg
        self.state = "failed"

    def require_ready(self):
        if self.state == "failed":
            raise NotReadyError(f"SAM3 could not prepare the {self.backend} backend: {self.error}")
        if self.state != "ready":
            raise NotReadyError(f"SAM3 is still preparing the {self.backend} backend ({self.state}); check status")

    def status(self):
        return {"state": self.state, "error": self.error}


def _config(**extra):
    fields = {"camera_name": _Str("cam"), "label": _Str("cup")}
    fields.update({k: _Str(v) for k, v in extra.items()})
    return SimpleNamespace(
        name="svc",
        api="rdk:service:vision",
        attributes=SimpleNamespace(fields=fields),
        log_configuration=SimpleNamespace(level=""),
    )


@pytest.fixture
def svc(monkeypatch):
    FakePrep.made = []
    monkeypatch.delenv("SAM3_BACKEND", raising=False)
    monkeypatch.setattr(backend_mod, "is_frozen", lambda: False)
    monkeypatch.setattr(sam3_mod, "Preparation", FakePrep)
    monkeypatch.setattr(sam3_mod, "runtime_info", lambda b: {"onnxruntime_version": "x"})
    monkeypatch.setattr(sam3_mod, "viam_image_to_numpy", lambda img: np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(sam3_mod, "sam3_amp_context", lambda d, b: nullcontext())
    monkeypatch.setattr(sam3_mod, "detections_from_processor_state", lambda *a, **k: [])
    deps = {Camera.get_resource_name("cam"): object()}
    inst = Sam3.new(_config(), deps)
    inst.deps = deps
    yield inst
    asyncio.run(inst.close())


def _status(svc):
    return asyncio.run(svc.do_command({"command": "status"}))


def test_new_returns_before_preparation_finishes(svc):
    st = _status(svc)
    assert st["state"] == "installing"
    assert st["backend"] == "onnx"
    assert st["backend_source"] == "default"
    assert "onnxruntime_version" not in st
    assert FakePrep.made[0].starts == 1


def test_status_has_runtime_info_once_ready(svc):
    FakePrep.made[0].finish(("cpu", MagicMock(), None))
    assert _status(svc)["onnxruntime_version"] == "x"


def test_detection_raises_not_ready_while_preparing(svc):
    with pytest.raises(NotReadyError, match=r"still preparing the onnx backend \(installing\)"):
        asyncio.run(svc.get_detections(object()))


def test_detection_works_after_ready(svc):
    processor = MagicMock()
    FakePrep.made[0].finish(("cpu", processor, None))
    assert asyncio.run(svc.get_detections(object())) == []
    processor.set_image.assert_called_once()
    assert svc._use_video is False


def test_backend_switch_starts_new_preparation(svc):
    old = FakePrep.made[0]
    svc.reconfigure(_config(backend="torch"), svc.deps)
    new = FakePrep.made[1]
    assert (new.backend, new.starts) == ("torch", 1)
    old_processor, new_processor = MagicMock(), MagicMock()
    old.finish(("cpu", old_processor, None))  # a late finish of the old preparation
    with pytest.raises(NotReadyError):
        asyncio.run(svc.get_detections(object()))
    new.finish(("cpu", new_processor, None))
    asyncio.run(svc.get_detections(object()))
    new_processor.set_image.assert_called_once()
    old_processor.set_image.assert_not_called()
    assert _status(svc)["backend"] == "torch"


def test_dependency_reconfigure_keeps_preparation(svc):
    svc.reconfigure(_config(), {Camera.get_resource_name("cam"): object()})
    assert len(FakePrep.made) == 1
    assert FakePrep.made[0].starts == 1


def test_failed_preparation_retries_on_reconfigure(svc):
    FakePrep.made[0].fail("offline")
    with pytest.raises(NotReadyError, match="offline"):
        asyncio.run(svc.get_detections(object()))
    svc.reconfigure(_config(), svc.deps)
    assert len(FakePrep.made) == 2
    assert FakePrep.made[1].starts == 1


def test_close_forgets_backend(svc):
    assert "svc" in backend_mod._IN_USE
    asyncio.run(svc.close())
    assert "svc" not in backend_mod._IN_USE


def test_backend_switch_between_ready_check_and_lock_is_not_adopted(svc):
    old = FakePrep.made[0]
    old_processor = MagicMock()
    old.finish(("cpu", old_processor, None))

    def switching_require_ready():
        svc.reconfigure(_config(backend="torch"), svc.deps)  # lands before the lock is taken

    old.require_ready = switching_require_ready
    with pytest.raises(NotReadyError, match=r"still preparing the torch backend"):
        asyncio.run(svc.get_detections(object()))
    old_processor.set_image.assert_not_called()
    assert svc._processor is None


# --- Sam3Segments ---------------------------------------------------------


@pytest.fixture
def seg(monkeypatch):
    FakePrep.made = []
    monkeypatch.delenv("SAM3_BACKEND", raising=False)
    monkeypatch.setattr(backend_mod, "is_frozen", lambda: False)
    monkeypatch.setattr(seg_mod, "Preparation", FakePrep)
    monkeypatch.setattr(seg_mod, "runtime_info", lambda b: {"onnxruntime_version": "x"})
    monkeypatch.setattr(seg_mod, "viam_image_to_numpy", lambda img: np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(seg_mod, "sam3_amp_context", lambda d, b: nullcontext())
    monkeypatch.setattr(seg_mod, "detections_from_processor_state", lambda *a, **k: [])
    deps = {Camera.get_resource_name("cam"): object()}
    inst = Sam3Segments.new(_config(), deps)
    inst.deps = deps
    yield inst
    asyncio.run(inst.close())


def test_segments_new_returns_before_preparation_finishes(seg):
    st = _status(seg)
    assert st["state"] == "installing"
    assert st["backend"] == "onnx"
    assert st["backend_source"] == "default"
    assert "onnxruntime_version" not in st
    assert FakePrep.made[0].starts == 1


def test_segments_status_has_runtime_info_once_ready(seg):
    FakePrep.made[0].finish(("cpu", MagicMock()))
    st = _status(seg)
    assert st["onnxruntime_version"] == "x"
    assert st["device"] == "cpu"


def test_segments_detection_works_after_ready(seg):
    processor = MagicMock()
    FakePrep.made[0].finish(("cpu", processor))
    assert asyncio.run(seg.get_detections(object())) == []
    processor.set_image.assert_called_once()


def test_segments_backend_switch_starts_new_preparation(seg):
    old = FakePrep.made[0]
    seg.reconfigure(_config(backend="torch"), seg.deps)
    new = FakePrep.made[1]
    assert (new.backend, new.starts) == ("torch", 1)
    old_processor, new_processor = MagicMock(), MagicMock()
    old.finish(("cpu", old_processor))  # a late finish of the old preparation
    with pytest.raises(NotReadyError):
        asyncio.run(seg.get_detections(object()))
    new.finish(("cpu", new_processor))
    asyncio.run(seg.get_detections(object()))
    new_processor.set_image.assert_called_once()
    old_processor.set_image.assert_not_called()
    assert _status(seg)["backend"] == "torch"


def test_segments_dependency_reconfigure_keeps_preparation(seg):
    seg.reconfigure(_config(), {Camera.get_resource_name("cam"): object()})
    assert len(FakePrep.made) == 1
    assert FakePrep.made[0].starts == 1


def test_segments_failed_preparation_retries_on_reconfigure(seg):
    FakePrep.made[0].fail("offline")
    with pytest.raises(NotReadyError, match="offline"):
        asyncio.run(seg.get_detections(object()))
    seg.reconfigure(_config(), seg.deps)
    assert len(FakePrep.made) == 2
    assert FakePrep.made[1].starts == 1


def test_segments_close_forgets_backend(seg):
    assert "svc" in backend_mod._IN_USE
    asyncio.run(seg.close())
    assert "svc" not in backend_mod._IN_USE


def test_segments_calls_raise_not_ready_while_preparing(seg, monkeypatch):
    async def get_props(**kw):
        return SimpleNamespace(
            intrinsic_parameters=SimpleNamespace(focal_x_px=1.0, focal_y_px=1.0, center_x_px=0.0, center_y_px=0.0)
        )

    async def get_color_and_depth():
        return object(), np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4))

    seg._camera = SimpleNamespace(get_properties=get_props)
    monkeypatch.setattr(seg, "_get_color_and_depth", get_color_and_depth)
    pattern = r"still preparing the onnx backend \(installing\); check status"
    with pytest.raises(NotReadyError, match=pattern):
        asyncio.run(seg.get_object_point_clouds("cam"))
    with pytest.raises(NotReadyError, match=pattern):
        asyncio.run(seg.get_detections(object()))


def test_set_label_works_while_preparing(seg):
    out = asyncio.run(seg.do_command({"command": "set_label", "label": "cup"}))
    assert out == {"status": "label set to 'cup'"}
    st = _status(seg)
    assert st["label"] == "cup"
    assert st["state"] == "installing"


def test_status_device_comes_from_ready_preparation(svc):
    assert "device" not in _status(svc) and "use_video" not in _status(svc)
    FakePrep.made[0].finish(("cuda", MagicMock(), MagicMock()))
    st = _status(svc)  # no detection call yet
    assert (st["device"], st["use_video"]) == ("cuda", True)


def test_segments_status_device_comes_from_ready_preparation(seg):
    assert "device" not in _status(seg)
    FakePrep.made[0].finish(("cuda", MagicMock()))
    assert _status(seg)["device"] == "cuda"


def _missing_camera_deps_switch(service):
    with pytest.raises(KeyError):
        service.reconfigure(_config(backend="torch"), {})
    service.reconfigure(_config(backend="torch"), service.deps)
    assert FakePrep.made[-1].backend == "torch"
    assert FakePrep.made[-1].starts == 1


def test_failed_backend_switch_is_retried_on_next_reconfigure(svc):
    _missing_camera_deps_switch(svc)


def test_segments_failed_backend_switch_is_retried_on_next_reconfigure(seg):
    _missing_camera_deps_switch(seg)


def _switch_during_decode(service, mod, monkeypatch, result):
    """The switch lands after the ready check, while the image decodes."""
    old_processor = result[1]
    FakePrep.made[0].finish(result)

    def decode(img):
        service.reconfigure(_config(backend="torch"), service.deps)
        return np.zeros((4, 4, 3), np.uint8)

    monkeypatch.setattr(mod, "viam_image_to_numpy", decode)
    with pytest.raises(NotReadyError, match="still preparing the torch backend"):
        asyncio.run(service.get_detections(object()))
    old_processor.set_image.assert_not_called()


def test_backend_switch_during_decode(svc, monkeypatch):
    _switch_during_decode(svc, sam3_mod, monkeypatch, ("cpu", MagicMock(), None))
    assert svc._frame_count == 0  # the old frame is not in the new tracking window


def test_segments_backend_switch_during_decode(seg, monkeypatch):
    _switch_during_decode(seg, seg_mod, monkeypatch, ("cpu", MagicMock()))


@pytest.mark.parametrize("name", ["svc", "seg"])
def test_switch_and_close_cancel_the_preparation(name, request):
    service = request.getfixturevalue(name)
    service.reconfigure(_config(backend="torch"), service.deps)
    old, new = FakePrep.made
    assert (old.cancels, new.cancels) == (1, 0)
    assert new.after is old
    asyncio.run(service.close())
    assert new.cancels == 1


@pytest.mark.parametrize("name", ["svc", "seg"])
def test_release_closes_the_processor_and_drops_it(name, request):
    service = request.getfixturevalue(name)
    processor = MagicMock()
    models = ("cpu", processor, None) if name == "svc" else ("cpu", processor)
    prep = FakePrep.made[0]
    prep.finish(models)
    asyncio.run(service.get_detections(object()))
    assert service._processor is processor
    prep.release(models)
    processor.close.assert_called_once()
    assert service._processor is None
