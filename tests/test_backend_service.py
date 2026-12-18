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
from models.prepare import NotReadyError
from models.sam3 import Sam3


class _Str:
    def __init__(self, s):
        self.string_value = s
        self.number_value = 0
        self.bool_value = False


class FakePrep:
    made = []

    def __init__(self, backend, load):
        self.backend = backend
        self.load = load
        self.state = "installing"
        self.error = ""
        self.result = None
        self.starts = 0
        FakePrep.made.append(self)

    def start(self):
        self.starts += 1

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
            raise NotReadyError(
                f"SAM3 is still preparing the {self.backend} backend ({self.state}); check status"
            )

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
