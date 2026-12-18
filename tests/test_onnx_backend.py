"""ONNX backend helpers in models.common — no torch, no onnxruntime needed."""

import sys
import types
from contextlib import nullcontext

import pytest

from models import common


@pytest.fixture
def fake_ort(monkeypatch):
    """Install a stub onnxruntime whose providers the test controls."""
    ort = types.ModuleType("onnxruntime")
    ort.__version__ = "0.0-test"
    ort.providers = ["CPUExecutionProvider"]
    ort.get_available_providers = lambda: list(ort.providers)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return ort


def test_onnx_device_cuda_needs_provider_and_device_node(monkeypatch, fake_ort):
    fake_ort.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(common.os.path, "exists", lambda p: p == "/dev/nvidiactl")
    assert common.onnx_device() == "cuda"


def test_onnx_device_cpu_when_no_nvidia_device(monkeypatch, fake_ort):
    # onnxruntime-gpu lists the CUDA provider even on GPU-less hosts.
    fake_ort.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(common.os.path, "exists", lambda p: False)
    assert common.onnx_device() == "cpu"


def test_onnx_device_cpu_without_cuda_provider(monkeypatch, fake_ort):
    monkeypatch.setattr(common.os.path, "exists", lambda p: True)
    assert common.onnx_device() == "cpu"


def test_select_device_onnx(fake_ort):
    assert common.select_device("onnx") == "cpu"


def test_amp_context_is_null_under_onnx():
    assert isinstance(common.sam3_amp_context("cuda", "onnx"), nullcontext)


def test_runtime_info_onnx(fake_ort):
    info = common.runtime_info("onnx")
    assert info["backend"] == "onnx"
    assert info["onnxruntime_version"] == "0.0-test"
    assert info["providers"] == "CPUExecutionProvider"
    assert "osam_version" in info
    # Status merges runtime_info() last, so this replaces "facebook/sam3".
    assert info["model_name"] == "osam:sam3"
