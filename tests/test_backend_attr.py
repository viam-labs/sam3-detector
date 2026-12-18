"""backend attribute resolution and validation."""

import logging
import sys

import pytest

from models import backend as be


class _Num:
    def __init__(self, n):
        self.number_value = n
        self.string_value = ""
        self.bool_value = False


class _Str:
    def __init__(self, s):
        self.string_value = s
        self.number_value = 0
        self.bool_value = False


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("SAM3_BACKEND", raising=False)
    be._IN_USE.clear()


def test_default_is_onnx():
    assert be.resolve_backend({}) == be.BackendChoice("onnx", "default")


def test_attribute_wins_over_env(monkeypatch):
    monkeypatch.setenv("SAM3_BACKEND", "onnx")
    assert be.resolve_backend({"backend": _Str(" Torch ")}) == ("torch", "attribute")


def test_env_fallback_warns(monkeypatch, caplog):
    monkeypatch.setenv("SAM3_BACKEND", "torch")
    with caplog.at_level(logging.WARNING):
        assert be.resolve_backend({}) == ("torch", "env")
    assert '"backend": "torch"' in caplog.text


def test_invalid_value_is_rejected():
    with pytest.raises(ValueError, match="backend must be 'onnx' or 'torch', got 'onxx'"):
        be.validate_backend({"backend": _Str("onxx")})


@pytest.mark.parametrize("value", [_Num(1), _Str("")])
def test_non_string_backend_is_rejected(value):
    with pytest.raises(ValueError, match="backend must be 'onnx' or 'torch'"):
        be.validate_backend({"backend": value})


def test_invalid_env_is_rejected(monkeypatch):
    monkeypatch.setenv("SAM3_BACKEND", "onxx")
    with pytest.raises(ValueError):
        be.validate_backend({})


def test_frozen_defaults_to_torch_and_rejects_onnx(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert be.resolve_backend({}) == ("torch", "default")
    with pytest.raises(ValueError, match="PyInstaller"):
        be.validate_backend({"backend": _Str("onnx")})


def test_mixed_backends_warn(caplog):
    be.note_backend_in_use("a", "onnx")
    with caplog.at_level(logging.WARNING):
        be.note_backend_in_use("b", "torch")
    assert len(caplog.records) == 1
    assert "a" in caplog.text and "b" in caplog.text
    be.forget_backend("b")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        be.note_backend_in_use("c", "onnx")
    assert not caplog.records
