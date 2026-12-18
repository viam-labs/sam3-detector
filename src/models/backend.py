"""Resolve and validate the inference backend ("onnx" or "torch")."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Mapping, NamedTuple, Tuple

from viam.logging import getLogger

LOGGER = getLogger(__name__)

BACKENDS: Tuple[str, str] = ("onnx", "torch")


class BackendChoice(NamedTuple):
    name: str
    source: str  # "attribute" | "env" | "default"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def is_jetson() -> bool:
    return os.path.exists("/etc/nv_tegra_release")


def _invalid(value: Any) -> ValueError:
    return ValueError(f"backend must be 'onnx' or 'torch', got {value!r}")


def _parse(raw: str) -> str:
    name = raw.strip().lower()
    if name not in BACKENDS:
        raise _invalid(raw.strip() if raw.strip() else raw)
    return name


def _resolve(attrs: Mapping[str, Any]) -> BackendChoice:
    if "backend" in attrs:
        return BackendChoice(_parse(attrs["backend"].string_value), "attribute")
    env = os.environ.get("SAM3_BACKEND", "").strip()
    if env:
        return BackendChoice(_parse(env), "env")
    return BackendChoice("torch" if is_frozen() else "onnx", "default")


def validate_backend(attrs: Mapping[str, Any]) -> None:
    choice = _resolve(attrs)
    if choice.name == "onnx" and is_frozen():
        raise ValueError(
            "backend 'onnx' is not available in a PyInstaller build; use backend 'torch'"
        )


def resolve_backend(attrs: Mapping[str, Any]) -> BackendChoice:
    choice = _resolve(attrs)
    if choice.source == "env":
        LOGGER.warning(
            f'SAM3_BACKEND is deprecated; set the service attribute "backend": "{choice.name}" instead'
        )
    return choice


_IN_USE: Dict[str, str] = {}


def note_backend_in_use(resource: str, backend: str) -> None:
    before = len(set(_IN_USE.values()))
    _IN_USE[resource] = backend
    if before <= 1 and len(set(_IN_USE.values())) > 1:
        used = ", ".join(f"{r} ({b})" for r, b in sorted(_IN_USE.items()))
        LOGGER.warning(f"both runtimes are loaded in one process: {used}")


def forget_backend(resource: str) -> None:
    _IN_USE.pop(resource, None)
