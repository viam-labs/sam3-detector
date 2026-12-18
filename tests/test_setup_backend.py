"""setup.sh rebuilds .venv when SAM3_BACKEND changes (stub uv, no network)."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_UV = """#!/bin/sh
case "$1" in
  --version) echo "uv 0.9.0" ;;
  venv) mkdir -p .venv/bin && printf '#!/bin/sh\\n' > .venv/bin/python && chmod +x .venv/bin/python ;;
esac
"""


@pytest.fixture
def module_dir(tmp_path):
    for name in ("setup.sh", "detect_target.sh"):
        shutil.copy(ROOT / name, tmp_path / name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def setup(module_dir, backend):
    env = {**os.environ, "PATH": f"{module_dir / 'bin'}:{os.environ['PATH']}", "SAM3_BACKEND": backend}
    subprocess.run(["sh", "setup.sh"], cwd=module_dir, env=env, check=True, capture_output=True)


def test_switching_backend_recreates_the_venv(module_dir):
    venv = module_dir / ".venv"
    venv.mkdir()
    (venv / "torch-leftover").touch()  # a torch venv from before the marker existed

    setup(module_dir, "onnx")
    assert not (venv / "torch-leftover").exists()
    assert (venv / ".sam3-backend").read_text().strip() == "onnx"

    (venv / "onnx-package").touch()
    setup(module_dir, "onnx")
    assert (venv / "onnx-package").exists()  # same backend: venv reused
