"""setup.sh base|onnx|torch: shared base first, backends on demand (stub uv, no network)."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_UV = """#!/bin/sh
echo "$*" >> "$PWD/uv.log"
case "$1" in
  --version) echo "uv 0.9.0" ;;
  venv) mkdir -p .venv/bin && printf '#!/bin/sh\\n' > .venv/bin/python && chmod +x .venv/bin/python ;;
  pip)
    if [ "$2" = "freeze" ]; then [ -z "$FAKE_UV_FREEZE_FAIL" ] || exit 1; printf 'numpy==1.26.4\\nPillow==11.0.0\\nosam==0.12.2\\n'; fi
    while [ $# -gt 0 ]; do
      if [ "$1" = "--constraint" ]; then cp "$2" "$PWD/constraints.seen"; fi
      shift
    done
    ;;
esac
"""


@pytest.fixture
def module_dir(tmp_path):
    for name in (
        "setup.sh",
        "detect_target.sh",
        "requirements-base.txt",
        "requirements-onnx.txt",
        "requirements-torch.txt",
    ):
        shutil.copy(ROOT / name, tmp_path / name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def setup(module_dir, mode, check=True, **extra_env):
    env = {**os.environ, "PATH": f"{module_dir / 'bin'}:{os.environ['PATH']}", **extra_env}
    return subprocess.run(
        ["sh", "setup.sh", mode], cwd=module_dir, env=env, check=check, capture_output=True, text=True
    )


def uv_log(module_dir):
    return (module_dir / "uv.log").read_text()


def test_base_creates_venv_and_installs_base(module_dir):
    setup(module_dir, "base")
    assert (module_dir / ".venv/bin/python").exists()
    assert "pip install -r requirements-base.txt" in uv_log(module_dir)


def test_backend_install_pins_installed_base_packages(module_dir):
    setup(module_dir, "base")
    setup(module_dir, "onnx")
    assert "pip install -r requirements-onnx.txt" in uv_log(module_dir)
    seen = (module_dir / "constraints.seen").read_text()
    assert "numpy==1.26.4" in seen
    assert "Pillow==11.0.0" in seen
    assert "osam" not in seen


def test_backend_install_keeps_existing_venv(module_dir):
    setup(module_dir, "base")
    (module_dir / ".venv/keep").touch()
    setup(module_dir, "onnx")
    setup(module_dir, "torch")
    assert (module_dir / ".venv/keep").exists()
    assert not (module_dir / ".venv/.sam3-backend").exists()


def test_torch_refused_on_jetson(module_dir):
    setup(module_dir, "base")
    jetson = module_dir / "nv_tegra_release"
    jetson.touch()
    result = setup(module_dir, "torch", check=False, SAM3_JETSON_RELEASE_FILE=str(jetson))
    assert result.returncode != 0
    assert "use backend: onnx" in result.stderr
    assert "requirements-torch.txt" not in uv_log(module_dir)


def test_backend_install_fails_when_base_versions_unreadable(module_dir):
    setup(module_dir, "base")
    result = setup(module_dir, "onnx", check=False, FAKE_UV_FREEZE_FAIL="1")
    assert result.returncode != 0
    assert "pip install -r requirements-onnx.txt" not in uv_log(module_dir)


def test_pyinstaller_build_finds_bootstrapped_uv(module_dir):
    """setup.sh installs uv under ~/.local/bin and can only change its own PATH."""
    home = module_dir / "home"
    (home / ".local/bin").mkdir(parents=True)
    shutil.copy(ROOT / "build.sh", module_dir / "build.sh")
    # Stands in for setup.sh bootstrapping uv; the build then stops at the
    # torch flavor check, after the step under test.
    (module_dir / "setup.sh").write_text(f'#!/bin/sh\ncp "{module_dir}/bin/uv" "$HOME/.local/bin/uv"\n')
    (module_dir / "setup.sh").chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": "/usr/bin:/bin", "SAM3_BUILD_TARGET": "linux-cpu"}
    subprocess.run(["sh", "build.sh", "--bundle"], cwd=module_dir, env=env, capture_output=True, text=True)
    assert "pip install pyinstaller" in uv_log(module_dir)
