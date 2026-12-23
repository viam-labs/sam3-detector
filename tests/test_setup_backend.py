"""setup.sh base|onnx|torch: shared base first, backends on demand (stub uv, no network)."""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_UV = """#!/bin/sh
echo "$*" >> "$PWD/uv.log"
case "$1" in
  --version) echo "uv 0.9.0" ;;
  venv) for v; do :; done; mkdir -p "$v/bin" && printf '#!/bin/sh\\necho "STARTED $0 $*"\\n' > "$v/bin/python" && chmod +x "$v/bin/python"; touch "$v/pyvenv.cfg" ;;
  pip)
    if [ -n "$FAKE_UV_INSTALL_FAIL" ]; then exit 1; fi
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
        "run.sh",
        "load_hf_env.sh",
        "module_paths.sh",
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
    return run_script(module_dir, "setup.sh", mode, check=check, **extra_env)


def run_script(module_dir, *cmd, check=True, **extra_env):
    env = {**os.environ, "PATH": f"{module_dir / 'bin'}:{os.environ['PATH']}", **extra_env}
    if "VIAM_MODULE_DATA" not in extra_env:
        env.pop("VIAM_MODULE_DATA", None)
    return subprocess.run(["sh", *cmd], cwd=module_dir, env=env, check=check, capture_output=True, text=True)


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


@pytest.fixture
def data_dir(module_dir, tmp_path_factory):
    (module_dir / "src").mkdir()
    # Not created: first_run.sh can run before viam-server makes it. The space
    # catches unquoted paths.
    return tmp_path_factory.mktemp("viam") / "module data"


def venvs(data_dir):
    return sorted(data_dir.glob("venv-*"))


def test_module_data_holds_the_venv(module_dir, data_dir):
    setup(module_dir, "base", VIAM_MODULE_DATA=str(data_dir))
    setup(module_dir, "onnx", VIAM_MODULE_DATA=str(data_dir))
    assert not (module_dir / ".venv").exists()
    (venv,) = venvs(data_dir)
    out = run_script(module_dir, "run.sh", "sock", VIAM_MODULE_DATA=str(data_dir)).stdout
    assert out == f"STARTED {venv}/bin/python main.py sock\n"  # started without a rebuild


def test_run_rebuilds_missing_or_half_built_venv(module_dir, data_dir):
    env = {"VIAM_MODULE_DATA": str(data_dir)}
    failed = run_script(module_dir, "run.sh", check=False, FAKE_UV_INSTALL_FAIL="1", **env)
    assert failed.returncode == 1
    assert "STARTED" not in failed.stdout
    (venv,) = venvs(data_dir)
    assert (venv / "bin/python").exists()  # half-built: python but no packages
    assert "STARTED" in run_script(module_dir, "run.sh", **env).stdout
    assert (venv / ".base-ready").exists()


def test_new_dependencies_get_a_new_venv_and_run_removes_the_old(module_dir, data_dir):
    env = {"VIAM_MODULE_DATA": str(data_dir)}
    run_script(module_dir, "run.sh", **env)
    (old,) = venvs(data_dir)
    (data_dir / "checkpoints").mkdir()
    with (module_dir / "requirements-onnx.txt").open("a") as fh:
        fh.write("# changed\n")
    setup(module_dir, "base", **env)
    assert len(venvs(data_dir)) == 2  # the old version may still be running from its venv
    run_script(module_dir, "run.sh", **env)
    (new,) = venvs(data_dir)
    assert new != old
    assert (data_dir / "checkpoints").is_dir()


def test_python_without_pyvenv_cfg_is_recreated(module_dir, data_dir):
    """`uv venv` writes bin/python first; a kill there must not wedge every start."""
    env = {"VIAM_MODULE_DATA": str(data_dir)}
    setup(module_dir, "base", **env)
    (venv,) = venvs(data_dir)
    (venv / ".base-ready").unlink()
    (venv / "pyvenv.cfg").unlink()
    for _ in range(2):
        assert "STARTED" in run_script(module_dir, "run.sh", **env).stdout
        assert (venv / "pyvenv.cfg").exists()
    assert uv_log(module_dir).count("venv --python") == 2


def test_old_version_restarting_keeps_the_venv_being_installed(module_dir, data_dir):
    env = {"VIAM_MODULE_DATA": str(data_dir)}
    run_script(module_dir, "run.sh", **env)  # version A is active
    (a,) = venvs(data_dir)
    requirements = module_dir / "requirements-onnx.txt"
    original = requirements.read_text()
    requirements.write_text(original + "# B\n")
    setup(module_dir, "base", **env)  # B's first_run.sh
    (data_dir / "venv-notes").mkdir()
    requirements.write_text(original)
    run_script(module_dir, "run.sh", **env)  # A crashed and restarts
    assert len(venvs(data_dir)) == 3
    requirements.write_text(original + "# B\n")
    run_script(module_dir, "run.sh", **env)  # B takes over
    assert not a.exists()
    assert (data_dir / "venv-notes").is_dir()
    assert len(venvs(data_dir)) == 2


def test_build_target_gets_its_own_venv(module_dir, data_dir):
    for target in ("linux-cpu", "linux-cuda", "linux-cpu"):
        setup(module_dir, "base", VIAM_MODULE_DATA=str(data_dir), SAM3_BUILD_TARGET=target)
    assert len(venvs(data_dir)) == 2


FAKE_HUB = """
import os, shutil
def whoami(): return "me"
def hf_hub_download(repo, name, token=None): return os.environ["FAKE_WEIGHTS"]
_replace, _copy = os.replace, shutil.copy
def replace(src, dst):
    # Another process starts its own download just before this one publishes.
    with open(dst + ".tmp", "w") as fh: fh.write("cut")
    _replace(src, dst)
def copy(src, dst):
    if os.environ.get("FAKE_COPY_FAIL"):
        with open(dst, "w") as fh: fh.write("cut")
        raise OSError("disk full")
    return _copy(src, dst)
os.replace, shutil.copy = replace, copy
"""


def test_download_publishes_only_its_own_complete_copy(module_dir, data_dir):
    shutil.copy(ROOT / "download_checkpoint.sh", module_dir)
    hub = module_dir / "fake/huggingface_hub"
    hub.mkdir(parents=True)
    (hub / "__init__.py").write_text(FAKE_HUB)
    (hub / "errors.py").write_text("class LocalTokenNotFoundError(Exception): pass\n")
    weights = module_dir / "weights"
    weights.write_text("complete")
    env = {
        "VIAM_MODULE_DATA": str(data_dir),
        "FAKE_WEIGHTS": str(weights),
        "PYTHONPATH": str(module_dir / "fake"),
        "HF_TOKEN": "x",
    }
    setup(module_dir, "base", **env)
    (venv,) = venvs(data_dir)
    (venv / "bin/python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    checkpoints = data_dir / "checkpoints"

    failed = run_script(module_dir, "download_checkpoint.sh", check=False, FAKE_COPY_FAIL="1", **env)
    assert "disk full" in failed.stderr
    assert list(checkpoints.iterdir()) == []

    stale = checkpoints / "sam3.pt.killed.tmp"
    stale.touch()
    os.utime(stale, (0, 0))
    run_script(module_dir, "download_checkpoint.sh", **env)
    assert (checkpoints / "sam3.pt").read_text() == "complete"
    assert not stale.exists()


def test_run_without_module_data_uses_the_checkout(module_dir, data_dir):
    out = run_script(module_dir, "run.sh").stdout
    assert f"STARTED {module_dir}/.venv/bin/python main.py" in out


def test_source_tarball_ships_module_paths():
    assert "module_paths.sh" in (ROOT / "build.sh").read_text()
