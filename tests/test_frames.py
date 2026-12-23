"""Frame directories left by a process that exited without closing its services."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from models import frames

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def tmp(tmp_path, monkeypatch):
    """A private temp directory and module data directory."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("VIAM_MODULE_DATA", "/data/sam3-detector")
    monkeypatch.setattr(frames, "_own", set())
    return tmp_path


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def frame_dir(tmp: Path, pid: int, key=None) -> Path:
    path = tmp / f"{frames.PREFIX}{key or frames._instance_key()}_{pid}_abc123"
    path.mkdir()
    (path / "0.jpg").write_bytes(b"frame")
    return path


def test_directories_of_an_exited_process_are_removed(tmp):
    left_behind = [frame_dir(tmp, dead_pid()), frame_dir(tmp, dead_pid())]

    assert frames.remove_abandoned_frame_dirs() == 2
    assert not any(path.exists() for path in left_behind)


def test_directories_of_this_process_are_kept(tmp):
    mine = Path(frames.new_frame_dir())
    (mine / "0.jpg").write_bytes(b"frame")

    assert frames.remove_abandoned_frame_dirs() == 0
    assert (mine / "0.jpg").exists()


def test_directory_from_an_earlier_process_with_this_process_id_is_removed(tmp):
    reused = frame_dir(tmp, os.getpid())

    assert frames.remove_abandoned_frame_dirs() == 1
    assert not reused.exists()


def test_directories_of_a_running_process_are_kept(tmp):
    running = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        theirs = frame_dir(tmp, running.pid)
        assert frames.remove_abandoned_frame_dirs() == 0
        assert theirs.exists()
    finally:
        running.kill()
        running.wait()


def test_directories_of_another_module_instance_are_kept(tmp, monkeypatch):
    other = frame_dir(tmp, dead_pid())
    monkeypatch.setenv("VIAM_MODULE_DATA", "/data/another-sam3-detector")

    assert frames.remove_abandoned_frame_dirs() == 0
    assert other.exists()


def test_unrelated_entries_are_kept(tmp):
    old_style = tmp / f"{frames.PREFIX}k3j2h1"
    old_style.mkdir()
    a_file = tmp / f"{frames.PREFIX}{frames._instance_key()}_{dead_pid()}_file"
    a_file.write_bytes(b"not a directory")

    assert frames.remove_abandoned_frame_dirs() == 0
    assert old_style.exists() and a_file.exists()


def test_frames_of_a_process_that_exited_without_cleanup_are_removed_on_the_next_start(tmp):
    """The restart path uses os._exit, which skips Sam3.close()."""
    script = (
        "import os, sys\n"
        "from models import frames\n"
        "path = frames.new_frame_dir()\n"
        "for i in range(3):\n"
        "    open(os.path.join(path, f'{i}.jpg'), 'wb').write(b'frame')\n"
        "print(path, flush=True)\n"
        "os._exit(1)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC), "TMPDIR": str(tmp)}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 1, proc.stderr
    left_behind = Path(proc.stdout.strip())
    assert sorted(p.name for p in left_behind.iterdir()) == ["0.jpg", "1.jpg", "2.jpg"]

    assert frames.remove_abandoned_frame_dirs() == 1
    assert not left_behind.exists()
