import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from models import common, prepare
from models.prepare import NotReadyError, Preparation, PreparationError


def _noop_weights(b, d):
    return None


def _prep(load=lambda d: d, backend="onnx", **kw):
    kw.setdefault("installed", lambda b: True)
    kw.setdefault("weights", _noop_weights)
    kw.setdefault("device", lambda b: "fakedev")
    return Preparation(backend, load, **kw)


def run(p):
    p.start()
    assert p.wait(10)


def test_states_in_order():
    states = []
    holder = {}

    def rec(*a):
        states.append(holder["p"].state)

    p = _prep(
        load=lambda d: (rec(), ("loaded", d))[1],
        installed=lambda b: False,
        install=rec,
        weights=rec,
    )
    holder["p"] = p
    assert p.state == "installing"
    run(p)
    assert states == ["installing", "downloading weights", "loading"]
    assert p.state == "ready"
    assert p.result == ("loaded", "fakedev")
    assert p.status() == {"state": "ready", "error": ""}
    p.require_ready()


def test_skips_install_when_installed():
    calls = []
    run(_prep(installed=lambda b: True, install=lambda b: calls.append(b)))
    assert calls == []


def test_two_preparations_install_once():
    done = []

    def install(b):
        done.append(b)

    a = _prep(installed=lambda b: bool(done), install=install)
    b = _prep(installed=lambda b: bool(done), install=install)
    a.start()
    b.start()
    assert a.wait(10) and b.wait(10)
    assert done == ["onnx"]
    assert a.state == b.state == "ready"


def _failing_prep(tmp_path, monkeypatch):
    script = tmp_path / "setup.sh"
    script.write_text('#!/bin/sh\ni=1\nwhile [ $i -le 30 ]; do echo "line $i"; i=$((i+1)); done\nexit 1\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(prepare, "MODULE_ROOT", tmp_path)
    monkeypatch.setattr(prepare, "is_jetson", lambda: False)
    return Preparation(
        "onnx",
        lambda d: 1,
        installed=lambda b: False,
        weights=_noop_weights,
        device=lambda b: "cpu",
    )


def test_install_failure_reports_output_tail(tmp_path, monkeypatch):
    p = _failing_prep(tmp_path, monkeypatch)
    run(p)
    assert p.state == "failed"
    assert "line 30" in p.error
    assert "line 5\n" not in p.error + "\n"
    with pytest.raises(NotReadyError, match="could not prepare the onnx backend"):
        p.require_ready()


def test_failed_preparation_can_be_retried(tmp_path, monkeypatch):
    failed = _failing_prep(tmp_path, monkeypatch)
    run(failed)
    assert failed.state == "failed"
    retry = _prep()
    run(retry)
    assert retry.state == "ready"


def test_require_ready_while_preparing():
    gate = threading.Event()
    entered = threading.Event()

    def load(d):
        entered.set()
        gate.wait(10)

    p = _prep(load=load)
    p.start()
    assert entered.wait(10)
    with pytest.raises(NotReadyError, match=r"still preparing the onnx backend \(loading\)"):
        p.require_ready()
    gate.set()
    assert p.wait(10)


def test_result_of_replaced_preparation_is_ignored():
    gate = threading.Event()
    first = _prep(load=lambda d: (gate.wait(10), "first")[1])
    second = _prep(load=lambda d: "second")
    first.start()
    second.start()
    assert second.wait(10)
    gate.set()
    assert first.wait(10)
    assert (first.result, second.result) == ("first", "second")


def test_jetson_never_installs_torch(monkeypatch):
    monkeypatch.setattr(prepare, "is_jetson", lambda: True)

    def boom(*a, **k):
        raise AssertionError("subprocess started")

    monkeypatch.setattr(subprocess, "Popen", boom)
    with pytest.raises(PreparationError, match="use backend: onnx"):
        prepare.install_backend("torch")


def test_torch_weights_need_token(monkeypatch):
    monkeypatch.setattr(prepare, "find_bundled_checkpoint", lambda: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    with pytest.raises(PreparationError, match="HF_TOKEN is not set"):
        prepare.fetch_weights("torch", "cpu")


def test_import_caches_invalidated_after_install_only(monkeypatch):
    calls = []
    monkeypatch.setattr(prepare.importlib, "invalidate_caches", lambda: calls.append("inv"))
    run(
        _prep(
            installed=lambda b: False,
            install=lambda b: calls.append("install"),
            device=lambda b: calls.append("device") or "d",
        )
    )
    assert calls == ["install", "inv", "device"]
    calls.clear()
    run(_prep(installed=lambda b: True, device=lambda b: calls.append("device") or "d"))
    assert calls == ["device"]


def test_module_root_follows_sam3_root_env(tmp_path):
    """A PyInstaller bundle's __file__ is under _MEIPASS; run.sh exports the real root."""
    src = Path(prepare.__file__).resolve().parents[1]
    out = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(src)!r}); import models.prepare as p; print(p.MODULE_ROOT)",
        ],
        env={**os.environ, "SAM3_ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == str(tmp_path)


def test_checkpoint_search_includes_sam3_root(tmp_path, monkeypatch):
    monkeypatch.setenv("SAM3_ROOT", str(tmp_path))
    assert str(tmp_path) in common.checkpoint_search_dirs()


def test_installer_env_silences_progress_bars_and_tolerates_bad_bytes(tmp_path, monkeypatch):
    script = tmp_path / "setup.sh"
    script.write_text('#!/bin/sh\necho "$TQDM_DISABLE $HF_HUB_DISABLE_PROGRESS_BARS"\nprintf "\\377\\n"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(prepare, "MODULE_ROOT", tmp_path)
    monkeypatch.setattr(prepare, "is_jetson", lambda: False)
    lines = []
    monkeypatch.setattr(prepare.LOGGER, "info", lines.append)
    prepare.install_backend("onnx")
    assert lines[0] == "1 1"
    assert len(lines) == 2  # the invalid byte did not raise


def _drain():
    """Wait for the inference thread to finish what is queued on it."""
    common._INFERENCE_EXECUTOR.submit(lambda: None).result(10)


def _tracked(name, events, **kw):
    return _prep(
        load=lambda d: events.append(f"load {name}") or name,
        warm_up=lambda r: events.append(f"warm {r}"),
        release=lambda r: events.append(f"release {r}"),
        **kw,
    )


def test_cancel_during_download_never_loads():
    events, entered, gate = [], threading.Event(), threading.Event()

    def weights(b, d):
        entered.set()
        gate.wait(10)

    p = _tracked("old", events, weights=weights)
    p.start()
    assert entered.wait(10)
    p.cancel()
    new = _tracked("new", events, backend="torch", after=p)
    run(new)  # does not wait for the old download
    gate.set()
    assert p.wait(10)
    _drain()
    assert events == ["load new", "warm new"]
    assert (p.state, new.state) == ("cancelled", "ready")
    with pytest.raises(NotReadyError, match="unloaded"):
        p.require_ready()


def test_cancel_during_load_releases_the_late_result_without_warm_up():
    events, entered, gate = [], threading.Event(), threading.Event()
    p = _tracked("old", events)
    p._load = lambda d: (entered.set(), gate.wait(10), "old")[2]
    p.start()
    assert entered.wait(10)
    p.cancel()
    gate.set()
    assert p.wait(10)
    _drain()
    assert events == ["release old"]
    assert p.result is None


def test_replacement_loads_after_in_flight_work_and_release():
    events, gate = [], threading.Event()
    old = _tracked("old", events)
    run(old)
    _drain()
    common.submit_inference(lambda: (gate.wait(10), events.append("in-flight call done")))
    old.cancel()
    new = _tracked("new", events, backend="torch", after=old)
    new.start()
    assert not new.wait(0.2)
    gate.set()
    assert new.wait(10)
    _drain()
    assert events == ["load old", "warm old", "in-flight call done", "release old", "load new", "warm new"]


def test_replacement_loads_after_a_failed_load():
    def boom(d):
        raise RuntimeError("no")

    old = _prep(load=boom)
    run(old)
    assert old.state == "failed"
    old.cancel()
    new = _prep(after=old)
    run(new)
    assert new.state == "ready"


def test_progress_redraws_are_not_logged_one_by_one(monkeypatch):
    logged = []
    monkeypatch.setattr(prepare, "LOGGER", type("L", (), {"info": staticmethod(logged.append)}))
    script = (
        "import sys\n"
        "for name in ('a.onnx', 'b.onnx'):\n"
        "    for i in range(101): sys.stderr.write(f'\\rpulling {name} {i}%')\n"
        "    sys.stderr.write('\\n')\n"
        "sys.exit('disk full')\n"
    )
    with pytest.raises(PreparationError, match="disk full"):
        prepare._run_logged([sys.executable, "-c", script], dict(os.environ), "pull")
    assert logged == ["pulling a.onnx 0%", "pulling b.onnx 0%", "disk full"]
