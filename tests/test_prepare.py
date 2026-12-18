import stat
import subprocess
import threading

import pytest

from models import prepare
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
