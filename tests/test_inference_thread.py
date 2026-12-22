"""Model work runs on one shared worker thread, off the module's event loop."""

import asyncio
import sys
import threading
import time

import numpy as np

import models.sam3 as sam3_mod
import models.sam3_segments as seg_mod
from models.backend import BackendChoice
from models.sam3 import Sam3
from models.sam3_segments import Sam3Segments

SLOW = 0.2


def _ticks_during(coro_factory):
    """Run coro_factory() while a ticker counts event-loop turns."""

    async def main():
        ticks = 0
        done = asyncio.Event()

        async def ticker():
            nonlocal ticks
            while not done.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        task = asyncio.create_task(ticker())
        try:
            results = await coro_factory()
        finally:
            done.set()
            await task
        return results, ticks

    return asyncio.run(main())


class _ReadyPrep:
    state = "ready"
    error = ""

    def __init__(self, result=("cpu", None, None)):
        self.result = result

    def require_ready(self):
        pass

    def status(self):
        return {"state": self.state, "error": self.error}

    def cancel(self):
        pass


def _sam3(monkeypatch, threads):
    monkeypatch.setattr(sam3_mod, "viam_image_to_numpy", lambda img: np.zeros((4, 4, 3), np.uint8))
    inst = Sam3.__new__(Sam3)
    inst._lock = threading.Lock()
    inst.name = "svc"
    inst._prep = _ReadyPrep()

    def slow_detect(image_np):
        threads.append(threading.current_thread().name)
        time.sleep(SLOW)
        return []

    inst._detect_frame = slow_detect
    return inst


def _segments(monkeypatch, threads):
    monkeypatch.setattr(seg_mod, "viam_image_to_numpy", lambda img: np.zeros((4, 4, 3), np.uint8))
    inst = Sam3Segments.__new__(Sam3Segments)
    inst._lock = threading.Lock()
    inst.name = "svc"
    inst._prep = inst._loaded_from = _ReadyPrep()
    inst._choice = BackendChoice("onnx", "default")
    inst._detector = None

    def slow_prompt(color_np, *models):
        threads.append(threading.current_thread().name)
        time.sleep(SLOW)
        return [], []

    inst._sam3_text_prompt = slow_prompt
    return inst


def test_sam3_detection_does_not_block_the_loop(monkeypatch):
    threads = []
    inst = _sam3(monkeypatch, threads)
    _, ticks = _ticks_during(lambda: inst.get_detections(object()))
    # A blocking call would let the ticker run once, before or after it.
    assert ticks >= 5
    assert threads == ["sam3-inference_0"]


def test_segments_detection_does_not_block_the_loop(monkeypatch):
    threads = []
    inst = _segments(monkeypatch, threads)
    _, ticks = _ticks_during(lambda: inst.get_detections(object()))
    assert ticks >= 5
    assert threads == ["sam3-inference_0"]


def test_both_services_share_one_warm_thread(monkeypatch):
    threads = []
    a = _sam3(monkeypatch, threads)
    b = _segments(monkeypatch, threads)

    async def both():
        return await asyncio.gather(a.get_detections(object()), b.get_detections(object()), a.get_detections(object()))

    start = time.monotonic()
    _ticks_during(both)
    # One worker: calls queue instead of running the model concurrently.
    assert time.monotonic() - start >= 3 * SLOW * 0.9
    assert set(threads) == {"sam3-inference_0"}


def test_set_label_waits_on_the_worker_not_the_loop(monkeypatch):
    threads = []
    inst = _sam3(monkeypatch, threads)
    inst._label = "cup"
    inst._detections = {}
    inst._last_detections = []

    async def detect_then_relabel():
        detect = asyncio.create_task(inst.get_detections(object()))
        await asyncio.sleep(0)  # let the detection reach the worker first
        return await asyncio.gather(detect, inst.do_command({"command": "set_label", "label": "bowl"}))

    _, ticks = _ticks_during(detect_then_relabel)
    assert ticks >= 5
    assert inst._label == "bowl"


def test_warm_up_runs_on_the_inference_thread_before_queued_calls():
    from models.common import run_inference, warm_up_inference

    order = []

    def warm():
        time.sleep(SLOW)
        order.append(("warm", threading.current_thread().name))

    def call():
        order.append(("call", threading.current_thread().name))

    async def main():
        warm_up_inference(warm, "test model")
        await run_inference(call)

    asyncio.run(main())
    assert order == [("warm", "sam3-inference_0"), ("call", "sam3-inference_0")]


def test_failed_warm_up_does_not_break_later_calls(caplog):
    from models.common import run_inference, warm_up_inference

    def boom():
        raise RuntimeError("no GPU")

    warm_up_inference(boom, "test model")
    assert asyncio.run(run_inference(lambda: 42)) == 42
    assert "Warm-up of test model failed (no GPU)" in caplog.text


def test_close_waits_for_in_flight_detection(monkeypatch, tmp_path):
    threads = []
    inst = _sam3(monkeypatch, threads)
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    inst._frame_dir = str(frame_dir)
    seen = []

    def slow_detect(image_np):
        time.sleep(SLOW)
        seen.append(frame_dir.is_dir())  # still there while the frame is written
        return []

    inst._detect_frame = slow_detect

    async def detect_then_close():
        detect = asyncio.create_task(inst.get_detections(object()))
        await asyncio.sleep(0)
        await asyncio.gather(detect, inst.close())

    asyncio.run(detect_then_close())
    assert seen == [True]
    assert not frame_dir.exists()


def test_status_while_the_worker_writes_detections(monkeypatch):
    # status answers on the loop thread while inference adds frames to
    # _detections on the worker; iterating the live dict would raise
    # "dictionary changed size during iteration".
    monkeypatch.setattr(sam3_mod, "runtime_info", lambda backend: {})
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    inst = Sam3.__new__(Sam3)
    inst._frame_count = inst._window_start = inst._max_frames = 0
    inst._device, inst._label, inst._confidence_threshold = "cpu", "cup", 0.5
    inst._choice = BackendChoice("onnx", "default")
    inst._prep = _ReadyPrep()
    inst._use_video, inst._propagation_interval = False, 1
    inst._detections = {i: [None] for i in range(20000)}
    stop = threading.Event()

    def writer():  # the size keeps moving between 20000 and 21000
        while not stop.is_set():
            for k in range(-1000, 0):
                inst._detections[k] = [None]
            for k in range(-1000, 0):
                del inst._detections[k]

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(200):
            assert inst._status()["detections_cached"] >= 20000
    finally:
        stop.set()
        t.join()
        sys.setswitchinterval(interval)
