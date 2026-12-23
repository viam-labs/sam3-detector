"""A lost CUDA context restarts the module; weights are loaded once per process."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from models import accelerator, loader
from models.backend import BackendChoice
from models.prepare import Preparation
from models.sam3 import Sam3
from models.sam3_segments import Sam3Segments

LAUNCH_FAILURE = (
    "CUDA error: unspecified launch failure\n"
    "Search for `cudaErrorLaunchFailure' in "
    "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html"
)

# Shape of a failed InferenceSession.run on the CUDA provider. The text after
# "Status Message:" is the format string in onnxruntime's cuda_call.cc.
ORT_LAUNCH_FAILURE = (
    "[ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. "
    "Name:'/image_encoder/Conv' Status Message: CUDA failure 719: unspecified launch failure ; "
    "GPU=0 ; hostname=vino2 ; file=cudnn_common.cc ; line=42 ; expr=cudaDeviceSynchronize(); "
)

# What PyTorch 2.9.1 appends to every CUDA error (c10/cuda/CUDAMiscFunctions.cpp).
TORCH_ADVICE = (
    "\nCUDA kernel errors might be asynchronously reported at some other API call, "
    "so the stacktrace below might be incorrect."
    "\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1"
    "\nCompile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n"
)


def torch_error(description: str, code=None) -> RuntimeError:
    """A CUDA error as PyTorch words it; `code` is torch.AcceleratorError's error_code."""
    err = RuntimeError(f"CUDA error: {description}{TORCH_ADVICE}")
    if code is not None:
        err.error_code = code
    return err


def ort_error(message: str, name: str = "Fail") -> Exception:
    """An exception shaped like onnxruntime's: its own module, not a RuntimeError."""
    cls = type(name, (Exception,), {"__module__": "onnxruntime.capi.onnxruntime_pybind11_state"})
    return cls(message)


@pytest.fixture
def exits(monkeypatch):
    """Record process exits instead of performing them."""
    calls = []
    done = threading.Event()

    def fake_exit():
        calls.append(1)
        done.set()

    monkeypatch.setattr(accelerator, "_exit_process", fake_exit)
    monkeypatch.setattr(accelerator, "RESTART_DELAY_SECONDS", 0.01)
    monkeypatch.setattr(accelerator, "_restart_requested", False)
    return SimpleNamespace(calls=calls, done=done)


@pytest.fixture
def fake_sam3(monkeypatch):
    """Replace the SAM3 builders so no checkpoint is read."""
    import sam3.model.sam3_image_processor as processor_module
    import sam3.model_builder as builder_module

    built = []

    def build_image_model(**kwargs):
        built.append(kwargs)
        return object()

    class FakeProcessor:
        def __init__(self, model, device, confidence_threshold):
            self.model = model
            self.device = device
            self.confidence_threshold = confidence_threshold

    monkeypatch.setattr(builder_module, "build_sam3_image_model", build_image_model)
    monkeypatch.setattr(processor_module, "Sam3Processor", FakeProcessor)
    monkeypatch.setattr(loader, "resolve_checkpoint_path", lambda: "/fake/sam3.pt")
    monkeypatch.setattr(loader, "_IMAGE_MODELS", loader._SharedModels("image"))
    monkeypatch.setattr(loader, "_VIDEO_PREDICTORS", loader._SharedModels("video"))
    return built


def test_launch_failure_from_the_vino2_log_is_fatal():
    assert accelerator.is_fatal_accelerator_error(RuntimeError(LAUNCH_FAILURE))


def test_torch_accelerator_error_is_fatal():
    import torch

    error_type = getattr(torch, "AcceleratorError", None)
    if error_type is None:
        pytest.skip("this torch predates AcceleratorError")
    assert accelerator.is_fatal_accelerator_error(error_type(LAUNCH_FAILURE))


@pytest.mark.parametrize(
    "message",
    [
        "an illegal memory access was encountered",
        "the launch timed out and was terminated",
        "device-side assert triggered",
        "hardware stack error",
        "an illegal instruction was encountered",
        "misaligned address",
        "operation not supported on global/shared address space",
        "invalid program counter",
        "tensor memory not completely freed",
        "Invalid access of peer GPU memory over nvlink or a hardware error",
        "the MPS client has been terminated by the server",
        "an async error has occured in external entity outside of CUDA",
    ],
)
def test_every_error_nvidia_documents_as_needing_a_relaunch_is_fatal(message):
    """Strings are cudaGetErrorString output from libcudart."""
    assert accelerator.is_fatal_accelerator_error(RuntimeError(f"CUDA error: {message}"))


@pytest.mark.parametrize(
    "description",
    [
        "no kernel image is available for execution on the device",
        "out of memory",
        "invalid device ordinal",
    ],
)
def test_pytorch_advice_about_device_side_assertions_is_not_the_error(description):
    """Every PyTorch CUDA error ends with advice that mentions device-side assertions."""
    assert not accelerator.is_fatal_accelerator_error(torch_error(description))
    assert not accelerator.is_fatal_accelerator_error(
        RuntimeError(
            f"CUDA error: {description}\nDevice-side assertions were explicitly omitted for this error "
            "check; the error probably arose while initializing the DSA handlers."
        )
    )


def test_only_the_first_line_of_a_pytorch_error_is_the_error():
    err = RuntimeError(
        "CUDA error: out of memory\n"
        "This can follow an earlier unspecified launch failure or device-side assert triggered in another process."
    )
    assert not accelerator.is_fatal_accelerator_error(err)


@pytest.mark.parametrize("description", ["device-side assert triggered", "unspecified launch failure"])
def test_genuine_context_loss_with_pytorch_advice_is_fatal(description):
    assert accelerator.is_fatal_accelerator_error(torch_error(description))


def test_error_code_decides_when_pytorch_provides_one():
    assert accelerator.is_fatal_accelerator_error(torch_error("some wording a later CUDA uses", code=719))
    assert not accelerator.is_fatal_accelerator_error(torch_error("unspecified launch failure", code=209))
    # 0 means torch found a failed kernel without a cudaError; go by the text.
    assert accelerator.is_fatal_accelerator_error(torch_error("device-side assert triggered", code=0))


def test_error_code_is_not_read_as_cuda_on_rocm():
    err = RuntimeError("HIP error: unspecified launch failure")
    err.error_code = 2
    assert accelerator.is_fatal_accelerator_error(err)


def test_onnxruntime_goes_by_the_error_code():
    lost = "[ONNXRuntimeError] : 1 : FAIL : CUDA failure 700: wording a later CUDA uses ; GPU=0 ; "
    assert accelerator.is_fatal_accelerator_error(ort_error(lost))
    kept = "[ONNXRuntimeError] : 1 : FAIL : CUDA failure 2: out of memory ; expr=launch failure retry; "
    assert not accelerator.is_fatal_accelerator_error(ort_error(kept))


@pytest.mark.parametrize("name", ["Fail", "RuntimeException", "EPFail"])
def test_onnxruntime_launch_failure_is_fatal(name):
    assert accelerator.is_fatal_accelerator_error(ort_error(ORT_LAUNCH_FAILURE, name))


def test_real_onnxruntime_exception_is_recognized():
    state = pytest.importorskip("onnxruntime.capi.onnxruntime_pybind11_state")
    assert not issubclass(state.Fail, RuntimeError)
    assert accelerator.is_fatal_accelerator_error(state.Fail(ORT_LAUNCH_FAILURE))


def test_onnxruntime_failure_wrapped_by_the_loader_is_fatal():
    try:
        try:
            raise ort_error(ORT_LAUNCH_FAILURE)
        except Exception as cause:
            raise RuntimeError("osam could not load 'sam3' on cuda") from cause
    except RuntimeError as wrapped:
        assert accelerator.is_fatal_accelerator_error(wrapped)


@pytest.mark.parametrize(
    "err",
    [
        ort_error(
            "[ONNXRuntimeError] : 1 : FAIL : CUDA failure 2: out of memory ; GPU=0 ; hostname=vino2 ; "
            "file=cuda_allocator.cc ; line=47 ; expr=cudaMalloc((void**)&p, size); "
        ),
        ort_error(
            "[ONNXRuntimeError] : 1 : FAIL : CUDNN failure 5003: CUDNN_STATUS_EXECUTION_FAILED_CUDART ; "
            "GPU=0 ; hostname=vino2 ; file=conv.cc ; line=450 ; expr=cudnnConvolutionForward(...); "
        ),
        ort_error("[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Unexpected input data type", "InvalidArgument"),
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("CUDA error: out of memory"),
        RuntimeError("CUDA error: no kernel image is available for execution on the device"),
        RuntimeError("CUDA error: invalid device ordinal"),
        RuntimeError("CUDA error: uncorrectable ECC error encountered"),
        RuntimeError("CUDA error: unknown error"),
        RuntimeError(
            "CUDA unknown error - this may be due to an incorrectly set up environment, "
            "e.g. changing env variable CUDA_VISIBLE_DEVICES after program start."
        ),
        RuntimeError("mat1 and mat2 must have the same dtype, but got BFloat16 and Float"),
        ValueError("unspecified launch failure"),
        RuntimeError("camera worker exited: unspecified launch failure"),
        ort_error("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : an illegal memory access was encountered"),
    ],
)
def test_errors_a_restart_cannot_fix_are_not_fatal(err):
    assert not accelerator.is_fatal_accelerator_error(err)


def test_fatal_error_is_found_behind_a_wrapping_exception():
    try:
        try:
            raise RuntimeError(LAUNCH_FAILURE)
        except RuntimeError as cause:
            raise ValueError("propagation failed") from cause
    except ValueError as wrapped:
        assert accelerator.is_fatal_accelerator_error(wrapped)


def test_guard_exits_once_and_still_raises_to_the_caller(exits):
    for _ in range(2):
        with pytest.raises(RuntimeError, match="unspecified launch failure"):
            with accelerator.accelerator_guard():
                raise RuntimeError(LAUNCH_FAILURE)
    assert exits.done.wait(timeout=2)
    assert exits.calls == [1]


def test_guard_leaves_recoverable_errors_alone(exits):
    with pytest.raises(RuntimeError, match="out of memory"):
        with accelerator.accelerator_guard():
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert not exits.done.wait(timeout=0.1)
    assert exits.calls == []


def test_cpu_build_that_needs_cuda_raises_an_actionable_error(fake_sam3, monkeypatch):
    import sam3.model_builder as builder_module

    from models.common import AcceleratorRequiredError

    def build_image_model(**kwargs):
        raise RuntimeError("Found no NVIDIA driver on your system.")

    monkeypatch.setattr(builder_module, "build_sam3_image_model", build_image_model)

    with pytest.raises(AcceleratorRequiredError, match="cannot fall back to cpu"):
        loader.load_image_processor("cpu", "torch")
    assert loader._IMAGE_MODELS.models == {}
    assert loader._IMAGE_MODELS.users == {}


def test_two_resources_share_one_image_model(fake_sam3):
    left = loader.load_image_processor("cuda", "torch", confidence_threshold=0.3)
    right = loader.load_image_processor("cuda", "torch", confidence_threshold=0.7)

    assert len(fake_sam3) == 1
    assert left.model is right.model
    assert left is not right
    assert left.confidence_threshold == 0.3
    assert right.confidence_threshold == 0.7


def test_each_device_gets_its_own_image_model(fake_sam3):
    on_gpu = loader.load_image_processor("cuda", "torch")
    on_cpu = loader.load_image_processor("cpu", "torch")

    assert len(fake_sam3) == 2
    assert on_gpu.model is not on_cpu.model


def test_image_model_is_unloaded_when_its_last_user_closes(fake_sam3):
    left = loader.load_image_processor("cuda", "torch")
    right = loader.load_image_processor("cuda", "torch")

    left.close()
    left.close()  # a second close must not take the other resource's share
    assert loader._IMAGE_MODELS.models["cuda"] is right.model

    right.close()
    assert loader._IMAGE_MODELS.models == {}
    assert loader._IMAGE_MODELS.users == {}

    loader.load_image_processor("cuda", "torch")
    assert len(fake_sam3) == 2


def test_failed_processor_build_does_not_keep_the_image_model_loaded(fake_sam3, monkeypatch):
    import sam3.model.sam3_image_processor as processor_module

    def broken_processor(model, device, confidence_threshold):
        raise ValueError("bad threshold")

    monkeypatch.setattr(processor_module, "Sam3Processor", broken_processor)

    with pytest.raises(ValueError, match="bad threshold"):
        loader.load_image_processor("cuda", "torch")
    assert loader._IMAGE_MODELS.models == {}
    assert loader._IMAGE_MODELS.users == {}


def test_video_predictor_is_shared_and_a_failed_load_is_retried(fake_sam3, monkeypatch):
    attempts = []

    class FakePredictor:
        def __init__(self, device, backend):
            attempts.append(device)
            if len(attempts) == 1:
                raise RuntimeError("checkpoint is truncated")

    monkeypatch.setattr(loader, "DeviceAwareSam3VideoPredictor", FakePredictor)

    with pytest.raises(RuntimeError, match="truncated"):
        loader.load_video_predictor("cuda")
    first = loader.load_video_predictor("cuda")
    second = loader.load_video_predictor("cuda")

    assert first is second
    assert attempts == ["cuda", "cuda"]

    loader.release_video_predictor("cuda")
    assert loader._VIDEO_PREDICTORS.models["cuda"] is first
    loader.release_video_predictor("cuda")
    assert loader._VIDEO_PREDICTORS.models == {}
    assert loader._VIDEO_PREDICTORS.users == {}


def test_sam3_service_releases_the_video_predictor_when_closing_the_processor_fails(fake_sam3, monkeypatch):
    class FakePredictor:
        def __init__(self, device, backend):
            pass

    monkeypatch.setattr(loader, "DeviceAwareSam3VideoPredictor", FakePredictor)
    svc = Sam3.__new__(Sam3)
    svc._lock = threading.Lock()
    svc._confidence_threshold = 0.5
    svc._processor = svc._video_predictor = svc._loaded_from = None
    device, processor, predictor = svc._load("cuda", "torch")
    broken = MagicMock()
    broken.close.side_effect = RuntimeError("close failed")

    with pytest.raises(RuntimeError, match="close failed"):
        svc._release_models((device, broken, predictor))
    assert loader._VIDEO_PREDICTORS.models == {}
    processor.close()


def test_shared_weights_follow_the_preparation_lifecycle(fake_sam3):
    """Two services load together, then leave one at a time, through the real Preparation."""

    def preparation():
        return Preparation(
            "torch",
            lambda device: loader.load_image_processor(device, "torch"),
            release=lambda processor: processor.close(),
            installed=lambda backend: True,
            weights=lambda backend, device: None,
            device=lambda backend: "cuda",
        )

    left, right = preparation(), preparation()
    left.start()
    right.start()
    assert left.wait(10) and right.wait(10)
    assert (left.state, right.state) == ("ready", "ready")
    assert len(fake_sam3) == 1
    assert left.result.model is right.result.model

    left.cancel()
    left.wait_unloaded()
    assert loader._IMAGE_MODELS.models["cuda"] is right.result.model

    right.cancel()
    right.wait_unloaded()
    assert loader._IMAGE_MODELS.models == {}
    assert loader._IMAGE_MODELS.users == {}


def test_sam3_service_releases_both_shared_models(fake_sam3, monkeypatch):
    class FakePredictor:
        def __init__(self, device, backend):
            pass

    monkeypatch.setattr(loader, "DeviceAwareSam3VideoPredictor", FakePredictor)
    svc = Sam3.__new__(Sam3)
    svc._lock = threading.Lock()
    svc._confidence_threshold = 0.5
    svc._processor = svc._video_predictor = svc._loaded_from = None

    models = svc._load("cuda", "torch")
    assert set(loader._IMAGE_MODELS.models) == set(loader._VIDEO_PREDICTORS.models) == {"cuda"}

    svc._release_models(models)
    assert loader._IMAGE_MODELS.models == {}
    assert loader._VIDEO_PREDICTORS.models == {}


class _MasksThatFaultOnReadback:
    """CUDA reports a kernel fault at the next sync point, not at the forward."""

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        raise RuntimeError(LAUNCH_FAILURE)


def test_segments_fault_while_copying_masks_to_cpu_restarts_the_module(exits, monkeypatch):
    import torch

    monkeypatch.setattr(torch, "Tensor", _MasksThatFaultOnReadback)
    processor = MagicMock()
    processor.set_text_prompt.return_value = {
        "boxes": np.array([[10.0, 20.0, 30.0, 40.0]]),
        "scores": np.array([0.9]),
        "masks": _MasksThatFaultOnReadback(),
    }
    svc = Sam3Segments.__new__(Sam3Segments)
    svc._lock = threading.Lock()
    svc._device = "cpu"
    svc._processor = processor
    svc._label = "stemless wine glass"
    svc._confidence_threshold = 0.5
    svc._choice = BackendChoice("torch", "default")

    with pytest.raises(RuntimeError, match="unspecified launch failure"):
        svc._sam3_text_prompt(np.zeros((80, 100, 3), dtype=np.uint8))
    assert exits.done.wait(timeout=2)


def test_tracker_does_not_fall_back_to_image_detection_on_a_dead_context(exits, tmp_path):
    predictor = MagicMock()
    predictor.handle_request.side_effect = RuntimeError(LAUNCH_FAILURE)
    processor = MagicMock()
    svc = Sam3.__new__(Sam3)
    svc._device = "cpu"
    svc._label = "cup"
    svc._confidence_threshold = 0.5
    svc._initial_point = None
    svc._processor = processor
    svc._video_predictor = predictor
    svc._use_video = True
    svc._frame_dir = str(tmp_path)
    svc._frame_count = 0
    svc._window_start = 0
    svc._frames_since_propagation = 0
    svc._propagation_interval = 1
    svc._max_frames = 300
    svc._detections = {}
    svc._last_detections = []

    with pytest.raises(RuntimeError, match="unspecified launch failure"):
        svc._detect_frame(np.zeros((80, 100, 3), dtype=np.uint8))
    processor.set_image.assert_not_called()
    assert exits.done.wait(timeout=2)


def test_onnx_segments_launch_failure_restarts_the_module(exits):
    from models.onnx_processor import OsamProcessor

    client = MagicMock()
    client.segment.side_effect = ort_error(ORT_LAUNCH_FAILURE)
    svc = Sam3Segments.__new__(Sam3Segments)
    svc._lock = threading.Lock()
    svc._device = "cuda"
    svc._processor = OsamProcessor(client, confidence_threshold=0.5)
    svc._label = "stemless wine glass"
    svc._confidence_threshold = 0.5
    svc._choice = BackendChoice("onnx", "default")

    with pytest.raises(Exception, match="CUDA failure 719"):
        svc._sam3_text_prompt(np.zeros((80, 100, 3), dtype=np.uint8))
    assert exits.done.wait(timeout=2)
    assert exits.calls == [1]


def test_onnx_detector_launch_failure_restarts_the_module(exits):
    from models.onnx_processor import OsamProcessor

    client = MagicMock()
    client.segment.side_effect = ort_error(ORT_LAUNCH_FAILURE)
    svc = Sam3.__new__(Sam3)
    svc._device = "cuda"
    svc._processor = OsamProcessor(client, confidence_threshold=0.5)
    svc._label = "cup"
    svc._confidence_threshold = 0.5
    svc._choice = BackendChoice("onnx", "default")

    with pytest.raises(Exception, match="CUDA failure 719"):
        svc._run_image_on_array(np.zeros((80, 100, 3), dtype=np.uint8))
    assert exits.done.wait(timeout=2)


def test_launch_failure_while_building_the_processor_restarts_once(fake_sam3, exits, monkeypatch):
    """Sam3Processor allocates tensors on the device in its constructor."""
    import sam3.model.sam3_image_processor as processor_module

    def faulting_processor(model, device, confidence_threshold):
        raise RuntimeError(LAUNCH_FAILURE)

    monkeypatch.setattr(processor_module, "Sam3Processor", faulting_processor)
    prep = Preparation(
        "torch",
        lambda device: loader.load_image_processor(device, "torch"),
        installed=lambda backend: True,
        weights=lambda backend, device: None,
        device=lambda backend: "cuda",
    )
    prep.start()
    assert prep.wait(10)

    assert prep.state == "failed"
    assert exits.done.wait(timeout=2)
    assert exits.calls == [1]
    assert loader._IMAGE_MODELS.users == {}


def test_launch_failure_while_loading_the_onnx_model_restarts_once(exits, monkeypatch):
    import models.onnx_processor as onnx_processor

    def faulting_acquire(device):
        try:
            raise ort_error(ORT_LAUNCH_FAILURE)
        except Exception as err:
            raise RuntimeError(f"osam could not load 'sam3' on {device}: {err}") from err

    monkeypatch.setattr(onnx_processor, "acquire_client", faulting_acquire)
    prep = Preparation(
        "onnx",
        lambda device: loader.load_image_processor(device, "onnx"),
        installed=lambda backend: True,
        weights=lambda backend, device: None,
        device=lambda backend: "cuda",
    )
    prep.start()
    assert prep.wait(10)

    assert prep.state == "failed"
    assert exits.done.wait(timeout=2)
    assert exits.calls == [1]


def test_releasing_an_image_processor_does_not_wait_for_a_video_load(fake_sam3, monkeypatch):
    """The release runs on the one inference thread; a stall there stalls every service."""
    from models import common

    building, resume = threading.Event(), threading.Event()

    class SlowPredictor:
        def __init__(self, device, backend):
            building.set()
            assert resume.wait(10)

    monkeypatch.setattr(loader, "DeviceAwareSam3VideoPredictor", SlowPredictor)
    leaving = loader.load_image_processor("cuda", "torch")
    staying = loader.load_image_processor("cuda", "torch")
    video_load = threading.Thread(target=loader.load_video_predictor, args=("cuda",))
    video_load.start()
    try:
        assert building.wait(10)
        common.submit_inference(leaving.close)
        unrelated = common._INFERENCE_EXECUTOR.submit(lambda: "inference ran")
        assert unrelated.result(timeout=5) == "inference ran"
        assert not resume.is_set()
        assert loader._IMAGE_MODELS.users == {"cuda": 1}
    finally:
        resume.set()
        video_load.join(10)
    staying.close()


def test_fault_first_seen_while_closing_the_video_session_restarts_the_module(exits, tmp_path):
    """Upstream session cleanup can synchronize CUDA, which is where an async fault surfaces."""

    def handle_request(request):
        if request["type"] == "close_session":
            raise RuntimeError(LAUNCH_FAILURE)
        return {"session_id": "s"}

    predictor = MagicMock()
    predictor.handle_request.side_effect = handle_request
    predictor.handle_stream_request.return_value = []
    processor = MagicMock()
    svc = Sam3.__new__(Sam3)
    svc._device = "cpu"
    svc._label = "cup"
    svc._confidence_threshold = 0.5
    svc._initial_point = None
    svc._processor = processor
    svc._video_predictor = predictor
    svc._use_video = True
    svc._frame_dir = str(tmp_path)
    svc._frame_count = 0
    svc._window_start = 0
    svc._frames_since_propagation = 0
    svc._propagation_interval = 1
    svc._max_frames = 300
    svc._detections = {}
    svc._last_detections = []

    with pytest.raises(RuntimeError, match="unspecified launch failure"):
        svc._detect_frame(np.zeros((80, 100, 3), dtype=np.uint8))
    processor.set_image.assert_not_called()
    assert exits.done.wait(timeout=2)
    assert exits.calls == [1]


def test_ordinary_failure_while_closing_the_video_session_is_only_logged(exits, tmp_path):
    def handle_request(request):
        if request["type"] == "close_session":
            raise KeyError("no such session")
        return {"session_id": "s"}

    predictor = MagicMock()
    predictor.handle_request.side_effect = handle_request
    predictor.handle_stream_request.return_value = []
    svc = Sam3.__new__(Sam3)
    svc._device = "cpu"
    svc._label = "cup"
    svc._confidence_threshold = 0.5
    svc._initial_point = None
    svc._video_predictor = predictor
    svc._frame_dir = str(tmp_path)
    svc._window_start = 0
    svc._detections = {}
    svc._last_detections = []

    svc._propagate_window(100, 80)
    assert not exits.done.wait(timeout=0.1)
