"""Shared device selection, checkpoint lookup, and image helpers for SAM3 models."""

from __future__ import annotations

import asyncio
import gc
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Optional, TypeVar

import numpy as np
from PIL import Image as PILImage
from viam.logging import getLogger
from viam.media.video import ViamImage

from models.boxes import mask_to_bbox  # noqa: F401  — re-exported

LOGGER = getLogger(__name__)

T = TypeVar("T")

# One worker for all model work in the module process, shared by both services:
# - the event loop stays free (other RPCs, status, the other service) while a
#   frame is inferred;
# - calls reuse one warm thread. CUDA runtimes keep per-thread state (cuBLAS /
#   cuDNN handles, streams), so a rotating pool thread would pay that setup and
#   memory again;
# - calls queue instead of running models concurrently on one GPU.
_INFERENCE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam3-inference")


async def run_inference(fn: Callable[..., T], *args) -> T:
    """Run fn(*args) on the module's inference thread."""
    return await asyncio.get_running_loop().run_in_executor(_INFERENCE_EXECUTOR, fn, *args)


def submit_inference(fn: Callable[[], object]) -> None:
    """Queue fn on the inference thread, after the work already queued there."""
    _INFERENCE_EXECUTOR.submit(fn)


def free_gpu_memory() -> None:
    """Return the memory of dropped torch models to the GPU, for the other backend."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def warm_up_inference(fn: Callable[[], object], what: str) -> None:
    """Queue fn on the inference thread without waiting for it.

    The first call on a thread pays one-time setup (CUDA kernels, cuDNN
    autotuning): seconds on a GPU. Queued at load, real calls either find a
    warm thread or wait behind the warm-up instead of paying for it themselves.
    """

    def run() -> None:
        try:
            fn()
            LOGGER.debug(f"Warmed up {what} on the inference thread")
        except Exception as err:  # a failed warm-up must not break the service
            LOGGER.warning(f"Warm-up of {what} failed ({err}); the first call will be slower")

    submit_inference(run)


# Official SAM 3 checkpoint. SAM 3.1 multiplex is a separate (incompatible)
# weight file; this module targets the public `facebook/sam3` image + video
# builders, which load `sam3.pt`.
SAM3_MODEL_ID = "facebook/sam3"
SAM3_CKPT_NAME = "sam3.pt"
SAM3_CFG_NAME = "config.json"

HF_ACCESS_URL = "https://huggingface.co/facebook/sam3"

GATED_CHECKPOINT_HELP = f"""
SAM 3 weights are gated on Hugging Face. Until Meta approves your request,
this module cannot load the detector — that is expected, not a bug.

After you get the approval email, do one of:
  A. Set HF_TOKEN on the Viam module (CONFIGURE → module → Environment).
     first_run.sh downloads sam3.pt (resource startup cannot: 2-minute timeout).
     If first_run already ran, delete .first_run_succeeded so it runs again.
  B. Put a Read token in ./hf_token (copy hf_token.example) so reload copies it.
  C. ./login_hf.sh && ./download_checkpoint.sh, then reload with checkpoints/sam3.pt
     (checkpoints/ is not gitignored).
Request / status: {HF_ACCESS_URL}
""".strip()

MISSING_CHECKPOINT_HELP = f"""
No local checkpoints/{SAM3_CKPT_NAME}. SAM3 weights are downloaded by
first_run.sh using HF_TOKEN — not at module startup, which times out after
2 minutes (VIAM_RESOURCE_CONFIGURATION_TIMEOUT).

Set HF_TOKEN on the module, then delete the .first_run_succeeded marker next
to the module so first_run.sh can fetch facebook/sam3. Or ship
checkpoints/{SAM3_CKPT_NAME}.
See {HF_ACCESS_URL}
""".strip()


class GatedCheckpointError(RuntimeError):
    """Raised when facebook/sam3 cannot be downloaded because access is pending."""


def is_gated_access_error(err: BaseException) -> bool:
    """True for Hugging Face 401/403 / gated-repo failures (pending approval)."""
    if type(err).__name__ == "GatedRepoError":
        return True
    text = str(err).lower()
    markers = (
        "gated",
        "cannot access gated",
        "agree to share",
        "401 client error",
        "403 client error",
        "401 unauthorized",
        "403 forbidden",
        "access to this model",
    )
    return any(m in text for m in markers)


def wrap_checkpoint_error(err: BaseException) -> BaseException:
    """Rewrite a raw HF download failure into an actionable error."""
    if is_gated_access_error(err):
        return GatedCheckpointError(f"{GATED_CHECKPOINT_HELP}\n\nOriginal error: {err}")
    return err


class AcceleratorRequiredError(RuntimeError):
    """Raised when SAM3 cannot be built because it needs a GPU that is not usable."""


def wrap_model_build_error(err: BaseException, device: str) -> BaseException:
    """Rewrite a model build failure into an actionable error.

    The sam3 package allocates CUDA tensors in some constructors whatever
    device is requested. Without a usable GPU the build then dies inside
    torch's CUDA init with an error that names neither SAM3 nor the cause.
    """
    wrapped = wrap_checkpoint_error(err)
    if wrapped is not err or device == "cuda":
        return wrapped
    text = str(err).lower()
    if "cuda" not in text and "nvidia" not in text:
        return err
    reason = _cpu_fallback_reason()
    message = (
        f"SAM3 needs a GPU on this machine and none is usable: {reason}. "
        f"The installed sam3 package allocates on CUDA while building the model, so it "
        f"cannot fall back to {device}."
    )
    if str(err).strip().rstrip(".") not in reason:
        message += f" Original error: {err}"
    return AcceleratorRequiredError(message)


def torch_build_info() -> Dict[str, str]:
    """Describe the bundled torch build. Useful for diagnosing CPU fallback remotely."""
    import torch

    hip_version = getattr(torch.version, "hip", None)
    if hip_version:
        gpu_support = f"rocm-{hip_version}"
    elif torch.version.cuda:
        gpu_support = f"cuda-{torch.version.cuda}"
    else:
        gpu_support = "none (CPU-only build)"
    return {"torch_version": torch.__version__, "torch_gpu_support": gpu_support}


def onnx_device() -> str:
    """The ONNX device rule, shared by first_run.sh (weight pull) and runtime.

    onnxruntime-gpu lists CUDAExecutionProvider even on hosts with no NVIDIA
    GPU or driver, so also require the driver's control device node.
    """
    import onnxruntime  # lazy: the torch venv has no onnxruntime

    if "CUDAExecutionProvider" in onnxruntime.get_available_providers() and os.path.exists("/dev/nvidiactl"):
        return "cuda"
    return "cpu"


def runtime_info(backend: str) -> Dict[str, str]:
    """Backend details for do_command status."""
    if backend != "onnx":
        return {"backend": "torch", **torch_build_info()}
    import importlib.metadata

    import onnxruntime

    try:
        osam_version = importlib.metadata.version("osam")
    except importlib.metadata.PackageNotFoundError:
        osam_version = "not installed"
    return {
        "backend": "onnx",
        "model_name": "osam:sam3",
        "onnxruntime_version": onnxruntime.__version__,
        "providers": ",".join(onnxruntime.get_available_providers()),
        "osam_version": osam_version,
    }


def _cpu_fallback_reason() -> str:
    """Explain why no GPU was selected, distinguishing a CPU-only build from a
    GPU-capable build that could not reach a device."""
    import torch

    if not torch.version.cuda and not getattr(torch.version, "hip", None):
        return (
            "this build of torch has no GPU support compiled in (CPU-only wheel), "
            "so no GPU can be used regardless of the installed hardware"
        )
    vendor = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
    try:
        count = torch.cuda.device_count()
    except Exception as err:  # pragma: no cover - depends on driver state
        return f"{vendor} runtime is bundled but querying devices failed: {err}"
    if count == 0:
        init_error = _accelerator_init_error()
        if init_error:
            return (
                f"{vendor} runtime is bundled but failed to initialize: {init_error}. "
                f"Check `nvidia-smi` (or `rocm-smi`) and `dmesg` on the machine; a GPU "
                f"the driver reports as hung or lost usually needs a reboot"
            )
        return (
            f"{vendor} runtime is bundled but no device is visible — check that the "
            f"GPU driver is installed and loaded, that the module's user can access "
            f"the device nodes, and that CUDA_VISIBLE_DEVICES is not restricting it"
        )
    return f"{vendor} reports {count} device(s) but torch considers none usable"


def _accelerator_init_error() -> Optional[str]:
    """Return the driver's own reason the GPU is unusable, if it gives one.

    `torch.cuda.is_available()` and `device_count()` swallow initialization
    errors and report zero devices; `torch.cuda.init()` raises them.
    """
    import torch

    try:
        torch.cuda.init()
    except Exception as err:
        return str(err).strip().rstrip(".")
    return None


def select_device(backend: str) -> str:
    """Pick cuda, mps, or cpu. Logs the choice (warning on CPU fallback)."""
    if backend == "onnx":
        device = onnx_device()
        if device == "cuda":
            LOGGER.info("Using GPU via onnxruntime CUDAExecutionProvider")
        else:
            LOGGER.warning(
                "Falling back to CPU inference — onnxruntime has no "
                "CUDAExecutionProvider or no NVIDIA device (/dev/nvidiactl) is present"
            )
        return device

    import torch

    build = torch_build_info()
    if torch.cuda.is_available():
        # torch.cuda covers ROCm too; HIP builds report AMD cards through this API.
        LOGGER.info(
            f"Using GPU: {torch.cuda.get_device_name(0)} (torch {build['torch_version']}, {build['torch_gpu_support']})"
        )
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        LOGGER.info(f"Using Apple MPS (torch {build['torch_version']})")
        return "mps"
    LOGGER.warning(
        f"Falling back to CPU inference — {_cpu_fallback_reason()}. "
        f"(torch {build['torch_version']}, {build['torch_gpu_support']})"
    )
    return "cpu"


def sam3_amp_context(device: str, backend: str):
    """Run SAM3 CUDA forwards under bfloat16 autocast.

    Recent SAM3 fused kernels (`sam3.perflib.fused.addmm_act`) cast activations
    to bfloat16 while Linear weights stay float32. Without autocast that raises
    `mat1 and mat2 must have the same dtype, but got BFloat16 and Float`.
    Meta's image demos wrap `set_image` / `set_text_prompt` the same way.
    """
    from contextlib import nullcontext

    if backend == "onnx":
        return nullcontext()

    import torch

    if device == "cuda" and torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def checkpoint_search_dirs() -> list:
    """Directories that may contain a bundled `checkpoints/sam3.pt`."""
    search_dirs = [
        os.path.dirname(os.path.abspath(__file__)),  # src/models/
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),  # repo root
        os.getcwd(),
    ]
    # download_checkpoint.sh writes to VIAM_MODULE_DATA, or SAM3_ROOT without it.
    for var in ("SAM3_ROOT", "VIAM_MODULE_DATA"):
        if os.environ.get(var):
            search_dirs.append(os.environ[var])
    if hasattr(sys, "_MEIPASS"):
        search_dirs.insert(0, sys._MEIPASS)
    return search_dirs


def find_bundled_checkpoint() -> Optional[str]:
    """Return the path to a bundled sam3.pt, or None if it is not packaged."""
    for d in checkpoint_search_dirs():
        path = os.path.join(d, "checkpoints", SAM3_CKPT_NAME)
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def apply_hf_token_from_files() -> None:
    """Export HF_TOKEN from ./hf_token if the process has no token yet.

    `viam module reload` does not copy ~/.cache/huggingface from the laptop.
    A token file in the module tree (or HF_TOKEN on the module env) does.
    """
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    for d in checkpoint_search_dirs():
        for name in ("hf_token", ".hf_token"):
            path = os.path.join(d, name)
            if not os.path.isfile(path):
                continue
            token = ""
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        token = line
                        break
            if token:
                os.environ["HF_TOKEN"] = token
                os.environ["HUGGING_FACE_HUB_TOKEN"] = token
                LOGGER.info(f"Loaded Hugging Face token from {path}")
                return


def resolve_checkpoint_path() -> str:
    """Return the path to a local sam3.pt. Never downloads from Hugging Face.

    A multi-GB Hub fetch cannot finish inside viam-server's 2-minute resource
    configuration timeout; first_run.sh is responsible for the download.
    """
    apply_hf_token_from_files()
    bundled = find_bundled_checkpoint()
    if bundled:
        LOGGER.debug(f"Using bundled SAM3 checkpoint: {bundled}")
        return bundled
    raise FileNotFoundError(MISSING_CHECKPOINT_HELP)


def download_checkpoint(dest_dir: Optional[str] = None) -> str:
    """Download sam3.pt into dest_dir (default: <repo>/checkpoints).

    Raises GatedCheckpointError while the Hugging Face request is still pending.
    """
    apply_hf_token_from_files()
    from huggingface_hub import hf_hub_download

    if dest_dir is None:
        dest_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "checkpoints")
    os.makedirs(dest_dir, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        hf_hub_download(SAM3_MODEL_ID, SAM3_CFG_NAME, token=token)
        src = hf_hub_download(SAM3_MODEL_ID, SAM3_CKPT_NAME, token=token)
    except Exception as err:
        raise wrap_checkpoint_error(err) from err
    dest = os.path.abspath(os.path.join(dest_dir, SAM3_CKPT_NAME))
    import shutil

    shutil.copy(src, dest)
    LOGGER.info(f"Downloaded SAM3 checkpoint to {dest}")
    return dest


def viam_image_to_numpy(image: ViamImage) -> np.ndarray:
    """Convert a ViamImage to a numpy RGB array (H, W, 3)."""
    pil = PILImage.open(io.BytesIO(image.data)).convert("RGB")
    return np.array(pil)


def numpy_to_pil(image_np: np.ndarray) -> PILImage.Image:
    return PILImage.fromarray(image_np).convert("RGB")
