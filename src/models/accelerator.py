"""Process-wide guard for SAM3 work on the GPU.

Every resource in this module process uses the same SAM3 weights (see
`models.loader` for PyTorch and `models.onnx_processor` for ONNX Runtime), so
one lock serializes model work instead of one lock per resource.

Some CUDA errors cannot be recovered from inside the process. The driver
invalidates the context, every later call fails with the same error, and
viam-server keeps reporting the resource as ready because nothing tells it
otherwise. The guard logs the failure and exits the process instead:
viam-server restarts a module that exits unexpectedly and re-adds its
resources, which gives them a new CUDA context.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import traceback
from contextlib import contextmanager
from typing import Iterator

from viam.logging import getLogger

LOGGER = getLogger(__name__)

ACCELERATOR_LOCK = threading.RLock()

# Every cudaError whose entry in CUDA's driver_types.h says the process must be
# terminated and relaunched, with its cudaGetErrorString text. Errors a restart
# cannot fix (out of memory, a GPU this torch build does not support) are left
# out on purpose: exiting on those would only loop.
CONTEXT_LOST_ERRORS = {
    226: "invalid access of peer gpu memory",
    700: "illegal memory access",
    702: "launch timed out",
    710: "device-side assert triggered",
    714: "hardware stack error",
    715: "illegal instruction",
    716: "misaligned address",
    717: "operation not supported on global/shared address space",
    718: "invalid program counter",
    719: "unspecified launch failure",
    721: "tensor memory not completely freed",
    810: "mps client has been terminated",
    911: "error has occured in external entity",
}

# PyTorch: "CUDA error: <text>" (ROCm: "HIP error"), then lines of generic advice
# that mention device-side assertions whatever the error was. Only the rest of
# the first line describes the error.
_TORCH_ERROR = re.compile(r"(cuda|hip) error: ([^\n]*)", re.IGNORECASE)
# ONNX Runtime: "CUDA failure <code>: <text> ; GPU=0 ; ..."
_ONNXRUNTIME_ERROR = re.compile(r"cuda failure (\d+):", re.IGNORECASE)

RESTART_EXIT_CODE = 1
# Long enough for the failing request to return its error and for the log
# lines below to reach viam-server, which forwards them asynchronously.
RESTART_DELAY_SECONDS = 1.0

_restart_lock = threading.Lock()
_restart_requested = False


def _error_chain(err: BaseException) -> Iterator[BaseException]:
    seen = set()
    current = err
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_gpu_runtime_error(err: BaseException) -> bool:
    # ONNX Runtime's exceptions (Fail, RuntimeException, ...) derive from
    # Exception, not RuntimeError.
    return isinstance(err, RuntimeError) or type(err).__module__.startswith("onnxruntime")


def _reports_lost_context(err: BaseException) -> bool:
    text = str(err)
    torch_error = _TORCH_ERROR.search(text)
    if torch_error:
        # torch.AcceleratorError carries the cudaError code when torch raised it.
        code = getattr(err, "error_code", None)
        if torch_error.group(1).lower() == "cuda" and type(code) is int and code > 0:
            return code in CONTEXT_LOST_ERRORS
        description = torch_error.group(2).lower()
        return any(marker in description for marker in CONTEXT_LOST_ERRORS.values())
    onnxruntime_error = _ONNXRUNTIME_ERROR.search(text)
    if onnxruntime_error:
        return int(onnxruntime_error.group(1)) in CONTEXT_LOST_ERRORS
    return False


def is_fatal_accelerator_error(err: BaseException) -> bool:
    """True when `err` means this process can no longer use the GPU."""
    return any(_is_gpu_runtime_error(link) and _reports_lost_context(link) for link in _error_chain(err))


def _exit_process() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    # os._exit rather than sys.exit: interpreter teardown runs GPU destructors
    # against the dead context and can hang, and SystemExit raised from a timer
    # thread would not stop the process at all.
    os._exit(RESTART_EXIT_CODE)


def request_module_restart(err: BaseException) -> None:
    """Log `err` and exit shortly after, so viam-server starts a new process.

    Safe to call repeatedly; only the first call schedules the exit.
    """
    global _restart_requested
    with _restart_lock:
        if _restart_requested:
            return
        _restart_requested = True

    trace = "".join(traceback.format_exception(type(err), err, err.__traceback__))
    message = (
        f"Unrecoverable GPU error: {err}\n"
        f"The CUDA context of this process is lost and every later inference "
        f"would fail. Exiting in {RESTART_DELAY_SECONDS:g}s so viam-server restarts "
        f"the module with a new context. Check `dmesg | grep -i xid` on the "
        f"machine for the driver's report.\n{trace}"
    )
    LOGGER.error(message)
    # viam-server also captures stderr, which still works if log forwarding does not.
    print(message, file=sys.stderr, flush=True)

    timer = threading.Timer(RESTART_DELAY_SECONDS, _exit_process)
    timer.daemon = True
    timer.start()


@contextmanager
def restart_on_lost_context() -> Iterator[None]:
    """Request a module restart if the block fails with a lost CUDA context."""
    try:
        yield
    except Exception as err:
        if is_fatal_accelerator_error(err):
            request_module_restart(err)
        raise


@contextmanager
def accelerator_guard() -> Iterator[None]:
    """Serialize a block of SAM3 work across every resource in this process.

    The block must include reading results back to the CPU. CUDA reports kernel
    faults asynchronously, so one usually surfaces at `.cpu()` rather than at
    the forward pass that caused it.
    """
    with ACCELERATOR_LOCK, restart_on_lost_context():
        yield
