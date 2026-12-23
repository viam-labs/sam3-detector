"""Temporary frame directories for the `sam3` tracker.

A restart after a lost CUDA context exits without closing services (see
`models.accelerator`), so their frame directories stay on disk. Each directory
name carries the module instance and the process that made it, and the next
process of the same instance removes the ones left behind.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Set

from viam.logging import getLogger

LOGGER = getLogger(__name__)

PREFIX = "sam3_frames_"

_own_lock = threading.Lock()
_own: Set[str] = set()


def _instance_key() -> str:
    # viam-server gives each module instance its own data directory.
    root = os.environ.get("VIAM_MODULE_DATA") or str(Path(__file__).resolve().parents[2])
    return hashlib.sha1(root.encode()).hexdigest()[:10]


def new_frame_dir() -> str:
    path = tempfile.mkdtemp(prefix=f"{PREFIX}{_instance_key()}_{os.getpid()}_")
    with _own_lock:
        _own.add(path)
    return path


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it exists but belongs to another user
        return True
    return True


def remove_abandoned_frame_dirs() -> int:
    """Remove frame directories left by earlier processes of this module instance.

    Directories of other module instances, and of any process that is still
    running, are left alone. Returns how many were removed.
    """
    name = re.compile(rf"^{re.escape(PREFIX + _instance_key())}_(\d+)_")
    removed = 0
    try:
        entries = list(os.scandir(tempfile.gettempdir()))
    except OSError as err:
        LOGGER.debug(f"could not look for abandoned frame directories: {err}")
        return 0
    with _own_lock:
        own = set(_own)
    for entry in entries:
        match = name.match(entry.name)
        if not match or entry.path in own or not entry.is_dir(follow_symlinks=False):
            continue
        pid = int(match.group(1))
        # A directory with this process's id that this process did not make is
        # from an earlier process whose id was reused.
        if pid != os.getpid() and _process_alive(pid):
            continue
        shutil.rmtree(entry.path, ignore_errors=True)
        removed += 1
    if removed:
        LOGGER.info(f"Removed {removed} frame director{'y' if removed == 1 else 'ies'} left by an earlier run")
    return removed
