#!/bin/sh
# Start the module. Packaged builds use the PyInstaller binary; local
# `viam module reload` on the robot uses the venv from ./setup.sh.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SAM3_ROOT="$SCRIPT_DIR"
export SAM3_ROOT
# shellcheck disable=SC1091
. "$SCRIPT_DIR/load_hf_env.sh"

# Required for AMD GPUs not in PyTorch's official ROCm support list. NVIDIA needs
# nothing here: the CUDA build carries its own runtime and finds the driver itself.
if [ -d /opt/rocm ] && [ -z "$HSA_OVERRIDE_GFX_VERSION" ]; then
    export HSA_OVERRIDE_GFX_VERSION=10.3.0
fi

# Packaged GPU builds: onedir (dist/main/main). CPU/macOS: onefile (dist/main).
if [ -f "$SCRIPT_DIR/dist/main/main" ]; then
    exec "$SCRIPT_DIR/dist/main/main" "$@"
fi
if [ -f "$SCRIPT_DIR/dist/main" ]; then
    exec "$SCRIPT_DIR/dist/main" "$@"
fi

# Source package: run from the venv (see module_paths.sh for where it is).
# shellcheck disable=SC1091
. "$SCRIPT_DIR/module_paths.sh"

# first_run.sh normally builds the venv, but viam-server skips it when its
# .first_run_succeeded marker outlives the venv (e.g. the module was renamed, so
# it has a new data directory). Only the small shared base is installed here.
if [ ! -x "$VENV/bin/python" ] || [ ! -f "$VENV_READY" ]; then
    echo "sam3-detector: no usable venv at $VENV; running setup.sh base" >&2
    sh "$SCRIPT_DIR/setup.sh" base || { echo "sam3-detector: setup.sh base failed" >&2; exit 1; }
fi

# Retire the venv the previous version ran from (several GB): viam-server stopped
# that version before starting this one. Only that one: another venv here may
# belong to a newer version whose first_run.sh is still going, because
# viam-server can restart a crashed module meanwhile.
if [ -n "${VIAM_MODULE_DATA:-}" ]; then
    active="$(cat "$DATA_DIR/.active-venv" 2>/dev/null)"
    if [ "$active" != "${VENV##*/}" ]; then
        case "$active" in
            */*) ;;
            venv-*)
                # Unmark first: an interrupted delete must not look usable.
                rm -f "$DATA_DIR/$active/.base-ready"
                rm -rf "${DATA_DIR:?}/$active"
                ;;
        esac
        printf '%s\n' "${VENV##*/}" > "$DATA_DIR/.active-venv"
    fi
fi

if [ -x "$VENV/bin/python" ]; then
    export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
    cd "$SCRIPT_DIR/src" || exit 1
    exec "$VENV/bin/python" main.py "$@"
fi

echo "sam3-detector: nothing to execute." >&2
echo "On the robot:  ./setup.sh && ./download_checkpoint.sh" >&2
echo "Packaged:      ./build.sh  (produces dist/main)" >&2
exit 1
