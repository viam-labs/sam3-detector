#!/bin/sh
set -e
cd "$(dirname "$0")"
SAM3_ROOT="$(pwd)"
. ./module_paths.sh
# Tells `uv pip` which venv to use.
export VIRTUAL_ENV="$VENV"

ROCM_INDEX="https://download.pytorch.org/whl/rocm6.3"
CUDA_INDEX="https://download.pytorch.org/whl/cu128"
CPU_INDEX="https://download.pytorch.org/whl/cpu"
PYTHON_VERSION="3.12"

# Pinned on every platform: sam3 needs torch.jit.script, which torch 2.16 does
# not have. For CUDA this also keeps the bundled NVIDIA library set (and so the
# tarball size) reproducible. CUDA 12.8 wheels carry their own CUDA runtime, so
# target machines need only an NVIDIA driver (>= 525), not the CUDA toolkit.
TORCH="torch==2.9.1"
TORCHVISION="torchvision==0.24.1"

. ./detect_target.sh

install_uv() {
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    if ! command -v uv >/dev/null 2>&1; then
        echo "ERROR: Failed to install uv" >&2
        exit 1
    fi
    echo "uv installed: $(uv --version)"
}

# uv older than 0.7 cannot resolve the +cuXXX local-version wheels from the
# PyTorch index and fails with a misleading "no matching Python implementation
# tag" error, so upgrade instead of letting the torch install fail later.
uv_is_too_old() {
    version="$(uv --version 2>/dev/null | awk '{print $2}')"
    major="${version%%.*}"
    rest="${version#*.}"
    minor="${rest%%.*}"
    case "$major$minor" in
        ''|*[!0-9]*) return 1 ;;  # unparseable: assume it is fine
    esac
    [ "$major" -eq 0 ] && [ "$minor" -lt 7 ]
}

ensure_uv() {
    if ! command -v uv >/dev/null 2>&1; then
        echo "uv not found, installing..."
        install_uv
        return
    fi
    if uv_is_too_old; then
        echo "uv $(uv --version | awk '{print $2}') is too old for PyTorch index resolution, upgrading..."
        install_uv
        return
    fi
    echo "uv found: $(uv --version)"
}

PLATFORM="$(detect_sam3_target)"
echo "Build target: $PLATFORM"

ensure_uv

JETSON_RELEASE_FILE="${SAM3_JETSON_RELEASE_FILE:-/etc/nv_tegra_release}"

write_start() {
    # Generated Viam entrypoint (meta.json). Not committed; see build.sh.
    cat > start <<'EOF2'
#!/bin/sh
exec "$(cd "$(dirname "$0")" && pwd)/run.sh" "$@"
EOF2
    chmod +x start
}

# `uv venv` writes bin/python before pyvenv.cfg, so a python alone may be left
# over from an interrupted run. In VIAM_MODULE_DATA the module only ever runs
# from a venv marked ready, so anything unmarked there is safe to start over;
# a checkout's .venv may be the developer's own.
venv_usable() {
    [ -x "$VENV/bin/python" ] && [ -f "$VENV/pyvenv.cfg" ] || return 1
    [ -f "$VENV_READY" ] || [ -z "${VIAM_MODULE_DATA:-}" ]
}

setup_base() {
    # Never recreate a working venv: a backend install runs while the module is
    # up and has the venv's packages loaded.
    if ! venv_usable; then
        echo "Creating virtual environment in $VENV..."
        rm -rf "$VENV"
        mkdir -p "$DATA_DIR"
        uv venv --python "$PYTHON_VERSION" "$VENV"
    fi
    echo "Installing base dependencies..."
    uv pip install -r requirements-base.txt
    touch "$VENV_READY"
    write_start
    echo "Setup complete (base)"
}

# Pin the base packages to what is installed, so a backend install cannot change
# a package the running module has already imported.
base_constraints() {
    out="$(mktemp)"
    names="$(sed -E 's/[[:space:]]*#.*//; s/[[:space:];<>=!~[].*//' requirements-base.txt | grep . | tr 'A-Z_' 'a-z-')"
    # Freeze to a file first: a pipeline's status is its last command's (no
    # pipefail in POSIX sh), so a failed freeze would otherwise yield no pins.
    uv pip freeze > "$out.raw" || exit 1
    while IFS= read -r line; do
        n="$(printf '%s' "${line%%==*}" | tr 'A-Z_' 'a-z-')"
        if printf '%s\n' "$names" | grep -qx "$n"; then printf '%s\n' "$line"; fi
    done < "$out.raw" > "$out"
    rm -f "$out.raw"
    if [ ! -s "$out" ]; then
        echo "setup.sh: could not read installed base package versions" >&2
        exit 1
    fi
    echo "$out"
}

# ONNX Runtime via osam. No torch, no sam3, no HF token.
setup_onnx() {
    echo "Installing ONNX backend dependencies (osam + onnxruntime)..."
    ONNX_OVERRIDES=""
    # Environment markers cannot tell a Jetson from other aarch64 boards, so
    # swap in the CUDA 13 build here (PyPI's aarch64 wheel has Thor kernels).
    if [ "$(uname -m)" = "aarch64" ] && [ -f "$JETSON_RELEASE_FILE" ]; then
        echo "Jetson detected: installing onnxruntime-gpu (CUDA 13)"
        ONNX_OVERRIDES="$(mktemp)"
        printf '%s\n' 'osam[gpu]>=0.12.2,<0.13' 'onnxruntime-gpu[cuda,cudnn]==1.32.0' > "$ONNX_OVERRIDES"
    fi
    CONSTRAINTS="$(base_constraints)"
    uv pip install -r requirements-onnx.txt --constraint "$CONSTRAINTS" ${ONNX_OVERRIDES:+--override "$ONNX_OVERRIDES"}
    rm -f "$CONSTRAINTS"
    [ -n "$ONNX_OVERRIDES" ] && rm -f "$ONNX_OVERRIDES"
    "$VENV/bin/python" -c "import onnxruntime as o; print(f'onnxruntime {o.__version__} providers={o.get_available_providers()}')"
    echo "Setup complete (backend: onnx)"
}

setup_torch() {
    if [ -f "$JETSON_RELEASE_FILE" ]; then
        echo "PyTorch on Jetson needs a JetPack build of torch installed by hand; use backend: onnx" >&2
        exit 1
    fi
    CONSTRAINTS="$(base_constraints)"
    # Install PyTorch FIRST with the correct platform index. The index URL decides
    # whether the wheel has GPU kernels at all: a CPU wheel can never use a GPU,
    # no matter what the host hardware is.
    case "$PLATFORM" in
        linux-rocm)
            echo "Installing PyTorch with ROCm support (AMD GPUs)..."
            uv pip install "$TORCH" "$TORCHVISION" --constraint "$CONSTRAINTS" --index-url "$ROCM_INDEX"
            ;;
        linux-cuda)
            echo "Installing PyTorch with CUDA 12.8 support (NVIDIA GPUs)..."
            uv pip install "$TORCH" "$TORCHVISION" --constraint "$CONSTRAINTS" --index-url "$CUDA_INDEX"
            ;;
        linux-cpu)
            echo "Installing PyTorch (CPU only)..."
            uv pip install "$TORCH" "$TORCHVISION" --constraint "$CONSTRAINTS" --index-url "$CPU_INDEX"
            ;;
        *)
            echo "Installing PyTorch (standard, includes MPS on macOS)..."
            uv pip install "$TORCH" "$TORCHVISION" --constraint "$CONSTRAINTS"
            ;;
    esac

    # sam3 asks for torch via the SAM 3 README (2.7+); the wheel installed above
    # already satisfies that, so this will not replace the GPU wheel.
    echo "Installing remaining dependencies..."
    uv pip install -r requirements-torch.txt --constraint "$CONSTRAINTS"
    rm -f "$CONSTRAINTS"

    # Report what actually landed in the venv, including the GPU flavor. torch.version.cuda
    # is set for both CUDA and ROCm builds; torch.version.hip disambiguates them.
    "$VENV/bin/python" - <<'EOF' || echo "WARNING: torch did not import cleanly"
import torch
flavor = "CPU-only"
if getattr(torch.version, "hip", None):
    flavor = f"ROCm {torch.version.hip}"
elif torch.version.cuda:
    flavor = f"CUDA {torch.version.cuda}"
print(f"torch {torch.__version__} ({flavor})")
EOF
    echo "Setup complete (backend: torch, platform: $PLATFORM)"
}

MODE="${1:-}"
case "$MODE" in
    base) setup_base ;;
    onnx|torch)
        [ -f "$VENV_READY" ] || setup_base
        "setup_$MODE"
        ;;
    "") setup_base; setup_onnx ;;
    *)
        echo "usage: $0 [base|onnx|torch]" >&2
        exit 2
        ;;
esac
