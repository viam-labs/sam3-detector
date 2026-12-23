#!/bin/sh
# Runs once on the robot after install / `viam module reload`.
# Cloud reload ships source (not a PyInstaller bundle); this creates the venv
# with the shared base. The module installs its backend (onnx or torch) and
# downloads weights itself once the service's `backend` attribute is known.
set -e
cd "$(dirname "$0")"
SAM3_ROOT="$(pwd)"
# shellcheck disable=SC1091
. ./load_hf_env.sh

chmod +x run.sh setup.sh detect_target.sh download_checkpoint.sh login_hf.sh 2>/dev/null || true

write_start() {
    cat > start <<'EOF'
#!/bin/sh
exec "$(cd "$(dirname "$0")" && pwd)/run.sh" "$@"
EOF
    chmod +x start
}

write_start

if [ -f dist/main/main ] || [ -f dist/main ]; then
    echo "Packaged binary present; skipping ./setup.sh"
else
    ./setup.sh base
fi
exit 0
