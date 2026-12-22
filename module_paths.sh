#!/bin/sh
# Where the venv and downloaded weights live. Source with SAM3_ROOT set.
#
# viam-server can re-unpack a package without rerunning first_run.sh, wiping
# anything stored next to these scripts. VIAM_MODULE_DATA survives that, and
# module upgrades. Without it (local development) use the checkout.
if [ -n "${VIAM_MODULE_DATA:-}" ]; then
    DATA_DIR="$VIAM_MODULE_DATA"
    # One venv per dependency set and build target (which picks the torch wheel):
    # first_run.sh for a new version runs while the old version is still up, and
    # must not change packages under it.
    # shellcheck disable=SC1091
    . "$SAM3_ROOT/detect_target.sh"
    VENV="$DATA_DIR/venv-$(cd "$SAM3_ROOT" && { detect_sam3_target; cat requirements-*.txt setup.sh; } | cksum | cut -d' ' -f1)"
else
    DATA_DIR="$SAM3_ROOT"
    VENV="$SAM3_ROOT/.venv"
fi
# Written last by `setup.sh base`; without it the venv may be half-built.
# shellcheck disable=SC2034
VENV_READY="$VENV/.base-ready"
