#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

VENV_PYTHON=".venv/bin/python"
if [ ! -f "$VENV_PYTHON" ]; then
    echo "ERROR: venv not found at .venv/ — run setup.sh first" >&2
    exit 1
fi

# --- Isolate from Anaconda/Conda/Mamba environment contamination ---
# These env vars cause subprocess python calls to pick up Conda's site-packages
# instead of the venv's, breaking torch, aiohttp, and other venv-only packages.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE CONDA_SHLVL
unset MAMBA_ROOT_PREFIX _CONDA_SET_MAMBA_ROOT_PREFIX
unset PYTHONHOME  # never let an external PYTHONHOME override the venv

# Strip Anaconda/conda/mamba paths from PATH — keep venv bin first
_VENV_BIN="$(pwd)/.venv/bin"
_CLEAN_PATH="$_VENV_BIN"
IFS=':' read -ra _PATH_PARTS <<< "${PATH:-}"
for _p in "${_PATH_PARTS[@]}"; do
    case "$_p" in
        *anaconda*|*conda*|*miniforge*|*mambaforge*|*miniconda*)
            : ;;  # skip Conda dirs
        "$_VENV_BIN")
            : ;;  # already added
        *)
            _CLEAN_PATH="$_CLEAN_PATH:$_p"
            ;;
    esac
done
export PATH="$_CLEAN_PATH"

# Check torch is installed in venv; warn if missing (don't block startup)
if ! "$VENV_PYTHON" -c "import torch" 2>/dev/null; then
    echo "[Kovence Player] WARNING: PyTorch not found in venv." >&2
    echo "  Mithi v1 Flash offline TTS will not work until torch is installed:" >&2
    echo "  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu" >&2
fi

export PYTHONPATH="${PWD}/src${PYTHONPATH:+:$PYTHONPATH}"
if [ "${KOVENCE_NO_SYSTEMD_SCOPE:-0}" != "1" ] \
    && ! grep -Eq 'app\.slice/.*kovence(-|\\x2d)player' /proc/self/cgroup 2>/dev/null \
    && command -v systemd-run >/dev/null 2>&1 \
    && systemctl --user is-active --quiet basic.target >/dev/null 2>&1 \
    && systemd-run --user --scope --quiet --collect \
        --slice=app.slice \
        --description="Kovence Player" \
        --property=OOMPolicy=continue \
        -- true >/dev/null 2>&1; then
    exec systemd-run --user --scope --quiet --collect \
        --slice=app.slice \
        --description="Kovence Player" \
        --property=OOMPolicy=continue \
        -- "$VENV_PYTHON" -m livedub "$@"
fi
exec "$VENV_PYTHON" -m livedub "$@"
