#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[LiveDub Player] Installing Ubuntu system dependencies..."
if command -v apt-get >/dev/null 2>&1; then
    if apt-cache show libmpv2 >/dev/null 2>&1; then
        MPV_PKG="libmpv2"
    else
        MPV_PKG="libmpv1"
    fi
    sudo apt-get update
    sudo apt-get install -y python3-venv python3-pip "$MPV_PKG" libmpv-dev libxcb-cursor0 fonts-noto-core
fi

echo "[LiveDub Player] Creating virtual environment (.venv)..."
# Prefer system Python (/usr/bin/python3) over Anaconda/Conda Python to avoid
# RPATH conflicts with system libmpv (libstdc++, libgcc_s, libcrypto, glib).
if [ -x "/usr/bin/python3" ]; then
    PYTHON_BIN="/usr/bin/python3"
else
    PYTHON_BIN="python3"
fi
echo "[LiveDub Player] Using Python: $($PYTHON_BIN --version) ($PYTHON_BIN)"
"$PYTHON_BIN" -m venv --clear .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

echo "[LiveDub Player] Setup complete! Run ./run.sh to launch."
