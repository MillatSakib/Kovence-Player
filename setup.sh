#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[Kovence Player] Installing Ubuntu system dependencies..."
if command -v apt-get >/dev/null 2>&1; then
    if apt-cache show libmpv2 >/dev/null 2>&1; then
        MPV_PKG="libmpv2"
    else
        MPV_PKG="libmpv1"
    fi
    sudo apt-get update
    sudo apt-get install -y python3-venv python3-pip "$MPV_PKG" libmpv-dev libxcb-cursor0 fonts-noto-core
fi

echo "[Kovence Player] Creating virtual environment (.venv)..."
# Prefer system Python (/usr/bin/python3) over Anaconda/Conda Python to avoid
# RPATH conflicts with system libmpv (libstdc++, libgcc_s, libcrypto, glib).
if [ -x "/usr/bin/python3" ]; then
    PYTHON_BIN="/usr/bin/python3"
else
    PYTHON_BIN="python3"
fi
echo "[Kovence Player] Using Python: $($PYTHON_BIN --version) ($PYTHON_BIN)"
"$PYTHON_BIN" -m venv --clear .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# --- Optional: Mithi v1 Flash offline TTS (11 Indian languages incl. Bengali) ---
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Optional: Mithi v1 Flash (offline TTS — 11 Indian languages incl. Bengali)"
echo "  Requires ~1.5 GB (torch + Mithi deps + ~200 MB model)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
read -r -p "  Install Mithi v1 Flash offline TTS? [y/N] " mithi_choice || mithi_choice="n"
if [[ "$mithi_choice" =~ ^[Yy]$ ]]; then
    echo "[Kovence Player] Installing PyTorch (CPU) and Mithi v1 Flash dependencies..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install "misaki==0.7.4" espeakng-loader phonemizer-fork soundfile num2words \
        transformers safetensors sentencepiece
    echo "[Kovence Player] Mithi v1 Flash dependencies installed. Download the model from Tools → Model Manager after launch."
else
    echo "[Kovence Player] Skipping Mithi v1 Flash. Install it later with:"
    echo "  .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu"
    echo "  .venv/bin/pip install 'misaki==0.7.4' espeakng-loader phonemizer-fork soundfile num2words transformers safetensors sentencepiece"
fi

echo ""
echo "[Kovence Player] Setup complete! Run ./run.sh to launch."
