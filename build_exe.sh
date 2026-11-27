#!/usr/bin/env bash
# =============================================================================
#  Kovence Player — Fully Packaged Windows 64-bit Installer (.exe) Builder
#  Runs natively on Linux (Ubuntu/Debian) or Git Bash/WSL — NO Wine required!
#
#  Bundles:
#    - Official Windows Python 3.12 embeddable runtime (isolated via ._pth)
#    - All win_amd64 Python wheels (PySide6-Essentials, faster-whisper,
#      python-mpv, edge-tts, deep-translator, imageio-ffmpeg w/ ffmpeg.exe, ...)
#    - Optional CPU PyTorch + Mithi v1 Flash offline TTS deps (on by default;
#      pass --lite / --no-mithi for a smaller Edge-TTS-only installer)
#    - Windows libmpv-2.dll (uses ./bin/libmpv-2.dll if present, else fetches
#      latest shinchiro x86_64 release and caches under ~/.cache/kovence-win-build)
#    - Native Windows GUI launcher (KovencePlayer.exe with orange K .ico)
#    - Full NSIS Modern UI Setup Installer (.exe) with Start Menu, Desktop
#      shortcut, Video "Open With" associations, and Add/Remove Uninstaller
#    - Staging happens in a temporary directory and is cleaned up automatically,
#      leaving ONLY the single self-contained .exe installer inside dist/!
#
#  Prerequisites on Ubuntu/Debian:
#    sudo apt-get update && sudo apt-get install -y nsis 7zip unzip curl
#
#  Usage:
#    ./build_exe.sh               # Full self-contained installer (incl. Mithi)
#    ./build_exe.sh --lite        # Smaller installer (Edge TTS only, no torch)
#    ./build_exe.sh --clean-cache # Re-download cached Windows runtime/wheels
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"

PKG_NAME="kovence-player"
APP_NAME="Kovence Player"
VERSION="1.0.2"
ARCH="win64"

PY_VER="3.12.10"
PY_MM="3.12"
PY_TAG="312"
PY_ABI="cp312"

WITH_MITHI=1
CLEAN_CACHE=0

for arg in "$@"; do
    case "$arg" in
        --with-mithi)
            WITH_MITHI=1
            ;;
        --no-mithi|--lite)
            WITH_MITHI=0
            ;;
        --clean-cache)
            CLEAN_CACHE=1
            ;;
        -h|--help)
            sed -n '2,27p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $arg" >&2
            echo "Run '$0 --help' for usage." >&2
            exit 1
            ;;
    esac
done

# Normalize version to 4 numeric fields for Windows PE VIProductVersion (X.Y.Z.W)
IFS='.' read -r _v1 _v2 _v3 _v4 <<< "${VERSION}"
VI_VERSION="${_v1:-1}.${_v2:-0}.${_v3:-0}.${_v4:-0}"

ROOT_DIR="${PWD}"
CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}/kovence-win-build"
PIP_CACHE_DIR="${CACHE_DIR}/pip"
BUILD_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/kovence-win-build.XXXXXX")"
trap 'rm -rf "${BUILD_ROOT}"' EXIT

STAGE_DIR="${BUILD_ROOT}/${PKG_NAME}_${VERSION}_${ARCH}"
NSI_DIR="${BUILD_ROOT}/nsis"

if [ "${WITH_MITHI}" -eq 1 ]; then
    OUT_EXE="${ROOT_DIR}/dist/${PKG_NAME}_${VERSION}_${ARCH}_setup.exe"
    EDITION_LABEL="Full (incl. Mithi Offline TTS)"
else
    OUT_EXE="${ROOT_DIR}/dist/${PKG_NAME}_${VERSION}_${ARCH}_lite_setup.exe"
    EDITION_LABEL="Lite (Edge TTS)"
fi

# Pick host Python for pip cross-download + SVG->ICO icon rendering
if [ -x ".venv/bin/python" ]; then
    HOST_PYTHON=".venv/bin/python"
elif [ -x "/opt/kovence-player/.venv/bin/python" ]; then
    HOST_PYTHON="/opt/kovence-player/.venv/bin/python"
else
    HOST_PYTHON="$(command -v python3 || command -v python || true)"
fi

if [ -z "${HOST_PYTHON}" ] || [ ! -x "${HOST_PYTHON}" ]; then
    echo "ERROR: Python 3 not found. Run ./setup.sh or install python3." >&2
    exit 1
fi

# --- Preflight tool checks ---
MISSING_TOOLS=()
command -v makensis >/dev/null 2>&1 || MISSING_TOOLS+=("nsis")
command -v unzip >/dev/null 2>&1 || MISSING_TOOLS+=("unzip")
if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
    MISSING_TOOLS+=("curl")
fi
if [ ! -f "bin/libmpv-2.dll" ] && [ ! -f "${CACHE_DIR}/libmpv/libmpv-2.dll" ]; then
    if ! command -v 7z >/dev/null 2>&1 && ! command -v 7zz >/dev/null 2>&1; then
        MISSING_TOOLS+=("7zip")
    fi
fi

if [ "${#MISSING_TOOLS[@]}" -gt 0 ]; then
    echo "ERROR: Missing required build tools: ${MISSING_TOOLS[*]}" >&2
    echo "Install them on Ubuntu/Debian with:" >&2
    echo "  sudo apt-get update && sudo apt-get install -y ${MISSING_TOOLS[*]}" >&2
    exit 1
fi

download_file() {
    local url="$1"
    local dest="$2"
    local tmp="${dest}.part"
    rm -f "${tmp}"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --retry-delay 2 -o "${tmp}" "${url}"
    else
        wget -O "${tmp}" "${url}"
    fi
    mv -f "${tmp}" "${dest}"
}

if [ "${CLEAN_CACHE}" -eq 1 ]; then
    echo "Cleaning Windows build cache (${CACHE_DIR})..."
    rm -rf "${CACHE_DIR}"
fi

mkdir -p "${CACHE_DIR}" "${PIP_CACHE_DIR}" "${NSI_DIR}" dist
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/python"

echo "================================================================="
echo "  Building ${APP_NAME} ${VERSION} Windows Installer (${EDITION_LABEL})"
echo "  Output: ${OUT_EXE}"
echo "================================================================="

# -----------------------------------------------------------------------------
# [1/7] Generate multi-resolution Windows .ico from resources/icons/kovence-player.svg
# -----------------------------------------------------------------------------
echo "[1/7] Generating multi-size Windows icon (kovence-player.ico)..."
ICO_PATH="${NSI_DIR}/kovence-player.ico"
QT_QPA_PLATFORM=offscreen "${HOST_PYTHON}" - "${ICO_PATH}" <<'PYEOF'
import struct
import sys
from pathlib import Path
from PySide6.QtCore import QBuffer, QIODevice, QSize
from PySide6.QtGui import QGuiApplication, QIcon, QImage

out_ico = Path(sys.argv[1])
svg_path = Path("resources/icons/kovence-player.svg")
if not svg_path.exists():
    raise SystemExit(f"Missing icon source: {svg_path}")

app = QGuiApplication(sys.argv)
icon = QIcon(str(svg_path))

def make_bmp_dib(img: QImage) -> bytes:
    rgba = img.convertToFormat(QImage.Format.Format_ARGB32)
    w, h = rgba.width(), rgba.height()
    # BITMAPINFOHEADER (40 bytes): height = 2*h (XOR bitmap + AND mask)
    xor_bytes = bytearray()
    bpl = rgba.bytesPerLine()
    raw = bytes(rgba.constBits())
    for y in range(h - 1, -1, -1):
        row_start = y * bpl
        xor_bytes.extend(raw[row_start : row_start + w * 4])
    and_stride = ((w + 31) // 32) * 4
    and_mask = bytes(and_stride * h)
    header = struct.pack(
        "<IIIHHIIIIII",
        40,              # biSize
        w,               # biWidth
        h * 2,           # biHeight (XOR + AND)
        1,               # biPlanes
        32,              # biBitCount (BGRA)
        0,               # biCompression (BI_RGB)
        len(xor_bytes) + len(and_mask),
        0, 0, 0, 0,
    )
    return header + bytes(xor_bytes) + and_mask

def make_png_bytes(img: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())

entries: list[tuple[int, int, bytes]] = []
for sz in (16, 20, 24, 32, 40, 48, 64):
    img = icon.pixmap(QSize(sz, sz)).toImage()
    entries.append((sz, sz, make_bmp_dib(img)))

img256 = icon.pixmap(QSize(256, 256)).toImage()
entries.append((256, 256, make_png_bytes(img256)))

# ICO header (6 bytes) + 16-byte directory per image + image blobs
offset = 6 + 16 * len(entries)
header = struct.pack("<HHH", 0, 1, len(entries))
directory = bytearray()
blobs = bytearray()
for w, h, blob in entries:
    wb = 0 if w >= 256 else w
    hb = 0 if h >= 256 else h
    directory.extend(struct.pack("<BBBBHHII", wb, hb, 0, 0, 1, 32, len(blob), offset))
    blobs.extend(blob)
    offset += len(blob)

out_ico.parent.mkdir(parents=True, exist_ok=True)
out_ico.write_bytes(header + bytes(directory) + bytes(blobs))
print(f"Generated {out_ico} ({len(entries)} sizes: 16..256, {out_ico.stat().st_size} bytes)")
PYEOF

# -----------------------------------------------------------------------------
# [2/7] Download & unpack official Windows Python embeddable runtime
# -----------------------------------------------------------------------------
echo "[2/7] Preparing Windows Python ${PY_VER} embeddable runtime..."
PY_ZIP="${CACHE_DIR}/python-${PY_VER}-embed-amd64.zip"
PY_URL="https://www.python.org/ftp/python/${PY_VER}/python-${PY_VER}-embed-amd64.zip"
if [ ! -f "${PY_ZIP}" ]; then
    echo "  Downloading ${PY_URL}..."
    download_file "${PY_URL}" "${PY_ZIP}"
fi

unzip -q -o "${PY_ZIP}" -d "${STAGE_DIR}/python"

# Configure isolated ._pth so pythonw.exe loads bundled site-packages + ../src
# and ignores any conflicting system/Conda Python installations on Windows.
cat > "${STAGE_DIR}/python/python${PY_TAG}._pth" <<EOF
python${PY_TAG}.zip
.
Lib/site-packages
../src
import site
EOF

SITE_PACKAGES="${STAGE_DIR}/python/Lib/site-packages"
mkdir -p "${SITE_PACKAGES}"

# -----------------------------------------------------------------------------
# [3/7] Install Windows (win_amd64) Python packages into bundled site-packages
# -----------------------------------------------------------------------------
echo "[3/7] Installing Windows (win_amd64, Python ${PY_MM}) packages..."
PIP_WIN_ARGS=(
    --target "${SITE_PACKAGES}"
    --platform win_amd64
    --python-version "${PY_MM}"
    --implementation cp
    --abi "${PY_ABI}"
    --only-binary=:all:
    --upgrade
    --no-compile
    --cache-dir "${PIP_CACHE_DIR}"
)

# Use PySide6-Essentials (QtCore, QtGui, QtWidgets, QtOpenGLWidgets, QtSvg + plugins)
# to avoid bundling ~250 MB of unused QtWebEngine / QtPdf binaries.
CORE_PKGS=(
    "PySide6-Essentials>=6.6.0"
    "python-mpv>=1.0.5"
    "faster-whisper>=1.0.0"
    "deep-translator>=1.11.4"
    "edge-tts>=6.1.12"
    "imageio-ffmpeg>=0.4.9"
    "mutagen>=1.47.0"
    "platformdirs>=4.2.0"
    "requests>=2.31.0"
    "numpy>=1.24.0"
    "certifi>=2024.2.2"
    "yt-dlp[default]>=2025.12.08"
    "deno>=2.0.0"
)

if [ "${WITH_MITHI}" -eq 1 ]; then
    echo "  Resolving Core + CPU PyTorch + Mithi v1 Flash offline TTS Windows dependencies..."
    MITHI_PKGS=(
        "torch"
        "torchaudio"
        "misaki==0.7.4"
        "espeakng-loader>=0.2.4"
        "phonemizer-fork>=3.3.2"
        "soundfile>=0.12.1"
        "num2words>=0.5"
        "transformers>=5.0"
        "safetensors>=0.4"
        "sentencepiece>=0.2"
    )
    "${HOST_PYTHON}" -m pip install "${PIP_WIN_ARGS[@]}" \
        --index-url "https://download.pytorch.org/whl/cpu" \
        --extra-index-url "https://pypi.org/simple" \
        "${CORE_PKGS[@]}" "${MITHI_PKGS[@]}"
else
    "${HOST_PYTHON}" -m pip install "${PIP_WIN_ARGS[@]}" "${CORE_PKGS[@]}"
fi

# Verify bundled Windows ffmpeg binary exists via imageio-ffmpeg
if ! find "${SITE_PACKAGES}/imageio_ffmpeg" -maxdepth 3 -iname "ffmpeg*.exe" | grep -q .; then
    echo "WARNING: imageio-ffmpeg Windows binary not found under ${SITE_PACKAGES}/imageio_ffmpeg" >&2
fi

# Expose bundled deno.exe on PATH inside %EXEDIR%\bin for yt-dlp-ejs JS runtime
DENO_WIN_BIN="$(find "${SITE_PACKAGES}" -maxdepth 3 -iname "deno.exe" | head -n 1 || true)"
if [ -n "${DENO_WIN_BIN}" ] && [ -f "${DENO_WIN_BIN}" ]; then
    mkdir -p "${STAGE_DIR}/bin"
    cp -f "${DENO_WIN_BIN}" "${STAGE_DIR}/bin/deno.exe"
    echo "  Bundled deno.exe for YouTube JS challenge resolution"
else
    echo "WARNING: deno.exe was not found inside ${SITE_PACKAGES}" >&2
fi

# Trim bloat (unused Qt QML/examples/headers/stubs and __pycache__)
rm -rf "${SITE_PACKAGES}/PySide6/examples" \
       "${SITE_PACKAGES}/PySide6/include" \
       "${SITE_PACKAGES}/PySide6/typeshed" \
       "${SITE_PACKAGES}/PySide6/qml" \
       "${SITE_PACKAGES}/PySide6/translations" \
       "${SITE_PACKAGES}/PySide6/Qt/qml" \
       "${SITE_PACKAGES}/PySide6/Qt/translations" \
       "${SITE_PACKAGES}/shiboken6/include" \
       "${SITE_PACKAGES}/torch/include" \
       "${SITE_PACKAGES}/torch/test" 2>/dev/null || true
find "${SITE_PACKAGES}" -name "*.pyi" -delete 2>/dev/null || true
find "${STAGE_DIR}" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "${STAGE_DIR}" -name "*.pyc" -delete 2>/dev/null || true

# -----------------------------------------------------------------------------
# [4/7] Bundle Windows libmpv-2.dll
# -----------------------------------------------------------------------------
echo "[4/7] Bundling Windows libmpv-2.dll..."
CACHED_MPV_DIR="${CACHE_DIR}/libmpv"
mkdir -p "${CACHED_MPV_DIR}"

if [ -f "bin/libmpv-2.dll" ]; then
    echo "  Using local bin/libmpv-2.dll"
    cp -f bin/*.dll "${STAGE_DIR}/bin/"
elif [ -f "${CACHED_MPV_DIR}/libmpv-2.dll" ]; then
    echo "  Using cached ${CACHED_MPV_DIR}/libmpv-2.dll"
    cp -f "${CACHED_MPV_DIR}"/*.dll "${STAGE_DIR}/bin/"
else
    echo "  Fetching latest x86_64 Windows libmpv release from shinchiro/mpv-winbuild-cmake..."
    MPV_API_JSON="${CACHE_DIR}/mpv_release.json"
    download_file "https://api.github.com/repos/shinchiro/mpv-winbuild-cmake/releases/latest" "${MPV_API_JSON}"

    read -r MPV_NAME MPV_URL < <(
        "${HOST_PYTHON}" - "${MPV_API_JSON}" <<'PYEOF'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
assets = data.get("assets") or []
# Prefer broad x86_64 compatibility (avoid -v3- AVX2-only build when standard build exists)
preferred = [a for a in assets if a["name"].startswith("mpv-dev-x86_64-") and "-v3-" not in a["name"] and a["name"].endswith(".7z")]
fallback = [a for a in assets if "dev-x86_64" in a["name"] and a["name"].endswith(".7z")]
pick = (preferred or fallback)
if not pick:
    raise SystemExit("Could not find mpv-dev-x86_64*.7z in latest GitHub release")
print(pick[0]["name"], pick[0]["browser_download_url"])
PYEOF
    )

    MPV_ARCHIVE="${CACHE_DIR}/${MPV_NAME}"
    if [ ! -f "${MPV_ARCHIVE}" ]; then
        echo "  Downloading ${MPV_NAME}..."
        download_file "${MPV_URL}" "${MPV_ARCHIVE}"
    fi

    SEVENZ="$(command -v 7z || command -v 7zz)"
    MPV_TMP="${BUILD_ROOT}/mpv_extract"
    rm -rf "${MPV_TMP}"
    mkdir -p "${MPV_TMP}"
    "${SEVENZ}" x -y -o"${MPV_TMP}" "${MPV_ARCHIVE}" "*.dll" >/dev/null

    FOUND_DLL="$(find "${MPV_TMP}" -iname "libmpv-2.dll" | head -n 1 || true)"
    if [ -z "${FOUND_DLL}" ]; then
        echo "ERROR: libmpv-2.dll was not found inside ${MPV_ARCHIVE}" >&2
        exit 1
    fi
    find "${MPV_TMP}" -iname "*.dll" -exec cp -f {} "${CACHED_MPV_DIR}/" \;
    rm -rf "${MPV_TMP}"
    cp -f "${CACHED_MPV_DIR}"/*.dll "${STAGE_DIR}/bin/"
    echo "  Bundled libmpv-2.dll ($(ls -lh "${STAGE_DIR}/bin/libmpv-2.dll" | awk '{print $5}'))"
fi

# -----------------------------------------------------------------------------
# [5/7] Stage application source, resources, and compile native GUI launcher
# -----------------------------------------------------------------------------
echo "[5/7] Staging app source, resources, and compiling KovencePlayer.exe launcher..."
cp -r src "${STAGE_DIR}/"
cp -r resources "${STAGE_DIR}/"
rm -rf "${STAGE_DIR}/resources/icons/png"
cp -f "${ICO_PATH}" "${STAGE_DIR}/resources/icons/kovence-player.ico"
cp -f pyproject.toml requirements.txt README.md "${STAGE_DIR}/"
find "${STAGE_DIR}/src" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# Optional Windows console debug helper (useful for troubleshooting)
cat > "${STAGE_DIR}/KovencePlayer-Debug.bat" <<'EOF'
@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PATH=%~dp0bin;%~dp0python;%PATH%"
"%~dp0python\python.exe" -m livedub --debug %*
pause
EOF

LAUNCHER_NSI="${NSI_DIR}/launcher.nsi"
cat > "${LAUNCHER_NSI}" <<EOF
Unicode True
SilentInstall silent
RequestExecutionLevel user
Icon "${ICO_PATH}"
OutFile "${STAGE_DIR}/KovencePlayer.exe"
Caption "${APP_NAME}"
VIProductVersion "${VI_VERSION}"
VIAddVersionKey "ProductName" "${APP_NAME}"
VIAddVersionKey "FileDescription" "${APP_NAME} - AI Video Player with Live Dubbing"
VIAddVersionKey "CompanyName" "Kovence"
VIAddVersionKey "FileVersion" "${VI_VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License"

!include "FileFunc.nsh"

Section ""
    \${GetParameters} \$0
    SetOutPath "\$EXEDIR"
    System::Call 'Kernel32::SetEnvironmentVariableW(w "PYTHONHOME", i 0)'
    System::Call 'Kernel32::SetEnvironmentVariableW(w "PYTHONPATH", i 0)'
    System::Call 'Kernel32::SetEnvironmentVariableW(w "PYTHONNOUSERSITE", w "1")'
    ReadEnvStr \$1 "PATH"
    System::Call 'Kernel32::SetEnvironmentVariableW(w "PATH", w "\$EXEDIR\\bin;\$EXEDIR\\python;\$1")'
    Exec '"\$EXEDIR\\python\\pythonw.exe" -m livedub \$0'
SectionEnd
EOF

makensis -NOCD -V2 "${LAUNCHER_NSI}"

# -----------------------------------------------------------------------------
# [6/7] Build full Windows Setup Installer (.exe) via NSIS
# -----------------------------------------------------------------------------
echo "[6/7] Compiling Windows Setup Installer (${OUT_EXE}) — LZMA solid compression..."
INSTALLED_KB=$(du -sk "${STAGE_DIR}" | awk '{print $1}')

INSTALLER_NSI="${NSI_DIR}/installer.nsi"
cat > "${INSTALLER_NSI}" <<EOF
Unicode True
!include "MUI2.nsh"
!include "x64.nsh"

!define APP_NAME "${APP_NAME}"
!define APP_EXE "KovencePlayer.exe"
!define APP_VERSION "${VERSION}"
!define APP_PUBLISHER "Kovence"
!define UNINST_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\${PKG_NAME}"
!define APP_PATHS_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\\${APP_EXE}"

Name "\${APP_NAME} \${APP_VERSION}"
OutFile "${OUT_EXE}"
InstallDir "\$PROGRAMFILES64\\\${APP_NAME}"
InstallDirRegKey HKLM "\${UNINST_KEY}" "InstallLocation"
RequestExecutionLevel admin
SetCompressor /SOLID lzma
SetCompressorDictSize 32

!define MUI_ABORTWARNING
!define MUI_ICON "${ICO_PATH}"
!define MUI_UNICON "${ICO_PATH}"
!define MUI_FINISHPAGE_RUN "\$INSTDIR\\\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Launch \${APP_NAME}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

VIProductVersion "${VI_VERSION}"
VIAddVersionKey /LANG=\${LANG_ENGLISH} "ProductName" "\${APP_NAME}"
VIAddVersionKey /LANG=\${LANG_ENGLISH} "FileDescription" "\${APP_NAME} \${APP_VERSION} Setup Installer"
VIAddVersionKey /LANG=\${LANG_ENGLISH} "CompanyName" "\${APP_PUBLISHER}"
VIAddVersionKey /LANG=\${LANG_ENGLISH} "FileVersion" "${VI_VERSION}"
VIAddVersionKey /LANG=\${LANG_ENGLISH} "ProductVersion" "\${APP_VERSION}"
VIAddVersionKey /LANG=\${LANG_ENGLISH} "LegalCopyright" "MIT License"

Function .onInit
    \${IfNot} \${RunningX64}
        MessageBox MB_OK|MB_ICONSTOP "\${APP_NAME} requires 64-bit Windows 10 or Windows 11."
        Abort
    \${EndIf}
    SetRegView 64
    SetShellVarContext all
FunctionEnd

Function un.onInit
    SetRegView 64
    SetShellVarContext all
FunctionEnd

!macro STOP_KOVENCE_PROCESSES TARGET_DIR UNIQ
    IfFileExists "\${TARGET_DIR}\\*.*" 0 stop_done_\${UNIQ}
        DetailPrint "Stopping running \${APP_NAME} processes..."
        System::Call 'Kernel32::SetEnvironmentVariableW(w "KOVENCE_STOP_DIR", w "\${TARGET_DIR}")'
        nsExec::ExecToLog '"\$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -Command "\$\$dir = [System.IO.Path]::GetFullPath(\$\$env:KOVENCE_STOP_DIR).TrimEnd([char]92) + [char]92; \$\$match = { try { \$\$_.Path -and \$\$_.Path.StartsWith(\$\$dir, [System.StringComparison]::OrdinalIgnoreCase) } catch { \$\$false } }; \$\$procs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object \$\$match); foreach (\$\$p in \$\$procs) { try { if (\$\$p.CloseMainWindow()) { \$\$null = \$\$p.WaitForExit(1500) } } catch {} }; \$\$procs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object \$\$match); foreach (\$\$p in \$\$procs) { try { Stop-Process -Id \$\$p.Id -Force -ErrorAction SilentlyContinue; \$\$null = \$\$p.WaitForExit(3000) } catch {} }"'
        nsExec::ExecToLog '"\$SYSDIR\\taskkill.exe" /F /IM "\${APP_EXE}" /T'
        Sleep 400

        ; Wait briefly for Windows/AV handles on libmpv-2.dll to clear before overwriting
        StrCpy \$R0 0
    stop_wait_loop_\${UNIQ}:
        IfFileExists "\${TARGET_DIR}\\bin\\libmpv-2.dll" 0 stop_done_\${UNIQ}
        SetFileAttributes "\${TARGET_DIR}\\bin\\libmpv-2.dll" NORMAL
        ClearErrors
        Delete "\${TARGET_DIR}\\bin\\libmpv-2.dll"
        IfErrors 0 stop_done_\${UNIQ}
        IntOp \$R0 \$R0 + 1
        IntCmp \$R0 10 stop_rename_fallback_\${UNIQ} 0 stop_rename_fallback_\${UNIQ}
        Sleep 300
        Goto stop_wait_loop_\${UNIQ}

    stop_rename_fallback_\${UNIQ}:
        GetTempFileName \$R1
        Delete "\$R1"
        ClearErrors
        Rename "\${TARGET_DIR}\\bin\\libmpv-2.dll" "\$R1"
        IfErrors stop_local_rename_\${UNIQ}
        Delete /REBOOTOK "\$R1"
        Goto stop_done_\${UNIQ}

    stop_local_rename_\${UNIQ}:
        ClearErrors
        Rename "\${TARGET_DIR}\\bin\\libmpv-2.dll" "\${TARGET_DIR}\\bin\\libmpv-2.dll.old"
        IfErrors stop_done_\${UNIQ}
        Delete /REBOOTOK "\${TARGET_DIR}\\bin\\libmpv-2.dll.old"
    stop_done_\${UNIQ}:
!macroend

Section "\${APP_NAME} (Required)" SecCore
    SectionIn RO
    SetOutPath "\$INSTDIR"

    !insertmacro STOP_KOVENCE_PROCESSES "\$INSTDIR" "install"

    ; Clean previous runtime files on upgrade while preserving user data in %APPDATA%
    RMDir /r "\$INSTDIR\\src"
    RMDir /r "\$INSTDIR\\python"
    RMDir /r "\$INSTDIR\\bin"
    RMDir /r "\$INSTDIR\\resources"

    File /r "${STAGE_DIR}/*"

    WriteUninstaller "\$INSTDIR\\Uninstall.exe"

    ; Register in Windows Add/Remove Programs
    WriteRegStr HKLM "\${UNINST_KEY}" "DisplayName" "\${APP_NAME}"
    WriteRegStr HKLM "\${UNINST_KEY}" "DisplayVersion" "\${APP_VERSION}"
    WriteRegStr HKLM "\${UNINST_KEY}" "Publisher" "\${APP_PUBLISHER}"
    WriteRegStr HKLM "\${UNINST_KEY}" "InstallLocation" "\$INSTDIR"
    WriteRegStr HKLM "\${UNINST_KEY}" "DisplayIcon" "\$INSTDIR\\\${APP_EXE},0"
    WriteRegStr HKLM "\${UNINST_KEY}" "UninstallString" '"\$INSTDIR\\Uninstall.exe"'
    WriteRegStr HKLM "\${UNINST_KEY}" "QuietUninstallString" '"\$INSTDIR\\Uninstall.exe" /S'
    WriteRegDWORD HKLM "\${UNINST_KEY}" "NoModify" 1
    WriteRegDWORD HKLM "\${UNINST_KEY}" "NoRepair" 1
    WriteRegDWORD HKLM "\${UNINST_KEY}" "EstimatedSize" ${INSTALLED_KB}

    ; App Paths registration (enables running KovencePlayer.exe from Run dialog / shell)
    WriteRegStr HKLM "\${APP_PATHS_KEY}" "" "\$INSTDIR\\\${APP_EXE}"
    WriteRegStr HKLM "\${APP_PATHS_KEY}" "Path" "\$INSTDIR;\$INSTDIR\\bin"
SectionEnd

Section "Start Menu Shortcuts" SecStartMenu
    CreateDirectory "\$SMPROGRAMS\\\${APP_NAME}"
    CreateShortcut "\$SMPROGRAMS\\\${APP_NAME}\\\${APP_NAME}.lnk" "\$INSTDIR\\\${APP_EXE}" "" "\$INSTDIR\\\${APP_EXE}" 0
    nsExec::ExecToLog '"\$INSTDIR\\python\\pythonw.exe" -s -m livedub.utils.win_shell --shortcut-appid "\$SMPROGRAMS\\\${APP_NAME}\\\${APP_NAME}.lnk"'
    CreateShortcut "\$SMPROGRAMS\\\${APP_NAME}\\Uninstall \${APP_NAME}.lnk" "\$INSTDIR\\Uninstall.exe" "" "\$INSTDIR\\Uninstall.exe" 0
SectionEnd

Section "Desktop Shortcut" SecDesktop
    CreateShortcut "\$DESKTOP\\\${APP_NAME}.lnk" "\$INSTDIR\\\${APP_EXE}" "" "\$INSTDIR\\\${APP_EXE}" 0
    nsExec::ExecToLog '"\$INSTDIR\\python\\pythonw.exe" -s -m livedub.utils.win_shell --shortcut-appid "\$DESKTOP\\\${APP_NAME}.lnk"'
SectionEnd

Section "Register Video 'Open With' Menu" SecFileAssoc
    WriteRegStr HKLM "Software\\Classes\\Applications\\\${APP_EXE}" "FriendlyAppName" "\${APP_NAME}"
    WriteRegStr HKLM "Software\\Classes\\Applications\\\${APP_EXE}\\DefaultIcon" "" "\$INSTDIR\\\${APP_EXE},0"
    WriteRegStr HKLM "Software\\Classes\\Applications\\\${APP_EXE}\\shell\\open\\command" "" '"\$INSTDIR\\\${APP_EXE}" "%1"'

    !macro ADD_OPENWITH EXT
        WriteRegStr HKLM "Software\\Classes\\Applications\\\${APP_EXE}\\SupportedTypes" "\${EXT}" ""
        WriteRegStr HKLM "Software\\Classes\\\${EXT}\\OpenWithList\\\${APP_EXE}" "" ""
    !macroend

    !insertmacro ADD_OPENWITH ".mp4"
    !insertmacro ADD_OPENWITH ".mkv"
    !insertmacro ADD_OPENWITH ".webm"
    !insertmacro ADD_OPENWITH ".avi"
    !insertmacro ADD_OPENWITH ".mov"
    !insertmacro ADD_OPENWITH ".m4v"
    !insertmacro ADD_OPENWITH ".mp3"
    !insertmacro ADD_OPENWITH ".flac"
    !insertmacro ADD_OPENWITH ".wav"
    !insertmacro ADD_OPENWITH ".m4a"
    !insertmacro ADD_OPENWITH ".opus"
    !insertmacro ADD_OPENWITH ".m3u8"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
    !insertmacro MUI_DESCRIPTION_TEXT \${SecCore} "Core \${APP_NAME} application, bundled Python runtime, Whisper ASR, FFmpeg, and libmpv."
    !insertmacro MUI_DESCRIPTION_TEXT \${SecStartMenu} "Create Start Menu shortcuts for \${APP_NAME}."
    !insertmacro MUI_DESCRIPTION_TEXT \${SecDesktop} "Create a Desktop shortcut for \${APP_NAME}."
    !insertmacro MUI_DESCRIPTION_TEXT \${SecFileAssoc} "Add \${APP_NAME} to the Windows 'Open with' menu for common video and audio formats."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
    !insertmacro STOP_KOVENCE_PROCESSES "\$INSTDIR" "uninstall"

    Delete "\$DESKTOP\\\${APP_NAME}.lnk"
    RMDir /r "\$SMPROGRAMS\\\${APP_NAME}"

    DeleteRegKey HKLM "\${UNINST_KEY}"
    DeleteRegKey HKLM "\${APP_PATHS_KEY}"
    DeleteRegKey HKLM "Software\\Classes\\Applications\\\${APP_EXE}"

    !macro DEL_OPENWITH EXT
        DeleteRegKey HKLM "Software\\Classes\\\${EXT}\\OpenWithList\\\${APP_EXE}"
    !macroend

    !insertmacro DEL_OPENWITH ".mp4"
    !insertmacro DEL_OPENWITH ".mkv"
    !insertmacro DEL_OPENWITH ".webm"
    !insertmacro DEL_OPENWITH ".avi"
    !insertmacro DEL_OPENWITH ".mov"
    !insertmacro DEL_OPENWITH ".m4v"
    !insertmacro DEL_OPENWITH ".mp3"
    !insertmacro DEL_OPENWITH ".flac"
    !insertmacro DEL_OPENWITH ".wav"
    !insertmacro DEL_OPENWITH ".m4a"
    !insertmacro DEL_OPENWITH ".opus"
    !insertmacro DEL_OPENWITH ".m3u8"

    RMDir /r "\$INSTDIR"
SectionEnd
EOF

makensis -NOCD -V2 "${INSTALLER_NSI}"

# -----------------------------------------------------------------------------
# [7/7] Summary
# -----------------------------------------------------------------------------
echo "[7/7] Done! Windows Installer built successfully:"
ls -lh "${OUT_EXE}"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${OUT_EXE}"
fi
if command -v file >/dev/null 2>&1; then
    file "${OUT_EXE}"
fi
echo ""
echo "Copy ${OUT_EXE} to any 64-bit Windows 10/11 PC and double-click to install."
