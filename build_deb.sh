#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PKG_NAME="kovence-player"
VERSION="1.2.0"
ARCH="amd64"
BUILD_DIR="dist/deb_build/${PKG_NAME}_${VERSION}_${ARCH}"
OUT_DEB="dist/${PKG_NAME}_${VERSION}_${ARCH}.deb"

echo "[1/5] Generating PNG icon sizes from resources/icons/kovence-player.svg..."
mkdir -p resources/icons/png
QT_QPA_PLATFORM=offscreen .venv/bin/python -c "
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtCore import QSize
import sys

app = QGuiApplication(sys.argv)
icon = QIcon('resources/icons/kovence-player.svg')
for sz in (48, 128, 256):
    pm = icon.pixmap(QSize(sz, sz))
    pm.save(f'resources/icons/png/kovence-player-{sz}.png', 'PNG')
print('Generated PNG icons: 48, 128, 256')
"

echo "[2/5] Staging Debian package directory..."
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}/DEBIAN"
mkdir -p "${BUILD_DIR}/opt/${PKG_NAME}"
mkdir -p "${BUILD_DIR}/usr/bin"
mkdir -p "${BUILD_DIR}/usr/share/applications"
mkdir -p "${BUILD_DIR}/usr/share/icons/hicolor/scalable/apps"
mkdir -p "${BUILD_DIR}/usr/share/icons/hicolor/48x48/apps"
mkdir -p "${BUILD_DIR}/usr/share/icons/hicolor/128x128/apps"
mkdir -p "${BUILD_DIR}/usr/share/icons/hicolor/256x256/apps"

cp -r src "${BUILD_DIR}/opt/${PKG_NAME}/"
cp -r resources "${BUILD_DIR}/opt/${PKG_NAME}/"
cp pyproject.toml requirements.txt README.md "${BUILD_DIR}/opt/${PKG_NAME}/"

echo "[3/5] Bundling self-contained .venv (all Python packages & libraries)..."
cp -a .venv "${BUILD_DIR}/opt/${PKG_NAME}/.venv"
# Remove broken symlinks and dangling .so symlinks that cause dpkg/tar to fail
find "${BUILD_DIR}/opt/${PKG_NAME}/.venv" -type l ! -e -delete 2>/dev/null || true
# Remove problematic QML stub dirs that contain broken symlinks inside PySide6
find "${BUILD_DIR}/opt/${PKG_NAME}/.venv" -path "*/PySide6/Qt/qml*" -name "*.so" ! -e -delete 2>/dev/null || true
find "${BUILD_DIR}/opt/${PKG_NAME}/.venv" -path "*/PySide6/Qt/qml*" -type d -empty -delete 2>/dev/null || true
find "${BUILD_DIR}/opt/${PKG_NAME}/" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# Rewrite any workspace-specific paths inside .venv to /opt/kovence-player/.venv
OLD_VENV_PATH="${PWD}/.venv"
NEW_VENV_PATH="/opt/${PKG_NAME}/.venv"
for f in "${BUILD_DIR}/opt/${PKG_NAME}/.venv/bin/"* "${BUILD_DIR}/opt/${PKG_NAME}/.venv/pyvenv.cfg"; do
    if [ -f "$f" ] && [ ! -L "$f" ]; then
        if grep -q "${OLD_VENV_PATH}" "$f" 2>/dev/null; then
            sed -i "s|${OLD_VENV_PATH}|${NEW_VENV_PATH}|g" "$f"
        fi
    fi
done
# Ensure editable .pth points to /opt/kovence-player/src
find "${BUILD_DIR}/opt/${PKG_NAME}/.venv" -name "*livedub*.pth" -o -name "*kovence*.pth" | while read -r pth; do
    echo "/opt/${PKG_NAME}/src" > "$pth"
done

cp kovence-player.desktop "${BUILD_DIR}/usr/share/applications/kovence-player.desktop"
cp resources/icons/kovence-player.svg "${BUILD_DIR}/usr/share/icons/hicolor/scalable/apps/kovence-player.svg"
cp resources/icons/png/kovence-player-48.png "${BUILD_DIR}/usr/share/icons/hicolor/48x48/apps/kovence-player.png"
cp resources/icons/png/kovence-player-128.png "${BUILD_DIR}/usr/share/icons/hicolor/128x128/apps/kovence-player.png"
cp resources/icons/png/kovence-player-256.png "${BUILD_DIR}/usr/share/icons/hicolor/256x256/apps/kovence-player.png"

cat > "${BUILD_DIR}/usr/bin/kovence-player" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE CONDA_SHLVL
unset MAMBA_ROOT_PREFIX _CONDA_SET_MAMBA_ROOT_PREFIX PYTHONHOME
APP_DIR="/opt/kovence-player"
export PATH="${APP_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${APP_DIR}/src:${PYTHONPATH:-}"
# Run inside an isolated user systemd scope (app.slice) so launching from a file
# manager running inside dbus.service never links Kovence Player to dbus.service OOM kills.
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
        -- "${APP_DIR}/.venv/bin/python" -m livedub "$@"
fi
exec "${APP_DIR}/.venv/bin/python" -m livedub "$@"
EOF
chmod 0755 "${BUILD_DIR}/usr/bin/kovence-player"

INSTALLED_KB=$(du -sk "${BUILD_DIR}/opt" "${BUILD_DIR}/usr" | awk '{sum+=$1} END {print sum}')

cat > "${BUILD_DIR}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: video
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Kovence <support@kovence.com>
Depends: python3 (>= 3.10), libmpv2 | libmpv1, ffmpeg, libxcb-cursor0, fonts-noto-core
Provides: video-player
Description: Kovence Player - Video Player with Offline Whisper & Live Dubbing
 Self-contained desktop media player powered by libmpv, faster-whisper,
 deep-translator / OpenAI-compatible AI, and Edge TTS / Mithi v1 Flash.
EOF

cat > "${BUILD_DIR}/DEBIAN/postinst" <<'EOF'
#!/usr/bin/env bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "${BUILD_DIR}/DEBIAN/postinst"

cat > "${BUILD_DIR}/DEBIAN/postrm" <<'EOF'
#!/usr/bin/env bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
EOF
chmod 0755 "${BUILD_DIR}/DEBIAN/postrm"

echo "[4/5] Building ${OUT_DEB} (this may take ~30-60s due to bundled libraries)..."
mkdir -p dist
dpkg-deb -Zxz --build --root-owner-group "${BUILD_DIR}" "${OUT_DEB}"

echo "[5/5] Done! Package info:"
dpkg-deb -I "${OUT_DEB}"
ls -lh "${OUT_DEB}"
