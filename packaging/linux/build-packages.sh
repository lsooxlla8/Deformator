#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION="${1:-0.1.0}"
BIN_DIR="${2:-$ROOT/target/release}"
DIST_DIR="$ROOT/dist"
mkdir -p "$DIST_DIR"

APP_BIN="$BIN_DIR/deformator-app"
CLI_BIN="$BIN_DIR/deformator"
ICON="$ROOT/assets/icons/deformator.png"
DESKTOP="$ROOT/packaging/linux/deformator.desktop"

if [[ ! -f "$APP_BIN" || ! -f "$CLI_BIN" ]]; then
  echo "Missing release binaries in $BIN_DIR" >&2
  exit 1
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Strip copies (do not mutate cargo target binaries)
mkdir -p "$WORK/bin"
cp "$APP_BIN" "$WORK/bin/deformator-app"
cp "$CLI_BIN" "$WORK/bin/deformator"
strip --strip-unneeded "$WORK/bin/deformator-app" "$WORK/bin/deformator" 2>/dev/null || true
chmod 0755 "$WORK/bin/deformator-app" "$WORK/bin/deformator"

# ============================================================================
# 1. Debian / Ubuntu / Linux Mint / Pop!_OS (.deb)
# ============================================================================
DEB_ROOT="$WORK/deb"
mkdir -p \
  "$DEB_ROOT/DEBIAN" \
  "$DEB_ROOT/usr/bin" \
  "$DEB_ROOT/usr/share/applications" \
  "$DEB_ROOT/usr/share/icons/hicolor/512x512/apps" \
  "$DEB_ROOT/usr/share/doc/deformator"

cp "$WORK/bin/deformator-app" "$DEB_ROOT/usr/bin/deformator-app"
cp "$WORK/bin/deformator" "$DEB_ROOT/usr/bin/deformator"
cp "$DESKTOP" "$DEB_ROOT/usr/share/applications/deformator.desktop"
cp "$ICON" "$DEB_ROOT/usr/share/icons/hicolor/512x512/apps/deformator.png"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$DEB_ROOT/usr/share/doc/deformator/"

INSTALLED_KB="$(du -sk "$DEB_ROOT/usr" | awk '{print $1}')"
cat > "$DEB_ROOT/DEBIAN/control" << CTRL
Package: deformator
Version: ${VERSION}
Section: sound
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_KB}
Depends: libc6 (>= 2.35), libasound2 (>= 1.0.16) | libasound2t64, libxkbcommon0
Recommends: libvulkan1, mesa-vulkan-drivers, xdg-desktop-portal
Maintainer: Deformator Contributors <https://github.com/lsooxlla8/Deformator>
Homepage: https://github.com/lsooxlla8/Deformator
Description: Pure-Rust 12-stem audio and video source separation app
 Cross-platform zero-Python desktop application and CLI for 12-stem music and
 video source separation powered by Meta FAIR DeFormer on Burn + CubeCL.
CTRL

dpkg-deb --build --root-owner-group "$DEB_ROOT" "$DIST_DIR/deformator_${VERSION}_amd64.deb"

# ============================================================================
# 2. Arch Linux / Manjaro / EndeavourOS / CachyOS (.pkg.tar.zst)
# ============================================================================
ARCH_ROOT="$WORK/arch"
mkdir -p \
  "$ARCH_ROOT/usr/bin" \
  "$ARCH_ROOT/usr/share/applications" \
  "$ARCH_ROOT/usr/share/icons/hicolor/512x512/apps" \
  "$ARCH_ROOT/usr/share/licenses/deformator"

cp "$WORK/bin/deformator-app" "$ARCH_ROOT/usr/bin/deformator-app"
cp "$WORK/bin/deformator" "$ARCH_ROOT/usr/bin/deformator"
cp "$DESKTOP" "$ARCH_ROOT/usr/share/applications/deformator.desktop"
cp "$ICON" "$ARCH_ROOT/usr/share/icons/hicolor/512x512/apps/deformator.png"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$ARCH_ROOT/usr/share/licenses/deformator/"

PKG_BYTES="$(du -sb "$ARCH_ROOT/usr" | awk '{print $1}')"
BUILD_EPOCH="$(date +%s)"
cat > "$ARCH_ROOT/.PKGINFO" << PKGINFO
pkgname = deformator
pkgbase = deformator
pkgver = ${VERSION}-1
pkgdesc = Cross-platform pure-Rust 12-stem audio and video source separation app (DeFormer on Burn + CubeCL)
url = https://github.com/lsooxlla8/Deformator
builddate = ${BUILD_EPOCH}
packager = Deformator CI
size = ${PKG_BYTES}
arch = x86_64
license = MIT
depend = alsa-lib
depend = libxkbcommon
depend = glibc
optdepend = vulkan-icd-loader: Vulkan GPU acceleration
optdepend = xdg-desktop-portal: native file dialogs
PKGINFO

tar --zstd --owner=0 --group=0 -cf "$DIST_DIR/deformator-${VERSION}-1-x86_64.pkg.tar.zst" \
  -C "$ARCH_ROOT" .PKGINFO usr

# ============================================================================
# 3. Universal Linux AppImage (.AppImage)
# ============================================================================
APPDIR="$WORK/Deformator.AppDir"
mkdir -p \
  "$APPDIR/usr/bin" \
  "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/512x512/apps"

cp "$WORK/bin/deformator-app" "$APPDIR/usr/bin/deformator-app"
cp "$WORK/bin/deformator" "$APPDIR/usr/bin/deformator"
cp "$DESKTOP" "$APPDIR/deformator.desktop"
cp "$DESKTOP" "$APPDIR/usr/share/applications/deformator.desktop"
cp "$ICON" "$APPDIR/deformator.png"
cp "$ICON" "$APPDIR/.DirIcon"
cp "$ICON" "$APPDIR/usr/share/icons/hicolor/512x512/apps/deformator.png"

cat > "$APPDIR/AppRun" << 'APPRUN'
#!/usr/bin/env sh
HERE="$(dirname "$(readlink -f "$0")")"
if [ "${1:-}" = "--cli" ]; then
  shift
  exec "$HERE/usr/bin/deformator" "$@"
fi
exec "$HERE/usr/bin/deformator-app" "$@"
APPRUN
chmod 0755 "$APPDIR/AppRun"

APPIMAGETOOL="$WORK/appimagetool"
curl -fsSL "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage" -o "$APPIMAGETOOL"
chmod +x "$APPIMAGETOOL"
ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$DIST_DIR/Deformator-${VERSION}-linux-x86_64.AppImage"

# ============================================================================
# 4. Portable Linux Tarball (.tar.gz)
# ============================================================================
TAR_STAGE="$WORK/tar/deformator-${VERSION}-linux-x86_64"
mkdir -p "$TAR_STAGE"
cp "$WORK/bin/deformator-app" "$WORK/bin/deformator" "$DESKTOP" "$ICON" \
  "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$ROOT/README.md" "$TAR_STAGE/"
tar -czf "$DIST_DIR/deformator-${VERSION}-linux-x86_64.tar.gz" -C "$WORK/tar" "deformator-${VERSION}-linux-x86_64"

echo "Linux packages ready in $DIST_DIR:"
ls -lh "$DIST_DIR"
