#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-0.1.0}"
ARCH="${2:-$(uname -m)}"
TARGET_TRIPLE="${3:-}"

if [[ "$ARCH" == "aarch64" ]]; then
  ARCH="arm64"
fi

if [[ -n "$TARGET_TRIPLE" ]]; then
  BIN_DIR="$ROOT/target/$TARGET_TRIPLE/release"
else
  BIN_DIR="$ROOT/target/release"
fi

DIST_DIR="$ROOT/dist"
mkdir -p "$DIST_DIR"

# 1. Build/update Deformator.app with embedded icon + stripped binary + ad-hoc codesign
"$ROOT/scripts/bundle-macos.sh" "$TARGET_TRIPLE" "$VERSION"

# 2. Package drag-to-Applications DMG
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp -R "$BIN_DIR/Deformator.app" "$STAGE/Deformator.app"
ln -s /Applications "$STAGE/Applications"

DMG_OUT="$DIST_DIR/Deformator-${VERSION}-macos-${ARCH}.dmg"
rm -f "$DMG_OUT"
hdiutil create \
  -volname "Deformator ${VERSION}" \
  -srcfolder "$STAGE" \
  -ov \
  -format UDZO \
  "$DMG_OUT"

# 3. Package standalone CLI tarball if deformator binary exists
if [[ -f "$BIN_DIR/deformator" ]]; then
  CLI_STAGE="$STAGE/cli_pkg/deformator-${VERSION}-macos-${ARCH}"
  mkdir -p "$CLI_STAGE"
  cp "$BIN_DIR/deformator" "$CLI_STAGE/deformator"
  chmod +x "$CLI_STAGE/deformator"
  strip -x "$CLI_STAGE/deformator" 2>/dev/null || true
  cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$ROOT/README.md" "$CLI_STAGE/"
  tar -czf "$DIST_DIR/Deformator-${VERSION}-macos-${ARCH}-cli.tar.gz" -C "$STAGE/cli_pkg" "deformator-${VERSION}-macos-${ARCH}"
fi

echo "macOS packages ready in $DIST_DIR:"
ls -lh "$DIST_DIR"/*macos-"${ARCH}"*
