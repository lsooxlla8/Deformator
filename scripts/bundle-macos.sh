#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_TRIPLE="${1:-}"
VERSION="${2:-0.1.0}"

if [[ -n "$TARGET_TRIPLE" ]]; then
  BIN_DIR="$ROOT/target/$TARGET_TRIPLE/release"
else
  BIN_DIR="$ROOT/target/release"
fi

BIN="$BIN_DIR/deformator-app"
APP="$BIN_DIR/Deformator.app"
ICON="$ROOT/assets/icons/deformator.icns"

if [[ ! -f "$BIN" ]]; then
  echo "Building release deformator-app..."
  if [[ -n "$TARGET_TRIPLE" ]]; then
    cargo build --release --target "$TARGET_TRIPLE" -p deformator-gui --manifest-path "$ROOT/Cargo.toml"
  else
    cargo build --release -p deformator-gui --manifest-path "$ROOT/Cargo.toml"
  fi
fi

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/deformator-app"
chmod +x "$APP/Contents/MacOS/deformator-app"
strip -x "$APP/Contents/MacOS/deformator-app" 2>/dev/null || true

if [[ -f "$ICON" ]]; then
  cp "$ICON" "$APP/Contents/Resources/deformator.icns"
fi

cat > "$APP/Contents/Info.plist" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Deformator</string>
    <key>CFBundleDisplayName</key>
    <string>Deformator</string>
    <key>CFBundleIdentifier</key>
    <string>io.deformator.app</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleExecutable</key>
    <string>deformator-app</string>
    <key>CFBundleIconFile</key>
    <string>deformator.icns</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
</dict>
</plist>
PLIST

# Ad-hoc sign so macOS Gatekeeper / Apple Silicon launches cleanly without warnings.
codesign --force --deep --sign - "$APP" 2>/dev/null || true

echo "Bundled: $APP"
