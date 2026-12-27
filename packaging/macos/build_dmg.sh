#!/usr/bin/env bash
# Package dist/ClipFlow.app into a drag-to-Applications macOS DMG.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="${1:-$(python3 "$ROOT/packaging/build.py" version)}"
APP_BUNDLE="${2:-$ROOT/dist/ClipFlow.app}"
OUT_DIR="$ROOT/dist/installers"
ARCH="$(uname -m)"
DMG_NAME="ClipFlow-${VERSION}-macos-${ARCH}.dmg"
STAGE_DIR="$ROOT/build/packaging/dmg-stage"

if [[ ! -d "$APP_BUNDLE" ]]; then
  echo "App bundle not found: $APP_BUNDLE" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

# Sign with Developer ID when configured; otherwise apply an ad-hoc signature
# so Apple Silicon accepts the local bundle.
if [[ -n "${APPLE_CODESIGN_IDENTITY:-}" ]]; then
  codesign --force --deep --options runtime --timestamp \
    --sign "$APPLE_CODESIGN_IDENTITY" "$APP_BUNDLE"
else
  codesign --force --deep --sign - "$APP_BUNDLE"
fi

codesign --verify --deep --strict "$APP_BUNDLE"
cp -R "$APP_BUNDLE" "$STAGE_DIR/ClipFlow.app"
ln -s /Applications "$STAGE_DIR/Applications"

rm -f "$OUT_DIR/$DMG_NAME"
hdiutil create -volname "ClipFlow" -srcfolder "$STAGE_DIR" \
  -ov -format ULMO "$OUT_DIR/$DMG_NAME"
hdiutil verify "$OUT_DIR/$DMG_NAME"

if [[ -n "${APPLE_NOTARY_KEYCHAIN_PROFILE:-}" ]]; then
  xcrun notarytool submit "$OUT_DIR/$DMG_NAME" \
    --keychain-profile "$APPLE_NOTARY_KEYCHAIN_PROFILE" --wait
  xcrun stapler staple "$OUT_DIR/$DMG_NAME"
fi

rm -rf "$STAGE_DIR"
echo "Created $OUT_DIR/$DMG_NAME"
