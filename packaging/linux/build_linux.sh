#!/usr/bin/env bash
# Package dist/ClipFlow into a portable .tar.xz and a Debian .deb package.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="${1:-$(python3 "$ROOT/packaging/build.py" version)}"
SOURCE_DIR="${2:-$ROOT/dist/ClipFlow}"
OUT_DIR="$ROOT/dist/installers"
ARCH="$(uname -m)"

if [[ ! -d "$SOURCE_DIR" ]]; then
  echo "Bundle directory not found: $SOURCE_DIR" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

TAR_NAME="ClipFlow-${VERSION}-linux-${ARCH}.tar.xz"
tar -C "$(dirname "$SOURCE_DIR")" -cf - "$(basename "$SOURCE_DIR")" |
  xz -T2 -7 > "$OUT_DIR/$TAR_NAME"
xz -t "$OUT_DIR/$TAR_NAME"
echo "Created $OUT_DIR/$TAR_NAME"

# 2. Debian / Ubuntu .deb package.
if command -v dpkg-deb >/dev/null 2>&1; then
  case "$ARCH" in
    x86_64) DEB_ARCH="amd64" ;;
    aarch64) DEB_ARCH="arm64" ;;
    *) DEB_ARCH="$ARCH" ;;
  esac
  DEB_ROOT="$ROOT/build/packaging/deb-root"
  rm -rf "$DEB_ROOT"
  mkdir -p \
    "$DEB_ROOT/DEBIAN" \
    "$DEB_ROOT/opt/clipflow" \
    "$DEB_ROOT/usr/bin" \
    "$DEB_ROOT/usr/share/applications" \
    "$DEB_ROOT/usr/share/icons/hicolor/scalable/apps"

  cp -a "$SOURCE_DIR/." "$DEB_ROOT/opt/clipflow/"
  ln -s /opt/clipflow/clipflow "$DEB_ROOT/usr/bin/clipflow"
  ln -s /opt/clipflow/clipflow-mcp "$DEB_ROOT/usr/bin/clipflow-mcp"
  cp "$ROOT/packaging/linux/clipflow.desktop" "$DEB_ROOT/usr/share/applications/clipflow.desktop"
  cp "$ROOT/clipflow/live/window/clipflow.svg" "$DEB_ROOT/usr/share/icons/hicolor/scalable/apps/clipflow.svg"

  cat > "$DEB_ROOT/DEBIAN/control" <<EOF
Package: clipflow
Version: ${VERSION}
Section: video
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: ClipFlow Authors
Depends: ffmpeg, libegl1, libgl1, libglib2.0-0, libpulse0, libxkbcommon0,
 libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-keysyms1, libxcb-xinerama0, libxcb-randr0
Description: Video editing tools and live preview player for AI agents
 ClipFlow combines a local MCP editing server (clipflow-mcp) with the
 ClipFlow Live desktop review player.
EOF

  DEB_NAME="clipflow_${VERSION}_${DEB_ARCH}.deb"
  dpkg-deb -Zxz -z7 --build --root-owner-group "$DEB_ROOT" "$OUT_DIR/$DEB_NAME"
  dpkg-deb --info "$OUT_DIR/$DEB_NAME"
  rm -rf "$DEB_ROOT"
  echo "Created $OUT_DIR/$DEB_NAME"
fi
