#!/usr/bin/env bash
set -euo pipefail

tag="${1:?Expected release tag}"
repo="${2:?Expected owner/repository}"
version="${3:?Expected app version}"
if [[ ! "$tag" =~ ^v[0-9A-Za-z._-]+$ || ! "$repo" =~ ^[0-9A-Za-z._-]+/[0-9A-Za-z._-]+$ || ! "$version" =~ ^[0-9A-Za-z._-]+$ ]]; then
  echo "Invalid release configuration." >&2
  exit 1
fi

case "$(uname -s)" in
  Darwin) platform=macos; extension=dmg ;;
  Linux) platform=linux; extension=tar.xz ;;
  *) echo "Use windows/build-bootstrap.ps1 on Windows." >&2; exit 1 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/bootstrap"
out="$PWD/../../dist/installers"
target="$platform-$(uname -m)"
file="ClipFlow-$version-$target.$extension"
if [[ ! -s "$out/$file" ]]; then
  echo "Missing or empty package: $file" >&2
  exit 1
fi
export CLIPFLOW_SETUP_URL="https://github.com/$repo/releases/download/$tag/$file"
CLIPFLOW_SETUP_BYTES=$(wc -c < "$out/$file" | tr -d '[:space:]')
if [[ "$platform" == macos ]]; then
  CLIPFLOW_SETUP_SHA256=$(shasum -a 256 "$out/$file" | cut -d ' ' -f 1)
else
  CLIPFLOW_SETUP_SHA256=$(sha256sum "$out/$file" | cut -d ' ' -f 1)
fi
export CLIPFLOW_SETUP_BYTES CLIPFLOW_SETUP_SHA256
cargo test --locked
cargo build --release --locked --target-dir target
setup="$out/ClipFlowSetup-$target"
install -m 755 target/release/clipflow-setup "$setup"
if [[ "$platform" == macos ]]; then
  codesign --force --options runtime --sign "${APPLE_CODESIGN_IDENTITY:--}" "$setup"
  codesign --verify --strict "$setup"
fi
