#!/usr/bin/env sh
# Install the latest prebuilt tiny-voicebox GitHub Release (SHA-256 verified)
# into ~/.local/bin/tiny-voicebox and refresh ~/.agents/skills/tiny-voicebox/SKILL.md.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/nelsonmilian/tiny-voicebox/main/scripts/install-release.sh | sh
#   TINY_VOICEBOX_VERSION=v0.5.0 curl -fsSL ... | sh

set -eu

REPO="${TINY_VOICEBOX_UPDATE_REPO:-nelsonmilian/tiny-voicebox}"
SHARE_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/tiny-voicebox"
BIN_DIR="$HOME/.local/bin"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64|aarch64) PLATFORM="macos-arm64" ;;
      x86_64)        PLATFORM="macos-x86_64" ;;
      *) echo "error: unsupported macOS arch: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  Linux)
    case "$ARCH" in
      x86_64|amd64)  PLATFORM="linux-x86_64" ;;
      arm64|aarch64) PLATFORM="linux-arm64" ;;
      *) echo "error: unsupported Linux arch: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "error: unsupported OS: $OS (download the Windows .zip from GitHub Releases)" >&2
    exit 1
    ;;
esac

if [ -n "${TINY_VOICEBOX_VERSION:-}" ]; then
  TAG="$TINY_VOICEBOX_VERSION"
  case "$TAG" in
    v*|V*) ;;
    *) TAG="v$TAG" ;;
  esac
else
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
  TAG="$(curl -fsSL -H 'Accept: application/vnd.github+json' "$API_URL" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "error: could not determine latest release tag from $API_URL" >&2
    exit 1
  fi
fi

ASSET="tiny-voicebox-${TAG}-${PLATFORM}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Installing tiny-voicebox ${TAG} (${PLATFORM}) ..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED="$(awk -v f="$ASSET" '{ name=$2; sub(/^\*?\.\//, "", name); if (name == f) { print tolower($1); exit } }' "${TMP_DIR}/SHA256SUMS.txt")"
if [ -z "$EXPECTED" ]; then
  echo "error: ${ASSET} not listed in SHA256SUMS.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  GOT="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  GOT="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "error: neither sha256sum nor shasum found" >&2
  exit 1
fi

if [ "$GOT" != "$EXPECTED" ]; then
  echo "error: SHA-256 mismatch for ${ASSET} (expected ${EXPECTED}, got ${GOT})" >&2
  exit 1
fi

tar -xzf "${TMP_DIR}/${ASSET}" -C "$TMP_DIR"
BIN_SRC="$(find "$TMP_DIR" -type f -name tiny-voicebox | head -n 1)"
if [ -z "$BIN_SRC" ]; then
  echo "error: tiny-voicebox binary not found in archive" >&2
  exit 1
fi

mkdir -p "$SHARE_DIR" "$BIN_DIR"
cp "$BIN_SRC" "${SHARE_DIR}/tiny-voicebox.tmp.$$"
chmod +x "${SHARE_DIR}/tiny-voicebox.tmp.$$"
mv "${SHARE_DIR}/tiny-voicebox.tmp.$$" "${SHARE_DIR}/tiny-voicebox"

cat > "${BIN_DIR}/tiny-voicebox" <<EOF
#!/bin/sh
exec "${SHARE_DIR}/tiny-voicebox" "\$@"
EOF
chmod +x "${BIN_DIR}/tiny-voicebox"

"${BIN_DIR}/tiny-voicebox" skill --install --global >/dev/null 2>&1 || true

echo "Installed tiny-voicebox ${TAG}:"
echo "  binary: ${BIN_DIR}/tiny-voicebox -> ${SHARE_DIR}/tiny-voicebox"
echo "  skill:  $HOME/.agents/skills/tiny-voicebox/SKILL.md"
echo "Run 'tiny-voicebox update' anytime to upgrade to future releases."
