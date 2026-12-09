#!/usr/bin/env bash
# Install tiny-voicebox binary, Kitten-TTS 2 Nano & Pico (EN+ES) weights, and embedded agent
# SKILL.md into ~/.local and ~/.agents/skills.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN_SRC="${ROOT_DIR}/tiny-voicebox/target/release/tiny-voicebox"
SHARE_DIR="${HOME}/.local/share/tiny-voicebox"
BIN_DIR="${HOME}/.local/bin"

if [ ! -x "$BIN_SRC" ]; then
  echo "error: release binary not found at $BIN_SRC" >&2
  echo "Run: cargo build --release --manifest-path tiny-voicebox/Cargo.toml" >&2
  echo "Or with NVIDIA CUDA: cargo build --release --features cuda --manifest-path tiny-voicebox/Cargo.toml" >&2
  exit 1
fi

mkdir -p "$SHARE_DIR" "$BIN_DIR"
cp "$BIN_SRC" "${SHARE_DIR}/tiny-voicebox"
chmod +x "${SHARE_DIR}/tiny-voicebox"

# Copy any dynamic ONNX Runtime execution provider libraries (e.g. from --features ort-cuda)
BIN_DIR_SRC="$(dirname "$BIN_SRC")"
for so in "${BIN_DIR_SRC}"/libonnxruntime*.so* "${BIN_DIR_SRC}"/libonnxruntime*.dylib; do
  if [ -e "$so" ]; then
    cp -L "$so" "${SHARE_DIR}/"
  fi
done

for fam in kitten-nano kitten-pico kitten-mini kokoro libra; do
  if [ -d "${ROOT_DIR}/dist/${fam}" ]; then
    rm -rf "${SHARE_DIR:?}/${fam}"
    cp -R "${ROOT_DIR}/dist/${fam}" "${SHARE_DIR}/${fam}"
    echo "  installed ${fam} -> ${SHARE_DIR}/${fam}"
  fi
done

cat > "${BIN_DIR}/tiny-voicebox" <<EOF
#!/bin/sh
exec "${SHARE_DIR}/tiny-voicebox" "\$@"
EOF
chmod +x "${BIN_DIR}/tiny-voicebox"

"${BIN_DIR}/tiny-voicebox" skill --install --global

echo "Installed:"
echo "  binary:  ${BIN_DIR}/tiny-voicebox -> ${SHARE_DIR}/tiny-voicebox"
echo "  skill:   ${HOME}/.agents/skills/tiny-voicebox/SKILL.md"
