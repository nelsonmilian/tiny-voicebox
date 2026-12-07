#!/usr/bin/env bash
# Fetch Apache 2.0 Kitten-TTS 2 Nano (17M) and Pico (7.2M) English + Spanish INT4 ONNX weights,
# voices, vocab, and CMUdict Misaki lexicon from Hugging Face with SHA-256 verification.
#
# Usage:
#   ./scripts/fetch-kitten.sh               # fetches both nano and pico into dist/kitten-{nano,pico}
#   ./scripts/fetch-kitten.sh nano          # fetches nano only (~28 MB)
#   ./scripts/fetch-kitten.sh pico          # fetches pico only (~15 MB)

set -euo pipefail

TARGET="${1:-both}"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "error: need sha256sum or shasum" >&2
    exit 1
  fi
}

fetch_file() {
  local base_url="$1"
  local remote="$2"
  local dest="$3"
  local expected="${4:-}"

  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ]; then
    if [ -z "$expected" ] || [ "$(sha256_file "$dest")" = "$expected" ]; then
      echo "  ok (cached)  $dest"
      return 0
    fi
  fi

  echo "  downloading  ${remote} -> ${dest}"
  local tmp="${dest}.tmp.$$"
  curl -fL --retry 3 --progress-bar "${base_url}/${remote}" -o "$tmp"
  if [ -n "$expected" ]; then
    local got
    got="$(sha256_file "$tmp")"
    if [ "$got" != "$expected" ]; then
      rm -f "$tmp"
      echo "error: SHA-256 mismatch for ${remote} (expected ${expected}, got ${got})" >&2
      exit 1
    fi
  fi
  mv "$tmp" "$dest"
  echo "  verified     $dest"
}

fetch_nano() {
  local base="https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main"
  local out="dist/kitten-nano"
  echo "Fetching Kitten-TTS 2 Nano (17M, EN+ES INT4) -> ${out}"
  fetch_file "$base" "config.json"                    "${out}/config.json"
  fetch_file "$base" "vocab.json"                     "${out}/vocab.json"
  fetch_file "$base" "g2p/cmu_misaki_us.json"         "${out}/g2p/cmu_misaki_us.json"
  fetch_file "$base" "kitten_tts_2_nano_en_int4.onnx" "${out}/kitten_tts_2_nano_en_int4.onnx" "f6a5c905c0cdc079c224dd569e934dd7aa1a3fd10b045624b34d3128779c21c2"
  fetch_file "$base" "kitten_tts_2_nano_es_int4.onnx" "${out}/kitten_tts_2_nano_es_int4.onnx" "297a4206f32ff99b235916f633cd0b6d9838e0eed2280c2b12b418448c97995c"
  fetch_file "$base" "voices_en.npz"                  "${out}/voices_en.npz"                  "8dd673489b0130f23dd32d8c8b7cd49cf454cad029eaa6f0cd8c0f386c374e3e"
  fetch_file "$base" "voices_es.npz"                  "${out}/voices_es.npz"                  "e88542f65387a9b00700ba0b65361ac6329cfc35a97386a6cd232267f8e50052"
}

fetch_pico() {
  local base="https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main"
  local out="dist/kitten-pico"
  echo "Fetching Kitten-TTS 2 Pico (7.2M, EN+ES INT4) -> ${out}"
  fetch_file "$base" "config.json"                    "${out}/config.json"
  fetch_file "$base" "vocab.json"                     "${out}/vocab.json"
  fetch_file "$base" "g2p/cmu_misaki_us.json"         "${out}/g2p/cmu_misaki_us.json"
  fetch_file "$base" "kitten_tts_2_pico_en_int4.onnx" "${out}/kitten_tts_2_pico_en_int4.onnx" "9751511ba5d5311dd8557967af92bf437f57dfe490bf8a2c135d8f85359b4f58"
  fetch_file "$base" "kitten_tts_2_pico_es_int4.onnx" "${out}/kitten_tts_2_pico_es_int4.onnx" "53b72529e05b3bd92c754185cada01b9414947a6795a24540d792dcf2b7ad92c"
  fetch_file "$base" "voices_en.npz"                  "${out}/voices_en.npz"                  "48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c"
  fetch_file "$base" "voices_es.npz"                  "${out}/voices_es.npz"                  "832e908c27bc7f8e63dbd96e2a9b15c8e45c7c67b9fe2aff27435887ea2e7c07"
}

case "$TARGET" in
  nano) fetch_nano ;;
  pico) fetch_pico ;;
  both) fetch_nano; fetch_pico ;;
  *) echo "Usage: $0 [nano|pico|both]" >&2; exit 1 ;;
esac
echo "Done."
