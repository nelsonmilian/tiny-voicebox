//! Pure-Rust ByteLevel BPE tokenizer for `Ekam/Libra-TTS` (`tokenizer.json`).
//!
//! Matches Hugging Face `tokenizers` for Qwen2/Qwen3 ByteLevel BPE with zero C/C++
//! dependencies:
//! 1. Leftmost-longest split on the 33 `added_tokens` (`<|im_start|>`, `<|im_end|>`, etc.)
//! 2. Unicode NFC normalization on ordinary text spans
//! 3. Exact Qwen regex pre-tokenization (including `\s+(?!\S)` lookahead semantics)
//! 4. GPT-2/Qwen reversible byte-to-unicode table + ranked BPE merge loop

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

#[derive(Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    added_tokens: Vec<AddedTokenEntry>,
    model: BpeModelJson,
}

#[derive(Deserialize)]
struct AddedTokenEntry {
    id: i64,
    content: String,
}

#[derive(Deserialize)]
struct BpeModelJson {
    vocab: HashMap<String, u32>,
    merges: Vec<MergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Pair(String, String),
    Line(String),
}

/// Build the GPT-2 / Qwen ByteLevel 256-byte <-> Unicode char tables.
fn byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).expect("valid GPT-2 byte-level unicode scalar");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

pub struct LibraTokenizer {
    added_re: Option<Regex>,
    added_map: HashMap<String, i64>,
    pre_re: Regex,
    byte_to_id: [u32; 256],
    merges: HashMap<(u32, u32), (usize, u32)>,
    id_to_bytes: Vec<Vec<u8>>,
}

impl LibraTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        Self::from_json_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: TokenizerJson = serde_json::from_str(raw)?;
        let (byte_to_char, char_to_byte) = byte_level_tables();

        let mut byte_to_id = [0u32; 256];
        for b in 0usize..256 {
            let ch = byte_to_char[b];
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let Some(&id) = parsed.model.vocab.get(s) else {
                bail!("tokenizer.json vocab missing ByteLevel single-byte symbol for byte {b} ({s:?})");
            };
            byte_to_id[b] = id;
        }

        let mut max_id: usize = 0;
        for &id in parsed.model.vocab.values() {
            max_id = max_id.max(id as usize);
        }
        for a in &parsed.added_tokens {
            if a.id >= 0 {
                max_id = max_id.max(a.id as usize);
            }
        }
        let mut id_to_bytes = vec![Vec::new(); max_id + 1];
        for (tok, &id) in &parsed.model.vocab {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(&b) = char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            id_to_bytes[id as usize] = bytes;
        }

        let mut added_map = HashMap::with_capacity(parsed.added_tokens.len());
        let mut added_contents: Vec<String> = Vec::with_capacity(parsed.added_tokens.len());
        for a in parsed.added_tokens {
            if a.id >= 0 {
                id_to_bytes[a.id as usize] = a.content.as_bytes().to_vec();
            }
            added_contents.push(a.content.clone());
            added_map.insert(a.content, a.id);
        }
        // Sort longest-first so Rust's leftmost-first alternation picks longest match at equal starts.
        added_contents.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        added_contents.dedup();
        let added_re = if added_contents.is_empty() {
            None
        } else {
            let pat = added_contents
                .iter()
                .map(|s| regex::escape(s))
                .collect::<Vec<_>>()
                .join("|");
            Some(Regex::new(&pat)?)
        };

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        let mut merged_buf = String::new();
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let (a, b) = match entry {
                MergeEntry::Pair(a, b) => (a, b),
                MergeEntry::Line(line) => {
                    let Some((a, b)) = line.split_once(' ') else {
                        continue;
                    };
                    (a.to_string(), b.to_string())
                }
            };
            let (Some(&id_a), Some(&id_b)) = (parsed.model.vocab.get(&a), parsed.model.vocab.get(&b))
            else {
                continue;
            };
            merged_buf.clear();
            merged_buf.push_str(&a);
            merged_buf.push_str(&b);
            if let Some(&id_ab) = parsed.model.vocab.get(&merged_buf) {
                merges.entry((id_a, id_b)).or_insert((rank, id_ab));
            }
        }

        // Exact Qwen pre-tokenizer regex from Libra-TTS `tokenizer.json`, replacing
        // `\s+(?!\S)|\s+` with `\s+` and applying the lookahead rule in `pretokenize_push`.
        let pre_re = Regex::new(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+",
        )?;

        Ok(Self {
            added_re,
            added_map,
            pre_re,
            byte_to_id,
            merges,
            id_to_bytes,
        })
    }

    /// Encode text with `add_special_tokens=False` semantics (matching HF `tokenizers`).
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        let Some(ref added_re) = self.added_re else {
            self.encode_ordinary(text, &mut out);
            return out;
        };

        let mut pos = 0usize;
        for m in added_re.find_iter(text) {
            if m.start() > pos {
                self.encode_ordinary(&text[pos..m.start()], &mut out);
            }
            if let Some(&id) = self.added_map.get(m.as_str()) {
                out.push(id);
            }
            pos = m.end();
        }
        if pos < text.len() {
            self.encode_ordinary(&text[pos..], &mut out);
        }
        out
    }

    /// Encode `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`.
    pub fn encode_template(&self, text: &str) -> Vec<i64> {
        let wrapped = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        self.encode(&wrapped)
    }

    /// Encode `<|im_start|>user\n{instruction}<|im_end|>\n`.
    pub fn encode_style(&self, instruction: &str) -> Vec<i64> {
        let wrapped = format!("<|im_start|>user\n{instruction}<|im_end|>\n");
        self.encode(&wrapped)
    }

    /// Decode a single token ID back into UTF-8 text (used by Chinese rare-token splitting).
    pub fn token_text(&self, id: i64) -> String {
        if id < 0 || (id as usize) >= self.id_to_bytes.len() {
            return String::new();
        }
        String::from_utf8_lossy(&self.id_to_bytes[id as usize]).into_owned()
    }

    fn encode_ordinary(&self, span: &str, out: &mut Vec<i64>) {
        let norm: String = span.nfc().collect();
        let mut pos = 0usize;
        while pos < norm.len() {
            let tail = &norm[pos..];
            let Some(m) = self.pre_re.find(tail) else {
                // Unreachable since pre_re covers every Unicode scalar, but advance safely.
                if let Some(ch) = tail.chars().next() {
                    let next = ch.len_utf8();
                    self.bpe_bytes(&tail.as_bytes()[..next], out);
                    pos += next;
                } else {
                    break;
                }
                continue;
            };
            if m.start() > 0 {
                self.bpe_bytes(&tail.as_bytes()[..m.start()], out);
            }
            let mut piece = &tail[m.start()..m.end()];
            let mut end_rel = m.end();

            // Implement `\s+(?!\S)|\s+`: if a pure non-newline whitespace run is immediately
            // followed by `\S` and has > 1 char, leave its last char for the next token.
            if !piece.contains(['\r', '\n']) && piece.chars().all(|c| c.is_whitespace()) {
                let after = &tail[end_rel..];
                if let Some(next_ch) = after.chars().next() {
                    if !next_ch.is_whitespace() {
                        if let Some((last_idx, _)) = piece.char_indices().last() {
                            if last_idx > 0 {
                                piece = &piece[..last_idx];
                                end_rel = m.start() + last_idx;
                            }
                        }
                    }
                }
            }

            self.bpe_bytes(piece.as_bytes(), out);
            pos += end_rel;
        }
    }

    fn bpe_bytes(&self, bytes: &[u8], out: &mut Vec<i64>) {
        if bytes.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        while ids.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;

            for w in ids.windows(2) {
                let pair = (w[0], w[1]);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = pair;
                        best_merged = merged;
                    }
                }
            }
            if best_rank == usize::MAX {
                break;
            }

            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0usize;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
        }
        for id in ids {
            out.push(id as i64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tokenizer() -> LibraTokenizer {
        let (b2c, _) = byte_level_tables();
        let mut vocab = serde_json::Map::new();
        for (b, ch) in b2c.iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::json!(b as u32));
        }
        // Add merged tokens: "he" (256), "ll" (257), "o" already byte, "hello" (258), "Ġworld" (259)
        let g = b2c[b' ' as usize];
        vocab.insert("he".into(), serde_json::json!(256));
        vocab.insert("ll".into(), serde_json::json!(257));
        vocab.insert("hell".into(), serde_json::json!(258));
        vocab.insert("hello".into(), serde_json::json!(259));
        vocab.insert(format!("{g}w"), serde_json::json!(260));
        vocab.insert(format!("{g}wo"), serde_json::json!(261));

        let doc = serde_json::json!({
            "added_tokens": [
                {"id": 151644, "content": "<|im_start|>"},
                {"id": 151645, "content": "<|im_end|>"}
            ],
            "model": {
                "vocab": vocab,
                "merges": [
                    ["h", "e"],
                    ["l", "l"],
                    ["he", "ll"],
                    ["hell", "o"],
                    [g.to_string(), "w"],
                    [format!("{g}w"), "o"]
                ]
            }
        });
        LibraTokenizer::from_json_str(&doc.to_string()).unwrap()
    }

    #[test]
    fn encodes_added_tokens_merges_and_whitespace_lookahead() {
        let tok = synthetic_tokenizer();
        let ids = tok.encode("<|im_start|>hello   wo<|im_end|>");
        // Expect: <|im_start|>, "hello"(259), "  "(two spaces = [32,32]), " wo"(261), <|im_end|>
        assert_eq!(ids[0], 151644);
        assert_eq!(ids[1], 259);
        assert_eq!(ids[2], tok.byte_to_id[b' ' as usize] as i64);
        assert_eq!(ids[3], tok.byte_to_id[b' ' as usize] as i64);
        assert_eq!(ids[4], 261);
        assert_eq!(ids[5], 151645);
        assert_eq!(tok.token_text(259), "hello");
        assert_eq!(tok.token_text(261), " wo");
    }
}
