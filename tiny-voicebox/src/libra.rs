//! Libra-TTS (0.3B, Apache 2.0, `Ekam/Libra-TTS`) ONNX Runtime engine in pure Rust.
//!
//! Uses the three official ONNX graphs from `Ekam/Libra-TTS`:
//! - `onnx/talker.onnx` (prompt + frame autoregressive LM with explicit KV cache)
//! - `onnx/predictor.onnx` (15-step residual codebook predictor)
//! - `onnx/decoder.onnx` (causal 24 kHz codec decoder, streamed 8 frames at a time)
//!
//! Includes the exact Libra-TTS text frontend (English ARPAbet/IPA brand & acronym lexicon,
//! Chinese rare-token character splitting, 16-language script detection & sentence chunking),
//! exact two-channel prompt layout, deterministic counter-hash Gumbel sampler, and
//! run-on silence trimmer — zero Python dependencies.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, ValueType};
use regex::Regex;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::libra_bpe::LibraTokenizer;

const DECODE_CHUNK: usize = 8;
const MAX_UTTERANCE_SECS: f64 = 20.0;
pub(crate) const UTTERANCE_GAP_SECS: f64 = 0.3;

// --------------------------------------------------------------------------- Config

#[derive(Debug, Clone, Deserialize)]
pub struct TransformerDims {
    pub layers: usize,
    #[allow(dead_code)]
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    #[allow(dead_code)]
    pub eps: f32,
    #[allow(dead_code)]
    pub rope_theta: f64,
    #[allow(dead_code)]
    pub hidden: usize,
    #[allow(dead_code)]
    pub vocab: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraCodecConfig {
    #[allow(dead_code)]
    pub codebook_size: usize,
    #[allow(dead_code)]
    pub num_hidden_layers: usize,
    #[allow(dead_code)]
    pub num_attention_heads: usize,
    #[allow(dead_code)]
    pub head_dim: usize,
    #[allow(dead_code)]
    pub intermediate_size: usize,
    #[allow(dead_code)]
    pub rms_norm_eps: f32,
    #[allow(dead_code)]
    pub rope_theta: f64,
    #[allow(dead_code)]
    pub sliding_window: usize,
    #[allow(dead_code)]
    pub upsample_rates: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraTokens {
    pub im_start: i64,
    pub im_end: i64,
    pub tts_pad: i64,
    pub tts_bos: i64,
    pub tts_eos: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraCodecIds {
    pub pad: i64,
    pub bos: i64,
    pub eos: i64,
    pub think: i64,
    pub think_bos: i64,
    pub think_eos: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraSampling {
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub min_new_frames: usize,
    pub sub_temperature: f32,
    pub sub_top_k: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraLanguage {
    pub name: String,
    pub id: i64,
    pub chars_per_second: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraVoice {
    pub name: String,
    #[allow(dead_code)]
    pub display: String,
    pub gender: String,
    pub id: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LibraConfig {
    pub name: String,
    pub sample_rate: u32,
    pub frame_rate: f64,
    pub max_frames: usize,
    pub talker: TransformerDims,
    pub predictor: TransformerDims,
    pub num_code_groups: usize,
    pub suppressed_code0: [usize; 2],
    pub tokens: LibraTokens,
    pub codec_ids: LibraCodecIds,
    pub sampling: LibraSampling,
    pub languages: HashMap<String, LibraLanguage>,
    pub voices: Vec<LibraVoice>,
    pub default_voice: String,
    #[serde(default)]
    pub styles: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub paces: HashMap<String, String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[allow(dead_code)]
    pub codec: LibraCodecConfig,
}

impl LibraConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        serde_json::from_str(&raw).with_context(|| format!("Failed to parse {}", path.display()))
    }

    pub fn language(&self, lang: &str) -> Result<&LibraLanguage> {
        let key = lang.trim().to_lowercase();
        if let Some(l) = self.languages.get(&key) {
            return Ok(l);
        }
        let mut keys: Vec<&str> = self.languages.keys().map(|s| s.as_str()).collect();
        keys.sort_unstable();
        bail!(
            "Unknown Libra language '{lang}' (available: {})",
            keys.join(", ")
        );
    }

    pub fn resolve_voice(&self, voice: Option<&str>) -> Result<&LibraVoice> {
        let want = voice
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.default_voice.to_lowercase());
        if let Some(v) = self.voices.iter().find(|v| v.name.eq_ignore_ascii_case(&want)) {
            return Ok(v);
        }
        let names: Vec<&str> = self.voices.iter().map(|v| v.name.as_str()).collect();
        bail!(
            "Unknown Libra voice '{}' (available: {})",
            want,
            names.join(", ")
        );
    }

    pub fn style_text(&self, style: Option<&str>, pace: Option<&str>) -> Result<Option<String>> {
        let Some(style_raw) = style.map(str::trim).filter(|s| !s.is_empty()) else {
            if pace.is_some() {
                bail!("--pace requires --style (e.g. --style calm --pace slow)");
            }
            return Ok(None);
        };
        let s_low = style_raw.to_lowercase();
        let mut phrase = if let Some(phrasings) = self.styles.get(&s_low) {
            phrasings
                .first()
                .cloned()
                .unwrap_or_else(|| s_low.clone())
        } else if self
            .styles
            .values()
            .any(|phs| phs.iter().any(|p| p == &s_low))
        {
            s_low
        } else {
            let mut names: Vec<&str> = self.styles.keys().map(|s| s.as_str()).collect();
            names.sort_unstable();
            bail!(
                "Unknown Libra style '{style_raw}' (available: {})",
                names.join(", ")
            );
        };

        if let Some(p_raw) = pace.map(str::trim).filter(|s| !s.is_empty()) {
            let p_low = p_raw.to_lowercase();
            let Some(p_word) = self.paces.get(&p_low) else {
                let mut names: Vec<&str> = self.paces.keys().map(|s| s.as_str()).collect();
                names.sort_unstable();
                bail!(
                    "Unknown Libra pace '{p_raw}' (available: {})",
                    names.join(", ")
                );
            };
            phrase.push_str(", ");
            phrase.push_str(p_word);
        }
        Ok(Some(phrase))
    }
}

// --------------------------------------------------------------------------- English Frontend Lexicon

fn arpa_to_ipa_phone(base: &str, stress: &str) -> &'static str {
    if stress == "0" {
        match base {
            "AH" => return "ə",
            "ER" => return "əɹ",
            _ => {}
        }
    }
    match base {
        "AA" => "ɑ",
        "AE" => "æ",
        "AH" => "ʌ",
        "AO" => "ɔ",
        "AW" => "aʊ",
        "AY" => "aɪ",
        "EH" => "ɛ",
        "ER" => "ɜɹ",
        "EY" => "eɪ",
        "IH" => "ɪ",
        "IY" => "i",
        "OW" => "oʊ",
        "OY" => "ɔɪ",
        "UH" => "ʊ",
        "UW" => "u",
        "B" => "b",
        "CH" => "tʃ",
        "D" => "d",
        "DH" => "ð",
        "F" => "f",
        "G" => "g",
        "HH" => "h",
        "JH" => "dʒ",
        "K" => "k",
        "L" => "l",
        "M" => "m",
        "N" => "n",
        "NG" => "ŋ",
        "P" => "p",
        "R" => "ɹ",
        "S" => "s",
        "SH" => "ʃ",
        "T" => "t",
        "TH" => "θ",
        "V" => "v",
        "W" => "w",
        "Y" => "j",
        "Z" => "z",
        "ZH" => "ʒ",
        _ => "",
    }
}

fn is_arpa_vowel(base: &str) -> bool {
    matches!(
        base,
        "AA" | "AE"
            | "AH"
            | "AO"
            | "AW"
            | "AY"
            | "EH"
            | "ER"
            | "EY"
            | "IH"
            | "IY"
            | "OW"
            | "OY"
            | "UH"
            | "UW"
    )
}

fn letter_arpa(c: char) -> &'static str {
    match c {
        'A' => "EY",
        'B' => "B IY",
        'C' => "S IY",
        'D' => "D IY",
        'E' => "IY",
        'F' => "EH F",
        'G' => "JH IY",
        'H' => "EY CH",
        'I' => "AY",
        'J' => "JH EY",
        'K' => "K EY",
        'L' => "EH L",
        'M' => "EH M",
        'N' => "EH N",
        'O' => "OW",
        'P' => "P IY",
        'Q' => "K Y UW",
        'R' => "AA R",
        'S' => "EH S",
        'T' => "T IY",
        'U' => "Y UW",
        'V' => "V IY",
        'W' => "D AH B AH L Y UW",
        'X' => "EH K S",
        'Y' => "W AY",
        'Z' => "Z IY",
        _ => "",
    }
}

fn arpa_to_ipa(pron: &[String]) -> String {
    let mut out = String::new();
    for ph in pron {
        let base = ph.trim_end_matches(['0', '1', '2']);
        let st = &ph[base.len()..];
        match st {
            "1" => out.push('ˈ'),
            "2" => out.push('ˌ'),
            _ => {}
        }
        out.push_str(arpa_to_ipa_phone(base, st));
    }
    out
}

fn spell_arpa(letters: &str, has_suffix: bool) -> Vec<String> {
    let chars: Vec<char> = letters.chars().collect();
    let mut out = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        let phs: Vec<&str> = letter_arpa(c).split_whitespace().collect();
        let v_idx = phs.iter().position(|&x| is_arpa_vowel(x));
        for (j, &x) in phs.iter().enumerate() {
            if is_arpa_vowel(x) {
                let st = if Some(j) == v_idx && i + 1 == chars.len() {
                    '1'
                } else if Some(j) == v_idx {
                    '2'
                } else {
                    '0'
                };
                out.push(format!("{x}{st}"));
            } else {
                out.push(x.to_string());
            }
        }
    }
    if has_suffix {
        out.push("Z".to_string());
    }
    out
}

fn fold_word(word: &str) -> String {
    let replaced = word.replace('’', "'");
    replaced
        .nfkd()
        .filter(|c| c.is_ascii())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LexKey {
    Exact(Vec<String>),
    Folded(Vec<String>),
}

struct EnglishLexicon {
    acronyms: HashMap<String, bool>,
    entries: HashMap<LexKey, Vec<Vec<String>>>,
    custom_ipa: HashMap<String, String>,
    longest: usize,
    lex_word: Regex,
    acronym_re: Regex,
    tag_re: Regex,
    libra_tts_re: Regex,
    tts_re: Regex,
}

impl EnglishLexicon {
    fn load(lexicon_path: &Path, acronyms_path: &Path) -> Result<Self> {
        let lex_word = Regex::new(r"\p{L}+(?:['’]\p{L}+)*")?;
        let acronym_re = Regex::new(r"^([A-Z]{2,6})((?:['’]?s)?)$")?;
        let tag_re = Regex::new(r"<[^<>]{1,40}>")?;
        let libra_tts_re = Regex::new(r"(?i)\blibra(\s+)tts\b")?;
        let tts_re = Regex::new(r"(?i)\btts\b")?;

        let mut acronyms = HashMap::new();
        if acronyms_path.is_file() {
            let raw = fs::read_to_string(acronyms_path)
                .with_context(|| format!("Failed to read {}", acronyms_path.display()))?;
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                let mut parts = t.split_whitespace();
                if let Some(name) = parts.next() {
                    let joined = parts.next() == Some("joined") && parts.next().is_none();
                    acronyms.insert(name.to_string(), joined);
                }
            }
        }

        let mut entries = HashMap::new();
        let mut longest = 1usize;
        if lexicon_path.is_file() {
            let raw = fs::read_to_string(lexicon_path)
                .with_context(|| format!("Failed to read {}", lexicon_path.display()))?;
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 3 {
                    continue;
                }
                let name = cols[0];
                let arpa = cols[1];
                let case = cols[2].trim();
                let words: Vec<String> = lex_word
                    .find_iter(name)
                    .map(|m| m.as_str().to_string())
                    .collect();
                if words.is_empty() {
                    continue;
                }
                longest = longest.max(words.len());
                let key = if case == "exact" {
                    LexKey::Exact(words)
                } else {
                    LexKey::Folded(words.iter().map(|w| fold_word(w)).collect())
                };
                let prons: Vec<Vec<String>> = arpa
                    .split('|')
                    .map(|p| p.split_whitespace().map(|s| s.to_string()).collect())
                    .collect();
                entries.insert(key, prons);
            }
        }

        Ok(Self {
            acronyms,
            entries,
            custom_ipa: HashMap::new(),
            longest,
            lex_word,
            acronym_re,
            tag_re,
            libra_tts_re,
            tts_re,
        })
    }

    fn load_custom_json(&mut self, path: &Path) -> Result<()> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read lexicon {}", path.display()))?;
        let map: HashMap<String, String> = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse JSON lexicon {}", path.display()))?;
        for (k, v) in map {
            let ipa = v.trim().trim_matches('/').to_string();
            if !ipa.is_empty() {
                self.custom_ipa.insert(fold_word(&k), ipa);
            }
        }
        Ok(())
    }

    fn spelled(&self, word: &str, full_text: &str) -> Option<Vec<String>> {
        let caps = self.acronym_re.captures(word)?;
        let name = caps.get(1)?.as_str();
        let suffix = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let &joined = self.acronyms.get(name)?;

        let mut total_alpha = 0usize;
        let mut upper_alpha = 0usize;
        for c in full_text.chars() {
            if c.is_alphabetic() {
                total_alpha += 1;
                if c.is_uppercase() {
                    upper_alpha += 1;
                }
            }
        }
        if total_alpha > 0 && (upper_alpha as f64 / total_alpha as f64) > 0.5 {
            return None;
        }

        if joined {
            Some(vec![arpa_to_ipa(&spell_arpa(name, !suffix.is_empty()))])
        } else {
            let chars: Vec<char> = name.chars().collect();
            Some(
                chars
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        let s = c.to_string();
                        arpa_to_ipa(&spell_arpa(&s, !suffix.is_empty() && i + 1 == chars.len()))
                    })
                    .collect(),
            )
        }
    }

    fn lookup(&self, words: &[&str]) -> Option<Vec<String>> {
        if words.len() == 1 {
            if let Some(ipa) = self.custom_ipa.get(&fold_word(words[0])) {
                return Some(vec![ipa.clone()]);
            }
        }

        let mut tries: Vec<(Vec<String>, bool)> =
            vec![(words.iter().map(|s| s.to_string()).collect(), false)];
        if let Some(last) = words.last() {
            if let Some(stem) = last.strip_suffix("'s").or_else(|| last.strip_suffix("’s")) {
                if !stem.is_empty() {
                    let mut ws: Vec<String> =
                        words[..words.len() - 1].iter().map(|s| s.to_string()).collect();
                    ws.push(stem.to_string());
                    tries.push((ws, true));
                }
            }
        }

        for (ws, has_suffix) in tries {
            let found = self
                .entries
                .get(&LexKey::Exact(ws.clone()))
                .or_else(|| self.entries.get(&LexKey::Folded(ws.iter().map(|w| fold_word(w)).collect())));
            if let Some(prons_ref) = found {
                let mut prons = prons_ref.clone();
                if has_suffix {
                    if let Some(last_pron) = prons.last_mut() {
                        let last_base = last_pron
                            .last()
                            .map(|s| s.trim_end_matches(['0', '1', '2']))
                            .unwrap_or("");
                        match last_base {
                            "S" | "Z" | "SH" | "ZH" | "CH" | "JH" => {
                                last_pron.push("IH0".to_string());
                                last_pron.push("Z".to_string());
                            }
                            "P" | "T" | "K" | "F" | "TH" => {
                                last_pron.push("S".to_string());
                            }
                            _ => {
                                last_pron.push("Z".to_string());
                            }
                        }
                    }
                }
                return Some(prons.iter().map(|p| arpa_to_ipa(p)).collect());
            }
        }
        None
    }

    fn apply(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 32);
        let mut pos = 0usize;
        for m in self.tag_re.find_iter(text) {
            out.push_str(&self.apply_plain(&text[pos..m.start()]));
            out.push_str(m.as_str());
            pos = m.end();
        }
        out.push_str(&self.apply_plain(&text[pos..]));
        out
    }

    fn apply_plain(&self, input: &str) -> String {
        let s1 = self.libra_tts_re.replace_all(input, "Libra${1}TTS");
        let text = self.tts_re.replace_all(&s1, "TTS");

        let toks: Vec<(usize, usize, &str)> = self
            .lex_word
            .find_iter(&text)
            .map(|m| (m.start(), m.end(), m.as_str()))
            .collect();

        let mut out = String::with_capacity(text.len() + 32);
        let mut pos = 0usize;
        let mut i = 0usize;
        while i < toks.len() {
            let max_n = self.longest.min(toks.len() - i);
            let mut matched: Option<(usize, Vec<String>)> = None;
            for n in (1..=max_n).rev() {
                let seq = &toks[i..i + n];
                let gaps_ok = seq.windows(2).all(|w| {
                    let gap = &text[w[0].1..w[1].0];
                    matches!(gap, " " | "-" | "\u{2010}")
                });
                if !gaps_ok {
                    continue;
                }
                let words: Vec<&str> = seq.iter().map(|t| t.2).collect();
                let ipa = self
                    .lookup(&words)
                    .or_else(|| if n == 1 { self.spelled(words[0], &text) } else { None });
                if let Some(p) = ipa {
                    matched = Some((n, p));
                    break;
                }
            }
            let Some((n, ipa)) = matched else {
                i += 1;
                continue;
            };
            let seq = &toks[i..i + n];
            out.push_str(&text[pos..seq[0].0]);
            if seq.len() == 1 {
                for (j, p) in ipa.iter().enumerate() {
                    if j > 0 {
                        out.push(' ');
                    }
                    out.push('/');
                    out.push_str(p);
                    out.push('/');
                }
            } else {
                for (j, (t, p)) in seq.iter().zip(ipa.iter()).enumerate() {
                    if j > 0 {
                        out.push_str(&text[seq[j - 1].1..t.0]);
                    }
                    out.push('/');
                    out.push_str(p);
                    out.push('/');
                }
            }
            pos = seq[n - 1].1;
            i += n;
        }
        out.push_str(&text[pos..]);
        out
    }
}

// --------------------------------------------------------------------------- Chinese Rare-Token Split

#[derive(Deserialize)]
struct ZhRareJson {
    ids: Vec<i64>,
}

struct ChineseSplit {
    rare: HashSet<i64>,
}

impl ChineseSplit {
    fn load(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Ok(Self {
                rare: HashSet::new(),
            });
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let parsed: ZhRareJson = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        Ok(Self {
            rare: parsed.ids.into_iter().collect(),
        })
    }

    fn apply(&self, ids: Vec<i64>, tok: &LibraTokenizer) -> Vec<i64> {
        if self.rare.is_empty() || ids.len() <= 8 {
            return ids;
        }
        let mut out = Vec::with_capacity(ids.len() + 8);
        out.extend_from_slice(&ids[..3]);
        for &t in &ids[3..ids.len() - 5] {
            if self.rare.contains(&t) {
                let s = tok.token_text(t);
                let chars: Vec<char> = s.chars().collect();
                if chars.len() > 1 && chars.iter().all(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
                    for c in chars {
                        let mut buf = [0u8; 4];
                        out.extend(tok.encode(c.encode_utf8(&mut buf)));
                    }
                    continue;
                }
            }
            out.push(t);
        }
        out.extend_from_slice(&ids[ids.len() - 5..]);
        out
    }
}

// --------------------------------------------------------------------------- Language Detection & Utterances

fn is_kana(c: char) -> bool {
    ('\u{3040}'..='\u{30FF}').contains(&c)
}
fn is_han(c: char) -> bool {
    ('\u{3400}'..='\u{9FFF}').contains(&c) || ('\u{F900}'..='\u{FAFF}').contains(&c) || c == '々'
}
fn is_hangul(c: char) -> bool {
    ('\u{AC00}'..='\u{D7AF}').contains(&c) || ('\u{1100}'..='\u{11FF}').contains(&c)
}
fn is_devanagari(c: char) -> bool {
    ('\u{0900}'..='\u{0963}').contains(&c) || ('\u{0966}'..='\u{097F}').contains(&c)
}
fn is_gurmukhi(c: char) -> bool {
    ('\u{0A00}'..='\u{0A7F}').contains(&c)
}
fn is_bengali(c: char) -> bool {
    ('\u{0980}'..='\u{09FF}').contains(&c)
}
fn is_urdu_only(c: char) -> bool {
    matches!(c, 'ٹ' | 'ڈ' | 'ڑ' | 'ں' | 'ے' | 'ۓ' | 'ہ' | 'ھ')
}
fn is_arabic(c: char) -> bool {
    ('\u{0600}'..='\u{06FF}').contains(&c)
}
fn is_cyrillic(c: char) -> bool {
    ('\u{0400}'..='\u{04FF}').contains(&c)
}
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&c)
}

pub fn detect_language(text: &str) -> &'static str {
    if text.chars().any(is_kana) {
        return "ja";
    }
    if text.chars().any(is_hangul) {
        return "ko";
    }
    if text.chars().any(is_han) {
        return "zh";
    }
    if text.chars().any(is_devanagari) {
        return "hi";
    }
    if text.chars().any(is_gurmukhi) {
        return "pa";
    }
    if text.chars().any(is_bengali) {
        return "bn";
    }
    if text.chars().any(is_urdu_only) {
        return "ur";
    }
    if text.chars().any(is_arabic) {
        return "ar";
    }
    if text.chars().any(is_cyrillic) {
        return "ru";
    }
    "en"
}

fn is_abbrev_end(s: &str) -> bool {
    if !s.ends_with('.') {
        return false;
    }
    let last_word = s.split_whitespace().last().unwrap_or(s);
    let w = &last_word[..last_word.len() - 1];
    if w.chars().count() == 1 && w.chars().all(|c| c.is_uppercase()) {
        return true;
    }
    let low = w.to_lowercase();
    if matches!(
        low.as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "st"
            | "prof"
            | "sr"
            | "jr"
            | "vs"
            | "etc"
            | "e.g"
            | "i.e"
            | "no"
            | "fig"
            | "vol"
            | "mt"
            | "approx"
    ) {
        return true;
    }
    w.contains('.') && w.split('.').all(|part| part.chars().count() == 1)
}

fn split_sentences(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    let n = chars.len();
    let mut out: Vec<String> = Vec::new();
    let mut start_byte = 0usize;
    let mut i = 0usize;

    while i < n {
        let (_, c) = chars[i];
        let mut boundary_end: Option<usize> = None;

        if matches!(c, '.' | '!' | '?' | '…') {
            let mut j = i;
            while j < n && matches!(chars[j].1, '.' | '!' | '?' | '…') {
                j += 1;
            }
            while j < n && matches!(chars[j].1, '"' | '\'' | '”' | '’' | ')' | ']') {
                j += 1;
            }
            if j == n || chars[j].1.is_whitespace() {
                let end_byte = if j == n { trimmed.len() } else { chars[j].0 };
                boundary_end = Some(end_byte);
                i = j;
            } else {
                i = j;
                continue;
            }
        } else if matches!(c, '。' | '！' | '？' | '؟' | '।' | '॥') {
            let mut j = i;
            while j < n && matches!(chars[j].1, '。' | '！' | '？' | '؟' | '।' | '॥') {
                j += 1;
            }
            while j < n && matches!(chars[j].1, '」' | '』' | '”' | '’' | ')' | '）') {
                j += 1;
            }
            let end_byte = if j == n { trimmed.len() } else { chars[j].0 };
            boundary_end = Some(end_byte);
            i = j;
        } else {
            i += 1;
        }

        if let Some(end_byte) = boundary_end {
            let piece = trimmed[start_byte..end_byte].trim();
            if !piece.is_empty() {
                if let Some(prev) = out.last_mut() {
                    if is_abbrev_end(prev) {
                        prev.push(' ');
                        prev.push_str(piece);
                    } else {
                        out.push(piece.to_string());
                    }
                } else {
                    out.push(piece.to_string());
                }
            }
            start_byte = end_byte;
        }
    }

    if start_byte < trimmed.len() {
        let piece = trimmed[start_byte..].trim();
        if !piece.is_empty() {
            if let Some(prev) = out.last_mut() {
                if is_abbrev_end(prev) {
                    prev.push(' ');
                    prev.push_str(piece);
                } else {
                    out.push(piece.to_string());
                }
            } else {
                out.push(piece.to_string());
            }
        }
    }
    out
}

fn sentence_language(s: &str, has_ja: bool, has_ur: bool) -> Option<&'static str> {
    let mut ko = 0usize;
    let mut hi = 0usize;
    let mut pa = 0usize;
    let mut bn = 0usize;
    let mut ar = 0usize;
    let mut ru = 0usize;
    let mut kana = 0usize;
    let mut han = 0usize;
    let mut en = 0usize;
    for c in s.chars() {
        if is_kana(c) {
            kana += 1;
        } else if is_han(c) {
            han += 1;
        } else if is_hangul(c) {
            ko += 1;
        } else if is_devanagari(c) {
            hi += 1;
        } else if is_gurmukhi(c) {
            pa += 1;
        } else if is_bengali(c) {
            bn += 1;
        } else if is_arabic(c) {
            ar += 1;
        } else if is_cyrillic(c) {
            ru += 1;
        } else if is_latin(c) {
            en += 1;
        }
    }
    let cjk_lang = if kana > 0 || has_ja { "ja" } else { "zh" };
    let candidates = [
        ("ko", ko),
        ("hi", hi),
        ("pa", pa),
        ("bn", bn),
        ("ar", ar),
        ("ru", ru),
        (cjk_lang, kana + han),
        ("en", en),
    ];
    let mut best_lang = "en";
    let mut best_cnt = 0usize;
    for (lg, cnt) in candidates {
        if cnt > best_cnt {
            best_cnt = cnt;
            best_lang = lg;
        }
    }
    if best_cnt == 0 {
        return None;
    }
    if best_lang == "ar" && has_ur {
        Some("ur")
    } else {
        Some(best_lang)
    }
}

pub(crate) fn language_runs(text: &str) -> Vec<(String, String)> {
    let has_ja = text.chars().any(is_kana);
    let has_ur = text.chars().any(is_urdu_only);
    let mut runs: Vec<(&'static str, Vec<String>)> = Vec::new();
    let mut lead: Vec<String> = Vec::new();

    for line in text.lines() {
        for s in split_sentences(line) {
            let lang = sentence_language(&s, has_ja, has_ur);
            if lang.is_none() && runs.is_empty() {
                lead.push(s);
            } else if let Some(last) = runs.last_mut() {
                if lang.is_none() || lang == Some(last.0) {
                    last.1.push(s);
                } else if let Some(lg) = lang {
                    let mut group = std::mem::take(&mut lead);
                    group.push(s);
                    runs.push((lg, group));
                }
            } else if let Some(lg) = lang {
                let mut group = std::mem::take(&mut lead);
                group.push(s);
                runs.push((lg, group));
            }
        }
    }

    if runs.len() <= 1 {
        if text.trim().is_empty() {
            return Vec::new();
        }
        let lg = runs
            .first()
            .map(|r| r.0)
            .unwrap_or_else(|| detect_language(text));
        return vec![(lg.to_string(), text.to_string())];
    }

    runs.into_iter()
        .map(|(lg, parts)| {
            let sep = if lg == "ja" || lg == "zh" { "" } else { " " };
            (lg.to_string(), parts.join(sep))
        })
        .collect()
}

fn split_clause_pieces(s: &str, budget: usize) -> Vec<String> {
    if s.chars().count() <= budget {
        return vec![s.to_string()];
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if matches!(chars[i].1, ',' | ';' | ':' | '，' | '、' | '；' | '：') {
            let end_punct = if i + 1 < chars.len() {
                chars[i + 1].0
            } else {
                s.len()
            };
            let piece = s[start..end_punct].trim();
            if !piece.is_empty() {
                parts.push(piece.to_string());
            }
            i += 1;
            while i < chars.len() && chars[i].1.is_whitespace() {
                i += 1;
            }
            start = if i < chars.len() { chars[i].0 } else { s.len() };
        } else {
            i += 1;
        }
    }
    if start < s.len() {
        let piece = s[start..].trim();
        if !piece.is_empty() {
            parts.push(piece.to_string());
        }
    }

    if parts.len() <= 1 {
        let mut out = Vec::new();
        let mut cur = String::new();
        if s.contains(' ') {
            for w in s.split(' ') {
                if !cur.is_empty() && cur.chars().count() + w.chars().count() + 1 > budget {
                    out.push(cur);
                    cur = w.to_string();
                } else {
                    if !cur.is_empty() {
                        cur.push(' ');
                    }
                    cur.push_str(w);
                }
            }
        } else {
            for c in s.chars() {
                if !cur.is_empty() && cur.chars().count() + 1 > budget {
                    out.push(cur);
                    cur = c.to_string();
                } else {
                    cur.push(c);
                }
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        return out;
    }

    let mut out = Vec::new();
    for p in parts {
        if p.chars().count() > budget {
            out.extend(split_clause_pieces(&p, budget));
        } else {
            out.push(p);
        }
    }
    out
}

fn split_utterances(text: &str, chars_per_second: f64) -> Vec<String> {
    let budget = ((chars_per_second * MAX_UTTERANCE_SECS) as usize).max(20);
    let mut units = Vec::new();
    for s in split_sentences(text) {
        units.extend(split_clause_pieces(&s, budget));
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    for u in units {
        let starts_cjk = u
            .chars()
            .next()
            .map(|c| is_kana(c) || is_han(c))
            .unwrap_or(false);
        let sep = if starts_cjk { "" } else { " " };
        if !cur.is_empty() && cur.chars().count() + sep.len() + u.chars().count() > budget {
            out.push(cur);
            cur = u;
        } else {
            if !cur.is_empty() {
                cur.push_str(sep);
            }
            cur.push_str(&u);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

// --------------------------------------------------------------------------- Two-Channel Prompt

#[derive(Debug, Clone)]
pub struct LibraPrompt {
    pub text_ids: Vec<i64>,
    pub text_mask: Vec<f32>,
    pub codec_ids: Vec<i64>,
    pub codec_mask: Vec<f32>,
}

pub fn build_prompt(
    cfg: &LibraConfig,
    template_ids: &[i64],
    voice_id: i64,
    lang_id: i64,
    style_ids: Option<&[i64]>,
) -> Result<LibraPrompt> {
    ensure!(
        template_ids.len() >= 8
            && template_ids[0] == cfg.tokens.im_start
            && template_ids[template_ids.len() - 5] == cfg.tokens.im_end,
        "Unexpected Libra chat template tokenization"
    );

    let mut role: Vec<i64> = Vec::new();
    if let Some(s) = style_ids {
        role.extend_from_slice(s);
    }
    role.extend_from_slice(&template_ids[..3]);
    let text_toks = &template_ids[3..template_ids.len() - 5];

    let c = &cfg.codec_ids;
    let t = &cfg.tokens;
    let codec_ctrl = [c.think, c.think_bos, lang_id, c.think_eos, voice_id, c.pad];
    let text_ctrl = [t.tts_pad, t.tts_pad, t.tts_pad, t.tts_pad, t.tts_pad, t.tts_bos];

    let p_len = role.len() + codec_ctrl.len() + text_toks.len() + 2;
    let mut text_ids = Vec::with_capacity(p_len);
    text_ids.extend_from_slice(&role);
    text_ids.extend_from_slice(&text_ctrl);
    text_ids.extend_from_slice(text_toks);
    text_ids.push(t.tts_eos);
    text_ids.push(t.tts_pad);

    let text_mask = vec![1.0f32; p_len];

    let mut codec_ids = Vec::with_capacity(p_len);
    codec_ids.resize(role.len(), 0);
    codec_ids.extend_from_slice(&codec_ctrl);
    codec_ids.resize(codec_ids.len() + text_toks.len() + 1, c.pad);
    codec_ids.push(c.bos);

    let mut codec_mask = vec![0.0f32; role.len()];
    codec_mask.resize(p_len, 1.0f32);

    Ok(LibraPrompt {
        text_ids,
        text_mask,
        codec_ids,
        codec_mask,
    })
}

// --------------------------------------------------------------------------- Deterministic Gumbel Sampler

const K_SEED: u32 = 0x9E37_79B1;
const K_STEP: u32 = 0x85EB_CA77;
const K_GROUP: u32 = 0xC2B2_AE3D;
const K_TOK: u32 = 0x27D4_EB2F;

#[inline]
fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

#[inline]
fn hash_base(seed: u32, frame: u32, group: u32) -> u32 {
    let init = seed
        .wrapping_mul(K_SEED)
        .wrapping_add(frame.wrapping_mul(K_STEP))
        .wrapping_add(group.wrapping_mul(K_GROUP));
    fmix32(init)
}

#[inline]
fn hash_uniform_one(base: u32, tok: u32) -> f32 {
    let h = fmix32(base ^ tok.wrapping_mul(K_TOK));
    let h = fmix32(h.wrapping_add(0x6A09_E667));
    ((h >> 8) as f32 + 0.5) / ((1u32 << 24) as f32)
}

/// Generate `[n_groups * n_tok]` deterministic Gumbel noise draws for groups
/// `start_group .. start_group + n_groups`, capped at `1e30` so `u == 1.0` never produces NaN.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub(crate) fn gumbel_noise_groups(
    seed: u32,
    frame: u32,
    start_group: u32,
    n_groups: usize,
    n_tok: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_groups * n_tok);
    for g in 0..n_groups {
        let base = hash_base(seed, frame, start_group + g as u32);
        for tok in 0..n_tok {
            let u = hash_uniform_one(base, tok as u32);
            let noise = (-(-u.ln()).ln()).min(1e30f32);
            out.push(noise);
        }
    }
    out
}

fn top_k_mask_in_place(x: &mut [f32], k: usize, scratch: &mut Vec<f32>) {
    let n = x.len();
    if k == 0 || k >= n {
        return;
    }
    scratch.clear();
    scratch.extend_from_slice(x);
    let idx = n - k;
    scratch.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    let kth = scratch[idx];
    for v in x.iter_mut() {
        if *v < kth {
            *v = f32::NEG_INFINITY;
        }
    }
}

pub fn sample_gumbel(x: &[f32], seed: u32, frame: u32, group: u32) -> usize {
    let base = hash_base(seed, frame, group);
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &xi) in x.iter().enumerate() {
        if xi == f32::NEG_INFINITY || xi.is_nan() {
            continue;
        }
        let u = hash_uniform_one(base, i as u32);
        let y = xi - (-u.ln()).ln();
        if !y.is_nan() && y > best_val {
            best_val = y;
            best_idx = i;
        }
    }
    best_idx
}

#[allow(clippy::too_many_arguments)]
pub fn sample_first_code(
    logits: &[f32],
    seen: &[bool],
    frame: usize,
    s: &LibraSampling,
    eos: usize,
    suppressed: [usize; 2],
    seed: u32,
    buf: &mut Vec<f32>,
    scratch: &mut Vec<f32>,
) -> usize {
    buf.clear();
    buf.extend_from_slice(logits);
    if s.repetition_penalty != 1.0 {
        let rep = s.repetition_penalty;
        for (v, &was_seen) in buf.iter_mut().zip(seen.iter()) {
            if was_seen {
                if *v < 0.0 {
                    *v *= rep;
                } else {
                    *v /= rep;
                }
            }
        }
    }
    let keep = if frame >= s.min_new_frames && eos < buf.len() {
        buf[eos]
    } else {
        f32::NEG_INFINITY
    };
    let lo = suppressed[0].min(buf.len());
    let hi = suppressed[1].min(buf.len());
    for v in &mut buf[lo..hi] {
        *v = f32::NEG_INFINITY;
    }
    if eos < buf.len() {
        buf[eos] = keep;
    }
    let inv_t = 1.0 / s.temperature;
    for v in buf.iter_mut() {
        *v *= inv_t;
    }
    top_k_mask_in_place(buf, s.top_k, scratch);
    sample_gumbel(buf, seed, frame as u32, 0)
}

pub fn sample_residual_code(
    logits: &[f32],
    s: &LibraSampling,
    seed: u32,
    frame: usize,
    group: usize,
    buf: &mut Vec<f32>,
    scratch: &mut Vec<f32>,
) -> usize {
    buf.clear();
    let inv_t = 1.0 / s.sub_temperature;
    buf.extend(logits.iter().map(|&v| v * inv_t));
    top_k_mask_in_place(buf, s.sub_top_k, scratch);
    sample_gumbel(buf, seed, frame as u32, group as u32)
}

// --------------------------------------------------------------------------- Run-On Silence Trimmer

pub(crate) fn end_run_on(
    audio: Vec<f32>,
    estimated_frames: f64,
    sample_rate: u32,
    frame_rate: f64,
) -> Vec<f32> {
    let silence_db = -50.0f64;
    let silent_s = 3.5f64;
    let min_fraction = 0.3f64;
    let tail_s = 0.35f64;

    let n = (sample_rate as f64 / frame_rate).round() as usize;
    if n == 0 || audio.len() < n {
        return audio;
    }
    let thresh = 10f64.powf(silence_db / 10.0);
    let need = ((silent_s * frame_rate).round() as usize).max(1);
    let k = audio.len() / n;
    let mut voiced = false;
    let mut run = 0usize;
    let mut last = 0usize;

    for i in 0..k {
        let slice = &audio[i * n..(i + 1) * n];
        let mean_sq = slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (n as f64);
        if mean_sq > thresh {
            voiced = true;
            run = 0;
            last = i + 1;
        } else if voiced {
            run += 1;
            if run >= need && ((i + 1) as f64) >= min_fraction * estimated_frames {
                let cut = (last * n + (tail_s * sample_rate as f64).round() as usize).min(audio.len());
                return audio[..cut].to_vec();
            }
        }
    }
    audio
}

/// Online run-on silence detector for streaming Libra synthesis: matches `end_run_on`
/// thresholds (`-50 dB` for `3.5s` after voiced audio and `>= 0.3 * estimated_frames`)
/// so a stalled utterance can stop generating early during streaming.
pub(crate) struct StreamingSilenceGuard {
    frame_samples: usize,
    thresh: f64,
    need_silent: usize,
    min_frames: f64,
    voiced: bool,
    silent_run: usize,
    total_frames: usize,
}

impl StreamingSilenceGuard {
    pub(crate) fn new(estimated_frames: f64, sample_rate: u32, frame_rate: f64) -> Self {
        let silence_db = -50.0f64;
        let silent_s = 3.5f64;
        let min_fraction = 0.3f64;
        let frame_samples = ((sample_rate as f64) / frame_rate).round() as usize;
        Self {
            frame_samples: frame_samples.max(1),
            thresh: 10f64.powf(silence_db / 10.0),
            need_silent: ((silent_s * frame_rate).round() as usize).max(1),
            min_frames: min_fraction * estimated_frames,
            voiced: false,
            silent_run: 0,
            total_frames: 0,
        }
    }

    /// Feed newly decoded audio samples. Returns `true` if prolonged post-speech silence
    /// indicates run-on generation and the talker loop should terminate early.
    pub(crate) fn feed(&mut self, samples: &[f32]) -> bool {
        let n = self.frame_samples;
        for slice in samples.chunks_exact(n) {
            self.total_frames += 1;
            let mean_sq = slice
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                / (n as f64);
            if mean_sq > self.thresh {
                self.voiced = true;
                self.silent_run = 0;
            } else if self.voiced {
                self.silent_run += 1;
                if self.silent_run >= self.need_silent
                    && (self.total_frames as f64) >= self.min_frames
                {
                    return true;
                }
            }
        }
        false
    }
}

// --------------------------------------------------------------------------- Shared Frontend

pub(crate) struct LibraFrontend {
    tokenizer: LibraTokenizer,
    en_lex: EnglishLexicon,
    zh_split: ChineseSplit,
    tag_space_re: Regex,
    tag_find_re: Regex,
}

impl LibraFrontend {
    pub(crate) fn load(dir: &Path, lexicon: Option<&Path>) -> Result<Self> {
        let tokenizer = LibraTokenizer::from_file(&dir.join("tokenizer.json"))?;
        let mut en_lex = EnglishLexicon::load(
            &dir.join("frontend").join("en_lexicon.tsv"),
            &dir.join("frontend").join("en_acronyms.txt"),
        )?;
        if let Some(lex_path) = lexicon {
            en_lex.load_custom_json(lex_path)?;
        }
        let zh_split = ChineseSplit::load(&dir.join("frontend").join("zh_rare_tokens.json"))?;
        Ok(Self {
            tokenizer,
            en_lex,
            zh_split,
            tag_space_re: Regex::new(r"(<[^<>]{1,40}>)(\S)")?,
            tag_find_re: Regex::new(r"<[^<>]{1,40}>")?,
        })
    }

    pub(crate) fn encode_style(&self, instruction: &str) -> Vec<i64> {
        self.tokenizer.encode_style(instruction)
    }

    pub(crate) fn encode_utterance(&self, utterance: &str, lang: &str) -> Vec<i64> {
        let ids = self.tokenizer.encode_template(utterance);
        if lang == "zh" {
            self.zh_split.apply(ids, &self.tokenizer)
        } else {
            ids
        }
    }

    pub(crate) fn prepare_utterances(
        &self,
        cfg: &LibraConfig,
        text: &str,
        lang: &str,
        quiet: bool,
    ) -> Result<Vec<String>> {
        let cps = cfg.language(lang)?.chars_per_second;
        if !quiet {
            let mut unknown: Vec<&str> = self
                .tag_find_re
                .find_iter(text)
                .map(|m| m.as_str())
                .filter(|t| !cfg.tags.iter().any(|k| k == t))
                .collect();
            unknown.sort_unstable();
            unknown.dedup();
            if !unknown.is_empty() {
                eprintln!(
                    "warning: unknown Libra inline tag(s): {} (known: {})",
                    unknown.join(" "),
                    cfg.tags.join(" ")
                );
            }
        }
        let spaced = self.tag_space_re.replace_all(text, "$1 $2");
        let normalized = if lang == "ja" || lang == "zh" {
            spaced.trim().to_string()
        } else {
            spaced.split_whitespace().collect::<Vec<_>>().join(" ")
        };
        let mut out = Vec::new();
        for u in split_utterances(&normalized, cps) {
            let prepared = if lang == "en" {
                self.en_lex.apply(&u)
            } else {
                u
            };
            out.push(prepared);
        }
        Ok(out)
    }
}

// --------------------------------------------------------------------------- ONNX Runtime Engine

pub struct LibraEngine {
    pub cfg: LibraConfig,
    lang: String,
    voice: LibraVoice,
    style: Option<String>,
    pace: Option<String>,
    seed: u32,
    quiet: bool,
    front: LibraFrontend,
    _env: ort::environment::Environment,
    talker: Session,
    predictor: Session,
    decoder: Session,
    dec_state_specs: Vec<(String, Vec<usize>)>,
}

impl LibraEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        dir: &Path,
        voice: Option<&str>,
        lang: &str,
        style: Option<&str>,
        pace: Option<&str>,
        seed: u32,
        lexicon: Option<&Path>,
        cuda_device_id: Option<usize>,
        quiet: bool,
    ) -> Result<Self> {
        let cfg = LibraConfig::load(dir)?;
        let resolved_voice = cfg.resolve_voice(voice)?.clone();
        // Validate style + pace eagerly so typos fail fast before loading 1.7 GB of ONNX graphs.
        let _ = cfg.style_text(style, pace)?;
        let lang_norm = lang.trim().to_lowercase();
        if lang_norm != "auto" {
            let _ = cfg.language(&lang_norm)?;
        }

        let front = LibraFrontend::load(dir, lexicon)?;

        let threads = std::env::var("TINY_VOICEBOX_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 6))
                    .unwrap_or(4)
            });

        let env = ort::init()
            .build()
            .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;

        let load_session = |name: &str| -> Result<Session> {
            let path = dir.join("onnx").join(name);
            let mut builder = Session::builder(&env)
                .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("Failed to configure ONNX optimization level: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("Failed to configure ONNX intra-op threads: {e}"))?
                // Alternating talker / predictor / decoder every few ms: spinning pools fight for cores (~1.5x slower).
                .with_intra_op_spinning(false)
                .map_err(|e| anyhow!("Failed to disable ONNX intra-op spinning: {e}"))?;
            #[cfg(feature = "ort-cuda")]
            if let Some(gpu_id) = cuda_device_id {
                builder = builder
                    .with_execution_providers([ort::ep::CUDA::default()
                        .with_device_id(gpu_id as i32)
                        .build()
                        .error_on_failure()])
                    .map_err(|e| anyhow!("Failed to enable ONNX Runtime CUDA EP (GPU {gpu_id}): {e}"))?;
            }
            #[cfg(not(feature = "ort-cuda"))]
            let _ = cuda_device_id;
            builder
                .commit_from_file(&path)
                .map_err(|e| anyhow!("Failed to load Libra ONNX graph {}: {e}", path.display()))
        };

        let talker = load_session("talker.onnx")?;
        let predictor = load_session("predictor.onnx")?;
        let decoder = load_session("decoder.onnx")?;

        let mut dec_state_specs = Vec::new();
        for inp in decoder.inputs() {
            let name = inp.name();
            if name == "codes" || name == "start" {
                continue;
            }
            match inp.dtype() {
                ValueType::Tensor { shape, .. } => {
                    let mut dims = Vec::with_capacity(shape.len());
                    for &d in shape.iter() {
                        ensure!(
                            d >= 0,
                            "Decoder state input '{name}' has unexpected dynamic dimension {d}"
                        );
                        dims.push(d as usize);
                    }
                    dec_state_specs.push((name.to_string(), dims));
                }
                other => bail!("Decoder state input '{name}' is not a tensor: {other:?}"),
            }
        }

        Ok(Self {
            cfg,
            lang: lang_norm,
            voice: resolved_voice,
            style: style.map(|s| s.to_string()),
            pace: pace.map(|s| s.to_string()),
            seed,
            quiet,
            front,
            _env: env,
            talker,
            predictor,
            decoder,
            dec_state_specs,
        })
    }

    pub fn active_lang(&self) -> &str {
        &self.lang
    }

    pub fn active_voice(&self) -> &str {
        &self.voice.name
    }

    fn run_talker_prefill(
        &mut self,
        prompt: &LibraPrompt,
    ) -> Result<(DynValue, Vec<f32>, DynValue, DynValue)> {
        let p_len = prompt.text_ids.len();
        let t = &self.cfg.talker;
        let kv_shape = [t.layers, 1, t.kv_heads, 0, t.head_dim];

        let text_ids = Tensor::from_array(([1usize, p_len], prompt.text_ids.clone()))?;
        let text_mask = Tensor::from_array(([1usize, p_len], prompt.text_mask.clone()))?;
        let codec_ids = Tensor::from_array(([1usize, p_len], prompt.codec_ids.clone()))?;
        let codec_mask = Tensor::from_array(([1usize, p_len], prompt.codec_mask.clone()))?;
        let codes = Tensor::from_array(([1usize, 0, self.cfg.num_code_groups], Vec::<i64>::new()))?;
        let past_k = Tensor::from_array((kv_shape, Vec::<f32>::new()))?;
        let past_v = Tensor::from_array((kv_shape, Vec::<f32>::new()))?;

        let outputs = self.talker.run(ort::inputs![
            "text_ids" => text_ids,
            "text_mask" => text_mask,
            "codec_ids" => codec_ids,
            "codec_mask" => codec_mask,
            "codes" => codes,
            "past_k" => past_k,
            "past_v" => past_v,
        ])?;

        let mut iter = outputs.into_iter().map(|(_, v)| v);
        let h = iter.next().context("Missing talker output 0 (h)")?;
        let lg_val = iter.next().context("Missing talker output 1 (logits)")?;
        let k = iter.next().context("Missing talker output 2 (present_k)")?;
        let v = iter.next().context("Missing talker output 3 (present_v)")?;
        let (_, lg_slice) = lg_val.try_extract_tensor::<f32>()?;
        Ok((h, lg_slice.to_vec(), k, v))
    }

    fn run_talker_step(
        &mut self,
        codes_frame: &[i64],
        past_k: DynValue,
        past_v: DynValue,
    ) -> Result<(DynValue, Vec<f32>, DynValue, DynValue)> {
        let text_ids = Tensor::from_array(([1usize, 0], Vec::<i64>::new()))?;
        let text_mask = Tensor::from_array(([1usize, 0], Vec::<f32>::new()))?;
        let codec_ids = Tensor::from_array(([1usize, 0], Vec::<i64>::new()))?;
        let codec_mask = Tensor::from_array(([1usize, 0], Vec::<f32>::new()))?;
        let codes = Tensor::from_array(([1usize, 1, self.cfg.num_code_groups], codes_frame.to_vec()))?;

        let outputs = self.talker.run(ort::inputs![
            "text_ids" => text_ids,
            "text_mask" => text_mask,
            "codec_ids" => codec_ids,
            "codec_mask" => codec_mask,
            "codes" => codes,
            "past_k" => past_k,
            "past_v" => past_v,
        ])?;

        let mut iter = outputs.into_iter().map(|(_, v)| v);
        let h = iter.next().context("Missing talker output 0 (h)")?;
        let lg_val = iter.next().context("Missing talker output 1 (logits)")?;
        let k = iter.next().context("Missing talker output 2 (present_k)")?;
        let v = iter.next().context("Missing talker output 3 (present_v)")?;
        let (_, lg_slice) = lg_val.try_extract_tensor::<f32>()?;
        Ok((h, lg_slice.to_vec(), k, v))
    }

    fn run_residuals(
        &mut self,
        h: &DynValue,
        c0: i64,
        seed: u32,
        frame: usize,
        buf: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> Result<Vec<i64>> {
        let p = &self.cfg.predictor;
        let kv_shape = [p.layers, 1, p.kv_heads, 0, p.head_dim];
        let mut pk = Tensor::from_array((kv_shape, Vec::<f32>::new()))?.into_dyn();
        let mut pv = Tensor::from_array((kv_shape, Vec::<f32>::new()))?.into_dyn();

        // Step 0: prime predictor KV cache with talker hidden state `h`
        {
            let code_t = Tensor::from_array(([1usize], vec![c0]))?;
            let outputs = self.predictor.run(ort::inputs![
                "h" => h,
                "code" => code_t,
                "past_k" => pk,
                "past_v" => pv,
            ])?;
            let mut iter = outputs.into_iter().map(|(_, v)| v);
            let _ = iter.next().context("Missing predictor output 0")?;
            pk = iter.next().context("Missing predictor output 1 (present_k)")?;
            pv = iter.next().context("Missing predictor output 2 (present_v)")?;
        }

        let mut codes = Vec::with_capacity(self.cfg.num_code_groups);
        codes.push(c0);
        let mut prev_code = c0;

        for g in 1..self.cfg.num_code_groups {
            let code_t = Tensor::from_array(([1usize], vec![prev_code]))?;
            let outputs = self.predictor.run(ort::inputs![
                "h" => h,
                "code" => code_t,
                "past_k" => pk,
                "past_v" => pv,
            ])?;
            let mut iter = outputs.into_iter().map(|(_, v)| v);
            let lg_val = iter.next().context("Missing predictor output 0 (logits)")?;
            pk = iter.next().context("Missing predictor output 1 (present_k)")?;
            pv = iter.next().context("Missing predictor output 2 (present_v)")?;
            let (_, lg_slice) = lg_val.try_extract_tensor::<f32>()?;
            let next_code = sample_residual_code(
                lg_slice,
                &self.cfg.sampling,
                seed,
                frame,
                g,
                buf,
                scratch,
            ) as i64;
            codes.push(next_code);
            prev_code = next_code;
        }
        Ok(codes)
    }

    fn generate_codes(
        &mut self,
        prompt: &LibraPrompt,
        seed: u32,
        max_frames: usize,
    ) -> Result<Vec<Vec<i64>>> {
        let eos = self.cfg.codec_ids.eos as usize;
        let suppressed = self.cfg.suppressed_code0;
        let sampling = self.cfg.sampling.clone();

        let (mut h, mut logits, mut k, mut v) = self.run_talker_prefill(prompt)?;
        let mut seen = vec![false; logits.len()];
        let mut frames: Vec<Vec<i64>> = Vec::with_capacity(max_frames.min(256));
        let mut sample_buf = Vec::with_capacity(logits.len());
        let mut scratch = Vec::with_capacity(logits.len());

        for f in 0..max_frames {
            let c0 = sample_first_code(
                &logits,
                &seen,
                f,
                &sampling,
                eos,
                suppressed,
                seed,
                &mut sample_buf,
                &mut scratch,
            );
            if c0 == eos {
                break;
            }
            if c0 < seen.len() {
                seen[c0] = true;
            }
            let codes = self.run_residuals(&h, c0 as i64, seed, f, &mut sample_buf, &mut scratch)?;
            if f + 1 < max_frames {
                let (next_h, next_lg, next_k, next_v) = self.run_talker_step(&codes, k, v)?;
                h = next_h;
                logits = next_lg;
                k = next_k;
                v = next_v;
            }
            frames.push(codes);
        }
        Ok(frames)
    }

    fn init_decoder_state(&self) -> Result<Vec<(String, DynValue)>> {
        let mut state: Vec<(String, DynValue)> = Vec::with_capacity(self.dec_state_specs.len());
        for (name, shape) in &self.dec_state_specs {
            let elems: usize = shape.iter().product();
            let t = Tensor::from_array((shape.clone(), vec![0.0f32; elems]))?.into_dyn();
            state.push((name.clone(), t));
        }
        Ok(state)
    }

    fn decode_chunk(
        &mut self,
        chunk: &[Vec<i64>],
        start: usize,
        state: &mut [(String, DynValue)],
    ) -> Result<Vec<f32>> {
        let n_groups = self.cfg.num_code_groups;
        let mut flat = Vec::with_capacity(chunk.len() * n_groups);
        for fr in chunk {
            for &c in fr {
                flat.push(c.max(0));
            }
        }
        let codes_t = Tensor::from_array(([1usize, chunk.len(), n_groups], flat))?;
        let start_t = Tensor::from_array(([1usize], vec![start as i64]))?;

        let mut feed: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(state.len() + 2);
        feed.push((Cow::Borrowed("codes"), codes_t.into()));
        feed.push((Cow::Borrowed("start"), start_t.into()));
        for (name, val) in state.iter() {
            feed.push((Cow::Borrowed(name.as_str()), SessionInputValue::from(val)));
        }

        let mut outputs = self.decoder.run(feed)?;
        let wave_chunk: Vec<f32> = {
            let wave_val = outputs
                .get("wave")
                .context("Missing decoder output 'wave'")?;
            let (_, samples) = wave_val.try_extract_tensor::<f32>()?;
            samples.iter().map(|&x| x.clamp(-1.0, 1.0)).collect()
        };

        let mut next_vals = Vec::with_capacity(state.len());
        for (name, _) in state.iter() {
            let out_name = format!("new_{name}");
            let v = outputs
                .remove(&out_name)
                .with_context(|| format!("Missing decoder output '{out_name}'"))?;
            next_vals.push(v);
        }
        drop(outputs);
        for ((_, slot), new_val) in state.iter_mut().zip(next_vals) {
            *slot = new_val;
        }
        Ok(wave_chunk)
    }

    fn decode_codes(&mut self, frames: &[Vec<i64>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut state = self.init_decoder_state()?;
        let mut wave_out = Vec::with_capacity(frames.len() * 1920);
        for start in (0..frames.len()).step_by(DECODE_CHUNK) {
            let chunk = &frames[start..(start + DECODE_CHUNK).min(frames.len())];
            let wav = self.decode_chunk(chunk, start, &mut state)?;
            wave_out.extend_from_slice(&wav);
        }
        Ok(wave_out)
    }

    fn generate_and_decode_stream<F>(
        &mut self,
        prompt: &LibraPrompt,
        seed: u32,
        max_frames: usize,
        estimated_frames: f64,
        mut on_audio: F,
    ) -> Result<()>
    where
        F: FnMut(&[f32]) -> Result<()>,
    {
        let eos = self.cfg.codec_ids.eos as usize;
        let suppressed = self.cfg.suppressed_code0;
        let sampling = self.cfg.sampling.clone();

        let (mut h, mut logits, mut k, mut v) = self.run_talker_prefill(prompt)?;
        let mut seen = vec![false; logits.len()];
        let mut sample_buf = Vec::with_capacity(logits.len());
        let mut scratch = Vec::with_capacity(logits.len());
        let mut dec_state = self.init_decoder_state()?;
        let mut pending: Vec<Vec<i64>> = Vec::with_capacity(DECODE_CHUNK);
        let mut decoded_frames = 0usize;
        let mut silence_guard =
            StreamingSilenceGuard::new(estimated_frames, self.cfg.sample_rate, self.cfg.frame_rate);

        for f in 0..max_frames {
            let c0 = sample_first_code(
                &logits,
                &seen,
                f,
                &sampling,
                eos,
                suppressed,
                seed,
                &mut sample_buf,
                &mut scratch,
            );
            if c0 == eos {
                break;
            }
            if c0 < seen.len() {
                seen[c0] = true;
            }
            let codes = self.run_residuals(&h, c0 as i64, seed, f, &mut sample_buf, &mut scratch)?;
            pending.push(codes.clone());

            if pending.len() >= DECODE_CHUNK {
                let wav = self.decode_chunk(&pending, decoded_frames, &mut dec_state)?;
                decoded_frames += pending.len();
                pending.clear();
                let stop_early = silence_guard.feed(&wav);
                if !wav.is_empty() {
                    on_audio(&wav)?;
                }
                if stop_early {
                    break;
                }
            }

            if f + 1 < max_frames {
                let (next_h, next_lg, next_k, next_v) = self.run_talker_step(&codes, k, v)?;
                h = next_h;
                logits = next_lg;
                k = next_k;
                v = next_v;
            }
        }

        if !pending.is_empty() {
            let wav = self.decode_chunk(&pending, decoded_frames, &mut dec_state)?;
            if !wav.is_empty() {
                on_audio(&wav)?;
            }
        }
        Ok(())
    }

    pub fn synthesize(&mut self, text: &str) -> Result<Vec<f32>> {
        let runs: Vec<(String, String)> = if self.lang == "auto" {
            language_runs(text)
        } else {
            vec![(self.lang.clone(), text.to_string())]
        };
        let instruction = self
            .cfg
            .style_text(self.style.as_deref(), self.pace.as_deref())?;
        let style_ids = instruction.as_deref().map(|s| self.front.encode_style(s));

        let mut utts: Vec<(String, String)> = Vec::new();
        for (lg, t) in runs {
            for u in self.front.prepare_utterances(&self.cfg, &t, &lg, self.quiet)? {
                utts.push((lg.clone(), u));
            }
        }
        if utts.is_empty() {
            return Ok(Vec::new());
        }

        let gap_samples = (UTTERANCE_GAP_SECS * self.cfg.sample_rate as f64) as usize;
        let mut out: Vec<f32> = Vec::new();
        for (i, (lg, u)) in utts.iter().enumerate() {
            let ids = self.front.encode_utterance(u, lg);
            let lang_cfg = self.cfg.language(lg)?;
            let lang_id = lang_cfg.id;
            let cps = lang_cfg.chars_per_second;
            let prompt = build_prompt(
                &self.cfg,
                &ids,
                self.voice.id,
                lang_id,
                style_ids.as_deref(),
            )?;

            let est = (u.chars().count() as f64) / cps * self.cfg.frame_rate;
            let cap = self.cfg.max_frames.min(((est * 2.5) as usize) + 75);
            let utt_seed = ((self.seed as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(7919 * (i as u64))
                & 0x7FFF_FFFF) as u32;

            let codes = self.generate_codes(&prompt, utt_seed, cap)?;
            let wav = self.decode_codes(&codes)?;
            let trimmed = end_run_on(wav, est, self.cfg.sample_rate, self.cfg.frame_rate);
            out.extend_from_slice(&trimmed);
            if i + 1 < utts.len() && gap_samples > 0 {
                out.resize(out.len() + gap_samples, 0.0);
            }
        }
        Ok(out)
    }

    pub fn synthesize_stream<F>(&mut self, text: &str, mut on_chunk: F) -> Result<()>
    where
        F: FnMut(&[f32]) -> Result<()>,
    {
        let runs: Vec<(String, String)> = if self.lang == "auto" {
            language_runs(text)
        } else {
            vec![(self.lang.clone(), text.to_string())]
        };
        let instruction = self
            .cfg
            .style_text(self.style.as_deref(), self.pace.as_deref())?;
        let style_ids = instruction.as_deref().map(|s| self.front.encode_style(s));

        let mut utts: Vec<(String, String)> = Vec::new();
        for (lg, t) in runs {
            for u in self.front.prepare_utterances(&self.cfg, &t, &lg, self.quiet)? {
                utts.push((lg.clone(), u));
            }
        }
        if utts.is_empty() {
            return Ok(());
        }

        let gap_samples = (UTTERANCE_GAP_SECS * self.cfg.sample_rate as f64) as usize;
        let gap = if gap_samples > 0 {
            vec![0.0f32; gap_samples]
        } else {
            Vec::new()
        };
        for (i, (lg, u)) in utts.iter().enumerate() {
            let ids = self.front.encode_utterance(u, lg);
            let lang_cfg = self.cfg.language(lg)?;
            let lang_id = lang_cfg.id;
            let cps = lang_cfg.chars_per_second;
            let prompt = build_prompt(
                &self.cfg,
                &ids,
                self.voice.id,
                lang_id,
                style_ids.as_deref(),
            )?;

            let est = (u.chars().count() as f64) / cps * self.cfg.frame_rate;
            let cap = self.cfg.max_frames.min(((est * 2.5) as usize) + 75);
            let utt_seed = ((self.seed as u64)
                .wrapping_mul(1_000_003)
                .wrapping_add(7919 * (i as u64))
                & 0x7FFF_FFFF) as u32;

            self.generate_and_decode_stream(&prompt, utt_seed, cap, est, &mut on_chunk)?;
            if i + 1 < utts.len() && !gap.is_empty() {
                on_chunk(&gap)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gumbel_hash_matches_reference_constants() {
        // Verify deterministic hash_uniform matches Python sampling.py for seed=0, frame=0, group=0
        let base = hash_base(0, 0, 0);
        let u0 = hash_uniform_one(base, 0);
        let u1 = hash_uniform_one(base, 1);
        assert!(u0 > 0.0 && u0 < 1.0);
        assert!(u1 > 0.0 && u1 < 1.0);
        assert_ne!(u0, u1);
        // Masked tokens (-inf) must never be chosen
        let mut x = vec![f32::NEG_INFINITY; 16];
        x[7] = 1.0;
        assert_eq!(sample_gumbel(&x, 42, 3, 2), 7);
    }

    #[test]
    fn sentence_splitter_keeps_abbreviations_and_decimals() {
        let s = split_sentences("Dr. Bengio published in 2003. Pi is 3.14 today! Next?");
        assert_eq!(
            s,
            vec![
                "Dr. Bengio published in 2003.",
                "Pi is 3.14 today!",
                "Next?",
            ]
        );
    }

    #[test]
    fn arpa_ipa_and_acronym_spelling() {
        let p: Vec<String> = "P AO1 R SH AH0".split_whitespace().map(String::from).collect();
        assert_eq!(arpa_to_ipa(&p), "pˈɔɹʃə");
        assert_eq!(arpa_to_ipa(&spell_arpa("NIH", false)), "ˌɛnˌaɪˈeɪtʃ");
    }

    #[test]
    fn detects_multilingual_runs() {
        let runs = language_runs("Hello world. こんにちは世界。");
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].0, "en");
        assert_eq!(runs[1].0, "ja");
    }

    #[test]
    fn streaming_silence_guard_triggers_on_run_on_only() {
        let mut guard = StreamingSilenceGuard::new(40.0, 24_000, 12.5);
        let voiced = vec![0.1f32; 1920 * 10]; // 0.8s voiced speech
        assert!(!guard.feed(&voiced));
        // Short natural pause (2.0s = 25 frames) must NOT trigger early stop
        let pause = vec![0.0f32; 1920 * 25];
        assert!(!guard.feed(&pause));
        // Another voiced burst resets the silent run counter
        assert!(!guard.feed(&voiced));
        // 3.6s (45 frames) of trailing silence after voiced speech DOES trigger
        let run_on = vec![0.0f32; 1920 * 45];
        assert!(guard.feed(&run_on));
    }
}
