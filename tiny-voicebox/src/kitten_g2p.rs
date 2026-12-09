//! Pure-Rust English + Spanish text normalizer and IPA phonemizer for Kitten-TTS 2 (Nano & Pico).
//!
//! Zero Python, zero PyTorch, zero spaCy, zero espeak-ng:
//! - English: number/currency/year/abbreviation normalization -> `cmu_misaki_us.json` (124,915 words
//!   in Misaki's exact IPA alphabet) -> morphological stem + compound splitting -> rule fallback.
//! - Spanish: number normalization -> deterministic Castilian/espeak-compatible IPA rules with
//!   automatic syllabification, stress placement (`ˈ`), and intervocalic lenition (`β`, `ð`, `ɣ`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

pub const MAX_PHONEME_CHUNK: usize = 350;

pub struct KittenG2P {
    cmu: HashMap<String, String>,
    vocab_chars: HashSet<char>,
    en_num_rx: Regex,
    en_currency_rx: Regex,
    es_num_rx: Regex,
    token_rx: Regex,
}

impl KittenG2P {
    pub fn load(cmu_path: Option<&Path>, vocab: &HashMap<String, i64>) -> Result<Self> {
        let mut cmu: HashMap<String, String> = if let Some(p) = cmu_path {
            let text = fs::read_to_string(p)
                .with_context(|| format!("Failed to read {}", p.display()))?;
            serde_json::from_str(&text)
                .with_context(|| format!("Failed to parse {}", p.display()))?
        } else {
            HashMap::new()
        };
        insert_builtin_tech_lexicon(&mut cmu);
        let vocab_chars: HashSet<char> = vocab.keys().filter_map(|k| k.chars().next()).collect();
        Ok(Self {
            cmu,
            vocab_chars,
            en_num_rx: Regex::new(r"\b\d+(?:\.\d+)?%?\b").unwrap(),
            en_currency_rx: Regex::new(r"\$(\d+)(?:\.(\d{1,2}))?").unwrap(),
            es_num_rx: Regex::new(r"\b\d+(?:[.,]\d+)?%?\b").unwrap(),
            token_rx: Regex::new(r#"([A-Za-zÀ-ÿ]+(?:['’][A-Za-zÀ-ÿ]+)*|[.,!?;:\-—…()"“”]+)"#).unwrap(),
        })
    }

    /// Merge user-supplied word -> Misaki IPA overrides from a JSON object file (`{"word": "IPA"}`).
    pub fn load_lexicon_file(&mut self, path: &Path) -> Result<()> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read lexicon {}", path.display()))?;
        let extra: HashMap<String, String> = serde_json::from_str(&text)
            .with_context(|| format!("Failed to parse JSON lexicon {}", path.display()))?;
        for (k, v) in extra {
            self.cmu.insert(k.trim().to_ascii_lowercase(), v);
        }
        Ok(())
    }

    /// Phonemize `text` for `"en"` or `"es"` and split into chunks <= `MAX_PHONEME_CHUNK` symbols.
    pub fn phonemize_chunks(&self, text: &str, lang: &str) -> Vec<String> {
        let sentences = split_sentences(text);
        let mut chunks: Vec<String> = Vec::new();
        let mut cur = String::new();

        for sent in sentences {
            let ps = match lang {
                "es" => self.phonemize_es(&sent),
                _ => self.phonemize_en(&sent),
            };
            let cleaned = self.filter_vocab(&ps);
            if cleaned.is_empty() {
                continue;
            }
            for piece in split_phonemes(&cleaned, MAX_PHONEME_CHUNK) {
                if !cur.is_empty() && cur.chars().count() + 1 + piece.chars().count() > MAX_PHONEME_CHUNK {
                    chunks.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(&piece);
            }
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }
        chunks
    }

    fn filter_vocab(&self, s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut prev_space = true;
        for c in s.chars() {
            if c == '¿' || c == '¡' {
                continue;
            }
            let mapped = match c {
                '(' | ')' => ',',
                '\u{202f}' | '\u{00a0}' | '\t' | '\n' | '\r' => ' ',
                _ => c,
            };
            if mapped == ' ' {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            } else if self.vocab_chars.contains(&mapped) {
                out.push(mapped);
                prev_space = false;
            }
        }
        out.trim().to_string()
    }

    // =========================================================================
    // ENGLISH G2P (Misaki IPA alphabet via CMUdict + morphology + compounds)
    // =========================================================================

    pub fn phonemize_en(&self, text: &str) -> String {
        let norm = self.normalize_en(text);
        let mut out = String::with_capacity(norm.len() * 2);
        let mut need_space = false;

        for m in self.token_rx.find_iter(&norm) {
            let tok = m.as_str();
            let first = tok.chars().next().unwrap();
            if !first.is_alphabetic() {
                // Attach punctuation directly to preceding word
                let p = tok.replace('-', " ");
                out.push_str(p.trim());
                if matches!(first, '.' | ',' | '!' | '?' | ';' | ':' | '…' | '—') {
                    need_space = true;
                }
                continue;
            }
            let ipa = self.en_word_to_ipa(tok);
            if ipa.is_empty() {
                continue;
            }
            if need_space && !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&ipa);
            need_space = true;
        }
        out
    }

    fn normalize_en(&self, text: &str) -> String {
        let mut s = text
            .replace(['’', '‘'], "'")
            .replace("Mr.", "Mister")
            .replace("Mrs.", "Misses")
            .replace("Ms.", "Miz")
            .replace("Dr.", "Doctor")
            .replace("Prof.", "Professor")
            .replace("St.", "Saint")
            .replace("vs.", "versus")
            .replace("etc.", "etcetera");

        // Currency: $12.50 -> twelve dollars and fifty cents, $0.00 -> zero dollars
        s = self
            .en_currency_rx
            .replace_all(&s, |caps: &regex::Captures| {
                let dollars: u64 = caps[1].parse().unwrap_or(0);
                let d_word = format!(
                    "{} {}",
                    en_int_to_words(dollars),
                    if dollars == 1 { "dollar" } else { "dollars" }
                );
                if let Some(cm) = caps.get(2) {
                    let c_str = cm.as_str();
                    let cents: u64 = if c_str.len() == 1 {
                        c_str.parse::<u64>().unwrap_or(0) * 10
                    } else {
                        c_str.parse::<u64>().unwrap_or(0)
                    };
                    if cents > 0 {
                        return format!(
                            "{d_word} and {} {}",
                            en_int_to_words(cents),
                            if cents == 1 { "cent" } else { "cents" }
                        );
                    }
                }
                d_word
            })
            .into_owned();

        // Numbers, years (1900..2099), decimals, and percentages
        s = self
            .en_num_rx
            .replace_all(&s, |caps: &regex::Captures| {
                let raw = caps.get(0).unwrap().as_str();
                let is_pct = raw.ends_with('%');
                let num_s = raw.trim_end_matches('%');
                let spoken = if let Some((a, b)) = num_s.split_once('.') {
                    let left = en_int_to_words(a.parse().unwrap_or(0));
                    let right: Vec<&str> = b
                        .chars()
                        .map(|d| en_digit(d.to_digit(10).unwrap_or(0)))
                        .collect();
                    format!("{left} point {}", right.join(" "))
                } else if let Ok(v) = num_s.parse::<u64>() {
                    if (1900..=2099).contains(&v) && num_s.len() == 4 {
                        en_year_to_words(v)
                    } else {
                        en_int_to_words(v)
                    }
                } else {
                    raw.to_string()
                };
                if is_pct {
                    format!("{spoken} percent")
                } else {
                    spoken
                }
            })
            .into_owned();

        s
    }

    fn lookup_cmu(&self, w: &str) -> Option<String> {
        if let Some(p) = self.cmu.get(w) {
            return Some(p.clone());
        }
        // Try folding accents (café -> cafe)
        let folded: String = w
            .nfkd()
            .filter(|c| c.is_ascii())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if folded != w {
            if let Some(p) = self.cmu.get(&folded) {
                return Some(p.clone());
            }
        }
        None
    }

    fn en_word_to_ipa(&self, raw: &str) -> String {
        // Common short ALL-CAPS acronyms (API, CPU, GPU, GPT, RNN, MLP, CLI, TTS, AI, ...)
        if raw.len() >= 2
            && raw.len() <= 5
            && raw.chars().all(|c| c.is_ascii_uppercase())
            && !matches!(raw, "RAM" | "WAV" | "PIN" | "MAC" | "RUN" | "SET" | "GET" | "TOP" | "ONNX" | "RELU" | "GELU")
            && (!self.cmu.contains_key(&raw.to_ascii_lowercase())
                || matches!(
                    raw,
                    "AI" | "UI" | "OS" | "ID" | "US" | "UK" | "IO" | "IT"
                        | "API" | "CLI" | "CPU" | "GPU" | "TTS" | "LLM" | "GPT"
                        | "RNN" | "MLP" | "BPE" | "NLP" | "SVD" | "PII" | "PDF"
                        | "SQL" | "SSH" | "URL" | "RSS"
                ))
        {
            return raw
                .chars()
                .map(en_letter_ipa)
                .collect::<Vec<_>>()
                .join(" ");
        }

        let w = raw.replace('’', "'").to_lowercase();
        // High-frequency function words matching Misaki's unstressed prosody
        match w.as_str() {
            "the" => return "ðə".to_string(),
            "a" => return "ə".to_string(),
            "to" => return "tə".to_string(),
            "of" => return "ʌv".to_string(),
            "and" => return "ænd".to_string(),
            "in" => return "ɪn".to_string(),
            "for" => return "fɔɹ".to_string(),
            "are" => return "ɑɹ".to_string(),
            "we" => return "wi".to_string(),
            "is" => return "ɪz".to_string(),
            _ => {}
        }

        if let Some(p) = self.lookup_cmu(&w) {
            return p;
        }

        // Possessive 's
        if let Some(stem) = w.strip_suffix("'s") {
            if let Some(p) = self.lookup_cmu(stem) {
                return append_en_s(&p);
            }
        }
        // Regular inflections (-s, -es, -ed, -ing, -ly, -er, -est)
        if let Some(stem) = w.strip_suffix("ies") {
            let cand = format!("{stem}y");
            if let Some(p) = self.lookup_cmu(&cand) {
                return append_en_s(&p);
            }
        }
        if let Some(stem) = w.strip_suffix("es") {
            if let Some(p) = self.lookup_cmu(stem) {
                return append_en_s(&p);
            }
        }
        if let Some(stem) = w.strip_suffix('s') {
            if stem.len() >= 2 {
                if let Some(p) = self.lookup_cmu(stem) {
                    return append_en_s(&p);
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ing") {
            for cand in [stem.to_string(), format!("{stem}e")] {
                if let Some(p) = self.lookup_cmu(&cand) {
                    return format!("{p}ɪŋ");
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ed") {
            for cand in [stem.to_string(), format!("{stem}e")] {
                if let Some(p) = self.lookup_cmu(&cand) {
                    return append_en_ed(&p);
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ly") {
            if let Some(p) = self.lookup_cmu(stem) {
                return format!("{p}li");
            }
        }

        // Compound word split (e.g., "voicebox" -> "voice" + "box" -> "vˈYsbɑks")
        if w.is_ascii() && w.len() >= 5 {
            for split in 3..=(w.len() - 2) {
                let left = &w[..split];
                let right = &w[split..];
                if let (Some(lp), Some(rp)) = (self.cmu.get(left), self.cmu.get(right)) {
                    let rp_unstressed = rp.replace('ˈ', "");
                    return format!("{lp}{rp_unstressed}");
                }
            }
        }

        // Fallback rule-based English G2P
        en_rule_fallback(&w)
    }

    // =========================================================================
    // SPANISH G2P (Deterministic Castilian/espeak IPA matching Kitten vocab)
    // =========================================================================

    pub fn phonemize_es(&self, text: &str) -> String {
        let norm = self.normalize_es(text);
        let mut out = String::with_capacity(norm.len() * 2);
        let mut need_space = false;

        for m in self.token_rx.find_iter(&norm) {
            let tok = m.as_str();
            let first = tok.chars().next().unwrap();
            if !first.is_alphabetic() {
                for c in tok.chars() {
                    if !matches!(c, '¿' | '¡') {
                        out.push(c);
                    }
                }
                if matches!(first, '.' | ',' | '!' | '?' | ';' | ':' | '…' | '—') {
                    need_space = true;
                }
                continue;
            }
            let ipa = es_word_to_ipa(tok);
            if ipa.is_empty() {
                continue;
            }
            if need_space && !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&ipa);
            need_space = true;
        }
        out
    }

    fn normalize_es(&self, text: &str) -> String {
        let s = text.replace(['¿', '¡'], "");
        self.es_num_rx
            .replace_all(&s, |caps: &regex::Captures| {
                let raw = caps.get(0).unwrap().as_str();
                let is_pct = raw.ends_with('%');
                let num_s = raw.trim_end_matches('%');
                let spoken = if let Some((a, b)) = num_s.split_once('.').or_else(|| num_s.split_once(',')) {
                    let left = es_int_to_words(a.parse().unwrap_or(0));
                    let right = es_int_to_words(b.parse().unwrap_or(0));
                    format!("{left} coma {right}")
                } else if let Ok(v) = num_s.parse::<u64>() {
                    es_int_to_words(v)
                } else {
                    raw.to_string()
                };
                if is_pct {
                    format!("{spoken} por ciento")
                } else {
                    spoken
                }
            })
            .into_owned()
    }
}

fn abbrev_end(s: &str) -> bool {
    let Some(stem_all) = s.strip_suffix('.') else {
        return false;
    };
    let w = stem_all.split_whitespace().last().unwrap_or(stem_all);
    let mut chars = w.chars();
    if let (Some(first), None) = (chars.next(), chars.next()) {
        if first.is_uppercase() {
            return true;
        }
    }
    matches!(
        w.to_lowercase().as_str(),
        "mr" | "mrs" | "ms" | "dr" | "st" | "prof" | "sr" | "jr" | "vs" | "etc" | "e.g" | "i.e" | "no" | "fig" | "vol"
    ) || (w.contains('.') && w.split('.').all(|x| x.chars().count() == 1))
}

fn split_sentences(text: &str) -> Vec<String> {
    let s = text.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut raw_parts: Vec<&str> = Vec::new();
    let mut start_byte = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i].1;
        if matches!(c, '.' | '!' | '?' | '…') {
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j].1, '.' | '!' | '?' | '…') {
                j += 1;
            }
            while j < chars.len() && matches!(chars[j].1, '"' | '\'' | '”' | '’' | ')' | ']') {
                j += 1;
            }
            if j == chars.len() || chars[j].1.is_whitespace() {
                let end_byte = if j < chars.len() { chars[j].0 } else { s.len() };
                raw_parts.push(&s[start_byte..end_byte]);
                while j < chars.len() && chars[j].1.is_whitespace() {
                    j += 1;
                }
                start_byte = if j < chars.len() { chars[j].0 } else { s.len() };
                i = j;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if start_byte < s.len() {
        raw_parts.push(&s[start_byte..]);
    }
    let mut out: Vec<String> = Vec::new();
    for part in raw_parts {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(prev) = out.last_mut() {
            if abbrev_end(prev) {
                prev.push(' ');
                prev.push_str(trimmed);
                continue;
            }
        }
        out.push(trimmed.to_string());
    }
    out
}

fn split_phonemes(ps: &str, max_len: usize) -> Vec<String> {
    if ps.chars().count() <= max_len {
        return vec![ps.to_string()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    for word in ps.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > max_len {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn append_en_s(stem: &str) -> String {
    let last = stem.chars().last().unwrap_or('a');
    if matches!(last, 'p' | 't' | 'k' | 'f' | 'θ') {
        format!("{stem}s")
    } else if matches!(last, 's' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') {
        format!("{stem}ᵻz")
    } else {
        format!("{stem}z")
    }
}

fn append_en_ed(stem: &str) -> String {
    let last = stem.chars().last().unwrap_or('a');
    if matches!(last, 't' | 'd') {
        format!("{stem}ᵻd")
    } else if matches!(last, 'p' | 'k' | 'f' | 's' | 'ʃ' | 'ʧ' | 'θ') {
        format!("{stem}t")
    } else {
        format!("{stem}d")
    }
}

fn en_letter_ipa(c: char) -> &'static str {
    match c {
        'A' => "ˈA",
        'B' => "bˈi",
        'C' => "sˈi",
        'D' => "dˈi",
        'E' => "ˈi",
        'F' => "ˈɛf",
        'G' => "ʤˈi",
        'H' => "ˈAʧ",
        'I' => "ˈI",
        'J' => "ʤˈA",
        'K' => "kˈA",
        'L' => "ˈɛl",
        'M' => "ˈɛm",
        'N' => "ˈɛn",
        'O' => "ˈO",
        'P' => "pˈi",
        'Q' => "kjˈu",
        'R' => "ˈɑɹ",
        'S' => "ˈɛs",
        'T' => "tˈi",
        'U' => "jˈu",
        'V' => "vˈi",
        'W' => "dˈʌbəlju",
        'X' => "ˈɛks",
        'Y' => "wˈI",
        'Z' => "zˈi",
        _ => "",
    }
}

fn en_rule_fallback(word: &str) -> String {
    let chars: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let mut out = String::new();
    let mut i = 0usize;
    let mut stressed = false;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();
        match (c, next) {
            ('t', Some('h')) => { out.push('θ'); i += 2; continue; }
            ('s', Some('h')) => { out.push('ʃ'); i += 2; continue; }
            ('c', Some('h')) => { out.push('ʧ'); i += 2; continue; }
            ('p', Some('h')) => { out.push('f'); i += 2; continue; }
            ('n', Some('g')) => { out.push('ŋ'); i += 2; continue; }
            ('q', Some('u')) => { out.push_str("kw"); i += 2; continue; }
            ('c', Some('k')) => { out.push('k'); i += 2; continue; }
            ('e', Some('e')) | ('e', Some('a')) => {
                if !stressed { out.push('ˈ'); stressed = true; }
                out.push('i'); i += 2; continue;
            }
            ('o', Some('o')) => {
                if !stressed { out.push('ˈ'); stressed = true; }
                out.push('u'); i += 2; continue;
            }
            ('o', Some('u')) | ('o', Some('w')) => {
                if !stressed { out.push('ˈ'); stressed = true; }
                out.push('W'); i += 2; continue;
            }
            ('o', Some('i')) | ('o', Some('y')) => {
                if !stressed { out.push('ˈ'); stressed = true; }
                out.push('Y'); i += 2; continue;
            }
            ('a', Some('i')) | ('a', Some('y')) => {
                if !stressed { out.push('ˈ'); stressed = true; }
                out.push('A'); i += 2; continue;
            }
            _ => {}
        }
        match c {
            'a' => { if !stressed { out.push('ˈ'); stressed = true; } out.push('æ'); }
            'e' => {
                if i + 1 == chars.len() && chars.len() > 2 {
                    // silent trailing e
                } else {
                    if !stressed { out.push('ˈ'); stressed = true; }
                    out.push('ɛ');
                }
            }
            'i' => { if !stressed { out.push('ˈ'); stressed = true; } out.push('ɪ'); }
            'o' => { if !stressed { out.push('ˈ'); stressed = true; } out.push('ɑ'); }
            'u' => { if !stressed { out.push('ˈ'); stressed = true; } out.push('ʌ'); }
            'y' => {
                if i + 1 == chars.len() { out.push('i'); } else { out.push('j'); }
            }
            'c' => {
                if matches!(next, Some('e' | 'i' | 'y')) { out.push('s'); } else { out.push('k'); }
            }
            'g' => {
                if matches!(next, Some('e' | 'i' | 'y')) && next2.is_some() { out.push('ʤ'); } else { out.push('ɡ'); }
            }
            'j' => out.push('ʤ'),
            'r' => out.push('ɹ'),
            'x' => out.push_str("ks"),
            'b' | 'd' | 'f' | 'h' | 'k' | 'l' | 'm' | 'n' | 'p' | 's' | 't' | 'v' | 'w' | 'z' => out.push(c),
            _ => {}
        }
        i += 1;
    }
    out
}

fn is_es_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü')
}

fn is_es_strong_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'o' | 'á' | 'é' | 'ó' | 'í' | 'ú')
}

fn es_base_vowel(c: char) -> char {
    match c {
        'á' => 'a',
        'é' => 'e',
        'í' => 'i',
        'ó' => 'o',
        'ú' | 'ü' => 'u',
        _ => c,
    }
}

fn es_has_accent(c: char) -> bool {
    matches!(c, 'á' | 'é' | 'í' | 'ó' | 'ú')
}

/// Deterministic Spanish orthography -> espeak-style IPA matching `KittenML/kitten-tts-2-{pico,nano}` `vocab.json`.
pub fn es_word_to_ipa(raw: &str) -> String {
    let w = raw.to_lowercase();
    if w.is_empty() {
        return String::new();
    }
    // High-frequency unstressed function words (matching espeak-ng -v es)
    let unstressed_func = matches!(
        w.as_str(),
        "el" | "la" | "los" | "las" | "de" | "del" | "al" | "en" | "a" | "por" | "con"
            | "y" | "e" | "o" | "u" | "se" | "te" | "me" | "lo" | "le" | "les" | "nos"
            | "su" | "sus" | "mi" | "mis" | "tu" | "tus" | "para" | "sin" | "sobre"
    );
    match w.as_str() {
        "y" => return "i".to_string(),
        "hoy" => return "ˈoɪ".to_string(),
        "hay" => return "ˈaɪ".to_string(),
        "muy" => return "mwˈi".to_string(),
        "méxico" => return "mˈɛxiko".to_string(),
        _ => {}
    }

    let chars: Vec<char> = w.chars().collect();
    let n = chars.len();

    // Step 1: Identify vocalic nuclei (syllables) and which nucleus receives primary stress.
    // Each nucleus is `(start_char_idx, end_char_idx, accented)`.
    let mut nuclei: Vec<(usize, usize, bool)> = Vec::new();
    let mut idx = 0usize;
    while idx < n {
        // Silent u in qu+e/i and gu+e/i
        if chars[idx] == 'u'
            && idx > 0
            && matches!(chars[idx - 1], 'q' | 'g')
            && idx + 1 < n
            && matches!(chars[idx + 1], 'e' | 'i' | 'é' | 'í')
        {
            idx += 1;
            continue;
        }
        if is_es_vowel(chars[idx]) {
            let start = idx;
            let mut accented = es_has_accent(chars[idx]);
            idx += 1;
            // Diphthong/triphthong grouping (weak + strong or strong + weak or weak + weak)
            while idx < n && is_es_vowel(chars[idx]) {
                let prev = chars[idx - 1];
                let cur = chars[idx];
                if is_es_strong_vowel(prev) && is_es_strong_vowel(cur) {
                    break; // hiatus (e.g., día -> dˈi-a, poeta -> po-ˈe-ta)
                }
                if es_has_accent(cur) {
                    accented = true;
                }
                idx += 1;
            }
            nuclei.push((start, idx, accented));
        } else {
            idx += 1;
        }
    }

    let stressed_nucleus: Option<usize> = if nuclei.is_empty() || unstressed_func {
        None
    } else if let Some(pos) = nuclei.iter().position(|(_, _, acc)| *acc) {
        Some(pos)
    } else if nuclei.len() == 1 {
        Some(0)
    } else {
        let last_ch = chars[n - 1];
        if is_es_vowel(last_ch) || matches!(last_ch, 'n' | 's') {
            Some(nuclei.len() - 2)
        } else {
            Some(nuclei.len() - 1)
        }
    };

    // Determine exact character index of the stressed vowel within the stressed nucleus
    let stressed_char_idx: Option<usize> = stressed_nucleus.map(|ni| {
        let (s, e, _) = nuclei[ni];
        if let Some(acc_i) = (s..e).find(|&k| es_has_accent(chars[k])) {
            acc_i
        } else if let Some(str_i) = (s..e).find(|&k| is_es_strong_vowel(chars[k])) {
            str_i
        } else {
            e - 1 // weak + weak (e.g., ciudad -> ciu-dˈad, ruido -> rwˈiðo)
        }
    });

    // Step 2: Convert characters to IPA
    let mut out = String::with_capacity(n * 2);
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if stressed_char_idx == Some(i) {
            out.push('ˈ');
        }

        // Digraphs first
        match (c, next) {
            ('c', Some('h')) => { out.push('ʧ'); i += 2; continue; }
            ('l', Some('l')) => { out.push('ʎ'); i += 2; continue; }
            ('r', Some('r')) => { out.push('r'); i += 2; continue; }
            ('q', Some('u')) if matches!(next2, Some('e' | 'i' | 'é' | 'í')) => {
                out.push('k'); i += 2; continue;
            }
            ('g', Some('u')) if matches!(next2, Some('e' | 'i' | 'é' | 'í')) => {
                let hard = prev.is_none() || matches!(prev, Some('n'));
                out.push(if hard { 'ɡ' } else { 'ɣ' });
                i += 2; continue;
            }
            ('g', Some('ü')) => {
                let hard = prev.is_none() || matches!(prev, Some('n'));
                out.push(if hard { 'ɡ' } else { 'ɣ' });
                out.push('w');
                i += 2; continue;
            }
            _ => {}
        }

        match c {
            'a' | 'á' => out.push('a'),
            'e' | 'é' => out.push('e'),
            'o' | 'ó' => out.push('o'),
            'i' | 'í' => {
                let is_glide = !es_has_accent(c)
                    && stressed_char_idx != Some(i)
                    && (next.is_some_and(is_es_vowel) || prev.is_some_and(is_es_strong_vowel));
                if is_glide && next.is_some_and(is_es_vowel) {
                    out.push('j');
                } else {
                    out.push('i');
                }
            }
            'u' | 'ú' | 'ü' => {
                let is_glide = !es_has_accent(c)
                    && stressed_char_idx != Some(i)
                    && next.is_some_and(is_es_vowel);
                if is_glide {
                    out.push('w');
                } else {
                    out.push(es_base_vowel(c));
                }
            }
            'h' => {} // silent
            'ñ' => out.push('ɲ'),
            'j' => out.push('x'),
            'z' => out.push('θ'),
            'c' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'í')) {
                    out.push('θ');
                } else {
                    out.push('k');
                }
            }
            'g' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'í')) {
                    out.push('x');
                } else if prev.is_none() || matches!(prev, Some('n')) {
                    out.push('ɡ');
                } else {
                    out.push('ɣ');
                }
            }
            'b' | 'v' => {
                if prev.is_none() || matches!(prev, Some('m' | 'n')) {
                    out.push('b');
                } else {
                    out.push('β');
                }
            }
            'd' => {
                if prev.is_none() || matches!(prev, Some('n' | 'l')) {
                    out.push('d');
                } else {
                    out.push('ð');
                }
            }
            'r' => {
                if prev.is_none() || matches!(prev, Some('l' | 'n' | 's')) {
                    out.push('r');
                } else {
                    out.push('ɾ');
                }
            }
            'y' => {
                if i + 1 == n {
                    if prev.is_some_and(is_es_vowel) {
                        out.push('ɪ');
                    } else {
                        out.push('i');
                    }
                } else {
                    out.push('ʝ');
                }
            }
            'x' => out.push_str("ks"),
            'w' => out.push('w'),
            'f' | 'k' | 'l' | 'm' | 'n' | 'p' | 's' | 't' => out.push(c),
            _ => {}
        }
        i += 1;
    }
    out
}

// =========================================================================
// Number-to-words helpers (English & Spanish)
// =========================================================================

fn en_digit(d: u32) -> &'static str {
    match d {
        0 => "zero",
        1 => "one",
        2 => "two",
        3 => "three",
        4 => "four",
        5 => "five",
        6 => "six",
        7 => "seven",
        8 => "eight",
        9 => "nine",
        _ => "",
    }
}

fn en_under_100(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        ONES[n as usize].to_string()
    } else if n.is_multiple_of(10) {
        TENS[(n / 10) as usize].to_string()
    } else {
        format!("{} {}", TENS[(n / 10) as usize], ONES[(n % 10) as usize])
    }
}

fn en_under_1000(n: u64) -> String {
    if n < 100 {
        en_under_100(n)
    } else if n.is_multiple_of(100) {
        format!("{} hundred", en_under_100(n / 100))
    } else {
        format!("{} hundred {}", en_under_100(n / 100), en_under_100(n % 100))
    }
}

fn en_int_to_words(n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    let mut parts = Vec::new();
    let mut rem = n;
    for (unit, label) in [(1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")] {
        if rem >= unit {
            parts.push(format!("{} {label}", en_under_1000(rem / unit)));
            rem %= unit;
        }
    }
    if rem > 0 {
        parts.push(en_under_1000(rem));
    }
    parts.join(" ")
}

fn en_year_to_words(y: u64) -> String {
    let hi = y / 100;
    let lo = y % 100;
    if lo == 0 {
        if hi == 20 {
            "two thousand".to_string()
        } else {
            format!("{} hundred", en_under_100(hi))
        }
    } else if hi == 20 && lo < 10 {
        format!("two thousand {}", en_under_100(lo))
    } else if lo < 10 {
        format!("{} oh {}", en_under_100(hi), en_under_100(lo))
    } else {
        format!("{} {}", en_under_100(hi), en_under_100(lo))
    }
}

fn es_under_100(n: u64) -> String {
    const SPECIAL: [&str; 30] = [
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
        "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
        "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
        "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
    ];
    const TENS: [&str; 10] = [
        "", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa",
    ];
    if n < 30 {
        SPECIAL[n as usize].to_string()
    } else if n.is_multiple_of(10) {
        TENS[(n / 10) as usize].to_string()
    } else {
        format!("{} y {}", TENS[(n / 10) as usize], SPECIAL[(n % 10) as usize])
    }
}

fn es_under_1000(n: u64) -> String {
    const HUNDREDS: [&str; 10] = [
        "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
        "seiscientos", "setecientos", "ochocientos", "novecientos",
    ];
    if n == 100 {
        "cien".to_string()
    } else if n < 100 {
        es_under_100(n)
    } else if n.is_multiple_of(100) {
        HUNDREDS[(n / 100) as usize].to_string()
    } else {
        format!("{} {}", HUNDREDS[(n / 100) as usize], es_under_100(n % 100))
    }
}

fn es_int_to_words(n: u64) -> String {
    if n == 0 {
        return "cero".to_string();
    }
    let mut parts = Vec::new();
    let mut rem = n;
    if rem >= 1_000_000 {
        let m = rem / 1_000_000;
        parts.push(if m == 1 {
            "un millón".to_string()
        } else {
            format!("{} millones", es_under_1000(m))
        });
        rem %= 1_000_000;
    }
    if rem >= 1_000 {
        let k = rem / 1_000;
        parts.push(if k == 1 {
            "mil".to_string()
        } else {
            format!("{} mil", es_under_1000(k))
        });
        rem %= 1_000;
    }
    if rem > 0 {
        parts.push(es_under_1000(rem));
    }
    parts.join(" ")
}

fn insert_builtin_tech_lexicon(cmu: &mut HashMap<String, String>) {
    // Modern AI, math, and software terms missing from classic CMUdict, in Misaki US IPA.
    const ENTRIES: &[(&str, &str)] = &[
        ("bengio", "bˈɛnʤiˌO"),
        ("vaswani", "vɑswˈɑni"),
        ("bahdanau", "bˌɑdɑnˈW"),
        ("sutskever", "sˈʌtskəvəɹ"),
        ("narasimhan", "nˌɑɹəsˈɪmhən"),
        ("salimans", "sˈælɪmənz"),
        ("karpathy", "kɑɹpˈɑθi"),
        ("milian", "mˈɪliən"),
        ("softmax", "sˈɔftmˌæks"),
        ("relu", "ɹˈɛlˌu"),
        ("gelu", "ʤˈɛlˌu"),
        ("onnx", "ˈɑnɪks"),
        ("kokoro", "kOkˈɔɹO"),
        ("pytorch", "pˈItɔɹʧ"),
        ("numpy", "nˈʌmpI"),
        ("openai", "ˌOpən ˌA ˈI"),
        ("chatgpt", "ʧˈæt ʤˈi pˈi tˈi"),
        ("pretrained", "pɹˌitɹˈAnd"),
        ("pretraining", "pɹˌitɹˈAnɪŋ"),
        ("backprop", "bˈækpɹˌɑp"),
        ("backpropagation", "bˌækpɹˌɑpəɡˈAʃən"),
        ("layernorm", "lˈAəɹnˌɔɹm"),
        ("tokenizer", "tˈOkənˌIzəɹ"),
        ("tokenizers", "tˈOkənˌIzəɹz"),
        ("tokenization", "tˌOkənəzˈAʃən"),
        ("embedding", "ɪmbˈɛdɪŋ"),
        ("embeddings", "ɪmbˈɛdɪŋz"),
        ("multitask", "mˌʌltitˈæsk"),
        ("unsupervised", "ˌʌnsˈupəɹvˌIzd"),
        ("voicebox", "vˈYs bˌɑks"),
        ("hyperframes", "hˈIpəɹfɹˌAmz"),
        ("math", "mˈæθ"),
    ];
    for &(word, ipa) in ENTRIES {
        cmu.entry(word.to_string()).or_insert_with(|| ipa.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spanish_rules_match_espeak_ipa() {
        assert_eq!(es_word_to_ipa("hola"), "ˈola");
        assert_eq!(es_word_to_ipa("España"), "espˈaɲa");
        assert_eq!(es_word_to_ipa("calle"), "kˈaʎe");
        assert_eq!(es_word_to_ipa("perro"), "pˈero");
        assert_eq!(es_word_to_ipa("cinco"), "θˈinko");
        assert_eq!(es_word_to_ipa("niños"), "nˈiɲos");
        assert_eq!(es_word_to_ipa("guitarra"), "ɡitˈara");
        assert_eq!(es_word_to_ipa("queso"), "kˈeso");
        assert_eq!(es_word_to_ipa("rápido"), "rˈapiðo");
    }

    #[test]
    fn number_normalization_en_and_es() {
        assert_eq!(en_int_to_words(42), "forty two");
        assert_eq!(en_year_to_words(2026), "twenty twenty six");
        assert_eq!(es_int_to_words(2026), "dos mil veintiséis");
    }

    #[test]
    fn tech_lexicon_and_acronyms_pronounce_cleanly() {
        let vocab: HashMap<String, i64> = HashMap::new();
        let g2p = KittenG2P::load(None, &vocab).unwrap();
        assert_eq!(g2p.en_word_to_ipa("Bengio"), "bˈɛnʤiˌO");
        assert_eq!(g2p.en_word_to_ipa("softmax"), "sˈɔftmˌæks");
        assert_eq!(g2p.en_word_to_ipa("GPT"), "ʤˈi pˈi tˈi");
        assert_eq!(g2p.en_word_to_ipa("ReLU"), "ɹˈɛlˌu");
    }
}
