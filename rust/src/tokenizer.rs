//! Text <-> token ids for the two vocabulary kinds Llama and Qwen models use:
//! byte-level BPE ("gpt2") and SentencePiece ("llama").

use crate::{
    gguf::{Gguf, Value},
    unicode::{is_letter, is_number},
};
use anyhow::{anyhow, bail, ensure, Result};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

pub type Token = u32;

enum Kind {
    Bpe {
        /// (left, right) -> (merge priority, merged token)
        merges: HashMap<(Token, Token), (u32, Token)>,
        /// How many digits may share a token: 1 for Qwen, 3 for Llama 3.
        max_digits: usize,
        /// Look whole words up before merging (Llama 3).
        whole_words: bool,
        byte_to_char: [char; 256],
        char_to_byte: HashMap<char, u8>,
    },
    Spm { scores: Vec<f32>, space_prefix: bool },
}

pub struct Tokenizer {
    kind: Kind,
    text: Vec<String>,
    ids: HashMap<String, Token>,
    types: Vec<i64>,
    /// Special tokens, longest first: (id, may appear in untrusted text)
    special: Vec<(Token, bool)>,
    stops: Vec<Token>,
    pub bos: Option<Token>,
    pub add_bos: bool,
    pub eos: Option<Token>,
}

const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;
const BYTE: i64 = 6;

/// GPT-2's reversible mapping from bytes to printable characters.
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut extra = 256;
    for b in 0..256u32 {
        out[b as usize] = if matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        };
    }
    out
}

/// Splits text the way the Llama 3 / Qwen 2 pre-tokenizer regex does:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,k}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_words(text: &str, max_digits: usize) -> Vec<&str> {
    let c: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| c.get(i).map(|x| x.1);
    let run = |mut i: usize, f: &dyn Fn(char) -> bool| {
        while at(i).is_some_and(f) {
            i += 1;
        }
        i
    };
    let newline = |c: char| c == '\r' || c == '\n';
    let symbol = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i].1;
        let lower = |k: usize| at(i + k).map(|c| c.to_ascii_lowercase());
        let contraction = match (ch, lower(1), lower(2)) {
            ('\'', Some('s' | 't' | 'm' | 'd'), _) => 2,
            ('\'', Some('r' | 'v'), Some('e')) | ('\'', Some('l'), Some('l')) => 3,
            _ => 0,
        };
        let end = if contraction > 0 {
            i + contraction
        } else if is_letter(ch) {
            run(i, &is_letter)
        } else if !newline(ch) && !is_number(ch) && at(i + 1).is_some_and(is_letter) {
            run(i + 1, &is_letter)
        } else if is_number(ch) {
            run(i, &is_number).min(i + max_digits)
        } else if symbol(ch) || (ch == ' ' && at(i + 1).is_some_and(symbol)) {
            run(run(i + 1, &symbol), &newline)
        } else {
            let ws = run(i, &|c| c.is_whitespace());
            match (i..ws).rev().find(|&j| newline(c[j].1)) {
                Some(last) => last + 1,
                // Leave one space to lead the next word, unless it is the only one.
                None if ws < c.len() && ws - i > 1 => ws - 1,
                None => ws,
            }
        };
        let stop = c.get(end).map_or(text.len(), |x| x.0);
        out.push(&text[c[i].0..stop]);
        i = end;
    }
    out
}

/// Repeatedly joins the best adjacent pair. `pair(a, b)` gives the join's
/// priority (lower first) and result; ties go to the leftmost pair.
fn merge<P: Ord + Copy, S: Copy + PartialEq>(syms: Vec<S>, pair: impl Fn(S, S) -> Option<(P, S)>) -> Vec<S> {
    let n = syms.len();
    let mut s: Vec<Option<S>> = syms.into_iter().map(Some).collect();
    let mut next: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<_>, s: &[Option<S>], l: usize, r: usize| {
        if let (Some(Some(a)), Some(Some(b))) = (s.get(l), s.get(r)) {
            if let Some((p, _)) = pair(*a, *b) {
                heap.push(Reverse((p, l, r)));
            }
        }
    };
    for i in 1..n {
        push(&mut heap, &s, i - 1, i);
    }
    while let Some(Reverse((p, l, r))) = heap.pop() {
        let (Some(a), Some(b)) = (s[l], s[r]) else { continue };
        // Stale entry: one side has grown or been re-linked since it was queued.
        let Some((q, joined)) = pair(a, b).filter(|_| next[l] == r) else { continue };
        if q != p {
            continue;
        }
        s[l] = Some(joined);
        s[r] = None;
        next[l] = next[r];
        if next[l] < n {
            prev[next[l]] = l;
        }
        push(&mut heap, &s, prev[l], l);
        push(&mut heap, &s, l, next[l]);
    }
    s.into_iter().flatten().collect()
}

/// f32 score ordered so that higher scores come first.
#[derive(Clone, Copy, PartialEq)]
struct Score(f32);
impl Eq for Score {}
impl Ord for Score {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0)
    }
}
impl PartialOrd for Score {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Result<Self> {
        let Some(Value::Strs(text)) = g.meta.get("tokenizer.ggml.tokens") else { bail!("model has no vocabulary") };
        let text = text.clone();
        ensure!(!text.is_empty(), "model has an empty vocabulary");
        let ids: HashMap<String, Token> = text.iter().enumerate().map(|(i, t)| (t.clone(), i as Token)).collect();
        let types = match g.meta.get("tokenizer.ggml.token_type") {
            Some(Value::Ints(t)) if t.len() == text.len() => t.clone(),
            _ => vec![1; text.len()],
        };
        let model = g.str("tokenizer.ggml.model").unwrap_or("");
        let pre = g.str("tokenizer.ggml.pre").unwrap_or("default");
        let mut add_bos = false;
        let kind = match model {
            "gpt2" => {
                let (max_digits, whole_words) = match pre {
                    "qwen2" | "deepseek-r1-qwen" => (1, false),
                    "llama3" | "llama-v3" | "llama-bpe" => {
                        add_bos = true;
                        (3, true)
                    }
                    _ => bail!("pre-tokenizer {pre:?} is not supported (only Llama 3 and Qwen 2 kinds are)"),
                };
                let Some(Value::Strs(list)) = g.meta.get("tokenizer.ggml.merges") else { bail!("model has no BPE merges") };
                let mut merges = HashMap::with_capacity(list.len());
                for (rank, m) in list.iter().enumerate() {
                    let (a, b) = m.split_once(' ').ok_or_else(|| anyhow!("bad BPE merge {m:?}"))?;
                    if let (Some(&l), Some(&r), Some(&j)) = (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}"))) {
                        merges.entry((l, r)).or_insert((rank as u32, j));
                    }
                }
                let byte_to_char = byte_chars();
                let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
                Kind::Bpe { merges, max_digits, whole_words, byte_to_char, char_to_byte }
            }
            "llama" => {
                add_bos = true;
                let Some(Value::Floats(scores)) = g.meta.get("tokenizer.ggml.scores") else { bail!("model has no token scores") };
                ensure!(scores.len() == text.len(), "token scores do not match the vocabulary");
                Kind::Spm { scores: scores.clone(), space_prefix: g.bool("tokenizer.ggml.add_space_prefix").unwrap_or(true) }
            }
            _ => bail!("tokenizer {model:?} is not supported"),
        };
        let id_of = |key: &str| g.int(key).filter(|&i| i < text.len()).map(|i| i as Token);
        let eos = id_of("tokenizer.ggml.eos_token_id");
        let bos = id_of("tokenizer.ggml.bos_token_id");
        let mut stops: Vec<Token> = eos.into_iter().chain(id_of("tokenizer.ggml.eot_token_id")).collect();
        for t in ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "<|eom_id|>"] {
            stops.extend(ids.get(t));
        }
        let mut special: Vec<(Token, bool)> = (0..text.len())
            .filter(|&i| matches!(types[i], UNKNOWN | CONTROL | USER_DEFINED) && !text[i].is_empty())
            .map(|i| (i as Token, types[i] == USER_DEFINED))
            .collect();
        special.sort_by_key(|&(i, _)| Reverse(text[i as usize].len()));
        let add_bos = g.bool("tokenizer.ggml.add_bos_token").unwrap_or(add_bos) && bos.is_some();
        Ok(Self { kind, ids, types, special, stops, bos, add_bos, eos, text })
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn id(&self, text: &str) -> Option<Token> {
        self.ids.get(text).copied()
    }

    /// True for tokens that end a reply.
    pub fn is_stop(&self, t: Token) -> bool {
        self.stops.contains(&t)
    }

    /// `parse_special` turns text such as `<|im_end|>` into control tokens; keep
    /// it off for anything a user typed.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<Token> {
        let mut out = Vec::new();
        self.encode_pieces([(text, parse_special)], &mut out);
        out
    }

    /// Encodes consecutive (text, parse_special) pieces of one prompt.
    pub fn encode_pieces<'a>(&self, pieces: impl IntoIterator<Item = (&'a str, bool)>, out: &mut Vec<Token>) {
        let mut after_special = true;
        for (text, parse) in pieces {
            self.encode_piece(text, parse, &mut after_special, out);
        }
    }

    fn encode_piece(&self, text: &str, parse_special: bool, after_special: &mut bool, out: &mut Vec<Token>) {
        enum Part<'a> {
            Text(&'a str),
            Id(Token),
        }
        let mut parts = vec![Part::Text(text)];
        for &(id, always) in &self.special {
            let pat = self.text[id as usize].as_str();
            if !(parse_special || always) || !text.contains(pat) {
                continue;
            }
            let mut next = Vec::new();
            for p in parts {
                let Part::Text(t) = p else {
                    next.push(p);
                    continue;
                };
                for (i, piece) in t.split(pat).enumerate() {
                    if i > 0 {
                        next.push(Part::Id(id));
                    }
                    if !piece.is_empty() {
                        next.push(Part::Text(piece));
                    }
                }
            }
            parts = next;
        }
        for p in parts {
            match p {
                Part::Text("") => continue,
                Part::Id(id) => out.push(id),
                Part::Text(t) => self.encode_plain(t, *after_special, out),
            }
            *after_special = matches!(p, Part::Id(_));
        }
    }

    fn encode_plain(&self, text: &str, after_special: bool, out: &mut Vec<Token>) {
        match &self.kind {
            Kind::Bpe { merges, max_digits, whole_words, byte_to_char, .. } => {
                for word in split_words(text, *max_digits) {
                    let mapped: String = word.bytes().map(|b| byte_to_char[b as usize]).collect();
                    if let (true, Some(&id)) = (*whole_words, self.ids.get(&mapped)) {
                        out.push(id);
                        continue;
                    }
                    let mut buf = [0; 4];
                    let syms = mapped.chars().filter_map(|c| self.id(c.encode_utf8(&mut buf))).collect();
                    out.extend(merge(syms, |a, b| merges.get(&(a, b)).copied()));
                }
            }
            Kind::Spm { scores, space_prefix } => {
                let prefix = if *space_prefix && after_special { "\u{2581}" } else { "" };
                let s = format!("{prefix}{}", text.replace(' ', "\u{2581}"));
                // Symbols are byte ranges of `s`; a join is allowed when the text is a token.
                let syms = s.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
                let joined = merge(syms, |a: (usize, usize), b: (usize, usize)| {
                    let id = self.id(&s[a.0..b.1])?;
                    Some((Score(scores[id as usize]), (a.0, b.1)))
                });
                for (a, b) in joined {
                    match self.id(&s[a..b]) {
                        Some(id) => out.push(id),
                        None => out.extend(s[a..b].bytes().filter_map(|x| self.id(&format!("<0x{x:02X}>")))),
                    }
                }
            }
        }
    }

    /// Raw bytes of a token; may be part of a UTF-8 character. Control tokens are empty.
    pub fn decode(&self, t: Token) -> Vec<u8> {
        let i = t as usize;
        let Some(text) = self.text.get(i) else { return Vec::new() };
        match (self.types[i], &self.kind) {
            (UNKNOWN | CONTROL, _) => Vec::new(),
            (USER_DEFINED, _) => text.clone().into_bytes(),
            (_, Kind::Bpe { char_to_byte, .. }) => text.chars().filter_map(|c| char_to_byte.get(&c).copied()).collect(),
            (BYTE, Kind::Spm { .. }) => {
                let hex = text.trim_start_matches("<0x").trim_end_matches('>');
                u8::from_str_radix(hex, 16).into_iter().collect()
            }
            (_, Kind::Spm { .. }) => text.replace('\u{2581}', " ").into_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The engine's own vectors: 46 awkward strings per vocabulary with expected ids.
    fn check(name: &str) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
        let file = dir.join(format!("ggml-vocab-{name}.gguf"));
        let tok = Tokenizer::new(&Gguf::open(&file).unwrap()).unwrap();
        let read = |ext: &str| std::fs::read_to_string(dir.join(format!("ggml-vocab-{name}.gguf.{ext}"))).unwrap().replace("\r\n", "\n");
        let (inp, out) = (read("inp"), read("out"));
        let inputs: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
        let outputs: Vec<Vec<Token>> =
            out.lines().map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect()).collect();
        assert!(outputs.len() >= 40);
        for (i, want) in outputs.iter().enumerate() {
            let got = tok.encode(inputs[i], false);
            assert_eq!(&got, want, "{name} case {i}: {:?}", inputs[i]);
            let back: Vec<u8> = got.iter().flat_map(|&t| tok.decode(t)).collect();
            let back = String::from_utf8(back).unwrap();
            let lead = matches!(tok.kind, Kind::Spm { .. }) as usize;
            assert_eq!(&back[lead.min(back.len())..], inputs[i], "{name} case {i} round trip");
        }
    }

    #[test]
    fn qwen2_vectors() {
        check("qwen2");
    }
    #[test]
    fn llama3_vectors() {
        check("llama-bpe");
    }
    #[test]
    fn llama2_vectors() {
        check("llama-spm");
    }

    #[test]
    fn control_tokens_need_permission() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/ggml-vocab-llama-bpe.gguf");
        let tok = Tokenizer::new(&Gguf::open(&dir).unwrap()).unwrap();
        let id = tok.id("<|eot_id|>").unwrap();
        assert_eq!(tok.encode("hi<|eot_id|>", true).last(), Some(&id));
        assert!(!tok.encode("hi<|eot_id|>", false).contains(&id));
        assert!(tok.is_stop(id));
    }
}
