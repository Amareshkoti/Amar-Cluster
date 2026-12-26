//! Writes a tiny Qwen2-style model with random weights, so that the whole
//! program can be tested without downloading anything.

use std::path::PathBuf;

pub const LAYERS: usize = 5;

struct W(Vec<u8>);
impl W {
    fn s(&mut self, s: &str) {
        self.0.extend((s.len() as u64).to_le_bytes());
        self.0.extend(s.as_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend(v.to_le_bytes());
    }
    fn key_u32(&mut self, k: &str, v: u32) {
        self.s(k);
        self.u32(4);
        self.u32(v);
    }
    fn key_str(&mut self, k: &str, v: &str) {
        self.s(k);
        self.u32(8);
        self.s(v);
    }
}

pub fn model_bytes(seed: u64) -> Vec<u8> {
    let (embd, ff, heads, kv) = (32usize, 64usize, 4usize, 2usize);
    let mut tokens: Vec<String> = (0..256u32)
        .scan(256, |extra, b| {
            let printable = matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
            let c = if printable { b } else { *extra += 1; *extra - 1 };
            Some(char::from_u32(c).unwrap().to_string())
        })
        .collect();
    tokens.extend(["<|im_start|>", "<|im_end|>"].map(String::from));

    let mut tensors: Vec<(String, usize, usize)> = vec![
        ("token_embd.weight".into(), embd, tokens.len()),
        ("output_norm.weight".into(), embd, 1),
    ];
    for l in 0..LAYERS {
        let kv_dim = embd / heads * kv;
        for (n, c, r) in [
            ("attn_norm.weight", embd, 1), ("ffn_norm.weight", embd, 1),
            ("attn_q.weight", embd, embd), ("attn_k.weight", embd, kv_dim), ("attn_v.weight", embd, kv_dim),
            ("attn_q.bias", embd, 1), ("attn_output.weight", embd, embd),
            ("ffn_gate.weight", embd, ff), ("ffn_up.weight", embd, ff), ("ffn_down.weight", ff, embd),
        ] {
            tensors.push((format!("blk.{l}.{n}"), c, r));
        }
    }

    let mut w = W(b"GGUF".to_vec());
    w.u32(3);
    w.u64(tensors.len() as u64);
    w.u64(14);
    w.key_str("general.architecture", "qwen2");
    w.key_str("general.name", "tiny");
    for (k, v) in [
        ("block_count", LAYERS), ("context_length", 256), ("embedding_length", embd),
        ("feed_forward_length", ff), ("attention.head_count", heads), ("attention.head_count_kv", kv),
    ] {
        w.key_u32(&format!("qwen2.{k}"), v as u32);
    }
    w.key_str("tokenizer.ggml.model", "gpt2");
    w.key_str("tokenizer.ggml.pre", "qwen2");
    w.s("tokenizer.ggml.tokens");
    w.u32(9);
    w.u32(8);
    w.u64(tokens.len() as u64);
    tokens.iter().for_each(|t| w.s(t));
    w.s("tokenizer.ggml.token_type");
    w.u32(9);
    w.u32(5);
    w.u64(tokens.len() as u64);
    (0..tokens.len()).for_each(|i| w.u32(if i < 256 { 1 } else { 3 }));
    w.s("tokenizer.ggml.merges");
    w.u32(9);
    w.u32(8);
    w.u64(1);
    w.s("a b");
    w.key_u32("tokenizer.ggml.eos_token_id", 257);

    let mut off = 0u64;
    for (name, c, r) in &tensors {
        w.s(name);
        w.u32(2);
        w.u64(*c as u64);
        w.u64(*r as u64);
        w.u32(0);
        w.u64(off);
        off += (c * r * 4).next_multiple_of(32) as u64;
    }
    w.0.resize(w.0.len().next_multiple_of(32), 0);
    let mut x = seed | 1;
    for (name, c, r) in &tensors {
        for _ in 0..c * r {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.6;
            w.0.extend((if name.contains("norm") { 1.0 + v } else { v }).to_le_bytes());
        }
        w.0.resize(w.0.len().next_multiple_of(32), 0);
    }
    w.0
}

pub fn model(name: &str, seed: u64) -> PathBuf {
    let p = std::env::temp_dir().join(format!("amar-test-{}-{name}.gguf", std::process::id()));
    std::fs::write(&p, model_bytes(seed)).unwrap();
    p
}
