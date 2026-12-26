//! Compares this engine with recorded output of the original C++ engine.
//!
//! Needs real models, so it only runs when told where they are:
//!   AMAR_MODEL=model.gguf AMAR_PROMPT=prompt.txt AMAR_REFERENCE=out.ref cargo test --test reference
//! The reference file has three lines: `prompt <ids>`, `top <id>:<score> ...`, `greedy <ids>`.

use amar_cluster::{engine::Engine, gguf::Gguf, sampler::Sampling, tokenizer::Tokenizer};
use std::{path::Path, sync::Arc};

#[test]
fn matches_the_original_engine() {
    let var = |k| std::env::var(k).ok();
    let (Some(model), Some(prompt), Some(reference)) = (var("AMAR_MODEL"), var("AMAR_PROMPT"), var("AMAR_REFERENCE")) else {
        eprintln!("skipped: AMAR_MODEL, AMAR_PROMPT and AMAR_REFERENCE are not set");
        return;
    };
    let reference = std::fs::read_to_string(reference).unwrap();
    let line = |name: &str| -> Vec<String> {
        let l = reference.lines().find_map(|l| l.strip_prefix(name)).unwrap();
        l.split_whitespace().map(String::from).collect()
    };
    let ids = |name: &str| -> Vec<u32> { line(name).iter().map(|x| x.parse().unwrap()).collect() };

    let g = Arc::new(Gguf::open(Path::new(&model)).unwrap());
    let tok = Arc::new(Tokenizer::new(&g).unwrap());
    let prompt = tok.encode(&std::fs::read_to_string(prompt).unwrap(), true);
    assert_eq!(prompt, ids("prompt"), "tokenization differs");

    let mut e = Engine::new(g, tok, 4, 1024).unwrap();
    let scores = e.scores(&prompt).unwrap();
    let mut worst = 0f32;
    for t in line("top") {
        let (id, want) = t.split_once(':').unwrap();
        let (got, want) = (scores[id.parse::<usize>().unwrap()], want.parse::<f32>().unwrap());
        worst = worst.max((got - want).abs());
    }
    eprintln!("largest score difference among the top ten: {worst:.4}");

    // Continue along the original's own tokens, so one near-tie cannot hide later errors.
    let greedy = ids("greedy");
    let mut seq = prompt.clone();
    let mut differ = Vec::new();
    for (i, &want) in greedy.iter().enumerate() {
        let s = e.scores(&seq).unwrap();
        let best = (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
        if best as u32 != want {
            differ.push((i, s[best] - s[want as usize]));
        }
        seq.push(want);
    }
    eprintln!("greedy choices that differ (step, score gap): {differ:?} of {}", greedy.len());
    // Both engines round activations to 8 bits. Measured against exact arithmetic on a
    // 1.5B model, the original is off by up to 0.46 and this engine by up to 0.35, so
    // they may legitimately disagree by the sum of the two.
    assert!(worst < 0.85, "scores differ by {worst}");
    assert!(differ.iter().all(|d| d.1 < 0.85), "choices differ by more than rounding: {differ:?}");
    assert!(differ.len() * 10 <= greedy.len(), "too many different choices: {differ:?}");

    // Reusing the cache must give the same text as starting from scratch.
    let greedy_text = |e: &mut Engine| {
        let mut s = String::new();
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        e.generate(&prompt, 8, greedy, &[], &mut |t| {
            s.push_str(t);
            true
        })
        .unwrap();
        s
    };
    let warm = greedy_text(&mut e);
    e.scores(&[1, 2, 3]).unwrap(); // replaces the cache
    assert_eq!(warm, greedy_text(&mut e));
}
