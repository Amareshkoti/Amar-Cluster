//! Prompt evaluation and text generation, on one device or across a ring.

use crate::{
    gguf::Gguf,
    model::Model,
    ring::{Head, MAX_BATCH},
    sampler::{Sampler, Sampling},
    tokenizer::{Token, Tokenizer},
};
use anyhow::{ensure, Result};
use std::sync::Arc;

pub struct Engine {
    gguf: Arc<Gguf>,
    model: Model,
    pub tok: Arc<Tokenizer>,
    pub n_ctx: usize,
    ring: Option<Head>,
    /// Tokens whose attention state every device currently holds.
    cached: Vec<Token>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Finish {
    /// The model ended its reply or a stop text appeared.
    Stop,
    /// The token limit or the context size was reached.
    Length,
    /// The receiver went away.
    Cancelled,
}

pub struct Outcome {
    pub tokens: usize,
    pub finish: Finish,
}

impl Engine {
    pub fn new(gguf: Arc<Gguf>, tok: Arc<Tokenizer>, threads: usize, n_ctx: usize) -> Result<Self> {
        let mut model = Model::new(gguf.clone(), threads)?;
        ensure!(tok.len() == model.cfg.n_vocab, "vocabulary and embedding sizes differ");
        ensure!((1..=model.cfg.n_ctx_train).contains(&n_ctx), "context must be 1 to {} tokens for this model", model.cfg.n_ctx_train);
        model.own(|_| true)?;
        Ok(Self { gguf, model, tok, n_ctx, ring: None, cached: Vec::new() })
    }

    pub fn n_layer(&self) -> usize {
        self.model.cfg.n_layer
    }

    /// Hands part of the layers to other devices.
    pub fn join(&mut self, mut head: Head) -> Result<()> {
        self.model.own(|il| head.plan.owns(0, il))?;
        head.connect(&self.gguf, self.n_ctx)?;
        self.ring = Some(head);
        self.cached.clear();
        Ok(())
    }

    /// Evaluates `seq`, reusing what is already cached, and returns the scores of
    /// the token that follows it.
    pub fn scores(&mut self, seq: &[Token]) -> Result<Vec<f32>> {
        ensure!(!seq.is_empty(), "nothing to evaluate");
        ensure!(seq.len() <= self.n_ctx, "{} tokens do not fit the context of {}", seq.len(), self.n_ctx);
        let was_connected = self.ring.as_ref().is_some_and(Head::connected);
        match self.try_scores(seq) {
            // An established ring broke, e.g. a worker was restarted: rebuild it once.
            Err(e) if was_connected => {
                eprintln!("ring failed ({e:#}); reconnecting");
                self.try_scores(seq)
            }
            r => r,
        }
    }

    fn try_scores(&mut self, seq: &[Token]) -> Result<Vec<f32>> {
        // Taken out so that a failure half-way leaves the cache marked empty.
        let mut cached = std::mem::take(&mut self.cached);
        if let Some(ring) = &mut self.ring {
            if !ring.connected() {
                ring.connect(&self.gguf, self.n_ctx)?;
                cached.clear();
            }
        }
        // The last token is always evaluated again: its scores are needed.
        let same = cached.iter().zip(&seq[..seq.len() - 1]).take_while(|(a, b)| a == b).count();
        let mut last = Vec::new();
        let mut pos = same;
        for part in seq[same..].chunks(MAX_BATCH) {
            let mut x = self.model.embed(part)?;
            last = match &mut self.ring {
                Some(ring) => ring.forward(&mut self.model, x, pos)?,
                None => {
                    self.model.forward(0..self.model.cfg.n_layer, &mut x, pos)?;
                    x
                }
            };
            pos += part.len();
        }
        self.cached = seq.to_vec();
        Ok(self.model.logits(&last))
    }

    /// Generates text after `prompt`. `emit` receives pieces as they are ready and
    /// returns false to cancel.
    pub fn generate(
        &mut self,
        prompt: &[Token],
        max_tokens: usize,
        sampling: Sampling,
        stop: &[String],
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Outcome> {
        ensure!(prompt.len() < self.n_ctx, "the prompt has {} tokens, but the context holds {}", prompt.len(), self.n_ctx);
        let mut sampler = Sampler::new(sampling);
        let mut text = TextStream::new(stop);
        let mut seq = prompt.to_vec();
        let mut finish = Finish::Length;
        while seq.len() - prompt.len() < max_tokens && seq.len() < self.n_ctx {
            let t = sampler.pick(self.scores(&seq)?, &seq);
            if self.tok.is_stop(t) {
                finish = Finish::Stop;
                break;
            }
            seq.push(t);
            let (ready, stopped) = text.push(&self.tok.decode(t));
            if !ready.is_empty() && !emit(&ready) {
                finish = Finish::Cancelled;
                break;
            }
            if stopped {
                return Ok(Outcome { tokens: seq.len() - prompt.len(), finish: Finish::Stop });
            }
        }
        let rest = text.finish();
        if finish != Finish::Cancelled && !rest.is_empty() && !emit(&rest) {
            finish = Finish::Cancelled;
        }
        Ok(Outcome { tokens: seq.len() - prompt.len(), finish })
    }
}

/// Holds back incomplete characters and text that might become a stop string.
struct TextStream {
    stop: Vec<String>,
    bytes: Vec<u8>,
    held: String,
}

impl TextStream {
    fn new(stop: &[String]) -> Self {
        Self { stop: stop.iter().filter(|s| !s.is_empty()).cloned().collect(), bytes: Vec::new(), held: String::new() }
    }

    /// Returns text that is safe to show and whether a stop string was reached.
    fn push(&mut self, new: &[u8]) -> (String, bool) {
        self.bytes.extend(new);
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    self.held.push_str(s);
                    self.bytes.clear();
                }
                Err(e) => {
                    let ok = e.valid_up_to();
                    self.held.push_str(std::str::from_utf8(&self.bytes[..ok]).unwrap());
                    let bad = e.error_len();
                    self.bytes.drain(..ok + bad.unwrap_or(0));
                    if bad.is_some() {
                        self.held.push('\u{fffd}');
                        continue;
                    }
                }
            }
            break;
        }
        if let Some(at) = self.stop.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let starts_stop = |tail: &str| self.stop.iter().any(|s| s.starts_with(tail));
        let keep = self.held.char_indices().map(|(i, _)| i).find(|&i| starts_stop(&self.held[i..]));
        let rest = self.held.split_off(keep.unwrap_or(self.held.len()));
        (std::mem::replace(&mut self.held, rest), false)
    }

    fn finish(&mut self) -> String {
        let mut s = std::mem::take(&mut self.held);
        s.push_str(&String::from_utf8_lossy(&std::mem::take(&mut self.bytes)));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_waits_for_whole_characters() {
        let mut s = TextStream::new(&[]);
        let e = "é".as_bytes();
        assert_eq!(s.push(&e[..1]), ("".into(), false));
        assert_eq!(s.push(&e[1..]), ("é".into(), false));
        assert_eq!(s.push(&[0xff, b'a']), ("\u{fffd}a".into(), false));
        s.push(&e[..1]);
        assert_eq!(s.finish(), "\u{fffd}");
    }

    #[test]
    fn stream_stops_across_pieces() {
        let mut s = TextStream::new(&["END".into()]);
        assert_eq!(s.push(b"abcE"), ("abc".into(), false));
        assert_eq!(s.push(b"Nx"), ("ENx".into(), false));
        assert_eq!(s.push(b"yEN"), ("y".into(), false));
        assert_eq!(s.push(b"D tail"), ("".into(), true));
    }
}
