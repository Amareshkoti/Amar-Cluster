//! The Llama / Qwen2 transformer, evaluated layer by layer so that any run of
//! layers can live on a different device.

use crate::{
    gguf::{Gguf, Tensor},
    pool::Pool,
    quant::{axpy, dot, dot_f32, gate, softmax, Rhs},
    tokenizer::Token,
};
use anyhow::{anyhow, bail, ensure, Result};
use std::{ops::Range, sync::Arc};

pub struct Config {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f32,
    /// Rotary pairs are (i, i + d/2) for Qwen2 and (2i, 2i + 1) for Llama.
    split_rope: bool,
    /// Angular frequency of each rotary pair.
    freqs: Vec<f32>,
}

impl Config {
    fn new(g: &Gguf) -> Result<Self> {
        let arch = g.str("general.architecture").unwrap_or("unknown").to_string();
        ensure!(matches!(arch.as_str(), "llama" | "qwen2"), "architecture {arch:?} is not supported (only llama and qwen2)");
        let opt = |k: &str| -> Result<Option<usize>> {
            let key = format!("{arch}.{k}");
            if !g.meta.contains_key(&key) {
                return Ok(None);
            }
            g.int(&key).map(Some).ok_or_else(|| anyhow!("metadata {key} must be a single number"))
        };
        let need = |k: &str| opt(k)?.filter(|&v| v > 0).ok_or_else(|| anyhow!("model metadata lacks {arch}.{k}"));

        let (n_embd, n_head) = (need("embedding_length")?, need("attention.head_count")?);
        let n_kv = opt("attention.head_count_kv")?.unwrap_or(n_head);
        let head_dim = opt("attention.key_length")?.unwrap_or(n_embd / n_head);
        ensure!(n_kv > 0 && n_head % n_kv == 0, "bad attention head counts {n_head}/{n_kv}");
        ensure!(head_dim > 0 && head_dim % 2 == 0, "bad attention head size {head_dim}");
        ensure!(opt("expert_count")?.unwrap_or(0) == 0, "mixture-of-experts models are not supported");
        ensure!(opt("rope.dimension_count")?.unwrap_or(head_dim) == head_dim, "partial rotary embeddings are not supported");
        ensure!(opt("attention.value_length")?.unwrap_or(head_dim) == head_dim, "differing key and value sizes are not supported");

        let scale = match g.str(&format!("{arch}.rope.scaling.type")) {
            None | Some("none") => 1.0,
            Some("linear") => 1.0 / g.float(&format!("{arch}.rope.scaling.factor")).unwrap_or(1.0),
            Some(other) => bail!("rope scaling {other:?} is not supported"),
        };
        let base = g.float(&format!("{arch}.rope.freq_base")).unwrap_or(10000.0);
        let half = head_dim / 2;
        let mut freqs: Vec<f32> = (0..half).map(|i| scale / base.powf(i as f32 / half as f32)).collect();
        // Llama 3.1+ ships per-pair divisors for its longer context.
        if let Some(t) = g.tensor_opt("rope_freqs.weight", half, 1)? {
            freqs.iter_mut().zip(g.floats(&t)).for_each(|(f, d)| *f /= d);
        }
        let emb = g.tensors.get("token_embd.weight").ok_or_else(|| anyhow!("model has no token embeddings"))?;
        Ok(Self {
            name: g.str("general.name").unwrap_or("model").to_string(),
            n_layer: need("block_count")?,
            n_vocab: emb.rows,
            n_ctx_train: need("context_length")?,
            n_ff: need("feed_forward_length")?,
            eps: g.float(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-5),
            split_rope: arch == "qwen2",
            arch,
            n_embd,
            n_head,
            n_kv,
            head_dim,
            freqs,
        })
    }
}

/// A linear map with an optional bias.
struct Linear {
    w: Tensor,
    bias: Option<Vec<f32>>,
}

struct Layer {
    attn_norm: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ffn_norm: Vec<f32>,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    /// Attention cache: one growing [position][head_dim] buffer per key/value head.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

pub struct Model {
    gguf: Arc<Gguf>,
    pub cfg: Config,
    layers: Vec<Option<Layer>>,
    embd: Tensor,
    out_norm: Vec<f32>,
    output: Tensor,
    pool: Pool,
}

/// Lets parallel tasks write disjoint parts of one buffer.
struct Shared(*mut f32, usize);
// SAFETY: every user below writes ranges no other task touches.
unsafe impl Sync for Shared {}
impl Shared {
    fn new(s: &mut [f32]) -> Self {
        Self(s.as_mut_ptr(), s.len())
    }
    /// SAFETY: concurrent callers must use non-overlapping ranges.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, at: usize, len: usize) -> &mut [f32] {
        assert!(at + len <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
}

fn matmul(pool: &mut Pool, g: &Gguf, w: &Tensor, x: &[f32]) -> Vec<f32> {
    let n = x.len() / w.cols;
    let mut out = vec![0.0; n * w.rows];
    let rhs = Rhs::new(w.ty, x, w.cols);
    let data = g.bytes(w);
    let row_bytes = data.len() / w.rows;
    let chunk = w.rows.div_ceil(pool.threads() * 6).max(8);
    let dst = Shared::new(&mut out);
    pool.run(w.rows.div_ceil(chunk), &|c| {
        for r in c * chunk..((c + 1) * chunk).min(w.rows) {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            for t in 0..n {
                // SAFETY: element (t, r) belongs to exactly one chunk.
                unsafe { dst.slice(t * w.rows + r, 1)[0] = dot(w.ty, row, &rhs, t) };
            }
        }
    });
    out
}

impl Linear {
    fn load(g: &Gguf, name: &str, cols: usize, rows: usize) -> Result<Self> {
        let bias = g.tensor_opt(&format!("{name}.bias"), rows, 1)?.map(|t| g.floats(&t));
        Ok(Self { w: g.tensor(&format!("{name}.weight"), cols, rows)?, bias })
    }
    fn apply(&self, pool: &mut Pool, g: &Gguf, x: &[f32]) -> Vec<f32> {
        let mut y = matmul(pool, g, &self.w, x);
        if let Some(b) = &self.bias {
            for row in y.chunks_exact_mut(b.len()) {
                row.iter_mut().zip(b).for_each(|(y, b)| *y += b);
            }
        }
        y
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(w.len()) {
        let mean = row.iter().map(|v| (v * v) as f64).sum::<f64>() / w.len() as f64;
        let s = 1.0 / (mean as f32 + eps).sqrt();
        row.iter_mut().zip(w).for_each(|(v, w)| *v *= s * w);
    }
    y
}

impl Model {
    /// Opens the model but binds no layers yet; see [`Model::own`].
    pub fn new(gguf: Arc<Gguf>, threads: usize) -> Result<Self> {
        let g = &*gguf;
        let cfg = Config::new(g)?;
        let embd = g.tensor("token_embd.weight", cfg.n_embd, cfg.n_vocab)?;
        // Small models reuse the embedding matrix as the output matrix.
        let output = g.tensor_opt("output.weight", cfg.n_embd, cfg.n_vocab)?.unwrap_or_else(|| embd.clone());
        let out_norm = g.floats(&g.tensor("output_norm.weight", cfg.n_embd, 1)?);
        let layers = (0..cfg.n_layer).map(|_| None).collect();
        Ok(Self { layers, embd, out_norm, output, pool: Pool::new(threads), cfg, gguf })
    }

    /// Makes this device responsible for exactly the layers selected by `mine`.
    pub fn own(&mut self, mine: impl Fn(usize) -> bool) -> Result<()> {
        let (g, c) = (&*self.gguf, &self.cfg);
        let (heads, kv) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
        for (il, slot) in self.layers.iter_mut().enumerate() {
            if !mine(il) {
                *slot = None;
                continue;
            }
            let name = |s: &str| format!("blk.{il}.{s}");
            let norm = |s: &str| Ok::<_, anyhow::Error>(g.floats(&g.tensor(&name(s), c.n_embd, 1)?));
            *slot = Some(Layer {
                attn_norm: norm("attn_norm.weight")?,
                q: Linear::load(g, &name("attn_q"), c.n_embd, heads)?,
                k: Linear::load(g, &name("attn_k"), c.n_embd, kv)?,
                v: Linear::load(g, &name("attn_v"), c.n_embd, kv)?,
                o: Linear::load(g, &name("attn_output"), heads, c.n_embd)?,
                ffn_norm: norm("ffn_norm.weight")?,
                gate: g.tensor(&name("ffn_gate.weight"), c.n_embd, c.n_ff)?,
                up: g.tensor(&name("ffn_up.weight"), c.n_embd, c.n_ff)?,
                down: g.tensor(&name("ffn_down.weight"), c.n_ff, c.n_embd)?,
                keys: vec![Vec::new(); c.n_kv],
                values: vec![Vec::new(); c.n_kv],
            });
        }
        Ok(())
    }

    pub fn embed(&self, tokens: &[Token]) -> Result<Vec<f32>> {
        let n = self.cfg.n_embd;
        let data = self.gguf.bytes(&self.embd);
        let rb = data.len() / self.embd.rows;
        let mut out = vec![0.0; tokens.len() * n];
        for (&t, dst) in tokens.iter().zip(out.chunks_exact_mut(n)) {
            let t = t as usize;
            ensure!(t < self.cfg.n_vocab, "token {t} is outside the vocabulary");
            self.embd.ty.dequantize(&data[t * rb..(t + 1) * rb], dst);
        }
        Ok(out)
    }

    /// Runs `layers` over the hidden states `x` of consecutive tokens starting at
    /// `pos`. Anything cached from `pos` onwards is replaced.
    pub fn forward(&mut self, layers: Range<usize>, x: &mut [f32], pos: usize) -> Result<()> {
        ensure!(layers.end <= self.cfg.n_layer, "layers {layers:?} are out of range");
        ensure!(!x.is_empty() && x.len() % self.cfg.n_embd == 0, "hidden state has a bad size");
        for il in layers {
            self.layer(il, x, pos)?;
        }
        Ok(())
    }

    fn layer(&mut self, il: usize, x: &mut [f32], pos: usize) -> Result<()> {
        let (g, c, pool) = (&*self.gguf, &self.cfg, &mut self.pool);
        let l = self.layers[il].as_mut().ok_or_else(|| anyhow!("layer {il} is not assigned to this device"))?;
        let (n, hd) = (x.len() / c.n_embd, c.head_dim);
        ensure!(l.keys[0].len() >= pos * hd, "layer {il} has no cache up to position {pos}");

        let h = rms_norm(x, &l.attn_norm, c.eps);
        let mut q = l.q.apply(pool, g, &h);
        let mut k = l.k.apply(pool, g, &h);
        let v = l.v.apply(pool, g, &h);
        for t in 0..n {
            let turn: Vec<(f32, f32)> = c.freqs.iter().map(|f| ((pos + t) as f32 * f).sin_cos()).collect();
            let rotate = |row: &mut [f32]| {
                for head in row.chunks_exact_mut(hd) {
                    for (i, &(sin, cos)) in turn.iter().enumerate() {
                        let (a, b) = if c.split_rope { (i, i + hd / 2) } else { (2 * i, 2 * i + 1) };
                        (head[a], head[b]) = (head[a] * cos - head[b] * sin, head[a] * sin + head[b] * cos);
                    }
                }
            };
            rotate(&mut q[t * c.n_head * hd..(t + 1) * c.n_head * hd]);
            rotate(&mut k[t * c.n_kv * hd..(t + 1) * c.n_kv * hd]);
        }
        for head in 0..c.n_kv {
            for (cache, new) in [(&mut l.keys[head], &k), (&mut l.values[head], &v)] {
                cache.truncate(pos * hd);
                for row in new.chunks_exact(c.n_kv * hd) {
                    cache.extend_from_slice(&row[head * hd..(head + 1) * hd]);
                }
            }
        }

        let mut att = vec![0.0; n * c.n_head * hd];
        let dst = Shared::new(&mut att);
        let (keys, values) = (&l.keys, &l.values);
        let scale = 1.0 / (hd as f32).sqrt();
        pool.run(n * c.n_head, &|i| {
            let (t, head) = (i / c.n_head, i % c.n_head);
            let group = head / (c.n_head / c.n_kv);
            let query = &q[i * hd..(i + 1) * hd];
            let seen = pos + t + 1; // a token attends to itself and everything before it
            let mut w: Vec<f32> = keys[group].chunks_exact(hd).take(seen).map(|k| dot_f32(query, k) * scale).collect();
            softmax(&mut w);
            // SAFETY: each (token, head) pair owns its own range.
            let out = unsafe { dst.slice(i * hd, hd) };
            for (v, w) in values[group].chunks_exact(hd).zip(w) {
                axpy(out, w, v);
            }
        });
        let att = l.o.apply(pool, g, &att);
        x.iter_mut().zip(&att).for_each(|(x, a)| *x += a);

        let h = rms_norm(x, &l.ffn_norm, c.eps);
        let mut inner = matmul(pool, g, &l.gate, &h);
        gate(&mut inner, &matmul(pool, g, &l.up, &h));
        let down = matmul(pool, g, &l.down, &inner);
        x.iter_mut().zip(&down).for_each(|(x, d)| *x += d);
        Ok(())
    }

    /// Next-token scores for the last token in `x`.
    pub fn logits(&mut self, x: &[f32]) -> Vec<f32> {
        let last = &x[x.len() - self.cfg.n_embd..];
        let h = rms_norm(last, &self.out_norm, self.cfg.eps);
        matmul(&mut self.pool, &self.gguf, &self.output, &h)
    }
}
