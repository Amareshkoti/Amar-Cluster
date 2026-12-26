//! Choosing the next token from the model's scores.

use crate::tokenizer::Token;

#[derive(Debug, Clone)]
pub struct Sampling {
    /// 0 always picks the most likely token.
    pub temperature: f32,
    /// Keep only this many candidates; 0 keeps all.
    pub top_k: usize,
    /// Keep the most likely candidates whose probabilities add up to this.
    pub top_p: f32,
    /// Above 1, discourages tokens seen in the last 64.
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, repeat_penalty: 1.0, seed }
    }
}

pub struct Sampler {
    cfg: Sampling,
    state: u64,
}

impl Sampler {
    pub fn new(cfg: Sampling) -> Self {
        Self { state: cfg.seed, cfg }
    }

    /// Uniform in [0, 1) (SplitMix64).
    fn random(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn pick(&mut self, mut logits: Vec<f32>, history: &[Token]) -> Token {
        let c = self.cfg.clone();
        if c.repeat_penalty != 1.0 {
            let mut recent = history[history.len().saturating_sub(64)..].to_vec();
            recent.sort_unstable();
            recent.dedup();
            for t in recent {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l = if *l > 0.0 { *l / c.repeat_penalty } else { *l * c.repeat_penalty };
                }
            }
        }
        let mut cand: Vec<(Token, f32)> = logits.into_iter().enumerate().map(|(i, l)| (i as Token, l)).collect();
        let better = |a: &(Token, f32), b: &(Token, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if c.temperature <= 0.0 || c.top_k == 1 {
            return cand.into_iter().min_by(better).map_or(0, |x| x.0);
        }
        if c.top_k > 0 && c.top_k < cand.len() {
            cand.select_nth_unstable_by(c.top_k - 1, better);
            cand.truncate(c.top_k);
        }
        cand.sort_unstable_by(better);
        let softmax = |cand: &[(Token, f32)], temp: f32| -> Vec<f32> {
            let e: Vec<f32> = cand.iter().map(|x| ((x.1 - cand[0].1) / temp).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.into_iter().map(|v| v / sum).collect()
        };
        if c.top_p < 1.0 {
            let mut total = 0.0;
            let keep = softmax(&cand, 1.0).iter().position(|p| {
                total += p;
                total >= c.top_p
            });
            cand.truncate(keep.map_or(cand.len(), |k| k + 1));
        }
        let mut r = self.random();
        for (x, p) in cand.iter().zip(softmax(&cand, c.temperature)) {
            r -= p;
            if r < 0.0 {
                return x.0;
            }
        }
        cand[cand.len() - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(temperature: f32, top_k: usize, top_p: f32, repeat_penalty: f32) -> Sampler {
        Sampler::new(Sampling { temperature, top_k, top_p, repeat_penalty, seed: 1 })
    }

    #[test]
    fn greedy_and_penalty() {
        let l = vec![1.0, 3.0, 2.9];
        assert_eq!(sampler(0.0, 0, 1.0, 1.0).pick(l.clone(), &[1]), 1);
        assert_eq!(sampler(0.0, 0, 1.0, 1.2).pick(l, &[1]), 2);
    }

    #[test]
    fn limits_and_distribution() {
        let l = vec![0.0, 1.0, 2.0, 3.0];
        let mut hits = [0; 4];
        let mut s = sampler(1.0, 2, 1.0, 1.0);
        (0..10_000).for_each(|_| hits[s.pick(l.clone(), &[]) as usize] += 1);
        assert_eq!(hits[0] + hits[1], 0);
        // e^3 / (e^3 + e^2) = 0.731
        assert!((7100..7500).contains(&hits[3]), "{hits:?}");
        let mut s = sampler(1.0, 0, 0.5, 1.0);
        assert!((0..1000).all(|_| s.pick(l.clone(), &[]) == 3));
    }
}
