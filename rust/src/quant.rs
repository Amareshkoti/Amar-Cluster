//! GGML tensor encodings: dequantization and quantized dot products.
//!
//! The kernels are plain Rust compiled twice: once for the baseline CPU and once
//! with AVX2, FMA and F16C enabled, chosen at run time. Only loops the compiler cannot
//! vectorise by itself use intrinsics.

use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum Type {
    F32,
    F16,
    BF16,
    Q4_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

const QK: usize = 256;

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let (exp, man) = ((h >> 10) & 0x1f, (h & 0x3ff) as u32);
    match exp {
        0 => {
            let v = man as f32 * (1.0 / 16_777_216.0);
            f32::from_bits(v.to_bits() | sign)
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp as u32 + 112) << 23) | (man << 13)),
    }
}

#[inline(always)]
fn half(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// 6-bit (scales, mins) of a Q4_K / Q5_K super-block.
#[inline(always)]
fn scales_mins(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut s, mut m) = ([0; 8], [0; 8]);
    for i in 0..4 {
        s[i] = b[i] & 63;
        m[i] = b[4 + i] & 63;
        s[4 + i] = (b[8 + i] & 15) | ((b[i] >> 6) << 4);
        m[4 + i] = (b[8 + i] >> 4) | ((b[4 + i] >> 6) << 4);
    }
    (s, m)
}

#[inline(always)]
fn unpack_q4k(qs: &[u8], q: &mut [u8; QK]) {
    for (src, dst) in qs.chunks_exact(32).zip(q.chunks_exact_mut(64)) {
        let (lo, hi) = dst.split_at_mut(32);
        for i in 0..32 {
            lo[i] = src[i] & 15;
            hi[i] = src[i] >> 4;
        }
    }
}

#[inline(always)]
fn unpack_q5k(qh: &[u8], qs: &[u8], q: &mut [u8; QK]) {
    for (g, (src, dst)) in qs.chunks_exact(32).zip(q.chunks_exact_mut(64)).enumerate() {
        let (lo, hi) = dst.split_at_mut(32);
        for i in 0..32 {
            lo[i] = (src[i] & 15) | (((qh[i] >> (2 * g)) & 1) << 4);
            hi[i] = (src[i] >> 4) | (((qh[i] >> (2 * g + 1)) & 1) << 4);
        }
    }
}

/// Unsigned 6-bit values; the real value is `q - 32`.
#[inline(always)]
fn unpack_q6k(b: &[u8], q: &mut [u8; QK]) {
    for half in 0..2 {
        let ql = &b[half * 64..half * 64 + 64];
        let qh = &b[128 + half * 32..128 + half * 32 + 32];
        let dst = &mut q[half * 128..half * 128 + 128];
        for i in 0..32 {
            dst[i] = (ql[i] & 15) | ((qh[i] & 3) << 4);
            dst[i + 32] = (ql[i + 32] & 15) | (((qh[i] >> 2) & 3) << 4);
            dst[i + 64] = (ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
            dst[i + 96] = (ql[i + 32] >> 4) | ((qh[i] >> 6) << 4);
        }
    }
}

#[inline(always)]
fn unpack_q4_0(qs: &[u8], q: &mut [i8; 32]) {
    for i in 0..16 {
        q[i] = (qs[i] & 15) as i8 - 8;
        q[i + 16] = (qs[i] >> 4) as i8 - 8;
    }
}

impl Type {
    pub fn from_gguf(t: u32) -> Result<Self> {
        Ok(match t {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            30 => Self::BF16,
            _ => bail!("tensor type {t} is not supported (use F16, Q8_0, Q4_0, Q4_K, Q5_K or Q6_K)"),
        })
    }

    /// (elements, bytes) per block.
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4_K => (QK, 144),
            Self::Q5_K => (QK, 176),
            Self::Q6_K => (QK, 210),
        }
    }

    pub fn row_bytes(self, cols: u64) -> Option<u64> {
        let (n, b) = self.block();
        (cols > 0 && cols % n as u64 == 0).then(|| (cols / n as u64).checked_mul(b as u64))?
    }

    pub fn dequantize(self, row: &[u8], out: &mut [f32]) {
        let (bn, bb) = self.block();
        for (b, o) in row.chunks_exact(bb).zip(out.chunks_exact_mut(bn)) {
            match self {
                Self::F32 => o[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                Self::F16 => o[0] = half(b),
                Self::BF16 => o[0] = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
                Self::Q4_0 => {
                    let mut q = [0; 32];
                    unpack_q4_0(&b[2..], &mut q);
                    let d = half(b);
                    o.iter_mut().zip(q).for_each(|(o, q)| *o = q as f32 * d);
                }
                Self::Q8_0 => {
                    let d = half(b);
                    o.iter_mut().zip(&b[2..]).for_each(|(o, &q)| *o = q as i8 as f32 * d);
                }
                Self::Q4_K | Self::Q5_K => {
                    let (d, dmin) = (half(b), half(&b[2..]));
                    let (s, m) = scales_mins(&b[4..16]);
                    let mut q = [0; QK];
                    if self == Self::Q4_K {
                        unpack_q4k(&b[16..], &mut q);
                    } else {
                        unpack_q5k(&b[16..48], &b[48..], &mut q);
                    }
                    for i in 0..QK {
                        o[i] = d * s[i / 32] as f32 * q[i] as f32 - dmin * m[i / 32] as f32;
                    }
                }
                Self::Q6_K => {
                    let d = half(&b[208..]);
                    let mut q = [0; QK];
                    unpack_q6k(b, &mut q);
                    for i in 0..QK {
                        o[i] = d * (b[192 + i / 16] as i8) as f32 * (q[i] as i32 - 32) as f32;
                    }
                }
            }
        }
    }
}

/// Right-hand sides of a matrix product, encoded to suit the weight type.
pub enum Rhs<'a> {
    Float { x: &'a [f32], cols: usize },
    /// 8-bit blocks of 32 with one scale each.
    Q8 { d: Vec<f32>, q: Vec<i8>, cols: usize },
    /// 8-bit blocks of 256 with sums of every 16 values.
    Q8K { d: Vec<f32>, q: Vec<i8>, sums: Vec<i16>, cols: usize },
}

/// Compiles a plain loop twice, for the baseline CPU and for AVX2, and picks one at run time.
macro_rules! dispatch {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block) => {
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn body($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma,f16c")]
                unsafe fn fast($($arg: $ty),*) $(-> $ret)? {
                    body($($arg),*)
                }
                if has_avx2() {
                    // SAFETY: the required CPU features were just detected.
                    return unsafe { fast($($arg),*) };
                }
            }
            body($($arg),*)
        }
    };
}

dispatch! {
    /// Scales `x` so that `max` maps to `limit` and rounds; returns the scale.
    fn round_block(x: &[f32], q: &mut [i8], max: f32, limit: f32) -> f32 {
        if max == 0.0 {
            q.fill(0);
            return 0.0;
        }
        let id = limit / max;
        for (q, x) in q.iter_mut().zip(x) {
            *q = (x * id).round_ties_even().clamp(-127.0, 127.0) as i32 as i8;
        }
        1.0 / id
    }
}

dispatch! {
    fn largest(x: &[f32]) -> f32 {
        x.iter().fold(0f32, |m, v| if v.abs() > m { v.abs() } else { m })
    }
}

/// `e^x` in a form the compiler can vectorise; accurate to about 2 units in the last place.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_6e-1;
    let p = p * r + 0.5;
    let e = p * r * r + r + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

dispatch! {
    /// SwiGLU gating: `g = silu(g) * u`.
    pub fn gate(g: &mut [f32], u: &[f32]) {
        for (g, u) in g.iter_mut().zip(u) {
            *g = *g / (1.0 + exp(-*g)) * u;
        }
    }
}

dispatch! {
    pub fn softmax(x: &mut [f32]) {
        let max = x.iter().copied().fold(f32::NEG_INFINITY, |m, v| if v > m { v } else { m });
        x.iter_mut().for_each(|v| *v = exp(*v - max));
        let sum: f32 = x.iter().sum();
        x.iter_mut().for_each(|v| *v /= sum);
    }
}

dispatch! {
    /// `y += a * x`
    pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
    }
}

impl<'a> Rhs<'a> {
    pub fn new(ty: Type, x: &'a [f32], cols: usize) -> Self {
        if matches!(ty, Type::F32 | Type::F16 | Type::BF16) {
            return Self::Float { x, cols };
        }
        let mut q = vec![0i8; x.len()];
        if matches!(ty, Type::Q4_0 | Type::Q8_0) {
            let d = x.chunks_exact(32).zip(q.chunks_exact_mut(32)).map(|(x, q)| round_block(x, q, largest(x), 127.0));
            Self::Q8 { d: d.collect(), q, cols }
        } else {
            let d = x.chunks_exact(QK).zip(q.chunks_exact_mut(QK)).map(|(x, q)| {
                // The value of largest magnitude, sign included, maps to -127.
                let m = largest(x);
                let max = if x.contains(&m) { m } else { -m };
                round_block(x, q, max, -127.0)
            });
            let d = d.collect();
            let sums = q.chunks_exact(16).map(|c| c.iter().map(|&v| v as i16).sum()).collect();
            Self::Q8K { d, q, sums, cols }
        }
    }
}

macro_rules! kernels {
    ($(#[$attr:meta])* $name:ident, $dot_f32:path, $dot_i8:path, $row_q8:path, $sum32:path, $half:path) => {
        $(#[$attr])*
        unsafe fn $name(ty: Type, row: &[u8], rhs: &Rhs, t: usize) -> f32 {
            let bb = ty.block().1;
            match rhs {
                Rhs::Float { x, cols } => {
                    let x = &x[t * cols..(t + 1) * cols];
                    if ty == Type::F32 {
                        // SAFETY: tensor data is 4-byte aligned (checked when loading).
                        let w = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const f32, *cols) };
                        return $dot_f32(w, x);
                    }
                    let mut buf = [0f32; 256];
                    let mut s = 0.0;
                    for (r, x) in row.chunks(512).zip(x.chunks(256)) {
                        ty.dequantize(r, &mut buf[..x.len()]);
                        s += $dot_f32(&buf[..x.len()], x);
                    }
                    s
                }
                Rhs::Q8 { d, q, cols } => {
                    let d = &d[t * cols / 32..];
                    let q = &q[t * cols..(t + 1) * cols];
                    if ty == Type::Q8_0 {
                        return $row_q8(row, q, d);
                    }
                    let mut s = 0.0;
                    let mut tmp = [0i8; 32];
                    for ((b, y), dy) in row.chunks_exact(bb).zip(q.chunks_exact(32)).zip(d) {
                        unpack_q4_0(&b[2..], &mut tmp);
                        s += $dot_i8(&tmp, y.try_into().unwrap()) as f32 * $half(b) * dy;
                    }
                    s
                }
                Rhs::Q8K { d, q, sums, cols } => {
                    let d = &d[t * cols / QK..];
                    let q = &q[t * cols..(t + 1) * cols];
                    let sums = &sums[t * cols / 16..];
                    let mut s = 0.0;
                    let mut u = [0u8; QK];
                    for (i, (b, y)) in row.chunks_exact(bb).zip(q.chunks_exact(QK)).enumerate() {
                        let bs = &sums[i * 16..i * 16 + 16];
                        if ty == Type::Q6_K {
                            unpack_q6k(b, &mut u);
                            let mut acc = 0i32;
                            for j in 0..8 {
                                let (lo, hi) = $sum32(&u[j * 32..j * 32 + 32], &y[j * 32..j * 32 + 32]);
                                acc += (b[192 + 2 * j] as i8) as i32 * (lo - 32 * bs[2 * j] as i32);
                                acc += (b[193 + 2 * j] as i8) as i32 * (hi - 32 * bs[2 * j + 1] as i32);
                            }
                            s += $half(&b[208..]) * d[i] * acc as f32;
                        } else {
                            if ty == Type::Q4_K {
                                unpack_q4k(&b[16..], &mut u);
                            } else {
                                unpack_q5k(&b[16..48], &b[48..], &mut u);
                            }
                            let (sc, mn) = scales_mins(&b[4..16]);
                            let (mut acc, mut mins) = (0i32, 0i32);
                            for j in 0..8 {
                                let (lo, hi) = $sum32(&u[j * 32..j * 32 + 32], &y[j * 32..j * 32 + 32]);
                                acc += sc[j] as i32 * (lo + hi);
                                mins += mn[j] as i32 * (bs[2 * j] as i32 + bs[2 * j + 1] as i32);
                            }
                            s += d[i] * ($half(b) * acc as f32 - $half(&b[2..]) * mins as f32);
                        }
                    }
                    s
                }
            }
        }
    };
}

fn dot_f32_base(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn dot_i8_base(a: &[i8; 32], b: &[i8; 32]) -> i32 {
    a.iter().zip(b).map(|(&a, &b)| a as i32 * b as i32).sum()
}

/// A whole Q8_0 row times quantized values `q` with one scale `d` per 32.
fn row_q8_base(row: &[u8], q: &[i8], d: &[f32]) -> f32 {
    let blocks = row.chunks_exact(34).zip(q.chunks_exact(32)).zip(d);
    blocks
        .map(|((b, y), dy)| {
            let sum: i32 = b[2..].iter().zip(y).map(|(&w, &y)| w as i8 as i32 * y as i32).sum();
            sum as f32 * half(b) * dy
        })
        .sum()
}

/// Dot products of the first and second 16 of 32 values.
fn sum32_base(u: &[u8], y: &[i8]) -> (i32, i32) {
    let dot = |r: std::ops::Range<usize>| u[r.clone()].iter().zip(&y[r]).map(|(&a, &b)| a as i32 * b as i32).sum();
    (dot(0..16), dot(16..32))
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn half(b: &[u8]) -> f32 {
        let h = u16::from_le_bytes([b[0], b[1]]);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for (k, s) in acc.iter_mut().enumerate() {
                *s = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8 * k)), _mm256_loadu_ps(pb.add(i + 8 * k)), *s);
            }
            i += 32;
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), s);
        lanes.iter().sum::<f32>() + (i..n).map(|i| a[i] * b[i]).sum::<f32>()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum(v: __m128i) -> i32 {
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01)))
    }

    /// Eight partial sums of 32 products.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn products(a: *const i8, b: *const i8) -> __m256i {
        let x = _mm256_loadu_si256(a as *const __m256i);
        let y = _mm256_loadu_si256(b as *const __m256i);
        // maddubs wants unsigned * signed: move the sign of x onto y. |y| <= 127, so no overflow.
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
        _mm256_madd_epi16(p, _mm256_set1_epi16(1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn row_q8(row: &[u8], q: &[i8], d: &[f32]) -> f32 {
        let mut acc = [_mm256_setzero_ps(); 2];
        for (i, ((b, y), dy)) in row.chunks_exact(34).zip(q.chunks_exact(32)).zip(d).enumerate() {
            let scale = _mm256_set1_ps(half(b) * dy);
            let p = _mm256_cvtepi32_ps(products(b.as_ptr().add(2) as *const i8, y.as_ptr()));
            acc[i & 1] = _mm256_fmadd_ps(scale, p, acc[i & 1]);
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(acc[0], acc[1]));
        lanes.iter().sum()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_i8(a: &[i8; 32], b: &[i8; 32]) -> i32 {
        let p = products(a.as_ptr(), b.as_ptr());
        hsum(_mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn sum32(u: &[u8], y: &[i8]) -> (i32, i32) {
        assert!(u.len() == 32 && y.len() == 32);
        let a = _mm256_loadu_si256(u.as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(y.as_ptr() as *const __m256i);
        // u <= 63, so pairs stay well inside i16.
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1));
        (hsum(_mm256_castsi256_si128(p)), hsum(_mm256_extracti128_si256(p, 1)))
    }
}

kernels!(dot_base, dot_f32_base, dot_i8_base, row_q8_base, sum32_base, half);
#[cfg(target_arch = "x86_64")]
kernels!(#[target_feature(enable = "avx2,fma,f16c")] dot_avx2, avx2::dot_f32, avx2::dot_i8, avx2::row_q8, avx2::sum32, avx2::half);

#[inline]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Dot product of one encoded weight row with right-hand side number `t`.
pub fn dot(ty: Type, row: &[u8], rhs: &Rhs, t: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the required CPU features were just detected.
        return unsafe { dot_avx2(ty, row, rhs, t) };
    }
    // SAFETY: only needs the architecture's baseline features.
    unsafe { dot_base(ty, row, rhs, t) }
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the required CPU features were just detected.
        return unsafe { avx2::dot_f32(a, b) };
    }
    dot_f32_base(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random bytes.
    fn bytes(n: usize, mut s: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// Every kernel must agree with "dequantize, then multiply in f64".
    #[test]
    fn dots_match_dequantized_reference() {
        use Type::*;
        let cols = 512;
        for ty in [F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K] {
            let (bn, bb) = ty.block();
            let mut row = bytes(cols / bn * bb, 7 + bb as u64);
            // Give every block sane scale factors (random halves can be NaN or huge).
            for b in row.chunks_exact_mut(bb) {
                let h = 0x3400u16.to_le_bytes(); // 0.25
                match ty {
                    F32 => b.copy_from_slice(&(b[0] as f32 / 64.0 - 2.0).to_le_bytes()),
                    F16 | BF16 => b[1] = 0x3c,
                    Q4_K | Q5_K => {
                        b[..2].copy_from_slice(&h);
                        b[2..4].copy_from_slice(&h);
                    }
                    Q6_K => b[208..].copy_from_slice(&h),
                    _ => b[..2].copy_from_slice(&h),
                }
            }
            let row32: Vec<f32> = row.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            // SAFETY: viewing f32s as bytes; keeps the F32 row aligned.
            let row = unsafe { std::slice::from_raw_parts(row32.as_ptr() as *const u8, row.len()) };

            let x: Vec<f32> = bytes(cols * 2, 99).iter().map(|&b| b as f32 / 128.0 - 1.0).collect();
            let mut w = vec![0.0; cols];
            ty.dequantize(row, &mut w);
            let rhs = Rhs::new(ty, &x, cols);
            for t in 0..2 {
                let xs = &x[t * cols..][..cols];
                let want: f64 = w.iter().zip(xs).map(|(&a, &b)| a as f64 * b as f64).sum();
                let scale: f64 = w.iter().zip(xs).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                let base = unsafe { dot_base(ty, row, &rhs, t) };
                for got in [dot(ty, row, &rhs, t), base] {
                    assert!((got as f64 - want).abs() < 0.005 * scale, "{ty:?}: {got} vs {want}");
                }
                assert!((dot(ty, row, &rhs, t) - base).abs() as f64 <= 1e-5 * scale, "{ty:?}: AVX2 and scalar differ");
            }
        }
    }

    #[test]
    fn fast_exp_is_accurate() {
        for i in -8000..=8000 {
            let x = i as f32 / 100.0;
            let want = (x as f64).exp();
            assert!((exp(x) as f64 / want - 1.0).abs() < 3e-7, "exp({x}) = {}", exp(x));
        }
        let mut p = [1.0, 2.0, 3.0, f32::NEG_INFINITY];
        softmax(&mut p);
        assert!((p[2] - 0.665_240_9).abs() < 1e-6 && p[3] < 1e-30);
    }

    #[test]
    fn halves() {
        for (h, f) in [(0x3c00, 1.0), (0xc000, -2.0), (0x0001, 5.9604645e-8), (0x7bff, 65504.0), (0x8000, -0.0)] {
            assert_eq!(f16_to_f32(h).to_bits(), f32::to_bits(f));
        }
    }
}
