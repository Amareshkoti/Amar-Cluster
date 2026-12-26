//! GGUF container parsing. The file is memory-mapped, so weights are only paged
//! in when touched: a device never loads layers it does not own.

use crate::quant::Type;
use anyhow::{anyhow, bail, ensure, Context, Result};
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

#[derive(Debug, Clone)]
pub enum Value {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
}

/// A 1-D or 2-D weight. `cols` is the contiguous (input) dimension.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub ty: Type,
    pub cols: usize,
    pub rows: usize,
    off: usize,
    len: usize,
}

pub struct Gguf {
    map: Mmap,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    data_start: usize,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| anyhow!("unexpected end of GGUF file at byte {}", self.p))?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    /// An element count; each element needs at least one byte, which bounds allocations.
    fn count(&mut self) -> Result<usize> {
        let n = self.u64()?;
        ensure!(n <= (self.b.len() - self.p) as u64, "corrupt GGUF: count {n} exceeds file size");
        Ok(n as usize)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.count()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::Int(self.arr::<1>()?[0] as i128),
            1 => Value::Int(self.arr::<1>()?[0] as i8 as i128),
            2 => Value::Int(u16::from_le_bytes(self.arr()?) as i128),
            3 => Value::Int(i16::from_le_bytes(self.arr()?) as i128),
            4 => Value::Int(self.u32()? as i128),
            5 => Value::Int(self.u32()? as i32 as i128),
            6 => Value::Float(f32::from_le_bytes(self.arr()?) as f64),
            7 => Value::Bool(self.arr::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.count()?;
                match et {
                    8 => Value::Strs((0..n).map(|_| self.string()).collect::<Result<_>>()?),
                    6 | 12 => Value::Floats(
                        (0..n)
                            .map(|_| match self.value(et)? {
                                Value::Float(f) => Ok(f as f32),
                                _ => unreachable!(),
                            })
                            .collect::<Result<_>>()?,
                    ),
                    9 => bail!("nested GGUF arrays are not supported"),
                    _ => Value::Ints(
                        (0..n)
                            .map(|_| match self.value(et)? {
                                Value::Int(i) => Ok(i as i64),
                                Value::Bool(b) => Ok(b as i64),
                                _ => unreachable!(),
                            })
                            .collect::<Result<_>>()?,
                    ),
                }
            }
            10 => Value::Int(self.u64()? as i128),
            11 => Value::Int(self.u64()? as i64 as i128),
            12 => Value::Float(f64::from_le_bytes(self.arr()?)),
            _ => bail!("unknown GGUF value type {t}"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open model {}", path.display()))?;
        // SAFETY: the mapping is read-only. As with every mmap-based loader, the
        // model file must not be modified while the program is running.
        let map = unsafe { Mmap::map(&file) }.context("cannot memory-map the model")?;
        let mut r = Reader { b: &map, p: 0 };
        ensure!(r.take(4)? == b"GGUF", "{} is not a GGUF file", path.display());
        let version = r.u32()?;
        ensure!((2..=3).contains(&version), "unsupported GGUF version {version}");
        let n_tensors = r.count()?;
        let n_meta = r.count()?;

        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = r.string()?;
            let t = r.u32()?;
            let v = r.value(t).with_context(|| format!("reading metadata key {key}"))?;
            meta.insert(key, v);
        }

        let mut raw = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()?;
            ensure!((1..=4).contains(&nd), "tensor {name}: bad dimension count {nd}");
            let dims = (0..nd).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            raw.push((name, dims, r.u32()?, r.u64()?));
        }

        let align = match meta.get("general.alignment") {
            Some(Value::Int(a)) => *a as u64,
            _ => 32,
        };
        ensure!(align.is_power_of_two() && (4..=1 << 20).contains(&align), "bad GGUF alignment {align}");
        let data_start = (r.p as u64).next_multiple_of(align);

        let mut tensors = HashMap::new();
        for (name, dims, ty, off) in raw {
            let ty = Type::from_gguf(ty).with_context(|| format!("tensor {name}"))?;
            let rows = dims[1..].iter().try_fold(1u64, |a, &d| a.checked_mul(d));
            let layout = rows.and_then(|rows| {
                let start = data_start.checked_add(off)?;
                let len = ty.row_bytes(dims[0])?.checked_mul(rows)?;
                (start.checked_add(len)? <= map.len() as u64).then_some((rows, start, len))
            });
            let (rows, start, len) = layout.ok_or_else(|| anyhow!("tensor {name} has a bad shape or is truncated"))?;
            ensure!(start % 4 == 0, "tensor {name} is misaligned");
            let t = Tensor { ty, cols: dims[0] as usize, rows: rows as usize, off: start as usize, len: len as usize };
            tensors.insert(name, t);
        }
        Ok(Self { data_start: (data_start as usize).min(map.len()), meta, tensors, map })
    }

    pub fn bytes(&self, t: &Tensor) -> &[u8] {
        &self.map[t.off..t.off + t.len]
    }

    pub fn tensor(&self, name: &str, cols: usize, rows: usize) -> Result<Tensor> {
        self.tensor_opt(name, cols, rows)?.ok_or_else(|| anyhow!("model is missing tensor {name}"))
    }

    pub fn tensor_opt(&self, name: &str, cols: usize, rows: usize) -> Result<Option<Tensor>> {
        let Some(t) = self.tensors.get(name) else { return Ok(None) };
        ensure!((t.cols, t.rows) == (cols, rows), "tensor {name} is {}x{}, expected {cols}x{rows}", t.cols, t.rows);
        Ok(Some(t.clone()))
    }

    /// Dequantize a whole (small) tensor, e.g. a norm or a bias.
    pub fn floats(&self, t: &Tensor) -> Vec<f32> {
        let mut out = vec![0.0; t.cols * t.rows];
        let rb = self.bytes(t).len() / t.rows.max(1);
        for (row, dst) in self.bytes(t).chunks_exact(rb.max(1)).zip(out.chunks_exact_mut(t.cols.max(1))) {
            t.ty.dequantize(row, dst);
        }
        out
    }

    pub fn int(&self, key: &str) -> Option<usize> {
        match self.meta.get(key)? {
            Value::Int(i) => usize::try_from(*i).ok(),
            _ => None,
        }
    }
    pub fn float(&self, key: &str) -> Option<f32> {
        match self.meta.get(key)? {
            Value::Float(f) => Some(*f as f32),
            Value::Int(i) => Some(*i as f32),
            _ => None,
        }
    }
    pub fn str(&self, key: &str) -> Option<&str> {
        match self.meta.get(key)? {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.meta.get(key)? {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Identifies the model so that devices with different files refuse to pair up.
    /// Hashes the header plus the start of every tensor (FNV-1a), not the whole file.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut feed = |b: &[u8]| {
            for &x in b {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        };
        feed(&(self.map.len() as u64).to_le_bytes());
        feed(&self.map[..self.data_start]);
        let mut ts: Vec<_> = self.tensors.values().collect();
        ts.sort_by_key(|t| t.off);
        for t in ts {
            let b = self.bytes(t);
            feed(&b[..b.len().min(256)]);
        }
        h
    }
}
