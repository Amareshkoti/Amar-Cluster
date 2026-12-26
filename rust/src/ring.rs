//! The device ring. Hidden states travel head -> worker 1 -> ... -> head; each
//! device runs its window of layers and passes the result on. When the windows
//! do not cover the whole model, the ring simply goes round again.
//!
//! The link is plain TCP without encryption or passwords: use it only on a
//! network you trust.

use crate::{gguf::Gguf, model::Model};
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    ops::Range,
    time::{Duration, Instant},
};

/// Most tokens evaluated in one trip round the ring.
pub const MAX_BATCH: usize = 128;
const VERSION: u64 = 1;
const MAGIC: &[u8; 4] = b"AMR1";
const HELLO_LIMIT: usize = 64 * 1024;
const HELLO_WAIT: Duration = Duration::from_secs(10);
const CONNECT_WAIT: Duration = Duration::from_secs(30);
/// A worker drops a silent head after this long; the head reconnects by itself.
const IDLE_WAIT: Duration = Duration::from_secs(15 * 60);
const REPLY_WAIT: Duration = Duration::from_secs(5 * 60);

/// Which device runs which layers: `windows[rank]` layers per trip.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    windows: Vec<usize>,
    segments: Vec<(usize, Range<usize>)>,
}

impl Plan {
    pub fn new(windows: Vec<usize>, n_layer: usize) -> Result<Self> {
        ensure!(windows.iter().any(|&w| w > 0), "at least one device needs layers");
        ensure!(windows.len() <= 64, "at most 64 devices are supported");
        let mut segments = Vec::new();
        let mut at = 0;
        for (rank, &w) in windows.iter().enumerate().cycle() {
            if at == n_layer {
                break;
            }
            let end = (at + w.min(n_layer)).min(n_layer);
            if end > at {
                segments.push((rank, at..end));
            }
            at = end;
        }
        Ok(Self { windows, segments })
    }

    /// Splits the layers as evenly as possible.
    pub fn even(devices: usize, n_layer: usize) -> Result<Self> {
        ensure!(devices > 0, "at least one device is needed");
        Self::new((0..devices).map(|r| n_layer / devices + (r < n_layer % devices) as usize).collect(), n_layer)
    }

    pub fn devices(&self) -> usize {
        self.windows.len()
    }

    pub fn owns(&self, rank: usize, layer: usize) -> bool {
        self.segments.iter().any(|(r, s)| *r == rank && s.contains(&layer))
    }

    pub fn count(&self, rank: usize) -> usize {
        self.segments.iter().filter(|(r, _)| *r == rank).map(|(_, s)| s.len()).sum()
    }

    /// Runs everything `rank` can do on this batch right now.
    fn advance(&self, rank: usize, model: &mut Model, b: &mut Batch) -> Result<()> {
        while let Some((_, s)) = self.segments.iter().find(|(r, s)| *r == rank && s.start == b.layer) {
            model.forward(s.clone(), &mut b.x, b.pos)?;
            b.layer = s.end;
        }
        Ok(())
    }
}

struct Batch {
    /// First layer that still has to run.
    layer: usize,
    pos: usize,
    x: Vec<f32>,
}

enum Frame {
    Hello(Value),
    Batch(Batch),
    Fail(String),
}

fn send(s: &mut TcpStream, f: &Frame) -> Result<()> {
    let (kind, body) = match f {
        Frame::Hello(v) => (0u8, v.to_string().into_bytes()),
        Frame::Batch(b) => {
            let mut p = Vec::with_capacity(8 + b.x.len() * 4);
            p.extend((b.layer as u32).to_le_bytes());
            p.extend((b.pos as u32).to_le_bytes());
            b.x.iter().for_each(|v| p.extend(v.to_le_bytes()));
            (1, p)
        }
        Frame::Fail(m) => (2, m.as_bytes()[..m.len().min(4096)].to_vec()),
    };
    let mut out = Vec::with_capacity(9 + body.len());
    out.extend(MAGIC);
    out.push(kind);
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    s.write_all(&out).context("ring link lost while sending")
}

fn recv(s: &mut TcpStream, limit: usize) -> Result<Frame> {
    let mut head = [0; 9];
    s.read_exact(&mut head).context("ring link lost")?;
    ensure!(&head[..4] == MAGIC, "peer does not speak the Amar-cluster protocol");
    let len = u32::from_le_bytes(head[5..9].try_into().unwrap()) as usize;
    ensure!(len <= limit, "peer sent an oversized message ({len} bytes)");
    let mut body = vec![0; len];
    s.read_exact(&mut body).context("ring link lost")?;
    Ok(match head[4] {
        0 => Frame::Hello(serde_json::from_slice(&body).context("bad hello message")?),
        1 => {
            ensure!(len >= 12 && len % 4 == 0, "malformed batch");
            let word = |i: usize| <[u8; 4]>::try_from(&body[i..i + 4]).unwrap();
            let x = body[8..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            Frame::Batch(Batch { layer: u32::from_le_bytes(word(0)) as usize, pos: u32::from_le_bytes(word(4)) as usize, x })
        }
        2 => Frame::Fail(String::from_utf8_lossy(&body).into_owned()),
        k => bail!("unknown message kind {k}"),
    })
}

fn connect(addr: &str) -> Result<TcpStream> {
    let deadline = Instant::now() + CONNECT_WAIT;
    loop {
        let tried = addr.to_socket_addrs().map_err(anyhow::Error::from).and_then(|addrs| {
            let mut last = anyhow!("address has no hosts");
            for a in addrs {
                match TcpStream::connect_timeout(&a, Duration::from_secs(3)) {
                    Ok(s) => return Ok(s),
                    Err(e) => last = e.into(),
                }
            }
            Err(last)
        });
        match tried {
            Ok(s) => {
                s.set_nodelay(true)?;
                s.set_write_timeout(Some(REPLY_WAIT))?;
                return Ok(s);
            }
            Err(e) if Instant::now() >= deadline => return Err(e.context(format!("cannot reach the next device at {addr}"))),
            Err(_) => std::thread::sleep(Duration::from_millis(300)),
        }
    }
}

fn batch_limit(m: &Model) -> usize {
    8 + MAX_BATCH * m.cfg.n_embd * 4
}

/// How the head reaches the ring.
pub struct Head {
    listener: TcpListener,
    next: String,
    pub plan: Plan,
    /// How long the ring may take to close when connecting; by default a
    /// little more than a worker spends looking for its neighbour.
    pub patience: Duration,
    links: Option<(TcpStream, TcpStream)>, // (to first worker, from last worker)
}

impl Head {
    pub fn new(listen: &str, next: String, plan: Plan) -> Result<Self> {
        let listener = TcpListener::bind(listen).with_context(|| format!("cannot listen on {listen}"))?;
        listener.set_nonblocking(true)?;
        Ok(Self { listener, next, plan, links: None, patience: CONNECT_WAIT + Duration::from_secs(5) })
    }

    pub fn connected(&self) -> bool {
        self.links.is_some()
    }

    /// Sends the plan round the ring and waits for it to come back.
    pub fn connect(&mut self, g: &Gguf, n_ctx: usize) -> Result<()> {
        self.links = None;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let session = format!("{now:x}-{:x}", std::process::id());
        let mut out = connect(&self.next)?;
        send(
            &mut out,
            &Frame::Hello(json!({
                "version": VERSION, "session": session, "rank": 1, "n_ctx": n_ctx,
                "model": format!("{:016x}", g.fingerprint()), "layers": self.plan.windows,
            })),
        )?;
        let deadline = Instant::now() + self.patience;
        loop {
            match self.listener.accept() {
                Ok((mut s, from)) => {
                    s.set_nonblocking(false)?;
                    s.set_nodelay(true)?;
                    s.set_read_timeout(Some(HELLO_WAIT))?;
                    match recv(&mut s, HELLO_LIMIT) {
                        Ok(Frame::Hello(h)) if h["session"] == session.as_str() => {
                            let n = h["rank"].as_u64().unwrap_or(0);
                            ensure!(n == self.plan.devices() as u64, "the ring has {n} devices but {} were planned", self.plan.devices());
                            s.set_read_timeout(Some(REPLY_WAIT))?;
                            self.links = Some((out, s));
                            return Ok(());
                        }
                        Ok(Frame::Fail(m)) => bail!("{m}"),
                        _ => eprintln!("ignoring unexpected connection from {from}"),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    ensure!(Instant::now() < deadline, "the ring did not close: check that every worker is running and that the last one's --next points here");
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Takes embedded tokens through all layers.
    pub fn forward(&mut self, model: &mut Model, x: Vec<f32>, pos: usize) -> Result<Vec<f32>> {
        let r = self.trip(model, x, pos);
        if r.is_err() {
            self.links = None; // the devices' caches can no longer be trusted
        }
        r
    }

    fn trip(&mut self, model: &mut Model, x: Vec<f32>, pos: usize) -> Result<Vec<f32>> {
        let (to, from) = self.links.as_mut().ok_or_else(|| anyhow!("the ring is not connected"))?;
        let size = x.len();
        let mut b = Batch { layer: 0, pos, x };
        loop {
            self.plan.advance(0, model, &mut b)?;
            if b.layer == model.cfg.n_layer {
                return Ok(b.x);
            }
            let sent = b.layer;
            send(to, &Frame::Batch(b))?;
            b = match recv(from, batch_limit(model))? {
                Frame::Batch(b) => b,
                Frame::Fail(m) => bail!("{m}"),
                Frame::Hello(_) => bail!("unexpected hello"),
            };
            ensure!(b.layer > sent && b.x.len() == size && b.pos == pos, "the ring returned a wrong batch");
        }
    }
}

/// Serves heads one after another, forever.
pub fn work(listener: TcpListener, next: &str, g: &Gguf, model: &mut Model) -> Result<()> {
    loop {
        let (mut from, addr) = listener.accept()?;
        eprintln!("connection from {addr}");
        if let Err(e) = session(&mut from, next, g, model) {
            eprintln!("session ended: {e:#}");
        }
        model.own(|_| false)?; // free the caches
    }
}

fn session(from: &mut TcpStream, next: &str, g: &Gguf, model: &mut Model) -> Result<()> {
    from.set_nodelay(true)?;
    from.set_read_timeout(Some(HELLO_WAIT))?;
    let mut hello = match recv(from, HELLO_LIMIT)? {
        Frame::Hello(h) => h,
        Frame::Fail(m) => {
            send(&mut connect(next)?, &Frame::Fail(m.clone()))?;
            bail!("{m}");
        }
        Frame::Batch(_) => bail!("peer skipped the hello"),
    };
    let rank = hello["rank"].as_u64().unwrap_or(0) as usize;
    let setup = accept_plan(&hello, rank, g, model);
    let mut to = connect(next)?;
    let (plan, n_ctx) = match setup {
        Ok(p) => p,
        Err(e) => {
            let m = format!("device {rank}: {e:#}");
            send(&mut to, &Frame::Fail(m.clone()))?;
            // Closing at once could discard the message in flight.
            let _ = to.shutdown(std::net::Shutdown::Write);
            bail!("{m}");
        }
    };
    hello["rank"] = json!(rank + 1);
    send(&mut to, &Frame::Hello(hello))?;
    eprintln!("joined as device {rank} of {} with {} layers", plan.devices(), plan.count(rank));

    from.set_read_timeout(Some(IDLE_WAIT))?;
    let limit = batch_limit(model);
    loop {
        let mut frame = recv(from, limit)?;
        if let Frame::Batch(b) = &mut frame {
            let n = b.x.len() / model.cfg.n_embd;
            let done = if b.pos + n > n_ctx {
                Err(anyhow!("batch exceeds the context of {n_ctx} tokens"))
            } else {
                plan.advance(rank, model, b)
            };
            if let Err(e) = done {
                frame = Frame::Fail(format!("device {rank}: {e:#}"));
            }
        }
        send(&mut to, &frame)?;
    }
}

fn accept_plan(h: &Value, rank: usize, g: &Gguf, model: &mut Model) -> Result<(Plan, usize)> {
    ensure!(h["version"] == VERSION, "different Amar-cluster version");
    ensure!(h["model"] == format!("{:016x}", g.fingerprint()), "this device has a different model file");
    let windows = h["layers"].as_array().into_iter().flatten().map(|v| v.as_u64().map(|v| v as usize));
    let windows = windows.collect::<Option<Vec<_>>>().ok_or_else(|| anyhow!("bad layer plan"))?;
    let n_ctx = h["n_ctx"].as_u64().ok_or_else(|| anyhow!("bad context size"))? as usize;
    let plan = Plan::new(windows, model.cfg.n_layer)?;
    ensure!((1..plan.devices()).contains(&rank), "the ring has more devices than the {} planned", plan.devices());
    model.own(|il| plan.owns(rank, il))?;
    Ok((plan, n_ctx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layer_has_exactly_one_owner() {
        for (w, n) in [(vec![3], 7), (vec![2, 3], 28), (vec![0, 4, 1], 13), (vec![5, 0, 5], 10), (vec![usize::MAX, 1], 4)] {
            let p = Plan::new(w.clone(), n).unwrap();
            for il in 0..n {
                assert_eq!((0..w.len()).filter(|&r| p.owns(r, il)).count(), 1);
            }
            assert_eq!((0..w.len()).map(|r| p.count(r)).sum::<usize>(), n);
        }
        assert!(Plan::new(vec![0, 0], 4).is_err());
        assert_eq!(Plan::even(3, 28).unwrap().windows, [10, 9, 9]);
    }

    #[test]
    fn frames_survive_the_wire_and_limits_hold() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let mut b = l.accept().unwrap().0;
        send(&mut a, &Frame::Batch(Batch { layer: 3, pos: 9, x: vec![1.5, -2.0] })).unwrap();
        let Frame::Batch(got) = recv(&mut b, 100).unwrap() else { panic!() };
        assert_eq!((got.layer, got.pos, got.x), (3, 9, vec![1.5, -2.0]));
        send(&mut a, &Frame::Fail("x".repeat(50))).unwrap();
        assert!(recv(&mut b, 20).is_err());
    }
}
