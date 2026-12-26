//! A small HTTP server with OpenAI-style endpoints. There is deliberately no
//! login or API key, so it listens on this computer only unless told otherwise.

use crate::{
    chat::{Message, Template},
    engine::{Engine, Finish, Outcome},
    sampler::Sampling,
    tokenizer::{Token, Tokenizer},
};
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::*},
        Arc, Mutex,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const MAX_HEAD: u64 = 64 * 1024;
const MAX_BODY: usize = 8 * 1024 * 1024;
const MAX_CLIENTS: usize = 64;

pub struct Server {
    /// Requests take turns; later ones wait here.
    pub engine: Mutex<Engine>,
    pub tok: Arc<Tokenizer>,
    pub template: Option<Template>,
    pub model: String,
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

struct Job {
    prompt: Vec<Token>,
    max_tokens: usize,
    sampling: Sampling,
    stop: Vec<String>,
    stream: bool,
    chat: bool,
}

/// An error the client should see, with its HTTP status.
struct Refusal(u16, String);
impl From<anyhow::Error> for Refusal {
    fn from(e: anyhow::Error) -> Self {
        Self(400, format!("{e:#}"))
    }
}

pub fn serve(listener: TcpListener, server: Server) -> Result<()> {
    let server = Arc::new(server);
    let clients = Arc::new(AtomicUsize::new(0));
    for s in listener.incoming() {
        let Ok(mut s) = s else { continue };
        struct Slot(Arc<AtomicUsize>);
        impl Drop for Slot {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Relaxed);
            }
        }
        let busy = clients.fetch_add(1, Relaxed) >= MAX_CLIENTS;
        let slot = Slot(clients.clone());
        let _ = s.set_write_timeout(Some(Duration::from_secs(30)));
        if busy {
            let _ = refuse(&mut s, Refusal(503, "too many connections".into()));
            continue;
        }
        let server = server.clone();
        std::thread::spawn(move || {
            let _slot = slot;
            let _ = server.client(s);
        });
    }
    Ok(())
}

fn read_request(s: &TcpStream) -> Result<Request, Refusal> {
    let bad = |m: &str| Refusal(400, m.into());
    let mut r = BufReader::new(s);
    let mut head = (&mut r).take(MAX_HEAD);
    let mut line = || -> Result<String, Refusal> {
        let mut l = String::new();
        head.read_line(&mut l).map_err(|_| bad("unreadable request"))?;
        if l.ends_with('\n') { Ok(l.trim_end().to_string()) } else { Err(Refusal(431, "request header is cut off or too large".into())) }
    };
    let first = line()?;
    let mut words = first.split(' ');
    let (Some(method), Some(target)) = (words.next(), words.next()) else { return Err(bad("malformed request")) };
    let mut len = 0;
    let mut expect = false;
    loop {
        let h = line()?;
        if h.is_empty() {
            break;
        }
        let (k, v) = h.split_once(':').ok_or_else(|| bad("malformed header"))?;
        match k.to_ascii_lowercase().as_str() {
            "content-length" => len = v.trim().parse().map_err(|_| bad("bad Content-Length"))?,
            "transfer-encoding" => return Err(Refusal(411, "send a Content-Length".into())),
            "expect" => expect = true,
            _ => {}
        }
    }
    if len > MAX_BODY {
        return Err(Refusal(413, "request body is too large".into()));
    }
    if expect {
        let _ = (&*s).write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body).map_err(|_| bad("request body is cut off"))?;
    let path = target.split('?').next().unwrap_or("").to_string();
    Ok(Request { method: method.to_string(), path, body })
}

fn respond(s: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Bad Request",
    };
    let body = body.to_string();
    write!(
        s,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn refuse(s: &mut TcpStream, r: Refusal) -> std::io::Result<()> {
    let kind = if r.0 < 500 { "invalid_request_error" } else { "server_error" };
    respond(s, r.0, &json!({"error": {"message": r.1, "type": kind, "code": r.0}}))
}

fn event(s: &mut TcpStream, v: &Value) -> bool {
    write!(s, "data: {v}\n\n").and_then(|_| s.flush()).is_ok()
}

fn number(v: &Value, key: &str, default: f32, range: std::ops::RangeInclusive<f32>) -> Result<f32> {
    match &v[key] {
        Value::Null => Ok(default),
        x => {
            let n = x.as_f64().ok_or_else(|| anyhow!("{key} must be a number"))? as f32;
            ensure!(range.contains(&n), "{key} must be between {} and {}", range.start(), range.end());
            Ok(n)
        }
    }
}

fn count(v: &Value, key: &str) -> Result<Option<u64>> {
    match &v[key] {
        Value::Null => Ok(None),
        x => x.as_u64().map(Some).ok_or_else(|| anyhow!("{key} must be a non-negative whole number")),
    }
}

fn flag(v: &Value, key: &str) -> Result<bool> {
    match &v[key] {
        Value::Null => Ok(false),
        x => x.as_bool().ok_or_else(|| anyhow!("{key} must be true or false")),
    }
}

/// Message content is a string or a list of text parts.
fn content(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|p| p["text"].as_str().filter(|_| p["type"] == "text").ok_or_else(|| anyhow!("only text content is supported")))
            .collect(),
        _ => bail!("each message needs text content"),
    }
}

impl Server {
    fn client(&self, mut s: TcpStream) -> std::io::Result<()> {
        s.set_read_timeout(Some(Duration::from_secs(30)))?;
        s.set_nodelay(true)?;
        let req = match read_request(&s) {
            Ok(r) => r,
            Err(e) => return refuse(&mut s, e),
        };
        let chat = matches!(req.path.as_str(), "/v1/chat/completions" | "/chat/completions");
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => respond(&mut s, 200, &json!({"status": "ok"})),
            ("GET", "/v1/models" | "/models") => {
                respond(&mut s, 200, &json!({"object": "list", "data": [{"id": self.model, "object": "model", "owned_by": "local"}]}))
            }
            ("POST", "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions") => {
                match self.job(&req.body, chat) {
                    Ok(job) => self.answer(&mut s, job),
                    Err(e) => refuse(&mut s, e.into()),
                }
            }
            (_, "/health" | "/v1/models" | "/models" | "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions") => {
                refuse(&mut s, Refusal(405, "method not allowed".into()))
            }
            _ => refuse(&mut s, Refusal(404, "no such endpoint".into())),
        }
    }

    fn job(&self, body: &[u8], chat: bool) -> Result<Job> {
        let v: Value = serde_json::from_slice(body).map_err(|e| anyhow!("invalid JSON: {e}"))?;
        let prompt = if chat {
            let list = v["messages"].as_array().ok_or_else(|| anyhow!("messages must be a list"))?;
            let messages = list
                .iter()
                .map(|m| {
                    let role = m["role"].as_str().ok_or_else(|| anyhow!("each message needs a role"))?;
                    Ok(Message { role: role.into(), content: content(&m["content"])? })
                })
                .collect::<Result<Vec<_>>>()?;
            self.template.ok_or_else(|| anyhow!("this model has no known chat format; use /v1/completions"))?.prompt(&self.tok, &messages)?
        } else {
            let text = v["prompt"].as_str().ok_or_else(|| anyhow!("prompt must be a string"))?;
            let mut p: Vec<Token> = self.tok.bos.filter(|_| self.tok.add_bos).into_iter().collect();
            p.extend(self.tok.encode(text, false));
            p
        };
        ensure!(!prompt.is_empty(), "the prompt is empty");
        let stop = match &v["stop"] {
            Value::Null => vec![],
            Value::String(s) => vec![s.clone()],
            Value::Array(a) if a.len() <= 16 => {
                a.iter().map(|x| x.as_str().map(String::from).ok_or_else(|| anyhow!("stop must contain strings"))).collect::<Result<_>>()?
            }
            _ => bail!("stop must be a string or a short list of strings"),
        };
        let d = Sampling::default();
        let sampling = Sampling {
            temperature: number(&v, "temperature", d.temperature, 0.0..=10.0)?,
            top_p: number(&v, "top_p", d.top_p, 0.0..=1.0)?,
            repeat_penalty: number(&v, "repeat_penalty", d.repeat_penalty, 0.1..=10.0)?,
            top_k: count(&v, "top_k")?.map_or(d.top_k, |k| k as usize),
            seed: count(&v, "seed")?.unwrap_or(d.seed),
        };
        let max = count(&v, "max_tokens")?.or(count(&v, "max_completion_tokens")?);
        Ok(Job { prompt, max_tokens: max.map_or(usize::MAX, |m| m as usize), sampling, stop, stream: flag(&v, "stream")?, chat })
    }

    fn run(&self, job: &Job, emit: &mut dyn FnMut(&str) -> bool) -> Result<Outcome, Refusal> {
        // After a panic the engine is still usable: its cache is marked empty.
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        if job.prompt.len() >= engine.n_ctx {
            return Err(Refusal(400, format!("the prompt has {} tokens, but the context holds {}", job.prompt.len(), engine.n_ctx)));
        }
        let run = std::panic::AssertUnwindSafe(|| engine.generate(&job.prompt, job.max_tokens, job.sampling.clone(), &job.stop, emit));
        match std::panic::catch_unwind(run) {
            Ok(Ok(o)) => Ok(o),
            Ok(Err(e)) => Err(Refusal(500, format!("{e:#}"))),
            Err(_) => Err(Refusal(500, "generation failed".into())),
        }
    }

    fn answer(&self, s: &mut TcpStream, job: Job) -> std::io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let id = format!("{}-{:x}-{}", if job.chat { "chatcmpl" } else { "cmpl" }, now.as_micros(), NEXT.fetch_add(1, Relaxed));
        let wrap = |object: &str, choice: Value| json!({"id": id, "object": object, "created": now.as_secs(), "model": self.model, "choices": [choice]});
        let reason = |f: Finish| if f == Finish::Length { "length" } else { "stop" };
        let usage = |n: usize| json!({"prompt_tokens": job.prompt.len(), "completion_tokens": n, "total_tokens": job.prompt.len() + n});

        if !job.stream {
            let mut text = String::new();
            let done = self.run(&job, &mut |t| {
                text.push_str(t);
                true
            });
            return match done {
                Err(e) => refuse(s, e),
                Ok(o) => {
                    let choice = if job.chat {
                        json!({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason(o.finish)})
                    } else {
                        json!({"index": 0, "text": text, "finish_reason": reason(o.finish)})
                    };
                    let mut v = wrap(if job.chat { "chat.completion" } else { "text_completion" }, choice);
                    v["usage"] = usage(o.tokens);
                    respond(s, 200, &v)
                }
            };
        }

        let object = if job.chat { "chat.completion.chunk" } else { "text_completion" };
        let chunk = |text: Option<&str>, finish: Option<&str>| {
            let choice = match (job.chat, text) {
                (true, Some(t)) => json!({"index": 0, "delta": {"content": t}, "finish_reason": finish}),
                (true, None) => json!({"index": 0, "delta": {}, "finish_reason": finish}),
                (false, t) => json!({"index": 0, "text": t.unwrap_or(""), "finish_reason": finish}),
            };
            wrap(object, choice)
        };
        // The status line waits for the first text, so early failures get a real error status.
        let mut started = false;
        let mut start = |s: &mut TcpStream| {
            if std::mem::replace(&mut started, true) {
                return true;
            }
            let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let role = wrap(object, json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}));
            s.write_all(head).is_ok() && (!job.chat || event(s, &role))
        };
        let done = self.run(&job, &mut |t| start(s) && event(s, &chunk(Some(t), None)));
        match done {
            Ok(o) if o.finish == Finish::Cancelled => {}
            Ok(o) => {
                start(s);
                let mut v = chunk(None, Some(reason(o.finish)));
                v["usage"] = usage(o.tokens);
                event(s, &v);
                s.write_all(b"data: [DONE]\n\n")?;
            }
            Err(e) if !started => refuse(s, e)?,
            Err(e) => {
                event(s, &json!({"error": {"message": e.1, "type": "server_error", "code": e.0}}));
            }
        }
        Ok(())
    }
}
