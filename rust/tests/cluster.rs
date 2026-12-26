//! Whole-program tests: real worker processes, a real server, damaged files.

mod common;

use amar_cluster::{
    engine::Engine,
    gguf::Gguf,
    ring::{Head, Plan},
    tokenizer::Tokenizer,
};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    sync::Arc,
};

struct Kill(Child);
impl Drop for Kill {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// Starts the program and waits for the line that says it is ready.
fn start(args: &[&str], ready: &str) -> Kill {
    let mut c = Command::new(env!("CARGO_BIN_EXE_amar-cluster")).args(args).stderr(Stdio::piped()).spawn().unwrap();
    let mut err = BufReader::new(c.stderr.take().unwrap());
    let c = Kill(c);
    let mut seen = String::new();
    while !seen.contains(ready) {
        assert!(err.read_line(&mut seen).unwrap() > 0, "program ended early: {seen}");
    }
    std::thread::spawn(move || std::io::copy(&mut err, &mut std::io::sink()));
    c
}

fn worker(model: &Path, port: u16, next: u16) -> Kill {
    let (l, n) = (format!("127.0.0.1:{port}"), format!("127.0.0.1:{next}"));
    start(&["worker", "-m", model.to_str().unwrap(), "-t", "1", "--listen", &l, "--next", &n], "worker ready")
}

fn engine(model: &Path) -> Engine {
    let g = Arc::new(Gguf::open(model).unwrap());
    let t = Arc::new(Tokenizer::new(&g).unwrap());
    Engine::new(g, t, 2, 256).unwrap()
}

fn head(port: u16, next: u16, windows: &[usize]) -> Head {
    let plan = Plan::new(windows.to_vec(), common::LAYERS).unwrap();
    Head::new(&format!("127.0.0.1:{port}"), format!("127.0.0.1:{next}"), plan).unwrap()
}

#[test]
fn ring_gives_the_same_scores_as_one_device() {
    let m = common::model("same", 11);
    let long: Vec<u32> = (0..200).map(|i| i * 7 % 256).collect(); // more than one batch
    let mut alone = engine(&m);
    let (w1, w2) = (free_port(), free_port());
    // Several rounds, a head without layers, a forwarding-only worker.
    for windows in [[2, 2, 1], [1, 1, 1], [0, 1, 1], [3, 0, 2]] {
        let h = free_port();
        let _a = worker(&m, w1, w2);
        let _b = worker(&m, w2, h);
        let mut e = engine(&m);
        e.join(head(h, w1, &windows)).unwrap();
        assert_eq!(e.scores(&long).unwrap(), alone.scores(&long).unwrap(), "{windows:?}");
        // Rewinding to a shared beginning must work on every device.
        let mut other = long[..50].to_vec();
        other.extend([9, 8, 7]);
        assert_eq!(e.scores(&other).unwrap(), alone.scores(&other).unwrap(), "{windows:?} after rewind");
    }
}

#[test]
fn head_recovers_when_a_worker_restarts() {
    let m = common::model("restart", 12);
    let (h, w) = (free_port(), free_port());
    let first = worker(&m, w, h);
    let mut e = engine(&m);
    e.join(head(h, w, &[2, 3])).unwrap();
    let want = e.scores(&[1, 2, 3, 4]).unwrap();
    drop(first);
    let _second = worker(&m, w, h);
    assert_eq!(e.scores(&[1, 2, 3, 4]).unwrap(), want);
}

#[test]
fn mistakes_are_explained() {
    let (m, other) = (common::model("a", 13), common::model("b", 14));
    let (h, w) = (free_port(), free_port());
    {
        let _w = worker(&other, w, h);
        let e = engine(&m).join(head(h, w, &[2, 3])).unwrap_err().to_string();
        assert!(e.contains("device 1") && e.contains("different model file"), "{e}");
    }
    let (h, w) = (free_port(), free_port());
    let _w = worker(&m, w, h);
    let e = engine(&m).join(head(h, w, &[2, 2, 1])).unwrap_err().to_string();
    assert!(e.contains("2 devices but 3 were planned"), "{e}");
    // A stranger sending nonsense must not take the worker down.
    TcpStream::connect(("127.0.0.1", w)).unwrap().write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let mut lost = head(free_port(), w, &[2, 3]); // not where the worker's --next points
    lost.patience = std::time::Duration::from_secs(2);
    let e = engine(&m).join(lost).unwrap_err().to_string();
    assert!(e.contains("ring did not close"), "{e}");
}

#[test]
fn damaged_models_are_rejected_without_crashing() {
    let good = common::model_bytes(15);
    let p = std::env::temp_dir().join(format!("amar-test-{}-damaged.gguf", std::process::id()));
    let check = |b: &[u8]| {
        std::fs::write(&p, b).unwrap();
        let g = Gguf::open(&p)?;
        let t = Arc::new(Tokenizer::new(&g)?);
        Engine::new(Arc::new(g), t, 1, 64).map(|_| ())
    };
    check(&good).unwrap();
    for cut in [0, 3, 4, 20, 500, 5000, good.len() / 2, good.len() - 64] {
        assert!(check(&good[..cut]).is_err(), "cut at {cut}");
    }
    // Flip bytes throughout the header; any result is fine except a panic or huge allocation.
    for i in 4..8000 {
        if i % 13 == 0 {
            let mut b = good.clone();
            b[i] ^= 0xff;
            let _ = check(&b);
        }
    }
}

fn http(port: u16, raw: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let (head, body) = out.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
}

fn post(port: u16, path: &str, body: &str) -> (u16, String) {
    http(port, &format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
}

#[test]
fn server_answers_without_a_login() {
    let m = common::model("server", 16);
    let port = free_port();
    let _s = start(&["serve", "-m", m.to_str().unwrap(), "-t", "1", "-c", "128", "--port", &port.to_string()], "serving http://127.0.0.1");
    assert_eq!(http(port, "GET /health HTTP/1.1\r\n\r\n"), (200, r#"{"status":"ok"}"#.into()));
    assert!(http(port, "GET /v1/models HTTP/1.1\r\n\r\n").1.contains("amar-test"));

    let ask = |extra: Value| {
        let mut v = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0});
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        post(port, "/v1/chat/completions", &v.to_string())
    };
    let (code, body) = ask(json!({}));
    assert_eq!(code, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let text = v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 6);

    // Streaming delivers the same text in pieces.
    let (code, body) = ask(json!({"stream": true}));
    assert_eq!(code, 200);
    let events: Vec<&str> = body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
    assert_eq!(events.last(), Some(&"[DONE]"));
    let pieces = events[..events.len() - 1].iter().map(|e| serde_json::from_str::<Value>(e).unwrap());
    let joined: String = pieces.filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(String::from)).collect();
    assert_eq!(joined, text);

    // Several clients at once all get the right answer.
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let v: Value = serde_json::from_str(&ask(json!({})).1).unwrap();
                assert_eq!(v["choices"][0]["message"]["content"], text.as_str());
            });
        }
    });

    for (body, why) in [
        ("{", "invalid JSON"),
        ("{}", "messages must be a list"),
        (r#"{"messages":[{"role":"root","content":"x"}]}"#, "unknown role"),
        (r#"{"messages":[{"role":"user","content":"x"}],"temperature":"hot"}"#, "temperature must be a number"),
    ] {
        let (code, got) = post(port, "/v1/chat/completions", body);
        assert!(code == 400 && got.contains(why), "{code} {got}");
    }
    let (code, got) = post(port, "/v1/completions", &json!({"prompt": "x".repeat(500), "stream": true}).to_string());
    assert!(code == 400 && got.contains("context holds 128"), "{code} {got}");
    assert_eq!(http(port, "GET /nope HTTP/1.1\r\n\r\n").0, 404);
    assert_eq!(http(port, "GET /v1/completions HTTP/1.1\r\n\r\n").0, 405);
    assert_eq!(http(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n").0, 413);
    assert_eq!(http(port, "GET /health HTTP/1.1\r\n\r\n").0, 200, "still alive");
}
