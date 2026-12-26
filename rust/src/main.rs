use amar_cluster::{
    chat::{Message, Template},
    engine::{Engine, Finish},
    gguf::Gguf,
    model::Model,
    ring::{self, Head, Plan},
    sampler::Sampling,
    server::{serve, Server},
    tokenizer::{Token, Tokenizer},
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::{
    collections::HashMap,
    io::{BufRead, Write},
    net::TcpListener,
    path::Path,
    str::FromStr,
    sync::{Arc, Mutex},
    time::Instant,
};

const HELP: &str = "\
Amar-cluster: run large language models across several everyday devices

USAGE: amar-cluster <command> -m <model.gguf> [options]

COMMANDS
  run        Continue the text given with -p
  chat       Talk to the model in the terminal
  serve      Start an HTTP server with OpenAI-style endpoints
  worker     Lend this device's processor and memory to a head device
  info       Describe a model file
  tokenize   Show the token ids of the text given with -p
  eval       Show the ten likeliest next tokens after -p and their scores

OPTIONS
  -m, --model FILE        GGUF model (every device needs its own copy)
  -p, --prompt TEXT       Prompt; --prompt-file FILE reads it from a file
      --special           Recognise control tokens such as <|im_end|> in the prompt
      --system TEXT       System message for chat
  -n, --max-tokens N      Most tokens to generate (default 256; chat and serve: no limit)
  -c, --ctx N             Context size in tokens (default 4096 or the model's limit)
  -t, --threads N         Compute threads (default: half the logical processors)
      --temp X            Randomness, 0 = always the likeliest token (default 0.8)
      --top-k N, --top-p X, --repeat-penalty X, --seed N
      --host H, --port P  Where serve listens (default 127.0.0.1:8080)

SEVERAL DEVICES
  Workers:  amar-cluster worker -m FILE --listen 0.0.0.0:9000 --next <next device>:9000
  Head:     run, chat or serve with --listen 0.0.0.0:9000 --next <first worker>:9000
            and --devices N (even split) or --layers 10,18 (head first)
  The last worker's --next is the head. Links between devices have no password or
  encryption, so use them only on a network you trust.
";

struct Args(HashMap<String, String>);

impl Args {
    fn parse(words: impl Iterator<Item = String>) -> Result<Self> {
        let known = [
            "model", "prompt", "prompt-file", "system", "max-tokens", "ctx", "threads", "temp", "top-k", "top-p",
            "repeat-penalty", "seed", "host", "port", "listen", "next", "devices", "layers",
        ];
        let mut map = HashMap::new();
        let mut words = words;
        while let Some(w) = words.next() {
            let name = match w.as_str() {
                "-m" => "model",
                "-p" => "prompt",
                "-n" => "max-tokens",
                "-c" => "ctx",
                "-t" => "threads",
                "--special" => {
                    map.insert("special".into(), String::new());
                    continue;
                }
                w => w.strip_prefix("--").filter(|n| known.contains(n)).ok_or_else(|| anyhow!("unknown option {w:?} (see --help)"))?,
            };
            let v = words.next().ok_or_else(|| anyhow!("{w} needs a value"))?;
            map.insert(name.to_string(), v);
        }
        Ok(Self(map))
    }
    fn str(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(String::as_str)
    }
    fn need(&self, k: &str) -> Result<&str> {
        self.str(k).ok_or_else(|| anyhow!("--{k} is required (see --help)"))
    }
    fn get<T: FromStr>(&self, k: &str) -> Result<Option<T>> {
        self.str(k).map(|v| v.parse().map_err(|_| anyhow!("--{k}: bad value {v:?}"))).transpose()
    }
    fn prompt(&self) -> Result<String> {
        match self.str("prompt-file") {
            Some(f) => std::fs::read_to_string(f).with_context(|| format!("cannot read {f}")),
            None => Ok(self.need("prompt")?.to_string()),
        }
    }
    fn threads(&self) -> Result<usize> {
        let auto = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
        let n = self.get("threads")?.unwrap_or(auto);
        ensure!((1..=256).contains(&n), "--threads must be 1 to 256");
        Ok(n)
    }
    fn sampling(&self) -> Result<Sampling> {
        let d = Sampling::default();
        let s = Sampling {
            temperature: self.get("temp")?.unwrap_or(d.temperature),
            top_k: self.get("top-k")?.unwrap_or(d.top_k),
            top_p: self.get("top-p")?.unwrap_or(d.top_p),
            repeat_penalty: self.get("repeat-penalty")?.unwrap_or(d.repeat_penalty),
            seed: self.get("seed")?.unwrap_or(d.seed),
        };
        ensure!(s.temperature >= 0.0 && s.top_p >= 0.0 && s.repeat_penalty > 0.0, "sampling values must be positive");
        Ok(s)
    }
}

fn encode(tok: &Tokenizer, a: &Args) -> Result<Vec<Token>> {
    let mut p: Vec<Token> = tok.bos.filter(|_| tok.add_bos).into_iter().collect();
    p.extend(tok.encode(&a.prompt()?, a.str("special").is_some()));
    Ok(p)
}

fn engine(a: &Args, g: Arc<Gguf>, tok: Arc<Tokenizer>) -> Result<Engine> {
    let limit = Model::new(g.clone(), 1)?.cfg.n_ctx_train;
    let n_ctx = a.get("ctx")?.unwrap_or(limit.min(4096));
    let mut e = Engine::new(g, tok, a.threads()?, n_ctx)?;
    if let Some(next) = a.str("next") {
        let plan = match (a.str("layers"), a.get("devices")?) {
            (Some(l), _) => {
                let w = l.split(',').map(|x| x.trim().parse()).collect::<Result<Vec<usize>, _>>();
                Plan::new(w.map_err(|_| anyhow!("--layers must look like 10,18"))?, e.n_layer())?
            }
            (None, Some(n)) => Plan::even(n, e.n_layer())?,
            _ => bail!("with --next, also give --devices or --layers"),
        };
        ensure!(plan.devices() > 1, "a ring needs at least two devices");
        eprintln!("waiting for {} other device(s)...", plan.devices() - 1);
        e.join(Head::new(a.need("listen")?, next.to_string(), plan)?)?;
        eprintln!("ring connected");
    }
    Ok(e)
}

fn show(t: &str) -> bool {
    let mut o = std::io::stdout();
    o.write_all(t.as_bytes()).and_then(|_| o.flush()).is_ok()
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut words = std::env::args().skip(1);
    let cmd = words.next().unwrap_or_else(|| "--help".into());
    if matches!(cmd.as_str(), "--help" | "-h" | "help") {
        print!("{HELP}");
        return Ok(());
    }
    ensure!(
        ["run", "chat", "serve", "worker", "info", "tokenize", "eval"].contains(&cmd.as_str()),
        "unknown command {cmd:?} (see --help)"
    );
    let rest: Vec<String> = words.collect();
    if rest.iter().any(|w| w == "--help" || w == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let a = Args::parse(rest.into_iter())?;
    let g = Arc::new(Gguf::open(Path::new(a.need("model")?))?);

    if cmd == "worker" {
        let mut model = Model::new(g.clone(), a.threads()?)?;
        let (listen, next) = (a.need("listen")?, a.need("next")?);
        let l = TcpListener::bind(listen).with_context(|| format!("cannot listen on {listen}"))?;
        eprintln!("worker ready on {}", l.local_addr()?);
        return ring::work(l, next, &g, &mut model);
    }
    let tok = Arc::new(Tokenizer::new(&g)?);
    match cmd.as_str() {
        "info" => {
            let c = Model::new(g.clone(), 1)?.cfg;
            println!("{} ({})", c.name, c.arch);
            println!("layers {}, width {}, vocabulary {}, context {}", c.n_layer, c.n_embd, c.n_vocab, c.n_ctx_train);
            println!("chat format: {}", Template::detect(&g, &tok).map_or("unknown".into(), |t| format!("{t:?}")));
        }
        "tokenize" => {
            let ids: Vec<String> = encode(&tok, &a)?.iter().map(|t| t.to_string()).collect();
            println!("{}", ids.join(" "));
        }
        "eval" => {
            let prompt = encode(&tok, &a)?;
            let mut s: Vec<(usize, f32)> = engine(&a, g, tok)?.scores(&prompt)?.into_iter().enumerate().collect();
            s.sort_by(|x, y| y.1.total_cmp(&x.1));
            println!("{}", s[..s.len().min(10)].iter().map(|(i, v)| format!("{i}:{v:.4}")).collect::<Vec<_>>().join(" "));
        }
        "run" => {
            let prompt = encode(&tok, &a)?;
            ensure!(!prompt.is_empty(), "the prompt is empty");
            let mut e = engine(&a, g, tok)?;
            let max = a.get("max-tokens")?.unwrap_or(256);
            let mut first = None;
            let start = Instant::now();
            let o = e.generate(&prompt, max, a.sampling()?, &[], &mut |t| {
                first.get_or_insert_with(Instant::now);
                show(t)
            })?;
            println!();
            if let Some(f) = first.filter(|_| o.tokens > 1) {
                let speed = (o.tokens - 1) as f64 / f.elapsed().as_secs_f64();
                eprintln!("[prompt {} tokens in {:.2?}; {} tokens at {speed:.1}/s]", prompt.len(), f - start, o.tokens);
            }
        }
        "chat" => {
            let template = Template::detect(&g, &tok)?;
            let mut e = engine(&a, g, tok.clone())?;
            let mut talk: Vec<Message> = Vec::new();
            if let Some(s) = a.str("system") {
                talk.push(Message { role: "system".into(), content: s.into() });
            }
            eprintln!("Type a message and press Enter; /quit leaves.");
            let mut lines = std::io::stdin().lock().lines();
            loop {
                show("\n> ");
                let Some(line) = lines.next().transpose()? else { break };
                match line.trim() {
                    "" => continue,
                    "/quit" | "/exit" => break,
                    _ => {}
                }
                talk.push(Message { role: "user".into(), content: line });
                let mut reply = String::new();
                let prompt = template.prompt(&tok, &talk)?;
                let o = e.generate(&prompt, a.get("max-tokens")?.unwrap_or(usize::MAX), a.sampling()?, &[], &mut |t| {
                    reply.push_str(t);
                    show(t)
                })?;
                println!();
                if o.finish == Finish::Length {
                    eprintln!("[reply cut off by the token limit]");
                }
                talk.push(Message { role: "assistant".into(), content: reply });
            }
        }
        "serve" => {
            let host = a.str("host").unwrap_or("127.0.0.1");
            let port: u16 = a.get("port")?.unwrap_or(8080);
            let l = TcpListener::bind((host, port)).with_context(|| format!("cannot listen on {host}:{port}"))?;
            let template = Template::detect(&g, &tok).ok();
            let file = Path::new(a.need("model")?).file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let e = engine(&a, g, tok.clone())?;
            let addr = l.local_addr()?;
            if !addr.ip().is_loopback() {
                eprintln!("warning: there is no password; anyone who can reach {addr} can use this model");
            }
            eprintln!("serving http://{addr}/v1");
            serve(l, Server { engine: Mutex::new(e), tok, template, model: file })?;
        }
        _ => unreachable!(),
    }
    Ok(())
}
