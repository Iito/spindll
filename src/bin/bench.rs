// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Native benchmark client: measures mlx-engine HTTP, spindll HTTP, and spindll gRPC
//! without Python client overhead.
//!
//! Build:  cargo build --release --bin bench --features cli
//! Note:   the spindll binary needs `--features cli,http` (+ `mlx` on Apple Silicon)
//!
//! Standalone:
//!   ./target/release/bench --model mlx-community/Llama-3.2-1B-Instruct-4bit --runs 5
//!
//! Called by bench/run.sh (JSON mode, one phase at a time):
//!   bench --model <m> --phase mlx  --json   # runs mlx-engine HTTP leg
//!   bench --model <m> --phase spin --json   # runs spindll HTTP + gRPC legs
//!
//! Prefill and the cache (bench/RESULTS.md):
//!   bench --model <m> --phase spin-http --prompt-tokens 2000 --turns 3

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, ValueEnum};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use spindll::proto::{spindll_client::SpindllClient, ChatRequest, GenerateParams, Message};
use tokio_stream::StreamExt;

// ── Default prompt pool ───────────────────────────────────────────────────────

const BUILTIN_PROMPTS: &[&str] = &[
    "Explain how transformers work in simple terms.",
    "What are the key differences between Python and Rust?",
    "Write a haiku about machine learning.",
    "Describe the process of photosynthesis.",
];

// ── Long prompts and later turns ──────────────────────────────────────────────

/// Plain prose for --prompt-tokens, repeated to length, so the prompt
/// tokenizes like a real document.
const FILLER: &str = "The history of computing is a story of layers. Early machines \
were wired by hand for a single task, and a new problem meant rewiring the whole machine. \
Stored programs changed that: instructions became data, kept in the same memory as the \
numbers they worked on. Assemblers spared people from writing machine code, compilers \
spared them from thinking in registers, and operating systems let many programs share \
one processor without knowing about each other. Each layer hid the one below it, and \
each made the next one possible. ";

/// What a --turns chat asks after its first message, in order.
const FOLLOW_UPS: &[&str] = &[
    "Summarize that in two sentences.",
    "Which layer mattered most, and why?",
    "Give one example of it in today's computers.",
    "What could the next layer be?",
];

/// About `tokens` tokens of prose for run `run`. The first line is unique to
/// the run and to this process (`nonce`), so no run reuses the cached prefix
/// of another. The length is a guess at five characters a token, about what
/// this prose comes to with Qwen's and Llama's tokenizers: the server's usage
/// gives the real count.
fn long_prompt(nonce: u64, run: u32, tokens: u32) -> String {
    let head = format!("Reference {nonce:x}-{run}. Read the text below, then answer the question after it.\n\n");
    let ask = "\n\nQuestion: how did each layer described above make the next one possible? Answer in detail.";
    let target = (tokens as usize * 5).saturating_sub(head.len() + ask.len());
    let mut body = String::with_capacity(target + FILLER.len());
    while body.len() < target {
        body.push_str(FILLER);
    }
    format!("{head}{body}{ask}")
}

/// Token counts from an OpenAI-style `usage` object: completion, prompt, and
/// the prompt tokens the server reused (`prompt_tokens_details.cached_tokens`).
fn read_usage(usage: &serde_json::Value) -> (Option<u32>, Option<u32>, Option<u32>) {
    let count = |v: &serde_json::Value| v.as_u64().map(|n| n as u32);
    (
        count(&usage["completion_tokens"]),
        count(&usage["prompt_tokens"]),
        count(&usage["prompt_tokens_details"]["cached_tokens"]),
    )
}

/// The prompt tokens the server read, less those it reused, over the time to
/// first token. None without the server's prompt count.
fn prefill_tok_per_sec(r: &RunResult) -> Option<f64> {
    let read = r.prompt_tokens?.saturating_sub(r.cached_tokens.unwrap_or(0));
    (read > 0 && r.ttft_ms > 0.0).then_some(read as f64 / (r.ttft_ms / 1000.0))
}

// ── CLI ───────────────────────────────────────────────────────────────────────

#[derive(Clone, ValueEnum, PartialEq)]
enum Phase {
    /// Benchmark mlx-engine HTTP only
    Mlx,
    /// Benchmark spindll HTTP only (use with a fresh server start for isolation)
    SpinHttp,
    /// Benchmark spindll gRPC only (use with a fresh server start for isolation)
    SpinGrpc,
    /// Benchmark spindll HTTP + gRPC against the same running instance
    Spin,
    /// Benchmark all three (both servers must be running)
    All,
}

#[derive(Parser)]
#[command(about = "Native benchmark client for spindll vs mlx-engine")]
struct Args {
    #[arg(long)]
    model: String,

    /// Single prompt (used as a one-element pool). Ignored when --prompts is set.
    #[arg(long, default_value = "")]
    prompt: String,

    /// Comma-separated prompts to cycle across runs.
    /// Default when neither --prompt nor --prompts is given: 4-prompt built-in pool.
    #[arg(long, value_delimiter = ',')]
    prompts: Vec<String>,

    #[arg(long, default_value_t = 10)]
    runs: u32,

    #[arg(long, default_value_t = 3)]
    warmup: u32,

    #[arg(long, default_value_t = 200)]
    max_tokens: i32,

    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    #[arg(long, default_value_t = 0.95)]
    top_p: f32,

    #[arg(long, default_value_t = 40)]
    top_k: i32,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// mlx-engine HTTP base URL
    #[arg(long, default_value = "http://localhost:1234")]
    url_mlx: String,

    /// spindll HTTP base URL
    #[arg(long, default_value = "http://localhost:8080")]
    url_spin: String,

    /// spindll gRPC host
    #[arg(long, default_value = "localhost")]
    grpc_host: String,

    /// spindll gRPC port
    #[arg(long, default_value_t = 50051)]
    grpc_port: u16,

    /// Which phase to run
    #[arg(long, value_enum, default_value = "all")]
    phase: Phase,

    /// Output JSON to stdout (for bench/run.sh integration)
    #[arg(long)]
    json: bool,

    /// Send each run about this many tokens of prose instead of the prompt
    /// pool, with a first line of its own so no run reuses another's cache.
    /// 0 keeps the pool.
    #[arg(long, default_value_t = 0)]
    prompt_tokens: u32,

    /// Turns per run, over HTTP: each later turn sends the chat so far and a
    /// short question, as a chat client does, so its time to first token
    /// shows what the cache saves.
    #[arg(long, default_value_t = 1)]
    turns: u32,
}

// ── Prompt resolution ─────────────────────────────────────────────────────────

fn resolve_prompts(args: &Args) -> Vec<&str> {
    if !args.prompts.is_empty() {
        args.prompts.iter().map(|s| s.as_str()).collect()
    } else if !args.prompt.is_empty() {
        vec![args.prompt.as_str()]
    } else {
        BUILTIN_PROMPTS.to_vec()
    }
}

fn decode_tok_per_sec(completion_tokens: u32, ttft_ms: f64, total_ms: f64) -> f64 {
    // The first token is generated during the TTFT window, so only
    // completion_tokens - 1 tokens fall inside the decode interval.
    if completion_tokens < 2 {
        return 0.0;
    }
    let decode_ms = total_ms - ttft_ms;
    if decode_ms <= 0.0 {
        return 0.0;
    }
    (completion_tokens - 1) as f64 / (decode_ms / 1000.0)
}

// ── Result types ──────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
struct RunResult {
    ttft_ms: f64,
    completion_tokens: u32,
    total_ms: f64,
    tok_per_sec: f64,
    prompt: String,
    text: String,
    /// The turn of its chat: 1 unless --turns is above 1.
    #[serde(default = "first_turn")]
    turn: u32,
    /// The prompt's tokens, from the server's usage.
    #[serde(default)]
    prompt_tokens: Option<u32>,
    /// The prompt tokens the server reused from its cache, from its usage.
    #[serde(default)]
    cached_tokens: Option<u32>,
}

fn first_turn() -> u32 {
    1
}

#[derive(Serialize)]
struct PhaseOutput {
    /// "mlx-engine", "spindll-http", "spindll-grpc"
    engine: String,
    runs: Vec<RunResult>,
}

#[derive(Serialize)]
struct BenchOutput {
    engines: Vec<PhaseOutput>,
}

// ── HTTP runner ───────────────────────────────────────────────────────────────

/// One streamed chat completion for `messages`, the chat so far.
async fn run_once_http(
    client: &Client,
    url: &str,
    model: &str,
    messages: &[serde_json::Value],
    max_tokens: i32,
    args: &Args,
) -> anyhow::Result<RunResult> {
    let prompt = messages.last().and_then(|m| m["content"].as_str()).unwrap_or_default();
    let payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "stream_options": {"include_usage": true},
    });

    let t_start = Instant::now();
    let mut ttft: Option<f64> = None;
    let mut delta_chunks: u32 = 0;
    let mut tokens_from_usage: Option<u32> = None;
    let mut prompt_tokens: Option<u32> = None;
    let mut cached_tokens: Option<u32> = None;
    let mut text = String::new();

    let resp = client
        .post(format!("{url}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await?
        .error_for_status()?;

    let mut body = resp.bytes_stream();
    let mut buf = String::new();

    while let Some(chunk) = body.next().await {
        buf.push_str(&String::from_utf8_lossy(&chunk?));
        // Process all complete lines in the buffer
        while let Some(newline) = buf.find('\n') {
            let line: String = buf.drain(..=newline).collect();
            let line = line.trim();
            if !line.starts_with("data: ") {
                continue;
            }
            let raw = &line[6..];
            if raw == "[DONE]" {
                break;
            }
            let Ok(chunk): Result<serde_json::Value, _> = serde_json::from_str(raw) else {
                continue;
            };
            if chunk["usage"].is_object() {
                let (completion, prompt, cached) = read_usage(&chunk["usage"]);
                tokens_from_usage = completion.or(tokens_from_usage);
                prompt_tokens = prompt.or(prompt_tokens);
                cached_tokens = cached.or(cached_tokens);
            }
            let content = chunk["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap_or("");
            if !content.is_empty() {
                if ttft.is_none() {
                    ttft = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                }
                delta_chunks += 1;
                text.push_str(content);
            }
        }
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft.unwrap_or(total_ms);
    let completion_tokens = tokens_from_usage.unwrap_or(delta_chunks);
    let tok_per_sec = decode_tok_per_sec(completion_tokens, ttft_ms, total_ms);

    Ok(RunResult {
        ttft_ms,
        completion_tokens,
        total_ms,
        tok_per_sec,
        prompt: prompt.to_string(),
        text,
        turn: 1,
        prompt_tokens,
        cached_tokens,
    })
}

// ── gRPC runner ───────────────────────────────────────────────────────────────

async fn run_once_grpc(
    client: &mut SpindllClient<tonic::transport::Channel>,
    prompt: &str,
    max_tokens: i32,
    args: &Args,
) -> anyhow::Result<RunResult> {
    let request = ChatRequest {
        model: args.model.clone(),
        messages: vec![Message {
            role: "user".to_string(),
            content: prompt.to_string(),
            parts: vec![],
        }],
        params: Some(GenerateParams {
            temperature: Some(args.temperature),
            top_p:       Some(args.top_p),
            top_k:       Some(args.top_k),
            max_tokens:  Some(max_tokens),
            seed:        Some(args.seed),
            stop:        vec![],
        }),
        encryption_key: vec![],
        tools: vec![],
        tool_choice: String::new(),
    };

    let t_start = Instant::now();
    let mut ttft: Option<f64> = None;
    let mut delta_count: u32 = 0;
    let mut tokens_from_usage: Option<u32> = None;
    let mut prompt_tokens: Option<u32> = None;
    let mut cached_tokens: Option<u32> = None;
    let mut text = String::new();

    let mut stream = client.chat(request).await?.into_inner();
    while let Some(resp) = stream.message().await? {
        if !resp.token.is_empty() {
            if ttft.is_none() {
                ttft = Some(t_start.elapsed().as_secs_f64() * 1000.0);
            }
            delta_count += 1;
            text.push_str(&resp.token);
        }
        if resp.done {
            if let Some(usage) = resp.usage {
                if usage.completion_tokens > 0 {
                    tokens_from_usage = Some(usage.completion_tokens as u32);
                }
                if usage.prompt_tokens > 0 {
                    prompt_tokens = Some(usage.prompt_tokens as u32);
                    cached_tokens = Some(usage.cached_tokens.max(0) as u32);
                }
            }
            break;
        }
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft.unwrap_or(total_ms);
    let completion_tokens = tokens_from_usage.unwrap_or(delta_count);
    let tok_per_sec = decode_tok_per_sec(completion_tokens, ttft_ms, total_ms);

    Ok(RunResult {
        ttft_ms,
        completion_tokens,
        total_ms,
        tok_per_sec,
        prompt: prompt.to_string(),
        text,
        turn: 1,
        prompt_tokens,
        cached_tokens,
    })
}

// ── Model pre-load ────────────────────────────────────────────────────────────

/// Ensure the model is resident in spindll before benchmark runs start.
/// mlx-engine (lm-studio) always has the model pre-loaded; calling this levels
/// the playing field so warmup runs measure pure inference, not model loading.
async fn preload_model(client: &Client, url: &str, model: &str) -> anyhow::Result<()> {
    eprint!("  [spindll] loading model '{model}' ...");
    let resp = client
        .post(format!("{url}/load"))
        .json(&serde_json::json!({ "model": model }))
        .timeout(std::time::Duration::from_secs(300))
        .send()
        .await?
        .error_for_status()?;
    let body: serde_json::Value = resp.json().await?;
    if body["already_loaded"].as_bool().unwrap_or(false) {
        eprintln!(" already loaded");
    } else {
        eprintln!(" done");
    }
    Ok(())
}

// ── Run loop ──────────────────────────────────────────────────────────────────

async fn bench_http(
    label: &str,
    client: &Client,
    url: &str,
    model: &str,
    prompts: &[&str],
    max_tokens: i32,
    args: &Args,
) -> anyhow::Result<Vec<RunResult>> {
    let nonce = run_nonce();
    let mut results = Vec::new();
    for i in 0..(args.warmup + args.runs) {
        let is_warmup = i < args.warmup;
        let run_num = if is_warmup { i + 1 } else { i - args.warmup + 1 };
        let total = if is_warmup { args.warmup } else { args.runs };
        let tag = if is_warmup { format!("warmup {run_num}/{total}") } else { format!("run {run_num}/{total}") };
        let mut messages = vec![serde_json::json!({"role": "user", "content": first_message(args, prompts, nonce, i)})];
        for turn in 1..=args.turns.max(1) {
            if turn > 1 {
                let question = FOLLOW_UPS[(turn as usize - 2) % FOLLOW_UPS.len()];
                messages.push(serde_json::json!({"role": "user", "content": question}));
            }
            let at = if args.turns > 1 { format!("{tag} turn {turn}") } else { tag.clone() };
            eprint!("  [{label}] {at} ...");
            match run_once_http(client, url, model, &messages, max_tokens, args).await {
                Ok(mut r) => {
                    r.turn = turn;
                    let cached = match (r.prompt_tokens, r.cached_tokens) {
                        (Some(p), Some(c)) => format!("  cached {c}/{p}"),
                        (Some(p), None) => format!("  prompt {p}"),
                        _ => String::new(),
                    };
                    eprintln!(" {:.1} tok/s  TTFT {:.0} ms{cached}", r.tok_per_sec, r.ttft_ms);
                    messages.push(serde_json::json!({"role": "assistant", "content": r.text}));
                    if !is_warmup { results.push(r); }
                }
                Err(e) => {
                    eprintln!(" ERROR: {e}");
                    return Err(e.context(format!("{label} {at} failed")));
                }
            }
        }
    }
    Ok(results)
}

/// Run `i`'s first message: a long prompt with --prompt-tokens, else the pool's.
fn first_message(args: &Args, prompts: &[&str], nonce: u64, i: u32) -> String {
    if args.prompt_tokens > 0 {
        long_prompt(nonce, i, args.prompt_tokens)
    } else {
        prompts[i as usize % prompts.len()].to_string()
    }
}

/// Differs between runs of this binary, so a server that stays up between
/// them can't reuse a long prompt from the last one.
fn run_nonce() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

async fn bench_grpc(
    client: &mut SpindllClient<tonic::transport::Channel>,
    prompts: &[&str],
    max_tokens: i32,
    args: &Args,
) -> anyhow::Result<Vec<RunResult>> {
    let nonce = run_nonce();
    let mut results = Vec::new();
    for i in 0..(args.warmup + args.runs) {
        let is_warmup = i < args.warmup;
        let run_num = if is_warmup { i + 1 } else { i - args.warmup + 1 };
        let total = if is_warmup { args.warmup } else { args.runs };
        let tag = if is_warmup { format!("warmup {run_num}/{total}") } else { format!("run {run_num}/{total}") };
        let prompt = first_message(args, prompts, nonce, i);
        eprint!("  [spindll-grpc] {tag} ...");
        match run_once_grpc(client, &prompt, max_tokens, args).await {
            Ok(r) => {
                eprintln!(" {:.1} tok/s  TTFT {:.0} ms", r.tok_per_sec, r.ttft_ms);
                if !is_warmup { results.push(r); }
            }
            Err(e) => {
                eprintln!(" ERROR: {e}");
                return Err(e.context(format!("spindll-grpc {tag} failed")));
            }
        }
    }
    Ok(results)
}

// ── Stats + table ─────────────────────────────────────────────────────────────

fn stats(values: &[f64]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    let median = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    (mean, median, v[0], v[n - 1])
}

/// Rows for the tables: one per engine, or with --turns one for its first
/// turns and one for the later turns, which reuse the cache.
fn table_rows(engines: &[PhaseOutput]) -> Vec<(String, Vec<&RunResult>)> {
    let mut rows = Vec::new();
    for e in engines {
        if e.runs.iter().any(|r| r.turn > 1) {
            rows.push((format!("{} t1", e.engine), e.runs.iter().filter(|r| r.turn <= 1).collect()));
            rows.push((format!("{} t2+", e.engine), e.runs.iter().filter(|r| r.turn > 1).collect()));
        } else {
            rows.push((e.engine.clone(), e.runs.iter().collect()));
        }
    }
    rows
}

type Field = fn(&RunResult) -> Option<f64>;

fn print_table(engines: &[PhaseOutput]) {
    let sep = "─".repeat(78);
    let rows = table_rows(engines);
    let tables: [(&str, &str, Field); 6] = [
        ("TTFT (ms)", " ms", |r| Some(r.ttft_ms)),
        ("Tok/s", "   ", |r| Some(r.tok_per_sec)),
        ("Total (ms)", " ms", |r| Some(r.total_ms)),
        // A later turn reads only what is new, so its rate is no prefill speed.
        ("Prefill (tok/s), first turns", "   ", |r| if r.turn <= 1 { prefill_tok_per_sec(r) } else { None }),
        ("Prompt tokens", "   ", |r| r.prompt_tokens.map(f64::from)),
        ("Cached tokens", "   ", |r| r.cached_tokens.map(f64::from)),
    ];
    for (title, unit, field) in tables {
        let lines: Vec<(&str, Vec<f64>)> = rows
            .iter()
            .map(|(label, runs)| (label.as_str(), runs.iter().filter_map(|r| field(r)).collect::<Vec<f64>>()))
            .filter(|(_, vals)| !vals.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        println!("\n  {title}");
        println!("  {:16}  {:>10}  {:>10}  {:>10}  {:>10}", "Engine", "mean", "median", "min", "max");
        println!("  {}", "─".repeat(74));
        for (label, vals) in lines {
            let (mean, median, min, max) = stats(&vals);
            println!("  {label:<16}  {mean:>9.1}{unit}  {median:>9.1}{unit}  {min:>9.1}{unit}  {max:>9.1}{unit}");
        }
    }

    // Deltas
    if engines.len() >= 2 {
        println!("\n{sep}");
        println!("  Deltas (mean) — lower TTFT/total is better, higher tok/s is better");
        println!("{sep}");
        let pairs: Vec<(&str, usize, usize)> = match engines.len() {
            2 => vec![(&engines[1].engine, 1, 0)],
            _ => vec![
                (&engines[1].engine, 1, 0),
                (&engines[2].engine, 2, 0),
                ("spindll-grpc vs spindll-http", 2, 1),
            ],
        };
        for (label, a, b) in pairs {
            let pct = |fa: f64, fb: f64| -> String {
                if fb == 0.0 { return "n/a".to_string(); }
                let d = (fa - fb) / fb * 100.0;
                format!("{}{:.1}%", if d >= 0.0 { "+" } else { "" }, d)
            };
            let (ea, eb) = (&engines[a], &engines[b]);
            let ttft_a = stats(&ea.runs.iter().map(|r| r.ttft_ms).collect::<Vec<_>>()).0;
            let ttft_b = stats(&eb.runs.iter().map(|r| r.ttft_ms).collect::<Vec<_>>()).0;
            let tps_a  = stats(&ea.runs.iter().map(|r| r.tok_per_sec).collect::<Vec<_>>()).0;
            let tps_b  = stats(&eb.runs.iter().map(|r| r.tok_per_sec).collect::<Vec<_>>()).0;
            let tot_a  = stats(&ea.runs.iter().map(|r| r.total_ms).collect::<Vec<_>>()).0;
            let tot_b  = stats(&eb.runs.iter().map(|r| r.total_ms).collect::<Vec<_>>()).0;
            println!("  {label:<38}  TTFT {:>8}  tok/s {:>8}  total {:>8}",
                     pct(ttft_a, ttft_b), pct(tps_a, tps_b), pct(tot_a, tot_b));
        }
        println!("{sep}");
    }
}

// ── main ──────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        args.top_k == 40,
        "bench requires --top-k=40: the HTTP benchmark path cannot override top_k, so non-default values would make protocol comparisons invalid"
    );
    anyhow::ensure!(
        args.turns <= 1 || matches!(args.phase, Phase::Mlx | Phase::SpinHttp),
        "--turns runs over HTTP only: pass --phase spin-http (or mlx)"
    );
    let http = Client::new();
    let mut output = BenchOutput { engines: vec![] };
    let prompts = resolve_prompts(&args);

    if args.phase == Phase::Mlx || args.phase == Phase::All {
        let results = bench_http("mlx-engine", &http, &args.url_mlx, &args.model, &prompts, args.max_tokens, &args).await?;
        output.engines.push(PhaseOutput { engine: "mlx-engine".to_string(), runs: results });
    }

    if args.phase == Phase::SpinHttp || args.phase == Phase::Spin || args.phase == Phase::All {
        if let Err(e) = preload_model(&http, &args.url_spin, &args.model).await {
            eprintln!("  [spindll] preload warning: {e} — continuing anyway");
        }
        let http_results = bench_http("spindll-http", &http, &args.url_spin, &args.model, &prompts, args.max_tokens, &args).await?;
        output.engines.push(PhaseOutput { engine: "spindll-http".to_string(), runs: http_results });
    }

    if args.phase == Phase::SpinGrpc || args.phase == Phase::Spin || args.phase == Phase::All {
        if let Err(e) = preload_model(&http, &args.url_spin, &args.model).await {
            eprintln!("  [spindll] preload warning: {e} — continuing anyway");
        }
        let grpc_endpoint = format!("http://{}:{}", args.grpc_host, args.grpc_port);
        let mut grpc = SpindllClient::connect(grpc_endpoint).await
            .map_err(|e| anyhow::anyhow!("gRPC connect failed: {e}"))?;
        let grpc_results = bench_grpc(&mut grpc, &prompts, args.max_tokens, &args).await?;
        output.engines.push(PhaseOutput { engine: "spindll-grpc".to_string(), runs: grpc_results });
    }

    if args.json {
        println!("{}", serde_json::to_string(&output)?);
    } else {
        print_table(&output.engines);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(turn: u32, ttft_ms: f64, prompt_tokens: Option<u32>, cached_tokens: Option<u32>) -> RunResult {
        RunResult {
            ttft_ms,
            completion_tokens: 200,
            total_ms: ttft_ms + 1000.0,
            tok_per_sec: 199.0,
            prompt: String::new(),
            text: String::new(),
            turn,
            prompt_tokens,
            cached_tokens,
        }
    }

    #[test]
    fn long_prompts_part_at_the_first_line_and_reach_their_length() {
        let a = long_prompt(7, 1, 2000);
        let b = long_prompt(7, 2, 2000);
        let first_line = a.lines().next().unwrap();
        let shared = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
        assert!(shared < first_line.len(), "runs share more than part of their first line");
        assert_ne!(long_prompt(8, 1, 2000), a, "another process repeats this one's prompt");
        assert!((10000..10000 + FILLER.len()).contains(&a.len()), "{} characters", a.len());
        assert!(a.ends_with("Answer in detail."));
    }

    #[test]
    fn reads_reused_tokens_from_usage() {
        let usage = serde_json::json!({
            "prompt_tokens": 2100,
            "completion_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 2048},
        });
        assert_eq!(read_usage(&usage), (Some(200), Some(2100), Some(2048)));
        assert_eq!(read_usage(&serde_json::json!({"completion_tokens": 5})), (Some(5), None, None));
    }

    #[test]
    fn prefill_counts_only_the_tokens_read() {
        // 2,000 tokens, 48 of them reused: 1,952 read in 976 ms.
        let r = run(1, 976.0, Some(2000), Some(48));
        assert!((prefill_tok_per_sec(&r).unwrap() - 2000.0).abs() < 1e-9);
        assert_eq!(prefill_tok_per_sec(&run(1, 976.0, None, None)), None);
        assert_eq!(prefill_tok_per_sec(&run(1, 976.0, Some(48), Some(48))), None);
    }

    #[test]
    fn later_turns_get_a_row_of_their_own() {
        let chat = PhaseOutput {
            engine: "spindll-http".into(),
            runs: vec![run(1, 900.0, None, None), run(2, 30.0, None, None), run(3, 35.0, None, None)],
        };
        let single = PhaseOutput { engine: "spindll-grpc".into(), runs: vec![run(1, 900.0, None, None)] };
        let engines = [chat, single];
        let rows = table_rows(&engines);
        let shape: Vec<(&str, usize)> = rows.iter().map(|(label, runs)| (label.as_str(), runs.len())).collect();
        assert_eq!(shape, [("spindll-http t1", 1), ("spindll-http t2+", 2), ("spindll-grpc", 1)]);
    }

    #[test]
    fn median_of_an_even_count_is_the_middle_pair_s_mean() {
        assert_eq!(stats(&[4.0, 1.0, 3.0, 2.0]), (2.5, 2.5, 1.0, 4.0));
    }
}
