// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use clap::{Parser, Subcommand};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

/// Spindll — a Rust-native GGUF inference engine.
#[derive(Parser)]
#[command(name = "spindll", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Pull a model (e.g. "llama3.1:8b" or "TheBloke/Llama-3-8B-GGUF")
    Pull {
        /// Model name — Ollama format (llama3.1:8b) or HuggingFace (owner/model)
        model: String,

        /// Quantization filter (HuggingFace GGUF or MLX quant like "4bit")
        #[arg(long)]
        quant: Option<String>,

        /// Force GGUF format (skip MLX resolution on Apple Silicon)
        #[arg(long, conflicts_with = "mlx")]
        gguf: bool,

        /// Force MLX format (error if no MLX equivalent found)
        #[arg(long, conflicts_with = "gguf")]
        mlx: bool,
    },

    /// List local models
    #[command(visible_alias = "ls")]
    List,

    /// Delete a local model
    #[command(visible_alias = "remove")]
    Rm {
        /// Model name to delete
        model: String,

        /// Skip confirmation prompts when removing externally-imported models
        #[arg(long)]
        purge: bool,
    },

    /// Load a model into memory on the running server
    Load {
        /// Model name (any form `spindll list` prints)
        model: String,

        /// Eviction priority: low, normal or high. A load never evicts a
        /// model of a higher priority than its own
        #[arg(long, default_value = "normal")]
        priority: spindll::engine::EvictionPriority,

        /// gRPC port of the running server (default: from the server lockfile)
        #[arg(long)]
        port: Option<u16>,

        /// Address of the running server, with --port [default: 127.0.0.1]
        #[arg(long, requires = "port")]
        host: Option<IpAddr>,
    },

    /// Unload a model from memory on the running server (keeps it on disk)
    Unload {
        /// Model name (any form `spindll list` prints)
        model: String,

        /// gRPC port of the running server (default: from the server lockfile)
        #[arg(long)]
        port: Option<u16>,

        /// Address of the running server, with --port [default: 127.0.0.1]
        #[arg(long, requires = "port")]
        host: Option<IpAddr>,
    },

    /// Start the gRPC server (models loaded dynamically via Load RPC)
    Serve {
        /// Model to load immediately after the server starts (optional)
        model: Option<String>,

        /// Port to listen on
        #[arg(long, default_value = "50051")]
        port: u16,

        /// Address to listen on, for gRPC and HTTP (0.0.0.0 = all interfaces)
        ///
        /// The default keeps the server on this machine. The API has no
        /// authentication, so only open it to a network you trust.
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,

        /// A web page origin allowed to call the HTTP API, on top of local pages
        /// (repeatable), e.g. https://ui.example.com:3000. `*` allows every site.
        #[arg(long = "cors-origin", value_name = "ORIGIN")]
        cors_origins: Vec<String>,

        /// A host name the HTTP API answers on top of local ones (repeatable),
        /// such as the name a reverse proxy forwards. Not needed with --host.
        #[arg(long = "allow-host", value_name = "NAME")]
        allow_hosts: Vec<String>,

        /// Default context size for loaded models
        #[arg(long, default_value = "2048")]
        ctx_size: u32,

        /// Default GPU layers (omit to auto-detect)
        #[arg(long)]
        gpu_layers: Option<u32>,

        /// Eviction priority of the model given to preload: low, normal or
        /// high. A load never evicts a model of a higher priority than its own
        #[arg(long, default_value = "normal", requires = "model")]
        priority: spindll::engine::EvictionPriority,

        /// Memory budget for loaded models (e.g. "8G", omit for what a model can take before the system swaps)
        #[arg(long)]
        budget: Option<String>,

        /// Disk KV cache size for prompt prefixes (e.g. "2G", default 3G)
        #[arg(long, conflicts_with = "no_kv_cache")]
        kv_cache: Option<String>,

        /// Disable disk KV cache
        #[arg(long, conflicts_with = "kv_cache")]
        no_kv_cache: bool,

        /// In-memory KV cache budget. GGUF models keep saved prompts and set-aside conversations in it, found by their longest shared prefix; MLX models give their own prefix cache the same budget.
        #[arg(long, conflicts_with = "no_kv_ram_cache")]
        kv_ram_cache: Option<String>,

        /// Disable the in-memory KV state cache
        #[arg(long, conflicts_with = "kv_ram_cache")]
        no_kv_ram_cache: bool,

        /// Don't keep GGUF models' llama.cpp contexts between requests. By
        /// default each GGUF model keeps one, and a request reuses the longest
        /// prompt prefix it shares with the request before, so a chat reads
        /// only its new turn.
        #[arg(long)]
        no_prefix_reuse: bool,

        /// KV cache compression for MLX models, e.g. turbo8v3 (TurboQuant: 8-bit keys,
        /// 3-bit values) or turbo0v4. GGUF models are unaffected. Default: f16
        #[arg(long)]
        kv_scheme: Option<String>,

        /// Concurrent sequence slots per model for batch scheduling (0 = disabled). Each slot holds --ctx-size tokens, so the model's KV cache grows with the slots
        #[arg(long, default_value = "0")]
        batch_slots: usize,

        /// RAM cache for recently-evicted models (e.g. --ram-cache=8G, default 4G when enabled)
        ///
        /// `require_equals` keeps the optional value from swallowing the
        /// positional model name: without it `serve --ram-cache mymodel`
        /// parses the model as the cache size and preloads nothing.
        #[arg(long, require_equals = true)]
        ram_cache: Option<Option<String>>,

        /// HTTP/SSE server port (requires --features http, 0 = disabled)
        #[arg(long, default_value = "8080")]
        http_port: u16,
    },

    /// One-shot inference (no server needed)
    Run {
        /// Model to use
        model: String,

        /// Prompt text
        prompt: String,

        /// System prompt (default: "You are a helpful assistant.")
        #[arg(long)]
        system: Option<String>,

        /// Max tokens to generate (default: 512 from library)
        #[arg(long)]
        max_tokens: Option<u32>,

        /// Context size for the model (default 2048)
        #[arg(long, default_value = "2048")]
        ctx_size: u32,

        /// Memory budget (e.g. "8G", omit=RAM usable without swap, "0"=total RAM)
        #[arg(long)]
        budget: Option<String>,

        /// Enable KV cache for prompt prefixes (e.g. "2G", default 3G when enabled)
        #[arg(long)]
        kv_cache: Option<Option<String>>,

        /// KV cache compression for MLX models, e.g. turbo8v3 or turbo0v4 (see `serve --help`)
        #[arg(long)]
        kv_scheme: Option<String>,

        /// Path to an image file to include with the prompt (requires vision model)
        #[cfg(feature = "vision")]
        #[arg(long)]
        image: Option<std::path::PathBuf>,

        /// Path to the multimodal projector GGUF (auto-detected if omitted)
        #[cfg(feature = "vision")]
        #[arg(long)]
        mmproj: Option<std::path::PathBuf>,
    },

    /// Benchmark one or two models (GGUF vs GGUF, MLX vs MLX, or mixed)
    #[cfg(feature = "bench")]
    Bench {
        /// Model to benchmark
        model: String,

        /// Optional second model to compare against (any format)
        against: Option<String>,

        /// Number of measured runs (plus 1 warmup)
        #[arg(long, default_value = "3")]
        runs: u32,

        /// Max tokens to generate per run
        #[arg(long, default_value = "100")]
        max_tokens: u32,

        /// KV cache context size for GGUF models (MLX handles context dynamically)
        #[arg(long, default_value = "2048")]
        ctx_size: u32,

        /// Prompt to use for all runs
        #[arg(long)]
        prompt: Option<String>,

        /// Output JSON instead of a table
        #[arg(long)]
        json: bool,
    },

    /// Import models from Ollama, HuggingFace cache, or local file
    Import {
        /// Path to a GGUF or MLX model to import
        path: Option<String>,

        /// Import from local Ollama cache
        #[arg(long)]
        from_ollama: bool,

        /// Import from local HuggingFace cache
        #[arg(long)]
        from_hf: bool,
    },

    /// Search for models across HuggingFace and Ollama
    Search {
        /// Search query (e.g. "qwen2.5", "llama 8b", "codestral")
        query: String,

        /// Maximum results to show
        #[arg(long, default_value = "20")]
        limit: usize,

        /// Filter by format
        #[arg(long, value_parser = ["gguf", "mlx"])]
        format: Option<String>,

        /// Sort order (default: hardware-aware ranking)
        #[arg(long, value_parser = ["downloads", "size", "name"])]
        sort: Option<String>,
    },

    /// Show server status
    Status {
        /// Port of the running server (auto-detected from lockfile if omitted)
        #[arg(long)]
        port: Option<u16>,

        /// Address of the running server, with --port [default: 127.0.0.1]
        #[arg(long, requires = "port")]
        host: Option<IpAddr>,
    },
}

/// gRPC address for the client subcommands: an explicit port, on `--host` or
/// else loopback, or the running server's lockfile.
///
/// The lockfile is read only when no flag was given — reading it unlinks a
/// stale entry as a side effect, which a command told exactly where to connect
/// has no business triggering. There is deliberately no default port: guessing
/// one sends a mutating request at whatever else happens to be listening.
fn server_grpc_addr(host: Option<IpAddr>, port: Option<u16>) -> anyhow::Result<SocketAddr> {
    if let Some(p) = port {
        return Ok(SocketAddr::new(host.unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST)), p));
    }
    match spindll::lockfile::Lockfile::read() {
        Some(lock) => Ok(SocketAddr::new(lock.connect_host(), lock.grpc_port)),
        None => anyhow::bail!("no running server found (no lockfile); specify --port"),
    }
}

/// Connect to a running server's gRPC endpoint.
///
/// gRPC rather than HTTP because the service is compiled into every build,
/// while `http` is optional: `spindll load` has to work on a `--features cli`
/// binary and on a server started with `--http-port 0`. It also gets a typed
/// response, so a stranger answering on the port fails the handshake instead of
/// being mistaken for success.
async fn connect_server(
    addr: SocketAddr,
) -> anyhow::Result<spindll::proto::spindll_client::SpindllClient<tonic::transport::Channel>> {
    spindll::proto::spindll_client::SpindllClient::connect(format!("http://{addr}"))
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "cannot reach a spindll server on {addr} — \
                 start one with `spindll serve` ({e})"
            )
        })
}

/// The KV scheme `--kv-scheme` asks for. `f16`, the documented default, is
/// the uncompressed cache, so it means no scheme rather than an unknown name.
fn requested_kv_scheme(arg: Option<&str>) -> Option<&str> {
    arg.filter(|s| !s.eq_ignore_ascii_case("f16"))
}

/// Apply `--kv-scheme` before any model loads. Only MLX generation reads it.
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
fn apply_kv_scheme(scheme: Option<&str>) -> anyhow::Result<()> {
    let Some(scheme) = scheme else { return Ok(()) };
    spindll::backend::mlx_swift::set_kv_scheme(Some(scheme))?;
    println!("kv scheme (MLX models): {scheme}");
    Ok(())
}

/// Without the MLX backend nothing would read `--kv-scheme`, so refuse it
/// instead of silently ignoring it.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "mlx")))]
fn apply_kv_scheme(scheme: Option<&str>) -> anyhow::Result<()> {
    match scheme {
        None => Ok(()),
        Some(s) => anyhow::bail!(
            "--kv-scheme {s} needs the MLX backend (Apple Silicon, built with --features mlx)"
        ),
    }
}

/// The disk KV cache's size when `--kv-cache` gives none. Behind the 512 MB
/// in-memory tier it keeps ten chats that each opened with 2,000 tokens on
/// an 8B model, about 250 MiB of KV each; at 2 GB the oldest of ten fell out.
const DEFAULT_KV_CACHE_BYTES: u64 = 3 * 1_073_741_824;

/// The disk KV cache's size in bytes, from `--kv-cache` if it gives one.
fn kv_cache_bytes(size: Option<&str>) -> u64 {
    size.map(|s| parse_size_bytes(Some(s))).unwrap_or(DEFAULT_KV_CACHE_BYTES)
}

/// Parse a human-readable size like "2G", "512M" into bytes. Defaults to 2GB.
fn parse_size_bytes(s: Option<&str>) -> u64 {
    const DEFAULT: u64 = 2 * 1_073_741_824; // 2 GB
    let s = match s {
        Some(s) => s.trim(),
        None => return DEFAULT,
    };
    if s.is_empty() {
        return DEFAULT;
    }

    let (num, mult) = if s.ends_with('G') || s.ends_with('g') {
        (&s[..s.len() - 1], 1_073_741_824u64)
    } else if s.ends_with('M') || s.ends_with('m') {
        (&s[..s.len() - 1], 1_048_576u64)
    } else {
        (s, 1u64) // raw bytes
    };

    num.parse::<f64>()
        .map(|n| (n * mult as f64) as u64)
        .unwrap_or(DEFAULT)
}

fn parse_size_arg(s: &str) -> Option<u64> {
    let s = s.trim();
    if s == "0" {
        return Some(0);
    }
    if s.is_empty() {
        return None;
    }
    Some(parse_size_bytes(Some(s)))
}

fn manager_memory_budget(raw_budget: Option<&str>, detected_budget: u64) -> u64 {
    if raw_budget.and_then(parse_size_arg) == Some(0) {
        0
    } else {
        detected_budget
    }
}

// ---------------------------------------------------------------------------
// Backend dispatch
// ---------------------------------------------------------------------------

#[cfg(feature = "bench")]
fn backend_for_format(
    format: &spindll::model_store::registry::ModelFormat,
) -> anyhow::Result<Box<dyn spindll::backend::InferenceBackend>> {
    use spindll::model_store::registry::ModelFormat;
    match format {
        ModelFormat::Gguf => Ok(Box::new(
            spindll::backend::llamacpp::LlamaCppBackend::new()?,
        )),
        ModelFormat::Mlx => {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
            return Ok(Box::new(spindll::backend::mlx_swift::MlxBackend));
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "mlx")))]
            anyhow::bail!("MLX backend requires Apple Silicon and --features mlx");
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark helpers (debug only — excluded from release builds)
// ---------------------------------------------------------------------------

#[cfg(feature = "bench")]
#[derive(serde::Serialize)]
struct BenchResult {
    format_name: &'static str,
    ttft_ms: f64,
    /// Decode-only throughput: (completion_tokens - 1) / (total - ttft).
    tok_per_sec: f64,
    total_ms: f64,
    completion_tokens: u32,
    mem_peak_mb: f64,
}

/// Resident memory of this process in MB. Uses `memory-stats` which wraps
/// task_info on macOS, /proc on Linux, GetProcessMemoryInfo on Windows --
/// ~370 ns/call, no self-pollution. (sysinfo::System::new_all takes ~5 ms
/// and inflates RSS by ~5 MB per call: see tools/mem_bench/.)
#[cfg(feature = "bench")]
fn phys_footprint_mb() -> f64 {
    memory_stats::memory_stats()
        .map(|s| s.physical_mem as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

/// Decode-only tok/s: the first token is produced during the TTFT window,
/// so only (tokens - 1) fall in the decode interval (total - ttft).
#[cfg(feature = "bench")]
fn decode_tok_per_sec(completion_tokens: u32, ttft_ms: f64, total_ms: f64) -> f64 {
    if completion_tokens < 2 {
        return 0.0;
    }
    let decode_ms = total_ms - ttft_ms;
    if decode_ms <= 0.0 {
        return 0.0;
    }
    (completion_tokens - 1) as f64 / (decode_ms / 1000.0)
}

#[cfg(feature = "bench")]
fn bench_by_format(
    path: &std::path::Path,
    format: spindll::model_store::registry::ModelFormat,
    prompt: &str,
    max_tokens: u32,
    runs: u32,
    ctx_size: u32,
) -> anyhow::Result<BenchResult> {
    use spindll::model_store::registry::ModelFormat;

    if runs == 0 {
        anyhow::bail!("--runs must be greater than 0");
    }

    let format_name = match format {
        ModelFormat::Gguf => "GGUF",
        ModelFormat::Mlx => "MLX",
    };

    let backend = backend_for_format(&format)?;
    let load_params = spindll::backend::BackendLoadParams {
        n_ctx: ctx_size,
        n_gpu_layers: None,
        memory_budget: 0,
        #[cfg(feature = "vision")]
        mmproj_path: None,
    };
    let model = backend.load_model(path, load_params)?;
    // Every run reads its prompt in full, as the MLX leg does: with prefix
    // reuse, a GGUF run after the warm-up would read one token.
    if let Some(llama) = model.as_any().downcast_ref::<spindll::backend::llamacpp::LlamaCppModel>() {
        llama.set_prefix_reuse(false);
    }
    let params = spindll::engine::GenerateParams {
        max_tokens,
        ..Default::default()
    };

    // warmup
    model.generate(prompt, &params, &mut |_| true)?;

    let mut ttft_sum = 0.0f64;
    let mut tps_sum = 0.0f64;
    let mut total_ms_sum = 0.0f64;
    let mut last_tokens = 0u32;
    let mut mem_peak = 0.0f64;

    for _ in 0..runs {
        let start = std::time::Instant::now();
        let mut first = true;
        let mut ttft = 0.0f64;
        let result = model.generate(prompt, &params, &mut |_token| {
            if first {
                ttft = start.elapsed().as_secs_f64() * 1000.0;
                first = false;
            }
            true
        })?;
        let total_ms = start.elapsed().as_secs_f64() * 1000.0;
        ttft_sum += ttft;
        tps_sum += decode_tok_per_sec(result.completion_tokens, ttft, total_ms);
        total_ms_sum += total_ms;
        last_tokens = result.completion_tokens;
        let sample = phys_footprint_mb();
        if sample > mem_peak {
            mem_peak = sample;
        }
    }

    Ok(BenchResult {
        format_name,
        ttft_ms: ttft_sum / runs as f64,
        tok_per_sec: tps_sum / runs as f64,
        total_ms: total_ms_sum / runs as f64,
        completion_tokens: last_tokens,
        mem_peak_mb: mem_peak,
    })
}

#[cfg(feature = "bench")]
fn format_mem(mb: f64) -> String {
    if mb <= 0.0 {
        return "  —".to_string();
    }
    if mb >= 1024.0 {
        format!("{:.1}G", mb / 1024.0)
    } else {
        format!("{:.0}M", mb)
    }
}

#[cfg(feature = "bench")]
fn print_bench_row(label: &str, r: &BenchResult) {
    let label = if label.len() > 40 { &label[..40] } else { label };
    println!(
        "{:<40} {:>4} {:>8.0}ms {:>8.1} {:>7.2}s {:>5} {:>6}",
        label,
        r.format_name,
        r.ttft_ms,
        r.tok_per_sec,
        r.total_ms / 1000.0,
        r.completion_tokens,
        format_mem(r.mem_peak_mb),
    );
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    // Hiding an integrated GPU from Vulkan sets an environment variable, which
    // is only sound before the tokio runtime starts its threads. Only commands
    // that load a model in this process need it.
    let gpu_note = if loads_models_here(&cli.command) {
        // SAFETY: no other thread exists yet.
        unsafe { spindll::backend::prefer_discrete_gpu() }
    } else {
        None
    };
    run(cli, gpu_note)
}

/// Whether a command loads models in this process, rather than asking a
/// running server or touching only the store.
fn loads_models_here(command: &Commands) -> bool {
    match command {
        Commands::Serve { .. } | Commands::Run { .. } => true,
        #[cfg(feature = "bench")]
        Commands::Bench { .. } => true,
        _ => false,
    }
}

#[tokio::main]
async fn run(cli: Cli, gpu_note: Option<String>) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "spindll=info".into()),
        )
        .init();
    if let Some(note) = gpu_note {
        tracing::info!("{note}");
    }

    match cli.command {
        Commands::Pull { model, quant, gguf, mlx } => {
            let format_pref = if gguf {
                spindll::model_store::FormatPreference::Gguf
            } else if mlx {
                spindll::model_store::FormatPreference::Mlx
            } else {
                spindll::model_store::FormatPreference::Auto
            };
            let store = spindll::model_store::ModelStore::new(None);
            let path = store.pull(&model, quant.as_deref(), format_pref)?;
            println!("model ready: {}", path.display());
        }
        Commands::List => {
            let store = spindll::model_store::ModelStore::new(None);
            store.list()?;
        }
        Commands::Rm { model, purge } => {
            let store = spindll::model_store::ModelStore::new(None);
            store.remove(&model, purge)?;
        }
        Commands::Load { model, priority, port, host } => {
            let addr = server_grpc_addr(host, port)?;
            let priority = match priority {
                spindll::engine::EvictionPriority::Low => spindll::proto::EvictionPriority::PriorityLow,
                spindll::engine::EvictionPriority::Normal => spindll::proto::EvictionPriority::PriorityNormal,
                spindll::engine::EvictionPriority::High => spindll::proto::EvictionPriority::PriorityHigh,
            };
            let resp = connect_server(addr)
                .await?
                .load(spindll::proto::LoadRequest {
                    model: model.clone(),
                    gpu_layers: -1, // -1 = let the server decide
                    priority: priority as i32,
                    ..Default::default()
                })
                .await
                .map_err(|e| anyhow::anyhow!("load failed: {}", e.message()))?
                .into_inner();
            // The server reports the canonical name it loaded under, which is
            // the name to use for unload and in API requests.
            println!("{}", resp.message);
        }
        Commands::Unload { model, port, host } => {
            let addr = server_grpc_addr(host, port)?;
            connect_server(addr)
                .await?
                .unload(spindll::proto::UnloadRequest { model: model.clone() })
                .await
                .map_err(|e| anyhow::anyhow!("unload failed: {}", e.message()))?;
            println!("unloaded {model}");
        }
        Commands::Serve {
            model,
            port,
            host,
            cors_origins,
            allow_hosts,
            ctx_size,
            gpu_layers,
            priority,
            budget,
            kv_cache,
            no_kv_cache,
            kv_ram_cache,
            no_kv_ram_cache,
            no_prefix_reuse,
            kv_scheme,
            batch_slots,
            ram_cache,
            http_port,
        } => {
            let mem = spindll::scheduler::budget::MemoryBudget::detect(budget.as_deref());
            const GB: f64 = 1_073_741_824.0;
            println!(
                "memory budget: {:.1} GB cap (system: {:.1} GB total, {:.1} GB free)",
                mem.budget as f64 / GB,
                mem.total_ram as f64 / GB,
                mem.available_ram as f64 / GB,
            );
            let mut manager =
                spindll::engine::ModelManager::new(ctx_size, gpu_layers, mem.budget)?;
            manager.set_remeasure_budget(budget.is_none());

            if !no_kv_cache {
                let bytes = kv_cache_bytes(kv_cache.as_deref());
                manager.enable_kv_cache(bytes);
                println!("kv cache: {:.1} GB max", bytes as f64 / 1_073_741_824.0);

                #[allow(unused_variables)]
                let ram_bytes: u64 = if !no_kv_ram_cache {
                    let b = kv_ram_cache
                        .as_deref()
                        .map(|s| parse_size_bytes(Some(s)))
                        .unwrap_or(512 * 1_048_576);
                    manager.enable_kv_ram_cache(b);
                    println!("kv ram cache: {:.0} MB max", b as f64 / 1_048_576.0);
                    b
                } else {
                    0
                };

                // Mirror the same budgets into the MLX prompt cache (Apple
                // Silicon + --features mlx only). Same flags drive both backends.
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
                spindll::backend::mlx_swift::set_cache_budgets(ram_bytes, bytes);
            } else {
                #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
                spindll::backend::mlx_swift::set_cache_budgets(0, 0);
            }
            apply_kv_scheme(requested_kv_scheme(kv_scheme.as_deref()))?;

            if let Some(cache_size) = ram_cache {
                let bytes = match cache_size.as_deref() {
                    Some(s) => parse_size_bytes(Some(s)),
                    None => 4 * 1_073_741_824, // 4 GB default
                };
                if !cfg!(target_os = "macos") {
                    manager.enable_ram_cache(bytes);
                    println!("ram cache: {:.1} GB max", bytes as f64 / 1_073_741_824.0);
                } else {
                    println!("ram cache: disabled (unified memory)");
                }
            }

            if batch_slots > 0 {
                manager.set_batch_slots(batch_slots);
                println!("batch scheduling: {batch_slots} concurrent slots per model");
            }
            // A server's first request shouldn't pay for compiling GPU kernels.
            manager.set_warm_up(true);
            if no_prefix_reuse {
                manager.set_prefix_reuse(false);
            }

            let manager = manager.into_arc();
            let store = std::sync::Arc::new(spindll::model_store::ModelStore::new(None));

            // Preload before anything binds. Loading after the ports are open
            // races inbound requests: `auto_load` sees the model as absent
            // until the very end of the load and starts a second copy of the
            // same weights, doubling peak memory against a one-model budget.
            // Serving only once the model is ready also means a failure is
            // fatal and visible, instead of a warm-looking server with nothing
            // in it.
            if let Some(name) = &model {
                let resolved = store.resolve(name)?;
                println!("preloading {} ...", resolved.key);
                let mgr = manager.clone();
                let key = resolved.key.clone();
                tokio::task::spawn_blocking(move || {
                    mgr.load_model_with_options(
                        &key,
                        &resolved.path,
                        spindll::engine::LoadOptions {
                            digest: resolved.digest,
                            priority,
                            #[cfg(feature = "vision")]
                            mmproj_path: resolved.mmproj_path,
                            ..Default::default()
                        },
                    )
                })
                .await
                .map_err(|e| anyhow::anyhow!("preload task failed: {e}"))??;
                println!("{} ready", resolved.key);
            }

            if !host.is_loopback() {
                eprintln!(
                    "warning: listening on {host}: other machines can reach this server, \
                     and its API has no authentication"
                );
            }

            #[cfg(feature = "http")]
            if http_port > 0 {
                let http_mgr = manager.clone();
                let http_store = store.clone();
                let http_addr = SocketAddr::new(host, http_port);
                if cors_origins.iter().any(|o| o == "*") {
                    eprintln!(
                        "warning: --cors-origin '*' lets any web page open in a browser on this \
                         machine call the API, which has no authentication"
                    );
                }
                let access = spindll::http::WebAccess {
                    origins: cors_origins,
                    hosts: allow_hosts,
                    any_host: !host.is_loopback(),
                };
                tokio::spawn(async move {
                    if let Err(e) = spindll::http::start_http_server_with(
                        http_addr, http_mgr, http_store, access,
                    )
                    .await
                    {
                        tracing::error!("HTTP server error: {e}");
                    }
                });
            }
            #[cfg(not(feature = "http"))]
            let _ = (http_port, cors_origins, allow_hosts);

            let effective_http_port = if cfg!(feature = "http") { http_port } else { 0 };
            spindll::lockfile::Lockfile::write(host, port, effective_http_port)?;
            let result =
                spindll::grpc::start_server(SocketAddr::new(host, port), manager, store).await;
            spindll::lockfile::Lockfile::remove();
            result?;
        }
        Commands::Run {
            model,
            prompt,
            system,
            max_tokens,
            ctx_size,
            budget,
            kv_cache,
            kv_scheme,
            #[cfg(feature = "vision")]
            image,
            #[cfg(feature = "vision")]
            mmproj,
        } => {
            let store = spindll::model_store::ModelStore::new(None);
            let model_path = store.resolve_model_path(&model)?;
            let digest = store.resolve_model_digest(&model).unwrap_or_default();

            let mem = spindll::scheduler::budget::MemoryBudget::detect(budget.as_deref());
            let mgr_budget = manager_memory_budget(budget.as_deref(), mem.budget);
            let mut manager =
                spindll::engine::ModelManager::new(ctx_size, None, mgr_budget)?;

            if let Some(cache_size) = kv_cache {
                let bytes = kv_cache_bytes(cache_size.as_deref());
                manager.enable_kv_cache(bytes);
            }
            apply_kv_scheme(requested_kv_scheme(kv_scheme.as_deref()))?;

            #[cfg(feature = "vision")]
            let has_image = image.is_some();

            #[cfg(feature = "vision")]
            {
                let mmproj_resolved = mmproj.or_else(|| {
                    store.resolve_mmproj_path(&model).unwrap_or(None)
                });
                let opts = spindll::engine::LoadOptions {
                    digest: digest.clone(),
                    mmproj_path: mmproj_resolved,
                    ..Default::default()
                };
                manager.load_model_with_options(&model, &model_path, opts)?;
            }
            #[cfg(not(feature = "vision"))]
            {
                manager.load_model_with_digest(&model, &model_path, None, digest)?;
            }

            #[cfg(feature = "vision")]
            if has_image {
                let image_path = image.unwrap();
                let image_data = std::fs::read(&image_path)
                    .map_err(|e| anyhow::anyhow!("failed to read image {}: {e}", image_path.display()))?;
                let ext = image_path.extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("png");
                let media_type = match ext {
                    "jpg" | "jpeg" => "image/jpeg",
                    "png" => "image/png",
                    "gif" => "image/gif",
                    "bmp" => "image/bmp",
                    "webp" => "image/webp",
                    _ => "application/octet-stream",
                };
                let mut params = spindll::engine::GenerateParams::default();
                if let Some(max) = max_tokens {
                    params.max_tokens = max;
                }
                let messages = vec![spindll::engine::MultimodalMessage {
                    role: "user".to_string(),
                    content: vec![
                        spindll::engine::ContentPart::ImageBytes {
                            data: image_data,
                            media_type: Some(media_type.to_string()),
                        },
                        spindll::engine::ContentPart::Text(prompt.clone()),
                    ],
                }];
                manager.generate_chat_multimodal(&model, &messages, &params, |token| {
                    use std::io::Write;
                    print!("{token}");
                    std::io::stdout().flush().ok();
                    true
                })?;
                println!();
                return Ok(());
            }

            let system_prompt = system.unwrap_or_else(|| "You are a helpful assistant.".to_string());
            let messages = vec![
                ("system".to_string(), system_prompt),
                ("user".to_string(), prompt.clone()),
            ];

            let mut params = spindll::engine::GenerateParams::default();
            if let Some(max) = max_tokens {
                params.max_tokens = max;
            }

            manager.generate_chat(
                &model,
                &messages,
                &[],
                &spindll::engine::ToolChoice::None,
                &params,
                None,
                |token| {
                    use std::io::Write;
                    print!("{token}");
                    std::io::stdout().flush().ok();
                    true
                },
            )?;
            println!();
        }
        #[cfg(feature = "bench")]
        Commands::Bench {
            model,
            against,
            runs,
            max_tokens,
            ctx_size,
            prompt,
            json,
        } => {
            let store = spindll::model_store::ModelStore::new(None);
            let default_prompt =
                "Explain how transformers work in machine learning, step by step.";
            let prompt_str = prompt.as_deref().unwrap_or(default_prompt);

            let path1 = store.resolve_model_path(&model)?;
            let fmt1 = store.resolve_model_format(&model)?;
            let r1 = bench_by_format(&path1, fmt1, prompt_str, max_tokens, runs, ctx_size)?;

            let r2 = if let Some(ref against) = against {
                let path2 = store.resolve_model_path(against)?;
                let fmt2 = store.resolve_model_format(against)?;
                Some(bench_by_format(&path2, fmt2, prompt_str, max_tokens, runs, ctx_size)?)
            } else {
                None
            };

            use std::io::Write;
            std::io::stderr().flush().ok();

            if json {
                let mut results = serde_json::json!([{
                    "model": &model,
                    "format": r1.format_name,
                    "ttft_ms": r1.ttft_ms,
                    "tok_per_sec": r1.tok_per_sec,
                    "total_ms": r1.total_ms,
                    "completion_tokens": r1.completion_tokens,
                    "mem_peak_mb": r1.mem_peak_mb,
                }]);
                if let Some(ref r2) = r2 {
                    results.as_array_mut().unwrap().push(serde_json::json!({
                        "model": against.as_ref().unwrap(),
                        "format": r2.format_name,
                        "ttft_ms": r2.ttft_ms,
                        "tok_per_sec": r2.tok_per_sec,
                        "total_ms": r2.total_ms,
                        "completion_tokens": r2.completion_tokens,
                        "mem_peak_mb": r2.mem_peak_mb,
                    }));
                }
                println!("{}", serde_json::to_string_pretty(&results)?);
            } else {
                println!("prompt    {:?}", prompt_str);
                println!(
                    "runs      {} (+ 1 warmup)  max-tokens={}  ctx-size={} (GGUF)",
                    runs, max_tokens, ctx_size
                );
                println!("{}", "─".repeat(86));
                println!(
                    "{:<40} {:>4} {:>9} {:>9} {:>8} {:>5} {:>6}",
                    "MODEL", "FMT", "TTFT", "TOK/S", "TOTAL", "TOKS", "MEM"
                );
                println!("{}", "─".repeat(86));
                print_bench_row(&model, &r1);
                if let Some(ref r2) = r2 {
                    print_bench_row(against.as_ref().unwrap(), r2);
                }
                println!("{}", "─".repeat(86));

                if let Some(ref r2) = r2 {
                    let against = against.as_ref().unwrap();
                    let tps_ratio = r2.tok_per_sec / r1.tok_per_sec;
                    let ttft_ratio = r1.ttft_ms / r2.ttft_ms;

                    let (faster_label, slower_label, tps_pct, ttft_pct) = if tps_ratio >= 1.0 {
                        (
                            against.as_str(),
                            model.as_str(),
                            (tps_ratio - 1.0) * 100.0,
                            (ttft_ratio - 1.0) * 100.0,
                        )
                    } else {
                        (
                            model.as_str(),
                            against.as_str(),
                            (1.0 / tps_ratio - 1.0) * 100.0,
                            (1.0 / ttft_ratio - 1.0) * 100.0,
                        )
                    };

                    let fl = if faster_label.len() > 30 {
                        &faster_label[..30]
                    } else {
                        faster_label
                    };
                    let sl = if slower_label.len() > 30 {
                        &slower_label[..30]
                    } else {
                        slower_label
                    };
                    println!(
                        "{} is {:.0}% faster throughput, {:.0}% faster TTFT vs {}",
                        fl, tps_pct, ttft_pct, sl,
                    );
                }
            }
        }
        Commands::Search { query, limit, format, sort } => {
            use spindll::model_store::search;
            use spindll::model_store::registry::ModelFormat;

            let format_filter = match format.as_deref() {
                Some("gguf") => Some(ModelFormat::Gguf),
                Some("mlx") => Some(ModelFormat::Mlx),
                _ => None,
            };
            let sort_order = match sort.as_deref() {
                Some("downloads") => search::SortOrder::Downloads,
                Some("size") => search::SortOrder::Size,
                Some("name") => search::SortOrder::Name,
                _ => search::SortOrder::Default,
            };
            let opts = search::SearchOptions {
                limit,
                format_filter,
                sort: sort_order,
            };

            let mem = spindll::scheduler::budget::MemoryBudget::detect(None);
            let inference_mem = search::detect_inference_memory(mem.total_ram);

            let spinner = indicatif::ProgressBar::new_spinner();
            spinner.set_message(format!("Searching for \"{query}\"..."));
            spinner.enable_steady_tick(std::time::Duration::from_millis(80));

            let q = query.clone();
            let results = tokio::task::spawn_blocking(move || {
                search::search_models(&q, &opts, inference_mem)
            })
            .await??;

            spinner.finish_and_clear();
            println!();

            if results.is_empty() {
                println!("  No models found.");
                return Ok(());
            }

            let max_name = 50;
            let name_w = results
                .iter()
                .map(|r| r.name.len())
                .max()
                .unwrap_or(5)
                .max(5)
                .min(max_name);

            println!(
                "  {:<nw$}  {:<6}  {:<4}  {:>10}  {:<4}  {:>10}",
                "MODEL", "SOURCE", "FMT", "EST. SIZE", "FITS", "DOWNLOADS",
                nw = name_w,
            );
            println!("  {}", "-".repeat(name_w + 44));

            for r in &results {
                let size = match r.estimated_bytes {
                    Some(b) => format!("~{}", search::format_size(b)),
                    None => "-".into(),
                };
                let fits = match r.estimated_bytes {
                    Some(b) if b < inference_mem => " \u{2713}  ",
                    Some(_) => " \u{2717}  ",
                    None => " ?  ",
                };
                let dl = if r.downloads > 0 {
                    search::format_downloads(r.downloads)
                } else {
                    "-".into()
                };
                let fmt = match r.format {
                    ModelFormat::Gguf => "gguf",
                    ModelFormat::Mlx => "mlx",
                };
                let display_name = if r.name.len() > max_name {
                    format!("{}...", &r.name[..max_name - 3])
                } else {
                    r.name.clone()
                };
                println!(
                    "  {:<nw$}  {:<6}  {:<4}  {:>10} {} {:>10}",
                    display_name, r.source, fmt, size, fits, dl,
                    nw = name_w,
                );
            }

            let prefers = if spindll::model_store::platform_prefers_mlx() {
                "mlx (Apple Silicon)"
            } else {
                "gguf"
            };
            let mem_label = if inference_mem < mem.total_ram {
                format!("VRAM: ~{}", search::format_size(inference_mem))
            } else {
                format!("System RAM: ~{}", search::format_size(mem.total_ram))
            };
            println!(
                "\n  {}  Preferred format: {}",
                mem_label, prefers,
            );
            println!("  Pull: spindll pull <model>");
        }
        Commands::Import { path, from_ollama, from_hf } => {
            let store = spindll::model_store::ModelStore::new(None);

            match (path, from_ollama, from_hf) {
                (Some(p), false, false) => {
                    store.import_from_path(&p)?;
                    println!("imported model from {p}");
                }
                (None, true, false) => {
                    let count = store.import_from_ollama()?;
                    println!("imported {count} model(s) from ollama");
                }
                (None, false, true) => {
                    let count = store.import_from_hf()?;
                    println!("imported {count} model(s) from huggingface cache");
                }
                (Some(_), true, _) | (Some(_), _, true) => {
                    anyhow::bail!("cannot specify both a path and --from-ollama/--from-hf");
                }
                (None, false, false) => {
                    anyhow::bail!("specify either a path, --from-ollama, or --from-hf");
                }
                _ => {
                    anyhow::bail!("--from-ollama and --from-hf are mutually exclusive");
                }
            }
        }
        Commands::Status { port, host } => {
            let addr = server_grpc_addr(host, port)?;
            let mut client = connect_server(addr).await?;

            let resp = client
                .status(spindll::proto::StatusRequest {})
                .await?
                .into_inner();

            if resp.models.is_empty() {
                println!("no models loaded");
            } else {
                println!(
                    "{:<35} {:>10} {:>6}  DIGEST",
                    "MODEL", "MEMORY", "GPU"
                );
                println!("{}", "-".repeat(75));
                for m in &resp.models {
                    let size = if m.memory_used >= 1_073_741_824 {
                        format!("{:.1} GB", m.memory_used as f64 / 1_073_741_824.0)
                    } else {
                        format!("{:.0} MB", m.memory_used as f64 / 1_048_576.0)
                    };
                    let digest_short = if m.digest.len() > 19 {
                        &m.digest[..19]
                    } else {
                        &m.digest
                    };
                    println!(
                        "{:<35} {:>10} {:>4}L  {}",
                        m.name, size, m.gpu_layers, digest_short
                    );
                }
            }

            if let Some(mem) = &resp.memory {
                println!();
                println!(
                    "memory: {:.1} GB used / {:.1} GB available / {:.1} GB total",
                    (mem.total_ram - mem.available_ram) as f64 / 1_073_741_824.0,
                    mem.available_ram as f64 / 1_073_741_824.0,
                    mem.total_ram as f64 / 1_073_741_824.0,
                );
                if mem.total_vram > 0 {
                    println!(
                        "vram:   {:.1} GB used / {:.1} GB available / {:.1} GB total",
                        mem.used_vram as f64 / 1_073_741_824.0,
                        mem.available_vram as f64 / 1_073_741_824.0,
                        mem.total_vram as f64 / 1_073_741_824.0,
                    );
                }
            }

            if let Some(m) = &resp.metrics {
                println!();
                println!(
                    "requests: {}  errors: {}  cache: {}/{} ({:.0}%)  avg: {:.1} tok/s",
                    m.generate_requests,
                    m.generate_errors,
                    m.cache_hits,
                    m.cache_hits + m.cache_misses,
                    m.cache_hit_rate * 100.0,
                    m.avg_tokens_per_second,
                );
            }

            if !resp.devices.is_empty() {
                println!();
                println!("devices: {}", resp.devices.join(", "));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten chats of 2,000 tokens on an 8B model need about 2.5 GB of KV; the
    /// default has to hold them behind the 512 MB in-memory tier.
    #[test]
    fn the_disk_kv_cache_holds_three_gb_unless_told_otherwise() {
        assert_eq!(kv_cache_bytes(None), 3 * 1_073_741_824);
        assert_eq!(kv_cache_bytes(Some("4G")), 4 * 1_073_741_824);
        assert_eq!(kv_cache_bytes(Some("512M")), 512 * 1_048_576);
    }

    #[test]
    fn grpc_port_flag_wins_without_touching_the_lockfile() {
        // Reading the lockfile unlinks stale entries, so a command told which
        // port to use must not consult it at all.
        assert_eq!(
            server_grpc_addr(None, Some(9999)).unwrap(),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9999)
        );
    }

    /// A server started with `--host ::1` or a LAN address answers only there,
    /// so a client given its port needs its address too.
    #[test]
    fn client_host_flag_reaches_a_server_off_ipv4_loopback() {
        use clap::Parser;

        let v6: IpAddr = "::1".parse().unwrap();
        assert_eq!(server_grpc_addr(Some(v6), Some(50051)).unwrap(), SocketAddr::new(v6, 50051));
        let lan: IpAddr = "192.168.1.20".parse().unwrap();
        assert_eq!(server_grpc_addr(Some(lan), Some(50051)).unwrap(), SocketAddr::new(lan, 50051));
        // Without --port the lockfile knows the address, so --host alone is refused.
        assert!(Cli::try_parse_from(["spindll", "status", "--host", "::1"]).is_err());
        assert!(Cli::try_parse_from(["spindll", "load", "m", "--host", "::1", "--port", "50051"]).is_ok());
    }

    /// `--kv-scheme f16` is the documented default, so it must start the
    /// server with no scheme instead of failing as an unknown name.
    #[test]
    fn kv_scheme_f16_means_the_default_cache() {
        assert_eq!(requested_kv_scheme(Some("f16")), None);
        assert_eq!(requested_kv_scheme(Some("F16")), None);
        assert_eq!(requested_kv_scheme(None), None);
        assert_eq!(requested_kv_scheme(Some("turbo8v3")), Some("turbo8v3"));
        assert!(apply_kv_scheme(requested_kv_scheme(Some("f16"))).is_ok());
    }

    /// The API has no authentication, so `serve` must not open it to the
    /// network unless told to.
    #[test]
    fn serve_binds_loopback_unless_given_a_host() {
        use clap::Parser;

        let host = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Commands::Serve { host, .. } => host,
            _ => panic!("expected serve"),
        };
        assert_eq!(host(&["spindll", "serve"]), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(
            host(&["spindll", "serve", "--host", "0.0.0.0"]),
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        );
        assert_eq!(host(&["spindll", "serve", "--host", "::"]), "::".parse::<IpAddr>().unwrap());
        assert!(Cli::try_parse_from(["spindll", "serve", "--host", "not-an-address"]).is_err());
    }

    /// `--cors-origin` and `--allow-host` repeat, and add nothing by default.
    #[test]
    fn serve_web_access_flags_repeat() {
        use clap::Parser;

        let parse = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Commands::Serve { cors_origins, allow_hosts, .. } => (cors_origins, allow_hosts),
            _ => panic!("expected serve"),
        };
        assert_eq!(parse(&["spindll", "serve"]), (vec![], vec![]));
        let (origins, hosts) = parse(&[
            "spindll",
            "serve",
            "--cors-origin",
            "https://a.example",
            "--cors-origin",
            "https://b.example",
            "--allow-host",
            "proxy.example",
        ]);
        assert_eq!(origins, ["https://a.example", "https://b.example"]);
        assert_eq!(hosts, ["proxy.example"]);
    }

    /// `serve --ram-cache <model>` must not bind the model name to the flag.
    #[test]
    fn ram_cache_does_not_swallow_the_positional_model() {
        use clap::Parser;

        // Bare flag + positional: the cache takes its default, the model binds
        // to the positional. Without require_equals the name became the size.
        let cli = Cli::try_parse_from(["spindll", "serve", "--ram-cache", "qwen3:8b"]).unwrap();
        match cli.command {
            Commands::Serve { model, ram_cache, .. } => {
                assert_eq!(model.as_deref(), Some("qwen3:8b"));
                assert_eq!(ram_cache, Some(None), "flag present, value defaulted");
            }
            _ => panic!("expected serve"),
        }

        // Explicit size still reaches the flag.
        let cli = Cli::try_parse_from(["spindll", "serve", "--ram-cache=8G", "qwen3:8b"]).unwrap();
        match cli.command {
            Commands::Serve { model, ram_cache, .. } => {
                assert_eq!(model.as_deref(), Some("qwen3:8b"));
                assert_eq!(ram_cache, Some(Some("8G".to_string())));
            }
            _ => panic!("expected serve"),
        }
    }

    #[test]
    fn manager_memory_budget_zero_passthrough() {
        assert_eq!(manager_memory_budget(Some("0"), 99), 0);
    }

    #[test]
    fn manager_memory_budget_none_uses_detected() {
        assert_eq!(manager_memory_budget(None, 42), 42);
    }

    #[test]
    fn manager_memory_budget_uses_detected_cap_for_explicit_size() {
        assert_eq!(manager_memory_budget(Some("8G"), 123), 123);
    }

    #[cfg(feature = "bench")]
    #[test]
    fn decode_tok_per_sec_excludes_first_token() {
        let tps = super::decode_tok_per_sec(128, 50.0, 5050.0);
        assert!((tps - 25.4).abs() < 0.1); // 127 tokens / 5.0s
    }

    #[cfg(feature = "bench")]
    #[test]
    fn decode_tok_per_sec_edge_cases() {
        assert_eq!(super::decode_tok_per_sec(0, 10.0, 100.0), 0.0);
        assert_eq!(super::decode_tok_per_sec(1, 10.0, 100.0), 0.0);
        assert_eq!(super::decode_tok_per_sec(10, 100.0, 50.0), 0.0);
    }
}
