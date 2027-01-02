# Spindll

**Spindle + LL(ama).** A Rust-native GGUF and MLX inference engine with model management.

A single binary that pulls models from Ollama's registry or HuggingFace, manages local storage, and serves streaming inference over gRPC and HTTP. Multi-model, memory-aware, GPU-accelerated, with an OpenAI-compatible API. On Apple Silicon, runs MLX models natively via a Swift bridge in addition to GGUF via llama.cpp.

## Quick Start

```bash
# Build with HTTP support
cargo build --release --features cli,http

# Pull a model
spindll pull llama3.1:8b

# Or import from an existing Ollama installation
spindll import --from-ollama

# Start the server on localhost (gRPC on 50051, HTTP on 8080)
spindll serve
```

Models are loaded automatically on first request, or explicitly via the `Load` RPC / `POST /load` endpoint. The exception is the gRPC `Generate` RPC, which needs the model loaded first.

## Features

- **Pull from Ollama or HuggingFace** -- auto-detects source from model name format; on Apple Silicon builds with the `mlx` feature, resolves to MLX-format models when available, falls back to GGUF
- **Pluggable backends** -- `InferenceBackend` trait dispatches to `llama.cpp` for GGUF and `mlx-swift-lm` for MLX, with an extension point for new engines
- **Smart quant default** -- `pull` without `--quant` picks q4_k_m by priority list (q4_k_m > q5_k_m > q4_0 > … > fp16) instead of grabbing the first GGUF in the repo
- **Streaming inference** -- token-by-token output over gRPC, HTTP/SSE, or OpenAI-compatible API
- **OpenAI-compatible API** -- `/v1/chat/completions`, `/v1/completions`, and tool/function calling for AnythingLLM, Open WebUI, and any OpenAI client
- **Agent-client APIs** -- Anthropic Messages (`/v1/messages`) and OpenAI Responses (`/v1/responses`), so Claude Code and Codex CLI run against spindll as a local backend
- **Multi-model** -- multiple models loaded concurrently, LRU eviction when budget exceeded: system RAM, a discrete GPU's own memory on Windows and Linux, and on a Mac the part of RAM Metal recommends for the GPU (two-thirds on a 16 GB Mac). A model too big for the GPU gets the layers that fit, and the rest run on the CPU, except with CUDA on Windows, where the driver keeps what doesn't fit in system RAM, and on a Mac, where macOS pages it
- **Continuous batching** -- with `--batch-slots N`, concurrent requests to the same GGUF model share a single context via sequence IDs, `--ctx-size` tokens per slot. It's off by default: a request that finds its model busy then gets a context of its own while the memory budget has room for one, and waits for one to come free after that
- **Prompt prefix reuse** -- each GGUF model keeps its llama.cpp context between requests, so a chat that grows turn by turn, or a new question under the same system prompt, reads only what's new; a chat that another one replaced picks up again from the in-memory KV cache, or from disk once that cache has pushed it out; MLX models reuse prefixes through their own prompt cache
- **KV cache** -- prompt caches in memory and on disk, with optional ChaCha20-Poly1305 encryption at rest; the disk one matches whole prompts, and the in-memory one also finds a saved prompt or conversation by its longest shared prefix; the `Prefill` call fills them ahead of a request
- **Chat templates** -- reads the template from GGUF metadata, falls back to ChatML, and honors a sidecar override named after the model file plus `.jinja` (e.g. `model.gguf.jinja`; raw Jinja or a built-in name like `gemma`) for models shipping a broken or missing template
- **GGUF metadata** -- extracts model name, description, and architecture from file headers
- **Memory-aware** -- configurable budget; budget-aware n_ctx auto-resolution at load time prevents silent OOMs
- **GPU acceleration** -- Metal (macOS) auto-detected, CUDA / Vulkan (Linux, Windows) supported; the Linux and Windows release binaries are Vulkan builds, and CUDA needs a source build
- **Embeddable** -- use as a Rust crate in your own project, no subprocess needed

## Performance

How fast a chat starts and runs over the OpenAI-compatible API. Each chat opens with a 2,000-token prompt, and its later turns reuse what the server already read. Medians of 10 runs; the method, the spread and the commands are in [bench/RESULTS.md](bench/RESULTS.md).

| Machine | Backend | Model | Prefill | Decode | First token, first turn | First token, later turns |
|---|---|---|---:|---:|---:|---:|
| Apple M4, 16 GB | MLX | Llama 3.1 8B | 209 tok/s | 18.1 tok/s | 9.7 s | 250 ms |
| Apple M4, 16 GB | GGUF, Metal | Llama 3.1 8B | 195 tok/s | 18.0 tok/s | 10.2 s | 226 ms |
| RTX 3080, 10 GB | GGUF, CUDA | Llama 3.1 8B | 3,777 tok/s | 111.4 tok/s | 0.52 s | 23 ms |
| Apple M4, 16 GB | MLX | Qwen2.5 3B | 501 tok/s | 38.5 tok/s | 4.0 s | 124 ms |
| Apple M4, 16 GB | GGUF, Metal | Qwen2.5 3B | 468 tok/s | 39.8 tok/s | 4.2 s | 111 ms |
| RTX 3080, 10 GB | GGUF, CUDA | Qwen2.5 3B | 8,491 tok/s | 193.6 tok/s | 0.23 s | 16 ms |

## CLI

```
spindll search <query> [flags]        # search HuggingFace + Ollama, ranked by hardware
spindll pull <model> [flags]          # pull from Ollama registry or HuggingFace
spindll list                          # show local models with metadata (alias: ls)
spindll rm <model> [flags]            # delete a local model, alias: remove (prompts for external sources)
spindll run <model> "prompt" [flags]   # one-shot inference (no server)
spindll bench <model> [other]         # benchmark one or two models (needs --features bench)
spindll serve [model] [options]       # start gRPC + HTTP server, optionally preloading a model
spindll load <model> [flags]          # load a model into a running server (--priority, --port)
spindll unload <model> [--port N]     # drop a model from memory (stays on disk)
spindll import [OPTIONS]              # import models (from Ollama, HuggingFace cache, or file path)
spindll status                        # query a running server
```

Model names follow Ollama conventions (`llama3.1:8b`, `qwen2:0.5b`) or HuggingFace repos (`Qwen/Qwen2.5-3B-Instruct-GGUF`, `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`).

### Search options

```
--limit <N>                Maximum results to show [default: 20]
--format <FMT>             Show only gguf or mlx models
--sort <ORDER>             downloads, size or name [default: hardware-aware ranking]
```

### Pull options

```
--quant <STR>              Pick a specific quant: a HuggingFace GGUF quant (e.g. q4_k_m,
                           q5_k_m, fp16; without this flag the picker prefers q4_k_m)
                           or an MLX quant (e.g. 4bit, the default). Ollama registry
                           pulls ignore it, so put the quant in the tag instead
                           (e.g. llama3.1:8b-instruct-q5_K_M).
--gguf                     Force GGUF, skip MLX resolution on Apple Silicon
--mlx                      Force MLX, error if no MLX equivalent is found
```

### Import options

```
--from-ollama              Auto-discover and import models from local Ollama cache
--from-hf                  Auto-discover and import models from local HuggingFace cache
<PATH>                     Import a specific GGUF or MLX model from arbitrary path
                           (validates the file before importing via symlink)
```

### Rm options

```
--purge                    Skip confirmation prompts when removing externally-imported
                           models (models from Ollama cache, HF cache, or manual paths).
                           Spindll-downloaded models always delete without prompting.
```

### Run options

```
--system <STR>             System prompt, not sent with --image
                           [default: "You are a helpful assistant."]
--max-tokens <N>           Max tokens to generate [default: 512]
--ctx-size <N>             Context window size [default: 2048]
--budget <SIZE>            Memory budget (e.g. "8G", omit=RAM usable without swap, "0"=total RAM)
--kv-cache [<SIZE>]        Enable KV cache for prompt prefixes [default: 3G when enabled]
--kv-scheme <SCHEME>       Compress MLX models' KV cache, e.g. turbo8v3 [default: f16]
--image <PATH>             Image to send with the prompt, for vision models
                           (--features vision)
--mmproj <PATH>            Multimodal projector GGUF, auto-detected if omitted
                           (--features vision)
```

### Serve options

```
--port <PORT>              gRPC port [default: 50051]
--http-port <PORT>         HTTP/SSE port [default: 8080]
--host <ADDR>              Address both servers listen on [default: 127.0.0.1].
                           The API has no authentication: pass 0.0.0.0 (other
                           machines, Docker on Linux) only on a trusted network.
--cors-origin <ORIGIN>     A web page origin allowed to call the HTTP API on top
                           of pages served from this machine (repeatable).
                           `*` allows every site.
--allow-host <NAME>        A host name the HTTP API answers on top of local ones
                           (repeatable), such as the name a reverse proxy sends.
--ctx-size <N>             Context window size [default: 2048]
--gpu-layers <N>           GPU layers (omit to auto-detect)
--priority <P>             Eviction priority of the preloaded model: low, normal or
                           high [default: normal]. Low goes first when memory runs
                           short, and a load never evicts a model of higher priority
--budget <SIZE>            Memory budget, e.g. "8G". Default: what a model can
                           take before the system starts swapping (on macOS,
                           counted from the compressor's swap line; the kernel's
                           available memory elsewhere), measured at start, and
                           again before a model that doesn't fit is refused.
                           Pass "0" to use total RAM (trust unified-memory paging).
--kv-cache <SIZE>          Disk KV cache size for prompt prefixes, on by default [default: 3G]
--no-kv-cache              Turn off the KV cache (disk and in-memory tiers)
--kv-ram-cache <SIZE>      In-memory KV cache [default: 512M]
--no-kv-ram-cache          Turn off the in-memory KV cache
--no-prefix-reuse          Don't keep GGUF models' contexts between requests, so
                           every request reads its whole prompt
--kv-scheme <SCHEME>       Compress MLX models' KV cache [default: f16]. TurboQuant:
                           turbo8v3 (8-bit keys, 3-bit values; upstream's default
                           pick), turbo0v4 (f16 keys, 4-bit values; safest),
                           turbo4/turbo3/turbo2 (most compression). Also affine4/8.
                           Saves memory but slows decoding; GGUF models unaffected.
                           Gemma 2, GPT-OSS, Bitnet, Apertus and Baichuan-M1 keep
                           the f16 cache. Builds without the MLX backend reject any
                           scheme but f16.
--batch-slots <N>          Concurrent sequence slots per model, each holding
                           --ctx-size tokens [default: 0 = disabled]
--ram-cache[=<SIZE>]       Keep recently-evicted models warm in RAM [default: 4G; no-op on
                           macOS]. Pass a size with =, e.g. --ram-cache=8G
```

While `serve` is running it writes a JSON lockfile (`pid`, `host`, `grpc_port`, `http_port`) to the system temp dir. `spindll status` reads this file to auto-detect the address, so `--port` is optional when a local server is running. With `--port`, `status`, `load` and `unload` connect to 127.0.0.1, or to the address `--host` gives. Stale lockfiles are cleaned automatically when the referenced PID is no longer alive.

## API

Full API reference covering HTTP, OpenAI-compatible `/v1`, gRPC, and Rust library usage: **[docs/README.md](docs/README.md)**

Quick summary of available interfaces:

| Interface | Port | Feature flag | Use case |
|-----------|------|-------------|----------|
| gRPC | 50051 | none (always on) | Programmatic access, mesh integrations |
| HTTP/SSE | 8080 | `http` | Web frontends, custom integrations |
| OpenAI `/v1` | 8080 | `http` | AnythingLLM, Open WebUI, any OpenAI client (chat, completions, tool calling) |
| Agent APIs | 8080 | `http` | Claude Code (`/v1/messages`), Codex CLI (`/v1/responses`) |

## Using as a Rust library

```toml
[dependencies]
spindll = { git = "https://github.com/Iito/spindll.git" }
```

```rust
use spindll::engine::{ModelManager, GenerateParams};
use spindll::model_store::ModelStore;

let store = ModelStore::new(None);
let m = store.resolve("llama3.1:8b")?; // canonical key, path and digest

let manager = ModelManager::new(2048, None, 0)?;
manager.load_model_with_digest(&m.key, &m.path, None, m.digest.clone())?;

manager.generate(&m.key, "Hello!", &GenerateParams::default(), None, |token| {
    print!("{token}");
    true
})?;
```

See [docs/api-rust.md](docs/api-rust.md) for the full library API including batch scheduling, KV cache, and server startup.

## iOS

The library builds for iPhone (`aarch64-apple-ios`) and the Simulator
(`aarch64-apple-ios-sim`). See [docs/IOS.md](docs/IOS.md) for the build, the
memory budget, and the Metal-free build a keyboard extension needs.

## Architecture

```
CLI / gRPC / HTTP+SSE / OpenAI /v1
              |
    Model Manager (multi-model slots, LRU eviction, memory budget)
         |                |
  Batch Scheduler     Per-request context
  (continuous batching,   (KV cache, encryption)
   sequence pooling)
         |                |
    Inference Backends (`InferenceBackend` trait)
       │                                  │
   llama.cpp via llama-cpp-2     mlx-swift-lm via Swift FFI
   (GGUF, all platforms,         (MLX, Apple Silicon only,
    GPU offload)                  --features mlx)
              |
    Model Store (Ollama registry, HuggingFace, GGUF metadata, local registry)
```

## Storage

Models are stored in `~/.spindll/models/<repo>/<file>`. A JSON registry at `~/.spindll/registry.json` tracks downloaded models with GGUF metadata. KV cache files are stored in `~/.spindll/cache/`.

## Feature flags

| Flag | Description |
|------|-------------|
| `cli` | Standalone binary (clap argument parsing, pretty logging) |
| `http` | HTTP/SSE server with OpenAI-compatible `/v1` API (axum) |
| `mlx` | MLX Swift backend on `aarch64-apple-darwin` (links against the bundled `mlx_bridge` Swift package) |
| `cuda` | CUDA GPU support in llama.cpp |
| `metal` | Metal GPU support in llama.cpp |
| `vulkan` | Vulkan GPU support in llama.cpp |
| `bench` | `spindll bench` subcommand for in-process benchmarks (implies `cli`) |
| `vision` | Image input for vision models: GGUF through llama.cpp's mtmd, and MLX VLMs |
| `grammar` | GBNF grammar that forces a valid tool call on GGUF models when `tool_choice` requires one |

The gRPC server and core engine are always compiled -- no feature flag needed for library consumers or for embedding spindll in another binary.

## Prerequisites

### Build requirements

- [Rust toolchain](https://rustup.rs/) (stable, edition 2024)
- CMake (for llama.cpp compilation)
- protoc, the Protocol Buffers compiler (for the gRPC code; `brew install protobuf` on macOS)
- On Windows, long paths in git: run `git config --global core.longpaths true` once. Cargo checks llama.cpp out from git, and one of its paths is longer than Windows' 260 characters.
- Only for `--features mlx` on Apple Silicon: Xcode 26.4+ (Swift 6.3, macOS 26 SDK), or Xcode 26 plus a swift.org Swift 6.3+ toolchain (found automatically, or set `TOOLCHAINS`), and the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`)

### Linux build (bare Ubuntu 24.04 or equivalent)

On a fresh Ubuntu install, install these additional system packages:

```bash
sudo apt install -y \
  build-essential pkg-config cmake \
  protobuf-compiler \
  libssl-dev \
  clang libclang-dev
```

For `--features vulkan`, also install:

```bash
sudo apt install -y \
  ninja-build libvulkan-dev \
  glslc glslang-tools spirv-tools spirv-headers
```

CI installs cmake and protobuf-compiler itself, plus extra packages for its vision and Vulkan jobs; the GitHub Actions runner images ship the rest. Bare Ubuntu requires the full list.

### End-user runtime

The release binary links dynamically against system libraries. The Linux release is a Vulkan build, so on Linux (glibc) users need the Vulkan loader too:

```bash
sudo apt install -y libssl3 libgomp1 libvulkan1
```

On a machine with both an integrated and a discrete GPU, the Vulkan builds (Linux and Windows) use the discrete one only: spindll hides the integrated GPU from llama.cpp at start-up. To choose the devices yourself, set `GGML_VK_VISIBLE_DEVICES` to their indices in the order `vulkaninfo --summary` lists them, for example `GGML_VK_VISIBLE_DEVICES=1`.

(These are pre-installed on Ubuntu/Debian/Fedora desktop; minimal server images require the install.)

The macOS release binary is for Apple Silicon on macOS 15 or later and needs no extra packages. On first start it writes `mlx.metallib` (MLX's GPU kernels) next to itself. If it can't, for example because that directory isn't writable, the MLX backend is disabled and only GGUF models run.

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).

Copyright 2026 [Iito](https://github.com/Iito) and [sarmientoF](https://github.com/sarmientoF).
