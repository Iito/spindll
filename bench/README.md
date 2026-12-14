# Benchmarking spindll

`bench/run.sh` orchestrates engine lifecycle and delegates all timing to the
native Rust benchmark client (`src/bin/bench.rs`).

## Quick start

### 1. Build binaries

```bash
cargo build --release --bin bench --bin bench-pairs --features cli
cargo build --release --bin spindll --features cli,http      # + mlx on Apple Silicon
```

### 2. Install dependencies

```bash
brew install jq   # JSON processing for markdown reports
```

---

## run.sh — external comparison

### spindll only (HTTP + gRPC)

The simplest mode. The script starts and stops spindll automatically:

```bash
bench/run.sh \
    --model "mlx-community/Llama-3.2-1B-Instruct-4bit" \
    --mode spindll
```

### Compare with mlx-engine (lm-studio)

Runs three phases with automatic lifecycle management: lm-studio, spindll over
HTTP, then spindll over gRPC. Each phase starts its engine, benchmarks it and
stops it, with a cooldown between phases:

```bash
bench/run.sh \
    --model "mlx-community/Llama-3.2-1B-Instruct-4bit" \
    --mode compare
```

This is the default mode when `--mode` is omitted. It requires an Apple Silicon
Mac and the `lms` CLI (installed with LM Studio); on other platforms, use
`--mode spindll` or `--mode before-after`.

### Before / after (merge gate)

Compare two spindll builds to detect regressions. Both builds run at once,
so the model has to fit in memory twice. After 3 warm-up runs on each, the
gate sends them 20 pairs of requests: one to base and one to head, back to
back, in an order a seeded coin picks. Whatever changes on the machine while
it runs (heat, another program, the time of day) then reaches both builds
alike, instead of passing for a difference between them.

`bench-pairs` (`src/bin/bench_pairs.rs`) reads the pairs. For decode tok/s,
time to first token and total time it reports the median of head's change
against base over the pairs, with a 95% bootstrap interval, and the median
change in the first and in the second half of the pairs. It exits with:

- **1, regression**, when decode tok/s dropped by more than the threshold
  (default 5%) and the whole interval is below zero.
- **2, rerun**, when the two halves disagree by more than a point on decode
  speed: the machine changed while the gate ran, so its result can't be
  trusted either way.
- **0, pass**, otherwise.

Each pair uses the bench client's first built-in prompt, or the next of
`--prompts`. A gate run with `--pairs 20` sends 46 requests.

The interval covers the noise from pair to pair, not a fixed offset between
the two server processes. On an M4 with gemma-3 1B, the same build on both
sides came out at -0.6% (interval -0.9% to -0.1%) in one run and +0.1% in the
next, so read a change under 1% as noise.

```bash
# Compare next branch vs current branch (builds both from git refs)
bench/run.sh \
    --model "mlx-community/Llama-3.2-1B-Instruct-4bit" \
    --mode before-after \
    --base-ref next \
    --head-ref HEAD

# Compare two pre-built binaries
bench/run.sh \
    --model "mlx-community/Llama-3.2-1B-Instruct-4bit" \
    --mode before-after \
    --base-bin ./spindll-old \
    --head-bin ./spindll-new

# Tighter threshold, gRPC protocol
bench/run.sh \
    --model "mlx-community/Llama-3.2-1B-Instruct-4bit" \
    --mode before-after \
    --base-ref next \
    --protocol grpc \
    --threshold 3
```

| Flag | Default | Description |
|------|---------|-------------|
| `--base-ref REF` | — | Git ref for baseline (branch, tag, SHA) |
| `--head-ref REF` | — | Git ref for candidate (default: current release build) |
| `--base-bin PATH` | — | Pre-built baseline binary (overrides `--base-ref`) |
| `--head-bin PATH` | — | Pre-built candidate binary (overrides `--head-ref`) |
| `--protocol PROTO` | http | `http` or `grpc` |
| `--pairs N` | 20 | Base/head request pairs after the warm-ups, 6 or more |
| `--threshold N` | 5 | Decode tok/s drop, in %, that fails the gate |

### In-process bench (`spindll bench`)

Compare any two models directly without a running server — GGUF vs GGUF,
MLX vs MLX, or mixed. Requires the `bench` feature:

```bash
cargo build --release --features cli,bench
./target/release/spindll bench MODEL_A MODEL_B --runs 5
./target/release/spindll bench MODEL_A --json
```

---

## Workload options

| Flag | Default | Description |
|------|---------|-------------|
| `--runs N` | 10 | Measured runs per engine |
| `--warmup N` | 3 | Warmup runs discarded per engine |
| `--max-tokens N` | 200 | Max completion tokens |
| `--temperature F` | 0.0 | Sampling temperature (0.0 = greedy) |
| `--top-p F` | 0.95 | Nucleus sampling threshold |
| `--top-k N` | 40 | Must remain `40`; HTTP benchmark paths cannot override `top_k` |
| `--seed N` | 42 | RNG seed |
| `--prompts P,P,...` | built-in pool | Comma-separated prompts to cycle across runs |
| `--cooldown N` | 5 | Seconds between phases (thermal/memory settle) |
| `--prompt-tokens N` | 0 | `bench` only: send each run about N tokens of prose instead of the prompt pool, with a first line of its own so no run reuses another's cache |
| `--turns N` | 1 | `bench` only, over HTTP (`--phase spin-http`): each later turn of a run sends the chat so far and a short question, as a chat client does |

When `--prompts` is not given, the bench binary cycles through four built-in
prompts. The cycle starts with the warmup runs, so with the default 3 warmups
only the first of the 10 measured runs (the fourth prompt) is a cold cache
miss, and runs 2-10 are warm cache hits. That one cold run is why mean and
median diverge in TTFT results.

`top_p` is applied across the HTTP and gRPC benchmark paths. `top_k` is fixed
at `40`, because the OpenAI-compatible HTTP endpoints used by the benchmark do
not expose a `top_k` override.

---

## Endpoints

| Flag | Default | Description |
|------|---------|-------------|
| `--url-mlx` | `http://localhost:1234` | mlx-engine (lm-studio) HTTP base URL |
| `--url-spin` | `http://localhost:8080` | spindll HTTP base URL |
| `--grpc-host` | `localhost` | spindll gRPC host |
| `--grpc-port` | `50051` | spindll gRPC port |
| `--http-port` | `8080` | HTTP port the script starts spindll on; `--url-spin` follows it unless set |
| `--spin-port` | `50051` | gRPC port the script starts spindll on; `--grpc-port` follows it unless set |
| `--spindll-bin` | `target/release/spindll` | spindll binary the script starts; the default one is built if missing |

---

## Output

| Flag | Default | Description |
|------|---------|-------------|
| `--output PATH` | `bench/results/<date>_<model>.md` | Markdown report path (`before-after` adds `before-after_` to the default name). Each run's prompt and generated text go to a `.txt` file of the same name; `before-after` keeps every request, with its pair and reply, in a `.jsonl` file instead |

---

## Understanding the results

**TTFT (time to first token)** — includes prompt processing (prefill). With
the prompt KV cache enabled, repeated prompts skip full prefill; only the
first occurrence of each prompt in a run is a cold miss.

**Tok/s** — decode-only throughput, computed as `(completion_tokens - 1) /
(total - TTFT)`. The first token is generated during the TTFT/prefill window,
so it is excluded from both the numerator and the time interval. This isolates
decode speed from prefill effects.

**Total** — wall time for the full streamed response.

**Prefill (tok/s)** — with `--prompt-tokens`: the prompt tokens the server
read (its usage's `prompt_tokens`, less the `cached_tokens` it reused) over
the TTFT. Shown for first turns only, since a later turn reads only what is
new.

**t1 / t2+ rows** — with `--turns`, each engine gets a row for the first turns
and one for the later ones, whose TTFT shows what the cache saves.

**Mean vs median** — when prompts cycle, mean includes cold-miss runs; median
better represents steady-state (warm) performance.

**gRPC vs HTTP** — gRPC TTFT is consistently lower because it avoids HTTP
framing and JSON serialization overhead on the transport path.

**Cooldown** — the default 5s pause between phases lets thermals and memory
settle, reducing systematic bias from running engines sequentially.
