# Benchmark results

spindll serving one model over its OpenAI-compatible HTTP API, measured by
the `bench` client on the same machine. December 2026, spindll 0.10.2 with
GGUF prefix reuse (#148).

## Results

Medians of 10 runs. Each run is a three-turn chat that opens with a
2,000-token prompt.

| Machine | Backend | Model | Prefill | Decode | First token, first turn | First token, later turns |
|---|---|---|---:|---:|---:|---:|
| Apple M4, 16 GB | MLX | Qwen2.5 3B | 501 tok/s | 38.5 tok/s | 4.03 s | 124 ms |
| Apple M4, 16 GB | GGUF, Metal | Qwen2.5 3B | 468 tok/s | 39.8 tok/s | 4.22 s | 111 ms |
| Apple M4, 16 GB | MLX | Llama 3.1 8B | 209 tok/s | 18.1 tok/s | 9.67 s | 250 ms |
| Apple M4, 16 GB | GGUF, Metal | Llama 3.1 8B | 195 tok/s | 18.0 tok/s | 10.16 s | 226 ms |
| RTX 3080, 10 GB | GGUF, CUDA | Qwen2.5 3B | 8,491 tok/s | 193.6 tok/s | 0.23 s | 16 ms |
| RTX 3080, 10 GB | GGUF, CUDA | Llama 3.1 8B | 3,777 tok/s | 111.4 tok/s | 0.52 s | 23 ms |

- **Prefill:** the prompt tokens the server read before the first token of
  the first turn, per second.
- **Decode:** tokens per second after the first, over the first turn's
  200-token reply. Later turns decode within 5% of it.
- **First token, later turns:** turns 2 and 3 send the whole chat again,
  about 2,270 tokens, and the earlier turns are still in the GGUF model's
  context (prefix reuse) or in the MLX prompt cache. With GGUF the server
  reads only the 18 or so new tokens and reports the rest as `cached_tokens`
  in the usage. MLX doesn't report the count, but its times show the same
  reuse.

Spread over the 10 runs, min to max:

| Machine | Backend | Model | First token, first turn | First token, later turns | Decode |
|---|---|---|---:|---:|---:|
| Apple M4 | MLX | Qwen2.5 3B | 3.93-4.18 s | 115-215 ms | 33.7-42.5 tok/s |
| Apple M4 | GGUF, Metal | Qwen2.5 3B | 4.16-4.28 s | 98-119 ms | 38.6-41.0 tok/s |
| Apple M4 | MLX | Llama 3.1 8B | 9.26-10.20 s | 229-312 ms | 16.9-18.9 tok/s |
| Apple M4 | GGUF, Metal | Llama 3.1 8B | 9.73-11.98 s | 189-282 ms | 14.3-19.0 tok/s |
| RTX 3080 | GGUF, CUDA | Qwen2.5 3B | 0.23-0.25 s | 16-23 ms | 187.7-195.4 tok/s |
| RTX 3080 | GGUF, CUDA | Llama 3.1 8B | 0.51-0.67 s | 22-30 ms | 104.4-112.5 tok/s |

## Method

Server, a fresh one for each model, with everything but the context size
left at its default (prompt caches on):

```bash
spindll serve --ctx-size 4096
```

Client:

```bash
cargo build --release --bin bench --features cli
./target/release/bench --model <model> --phase spin-http \
    --prompt-tokens 2000 --turns 3 --runs 10 --warmup 3
```

- The first message of each run is about 2,000 tokens of prose (2,017 to
  2,019 with these tokenizers). Its first line is its own, so no run reuses
  another run's cache. Turns 2 and 3 add the reply and a short question.
- Greedy sampling, seed 42, up to 200 tokens a reply. Every first-turn
  reply ran to 200; the shorter questions of turns 2 and 3 got 39 to 200.
  Three warm-up runs first, not counted.
- Models, with byte-identical GGUF files on both machines:
  - GGUF: Ollama's Q4_K_M builds, from `spindll pull qwen2.5:3b` and
    `spindll pull llama3.1:8b` (sha256 `5ee4f07c…` and `667b0c19…`).
  - MLX: `mlx-community/Qwen2.5-3B-Instruct-4bit` and
    `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`.

  MLX 4-bit and GGUF Q4_K_M are different quantizations, so an MLX row and a
  GGUF row compare backends, not identical weights.
- Builds: `cargo build --release` with `cli,http,mlx,vision` on the Mac and
  `cli,http,cuda,vision` on the PC. llama.cpp comes through llama-cpp-2
  0.1.161, MLX through mlx-swift-lm 3.33.0.

## Hardware

- Apple M4 (10-core CPU, 10-core GPU), 16 GB, macOS 15.8.3. A desktop in
  use: other apps stayed open, and 6.6 to 8 GB of memory was free when each
  server started. Every GGUF layer ran on the GPU.
- NVIDIA GeForce RTX 3080, 10 GB, driver 621.24, Windows 11 (build 26100),
  CUDA 13.2. Every layer ran on the GPU.
