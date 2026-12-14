# regress

End-to-end checks for spindll. `regress` drives a built `spindll` binary the
way a user does: it pulls small models, runs them, starts the server and calls
its APIs, and checks the replies, where the model ran and how fast. Every
machine runs the same checks with one command, so a release is tested the same
way each time instead of by hand.

Unit tests (`cargo test`) cover the modules. `regress` covers what they can't
reach: the store on disk, the server, a real model on a real GPU. That needs a
GPU and a model, so it runs on the machines, not in CI.

## Run it

Build spindll, then run the profile for the machine:

```bash
cargo build --release --features cli,http,vision,mlx   # on a Mac
cargo run -p regress --release -- --profile mac-mlx
```

| Profile | Machine | GGUF models run on |
|---|---|---|
| `mac-mlx` | Apple Silicon, a build with MLX (the release download is one) | Metal, plus the MLX checks |
| `mac-metal` | Apple Silicon, a build without MLX | Metal |
| `windows-vulkan` | Windows, a Vulkan build (the release download is one) | Vulkan |
| `windows-cuda` | Windows, a CUDA build | CUDA |
| `linux` | Linux, or WSL | the CPU (`--device vulkan` or `--device cuda` for a GPU) |

To test a release download instead of a local build, pass `--bin`:

```bash
cargo run -p regress --release -- --profile windows-vulkan --bin C:/spindll/spindll.exe --gpu "RTX 3080"
```

Other options:

- `--gpu "RTX 3080"`: the GPU llama.cpp uses must have this in its name.
- `--min-tok-s 300`: the speed floor for the small text model. The defaults
  (40 tokens/s on Metal, 150 on Vulkan and CUDA, 5 on the CPU) only catch a
  model running in the wrong place. The report shows the measured speed, so
  set the floor per machine once you know it.
- `--only server,mlx`: run some groups only. The `gpu` group runs only when
  named this way: it downloads 8 GB of models.
- `--keep`: keep the throwaway homes to look inside them.
- `--out DIR`, `--hf-home DIR`: where the report goes, and which HuggingFace
  cache to reuse downloads from.

It prints a table and writes `summary.md` (for people, and for release
notes), `report.json` (for tools) and every command's full output in `logs/`,
under `target/regress/<time>-<profile>/`. The exit status is 0 when nothing
failed.

## What it checks

| Group | Checks |
|---|---|
| `store` | pull from HuggingFace; `list`; a re-pull repairs a broken entry, whose error names the `pull` and `rm` that fix it and which `list` marks missing; pull, run and `rm` an Ollama model; `import --from-hf` |
| `run` | a one-shot run answers correctly; the model runs on the expected device with every layer on the GPU |
| `vision` | pull a vision model and its projector; it names the colour in an image; `--quant` matches a quant whatever its case; `rm` refuses a name that matches two quants; `list` gives each quant a name `rm` accepts; removing one quant leaves vision working for the other |
| `server` | `serve` answers `/health` and writes its lockfile; its first chat after loading is not much slower than the next, and a warm chat meets the speed floor; it listens on this machine only unless `--host` says otherwise, and answers only pages and host names on this machine; `/v1/models` lists the model once; `/v1/chat/completions`, plain and streamed; a reply cut at `max_tokens` reports `length` and counts every token; `/v1/messages`; `/v1/responses`; a second question under the same long system prompt reuses it, an exact repeat reads one token and gives the same reply, and a chat that another chat replaced picks up where it left off; `/models/{id}/unload` and `/load` swap the model out and back; the server stops cleanly on SIGTERM and removes its lockfile; with `--batch-slots 2`, two chats at once both answer and the server still stops cleanly |
| `mlx` | the same, for an MLX model, plus a prompt-cache hit giving the same reply as a cold run, and a model whose files are gone saying what fixes it and being repaired by a re-pull; the MLX copy of SmolVLM names the colour in an image and answers a text chat; gemma-3 stops at the end of its turn (`mac-mlx` only) |
| `cleanup` | `rm` deletes the store entry and keeps the HuggingFace download |
| `gpu` | on a discrete GPU (Vulkan and CUDA profiles), two models that don't both fit at a 16,384-token context, Llama-3.1-8B then gemma-3-4b: the second evicts the first and keeps 70% of its speed alone (the faster of two chats), instead of running partly from system RAM |

A last check confirms the real `~/.spindll/registry.json` and the server
lockfile were left alone.

The device check reads llama.cpp's own "using device" and "offloaded N/N
layers to GPU" lines, which spindll logs from 0.10.0-rc.5. On older binaries
it is skipped.

## What it touches

- Each run uses throwaway homes in its output directory, with `HOME`,
  `USERPROFILE` and the temp dir pointed there. The real store and a running
  server's lockfile are never used.
- Pulls go through a link to your HuggingFace cache, so the test models
  (about 1.3 GB the first time) are downloaded once and shared with your own
  pulls. The Ollama model (92 MB) lands in the throwaway store, so every run
  downloads it again.
- `import --from-hf` scans the whole cache, so it gets a private cache holding
  one model as a hard link.
- It never runs `rm --purge`, which can delete files outside the store.

## Adding a check

A fix whose behaviour only shows end to end lands with a check here, in the
same PR (REVIEW.md asks reviewers for it). Checks live in `src/checks.rs`,
in the group that sets up what they need. Keep them deterministic: small
models, `temperature: 0` on the server, and answers checked for a word
rather than a sentence.
