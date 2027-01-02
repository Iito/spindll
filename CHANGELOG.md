# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- **The model lists say which models take images** — `vision` on the HTTP `/models` entries and the gRPC `ModelInfo`, and `capabilities.vision` on `/v1/models`: true for a GGUF with a projector beside it and for an MLX model whose `config.json` has a `vision_config`, and false on builds without the `vision` feature. Nothing marked MLX vision models before, since the registry's projector path covers GGUF only, so a client couldn't tell a text-only MLX model from a vision one, and an image sent to a text-only model failed only once it reached generation. `ModelEntry::takes_images()` gives library users the same answer.
- **GGUF models reuse prompt prefixes across requests** — every request made a new llama.cpp context and read its whole prompt, so a chat re-read its full history each turn, and a new question under the same system prompt re-read that prompt; the KV caches only matched a prompt exactly. Each GGUF model now keeps one context open between requests, and a request keeps the KV state of the longest prefix (16 tokens or more) its prompt shares with the request before, and reads only the rest. An exact repeat reads its last token. The context's KV cache is the one the memory budget already counts for the model; an embedding or image request frees it before making a context of its own. When the live context doesn't hold the prompt, the exact-match KV caches are still checked first, and a prompt sent through `Prefill` is saved to them as before, so it's found again after other conversations have replaced the live one; plain chats no longer save every prompt to them before their first token. A request that finds the context busy runs in a context of its own; callers with different encryption keys never share a prefix; and recurrent and hybrid models reuse only a prompt that extends what's held, since they can't drop part of a sequence. Images, embeddings and `--batch-slots` keep their own contexts. `serve --no-prefix-reuse` and `ModelManager::set_prefix_reuse(false)` turn it off, and `spindll bench` turns it off so its runs read their prompts in full.
- **A GGUF chat that another one replaced picks up where it left off** — with one live context per model, two chats taking turns, or a chat that ran while another held the context, read their whole prompts again. When a request keeps less than half of the previous prompt, that conversation is now saved to the in-memory KV cache before it goes, and a request the live context doesn't cover starts from the saved prompt or conversation it shares the longest prefix with, when that keeps at least 16 tokens more and an eighth of the saved state's length. A request that finds the live context busy does the same in a context of its own, and saves its conversation when it ends. A saved conversation that a request picks up leaves the cache until it's replaced again, so chats taking turns don't pile up copies. Saved conversations count against the in-memory cache's budget (`--kv-ram-cache`, 512 MiB by default for `serve`; library users turn it on with `enable_kv_ram_cache`); one the budget can't hold isn't copied, nor is one whose prompt was cut to fit the context, and a caller with another encryption key never finds them. With `--no-prefix-reuse` the cache matches whole prompts only, as before.
- **A GGUF chat the in-memory KV cache pushes out is kept on disk** — once the in-memory cache's budget pushed a saved conversation out, it was gone, so a chat that came back after several others read its whole prompt again: 10.0 s for 2,000 tokens of Llama 3.1 8B on an Apple M4, slower than a new chat. It now goes to the disk tier, written by a thread of its own so no request waits on it, and comes back in 0.81 s. A returning chat of 512 tokens or more starts from there when that keeps at least 64 tokens more than the in-memory cache can offer. One too large for the in-memory budget goes straight to disk. The file holds the bytes llama.cpp wrote for the conversation, checked against their SHA-256 before llama.cpp reads them back; for a caller with an encryption key, the file and the tokens recorded in the index are sealed with that key. Conversations and saved prompts share the disk budget (`--kv-cache`), and leave it least recently used first.
- **Responses report the prompt tokens a model reused** — `usage.prompt_tokens_details.cached_tokens` on `/v1/chat/completions` and `/v1/completions`, `usage.cache_read_input_tokens` on `/v1/messages` (where `input_tokens` then counts only the rest, as in Anthropic's API), `usage.input_tokens_details.cached_tokens` on `/v1/responses`, which always said 0, `cached_tokens` in gRPC's `UsageStats`, and `cached_tokens` on the log line each generation ends with.
- **Models are budgeted against a discrete GPU's own memory** — the model manager counted every machine's models against system RAM, so on a discrete GPU a second model loaded into memory the GPU didn't have: on an RTX 3080 (10 GB), gemma2:9b next to llama3.1:8b ran partly from system RAM at 6.2 tokens/s against 90 alone. spindll now sizes a GGUF model for the GPU from its metadata (weights, KV cache and compute buffer, 0.2 to 5.5% above what CUDA allocated for four models) and, before a load, evicts models from the GPU, by priority and least recently used first, until the new one fits with a 512 MiB margin. A model too big for the empty GPU gets the layers that fit and runs the rest on the CPU, except with CUDA on Windows, whose driver keeps what doesn't fit in system RAM, which ran faster, so there it loads whole. A load or a request that fails says what the model needs of the GPU and what the GPU has.
- **On a Mac, models count against Metal's recommended limit** — Apple Silicon's GPU shares RAM, but past the part Metal recommends for the GPU (10.7 of 16 GB on an M4, 17.8 of 24 GB on an M4 Pro) macOS pages its memory and models slow down. MLX and GGUF models now leave Metal's memory by priority and least recently used before a load that won't fit, and a model too big for all of it loads whole with a warning, as mlx-lm does. An MLX model is sized from its `config.json`.
- **Eviction priority from the CLI and over HTTP** — only gRPC's `Load` could set a model's priority. `spindll serve <model> --priority high`, `spindll load --priority` and `"priority"` on `POST /load` now set it (`low`, `normal` or `high`), and a load evicts only models of its own priority or lower, as Kubernetes preempts only lower priority classes. A load that can't fit next to models of a higher priority fails, naming them.

### Changed

- **The disk KV cache defaults to 3 GB** — at 2 GB, behind the 512 MB in-memory tier, it held about nine chats that each opened with 2,000 tokens on an 8B model, so after ten such chats the first one was gone and was read again in full: 9.6 s for an MLX model on an Apple M4, slower than a new chat. At 3 GB it comes back from disk in 0.54 s, and memory doesn't grow. GGUF chats go to the same tier now (above).
- **`KvRamCache` holds `SeqBytes`, and `insert_conversation` takes the caller's key** — the in-memory KV cache's snapshots were llama-cpp-2's opaque `SeqState`, whose bytes can't be read, so a conversation it pushed out couldn't be written anywhere. They're now `SeqBytes`, the bytes llama.cpp wrote, which only `SeqBytes::capture` and a checked read from disk can produce. A library user who calls `insert_conversation` passes the caller's encryption key, or `None`, for the copy on disk. `--kv-cache` still sets the size, and `--no-kv-cache` turns it off.
- **`GenerateResult` gains `cached_tokens`** — a backend that builds one by hand needs the new field, or `..Default::default()`. `cache_hit`, and the `cache_hit_rate` metric, now count a reused prefix as a hit.
- **llama.cpp moves from October 5 to December 4, with llama-cpp-2 from git** — 0.1.161, the newest llama-cpp-2 on crates.io (November 3), bundles llama.cpp from October 5, so llama-cpp-2 and llama-cpp-sys-2 now come from llama-cpp-rs on GitHub at `8057364c9` (0.1.162), which bundles llama.cpp `1579b0254` of December 4. On an RTX 3080 with CUDA, eight chats at once on batch slots with Llama 3.1 8B get 656 tokens/s in total instead of 400, and one chat decodes in 8.50 ms a token instead of 8.86. On an M4 the speed is the same. llama-cpp-sys-2 now ships its bindings, so a build no longer runs bindgen. A source build checks llama.cpp out from git as a submodule, and one of its paths is longer than Windows' 260 characters: on Windows, run `git config --global core.longpaths true` before building. An app that lists llama-cpp-2 itself next to spindll has to take it from the same commit: with a crates.io version, Cargo reports a conflict over `links = "llama"`, or quietly picks llama-cpp-2 0.1.4. spindll goes back to a crates.io version once a release carries this llama.cpp.

### Fixed

- **Greedy replies no longer sort the whole vocabulary on every token** — at temperature 0 the sampler chain's temperature step set every logit but the top one to minus infinity, and top-k then sorted all of them on every token: 128,256 for Llama 3.1. A temperature-0 reply now takes the top token directly, which is the token the chain picked. On an RTX 3080 that's 0.1 ms less per token for Llama 3.1 8B (8.89 to 8.80 ms). The batch slots and image chats take the same path.
- **An MLX chat's reply ends with its last token** — the MLX path saved each chat to its prompt cache before it ended the response, and a chat too big for the in-memory budget is written to disk there: the response's end came 0.5 to 1.5 s after the last token for a 5,000-token chat with Llama 3.1 8B on an M4, where mlx-lm takes 3 to 55 ms. A client that times decode to the end of the stream saw that as slower decoding. The bridge now reports the reply complete before the save, so the response ends right away, and the next request to that model waits for the save to finish, so a returning chat still finds what was saved.
- **MLX models report the prompt tokens their cache supplied** — the MLX path always reported 0 cached tokens and no cache hit, so the cached counts in every response's usage, on the log line and in gRPC, and the `cache_hit_rate` metric, said nothing was reused even when the prompt cache served almost all of a prompt: a returning 8,000-token chat with Qwen2.5 14B on an M4 Pro reported 0 of 7,914 tokens cached, and got its first token in 0.85 s where reading it again took 65 s. The bridge now reports the prefix it restored, as GGUF does.
- **The KV cache estimate uses the head size a model names** — spindll sized a model's KV cache with n_embd / n_head as the head size, which is wrong for models that name their own: gemma-3-1b's heads are 256 wide, not 288, and Qwen3-0.6B's are 128, not 64. It overestimated gemma-3's KV cache, so it picked a smaller context than fit and evicted models early, and underestimated Qwen3's, so it could pick a context that didn't fit in memory. GGUF models now use the head sizes their metadata names, as llama.cpp does, and MLX models the `head_dim` in config.json. MLX vision models, whose language settings sit under `text_config`, were counted as needing no KV memory at all; SmolVLM-256M now counts 23,040 bytes per token.
- **Batch slots get tool calling and the start-token fix** — the batch scheduler took only some of a request's settings, so under the `grammar` feature a forced tool call on a batch slot ran without the grammar that keeps it valid, and it tokenized prompts itself, so a chat template that writes its own start token got two on models that add one (gemma's, for instance), which can make the model end its turn at once. It now takes all of a request's settings, builds the same grammar sampler as the other paths, and tokenizes through the same function.
- **MLX replies report their prompt tokens** — the Swift bridge passed back only the number of tokens it generated, so `usage.prompt_tokens` was 0 for every MLX text request, and image chats reported a guess of a quarter of the request's JSON length. The bridge's three generate calls now report the prompt's token count too: the encoded prompt, the rendered chat with any prefix the prompt cache supplied, or the prepared image input with the image's tokens.
- **gRPC streams say `length` when a reply reaches `max_tokens`** — the last frame of a Chat stream said `"stop"` whenever no tool fired, on GGUF and MLX alike, so a client couldn't tell a cut-off reply from a finished one; the HTTP API already said `"length"`. Chat now follows the same rule, and the last frame of a Generate stream gains a `finish_reason` field of its own.
- **gRPC `Status` reports VRAM** — its `total_vram`, `used_vram` and `available_vram` were always 0, so a client saw no GPU memory even with 6.6 GB of it in use. They now come from llama.cpp's backends: the discrete GPUs, or the integrated ones when there is no discrete GPU. On Apple Silicon that's Metal's recommended working set and what the process has allocated on the GPU, MLX models included. `spindll status` prints them on a line of their own.
- **Batch slots use the model that is already loaded** — with `--batch-slots`, the batch scheduler loaded the GGUF a second time. The weights then counted twice against the memory budget and against Metal's limit, and a discrete GPU held two copies, so Llama 3.1 8B with 4 slots was refused on a 16 GB M4 ("model needs 9.2 GB but budget is 8.5 GB"). The scheduler now runs its context on the model's own weights. The GPU budget also counted a single context however many slots a model had, and now counts one for each. On an M5 Max with 48 GB, Llama 3.1 8B with 4 slots of 8,192 tokens takes 8.6 GB of Metal's memory, down from 12.9, and counts as 9.1 GB; it used to count as 10.5. Unloading or evicting a model with batch slots now waits for the replies it is still writing, up to 10 s, so its memory is free once that returns. For library users, `LoadedModel::scheduler_size_bytes` is gone, and `MemoryBudget::load_budget_with_scheduler` is now `load_budget`, with no overhead to pass.
- **Requests on batch slots are computed together** — llama.cpp computes a batch in one pass only while its requests' slots are in order, and starts another pass wherever they aren't. The batch scheduler listed them in no particular order, so most steps took several passes, and more slots added little speed. They now go in order, and a new request takes the lowest free slot. On an M5 Max, eight chats at once with Llama 3.1 8B get about 470 tokens/s in total, up from 136 to 207, and four get about 260, up from about 120. The scheduler also allocated a batch the size of its whole context for every step, and now keeps one.
- **A chat that ends no longer slows the others on batch slots** — a chat that ends leaves its slot free, and a free slot between busy ones split the pass again, so chats of different lengths got about half the speed of equal ones. When all of a model runs on a GPU, up to 6 free slots in a row now compute a token that nobody reads, which costs much less than another pass. With Llama 3.1 8B, eight chats of different lengths at once get 307 tokens/s in total on an M5 Max, up from 185, and 298 on an RTX 3080, up from 192. Where an extra token costs more than it saves, the gaps stay: on a CPU, and in mixture-of-experts models, whose tokens each read experts of their own. For library users, `BatchScheduler::run` takes whether to fill them.
- **A server started right after another one stops gets its memory** — without `--budget`, the memory budget is what is free at start, and macOS gives back what a big model held only a moment after its program has ended. On an M5 Max with 48 GB, a server restarted right after one that held 20 GB measured 13.8 GB free instead of 29.9 and refused the model it had just run ("model needs 20.6 GB but budget is 13.8 GB"). A load that doesn't fit this default budget now has the free memory measured again before it's refused, for up to 5 s after the start, and raises the budget when it fits. For library users, that is `ModelManager::set_remeasure_budget`, off by default.
- **A model that takes images counts the context they use next to batch slots** — image requests don't go through the slots, so they open a context of their own. The GPU budget counted it, and the memory budget didn't.
- **The in-memory KV cache works without the disk tier** — it only ran inside the disk tier's branch, so a library user who called `enable_kv_ram_cache` without `enable_kv_cache` got no cache at all. Either tier now works on its own.
- **A model counts as in use until its request ends** — eviction picks the least recently used model, and a model's last use was stamped when its request started, so a model still answering could look idle and be evicted from under its request.
- **A load with nothing left to evict fails instead of panicking** — loads in system RAM aren't serialized, so another load could evict the last model this one was allowed to, and the pick panicked.

## [0.10.2] - 2026-12-06

### Fixed

- **Unloading an MLX model gives its memory back** — MLX keeps the buffers of freed arrays in a cache for reuse, and spindll never cleared it. So unloading or evicting an MLX model freed none of its memory until other MLX arrays reused it, and a GGUF model loaded next, or any other program, had that much less: on a Mac, gemma-3-1b's 718 MiB were still allocated, on the GPU and so in RAM, after its model was freed. The bridge now clears MLX's cache when it frees a model, and the memory drops back to where it was before the load.

## [0.10.1] - 2026-12-05

### Fixed

- **MLX chats stop at the end of the model's turn** — gemma-3's MLX conversions list only `<eos>` as a stop token in config.json, and keep `<end_of_turn>`, which ends every reply, in a generation_config.json those repos leave out. So on MLX a gemma-3 reply ran on past its turn to `max_tokens`, printing `<end_of_turn>` markers and stray text: asked for three colours at temperature 0, gemma-3-1b answered in 13 tokens and then filled the other 67 of an 80-token limit. The MLX path now also stops on the end-of-turn tokens llama.cpp stops on (`<end_of_turn>`, `<|im_end|>`, `<|eot_id|>`, `<end_of_utterance>` and the like) when the vocabulary has them, and on generation_config.json's `eos_token_id` when a repo ships one. GGUF models already stopped there.
- **SmolVLM image chats on MLX work instead of killing the process** — mlx-swift-lm reads the `Idefics3Processor` config SmolVLM repos declare with a processor that resizes every image to 384 px and adds a single image token. SmolVLM-256M and -500M take 512 px images, so MLX failed a shape check ("Shapes (1,576,768) and (1,1024,768) cannot be broadcast") and aborted spindll, and on a Mac `pull` picks the MLX copy of SmolVLM. Those configs now go to mlx-swift-lm's SmolVLM2 processor, which reads the image size from the model, tiles large images and renders the chat template: SmolVLM-256M names the colour of a red circle.
- **An MLX error in an image chat fails the request, not the process** — MLX reports an error such as a shape mismatch by aborting the process unless a handler catches it. Image chats now run under one, so a model the bridge can't feed fails that request with an error and the server keeps running.
- **SmolVLM text chats on MLX reach the model** — its chat template shows a message's text only when it comes as typed parts, so the plain strings spindll sent rendered as empty turns and the model answered a question nobody asked: "What is the capital of France?" got "The main difference between plants and trees is...". The MLX path now checks the template once at load and sends typed parts when only those render, as the GGUF path has since 0.10.0.
- **`mlx.metallib` lands next to the binary again with Cargo 1.100** — `build.rs` found the profile directory by going three levels up from OUT_DIR, and Cargo 1.100 puts OUT_DIR one level deeper (`build/spindll/<hash>/out` instead of `build/spindll-<hash>/out`). The copy meant for `target/release/` went to `target/release/build/`, so an app that packaged `target/release/mlx.metallib` with its binary shipped without it and, in a read-only bundle, lost MLX. spindll's own binary was unaffected, since it carries the library and writes it out at first start. `build.rs` now takes the directory above OUT_DIR's `build` directory, which is right under both layouts, and `spindll::backend::mlx_swift::metallib()` hands an embedding app the library's bytes to put in its bundle itself (see `docs/api-rust.md`).
- **`--batch-slots` serves two requests at once** — the batch scheduler made its llama.cpp context with the default of one sequence, and llama.cpp refuses a batch holding a sequence id past that, so as soon as a second request joined a running one, both failed with HTTP 500 ("Decode Error -1: n_tokens == 0", llama-cpp-2's name for the refusal). The context now has one sequence per slot.
- **A server with `--batch-slots` stops cleanly** — its schedulers' threads still held their llama.cpp contexts when the process exited on SIGTERM or Ctrl-C, and on a Mac ggml-metal's teardown aborted it (exit 134, `GGML_ASSERT([rsets->data count] == 0)`). Dropping a `ModelManager` now ends its batch schedulers and waits for them.
- **A hybrid model answers a prompt it has seen before** — on a KV cache hit, spindll cuts the restored state's last token back to read it again for its logits. llama.cpp refuses that cut for recurrent and hybrid models (LFM2, Granite 4.0 H, Falcon-H1, Nemotron-H, Qwen3-Next, Mamba, RWKV), whose state can't be rolled back one token, and the refusal went unnoticed: the token was decoded a second time, and `serve` failed every repeat of a prompt with "Decode Error -1: n_tokens == 0". The prompt is now read in full when the cut is refused.

## [0.10.0] - 2026-12-02

### Added

- **`spindll serve <model>`, `spindll load`, `spindll unload`** — `serve` takes an optional model and preloads it before the ports open, so the server only accepts traffic once the model is ready and a failed load exits non-zero instead of leaving a warm-looking server with nothing in it. `load` / `unload` drive a running server over gRPC (`--port`, else the server's lockfile), which works on `--features cli` builds and servers started with `--http-port 0`.
- **`--kv-scheme` compresses the KV cache of MLX models** — `serve` and `run` take one of mlx-swift-lm's KV cache schemes, such as `turbo8v3` (TurboQuant: 8-bit keys, 3-bit values) or `affine8`. The KV cache is the memory that grows with every token of context; under `turbo8v3` a cached conversation takes less than half the memory of the prompt cache's default entries, which are kept in f16. It costs decode speed: with a 1.5B model on a base M4 at 16k tokens of context, the TurboQuant schemes decoded at roughly 35–45% of the f16 rate and `affine8` at about 90%. A single long prompt still peaks at f16 size, since the cache is compressed once prefill is done. The scheme works with the MLX prompt cache: reused prefixes stay in its compressed form in RAM and on disk, and on-disk entries are kept per scheme, so switching schemes starts a fresh disk cache rather than restoring state in the wrong layout. Models whose attention writes its KV cache directly, without handling a compressed one (Gemma 2, GPT-OSS, Bitnet, Apertus and Baichuan-M1), keep the f16 cache under any scheme, with a warning at load. `--kv-scheme f16` selects the default. Unknown names fail at startup with a hint. GGUF models are unaffected, and builds without the MLX backend reject the flag.
- **spindll runs on iOS, with a `Scorer` for keyboards and a C API and Swift package to reach it** — a keyboard doesn't generate text: on every keystroke it asks how likely each candidate word is after the text so far. The `Scorer` answers that over a persistent context: setting a new context decodes only the tokens past the prefix it shares with the last one, so a keystroke pays for its new tokens alone, and candidates are scored side by side in KV sequences that share the context's cells. `spindll-ffi` (`ffi/`) builds spindll as a static library with a C API (`ffi/include/spindll.h`: loading, context, next-token log-probabilities, top-k, candidate scoring, greedy extension and token pieces); `scripts/build-ios-xcframework.sh` packages it as `SpindllFFI.xcframework` for the iPhone and the Simulator, iOS 17 and later; and SpindllKit (`ios/SpindllKit`) wraps it in a Swift `Scorer` class whose methods throw `SpindllError`. On an iPhone 16 Pro Max with Gemma 3 270M Q4_0 on the CPU, a keystroke (a context update plus scoring 10 candidates) took 33.9 ms at p50 and 38.5 ms at p95, the model loaded in 66 ms, and the run peaked 34 MB above the app's starting footprint: the same speed as driving llama.cpp directly from Swift, for 2 MB more. The XCFramework defaults to the keyboard build, llama.cpp without Metal, since Metal's setup alone takes 55 MB of a keyboard extension's roughly 76 MB; `--metal` keeps the GPU for an app. On iOS the memory budget comes from the jetsam headroom rather than physical RAM, and the Simulator runs on the CPU, since its Metal returns garbage for llama.cpp's kernels. `docs/IOS.md` has the build steps.
- **A memory-mapped word `Ranker` for keyboards, with a C API and `SpindllKit.Ranker`** — scores a shortlist of candidate words from `.rank` files (TKR3 and TKR4). On iOS the file stays mapped and is read in place, so the weights don't count toward a keyboard extension's ~76 MB: in TsumuKey, where it replaced a pure-Swift ranker that copied its model into arrays, the keyboard's footprint dropped by about 5% of that budget while typing and 9-12% at load. The caller keeps tokenizing, n-gram hashing and word features and passes ids and feature rows. On Apple targets the shortlist path uses Accelerate's BLAS. See `docs/IOS.md`.

### Changed

- **MLX runs on mlx-swift-lm 3.33.0 and mlx-swift 0.33** — up from an mlx-swift-lm `main` commit of 2026-08-17 on mlx-swift 0.31.6, and pinned to a release tag now instead of a commit. The three months of upstream work in between include fixes to rotating KV caches (the prompt-cache path of sliding-window models), prefill over a quantized KV cache through the fused attention kernel, and parallel weight loading. The bridge also stops building mlx-swift-lm's adapter for Apple's FoundationModels framework, which it never used and which has broken on Xcode 27 SDKs. Building with `--features mlx` now needs the macOS 26 SDK, so Xcode 26 or newer: a swift.org toolchain on an older Xcode is no longer enough, and `build.rs` says so before the Swift build starts.
- **The MLX prompt cache reuses prefixes from 16 tokens, down from 64** — shorter matches were ignored, so short prompts re-prefilled even the chat header every prompt opens with, and a repeated short prompt was prefilled from scratch every time. On Qwen2.5-1.5B (Apple M4) first-token latency fell from 78 to 35 ms for fresh short prompts and from 74 to 19 ms for repeated ones. A long prompt that matches only its header in RAM still checks the disk tier.
- **MLX prefills long prompts in steps of up to 2048 tokens, as mlx-lm does** — mlx-swift-lm's default of 512 split a 2k-token prompt into four passes over the weights, each followed by a buffer-cache clear. A prompt over 512 tokens now goes through in steps of up to 2048, with only its last token left for the forward that samples the first output token, so only that token is projected onto the vocabulary. On an Apple M4 Pro the first token of a ~1.9k-token prompt now comes level with mlx-lm's on Llama-3.2-1B (698 vs 699 ms) and 0.9% behind it on Qwen2.5-14B (9484 vs 9403 ms), from 3-4% behind with 512-token steps. On Qwen2.5-1.5B (Apple M4) the answers stay the same, and past 2048 tokens the first token comes about as soon as with 512-token steps. Prefill now holds activations for up to 2048 tokens at a time; a model with a sliding window still caps the step at its window.
- **llama-cpp-2 0.1.154 → 0.1.161** — binding-level upstream updates since 0.9.3: the vocabulary moved off `LlamaModel` into its own type, which spindll now uses; split UTF-8 tokens decode correctly; a use-after-free in `MtmdInputChunks::get` and a mutation behind `&` are fixed; buffer and KV overrides append instead of overwriting the first slot; and there are new `with_tensor_split`, MTP tensor loading and `RopeType::IMRope` options, plus build fixes for Apple, Android NDK and PowerPC targets. The bundled llama.cpp advances from a July 30 to an October 5 upstream snapshot (v0.6.0).
- **`spindll serve` listens on this machine only by default** — the gRPC and HTTP servers were hardcoded to every network interface (`0.0.0.0`) with no way to change it, so anyone on the same network could run inference, pull models onto the disk or delete them: the API has no authentication. Both now bind `127.0.0.1`. The new `--host` flag picks another address; `--host 0.0.0.0` restores the old behaviour, prints a warning at startup, and is what clients on another machine or in a Docker container on Linux need. The lockfile records the address, so `status`, `load` and `unload` still find a server bound to a specific one. For embedders, `grpc::start_server` and `http::start_http_server` now take a `SocketAddr` instead of a port.
- **The HTTP API answers only web pages and host names on this machine** — it allowed every origin (`CorsLayer::permissive()`), so while `spindll serve` ran, any web page open in a browser on the same machine could chat with its models, pull models onto the disk or delete them, even with the server on 127.0.0.1. Browsers may now call it only from pages served on this machine (`localhost`, `*.localhost`, `127.0.0.1` or `[::1]`, on any port and with any scheme, so desktop app webviews count): a request from another site gets 403, and `--cors-origin <origin>` allows one. While the server is on loopback, it also refuses a `Host` that isn't a local name, which stops DNS rebinding, where a site points its own name at 127.0.0.1; `--allow-host <name>` adds one, such as a reverse proxy's. Clients that send no `Origin`, such as curl and the SDKs, are unaffected. For programs that embed spindll, `http::router` gets the same policy, and `http::router_with` and `http::start_http_server_with` take a `WebAccess` to open it further.
- **The Vulkan builds keep an integrated GPU out of llama.cpp's device list when there's a discrete one** — llama.cpp's Vulkan backend takes every discrete and integrated GPU it finds. On Windows and Linux, `serve`, `run` and `bench` now list the GPUs through the Vulkan loader at start-up and, when there is a discrete one, hide the integrated ones by setting `GGML_VK_VISIBLE_DEVICES` to the discrete GPUs, and the log says so. A `GGML_VK_VISIBLE_DEVICES` you set yourself still wins. On Windows, programs that embed spindll get the same when their first model loads; on Linux they can call `spindll::backend::prefer_discrete_gpu()` before starting threads.

### Fixed

- **`spindll rm` no longer strips vision from a model you kept** — a vision repo ships one projector file shared by every quant variant it holds, and removing any single variant deleted it. The variants you kept stayed listed and loadable but silently lost image support, with nothing left on disk to recover from. The projector now survives for as long as any remaining model in its directory can use it — including the variants that record no path of their own and find it by scanning, which is how every model pulled as plain GGUF reaches it.
- **`spindll rm <repo>` refuses an ambiguous name instead of guessing** — when a repo holds two or more variants, the bare repo name matched whichever entry the registry happened to iterate first, so which model got deleted varied between runs. An ambiguous name now fails with the list of matching models so you can name one exactly; `DELETE /models/{id}` is covered by the same guard. Name resolution is stable overall now, so every command that takes a partial name resolves it identically on every run.
- **`spindll run <repo>` loads the variant `spindll pull` would have fetched** — for a repo holding several quants, a bare repo name resolved to whichever filename came first alphabetically. That puts `bf16` ahead of `q4_k_m`, so `run`, `load` and `chat` settled on the full-precision weight — research precision at 3–4× the size, and the one variant the download path itself would never pick. Resolution now applies the same quant preference as `pull`; name an exact variant to override it.
- **A projector that cannot be deleted no longer leaves a phantom entry behind** — when `rm` removed a model's weights but failed to remove its shared projector (a read-only directory, say), it gave up before saving the registry, which went on advertising a model whose file was already gone. The removal is recorded either way now, and an undeletable projector is reported as a warning instead.
- **`spindll pull` and `spindll import` work on Windows when symlinks are allowed** — with Developer Mode on or an elevated shell, hf-hub caches each file as a symlink with a relative target, and spindll hard-linked that symlink into `~/.spindll/models/`, where the target points nowhere. Pulling any Hugging Face GGUF, its mmproj included, failed with "The system cannot find the path specified. (os error 3)", and an import from the Hugging Face cache left entries that couldn't be opened. spindll now links the file the symlink points to, and a re-pull replaces a broken entry an earlier pull left.
- **A model is resident under exactly one name** — loading `llama3.1:8b` and requesting `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` (the id `/v1/models` advertises) put the same weights in memory twice, each counted separately against the eviction budget. Every load path now resolves to the canonical registry key, and `unload` accepts either form.
- **`/load` and `/unload` no longer block an async worker** — both ran their synchronous work inline, stalling in-flight SSE streams on that thread; unload additionally re-reads the whole model to warm the RAM cache.
- **The server shuts down on SIGINT/SIGTERM** — nothing handled either signal, so the lockfile survived every ordinary Ctrl-C and the next client command read a dead server's ports out of it. The lockfile is now also only removed by the process that wrote it, so a second `serve` that fails to bind can't erase a healthy server's record.
- **`spindll serve --ram-cache <model>` no longer swallows the model name** — the optional flag value consumed the positional argument, silently falling back to the default cache size and preloading nothing.
- **`cargo build --all-targets` works without extra features** — the benchmark client at `src/bin/bench.rs` was picked up as an ordinary binary with no feature gate, so any all-targets build or `cargo clippy --all-targets` on a default-feature checkout failed on missing argument-parsing dependencies. It now declares the `cli` feature it needs and is skipped unless that feature is on.
- **`cargo build --features cli` compiles again** — the Anthropic and Responses dialect modules were not gated behind the `http` feature they depend on.
- **An in-place `cargo build` no longer ships stale MLX GPU kernels** — `build.rs` reused any `mlx.metallib` already in the target directory, so after an mlx-swift update the new binary embedded the old version's kernels. The metallib now carries a fingerprint of the shader sources and compile flags and is rebuilt when they change, and a change to `mlx_bridge/Package.resolved` alone also reruns the bridge build.
- **MLX replies cut off mid-character keep their last text** — when generation stopped partway through a character spread over several tokens (an emoji or a CJK character cut by `max_tokens`), the end-of-reply flush called the detokenizer's `next()` again, which kept withholding the pending text, so the reply lost it. It's now emitted, with U+FFFD in place of the incomplete bytes.
- **MLX prompt-cache hits give the same output as a cold run** — entries were stored as 8-bit snapshots and demoted to 4 bits once another conversation came in, and a hit kept generating into that snapshot, so returning to a conversation could continue it at 4 bits, and 4-bit entries never reached the disk tier. Entries now keep the KV state as computed, in f16, and a hit restores an exact copy of the shared prefix, so greedy output with the cache matches output without it, as in mlx-lm. The RAM budget counts the memory each entry holds, the unused end of its buffers included, and a short entry is copied down to its size when it is stored. The same budgets hold about half as many entries as 8-bit snapshots did; the least recently used are evicted, long ones spilling to disk first. `--kv-scheme` stays the way to trade that exactness for memory. A restore copies only the shared tokens, in one GPU pass, and falls back to a full prefill when a layer can't rewind that far. Entries an older spindll wrote to the disk tier are not reused.
- **MLX Qwen3-VL text chats work** — on Qwen3-VL a short text prompt crashed the server, and on Qwen3-VL and GLM-OCR any prompt-cache hit failed with an error. The bridge passed the prompt as a flat token array where Qwen3-VL expects `[1, L]`, and its cache entries dropped the model state these models continue a cached prefix from: the M-RoPE position offset. Models loaded as a VLM now get `[1, L]` tokens, and entries keep that state in RAM and on disk.
- **Re-importing a model under the same name no longer reuses the old model's KV cache** — models brought in with `spindll import` (a local path or `--from-hf`) recorded no content digest, and the GGUF KV cache is keyed on the model's name and digest, so importing new weights under an old name restored the old model's cached state, which showed up as corrupted output rather than a cache miss. Imports now hash the model as downloads do (the `.gguf` itself, or `config.json` for MLX), re-importing a path whose bytes changed refreshes the entry instead of stopping at "already imported", `--from-hf` fills in the digest of entries recorded before, and a model with no digest runs uncached, with a warning that re-importing it turns caching back on. The RAM tier's restore could also read past the end of a snapshot taken from a differently shaped context; it now goes through llama.cpp's sized per-sequence API, which bounds the read, and a state that doesn't fit is treated as a miss and the request prefills. RAM-tier entries are now stored uncompressed, so they take more of the `--kv-ram-cache` budget, and hits no longer pay for zstd decompression.
- **`usage` counts the tokens a reply actually sampled** — on MLX models `completion_tokens` counted detokenizer chunks rather than tokens, and a token that doesn't complete a character yields no chunk, so the count fell short of the budget spent: a reply cut off at a 700-token cap reported 687, and `finish_reason` said `stop` instead of `length`, leaving clients no way to detect the truncation. The bridge's own count of sampled tokens is reported now. `reasoning_tokens` was off for any model that thinks: tokens held back while the splitter decided whether they began a think-block tag went uncounted, the end-of-stream flush counted as one more token, and streamed replies kept their own count, so the same reply could report 2 reasoning tokens non-streamed and 1 streamed. `reasoning_tokens` and the rest of `completion_tokens` now add up to exactly the tokens sampled, streamed or not, with `</think>` counted toward the answer that follows it.
- **The log shows which GPU a GGUF model runs on** — the "model loaded" line's `device` field came from the build's features, so a Vulkan build printed `vulkan` even when the work ran on the CPU, and llama.cpp's own record never showed: right after start-up, spindll swapped its log filter for one that dropped every llama.cpp line, warnings and errors included. llama.cpp's lines naming each device a model loads onto and how many layers went to the GPU now show at INFO, along with the GPUs the CUDA and Vulkan backends find, and the build-feature field is gone (`gpu_layers` shows what was asked for). Warnings and errors now go to the `llama_cpp` log target, which `RUST_LOG=llama_cpp=warn` shows, and `SPINDLL_LLAMA_LOG=debug|info|warn|error` shows the rest of llama.cpp's log, for diagnosing a backend.
- **`--quant` matches a quant whatever its case** — `spindll pull <repo> --gguf --quant q8_0` found nothing in a repo whose file is `SmolVLM-256M-Instruct-Q8_0.gguf`, though `spindll list` prints that quant as `q8_0`. The match ignores case now.
- **`spindll list` names an f16 quant** — a file spelled `...-f16.gguf`, as ggml-org's are, got no quant tag, so with another quant of the same repo in the store, `list` showed it under the bare repo name, which `rm` refuses as ambiguous. It's listed as `<repo> (f16)` now, and `rm` and `run` take that name. A bare pull also ranks `f16` with the other full-precision files, after every quantized one.
- **`status`, `load` and `unload` reach a server on another address when given its port** — with `--port`, they always connected to 127.0.0.1, so they couldn't reach a server started with `--host ::1` or a LAN address unless the lockfile was used. They take `--host` with `--port` now.
- **Chat templates that only render typed content parts get them** — the template in ggml-org's SmolVLM GGUF loops over `message['content']` as typed parts, so spindll's plain-string turns rendered as nothing. Image chats failed with "number of media markers in text (0) does not match number of bitmaps (1)", and text chats sent the model empty turns: a capital-of-France question came back as "In the realm of business, it is crucial to have a". spindll now checks once per render whether the template drops a plain string and, if it does, passes each turn as a text part, with the image marker inside it, as llama-server does.
- **A model whose files were deleted says how to get it back** — when a model's files go missing from under spindll, as when someone empties the HuggingFace cache by hand, `run` and `serve` failed with a bare "model file missing: <path>" for GGUF, and an MLX model got as far as the bridge, which said only "mlx_model_load returned NULL". Both now say the model's files are gone and name the two fixes: the `spindll pull` that downloads them again, with the flags that land on the same entry, and the `spindll rm` that drops the model.
- **`spindll list` marks a model whose files are gone** — it listed such a model as if nothing had happened, with the size it had when pulled. Its size now reads `missing`, and a line on stderr says how to get it back or drop it.
- **A server's first request no longer waits for GPU kernels to compile** — llama.cpp's Vulkan backend compiles each GPU pipeline the first time a run needs it, so the first request after a model loaded took about 5 s longer than the next ones: 4.6 s against 0.36 s for gemma-3-4b on an RTX 3080. `spindll serve` now runs a short prompt and one generated token through each model it loads, so that cost lands in the load. A one-shot `spindll run` is unchanged, since a warm-up there would only move the cost.

## [0.9.3] - 2026-08-22

### Fixed

- **`spindll pull` mirrors `chat_template.jinja`** — newer HuggingFace repos ship the chat template as a standalone Jinja file instead of a `tokenizer_config.json` field; the MLX download filter skipped it, so affected models silently lost their template. Models pulled before this fix need a re-pull to pick the file up.
- **Missing chat templates are loud, and vision fails fast** — the MLX bridge now probes the tokenizer's template once at load. A template-less model prints a prominent warning with the re-pull remedy; text requests keep the generic ChatML fallback (now with a hint); image requests are rejected with a clear error instead of silently generating image-blind — the template is what inserts the image tokens vision conditioning needs.

## [0.9.2] - 2026-08-21

### Fixed

- **`spindll rm` accepts the names `spindll list` prints** — multi-variant GGUF repos list as `<repo> (<quant>)` (e.g. `cjpais/llava-1.6-mistral-7b-gguf (q8_0)`), but deletion looked the raw string up as a registry key and failed with "not found". Name resolution now understands the display form, disambiguating variants by quant tag; the same resolution applies to `DELETE /models/{id}` over HTTP.
- **`spindll rm` fully removes downloaded artifacts** — deletion previously left the store-materialized `mmproj` projector behind (vision models like LLaVA ship one), let emptied repo/org directories accumulate, and leaked dangling symlinks. All three are cleaned up; directory pruning stops at the first level still holding another variant. Externally-imported models keep their confirmation prompt and never lose source files.

## [0.9.1] - 2026-08-21

### Fixed

- **macOS release artifact: the MLX Metal library loads on macOS 15 again** — `build.rs` now pins `-mmacosx-version-min=15.0` (the `mlx_bridge` platform floor) when compiling `mlx.metallib`. Built on the macos-26 runner it previously defaulted to Metal language 4.0, which macOS 15's loader rejects, so every MLX operation failed with "This library is using language version 4.0 which is not supported on this OS". GGUF was unaffected. v0.9.0's macOS artifact carries the defect; local builds on macOS 15 never did.

## [0.9.0] - 2026-08-21

### Added

- **Anthropic Messages API** — `POST /v1/messages` implements the Anthropic dialect on the shared engine chat path: string/block content, `system`, tools via `input_schema` with `tool_use`/`tool_result` round-trip, `tool_choice` (`auto`/`any`/`tool`/`none`), `stop_sequences` (streamed output holds back partial matches so a stop string split across tokens never leaks), image blocks behind the `vision` feature, and the Messages SSE grammar (named events, no `[DONE]`). Point Claude Code at spindll with `ANTHROPIC_BASE_URL=http://localhost:8080`.
- **OpenAI Responses API** — `POST /v1/responses` serves the stateless subset agent clients use with `store: false`: `input` as string or item array (`message`, `function_call`/`function_call_output`, `developer`→`system`), `instructions`, flat function tools, and the item-based SSE grammar with monotonic `sequence_number`s, terminating in `response.completed` / `response.incomplete` / `response.failed` per spec. Codex CLI works with its default `wire_api = "responses"`. `previous_response_id` is rejected with a clear 400; `input_image` parts are not mapped yet.
- **`reasoning_content` on `/v1/chat/completions`** (#75) — thinking models' `<think>`-delimited reasoning no longer floods `message.content`: it is split into `message.reasoning_content` (non-streaming) / `delta.reasoning_content` (streaming), the mlx-vlm / DeepSeek response shape. Handles both explicit tags and templates that force the think block open (probed once per model at load). Tool calls are parsed from the visible answer only. When a block was split, `usage.completion_tokens_details.reasoning_tokens` reports the reasoning share.

### Fixed

- **`finish_reason` reports `"length"`** on `/v1/chat/completions` when generation exhausted `max_tokens` — previously always `"stop"`, which hid truncation (e.g. a reasoning pass consuming the whole budget) from clients. (#75)
- **`spindll import <dir>` accepts sharded MLX models** — `config.json` plus any `*.safetensors` (e.g. `model-00001-of-00002.safetensors` + index) now qualifies; previously only a single-file `model.safetensors` did, even though sharded models served fine. (#75)
- **`no backend available for mlx format` names the remedy** — the error now says to rebuild with `--features mlx` (or that the platform is unsupported) instead of leaving the fix to be guessed. (#75)
- **Missing Metal Toolchain fails the MLX build fast** — `build.rs` probes `xcrun metal` before the multi-minute Swift build when `mlx.metallib` needs compiling, so the `xcodebuild -downloadComponent MetalToolchain` hint is the first thing the build says, not the last. (#75)

### Changed

- **VLM input images are pre-scaled to ~1M pixels by default** — vision prefill scales linearly with patch count while decode speed is unaffected, and models ship permissive budgets (`qwen3.5-9b-4bit` allows 16.8M px — ≈2 minutes of prefill for an uncapped 12 MP photo, vs ~5 s capped). `SPINDLL_VLM_MAX_PIXELS` overrides the budget; `0` disables the cap. Same-box control vs mlx-vlm 0.6.14 on identical weights: decode parity, faster prefill at every image size. (#75, #79)
- **mlx-swift-lm bumped to main@7871b09 (2026-08-17)** — picks up upstream's Qwen3.5 prefill rework, recovering VLM decode throughput (issue #75's repro: 8 → ~39 tok/s). The MLX bridge now requires a **Swift 6.3+ toolchain**: `build.rs` selects one automatically (honors `$TOOLCHAINS`, falls back to an installed swift.org toolchain) while metallib compilation stays on the xcode-select'd toolchain. (#76)

### Infrastructure

- **macOS CI runs on macos-26 / Xcode 26.6** — the MLX job moved runners to satisfy the Swift 6.3 floor; actionlint taught the new runner label. (#76)

## [0.8.0] - 2026-08-11

### Added

- **Faithful Jinja chat templating (GGUF)** — the llama.cpp backend renders the model's embedded `tokenizer.chat_template` with minijinja (Python-compatible string methods via pycompat; Hugging Face `trim_blocks`/`lstrip_blocks` whitespace) instead of llama.cpp's legacy substring formatter, which only recognized a fixed set of formats and errored on anything else. Falls back to the legacy formatter when a model ships no embedded template or the template can't be rendered. Brings GGUF to parity with the MLX backend, which already rendered real Jinja via swift-transformers.
- **Native tool templating** — `tools` / `tool_choice` now flow through the model's own chat template, so tool specs are rendered in the format each model was trained on rather than a generic injected preamble (kept only as a fallback for templates that don't declare `tools`). Works on both backends — the MLX Swift bridge passes tools to swift-transformers' `applyChatTemplate(messages:tools:)`. Extraction (`parse_tool_calls`) is unchanged.
- **Grammar-constrained tool decoding** — new opt-in `grammar` Cargo feature (enables `llama-cpp-2/common`). When `tool_choice` is `required` or names a function, a lazy GBNF grammar derived from the tool schemas (`json_schema_to_grammar`) forces the model to emit a syntactically valid tool call, triggered only after a tool-call opener (`<tool_call>` / `[TOOL_CALLS]` / `<|python_tag|>`) so plain text stays unconstrained. Off by default (no build cost).

### Changed

- **`BackendModel` trait (breaking)** — `apply_chat_template` and `generate_chat` now take `tools: &[ToolSpec]` and `tool_choice: &ToolChoice`; external implementers and callers of the trait must update.

## [0.7.4] - 2026-08-09

### Fixed

- **No more `HOME not set` panics** — home-directory resolution now falls back to `USERPROFILE` when `HOME` is unset (the norm in Windows shells), instead of panicking. Covers `import::ollama_dir()`, `import::hf_cache_dir()`, `ModelStore::new(None)`, and `KvCache::new()`; the Ollama and HuggingFace importers return a clear error when no home directory can be determined at all.

### Changed

- **`import::ollama_dir()` / `import::hf_cache_dir()` (breaking)** — now return `Option<PathBuf>` (`None` when no home directory can be determined) instead of a `PathBuf` that could only be produced by panicking.

## [0.7.3] - 2026-08-05

### Changed

- **llama-cpp-2 0.1.151 → 0.1.154** — binding-level upstream updates: bindings for the three missing KV-cache functions, sampler offloading to the backend, an accessor for tensor buffer-type overrides, `GGML_*` environment variables forwarded to the CMake build (e.g. `GGML_CPU_REPACK=OFF` for mmap-friendly weight layouts), Vulkan support for Android cross-builds, and an MSVC debug CRT link fix. The bundled llama.cpp advances from a June 7 to a July 30 upstream snapshot. (#74)

## [0.7.2] - 2026-08-02

### Fixed

- **MLX import into a fresh model store** — `import_from_hf` linked `models/<owner>/<repo>` without creating `models/<owner>` first, so importing an MLX model from the HuggingFace cache failed with ENOENT on a fresh store and aborted the whole import — including GGUF models staged earlier in the same run, since the registry is only written at the end. `link_or_copy_path` now creates the destination's parent directory, covering all call sites. (#72)

## [0.7.1] - 2026-07-12

### Added

- **Apache-2.0 licensing** — `LICENSE` file, SPDX headers on all source files, and a copyright notice in the README.

### Changed

- **llama-cpp-2 0.1.150 → 0.1.151** — binding-level upstream updates: MTP speculative-decoding support, a model-load progress callback on `LlamaModelParams`, an optional Intel MKL build feature, and a Vulkan build fix for `x86_64-pc-windows-gnu`. The bundled llama.cpp version is unchanged.

### Infrastructure

- **Automated release publishing** — `release.yml` opens the GitHub release (or RC pre-release) as soon as tests pass; each platform build uploads its artifact as it finishes. Release notes carry over from the newest RC of the same version, and superseded RC pre-releases are retired when the final tag lands.
- **Dependency auto-update PRs target `main`** — the daily llama-cpp-2 / mlx-swift upstream checkers now branch off and PR against `main`, so staged patch bumps release directly from `main` instead of riding `next`.

## [0.7.0] - 2026-06-14

### Added

- **Vision / multimodal inference** — chat requests can include images over gRPC (`Message.parts` / `ContentPart`) and the OpenAI HTTP API (`image_url` base64 `data:` URIs). GGUF vision via llama.cpp's `mtmd` API; MLX VLM decode path (Qwen2.5-VL) on Apple Silicon. Gated behind a new `vision` Cargo feature; auto-downloads the `mmproj` projector sibling and enforces a 32 MB per-image decode cap.
- **AnythingLLM native provider support** — enhanced OpenAI API with per-model metadata:
  - `GET /v1/models` now includes architecture, context_length, format, size_bytes, capabilities, created timestamp
  - `GET /v1/models/{id}` endpoint for per-model config queries
  - `GET /v1/status` endpoint for server status with model inventory
- **Run command chat template and system prompt** — `spindll run` now uses the model's chat template (via `generate_chat`) and injects a default system prompt ("You are a helpful assistant."). Add `--system` flag to override, `--max-tokens` to control output length.
- **Tool / function calling** — `tools` and `tool_choice` on the OpenAI `/v1/chat/completions` API and the gRPC `Chat` RPC. Prompt-injection based: tool specs are rendered into the system prompt and the model's output (`<tool_call>` / Hermes / Llama-3.1 / Mistral wrappers) is parsed back into OpenAI-shaped calls. `tool_choice` is honored (`none` disables tools; `required` / named instruct the model); streaming emits incremental `tool_calls` deltas.
- **CLI `ls` / `remove` aliases** — `spindll ls` aliases `list`; `spindll remove` aliases `rm`.
- **Sidecar chat-template override** — the llama.cpp backend now loads a `<model-file>.jinja` sidecar next to the model and uses it in place of the GGUF's embedded chat template. Contents may be a raw Jinja template or a built-in name (e.g. `gemma`, `chatml`). Mirrors llama.cpp's `--chat-template-file` and lets a model shipping a broken or unusable template be corrected without re-quantizing.

### Refactored

- **Budget calculation clarity** — extracted `MemoryBudget::load_budget_with_scheduler()` method to clarify the interaction between configured budgets, available RAM, and scheduler overhead. Added regression tests for default-mode clamping behavior (PR #47 follow-up).
- **Max-tokens default handling** — `--max-tokens` in run command is optional (no clap default) to avoid duplicating `GenerateParams::default().max_tokens` (512). Falls back to library default when not provided (PR #46 follow-up).

### Fixed

- **Gemma chat template** — fold the `system` role into the first user turn when the model's template rejects a standalone system role, fixing `failed to apply chat template: ffi error -1` on Gemma. Also unblocks tool calling on Gemma (which injects a system preamble).
- **Double BOS on chat prompts** — chat templates emit `bos_token` themselves, so tokenizing the rendered prompt with `AddBos::Always` prepended a second BOS. The duplicate is now collapsed (raw, non-templated prompts still get a BOS). A double BOS degrades output and, on models whose BOS/EOS differ from the Llama defaults (e.g. Gemma), can make the model emit end-of-turn immediately.

## [0.6.0] - 2026-05-30

### Added

- **Model source tracking** — registry tracks how each model entered Spindll (downloaded from Ollama/HuggingFace, imported from local Ollama/HF cache, or manually imported). Five source types enable multi-engine compatibility.
- **Extended import command** — `spindll import --from-hf` discovers models in local HuggingFace cache; `spindll import "/path/to/model"` validates and symlinks arbitrary GGUF/MLX files.
- **Smart model cleanup** — `spindll rm` auto-deletes models Spindll owns, prompts for externally-managed models. `--purge` flag skips confirmation; users can respond "no" to keep models registered.
- **Registry v2 migration** — auto-detects and infers source types for existing models on first load, ensuring backward compatibility with 0.5.1 registries.
- **Embeddings support** — `POST /v1/embeddings` OpenAI-compatible endpoint; MLX and GGUF embedding extraction with input validation and rate limiting.
- **MLX prompt cache disk tier** — extends prompt cache beyond RAM with adaptive quantization; longest-prefix-match reuse (not exact match); freshest cache kept near-lossless.
- **Search command** — `spindll search <query>` across HuggingFace + Ollama with hardware-aware ranking, quant-aware sizing, FITS column, and `--format`/`--sort` flags.
- **Device/GPU selection** — `--device` flag for serve/run commands; device-aware backend selection and per-model GPU pinning.
- **Improved benchmarking** — before-after merge gate mode, separate decode tok/s from total tok/s, auto-detect platform features.

### Fixed

- **KV cache hardening** — fixed cross-tenant RAM leak, sampling crashes (hit and miss paths), hardened restore paths.
- **Embeddings refinements** — array-len cap, right-size n_batch, OpenAI compat fixes, separate error counters.
- **Search ranking** — rank by total system RAM on dedicated GPU, current available on shared; backfill HF model sizes from API and safetensors metadata.

## [0.5.1] - 2026-05-30

### Fixed

- **Memory budget live re-evaluation** — stale memory budget snapshot no longer prevents model loads after external processes free RAM. The budget is now re-evaluated on each load attempt, respecting explicit `--budget` flags without clamping to stale available memory.

### Documentation

- **Linux build and runtime dependencies** — documented complete dev build requirements for bare Ubuntu (libssl-dev, clang, libclang-dev, etc.) and end-user runtime dependencies (libssl3, libgomp1) to address CI/bare-Ubuntu parity gaps.

## [0.5.0] - 2026-05-10

### Added

- **Multi-backend trait system** — pluggable `InferenceBackend` and `BackendModel` traits replace
  hardcoded llama.cpp calls, enabling new backends without touching the manager or CLI.
- **MLX Swift backend** — native Apple Silicon inference via MLX Swift, auto-selected on
  `aarch64-apple-darwin` when the `mlx` feature is enabled.
- **Platform-aware model pulling** — `spindll pull` resolves MLX-format models on Apple Silicon
  via `mlx-community` repos, falling back to GGUF elsewhere. Explicit `--gguf` / `--mlx` flags
  override auto-detection.
- **MLX repo resolver** — maps Ollama names and HuggingFace GGUF repos to their
  `mlx-community` equivalents using a hardcoded table + HF API search fallback.
- **Per-model eviction priority + idle-reload watcher** — models can be pinned or
  deprioritised for eviction; idle-reload watches previously-loaded models and
  brings them back when memory permits.
- **MLX prompt KV cache** — prefix caching for MLX models with fused chat generate,
  matching the GGUF backend's disk-backed cache.
- **MLX chat template support** — reads Jinja chat templates via the Swift bridge,
  falling back to ChatML when the model ships without one.
- **`spindll search`** — search for models across HuggingFace and Ollama registries,
  ranked by host hardware compatibility (preferred format first, models that fit
  in available RAM before those that don't, then by download count).
- **Registry versioning** — `registry.json` carries a `version` field with automatic forward
  migration on load and a read-only guard for files written by newer spindll versions.
- **`base_model` field** — canonical model identity in the registry, enabling cross-format name
  resolution (e.g. find the MLX entry when the user types an Ollama name).
- **Format column in `spindll list`** — shows `gguf` or `mlx` next to each model.
- **`resolve_model_format` API** — callers can query a model's on-disk format before loading.
- **Format-aware bench command** — `spindll bench` dispatches through the backend trait,
  supporting both GGUF and MLX models.
- **`download_hf_auto`** — single HuggingFace download entry point that auto-detects GGUF vs MLX
  from repo contents.
- **gRPC `ModelInfo` fields** — `format`, `base_model`, and `display_name` per model;
  `prefer_format` (per-host hint) at the `ListResponse` level. Clients should prefer
  `display_name` over `name` for picker UIs.
- **Quant priority list** — q4_k_m > q5_k_m > q4_0 > … > fp16 ranking when no `--quant` is
  specified, picked from any HuggingFace repo with multiple GGUF variants.
- **Display-name disambiguation** — registry entries from the same repo with different quants
  surface as `Repo (q4_k_m)` vs `Repo (fp16)` instead of duplicate labels.
- **Dynamic column widths in `spindll list`** — MODEL and ARCH columns size to their longest
  entry so `mlx-community/...` paths don't wrap or truncate.
- **Standalone binary** — embedded `mlx.metallib` in binary for standalone installs.
- `docs/mlx-bridge.md` documenting the `mlx_bridge/` Swift package: C ABI,
  prompt KV cache, build pipeline, and Rust FFI integration.

### Changed

- `ModelManager` stores `Box<dyn BackendModel>` instead of raw `LlamaModel` + `LlamaContext`.
- `ModelStore::pull` signature gains a `FormatPreference` argument
  (`Auto` / `Gguf` / `Mlx`); existing gRPC and HTTP handlers pass `Auto`.
- CLI `run` and `bench` commands dispatch through `backend_for_format()` instead of
  separate per-format code paths.
- `run` command routes through `ModelManager` instead of dispatching to backends
  directly; gains `--ctx-size` and `--budget` flags.
- Context window sizing moved from the manager into each backend's `load_model`, threaded
  through `BackendLoadParams.memory_budget`.
- `BackendLoadParams` gains a `memory_budget: u64` field; pass `0` for live-tracking auto-mode.
- Default memory budget no longer applies a 20% reserve — `available_memory_platform` already
  excludes wired/active pages so the reserve was double-counting OS overhead.
- `pull` default GGUF picker prefers q4_k_m (was: first file in repo, often fp16).
- `bench` command gated from release builds.
- Bench throughput reporting separates decode tok/s from total tok/s.
- Bench memory footprint measurement switched from raw `phys_footprint_mb` FFI to the `memory-stats` crate.

### Fixed

- `BackendAlreadyInitialized` error on chat requests after engine startup —
  `LlamaBackend::init()` is now a `OnceLock` singleton in `backend::llamacpp`.
- Context window silently exceeding available memory — `resolve_n_ctx` clamps to
  `min(budget, available_ram)` and floors at 512 tokens.
- `n_batch == n_ctx` now set in every context-creation site — prevents GGML_ASSERT crashes on
  prompts longer than 512 tokens.
- `context_length` backfill now re-reads GGUF headers when the stored value is 0.
- **MLX KV cache corruption** — quantize cache snapshots before storing to prevent
  stale float buffers on cache hits; deep-copy `MambaCache` state to prevent
  shared-buffer corruption across generations.
- **MLX ChatML fallback** — models without a chat template no longer panic.
- MLX pull/run/rm bugs: import path resolution, model removal, incorrect format detection.
- MLX backend skipped gracefully when metallib not found next to binary.
- MLX directory size reported as 0 due to `symlink_metadata` not following HF hub symlinks.
- `platform_prefers_mlx` gated on the `mlx` feature flag.
- Reject MLX pull on unsupported platforms instead of downloading unusable weights.
- Split GGUF models: download all shards instead of only the first file.
- Suppress llama.cpp C-level log messages from leaking into terminal output.
- Xcode toolchain rpath for Swift concurrency dylib on macOS.
- Honor `--budget 0` flag and guard registry save against empty model stores.
- **Linux budget-aware loading** — batch scheduler weight in memory budget calculations,
  `clamp_budget_to_live` for over-allocation, `checked_div` in `resolve_n_ctx`.
- macOS available-memory now includes `speculative_count`, recovering 1–2 GB.
- README links to `docs/API.md` (removed in the v0.5.0 docs split) now point to `docs/README.md` and `docs/api-rust.md`.

### MLX bridge correctness

- Synchronous `TokenIterator` replacing `AsyncStream<Generation>`.
- `extraEOSTokens` resolved through `convertTokenToId` so Gemma3, Phi, and SmolLM
  stop tokens work correctly.
- Final detokenizer flush for partial-UTF-8 bytes on maxTokens exits.
- `Stream().synchronize()` before `perform` teardown to drain in-flight async evals.
- `Memory.cacheLimit = 64MB` moved into `mlx_model_load` to amortise across runs.

## [0.4.0] - 2026-04-28

### Added

- CUDA, Metal, and Vulkan GPU backend feature flags (`--features cuda`, etc.).
- Windows support with hard-link + copy fallback for model store.
- Cross-platform CI (Linux, macOS, Windows).

## [0.3.0] - 2026-04-27

### Added

- Multi-model manager with LRU eviction and memory budgeting.
- Continuous batching scheduler for concurrent request multiplexing.
- Encrypted KV cache with model-digest keying.
- RAM cache for fast model reload after eviction.
- HTTP/SSE server with OpenAI-compatible `/v1/chat/completions` API.
- Ollama registry pull (native blob protocol).
- Ollama model import via symlink discovery.
- GGUF metadata reading (`general.name`, `general.architecture`, context length).
- Lockfile-based port auto-detection between CLI and server.

### Fixed

- Prompt token count not tracked in usage stats.
- Registry not updated on model removal.

## [0.2.0] - 2026-04-26

### Added

- gRPC server with generate, chat, list, status, load, and unload RPCs.
- Auto-detect pull source from model name format (Ollama vs HuggingFace).
- Model chat template support (replaces hardcoded prompt format).
- Memory budget enforcement with system memory detection.

## [0.1.0] - 2026-04-25

### Added

- Initial release.
- Model store with HuggingFace GGUF download and local registry.
- GPU detection and layer offloading.
- Streaming token generation via llama.cpp.
- `pull`, `list`, `rm` CLI commands.
