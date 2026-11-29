# iOS

spindll's library builds for iPhone and the iOS Simulator. The numbers below
are from an iPhone 16 Pro Max (iOS 27.2) running Gemma 3 270M Q4_0 (97 MB) with
`n_ctx` 256, one fresh process per measurement.

## Build

```sh
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
cargo build --lib --release --target aarch64-apple-ios       # iPhone
cargo build --lib --release --target aarch64-apple-ios-sim   # Simulator
```

Apps that link spindll as a static library use its C API instead: the
`spindll-ffi` crate in `ffi/`, which wraps the `Scorer` and the `Ranker`
(header: `ffi/include/spindll.h`). `scripts/build-ios-xcframework.sh` builds it
for both targets into `SpindllFFI.xcframework`, for iOS 17, with Metal and
weight repacking off as below (`--metal` turns Metal on).
[SpindllKit](../ios/SpindllKit/README.md) is the Swift package over it.

The MLX bridge is macOS-only for now: with `--features mlx`, a build for any
other target skips it with a warning.

## Keyboard extensions: build without Metal

llama.cpp compiles Metal in by default on Apple, and its setup costs memory as
soon as the backend starts, even when every layer runs on the CPU:

| llama.cpp build | Backend start | Total after load and 8 tokens |
|---|---|---|
| Metal compiled in | 55 MB | 82 MB |
| Metal compiled out | 2 MB | 32 MB |

A keyboard extension gets about 76 MB on an iPhone 15, so build it without
Metal, and without weight repacking, which copies mmap'd weights (Q4_0, for
one) into memory iOS counts. `llama-cpp-sys-2` passes any `GGML_*` environment
variable to CMake:

```sh
GGML_METAL=OFF GGML_CPU_REPACK=OFF cargo build --lib --release --target aarch64-apple-ios
```

The model file itself barely counts: weights are memory-mapped, and clean
file-backed pages don't add to the footprint iOS enforces. Loading the 97 MB
model costs about 12 MB.

## Defaults on iOS

- **CPU unless the `metal` feature is on.** Small models are faster on the
  CPU: 83 tok/s against 37 tok/s on Metal for the model above.
- **Always CPU on the Simulator.** Its Metal returns garbage for llama.cpp's
  kernels, which is why llama.cpp's own iOS example runs it on the CPU too.
- **The memory budget comes from `os_proc_available_memory()`.** iOS
  terminates a process at its jetsam limit, far below physical RAM, so the
  budget is the headroom under that limit, not total RAM.
- **The `Scorer` behind the C API takes its layers from its config.**
  `gpu_layers` defaults to 0, so it runs on the CPU in every build until that
  is set. Leave it at 0 on the Simulator.

## Word ranker for keyboards

Next to the `Scorer`, spindll has a `Ranker`: a small memory-mapped model that
scores a shortlist of candidate words for a keyboard (`.rank` files, formats
TKR3 and TKR4). It is reached through the C API (`spindll_ranker_*` in
`spindll.h`) and `SpindllKit.Ranker`.

The caller keeps everything that touches text (tokens, n-gram hashing, word
features) and passes ids and feature rows, so the same Swift code can feed it
on any platform.

- **Memory-mapped.** Embeddings are read in place as the quantized integers
  they are stored as, and the other tensors as 16-bit floats widened when
  used, so the weights stay in clean file-backed pages that don't count
  toward a keyboard extension's ~76 MB. What the ranker allocates is the
  shortlist, `words × (dim + n_feat + 1)` floats (under 1% of that budget for
  2000 words with a 64-dim dense model), and its scratch buffers.
- **Accelerate on Apple targets.** The shortlist path uses BLAS from
  Accelerate. Elsewhere it uses plain loops.
- **Measured in TsumuKey** (iPhone 16 Pro Max, replacing an equivalent
  pure-Swift ranker): a footprint lower by about 5% of the ~76 MB budget while
  typing and 9-12% at load.
