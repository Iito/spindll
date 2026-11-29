# SpindllKit

Swift package for spindll on iOS. `Scorer` runs a small language model: the next-token distribution after a context, candidate scoring, and short greedy extensions. `Ranker` runs a much smaller word ranker. Both are built for keyboards, which re-score a growing context on every keystroke.

## Build

The package wraps `SpindllFFI.xcframework`, the static library from the `spindll-ffi` crate. Build it first:

```sh
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
scripts/build-ios-xcframework.sh          # keyboard build: no Metal, no weight repacking
scripts/build-ios-xcframework.sh --metal  # containing-app build, with the GPU
```

Both builds target iOS 17, the package's minimum. A `--metal` build still runs on the CPU until `Scorer.Config.gpuLayers` is set, since it defaults to 0. Leave it at 0 on the Simulator, whose Metal returns garbage for llama.cpp's kernels.

Then add `ios/SpindllKit` to the app as a local package.

## Use

```swift
import SpindllKit

let scorer = try Scorer(modelPath: path)          // keyboard defaults
try scorer.setContext("I would like to go to the")
let ends = try scorer.tokenize(" ,.")             // tokens that end a word
let scores = try scorer.score([" park", " moon"], terminators: ends)
```

Each `setContext` only decodes the tokens past the prefix it shares with the previous context. Calls run one at a time, so a scorer can be shared across threads. Errors throw `SpindllError` with spindll's message.

## Ranker

`Ranker` scores how well a word fits after a context with a model of a few MB (a `.rank` file: a small transformer over the last tokens, then a dense or mixture-of-experts head). It takes numbers, not text: a word or a context token is the bucket ids of its hashed character n-grams, and each word comes with `info.featureCount` features. The app tokenizes, hashes and builds the features, the way its model was trained.

```swift
let ranker = try Ranker(path: path)
try ranker.setContext(tokens, languages: 0b11, heads: 4)   // [[UInt32]], one array per token
let scores = try ranker.score(words, features: features)   // featureCount values per word

try ranker.buildShortlist(frequentWords, features: theirFeatures)   // once
let all = try ranker.shortlistScores()                              // per context, ~0.2 ms for 2000 words
```

The file stays memory-mapped and is read in place: embeddings as the quantized integers they are stored as, the other weights as 16-bit floats widened when used. What the ranker allocates is the shortlist, `words × (dimension + featureCount + 1)` floats, and its scratch buffers: with 2000 words, each takes under 1% of a keyboard extension's ~76 MB.

## Memory

A keyboard extension gets about 76 MB on an iPhone 15, so the default build leaves llama.cpp's Metal backend out. On an iPhone 16 Pro Max, Metal's setup costs 55 MB as soon as the backend starts, even with every layer on the CPU. Without it, Gemma 3 270M Q4_0 runs in about 32 MB. Weights are memory-mapped, and clean file-backed pages don't count toward the footprint iOS enforces.
