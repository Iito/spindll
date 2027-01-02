// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! What a model takes on a GPU, so the model manager can make room there
//! before a load.
//!
//! A discrete GPU has its own memory, and llama.cpp doesn't refuse a model
//! that doesn't fit in it: the load fails without a reason, or on Windows the
//! driver spills the model into system RAM, where it runs several times
//! slower. On Apple Silicon the GPU shares system RAM, which the RAM budget in
//! [`super::budget`] covers, but Metal recommends a process keep only part of
//! it on the GPU (two-thirds on a 16 GB Mac): past that, macOS pages the GPU's
//! memory and models slow down.

/// Kept free on the GPU on top of what other programs use: llama.cpp and the
/// GPU's math libraries allocate some buffers only once a request runs.
pub const MARGIN: u64 = 512 << 20;

/// Tokens llama.cpp computes at once, its default n_ubatch, which spindll
/// keeps. The compute buffer holds a row of logits for each of them.
const UBATCH: u64 = 512;

/// Activations and attention scratch per token of context, on top of the
/// logits. Metal measures about 1 KiB; the rest is room for a backend that
/// runs attention without flash attention.
const SCRATCH_PER_TOKEN: u64 = 8 * 1024;

/// The numbers that set a model's size on the GPU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuShape {
    /// Bytes of weights: the model file, every part of a split one.
    pub weights: u64,
    /// Bytes of a vision projector, which llama.cpp keeps on the GPU too.
    pub projector: u64,
    /// Repeating layers, the ones `gpu_layers` counts.
    pub n_layer: u32,
    /// KV cache bytes per token of context, all layers together.
    pub kv_bytes_per_token: u64,
    /// Vocabulary size: the compute buffer holds a logit for each entry.
    pub n_vocab: u32,
    /// The context it was trained for, which caps the one it gets (0 if
    /// unknown).
    pub n_ctx_train: u32,
}

/// The smallest context the backends give a model.
pub const MIN_CTX: u32 = 512;

/// What an automatic context (`--ctx-size 0`) counts as before the model's
/// room is known. It then grows into what the GPU has left, and a model too
/// big for the GPU at this size moves layers to the CPU rather than get a
/// smaller one.
pub const AUTO_CTX: u32 = 4096;

impl GpuShape {
    /// The context a load asking for `requested` tokens gets, as the llama.cpp
    /// backend resolves it: capped at the trained length, at least
    /// [`MIN_CTX`]. An automatic one (`0`) counts as [`AUTO_CTX`] here.
    pub fn context(&self, requested: u32) -> u32 {
        let train = if self.n_ctx_train == 0 { u32::MAX } else { self.n_ctx_train };
        let requested = if requested == 0 { AUTO_CTX } else { requested };
        requested.min(train).max(MIN_CTX)
    }

    /// Bytes the model takes on the GPU with `gpu_layers` of its layers there
    /// and an `n_ctx`-token context. Layers left on the CPU keep their share
    /// of the weights and the KV cache in system RAM. Every layer holds the
    /// whole context, sliding-window ones too: llama.cpp's default context
    /// parameters give those a full-size cache (`swa_full`), and spindll keeps
    /// them.
    pub fn bytes(&self, n_ctx: u32, gpu_layers: u32) -> u64 {
        self.bytes_with_slots(n_ctx, 0, gpu_layers)
    }

    /// [`Self::bytes`] with `slots` batch slots (0 without a batch
    /// scheduler). The scheduler shares the model's weights and runs text
    /// requests in one context, which holds `n_ctx` tokens for each slot.
    /// Image requests don't go through it, so a vision model needs another
    /// `n_ctx`-token context for those.
    pub fn bytes_with_slots(&self, n_ctx: u32, slots: usize, gpu_layers: u32) -> u64 {
        if gpu_layers == 0 {
            return 0;
        }
        let context = |tokens: u64| {
            self.share(self.kv_bytes_per_token.saturating_mul(tokens), gpu_layers)
                .saturating_add(self.compute_bytes(tokens))
        };
        let text = context(u64::from(n_ctx).saturating_mul(slots.max(1) as u64));
        let images = if slots > 0 && self.projector > 0 { context(n_ctx.into()) } else { 0 };
        self.share(self.weights, gpu_layers)
            .saturating_add(self.projector)
            .saturating_add(text)
            .saturating_add(images)
    }

    /// The most of `layers` layers that fit in `room` bytes with an
    /// `n_ctx`-token context, or one of that size for each of `slots` batch
    /// slots: `layers` itself when they all fit, 0 when not even one does.
    pub fn layers_that_fit(&self, room: u64, n_ctx: u32, layers: u32, slots: usize) -> u32 {
        let bytes = |layers| self.bytes_with_slots(n_ctx, slots, layers);
        if bytes(layers) <= room {
            return layers;
        }
        let most = layers.min(self.n_layer.max(1));
        (1..most).rev().find(|&l| bytes(l) <= room).unwrap_or(0)
    }

    /// An MLX model's shape, from its `config.json` and the size of its
    /// weights. A vision model keeps its language model's settings in
    /// `text_config`. MLX projects only the token it samples from onto the
    /// vocabulary, so its compute buffers come to the per-token scratch alone:
    /// gemma-3-1b, 698 MiB of weights, took 718 MiB after a chat, and counts
    /// as 766 at 2,048 tokens.
    pub fn from_mlx(config: &serde_json::Value, weights: u64) -> Self {
        let read = |key: &str| {
            config
                .get(key)
                .or_else(|| config.get("text_config")?.get(key))
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        GpuShape {
            weights,
            projector: 0,
            n_layer: read("num_hidden_layers").unwrap_or(1),
            kv_bytes_per_token: crate::model_store::download::kv_bpt_from_mlx_config(config),
            n_vocab: 0,
            n_ctx_train: read("max_position_embeddings").unwrap_or(0),
        }
    }

    /// The part of `bytes`, spread evenly over the layers, that `gpu_layers`
    /// of them hold.
    fn share(&self, bytes: u64, gpu_layers: u32) -> u64 {
        let n_layer = u64::from(self.n_layer.max(1));
        let on_gpu = u64::from(gpu_layers).min(n_layer);
        (u128::from(bytes) * u128::from(on_gpu) / u128::from(n_layer)) as u64
    }

    /// llama.cpp's compute buffer for a context of `tokens`: logits for a
    /// full micro-batch, and scratch that grows with the context.
    fn compute_bytes(&self, tokens: u64) -> u64 {
        self.logits_bytes().saturating_add(tokens.saturating_mul(SCRATCH_PER_TOKEN))
    }

    /// The part of the compute buffer that doesn't depend on the context.
    pub fn logits_bytes(&self) -> u64 {
        u64::from(self.n_vocab) * UBATCH * 4
    }
}

/// Bytes in GB (2^30, as the rest of spindll's messages count them), for
/// the error a model too big for the GPU gets.
pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1_073_741_824.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    // Qwen2.5-0.5B, as llama.cpp reported it on Metal: 24 layers, 12 KiB of
    // KV cache per token, 151,936 tokens, a 306 MiB compute buffer at 2048
    // tokens of context.
    const QWEN_05B: GpuShape = GpuShape {
        weights: 397_807_936,
        projector: 0,
        n_layer: 24,
        kv_bytes_per_token: 12 * 1024,
        n_vocab: 151_936,
        n_ctx_train: 32_768,
    };

    #[test]
    fn a_model_on_the_gpu_takes_weights_kv_cache_and_compute() {
        let bytes = QWEN_05B.bytes(2048, 999);
        let kv = 24 * MIB;
        let logits = 151_936 * 512 * 4;
        assert_eq!(bytes, 397_807_936 + kv + logits + 2048 * 8 * 1024);
        // llama.cpp measured 374 MiB of weights, 24 MiB of KV cache and a
        // 306 MiB compute buffer: 704 MiB. The estimate stays above it.
        assert!(bytes > 704 * MIB && bytes < 740 * MIB, "{}", bytes / MIB);
    }

    #[test]
    fn layers_left_on_the_cpu_take_their_share_off_the_gpu() {
        let all = QWEN_05B.bytes(4096, 24);
        let half = QWEN_05B.bytes(4096, 12);
        let compute = QWEN_05B.logits_bytes() + 4096 * 8 * 1024;
        assert_eq!(half - compute, (all - compute) / 2);
        // More layers than the model has means all of them.
        assert_eq!(QWEN_05B.bytes(4096, 999), all);
    }

    #[test]
    fn a_model_kept_on_the_cpu_takes_nothing() {
        assert_eq!(QWEN_05B.bytes(4096, 0), 0);
    }

    #[test]
    fn a_shape_without_layers_counts_as_one() {
        let shape = GpuShape { weights: 1000, n_layer: 0, kv_bytes_per_token: 1, ..Default::default() };
        assert_eq!(shape.bytes(10, 999), 1010 + 10 * 8 * 1024);
    }

    /// What llama.cpp allocated on an RTX 3080 with CUDA, at an 8,192-token
    /// context: model, KV and compute buffers. The estimate stays above it,
    /// by at most a few percent.
    #[test]
    fn the_estimate_covers_what_cuda_allocated() {
        let cases = [
            // llama3.1:8b: 4,403 + 1,024 + 291 MiB.
            (GpuShape { projector: 0, weights: 4_920_738_944, n_layer: 32, kv_bytes_per_token: 131_072, n_vocab: 128_256, n_ctx_train: 131_072 }, 5718),
            // gemma2:9b, whose sliding-window layers get a full-size cache too:
            // 5,185 + 2 x 1,344 + 551 MiB.
            (GpuShape { projector: 0, weights: 5_443_143_296, n_layer: 42, kv_bytes_per_token: 344_064, n_vocab: 256_000, n_ctx_train: 8192 }, 8424),
            // mistral:7b: 4,098 + 1,024 + 124 MiB.
            (GpuShape { projector: 0, weights: 4_372_811_712, n_layer: 32, kv_bytes_per_token: 131_072, n_vocab: 32_768, n_ctx_train: 32_768 }, 5246),
            // qwen2.5:3b: 1,835 + 288 + 321 MiB.
            (GpuShape { projector: 0, weights: 1_929_903_008, n_layer: 36, kv_bytes_per_token: 36_864, n_vocab: 151_936, n_ctx_train: 32_768 }, 2444),
        ];
        for (shape, measured_mib) in cases {
            let estimate = shape.bytes(8192, 999) / MIB;
            assert!(estimate >= measured_mib, "{shape:?}: {estimate} < {measured_mib} MiB");
            assert!(estimate <= measured_mib * 106 / 100, "{shape:?}: {estimate} vs {measured_mib} MiB");
        }
    }

    #[test]
    fn batch_slots_hold_a_context_each_on_one_copy_of_the_weights() {
        // One context of 4 x 8,192 tokens: its KV cache and scratch grow with
        // the slots, its logits don't.
        let context = |tokens: u64| QWEN_05B.logits_bytes() + tokens * (12 + 8) * 1024;
        assert_eq!(QWEN_05B.bytes_with_slots(8192, 4, 999), QWEN_05B.weights + context(4 * 8192));
        // One slot takes what a model without a scheduler does.
        assert_eq!(QWEN_05B.bytes_with_slots(8192, 1, 999), QWEN_05B.bytes(8192, 999));
        // Image requests don't go through the scheduler: they need a context
        // of their own.
        let vision = GpuShape { projector: 100 * MIB, ..QWEN_05B };
        assert_eq!(
            vision.bytes_with_slots(8192, 4, 999),
            QWEN_05B.weights + 100 * MIB + context(4 * 8192) + context(8192)
        );
        assert_eq!(QWEN_05B.bytes_with_slots(8192, 4, 0), 0);
    }

    #[test]
    fn a_context_is_capped_at_the_trained_length() {
        assert_eq!(QWEN_05B.context(8192), 8192);
        assert_eq!(QWEN_05B.context(131_072), 32_768);
        assert_eq!(QWEN_05B.context(100), 512);
        // Automatic: 4,096 tokens until the model's room is known, or the
        // trained length when that's shorter.
        assert_eq!(QWEN_05B.context(0), 4096);
        assert_eq!(GpuShape { n_ctx_train: 2048, ..QWEN_05B }.context(0), 2048);
        let unknown = GpuShape { n_ctx_train: 0, ..QWEN_05B };
        assert_eq!(unknown.context(131_072), 131_072);
    }

    #[test]
    fn a_model_too_big_for_the_room_gets_the_layers_that_fit() {
        // llama3.1:8b at 8,192 tokens: 32 layers of 147 MiB of weights and
        // 32 MiB of KV cache each, and 314 MiB of compute buffers.
        let llama = GpuShape { projector: 0, weights: 4_920_738_944, n_layer: 32, kv_bytes_per_token: 131_072, n_vocab: 128_256, n_ctx_train: 131_072 };
        let all = llama.bytes(8192, 999);
        assert_eq!(llama.layers_that_fit(all, 8192, 999, 0), 999);
        assert_eq!(llama.layers_that_fit(u64::MAX, 8192, 999, 0), 999);
        let fit = llama.layers_that_fit(4096 * MIB, 8192, 999, 0);
        assert_eq!(fit, 21);
        assert!(llama.bytes(8192, fit) <= 4096 * MIB);
        assert!(llama.bytes(8192, fit + 1) > 4096 * MIB);
        // Four batch slots: 128 MiB of KV cache a layer, and 506 MiB of
        // compute buffers.
        assert_eq!(llama.layers_that_fit(4096 * MIB, 8192, 999, 4), 13);
        // Not even one layer next to the compute buffers.
        assert_eq!(llama.layers_that_fit(300 * MIB, 8192, 999, 0), 0);
        assert_eq!(llama.layers_that_fit(0, 8192, 999, 0), 0);
    }

    #[test]
    fn an_mlx_model_reads_its_shape_from_its_config() {
        // mlx-community/gemma-3-1b-it-4bit.
        let gemma = serde_json::json!({
            "num_hidden_layers": 26, "num_attention_heads": 4, "num_key_value_heads": 1,
            "head_dim": 256, "hidden_size": 1152, "vocab_size": 262144, "max_position_embeddings": 32768,
        });
        let shape = GpuShape::from_mlx(&gemma, 732_000_000);
        assert_eq!(shape, GpuShape {
            weights: 732_000_000, projector: 0, n_layer: 26,
            kv_bytes_per_token: 2 * 26 * 256 * 2, n_vocab: 0, n_ctx_train: 32_768,
        });
        // 698 MiB of weights, 52 of KV cache and 16 of scratch at 2,048
        // tokens: above the 718 MiB it took after a chat.
        assert_eq!(shape.bytes(2048, 999) >> 20, 766);
        // A vision model's language settings sit in text_config.
        let vision = serde_json::json!({ "text_config": gemma, "vision_config": {} });
        assert_eq!(GpuShape::from_mlx(&vision, 1), GpuShape { weights: 1, ..shape });
        // An incomplete config still counts the weights.
        assert_eq!(GpuShape::from_mlx(&serde_json::json!({}), 5).bytes(2048, 999), 5 + 2048 * 8 * 1024);
    }

    #[test]
    fn gigabytes_count_like_the_rest_of_spindll() {
        // An RTX 3080's 10 GB, as CUDA reports it.
        assert_eq!(gigabytes(10_737_418_240), "10.0 GB");
        assert_eq!(gigabytes(0), "0.0 GB");
    }
}
