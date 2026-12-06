// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use std::num::NonZeroU32;
use std::path::Path;
use std::sync::OnceLock;
#[cfg(feature = "vision")]
use std::sync::Mutex;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
#[cfg(feature = "vision")]
use llama_cpp_2::mtmd::{MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText, mtmd_default_marker};
#[cfg(feature = "vision")]
use llama_cpp_2::sampling::LlamaSampler;

use crate::engine::streaming::{GenerateParams, GenerateResult, generate_streaming};
use crate::engine::apply_chat_template_with_fallback;
use crate::engine::tools::{ToolChoice, ToolSpec};
#[cfg(feature = "vision")]
use crate::engine::multimodal::{ContentPart, MultimodalMessage};
#[cfg(feature = "vision")]
use crate::engine::token_piece;
use super::traits::{BackendLoadParams, BackendModel, EmbedResult, InferenceBackend};

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

pub fn shared_backend() -> &'static LlamaBackend {
    BACKEND.get_or_init(|| {
        // Keep an integrated GPU out of Vulkan for any program that embeds
        // spindll. The CLI already did this before it started threads, which
        // makes this call a no-op there.
        #[cfg(all(feature = "vulkan", target_os = "windows"))]
        {
            // SAFETY: setting an environment variable is always sound on Windows.
            if let Some(note) = unsafe { super::prefer_discrete_gpu() } {
                tracing::info!("{note}");
            }
        }
        // Install the log filter BEFORE init so the backend's own ggml /
        // Metal init banners go through it instead of straight to stderr.
        // Don't call `void_logs()` afterwards: it replaces the filter with a
        // callback that drops every line, including the device lines.
        crate::engine::suppress_llama_log();
        LlamaBackend::init().expect("LlamaBackend::init failed")
    })
}

/// KV cache bytes per token for a loaded model: `n_layer * n_head_kv *
/// (key head size + value head size) * 2` (fp16). Used for budget-aware n_ctx
/// sizing and for estimating already-loaded KV usage during eviction.
pub fn kv_bytes_per_token(model: &LlamaModel) -> u64 {
    let arch = model.meta_val_str("general.architecture").unwrap_or_default();
    let length = |kind: &str| {
        model
            .meta_val_str(&format!("{arch}.attention.{kind}_length"))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    };
    kv_bytes_per_token_pure(
        model.n_layer() as u64,
        model.n_head_kv() as u64,
        model.n_embd() as u64,
        model.n_head() as u64,
        length("key"),
        length("value"),
    )
}

/// [`kv_bytes_per_token`] from the numbers. A head is n_embd / n_head wide
/// unless the GGUF names its size (`{arch}.attention.key_length` and
/// `value_length`, which llama.cpp reads too): gemma-3-1b's heads are 256
/// wide where n_embd / n_head gives 288, and Qwen3-0.6B's 128 where it gives
/// 64, so the plain division overestimated one and underestimated the other.
fn kv_bytes_per_token_pure(
    n_layer: u64,
    n_head_kv: u64,
    n_embd: u64,
    n_head: u64,
    key_length: Option<u64>,
    value_length: Option<u64>,
) -> u64 {
    let key = key_length.unwrap_or(n_embd / n_head.max(1));
    let value = value_length.unwrap_or(key);
    const FP16: u64 = 2;
    n_layer * n_head_kv * (key + value) * FP16
}

/// GPU memory llama.cpp can use, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuMemory {
    pub total: u64,
    pub free: u64,
}

/// The memory of the GPUs llama.cpp sees, as its backends report it: CUDA
/// from the driver, Vulkan from the memory budget, and on Apple Silicon the
/// Metal working set (`recommendedMaxWorkingSetSize`, less what the process
/// has allocated on the GPU, MLX included). All zero on a machine without one.
pub fn gpu_memory() -> GpuMemory {
    sum_gpu_memory(&llama_cpp_2::list_llama_ggml_backend_devices())
}

/// The discrete GPUs' memory, or the integrated GPUs' when there is no
/// discrete one. Next to a discrete GPU, an integrated one shares system RAM
/// that models don't run in: the Vulkan builds hide it from llama.cpp.
fn sum_gpu_memory(devices: &[llama_cpp_2::LlamaBackendDevice]) -> GpuMemory {
    use llama_cpp_2::LlamaBackendDeviceType::{Gpu, IntegratedGpu};
    let kind = if devices.iter().any(|d| d.device_type == Gpu) { Gpu } else { IntegratedGpu };
    devices
        .iter()
        .filter(|d| d.device_type == kind)
        .fold(GpuMemory::default(), |sum, d| GpuMemory {
            total: sum.total + d.memory_total as u64,
            free: sum.free + d.memory_free as u64,
        })
}

/// Pure n_ctx sizing logic, separated from model loading for testability.
///
/// `kv_bpt` is pre-computed from the model (KV cache bytes per token).
/// `requested == 0` triggers auto-sizing from budget; `requested > 0` is
/// user-explicit and bypasses the budget cap.
fn resolve_n_ctx_pure(
    requested: u32,
    n_ctx_train: u32,
    kv_bpt: u64,
    weights: u64,
    memory_budget: u64,
) -> u32 {
    let user_explicit = requested > 0;
    let user_cap = if user_explicit { requested } else { u32::MAX };
    let train_cap = if n_ctx_train == 0 { u32::MAX } else { n_ctx_train };
    let mut n_ctx = std::cmp::min(user_cap, train_cap);

    // ~8 KB/token across MTL0+CPU compute buffers (n_batch == n_ctx).
    const COMPUTE_BPT: u64 = 8 * 1024;

    if !user_explicit && memory_budget > 0 {
        let bpt = kv_bpt + COMPUTE_BPT;
        let remaining = memory_budget.saturating_sub(weights);
        if let Some(tokens) = remaining.checked_div(bpt) {
            let budget_cap = tokens.min(u32::MAX as u64) as u32;
            n_ctx = std::cmp::min(n_ctx, budget_cap);
        }
    }

    std::cmp::max(n_ctx, 512)
}

fn resolve_n_ctx(
    model: &LlamaModel,
    requested: u32,
    n_ctx_train: u32,
    weights: u64,
    memory_budget: u64,
) -> u32 {
    resolve_n_ctx_pure(requested, n_ctx_train, kv_bytes_per_token(model), weights, memory_budget)
}

/// Look for a sidecar chat-template file next to the model and return its
/// contents, to be used as a chat-template override.
///
/// Convention: a file named `<model-file-name>.jinja` in the same directory as
/// the model (e.g. `model.gguf.jinja`). The contents may be a raw Jinja
/// template or a built-in template name such as `gemma` or `chatml` — both are
/// accepted by `LlamaChatTemplate`. This mirrors llama.cpp's
/// `--chat-template-file` / Ollama's `TEMPLATE` and lets a model shipping a
/// broken template be fixed in place. Returns `None` when no sidecar exists.
fn load_chat_template_override(path: &Path) -> Option<String> {
    let file_name = path.file_name()?.to_str()?;
    let sidecar = path.with_file_name(format!("{file_name}.jinja"));
    let contents = std::fs::read_to_string(&sidecar).ok()?;
    if contents.trim().is_empty() {
        return None;
    }
    tracing::info!(
        template_file = %sidecar.display(),
        "using sidecar chat-template override"
    );
    Some(contents.trim().to_string())
}

/// The context a warm-up runs in: enough for its batches, and far less KV
/// cache than a request's context.
const WARM_UP_CTX: u32 = 512;

/// What a warm-up decodes: a short prompt, then the one-token step every
/// generated token takes. It needs both, since a backend picks different
/// kernels for a batch of tokens and for a single one. Only what fits.
fn warm_up_batches(n_ctx: u32) -> Vec<usize> {
    let prompt = (n_ctx as usize).saturating_sub(2).min(32);
    if prompt > 0 { vec![prompt, 1] } else { vec![1] }
}

pub struct LlamaCppBackend;

impl LlamaCppBackend {
    pub fn new() -> anyhow::Result<Self> {
        let _ = shared_backend();
        Ok(Self)
    }
}

impl InferenceBackend for LlamaCppBackend {
    fn load_model(
        &self,
        path: &Path,
        params: BackendLoadParams,
    ) -> anyhow::Result<Box<dyn BackendModel>> {
        let gpu_layers = params.n_gpu_layers.unwrap_or(super::default_gpu_layers());

        let model_params = LlamaModelParams::default().with_n_gpu_layers(gpu_layers);
        let model = LlamaModel::load_from_file(shared_backend(), path, &model_params)
            .map_err(|e| anyhow::anyhow!("failed to load model: {e}"))?;

        let n_ctx_train = model.n_ctx_train();
        let size_bytes = model.size();
        let n_ctx = resolve_n_ctx(&model, params.n_ctx, n_ctx_train, size_bytes, params.memory_budget);

        // Where the layers went is in llama.cpp's own "using device" and
        // "offloaded N/N layers to GPU" lines, logged just before this one.
        tracing::info!(
            layers = model.n_layer(),
            gpu_layers,
            size_bytes,
            n_ctx,
            n_ctx_train,
            "model loaded"
        );

        #[cfg(feature = "vision")]
        let mtmd_ctx = if let Some(ref mmproj_path) = params.mmproj_path {
            let mmproj_str = mmproj_path.to_str()
                .ok_or_else(|| anyhow::anyhow!("mmproj path is not valid UTF-8"))?;
            let mtmd_params = MtmdContextParams::default();
            let ctx = MtmdContext::init_from_file(mmproj_str, &model, &mtmd_params)
                .map_err(|e| anyhow::anyhow!("failed to init multimodal context: {e}"))?;
            anyhow::ensure!(ctx.support_vision(), "mmproj loaded but model does not support vision");
            tracing::info!(mmproj = %mmproj_path.display(), "vision pipeline initialised");
            Some(Mutex::new(ctx))
        } else {
            None
        };

        Ok(Box::new(LlamaCppModel {
            model,
            n_ctx,
            n_ctx_train,
            size_bytes,
            gpu_layers,
            chat_template_override: load_chat_template_override(path),
            #[cfg(feature = "vision")]
            mtmd_ctx,
        }))
    }

    fn name(&self) -> &str {
        "llamacpp"
    }
}

pub struct LlamaCppModel {
    model: LlamaModel,
    n_ctx: u32,
    n_ctx_train: u32,
    size_bytes: u64,
    gpu_layers: u32,
    /// Optional chat-template override loaded from a sidecar `.jinja` file next
    /// to the model. Takes precedence over the GGUF's embedded template.
    chat_template_override: Option<String>,
    /// Image encoding mutates the projector context and is not thread-safe, so
    /// concurrent multimodal requests on this model take turns through it.
    #[cfg(feature = "vision")]
    mtmd_ctx: Option<Mutex<MtmdContext>>,
}

impl LlamaCppModel {
    pub fn llama_model(&self) -> &LlamaModel {
        &self.model
    }

    pub fn llama_backend(&self) -> &LlamaBackend {
        shared_backend()
    }

    pub fn gpu_layers(&self) -> u32 {
        self.gpu_layers
    }
}

impl BackendModel for LlamaCppModel {
    fn generate(
        &self,
        prompt: &str,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        // n_batch == n_ctx so prefill batches always fit. Default n_batch=512
        // hits GGML_ASSERT and crashes the engine on prompts longer than 512.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.n_ctx))
            .with_n_batch(self.n_ctx);
        let mut ctx = self
            .model
            .new_context(shared_backend(), ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create context: {e}"))?;
        generate_streaming(&self.model, &mut ctx, prompt, params, on_token)
    }

    fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
    ) -> anyhow::Result<String> {
        apply_chat_template_with_fallback(
            &self.model,
            messages,
            tools,
            tool_choice,
            self.chat_template_override.as_deref(),
        )
    }

    fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    fn n_ctx_train(&self) -> u32 {
        self.n_ctx_train
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn supports_batching(&self) -> bool {
        true
    }

    /// Vulkan compiles each pipeline the first time a run needs it, which
    /// made a server's first request about 5 s slower than the next ones
    /// (gemma-3-4b on an RTX 3080: 4.6 s, then 0.36 s). The device keeps what
    /// it compiled, so a short prompt and one generated token through a
    /// throwaway context leave the request shapes ready.
    fn warm_up(&self) -> anyhow::Result<()> {
        // Nothing compiles for the CPU: there it would only cost time.
        if self.gpu_layers == 0 {
            return Ok(());
        }
        let n_ctx = self.n_ctx.min(WARM_UP_CTX);
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_ctx);
        let mut ctx = self
            .model
            .new_context(shared_backend(), ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create the warm-up context: {e}"))?;
        // Any real token does: the shapes are what get compiled.
        let token = *self
            .model
            .vocab()
            .tokenize(b"Hello", false, false)
            .first()
            .ok_or_else(|| anyhow::anyhow!("no token to warm up with"))?;
        let mut pos = 0i32;
        for n in warm_up_batches(n_ctx) {
            let mut batch = LlamaBatch::new(n, 1);
            for i in 0..n {
                batch.add(token, pos, &[0], i + 1 == n)?;
                pos += 1;
            }
            ctx.decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("warm-up decode of {n} tokens failed: {e}"))?;
        }
        Ok(())
    }

    fn kv_bytes_per_token(&self) -> u64 {
        kv_bytes_per_token(&self.model)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn embed(&self, text: &str) -> anyhow::Result<EmbedResult> {
        let tokens = self.model.vocab().tokenize(text.as_bytes(), true, true); // add_special, parse_special

        if tokens.is_empty() {
            anyhow::bail!("empty input produces no tokens");
        }

        let n_tokens = tokens.len().min(self.n_ctx as usize);
        let n_batch: u32 = (n_tokens as u32).min(self.n_ctx);

        let ctx_params = LlamaContextParams::default()
            .with_embeddings(true)
            .with_n_ctx(NonZeroU32::new(self.n_ctx))
            .with_n_batch(n_batch);
        let mut ctx = self
            .model
            .new_context(shared_backend(), ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create embedding context: {e}"))?;

        let mut batch = LlamaBatch::new(n_tokens.max(512), 1);
        let last_idx = n_tokens as i32 - 1;
        for (i, token) in (0_i32..).zip(tokens[..n_tokens].iter()) {
            batch.add(*token, i, &[0], i == last_idx)?;
        }

        ctx.decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;

        let raw = match ctx.embeddings_seq_ith(0) {
            Ok(emb) => emb.to_vec(),
            // No pooled sequence embedding: the model uses LLAMA_POOLING_TYPE_NONE
            // (embeddings are always enabled on this context), so take the last
            // token's embedding instead.
            Err(_) => {
                ctx.embeddings_ith(last_idx)
                    .map_err(|e| anyhow::anyhow!("embeddings_ith failed: {e}"))?
                    .to_vec()
            }
        };

        let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        let embedding = if norm > 0.0 {
            raw.iter().map(|x| x / norm).collect()
        } else {
            raw
        };

        Ok(EmbedResult {
            embedding,
            prompt_tokens: n_tokens as u32,
        })
    }

    #[cfg(feature = "vision")]
    fn supports_vision(&self) -> bool {
        self.mtmd_ctx.is_some()
    }

    #[cfg(feature = "vision")]
    fn generate_multimodal(
        &self,
        messages: &[MultimodalMessage],
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let mtmd = self.mtmd_ctx.as_ref()
            .ok_or_else(|| anyhow::anyhow!("model was not loaded with a multimodal projector"))?;

        let marker = mtmd_default_marker();

        // Build (role, text_with_markers) pairs for the chat template, and
        // collect image bytes in the order markers appear.
        let mut template_messages: Vec<(String, String)> = Vec::with_capacity(messages.len());
        // Borrow, don't clone: `from_buffer` copies internally; `messages` outlives use.
        let mut image_bytes: Vec<&[u8]> = Vec::new();

        for msg in messages {
            let mut text = String::new();
            for part in &msg.content {
                match part {
                    ContentPart::Text(t) => text.push_str(t),
                    ContentPart::ImageBytes { data, .. } => {
                        text.push_str(marker);
                        image_bytes.push(data.as_slice());
                    }
                }
            }
            template_messages.push((msg.role.clone(), text));
        }

        // Apply the model's chat template to get the final prompt string.
        // Vision + tools still inject the tool preamble upstream (into the
        // multimodal messages), so no tools are rendered natively here.
        let prompt = apply_chat_template_with_fallback(
            &self.model,
            &template_messages,
            &[],
            &ToolChoice::None,
            self.chat_template_override.as_deref(),
        )?;

        // Hold the projector context from bitmap decode through prompt
        // evaluation; generation below runs without it.
        let mut mtmd_ctx = mtmd.lock()
            .map_err(|_| anyhow::anyhow!("multimodal context lock poisoned"))?;

        // Create bitmaps from image bytes.
        let bitmaps: Vec<MtmdBitmap> = image_bytes.iter()
            .map(|data| {
                // placeholder = false → decode the actual pixels (preserves pre-0.1.150 behavior)
                MtmdBitmap::from_buffer(&mtmd_ctx, data, false)
                    .map_err(|e| anyhow::anyhow!("failed to create bitmap: {e}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let bitmap_refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();

        // Tokenize prompt + images into interleaved chunks.
        let input_text = MtmdInputText {
            text: prompt,
            add_special: true,
            parse_special: true,
        };
        let chunks = mtmd_ctx.tokenize(input_text, &bitmap_refs)
            .map_err(|e| anyhow::anyhow!("multimodal tokenization failed: {e}"))?;

        let prompt_tokens = chunks.total_tokens() as u32;
        tracing::info!(prompt_tokens, n_chunks = chunks.len(), "multimodal tokenized");

        // Create a fresh context for this request.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.n_ctx))
            .with_n_batch(self.n_ctx);
        let mut ctx = self.model
            .new_context(shared_backend(), ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create context: {e}"))?;

        // Evaluate all chunks (text + image embeddings) into the context.
        let n_past = chunks.eval_chunks(
            &mut mtmd_ctx,
            &mut ctx,
            0,                    // n_past
            0,                    // seq_id
            self.n_ctx as i32,    // n_batch
            true,                 // logits_last
        ).map_err(|e| anyhow::anyhow!("multimodal eval failed: {e}"))?;
        drop(mtmd_ctx);

        if params.prefill_only {
            return Ok(GenerateResult {
                prompt_tokens,
                completion_tokens: 0,
                cache_hit: false,
            });
        }

        // Sampling loop — identical to the text path.
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::temp(params.temperature),
            LlamaSampler::top_k(params.top_k),
            LlamaSampler::top_p(params.top_p, 1),
            LlamaSampler::dist(params.seed),
        ]);

        let vocab = self.model.vocab();
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut completion_tokens = 0u32;

        // `n_cur` is the KV-cache position of the token being decoded; it starts
        // just past the prompt (`n_past`) and advances one slot per generated token.
        for (n_cur, _) in (n_past..).zip(0..params.max_tokens) {
            // -1 = last logits row. `eval_chunks` emits logits only at the final
            // position; the single-token decodes below put theirs there too.
            let token = sampler.sample(&ctx, -1);
            sampler.accept(token);

            if vocab.is_eog(token) {
                break;
            }

            completion_tokens += 1;
            let piece = token_piece(&vocab, token, &mut decoder);

            if !on_token(&piece) {
                break;
            }

            let mut batch = llama_cpp_2::llama_batch::LlamaBatch::new(1, 1);
            batch.add(token, n_cur, &[0], true)?;
            ctx.decode(&mut batch)?;
        }

        Ok(GenerateResult {
            prompt_tokens,
            completion_tokens,
            cache_hit: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(device_type: llama_cpp_2::LlamaBackendDeviceType, total: usize, free: usize) -> llama_cpp_2::LlamaBackendDevice {
        llama_cpp_2::LlamaBackendDevice {
            index: 0,
            name: String::new(),
            description: String::new(),
            backend: String::new(),
            memory_total: total,
            memory_free: free,
            device_type,
        }
    }

    #[test]
    fn gpu_memory_counts_discrete_gpus_or_else_integrated_ones() {
        use llama_cpp_2::LlamaBackendDeviceType::{Cpu, Gpu, IntegratedGpu};
        const GB: usize = 1 << 30;
        // An RTX 3080 with an Intel iGPU and the CPU: the 3080 alone.
        let pc = [device(Cpu, 64 * GB, 40 * GB), device(Gpu, 10 * GB, 4 * GB), device(IntegratedGpu, 32 * GB, 30 * GB)];
        assert_eq!(sum_gpu_memory(&pc), GpuMemory { total: 10 << 30, free: 4 << 30 });
        // Two discrete GPUs add up.
        let two = [device(Gpu, 24 * GB, 20 * GB), device(Gpu, 24 * GB, 10 * GB)];
        assert_eq!(sum_gpu_memory(&two), GpuMemory { total: 48 << 30, free: 30 << 30 });
        // A laptop with only an integrated GPU: that one.
        let laptop = [device(Cpu, 16 * GB, 8 * GB), device(IntegratedGpu, 8 * GB, 6 * GB)];
        assert_eq!(sum_gpu_memory(&laptop), GpuMemory { total: 8 << 30, free: 6 << 30 });
        // The CPU alone: nothing.
        assert_eq!(sum_gpu_memory(&[device(Cpu, 16 * GB, 8 * GB)]), GpuMemory::default());
    }

    // A representative KV-per-token value (Llama-3-8B: 32 layers, 8 kv_heads, 128 head_dim, fp16).
    const KV_BPT: u64 = 2 * 32 * 8 * 128 * 2; // 131_072 bytes

    #[test]
    fn kv_size_uses_the_head_size_the_model_names() {
        // Llama-3-8B names none and n_embd / n_head is right: 4096 / 32.
        assert_eq!(kv_bytes_per_token_pure(32, 8, 4096, 32, None, None), KV_BPT);
        // gemma-3-1b: 256-wide heads, where 1152 / 4 would say 288.
        assert_eq!(kv_bytes_per_token_pure(26, 1, 1152, 4, Some(256), Some(256)), 26 * 512 * 2);
        // Qwen3-0.6B: 128-wide heads, where 1024 / 16 would say 64.
        assert_eq!(kv_bytes_per_token_pure(28, 8, 1024, 16, Some(128), Some(128)), 28 * 8 * 256 * 2);
        // A value size the model doesn't name follows the key's.
        assert_eq!(
            kv_bytes_per_token_pure(2, 1, 64, 1, Some(192), None),
            kv_bytes_per_token_pure(2, 1, 64, 1, Some(192), Some(192))
        );
    }

    #[test]
    fn explicit_n_ctx_ignores_budget() {
        // User asked for 4096 — budget can only fit ~800 tokens; honour the request.
        let budget = KV_BPT * 800 + 8 * 1024 * 800;
        let n_ctx = resolve_n_ctx_pure(4096, 131_072, KV_BPT, 0, budget);
        assert_eq!(n_ctx, 4096);
    }

    #[test]
    fn auto_n_ctx_capped_by_budget() {
        // weights = 0, budget fits exactly 2000 tokens worth of KV+compute.
        let bpt = KV_BPT + 8 * 1024;
        let budget = bpt * 2000;
        let n_ctx = resolve_n_ctx_pure(0, 131_072, KV_BPT, 0, budget);
        assert_eq!(n_ctx, 2000);
    }

    #[test]
    fn auto_n_ctx_budget_after_weights() {
        // weights consume half the budget.
        let bpt = KV_BPT + 8 * 1024;
        let budget = bpt * 4000;
        let weights = bpt * 2000;
        let n_ctx = resolve_n_ctx_pure(0, 131_072, KV_BPT, weights, budget);
        assert_eq!(n_ctx, 2000);
    }

    #[test]
    fn auto_n_ctx_capped_by_train_length() {
        // Budget fits 100k tokens but the model was only trained on 8k.
        let bpt = KV_BPT + 8 * 1024;
        let budget = bpt * 100_000;
        let n_ctx = resolve_n_ctx_pure(0, 8192, KV_BPT, 0, budget);
        assert_eq!(n_ctx, 8192);
    }

    #[test]
    fn auto_n_ctx_floors_at_512_when_budget_tiny() {
        // Budget is 1 byte — impossible to fit any tokens; floor kicks in.
        let n_ctx = resolve_n_ctx_pure(0, 131_072, KV_BPT, 0, 1);
        assert_eq!(n_ctx, 512);
    }

    #[test]
    fn explicit_n_ctx_floors_at_512() {
        // Absurdly small explicit request still gets the minimum floor.
        let n_ctx = resolve_n_ctx_pure(64, 131_072, KV_BPT, 0, 0);
        assert_eq!(n_ctx, 512);
    }

    #[test]
    fn unlimited_budget_zero_no_budget_cap() {
        // memory_budget == 0 means unlimited — auto n_ctx only capped by n_ctx_train.
        let n_ctx = resolve_n_ctx_pure(0, 4096, KV_BPT, 0, 0);
        assert_eq!(n_ctx, 4096);
    }

    #[test]
    fn warm_up_runs_a_prompt_then_one_token_within_its_context() {
        assert_eq!(warm_up_batches(WARM_UP_CTX), vec![32, 1]);
        // A context too small for the whole prompt still gets both shapes.
        assert_eq!(warm_up_batches(10), vec![8, 1]);
        assert_eq!(warm_up_batches(2), vec![1]);
        for n_ctx in [1, 2, 3, 33, 34, 512] {
            let total: usize = warm_up_batches(n_ctx).iter().sum();
            assert!(total <= n_ctx as usize, "n_ctx {n_ctx}: {total} tokens");
        }
    }
}

#[cfg(test)]
mod kv_size_model_tests {
    use super::*;

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_gguf_without_named_head_sizes_keeps_the_plain_division() {
        let path = std::path::PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        let model = LlamaModel::load_from_file(shared_backend(), &path, &LlamaModelParams::default()).unwrap();
        // 24 layers × 2 KV heads × (64 + 64) × 2 bytes, 896 / 14 = 64.
        assert_eq!(kv_bytes_per_token(&model), 12_288);
    }
}
