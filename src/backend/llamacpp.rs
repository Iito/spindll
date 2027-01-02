// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use std::num::NonZeroU32;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
#[cfg(feature = "vision")]
use llama_cpp_2::mtmd::{MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText, mtmd_default_marker};
#[cfg(feature = "vision")]
use llama_cpp_2::sampling::LlamaSampler;

use crate::engine::streaming::{
    ExactCaches, GenerateParams, GenerateResult, Held, generate_streaming, generate_streaming_live, owner_of,
    save_conversation,
};
use crate::engine::apply_chat_template_with_fallback;
use crate::engine::tools::{ToolChoice, ToolSpec};
use crate::scheduler::budget::ContextRoom;
#[cfg(feature = "vision")]
use crate::engine::multimodal::{ContentPart, MultimodalMessage};
#[cfg(feature = "vision")]
use crate::engine::token_piece;
use super::traits::{BackendLoadParams, BackendModel, EmbedResult, InferenceBackend};
use crate::scheduler::gpu_budget::GpuShape;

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

/// The memory of the discrete GPUs llama.cpp runs models on, or `None` when
/// it has none: models then share system RAM with everything else, which the
/// RAM budget covers. Apple Silicon's GPU counts as a discrete one in
/// llama.cpp, but its memory is that same RAM.
pub fn discrete_gpu_memory() -> Option<GpuMemory> {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        return None;
    }
    discrete_only(&llama_cpp_2::list_llama_ggml_backend_devices())
}

fn discrete_only(devices: &[llama_cpp_2::LlamaBackendDevice]) -> Option<GpuMemory> {
    use llama_cpp_2::LlamaBackendDeviceType::Gpu;
    devices.iter().any(|d| d.device_type == Gpu).then(|| sum_gpu_memory(devices))
}

/// On a Mac, the memory Metal recommends a process keep on Apple Silicon's
/// GPU, and what is left of it, as llama.cpp reads them: MLX's arrays count
/// in it too. `None` elsewhere.
pub fn metal_gpu_memory() -> Option<GpuMemory> {
    use llama_cpp_2::LlamaBackendDeviceType::Gpu;
    if !cfg!(target_os = "macos") {
        return None;
    }
    let devices = llama_cpp_2::list_llama_ggml_backend_devices();
    devices.iter().any(|d| d.device_type == Gpu).then(|| sum_gpu_memory(&devices))
}

/// Whether the discrete GPU's driver keeps what doesn't fit in the GPU's
/// memory in system RAM instead of failing the allocation. NVIDIA's driver
/// does that for CUDA on Windows (its "sysmem fallback", on by default).
/// Vulkan fails there, and Linux has no such fallback.
pub fn discrete_gpu_spills() -> bool {
    cfg!(target_os = "windows") && cuda_gpu(&llama_cpp_2::list_llama_ggml_backend_devices())
}

fn cuda_gpu(devices: &[llama_cpp_2::LlamaBackendDevice]) -> bool {
    use llama_cpp_2::LlamaBackendDeviceType::Gpu;
    devices.iter().any(|d| d.device_type == Gpu && d.backend == "CUDA")
}

/// Read a model's GPU numbers without loading its weights. A vocabulary-only
/// load gives its vocabulary and its GGUF metadata, but not its
/// hyperparameters: llama.cpp skips them, and asking such a model for its
/// layers aborts the process. So layers, heads and context come from the
/// metadata. The weights count at their file size: llama.cpp keeps the token
/// embeddings on the CPU, but a model that ties its output to them puts a
/// copy of them on the GPU.
fn read_gpu_shape(path: &Path, mmproj_path: Option<&Path>) -> Option<GpuShape> {
    let params = LlamaModelParams::default().with_vocab_only(true);
    let model = LlamaModel::load_from_file(shared_backend(), path, &params).ok()?;
    let arch = model.meta_val_str("general.architecture").ok()?;
    let meta = |key: &str| model.meta_val_str(&format!("{arch}.{key}")).ok();
    let number = |key: &str| meta(key).and_then(|v| v.trim().parse::<u64>().ok());
    let n_layer = number("block_count")?;
    let heads = meta("attention.head_count").and_then(|v| per_layer(&v, n_layer));
    // Without a KV head count, every head has its own keys and values.
    let kv_heads = meta("attention.head_count_kv").and_then(|v| per_layer(&v, n_layer)).or(heads);
    let kv_bytes_per_token = kv_bytes_per_token_pure(
        1,
        kv_heads.map_or(0, |(sum, _)| sum),
        number("embedding_length").unwrap_or(0),
        heads.map_or(0, |(_, most)| most),
        number("attention.key_length"),
        number("attention.value_length"),
    );
    let small = |n: u64| u32::try_from(n).unwrap_or(u32::MAX);
    Some(GpuShape {
        weights: gguf_bytes(path),
        projector: mmproj_path.map_or(0, gguf_bytes),
        n_layer: small(n_layer),
        kv_bytes_per_token,
        n_vocab: u32::try_from(model.n_vocab()).unwrap_or(0),
        n_ctx_train: small(number("context_length").unwrap_or(0)),
    })
}

/// A head count from GGUF metadata, one number for every layer or one per
/// layer ("8", or "[0, 0, 8, ...]" for a hybrid model whose recurrent layers
/// have none), as (the sum over the layers, the largest).
fn per_layer(value: &str, n_layer: u64) -> Option<(u64, u64)> {
    let value = value.trim();
    match value.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
        Some(list) => {
            let counts = list
                .split(',')
                .map(|n| n.trim().parse::<u64>().ok())
                .collect::<Option<Vec<u64>>>()?;
            Some((counts.iter().sum(), counts.iter().copied().max().unwrap_or(0)))
        }
        None => {
            let n = value.parse::<u64>().ok()?;
            Some((n * n_layer, n))
        }
    }
}

/// A GGUF's size on disk, every part of a split one: llama.cpp loads
/// `<name>-00002-of-00003.gguf` and the rest from the first part.
fn gguf_bytes(path: &Path) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let parts = name.split_once("-00001-of-").and_then(|(prefix, rest)| {
        let n: u32 = rest.strip_suffix(".gguf")?.parse().ok()?;
        Some((prefix, n))
    });
    match parts {
        Some((prefix, n)) => (1..=n)
            .map(|i| size(&path.with_file_name(format!("{prefix}-{i:05}-of-{n:05}.gguf"))))
            .sum(),
        None => size(path),
    }
}

/// ~8 KB/token across MTL0+CPU compute buffers (n_batch == n_ctx).
const COMPUTE_BPT: u64 = 8 * 1024;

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

        // Recurrent and hybrid models can't drop part of a sequence.
        let can_trim = !model.is_recurrent() && !model.is_hybrid();
        Ok(Box::new(LlamaCppModel {
            live: Mutex::new(None),
            own: Mutex::new(()),
            room: OnceLock::new(),
            prefix_reuse: AtomicBool::new(true),
            can_trim,
            model: Arc::new(model),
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

    fn gpu_shape(&self, path: &Path, mmproj_path: Option<&Path>) -> Option<GpuShape> {
        read_gpu_shape(path, mmproj_path)
    }
}

/// A context kept open between requests, so the next request can keep the KV
/// state of the prefix it shares with this one (`generate_streaming_live`).
struct LiveContext {
    /// Borrows the `LlamaModel` of the `LlamaCppModel` that holds this, with
    /// the lifetime erased since both live in that struct. That's sound
    /// because `LlamaCppModel` declares `live` before `model`, so this is
    /// always dropped first, and a context reaches its model only through
    /// llama.cpp's own pointer, which moving the Rust struct doesn't change.
    ctx: LlamaContext<'static>,
    /// What the KV cache holds for sequence 0.
    held: Held,
    /// A hash of the encryption key of the caller these tokens came from, so
    /// one caller never reuses (or times) another caller's prefix.
    owner: Option<[u8; 32]>,
}

/// The context a request runs in.
enum Turn<'a, T> {
    /// Its model's own: the live context, or with prefix reuse off the one
    /// the memory budget counts with the model.
    Own(OwnTurn<'a, T>),
    /// One beside it, paid for by the room the budget has left, if it keeps
    /// one.
    Beside(Option<RoomShare<'a>>),
}

/// A request's hold on its model's own context. Letting go wakes the
/// requests waiting for a context.
struct OwnTurn<'a, T> {
    guard: Option<MutexGuard<'a, T>>,
    room: Option<&'a ContextRoom>,
}

impl<T> Deref for OwnTurn<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.guard.as_ref().expect("held until drop")
    }
}

impl<T> DerefMut for OwnTurn<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().expect("held until drop")
    }
}

impl<T> Drop for OwnTurn<'_, T> {
    fn drop(&mut self) {
        // Unlock first, so a request it wakes finds the context free.
        self.guard.take();
        if let Some(room) = self.room {
            room.came_free();
        }
    }
}

/// What a context beside its model's own took from the room, given back
/// when the request ends.
struct RoomShare<'a> {
    room: &'a ContextRoom,
    bytes: u64,
}

impl Drop for RoomShare<'_> {
    fn drop(&mut self) {
        self.room.give_back(self.bytes);
    }
}

/// Waits for a context of `bytes`: `own` if it's free, or else one beside it
/// while `room` covers it. `reset` clears what a request left in `own` when
/// it panicked. With no room kept, a request never waits.
fn take_turn<'a, T>(
    own: &'a Mutex<T>,
    room: Option<&'a ContextRoom>,
    bytes: u64,
    reset: impl Fn(&mut T),
) -> Turn<'a, T> {
    loop {
        // Trying `own` with the room locked: a turn that ends between the
        // try and the wait takes that lock to say so, so it can't be missed.
        let held = room.map(ContextRoom::lock);
        match own.try_lock() {
            Ok(guard) => return Turn::Own(OwnTurn { guard: Some(guard), room }),
            Err(TryLockError::Poisoned(poisoned)) => {
                own.clear_poison();
                let mut guard = poisoned.into_inner();
                reset(&mut guard);
                return Turn::Own(OwnTurn { guard: Some(guard), room });
            }
            Err(TryLockError::WouldBlock) => {
                let (Some(room), Some(mut held)) = (room, held) else {
                    return Turn::Beside(None);
                };
                if held.take(bytes) {
                    return Turn::Beside(Some(RoomShare { room, bytes }));
                }
                drop(room.wait(held));
            }
        }
    }
}

pub struct LlamaCppModel {
    /// The live context, if a request has made one. It must stay declared
    /// before `model`: see `LiveContext::ctx`.
    live: Mutex<Option<LiveContext>>,
    /// With prefix reuse off, a request's turn at the one context the memory
    /// budget counts with this model, which `live` takes with it on.
    own: Mutex<()>,
    /// Where a context beside the model's own comes from (`set_context_room`).
    /// Unset, nothing limits them.
    room: OnceLock<Arc<ContextRoom>>,
    /// Whether requests go through `live` (`set_prefix_reuse`).
    prefix_reuse: AtomicBool,
    /// False for recurrent and hybrid models, which can't drop part of a
    /// sequence and so reuse only a prompt that extends everything held.
    can_trim: bool,
    /// Shared with the model's batch scheduler, if it has one (`shared_model`).
    model: Arc<LlamaModel>,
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

    /// Whether one more token adds little to what a pass costs: reading the
    /// weights is most of it, on a GPU that has all of the model. In a mixture
    /// of experts each token reads experts of its own, and a CPU takes longer
    /// to compute a token than to read the weights.
    pub(crate) fn extra_tokens_are_cheap(&self) -> bool {
        let arch = self.model.meta_val_str("general.architecture").unwrap_or_default();
        let experts = self.model.meta_val_str(&format!("{arch}.expert_count"));
        let experts: u32 = experts.ok().and_then(|n| n.parse().ok()).unwrap_or(0);
        // A build for GPUs loads the model on the CPU when it finds none.
        let on_gpu = self.gpu_layers >= self.model.n_layer() && gpu_memory().total > 0;
        on_gpu && experts == 0
    }

    /// The loaded model, for a batch scheduler to run a context of its own on
    /// another thread. Its memory goes once both have let go of it.
    pub(crate) fn shared_model(&self) -> Arc<LlamaModel> {
        Arc::clone(&self.model)
    }

    pub fn llama_backend(&self) -> &LlamaBackend {
        shared_backend()
    }

    pub fn gpu_layers(&self) -> u32 {
        self.gpu_layers
    }

    /// Turn prefix reuse on (the default) or off. With it on, a request runs
    /// in a context the model keeps open between requests, and keeps the KV
    /// state of the longest prefix (16 tokens or more) it shares with the
    /// request before; turning it off frees that context's KV cache.
    pub fn set_prefix_reuse(&self, on: bool) {
        self.prefix_reuse.store(on, Ordering::Relaxed);
        if !on {
            *self.live.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }

    /// Run a request in the live context, reusing the longest prefix it
    /// shares with the request before, or a state `exact` saved
    /// (`generate_streaming_live`). A request that finds the context busy
    /// runs beside it (`generate_beside`), once the memory budget has room
    /// for another context, and waits for one to come free until then.
    /// `None`, having done nothing, when prefix reuse is off: the caller then
    /// runs it in a fresh context.
    pub(crate) fn try_generate_live(
        &self,
        prompt: &str,
        params: &GenerateParams,
        encryption_key: Option<&[u8; 32]>,
        exact: Option<&ExactCaches>,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Option<anyhow::Result<GenerateResult>> {
        if !self.prefix_reuse.load(Ordering::Relaxed) {
            return None;
        }
        let owner = owner_of(encryption_key);
        // A request that panicked mid-way left the KV cache unknown.
        let mut slot = match take_turn(&self.live, self.room(), self.context_bytes(), |slot| *slot = None) {
            Turn::Own(slot) => slot,
            Turn::Beside(_share) => {
                return Some(self.generate_beside(prompt, params, owner, exact, on_token));
            }
        };
        // Another caller's conversation isn't saved for them here: this
        // request would wait on the copy, which tells it how long theirs was.
        if let Some(live) = slot.as_mut()
            && live.owner != owner
        {
            live.ctx.clear_kv_cache();
            live.held.clear();
            live.owner = owner;
        }
        let live = match slot.as_mut() {
            Some(live) => live,
            None => match self.new_live_context(owner) {
                Ok(live) => slot.insert(live),
                Err(e) => return Some(Err(e)),
            },
        };
        Some(generate_streaming_live(
            &self.model,
            &mut live.ctx,
            &mut live.held,
            self.can_trim,
            prompt,
            params,
            exact,
            on_token,
        ))
    }

    /// Run a request that found the live context busy in a context of its
    /// own, as `generate_streaming_live` runs one in the live context: it
    /// starts from the saved state in the RAM tier it shares the most with,
    /// if any. The conversation is then saved there, since this context goes
    /// when the request ends, so overlapping chats keep their prefixes too.
    fn generate_beside(
        &self,
        prompt: &str,
        params: &GenerateParams,
        owner: Option<[u8; 32]>,
        exact: Option<&ExactCaches>,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let mut ctx = self.new_context()?;
        let mut held = Held::default();
        let result =
            generate_streaming_live(&self.model, &mut ctx, &mut held, self.can_trim, prompt, params, exact, on_token);
        // A Prefill request has saved its prompt already.
        if result.is_ok()
            && !params.prefill_only
            && let Some(caches) = exact
        {
            save_conversation(&ctx, caches, owner.as_ref(), &held, self.can_trim);
        }
        result
    }

    /// Free the idle live context before this model makes another full-size
    /// one (embeddings, images), so it never holds two at once: the memory
    /// budget counts one per model. A live context in use is left alone.
    fn release_idle_live(&self) {
        if let Ok(mut slot) = self.live.try_lock() {
            *slot = None;
        }
    }

    /// How many tokens the live context holds, if there is one.
    #[cfg(test)]
    pub(crate) fn live_len(&self) -> Option<usize> {
        self.live.lock().unwrap().as_ref().map(|live| live.held.tokens.len())
    }

    fn new_live_context(&self, owner: Option<[u8; 32]>) -> anyhow::Result<LiveContext> {
        let ctx = self.new_context()?;
        // SAFETY: see `LiveContext::ctx`.
        let ctx = unsafe { std::mem::transmute::<LlamaContext<'_>, LlamaContext<'static>>(ctx) };
        Ok(LiveContext { ctx, held: Held::default(), owner })
    }

    /// A context sized for this model's requests.
    fn new_context(&self) -> anyhow::Result<LlamaContext<'_>> {
        // n_batch == n_ctx so prefill batches always fit. Default n_batch=512
        // hits GGML_ASSERT and crashes the engine on prompts longer than 512.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.n_ctx))
            .with_n_batch(self.n_ctx);
        self.model
            .new_context(shared_backend(), ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create context: {e}"))
    }

    /// Run a request in a context made for it alone.
    pub(crate) fn generate_fresh(
        &self,
        prompt: &str,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let _turn = self.fresh_turn();
        let mut ctx = self.new_context()?;
        generate_streaming(&self.model, &mut ctx, prompt, params, on_token)
    }

    /// Wait until a request may make a context for itself alone: the one the
    /// memory budget counts with this model is free, or the budget has room
    /// for another. Hold what this returns while the context lives.
    pub(crate) fn fresh_turn(&self) -> impl Sized + '_ {
        take_turn(&self.own, self.room(), self.context_bytes(), |_| {})
    }

    /// Limit the contexts this model's requests open beside its own to what
    /// `room` covers. The model manager passes its memory budget's room.
    pub fn set_context_room(&self, room: Arc<ContextRoom>) {
        let _ = self.room.set(room);
    }

    fn room(&self) -> Option<&ContextRoom> {
        self.room.get().map(Arc::as_ref)
    }

    /// What one of this model's contexts takes: its KV cache and its compute
    /// buffers.
    fn context_bytes(&self) -> u64 {
        (kv_bytes_per_token(&self.model) + COMPUTE_BPT) * self.n_ctx as u64
    }
}

impl BackendModel for LlamaCppModel {
    fn generate(
        &self,
        prompt: &str,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        if let Some(result) = self.try_generate_live(prompt, params, None, None, &mut *on_token) {
            return result;
        }
        self.generate_fresh(prompt, params, on_token)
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

        self.release_idle_live();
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
        self.release_idle_live();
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
                cached_tokens: 0,
            });
        }

        // Sampling loop — identical to the text path.
        let mut sampler = LlamaSampler::chain_simple(crate::engine::streaming::base_samplers(params));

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
            cached_tokens: 0,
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
    fn only_a_cuda_gpu_counts_as_spilling() {
        use llama_cpp_2::LlamaBackendDeviceType::{Cpu, Gpu, IntegratedGpu};
        let on = |backend: &str, device_type| llama_cpp_2::LlamaBackendDevice { backend: backend.into(), ..device(device_type, 0, 0) };
        assert!(cuda_gpu(&[on("CPU", Cpu), on("CUDA", Gpu)]));
        assert!(!cuda_gpu(&[on("CPU", Cpu), on("Vulkan", Gpu)]));
        assert!(!cuda_gpu(&[on("CUDA", IntegratedGpu)]));
        assert!(!cuda_gpu(&[]));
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

    #[test]
    fn only_a_discrete_gpu_gets_its_own_budget() {
        use llama_cpp_2::LlamaBackendDeviceType::{Cpu, Gpu, IntegratedGpu};
        const GB: usize = 1 << 30;
        let pc = [device(Cpu, 64 * GB, 40 * GB), device(Gpu, 10 * GB, 9 * GB), device(IntegratedGpu, 32 * GB, 30 * GB)];
        assert_eq!(discrete_only(&pc), Some(GpuMemory { total: 10 << 30, free: 9 << 30 }));
        // An integrated GPU runs models in system RAM.
        let laptop = [device(Cpu, 16 * GB, 8 * GB), device(IntegratedGpu, 8 * GB, 6 * GB)];
        assert_eq!(discrete_only(&laptop), None);
        assert_eq!(discrete_only(&[device(Cpu, 16 * GB, 8 * GB)]), None);
    }

    #[test]
    fn head_counts_read_as_one_number_or_one_per_layer() {
        assert_eq!(per_layer("8", 32), Some((256, 8)));
        // LFM2: attention on some layers only.
        assert_eq!(per_layer("[0, 0, 8, 0, 8]", 5), Some((16, 8)));
        assert_eq!(per_layer("[true, false]", 2), None);
        assert_eq!(per_layer("", 2), None);
    }

    /// The shape read without loading the weights matches what a full load
    /// of the same model reports. `SPINDLL_GPU_SHAPE_GGUF` names the model.
    #[test]
    #[ignore] // requires a downloaded model
    fn a_shape_read_without_weights_matches_the_loaded_model() {
        let path = std::env::var("SPINDLL_GPU_SHAPE_GGUF").expect("set SPINDLL_GPU_SHAPE_GGUF to a GGUF");
        let path = Path::new(&path);
        let shape = read_gpu_shape(path, None).expect("a shape");
        let params = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(shared_backend(), path, &params).unwrap();
        assert_eq!(shape.n_layer, model.n_layer());
        assert_eq!(shape.n_ctx_train, model.n_ctx_train());
        assert_eq!(i64::from(shape.n_vocab), i64::from(model.n_vocab()));
        assert_eq!(shape.kv_bytes_per_token, kv_bytes_per_token(&model));
        assert_eq!(shape.weights, std::fs::metadata(path).unwrap().len());
        assert!(shape.weights >= model.size(), "{} < {}", shape.weights, model.size());
        eprintln!("{shape:?}");
    }

    #[test]
    fn a_split_gguf_counts_every_part() {
        let dir = tempfile::tempdir().unwrap();
        let make = |name: &str, len: u64| {
            let p = dir.path().join(name);
            std::fs::File::create(&p).unwrap().set_len(len).unwrap();
            p
        };
        let first = make("qwen2.5-3b-instruct-fp16-00001-of-00002.gguf", 300);
        make("qwen2.5-3b-instruct-fp16-00002-of-00002.gguf", 200);
        assert_eq!(gguf_bytes(&first), 500);
        assert_eq!(gguf_bytes(&make("model.gguf", 42)), 42);
        // A missing part counts as nothing rather than failing the load.
        let lone = make("lone-00001-of-00003.gguf", 7);
        assert_eq!(gguf_bytes(&lone), 7);
    }

    /// Apple Silicon's GPU is a `Gpu` to llama.cpp, but its memory is system
    /// RAM, so it keeps the RAM budget.
    #[cfg(target_os = "macos")]
    #[test]
    fn apple_silicon_has_no_discrete_gpu() {
        assert_eq!(discrete_gpu_memory(), None);
    }

    /// Metal recommends keeping part of the RAM on the GPU: 10.7 of 16 GB on
    /// an M4, 17.8 of 24 GB on an M4 Pro.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_mac_counts_its_gpu_against_metals_recommended_limit() {
        let metal = metal_gpu_memory().expect("the Metal device");
        let ram = crate::scheduler::budget::total_memory_bytes();
        assert!(metal.total >= ram / 2 && metal.total <= ram * 4 / 5, "{} of {ram}", metal.total);
        assert!(metal.free <= metal.total);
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
mod turn_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn is_own<T>(turn: &Turn<'_, T>) -> bool {
        matches!(turn, Turn::Own(_))
    }

    #[test]
    fn a_free_model_context_is_taken_first() {
        let own = Mutex::new(());
        let room = ContextRoom::new(1_000);
        assert!(is_own(&take_turn(&own, Some(&room), 100, |_| {})));
        assert!(room.lock().take(1_000), "the room stayed untouched");
    }

    #[test]
    fn a_busy_model_context_opens_one_beside_while_the_room_covers_it() {
        let own = Mutex::new(());
        let room = ContextRoom::new(250);
        let _busy = own.lock().unwrap();
        let first = take_turn(&own, Some(&room), 100, |_| {});
        let second = take_turn(&own, Some(&room), 100, |_| {});
        assert!(matches!(first, Turn::Beside(Some(_))));
        assert!(matches!(second, Turn::Beside(Some(_))));
        assert!(!room.lock().take(100), "two contexts took 200 of 250 bytes");
        drop(first);
        assert!(room.lock().take(100), "an ended request gave its bytes back");
    }

    #[test]
    fn without_a_room_nothing_waits() {
        let own = Mutex::new(());
        let _busy = own.lock().unwrap();
        assert!(matches!(take_turn(&own, None, u64::MAX, |_| {}), Turn::Beside(None)));
    }

    /// Starts a request on its own thread and says which context it got.
    fn request(own: &'static Mutex<()>, room: &'static ContextRoom, got: mpsc::Sender<bool>) {
        std::thread::spawn(move || {
            let turn = take_turn(own, Some(room), 100, |_| {});
            got.send(is_own(&turn)).unwrap();
        });
    }

    #[test]
    fn a_full_room_makes_a_request_wait_for_the_model_context() {
        let own: &'static Mutex<()> = Box::leak(Box::new(Mutex::new(())));
        let room: &'static ContextRoom = Box::leak(Box::new(ContextRoom::new(50)));
        let busy = take_turn(own, Some(room), 100, |_| {});
        assert!(is_own(&busy));
        let (tx, rx) = mpsc::channel();
        request(own, room, tx);
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "no room: it waits");
        drop(busy);
        assert_eq!(rx.recv_timeout(Duration::from_millis(200)), Ok(true), "woken by the release");
    }

    #[test]
    fn a_waiting_request_takes_the_room_a_finished_one_gave_back() {
        let own: &'static Mutex<()> = Box::leak(Box::new(Mutex::new(())));
        let room: &'static ContextRoom = Box::leak(Box::new(ContextRoom::new(100)));
        let _busy = take_turn(own, Some(room), 100, |_| {});
        let beside = take_turn(own, Some(room), 100, |_| {});
        assert!(matches!(beside, Turn::Beside(Some(_))));
        let (tx, rx) = mpsc::channel();
        request(own, room, tx);
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "the room is full: it waits");
        drop(beside);
        assert_eq!(rx.recv_timeout(Duration::from_millis(200)), Ok(false), "it got the room back");
    }

    #[test]
    fn a_context_a_panic_left_is_reset_before_reuse() {
        let own = Mutex::new(7);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _turn = take_turn(&own, None, 100, |_| {});
            panic!("a request failed mid-way");
        }));
        let Turn::Own(turn) = take_turn(&own, None, 100, |n| *n = 0) else {
            panic!("the model's context is free again");
        };
        assert_eq!(*turn, 0);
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

#[cfg(test)]
mod extra_token_model_tests {
    use super::*;

    fn cheap(path: &Path, gpu_layers: u32) -> bool {
        let params = BackendLoadParams {
            n_ctx: 512,
            n_gpu_layers: Some(gpu_layers),
            memory_budget: 0,
            #[cfg(feature = "vision")]
            mmproj_path: None,
        };
        let model = LlamaCppBackend.load_model(path, params).unwrap();
        model.as_any().downcast_ref::<LlamaCppModel>().unwrap().extra_tokens_are_cheap()
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn extra_tokens_are_cheap_only_with_every_layer_on_a_gpu() {
        let path = std::path::PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        // It has 24 layers.
        assert!(!cheap(&path, 0) && !cheap(&path, 23));
        assert_eq!(cheap(&path, 24), gpu_memory().total > 0);
    }

    /// `SPINDLL_MOE_GGUF` names the model.
    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn extra_tokens_are_not_cheap_in_a_mixture_of_experts() {
        let path = std::env::var("SPINDLL_MOE_GGUF").expect("set SPINDLL_MOE_GGUF to a mixture-of-experts GGUF");
        assert!(!cheap(Path::new(&path), 999));
    }
}
