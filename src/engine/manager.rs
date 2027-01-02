// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use llama_cpp_2::context::params::LlamaContextParams;
use std::num::NonZeroU32;
use tokio::task::JoinHandle;

use crate::backend::llamacpp::{GpuMemory, LlamaCppModel};
use crate::backend::{BackendLoadParams, BackendModel, InferenceBackend};
use crate::model_store::registry::ModelFormat;
use crate::scheduler::gpu_budget::{self, gigabytes, GpuShape};
use crate::scheduler::budget::ContextRoom;

use super::batch::{BatchEvent, BatchRequest, BatchScheduler};
use super::kv_cache::{KvCache, spill_into};
use super::kv_ram_cache::KvRamCache;
use super::metrics::Metrics;
use super::ram_cache::RamCache;
use super::streaming::{ExactCaches, GenerateParams, GenerateResult, generate_streaming_exact};
use super::tools::{ToolChoice, ToolSpec};

/// Eviction tier. Low evicts first, LRU tiebreak within tier. A load never
/// evicts a model of a higher tier than its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvictionPriority {
    Low,
    #[default]
    Normal,
    High,
}

impl EvictionPriority {
    fn evict_order(self) -> u8 {
        match self {
            Self::Low => 0,
            Self::Normal => 1,
            Self::High => 2,
        }
    }

    /// Whether a load of this priority may evict a model of `other`: one of
    /// the same priority or lower.
    fn may_evict(self, other: Self) -> bool {
        other.evict_order() <= self.evict_order()
    }
}

impl std::str::FromStr for EvictionPriority {
    type Err = String;

    /// `low`, `normal` or `high`, in any case.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "normal" => Ok(Self::Normal),
            "high" => Ok(Self::High),
            _ => Err(format!("unknown priority {s:?}: use low, normal or high")),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// `None` = auto.
    pub gpu_layers: Option<u32>,
    pub digest: String,
    pub priority: EvictionPriority,
    /// Reload this long after eviction under VRAM pressure. `None` disables.
    pub idle_reload: Option<Duration>,
    /// Path to the multimodal projector GGUF. Enables vision on this model.
    #[cfg(feature = "vision")]
    pub mmproj_path: Option<PathBuf>,
}

/// A model that has been loaded into memory and is ready for inference.
pub struct LoadedModel {
    /// The backend model, dispatching to GGUF or MLX as appropriate.
    pub model: Box<dyn BackendModel>,
    /// Path to the model file or directory on disk.
    pub file_path: PathBuf,
    /// Context window size (number of tokens).
    pub n_ctx: u32,
    /// Trained context length from metadata (0 if unknown).
    pub n_ctx_train: u32,
    /// Approximate memory footprint in bytes.
    pub size_bytes: u64,
    /// What the model takes on a discrete GPU, the batch scheduler's context
    /// included: weights, KV cache and compute buffers. 0 when it doesn't
    /// run on one.
    pub gpu_bytes: u64,
    /// What it needs of the GPU and what the GPU has, when it was loaded
    /// past that: a request whose context the GPU can't hold fails, since
    /// contexts are made per request, and its error says why.
    gpu_over: Option<String>,
    /// The batch scheduler's slots (0 if no scheduler). Its context holds
    /// `n_ctx` tokens for each.
    pub scheduler_slots: usize,
    /// The contexts of `n_ctx` tokens it counts as: one, or one for each slot
    /// and, when it takes images, one more for those requests.
    contexts: u64,
    /// The batch scheduler's thread, whose handle is in `batch_threads`.
    scheduler_thread: Option<std::thread::ThreadId>,
    /// When it last started or finished a request, for LRU eviction.
    pub last_used: RwLock<Instant>,
    /// Requests it is running now: a busy model isn't idle, however long ago
    /// its request started.
    in_flight: Arc<AtomicUsize>,
    /// Number of layers offloaded to GPU.
    pub gpu_layers: u32,
    /// Original gpu_layers request, reused on idle-reload.
    pub requested_gpu_layers: Option<u32>,
    /// SHA-256 digest of the model file, used for KV cache keying.
    pub digest: String,
    /// On-disk format of this model.
    pub format: ModelFormat,
    /// True when the chat template's generation prompt ends inside an opened
    /// `<think>` block (probed once at load): the model streams its reasoning
    /// with no opening tag, and the OpenAI surface routes it into
    /// `reasoning_content` from the first token.
    pub reasoning_forced_open: bool,
    /// Channel to submit requests to this model's batch scheduler (if running).
    pub batch_tx: Option<std::sync::mpsc::Sender<BatchRequest>>,
    pub priority: EvictionPriority,
    pub idle_reload: Option<Duration>,
    #[cfg(feature = "vision")]
    pub mmproj_path: Option<PathBuf>,
}

impl LoadedModel {
    /// Its last use, for picking what to evict: now while it runs a request.
    fn last_use(&self) -> Instant {
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            Instant::now()
        } else {
            *self.last_used.read().unwrap()
        }
    }
}

#[derive(Debug, Clone)]
struct PendingReload {
    name: String,
    path: PathBuf,
    digest: String,
    gpu_layers: Option<u32>,
    priority: EvictionPriority,
    idle_reload: Duration,
    #[cfg(feature = "vision")]
    mmproj_path: Option<PathBuf>,
}

/// A GPU's memory, which the manager keeps its models within: a discrete
/// GPU's own, or on a Mac the part of RAM Metal recommends for its GPU. Its
/// models get evicted from it, least recently used first, before a load that
/// wouldn't fit, and a model too big for the empty GPU gets only the layers
/// that fit there, unless the GPU's memory spills into system RAM.
struct GpuBudget {
    /// Reads the GPUs' memory now: [`crate::backend::llamacpp::discrete_gpu_memory`],
    /// or a fake GPU in tests.
    probe: Box<dyn Fn() -> GpuMemory + Send + Sync>,
    /// What other programs held on the GPUs when the manager last had no
    /// model there.
    others: Mutex<u64>,
    /// One load at a time, so two loads can't count on the same free memory.
    loading: Mutex<()>,
    /// What happens to memory past the GPU's, when it isn't refused: a model
    /// too big for the GPU then loads whole, with this in its warning. NVIDIA's
    /// driver keeps it in system RAM for CUDA on Windows (see
    /// [`crate::backend::llamacpp::discrete_gpu_spills`]), which ran faster
    /// than moving layers to the CPU, and macOS pages a Mac's.
    spill: Option<&'static str>,
}

/// [`GpuBudget::spill`] for CUDA on Windows.
const CUDA_SPILL: &str = "the GPU's driver keeps what doesn't fit in system RAM, where it runs slower";

/// [`GpuBudget::spill`] on a Mac.
const METAL_SPILL: &str = "past Metal's recommended limit, macOS pages the GPU's memory, which runs slower";

impl GpuBudget {
    fn new(probe: Box<dyn Fn() -> GpuMemory + Send + Sync>, spill: Option<&'static str>) -> Self {
        Self { probe, others: Mutex::new(0), loading: Mutex::new(()), spill }
    }

    /// The discrete GPU's budget, or on a Mac Metal's, or `None` without
    /// either.
    fn detect() -> Option<Self> {
        use crate::backend::llamacpp::{discrete_gpu_memory, discrete_gpu_spills, metal_gpu_memory};
        if discrete_gpu_memory().is_some() {
            let probe = Box::new(|| discrete_gpu_memory().unwrap_or_default());
            return Some(Self::new(probe, discrete_gpu_spills().then_some(CUDA_SPILL)));
        }
        metal_gpu_memory().map(|_| Self::new(Box::new(|| metal_gpu_memory().unwrap_or_default()), Some(METAL_SPILL)))
    }
}

/// What a load asks of the GPU.
struct GpuAsk {
    shape: GpuShape,
    /// The model's priority: it evicts no model of a higher one.
    priority: EvictionPriority,
    /// The context the model is counted with.
    n_ctx: u32,
    /// Its batch slots, with a context of that size each (0 without a batch
    /// scheduler).
    slots: usize,
    /// The layers it asks for: every one of them unless set.
    layers: u32,
    /// Set by hand, with `--gpu-layers` or in the load request: kept even
    /// when they don't fit.
    set: bool,
    /// Its layers can't move to the CPU: MLX runs every one on the GPU.
    whole: bool,
}

impl GpuAsk {
    /// Bytes on the GPU with `layers` of the model's layers there.
    fn bytes(&self, layers: u32) -> u64 {
        self.shape.bytes_with_slots(self.n_ctx, self.slots, layers)
    }
}

/// Where a load puts a model on the GPU.
struct GpuPlace {
    /// Its layers there; the rest run on the CPU.
    layers: u32,
    /// The GPU's bytes left for it, which an automatic context grows into.
    room: u64,
    /// What the model needs and the GPU has, when it loads anyway because
    /// its layers were set by hand: added to the error if the load fails.
    over: Option<String>,
}

/// How long after the start a load that doesn't fit the default budget waits
/// for more memory to come free. macOS gives back what a big model held only
/// a moment after the program that ran it has ended: on an M5 Max, a server
/// started right after one that held 20 GB measured 13.8 GB free instead of
/// 29.9, and refused the model the other had run.
const SETTLE: Duration = Duration::from_secs(5);

/// Multi-model manager with LRU memory budgeting.
///
/// Load by name, run inference, evict when tight.
pub struct ModelManager {
    backends: Vec<Box<dyn InferenceBackend>>,
    models: RwLock<HashMap<String, LoadedModel>>,
    default_n_ctx: u32,
    default_gpu_layers: u32,
    /// `--gpu-layers` was given: its layers are kept even when they don't
    /// fit the GPU.
    gpu_layers_set: bool,
    memory_budget: AtomicU64,
    /// Measures the memory free for models now, when the budget is what was
    /// free at the start and not a size the user set: see
    /// [`Self::set_remeasure_budget`].
    free_memory: Option<Box<dyn Fn() -> u64 + Send + Sync>>,
    /// When the manager was made.
    started: Instant,
    kv_cache: Option<Arc<KvCache>>,
    kv_ram_cache: Option<KvRamCache>,
    ram_cache: Option<RamCache>,
    metrics: Arc<Metrics>,
    batch_slots: usize,
    /// Warm each model up after loading it: see [`BackendModel::warm_up`].
    warm_up: bool,
    /// Reuse GGUF prompt prefixes across requests: see [`Self::set_prefix_reuse`].
    prefix_reuse: bool,
    /// Idle-reload gating: timestamp of last load/generate.
    last_activity: RwLock<Instant>,
    /// Idle-reload waits for this to hit zero.
    active_requests: AtomicUsize,
    /// Set by [`ModelManager::into_arc`]; required for idle-reload watchers.
    weak_self: OnceLock<Weak<ModelManager>>,
    watchers: Mutex<HashMap<String, JoinHandle<()>>>,
    /// The batch schedulers' threads, joined when the manager drops (see its
    /// `Drop`).
    batch_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// The GPU's budget: a discrete GPU's memory, or on a Mac Metal's
    /// recommended part of RAM. `None` without either.
    gpu: Option<GpuBudget>,
    /// The budget's room for contexts that GGUF requests open beside their
    /// model's own, kept current as models load and go. None without a
    /// budget.
    context_room: Option<Arc<ContextRoom>>,
}

fn loaded_model_memory_bytes(m: &LoadedModel) -> u64 {
    m.size_bytes + m.model.kv_bytes_per_token() * m.n_ctx as u64 * m.contexts
}

/// Bumps `active_requests` for the lifetime of an inference call.
struct ActiveGuard<'a>(&'a AtomicUsize);
impl<'a> ActiveGuard<'a> {
    fn new(c: &'a AtomicUsize) -> Self {
        c.fetch_add(1, Ordering::SeqCst);
        Self(c)
    }
}
impl<'a> Drop for ActiveGuard<'a> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A request on one model, from its start to its end: the model counts as
/// in use all along, and its last use is stamped at both ends, so one that
/// just finished a long answer isn't the least recently used. Take it before
/// any lock on the model table in the same function: it drops after them,
/// and its drop takes that lock again.
struct InUse<'a> {
    manager: &'a ModelManager,
    model: &'a str,
    in_flight: Option<Arc<AtomicUsize>>,
}

impl Drop for InUse<'_> {
    fn drop(&mut self) {
        if let Some(in_flight) = &self.in_flight {
            in_flight.fetch_sub(1, Ordering::SeqCst);
        }
        if let Some(m) = self.manager.models.read().unwrap().get(self.model) {
            *m.last_used.write().unwrap() = Instant::now();
        }
    }
}

impl ModelManager {
    /// Create a new manager. Pass `gpu_layers = None` to auto-detect (all layers on macOS Metal,
    /// CPU-only elsewhere). Pass `memory_budget = 0` to use total physical RAM as the cap
    /// (recommended on Apple Silicon's unified memory).
    pub fn new(n_ctx: u32, gpu_layers: Option<u32>, memory_budget: u64) -> anyhow::Result<Self> {
        #[allow(unused_mut)]
        let mut backends: Vec<Box<dyn InferenceBackend>> = vec![
            Box::new(crate::backend::llamacpp::LlamaCppBackend::new()?),
        ];

        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
        {
            if ensure_mlx_metallib() {
                backends.push(Box::new(crate::backend::mlx_swift::MlxBackend));
            } else {
                tracing::warn!("mlx.metallib not available; MLX backend disabled");
            }
        }

        let default_gpu_layers = gpu_layers.unwrap_or(crate::backend::default_gpu_layers());

        let memory_budget = if memory_budget == 0 {
            crate::scheduler::budget::total_memory_bytes()
        } else {
            memory_budget
        };

        Ok(Self {
            backends,
            models: RwLock::new(HashMap::new()),
            default_n_ctx: n_ctx,
            default_gpu_layers,
            gpu_layers_set: gpu_layers.is_some(),
            memory_budget: AtomicU64::new(memory_budget),
            free_memory: None,
            started: Instant::now(),
            kv_cache: None,
            kv_ram_cache: None,
            ram_cache: None,
            metrics: Arc::new(Metrics::new()),
            batch_slots: 0,
            warm_up: false,
            prefix_reuse: true,
            last_activity: RwLock::new(Instant::now()),
            active_requests: AtomicUsize::new(0),
            weak_self: OnceLock::new(),
            watchers: Mutex::new(HashMap::new()),
            batch_threads: Mutex::new(Vec::new()),
            gpu: GpuBudget::detect(),
            context_room: Some(Arc::new(ContextRoom::new(memory_budget))),
        })
    }

    #[cfg(test)]
    pub fn with_backends(backends: Vec<Box<dyn InferenceBackend>>, memory_budget: u64) -> Self {
        Self {
            backends,
            models: RwLock::new(HashMap::new()),
            default_n_ctx: 2048,
            default_gpu_layers: 0,
            gpu_layers_set: false,
            memory_budget: AtomicU64::new(memory_budget),
            free_memory: None,
            started: Instant::now(),
            kv_cache: None,
            kv_ram_cache: None,
            ram_cache: None,
            metrics: Arc::new(Metrics::new()),
            batch_slots: 0,
            warm_up: false,
            prefix_reuse: true,
            last_activity: RwLock::new(Instant::now()),
            active_requests: AtomicUsize::new(0),
            weak_self: OnceLock::new(),
            watchers: Mutex::new(HashMap::new()),
            batch_threads: Mutex::new(Vec::new()),
            gpu: None,
            context_room: (memory_budget > 0).then(|| Arc::new(ContextRoom::new(memory_budget))),
        }
    }

    /// Give the manager a fake discrete GPU, read through `probe`.
    #[cfg(test)]
    fn with_gpu(mut self, probe: impl Fn() -> GpuMemory + Send + Sync + 'static) -> Self {
        self.gpu = Some(GpuBudget::new(Box::new(probe), None));
        self
    }

    /// Wrap into `Arc<Self>` with a `Weak` self-ref for idle-reload watchers.
    /// Required if any load uses `idle_reload`; `Arc::new(mgr)` disables it silently.
    pub fn into_arc(self) -> Arc<Self> {
        let arc = Arc::new(self);
        let _ = arc.weak_self.set(Arc::downgrade(&arc));
        arc
    }

    /// Measure the free memory again before refusing a load that doesn't fit
    /// the budget, and raise the budget when the load fits that. For a budget
    /// that is what was free at the start, not one the user set.
    pub fn set_remeasure_budget(&mut self, enabled: bool) {
        self.free_memory = if enabled {
            Some(Box::new(|| crate::scheduler::budget::MemoryBudget::detect(None).available_ram))
        } else {
            None
        };
    }

    /// Set the number of concurrent sequence slots for batch scheduling.
    /// When > 0, each loaded model gets a dedicated batch scheduler thread
    /// that multiplexes concurrent requests through a single context.
    pub fn set_batch_slots(&mut self, slots: usize) {
        self.batch_slots = slots;
    }

    /// Warm each model up right after it loads, so its first request doesn't
    /// pay for the GPU backend compiling its kernels. For servers: a one-shot
    /// run would only move that cost.
    pub fn set_warm_up(&mut self, on: bool) {
        self.warm_up = on;
    }

    /// Reuse prompt prefixes across requests on GGUF models (on by default).
    /// Each GGUF model then keeps one llama.cpp context open between
    /// requests, and a request keeps the KV state of the longest prefix, 16
    /// tokens or more, that its prompt shares with the request before, so a
    /// chat reads only its new turn. The context's KV cache is the one the
    /// memory budget already counts for the model. A request that finds the
    /// context busy runs in a fresh one, as every request did before. Off
    /// frees the kept contexts.
    pub fn set_prefix_reuse(&mut self, on: bool) {
        self.prefix_reuse = on;
        for loaded in self.models.read().unwrap().values() {
            if let Some(llama) = loaded.model.as_any().downcast_ref::<LlamaCppModel>() {
                llama.set_prefix_reuse(on);
            }
        }
    }

    fn total_loaded_bytes(&self) -> u64 {
        self.models
            .read()
            .unwrap()
            .values()
            .map(loaded_model_memory_bytes)
            .sum()
    }

    fn effective_budget(&self) -> u64 {
        self.memory_budget.load(Ordering::SeqCst)
    }

    /// Give the context room what the budget has left after the loaded
    /// models. Call it with the models' lock released.
    fn refresh_context_room(&self) {
        if let Some(room) = &self.context_room {
            room.set_spare(self.effective_budget().saturating_sub(self.total_loaded_bytes()));
        }
    }

    /// Raise the budget to what is free by now, for a load that doesn't fit
    /// it and fits that. Right after the start it keeps measuring for a while:
    /// see [`SETTLE`]. Returns the new budget, or `None` when the load still
    /// doesn't fit or the user set the budget.
    fn raise_budget(&self, needed: u64, priority: EvictionPriority) -> Option<u64> {
        let free_memory = self.free_memory.as_ref()?;
        let mut waiting = false;
        loop {
            // What models hold already, this one's weights included, isn't
            // added back. Some of it can still count as free: macOS takes a
            // model's weights out only once the GPU has used them. So this can
            // come out too low, and never too high.
            let free = free_memory();
            if no_room_beside_kept(&self.models.read().unwrap(), needed, priority, free).is_none() {
                let before = self.memory_budget.fetch_max(free, Ordering::SeqCst);
                let budget = before.max(free);
                self.refresh_context_room();
                tracing::info!(from_mib = before >> 20, to_mib = budget >> 20, "more memory is free than at the start: budget raised");
                return Some(budget);
            }
            if self.started.elapsed() >= SETTLE {
                return None;
            }
            if !std::mem::replace(&mut waiting, true) {
                tracing::info!(
                    needed_mib = needed >> 20,
                    free_mib = free >> 20,
                    "the model doesn't fit what is free: waiting a moment for more",
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Evict by (priority, LRU) until `needed` bytes fit, sparing models of
    /// a higher priority than `priority`: a load that can't fit next to those
    /// fails before evicting anything. Returns reload specs for any evicted
    /// model with `idle_reload` set; caller arms watchers.
    fn evict_for(&self, needed: u64, priority: EvictionPriority) -> anyhow::Result<Vec<PendingReload>> {
        let mut pending = Vec::new();
        let mut budget = self.effective_budget();
        if budget == 0 {
            return Ok(pending);
        }
        let refusal = no_room_beside_kept(&self.models.read().unwrap(), needed, priority, budget);
        if let Some(e) = refusal {
            budget = self.raise_budget(needed, priority).ok_or(e)?;
        }

        loop {
            // What is loaded and what may go, read under one lock: another
            // load may evict or add models in between.
            let victim = {
                let models = self.models.read().unwrap();
                let used: u64 = models.values().map(loaded_model_memory_bytes).sum();
                if used + needed <= budget {
                    return Ok(pending);
                }
                let victim = pick_evict_victim(
                    models
                        .iter()
                        .filter(|(_, m)| priority.may_evict(m.priority))
                        .map(|(name, m)| (name.as_str(), m.priority, m.last_use())),
                )
                .map(str::to_string);
                match victim {
                    Some(victim) => victim,
                    // Only models this load may not evict are left, and they
                    // leave it too little room.
                    None => {
                        return Err(no_room_beside_kept(&models, needed, priority, budget)
                            .unwrap_or_else(|| anyhow::anyhow!("no model left to evict for this one")));
                    }
                }
            };

            tracing::warn!(model = %victim, "evicting model under VRAM pressure");
            pending.extend(self.evict(&victim));
        }
    }

    /// Unload `victim` to make room, its memory free once this returns. Its
    /// file goes to the RAM cache when there is one. Returns its reload spec
    /// if it has `idle_reload` set.
    fn evict(&self, victim: &str) -> Option<PendingReload> {
        let model = self.models.write().unwrap().remove(victim)?;
        self.refresh_context_room();
        if let Some(cache) = &self.ram_cache {
            cache.warm(victim, &model.file_path);
        }
        let reload = model.idle_reload.map(|d| PendingReload {
            name: victim.to_string(),
            path: model.file_path.clone(),
            digest: model.digest.clone(),
            gpu_layers: model.requested_gpu_layers,
            priority: model.priority,
            idle_reload: d,
            #[cfg(feature = "vision")]
            mmproj_path: model.mmproj_path.clone(),
        });
        self.free(victim, model);
        reload
    }

    /// Free `model`, just taken out of `models`. Its batch scheduler shares
    /// it, so its memory stays taken until that ends: once its request
    /// channel closes and the requests it is running finish. This waits for
    /// it, up to 10 s.
    fn free(&self, name: &str, model: LoadedModel) {
        let scheduler = model.scheduler_thread;
        drop(model);
        let handle = {
            let mut threads = self.batch_threads.lock().unwrap();
            threads
                .iter()
                .position(|t| Some(t.thread().id()) == scheduler)
                .map(|i| threads.swap_remove(i))
        };
        let Some(handle) = handle else { return };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !handle.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if handle.is_finished() {
            let _ = handle.join();
        } else {
            tracing::warn!(model = name, "an unloaded model's batch scheduler is still running a request");
            self.batch_threads.lock().unwrap().push(handle);
        }
    }

    /// Make room on the discrete GPU for the model `name`: evict models from
    /// it, by priority and least recently used first, until the model fits
    /// next to the rest. A model too big for the empty GPU evicts every other
    /// model and gets only the layers that fit there; the rest run on the
    /// CPU. It keeps all its layers, with a warning, when they were set by
    /// hand or the GPU's memory spills (see [`GpuBudget::spill`]). Evicted
    /// models' reload specs go to `pending`.
    fn make_room_on_gpu(
        &self,
        gpu: &GpuBudget,
        name: &str,
        ask: &GpuAsk,
        pending: &mut Vec<PendingReload>,
    ) -> anyhow::Result<GpuPlace> {
        let on_gpu = |models: &HashMap<String, LoadedModel>| -> Vec<(String, u64, EvictionPriority, Instant)> {
            models
                .iter()
                .filter(|(_, m)| m.gpu_bytes > 0)
                .map(|(n, m)| (n.clone(), m.gpu_bytes, m.priority, m.last_use()))
                .collect()
        };

        let mem = (gpu.probe)();
        if mem.total == 0 {
            // The GPU stopped reporting its memory: nothing to budget against.
            return Ok(GpuPlace { layers: ask.layers, room: u64::MAX, over: None });
        }
        let others = {
            let mut others = gpu.others.lock().unwrap();
            // With none of its models there, all of the GPU's used memory is
            // other programs'.
            if on_gpu(&self.models.read().unwrap()).is_empty() {
                *others = mem.total.saturating_sub(mem.free);
            }
            *others
        };
        let room = mem.total.saturating_sub(others).saturating_sub(gpu_budget::MARGIN);
        let residents = on_gpu(&self.models.read().unwrap());
        // Models of a higher priority stay: this one gets what they leave, and
        // never spills into theirs.
        let mut kept: Vec<&str> = residents
            .iter()
            .filter(|r| !ask.priority.may_evict(r.2))
            .map(|r| r.0.as_str())
            .collect();
        kept.sort_unstable();
        let kept_bytes: u64 = residents.iter().filter(|r| !ask.priority.may_evict(r.2)).map(|r| r.1).sum();
        let has = if kept.is_empty() {
            format!(
                "the {} the GPU has for models ({} in all, {} of it used by other programs)",
                gigabytes(room),
                gigabytes(mem.total),
                gigabytes(others),
            )
        } else {
            format!(
                "the {} the GPU has left next to models of higher priority ({})",
                gigabytes(room.saturating_sub(kept_bytes)),
                kept.join(", "),
            )
        };
        let spills = gpu.spill.filter(|_| kept.is_empty());
        let (mut layers, mut over) = fit_on_gpu(name, ask, ask.layers, room.saturating_sub(kept_bytes), &has, spills)?;
        let needed = ask.bytes(layers);

        let victims: Vec<String> = gpu_evictions(
            room,
            needed,
            ask.priority,
            residents.iter().map(|(n, b, p, t)| (n.as_str(), *b, *p, *t)),
        )
        .into_iter()
        .map(str::to_string)
        .collect();
        for victim in victims {
            tracing::warn!(model = %victim, loading = name, "evicting model to make room on the GPU");
            pending.extend(self.evict(&victim));
        }

        // Other programs may have taken more of the GPU since it was measured:
        // the model needs room in what is free now as well, margin included.
        loop {
            let free = (gpu.probe)().free.saturating_sub(gpu_budget::MARGIN);
            if needed <= free {
                let used: u64 = on_gpu(&self.models.read().unwrap()).iter().map(|r| r.1).sum();
                return Ok(GpuPlace { layers, room: room.saturating_sub(used).min(free), over });
            }
            let residents = on_gpu(&self.models.read().unwrap());
            let victim = pick_evict_victim(
                residents
                    .iter()
                    .filter(|r| ask.priority.may_evict(r.2))
                    .map(|(n, _, p, t)| (n.as_str(), *p, *t)),
            )
            .map(str::to_string);
            let Some(victim) = victim else {
                if needed > room.saturating_sub(kept_bytes) {
                    // Bigger than the GPU, and loading whole: `over` says so
                    // already.
                    return Ok(GpuPlace { layers, room: free, over });
                }
                // It fit what other programs left before, not now.
                let has = format!(
                    "the {} free for models with no other model of spindll's on the GPU (other programs use the rest)",
                    gigabytes(free),
                );
                (layers, over) = fit_on_gpu(name, ask, layers, free, &has, spills)?;
                return Ok(GpuPlace { layers, room: free, over });
            };
            tracing::warn!(model = %victim, loading = name, free, "evicting model: other programs hold more of the GPU");
            pending.extend(self.evict(&victim));
        }
    }

    fn backend_for_format(&self, format: &ModelFormat) -> anyhow::Result<&dyn InferenceBackend> {
        let target = match format {
            ModelFormat::Gguf => "llamacpp",
            ModelFormat::Mlx => "mlx",
        };
        self.backends
            .iter()
            .find(|b| b.name() == target)
            .map(|b| b.as_ref())
            .ok_or_else(|| {
                let hint = match format {
                    ModelFormat::Mlx if !cfg!(feature = "mlx") => {
                        " (this build lacks the `mlx` feature — rebuild with \
                         `--features mlx` on Apple Silicon macOS)"
                    }
                    ModelFormat::Mlx => {
                        " (the `mlx` feature is enabled but the backend is only \
                         available on Apple Silicon macOS)"
                    }
                    ModelFormat::Gguf => "",
                };
                anyhow::anyhow!("no backend available for {target} format{hint}")
            })
    }

    fn infer_format(path: &Path) -> ModelFormat {
        if path.is_dir() {
            ModelFormat::Mlx
        } else {
            ModelFormat::Gguf
        }
    }

    /// Load a model from a GGUF file. Evicts LRU models if the memory budget would be exceeded.
    pub fn load_model(
        &self,
        name: &str,
        path: &Path,
        gpu_layers: Option<u32>,
    ) -> anyhow::Result<()> {
        self.load_model_with_options(
            name,
            path,
            LoadOptions { gpu_layers, ..LoadOptions::default() },
        )
    }

    /// Load a model with an explicit file digest for KV cache keying.
    pub fn load_model_with_digest(
        &self,
        name: &str,
        path: &Path,
        gpu_layers: Option<u32>,
        digest: String,
    ) -> anyhow::Result<()> {
        self.load_model_with_options(
            name,
            path,
            LoadOptions { gpu_layers, digest, ..LoadOptions::default() },
        )
    }

    #[tracing::instrument(skip(self, path, opts), fields(file_size))]
    pub fn load_model_with_options(
        &self,
        name: &str,
        path: &Path,
        opts: LoadOptions,
    ) -> anyhow::Result<()> {
        self.cancel_watcher(name);
        // On a discrete GPU, one load at a time: two would both count on the
        // same free memory.
        let _one_load = self
            .gpu
            .as_ref()
            .map(|g| g.loading.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let LoadOptions {
            gpu_layers,
            digest,
            priority,
            idle_reload,
            #[cfg(feature = "vision")]
            mmproj_path,
        } = opts;
        let format = Self::infer_format(path);
        let backend = self.backend_for_format(&format)?;
        let from_ram_cache = self
            .ram_cache
            .as_ref()
            .and_then(|c| c.get(name))
            .is_some();

        let file_size = if path.is_dir() {
            std::fs::read_dir(path)?
                .filter_map(|e| e.ok())
                .filter_map(|e| std::fs::metadata(e.path()).ok())
                .map(|m| m.len())
                .sum()
        } else {
            std::fs::metadata(path)?.len()
        };
        let mut pending_reloads = self.evict_for(file_size, priority)?;

        let layers = gpu_layers.unwrap_or(self.default_gpu_layers);

        // A model with layers on a discrete GPU needs room there too, its
        // batch slots' contexts included.
        #[cfg(feature = "vision")]
        let mmproj = mmproj_path.as_deref();
        #[cfg(not(feature = "vision"))]
        let mmproj: Option<&Path> = None;
        let slots = if format == ModelFormat::Gguf { self.batch_slots } else { 0 };
        let gpu_ask = match &self.gpu {
            Some(_) if layers > 0 => backend.gpu_shape(path, mmproj).map(|shape| GpuAsk {
                shape,
                priority,
                n_ctx: shape.context(self.default_n_ctx),
                slots,
                layers,
                set: gpu_layers.is_some() || self.gpu_layers_set,
                whole: format == ModelFormat::Mlx,
            }),
            _ => None,
        };
        let place = match (&self.gpu, &gpu_ask) {
            (Some(gpu), Some(ask)) => Some(self.make_room_on_gpu(gpu, name, ask, &mut pending_reloads)),
            _ => None,
        };

        for spec in pending_reloads {
            self.arm_reload_watcher(spec);
        }
        let place = place.transpose()?;
        let layers = place.as_ref().map_or(layers, |p| p.layers);
        // An automatic context grows into the room the model finds. One that
        // fills the GPU, its layers cut to fit or loaded past it as set by
        // hand, keeps the size it was counted with.
        let load_ctx = match (&gpu_ask, &place) {
            (Some(ask), Some(place))
                if self.default_n_ctx == 0 && (place.layers < ask.layers || place.over.is_some()) =>
            {
                ask.n_ctx
            }
            _ => self.default_n_ctx,
        };

        // Snapshot live availability BEFORE the load so the backend can
        // budget-resolve n_ctx against memory not yet consumed by weights.
        // Once weights are mmap'd / uploaded to Metal, available memory drops,
        // so the snapshot has to happen here, not inside the backend.
        let mem = crate::scheduler::budget::MemoryBudget::detect(None);
        let mut load_budget = mem.load_budget();
        // Image requests don't go through the scheduler: next to one they
        // need a context of their own.
        let images = u64::from(slots > 0 && mmproj.is_some());
        if let (Some(ask), Some(place)) = (&gpu_ask, &place) {
            // An auto-sized context fills what is left of the GPU, not of RAM,
            // after the projector and each context's logits.
            let for_context = place
                .room
                .saturating_sub(ask.shape.projector)
                .saturating_sub(ask.shape.logits_bytes() * (1 + images));
            load_budget = load_budget.min(for_context.max(1));
        }
        // The scheduler's context holds n_ctx tokens for each slot, so an
        // n_ctx sized from the budget shares the room left after the weights
        // between them, and the context of image requests.
        let contexts = slots.max(1) as u64 + images;
        let load_budget = if contexts > 1 {
            file_size + load_budget.saturating_sub(file_size) / contexts
        } else {
            load_budget
        };

        let load_params = BackendLoadParams {
            n_ctx: load_ctx,
            n_gpu_layers: Some(layers),
            memory_budget: load_budget,
            #[cfg(feature = "vision")]
            mmproj_path: mmproj_path.clone(),
        };

        // A model loaded past what the GPU has may fail to: say why.
        let gpu_over = place.as_ref().and_then(|p| p.over.clone());
        let over = gpu_over.as_deref();
        let explain = |e: anyhow::Error| match over {
            Some(over) => anyhow::anyhow!("{e}. {over}"),
            None => e,
        };
        let model = backend.load_model(path, load_params).map_err(explain)?;
        // The batch scheduler makes its context as it starts, n_ctx tokens
        // for each slot. Make room for all of it now, and for the context of
        // image requests, or refuse the load with the budget's numbers,
        // rather than fail at the first decode.
        if slots > 0 && model.supports_batching() {
            let context = model.kv_bytes_per_token() * model.n_ctx() as u64 * contexts;
            for spec in self.evict_for(model.size_bytes() + context, priority)? {
                self.arm_reload_watcher(spec);
            }
        }
        if let Some(llama) = model.as_any().downcast_ref::<LlamaCppModel>() {
            llama.set_prefix_reuse(self.prefix_reuse);
            if let Some(room) = &self.context_room {
                llama.set_context_room(room.clone());
            }
        }
        if self.warm_up {
            let started = Instant::now();
            match model.warm_up() {
                Ok(()) => tracing::info!(name, elapsed_ms = started.elapsed().as_millis() as u64, "model warmed up"),
                // The model works without it: only its first request is slower.
                Err(e) => tracing::warn!(name, error = %e, "warm-up failed; the first request will compile instead"),
            }
        }

        if from_ram_cache
            && let Some(cache) = &self.ram_cache {
                cache.remove(name);
            }

        let n_ctx = model.n_ctx();
        let n_ctx_train = model.n_ctx_train();
        let size_bytes = model.size_bytes();

        // Probe the rendered generation prompt once: a template that forces a
        // think block open (Qwen3-thinking's trailing `<think>`) streams its
        // reasoning with no opening tag, and the OpenAI surface needs to know
        // that up front to route it into `reasoning_content`. Probe failures
        // (e.g. a VLM template that rejects plain-string content) degrade to
        // explicit-tag detection, never to a load error.
        let reasoning_forced_open = model
            .apply_chat_template(&[("user".to_string(), "ping".to_string())], &[], &ToolChoice::None)
            .map(|p| super::reasoning::prompt_opens_reasoning(&p))
            .unwrap_or(false);
        if reasoning_forced_open {
            tracing::info!(name, "chat template force-opens a think block; reasoning splits into reasoning_content");
        }

        // The scheduler runs its context on this model's weights: loading the
        // file again for it held them twice.
        let mut scheduler_thread = None;
        let batch_tx = if slots > 0
            && model.supports_batching()
            && let Some(llama) = model.as_any().downcast_ref::<LlamaCppModel>()
        {
            let (tx, rx) = std::sync::mpsc::channel::<BatchRequest>();
            let max_seq = slots;
            let model_name = name.to_string();

            let sched_backend = crate::backend::llamacpp::shared_backend();
            let sched_model = llama.shared_model();
            let fill_gaps = llama.extra_tokens_are_cheap();

            let thread = std::thread::Builder::new()
                .name(format!("batch-{model_name}"))
                .spawn(move || {
                    if let Err(e) =
                        BatchScheduler::run(&sched_model, sched_backend, n_ctx, max_seq, fill_gaps, rx)
                    {
                        tracing::error!(model = model_name, "batch scheduler exited: {e}");
                    }
                })?;
            let mut threads = self.batch_threads.lock().unwrap();
            // A scheduler whose model was unloaded has ended on its own.
            threads.retain(|t| !t.is_finished());
            scheduler_thread = Some(thread.thread().id());
            threads.push(thread);

            tracing::info!(name, slots = max_seq, "batch scheduler started");
            Some(tx)
        } else {
            None
        };

        let scheduler_slots = if batch_tx.is_some() { slots } else { 0 };
        let gpu_bytes = gpu_ask.as_ref().map_or(0, |ask| {
            // An MLX model's KV cache grows with what it holds, and an
            // automatic context leaves it its trained length: it counts at
            // the context it was counted with.
            let n_ctx = if format == ModelFormat::Mlx { n_ctx.min(ask.n_ctx) } else { n_ctx };
            ask.shape.bytes_with_slots(n_ctx, scheduler_slots, layers)
        });
        if gpu_bytes > 0 {
            tracing::info!(name, n_ctx, gpu_layers = layers, gpu_mib = gpu_bytes >> 20, "model counted against the GPU's memory");
        }
        let loaded = LoadedModel {
            model,
            file_path: path.to_path_buf(),
            n_ctx,
            n_ctx_train,
            size_bytes,
            gpu_bytes,
            gpu_over,
            scheduler_slots,
            contexts: if scheduler_slots > 0 { contexts } else { 1 },
            scheduler_thread,
            last_used: RwLock::new(Instant::now()),
            in_flight: Arc::default(),
            gpu_layers: layers,
            requested_gpu_layers: gpu_layers,
            digest,
            format,
            reasoning_forced_open,
            batch_tx,
            priority,
            idle_reload,
            #[cfg(feature = "vision")]
            mmproj_path,
        };

        self.models.write().unwrap().insert(name.to_string(), loaded);
        self.refresh_context_room();
        self.record_activity();
        Ok(())
    }

    fn record_activity(&self) {
        *self.last_activity.write().unwrap() = Instant::now();
    }

    /// `e`, a failed request on `model`, with what the model needs of the
    /// GPU and what the GPU has when it was loaded past that.
    fn explain_failure(&self, model: &str, e: anyhow::Error) -> anyhow::Error {
        match self.models.read().unwrap().get(model).and_then(|m| m.gpu_over.clone()) {
            Some(over) => anyhow::anyhow!("{e}. {over}"),
            None => e,
        }
    }

    /// Start a request on `model`: see [`InUse`].
    fn begin_use<'a>(&'a self, model: &'a str) -> InUse<'a> {
        let in_flight = self.models.read().unwrap().get(model).map(|m| {
            m.in_flight.fetch_add(1, Ordering::SeqCst);
            *m.last_used.write().unwrap() = Instant::now();
            Arc::clone(&m.in_flight)
        });
        InUse { manager: self, model, in_flight }
    }

    fn cancel_watcher(&self, name: &str) {
        if let Some(handle) = self.watchers.lock().unwrap().remove(name) {
            handle.abort();
        }
    }

    /// No-ops without `into_arc` or a tokio runtime.
    fn arm_reload_watcher(&self, spec: PendingReload) {
        let Some(weak) = self.weak_self.get().cloned() else {
            tracing::debug!(model = %spec.name, "idle-reload disabled: manager not in Arc");
            return;
        };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::debug!(model = %spec.name, "idle-reload disabled: no tokio runtime");
            return;
        };
        let name = spec.name.clone();
        let task = handle.spawn(reload_watcher(weak, spec));
        if let Some(prev) = self.watchers.lock().unwrap().insert(name, task) {
            prev.abort();
        }
    }

    #[tracing::instrument(skip(self))]
    pub fn unload_model(&self, name: &str) -> anyhow::Result<()> {
        self.cancel_watcher(name);
        let removed = self
            .models
            .write()
            .unwrap()
            .remove(name)
            .ok_or_else(|| anyhow::anyhow!("model '{name}' not loaded"))?;
        self.refresh_context_room();
        if let Some(cache) = &self.ram_cache {
            cache.warm(name, &removed.file_path);
        }
        self.free(name, removed);
        tracing::info!(name, "model unloaded");
        Ok(())
    }

    /// Unload a model given both its canonical registry key and the name the
    /// caller typed.
    ///
    /// Explicit loads register under the canonical key, but a model auto-loaded
    /// by an inference request is keyed on whatever name that request used —
    /// so unloading has to try both before reporting "not loaded". The
    /// canonical key wins when both are resident; the error reported is always
    /// the canonical one, since that is the name the user is told about.
    pub fn unload_model_or_alias(&self, key: &str, alias: &str) -> anyhow::Result<()> {
        match self.unload_model(key) {
            Err(e) if key != alias => self.unload_model(alias).map_err(|_| e),
            other => other,
        }
    }

    /// Returns `true` if a model with the given name is currently loaded.
    pub fn is_loaded(&self, name: &str) -> bool {
        self.models.read().unwrap().contains_key(name)
    }

    /// List all loaded models as `(name, memory_bytes, gpu_layers, digest, n_ctx, n_ctx_train)` tuples.
    pub fn loaded_models(&self) -> Vec<(String, u64, u32, String, u32, u32)> {
        self.models
            .read()
            .unwrap()
            .iter()
            .map(|(name, m)| {
                (
                    name.clone(),
                    loaded_model_memory_bytes(m),
                    m.gpu_layers,
                    m.digest.clone(),
                    m.n_ctx,
                    m.n_ctx_train,
                )
            })
            .collect()
    }

    /// Enable the RAM cache for recently-evicted models.
    pub fn enable_ram_cache(&mut self, max_bytes: u64) {
        self.ram_cache = Some(RamCache::new(max_bytes));
    }

    /// Returns a reference to the RAM cache, if enabled.
    pub fn ram_cache(&self) -> Option<&RamCache> {
        self.ram_cache.as_ref()
    }

    /// Enable the disk-backed KV cache with the given max size in bytes.
    /// The in-memory RAM tier is independent — callers must enable it
    /// explicitly via [`Self::enable_kv_ram_cache`] so `--no-kv-ram-cache`
    /// can fully disable it.
    pub fn enable_kv_cache(&mut self, max_bytes: u64) {
        self.kv_cache = Some(Arc::new(KvCache::new(max_bytes)));
        self.wire_kv_spill();
    }

    /// Enable the in-memory KV state cache with the given max size in bytes.
    pub fn enable_kv_ram_cache(&mut self, max_bytes: u64) {
        self.kv_ram_cache = Some(KvRamCache::new(max_bytes));
        self.wire_kv_spill();
    }

    /// With both KV tiers on, let the in-memory one hand the conversations it
    /// pushes out to the disk one, so a chat that comes back after many others
    /// still starts from its saved state.
    fn wire_kv_spill(&mut self) {
        if let (Some(disk), Some(ram)) = (&self.kv_cache, &mut self.kv_ram_cache) {
            ram.set_spill(spill_into(disk));
        }
    }

    /// Disable the in-memory KV state cache.
    pub fn disable_kv_ram_cache(&mut self) {
        self.kv_ram_cache = None;
    }

    /// Returns a reference to the KV RAM cache, if enabled.
    pub fn kv_ram_cache(&self) -> Option<&KvRamCache> {
        self.kv_ram_cache.as_ref()
    }

    /// Enable the KV cache with a custom directory.
    pub fn enable_kv_cache_with_dir(&mut self, dir: std::path::PathBuf, max_bytes: u64) {
        self.kv_cache = Some(Arc::new(KvCache::with_dir(dir, max_bytes)));
        self.wire_kv_spill();
    }

    /// Returns a reference to the KV cache, if enabled.
    pub fn kv_cache(&self) -> Option<&KvCache> {
        self.kv_cache.as_deref()
    }

    /// Returns a reference to the engine's metrics counters.
    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    /// Run inference on a loaded model, streaming tokens through `on_token`.
    ///
    /// When the model has a batch scheduler running, the request is submitted
    /// to the shared decode loop. Otherwise falls back to a per-request context
    /// (using the disk-backed KV cache if enabled for GGUF models).
    ///
    /// Pass `encryption_key` to encrypt cached KV state at rest (non-batched GGUF path only).
    #[tracing::instrument(
        skip(self, prompt, params, on_token, encryption_key),
        fields(model = model_name)
    )]
    pub fn generate(
        &self,
        model_name: &str,
        prompt: &str,
        params: &GenerateParams,
        encryption_key: Option<&[u8; 32]>,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let _active = ActiveGuard::new(&self.active_requests);
        let _in_use = self.begin_use(model_name);
        let batch_tx = self
            .models
            .read()
            .unwrap()
            .get(model_name)
            .and_then(|m| m.batch_tx.clone());
        *self.last_activity.write().unwrap() = Instant::now();

        let start = Instant::now();
        let result = if let Some(tx) = batch_tx {
            Self::generate_via_batch(tx, prompt, params, &mut on_token)
        } else {
            self.generate_direct(model_name, prompt, params, encryption_key, &mut on_token)
        }
        .map_err(|e| self.explain_failure(model_name, e));

        let elapsed_us = start.elapsed().as_micros() as u64;
        match &result {
            Ok(stats) => {
                tracing::info!(
                    prompt_tokens = stats.prompt_tokens,
                    cached_tokens = stats.cached_tokens,
                    completion_tokens = stats.completion_tokens,
                    elapsed_ms = elapsed_us / 1000,
                    "generation complete"
                );
                if params.prefill_only {
                    self.metrics
                        .record_prefill(stats.prompt_tokens as u64, elapsed_us, stats.cache_hit);
                } else {
                    self.metrics.record_generate(
                        stats.prompt_tokens as u64,
                        stats.completion_tokens as u64,
                        elapsed_us,
                        stats.cache_hit,
                    );
                }
            }
            Err(e) => {
                tracing::error!(error = %e, elapsed_ms = elapsed_us / 1000, "generation failed");
                self.metrics.record_error();
            }
        }
        result
    }

    /// Submit a request to the model's batch scheduler and bridge events to the callback.
    fn generate_via_batch(
        tx: std::sync::mpsc::Sender<BatchRequest>,
        prompt: &str,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let (resp_tx, mut resp_rx) = tokio::sync::mpsc::channel::<BatchEvent>(32);

        let req = BatchRequest {
            prompt: prompt.to_string(),
            // All of them: the tool-call grammar too.
            params: params.clone(),
            response_tx: resp_tx,
        };

        tx.send(req)
            .map_err(|_| anyhow::anyhow!("batch scheduler is not running"))?;

        loop {
            match resp_rx.blocking_recv() {
                Some(BatchEvent::Token(piece)) => {
                    if !on_token(&piece) {
                        break;
                    }
                }
                Some(BatchEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                }) => {
                    return Ok(GenerateResult {
                        prompt_tokens,
                        completion_tokens,
                        cache_hit: false,
                        cached_tokens: 0,
                    });
                }
                Some(BatchEvent::Error(msg)) => {
                    anyhow::bail!(msg);
                }
                None => {
                    anyhow::bail!("batch scheduler dropped the response channel");
                }
            }
        }

        Ok(GenerateResult {
            prompt_tokens: 0,
            completion_tokens: 0,
            cache_hit: false,
            cached_tokens: 0,
        })
    }

    /// Per-request context path. Uses KV cache for GGUF models when available,
    /// otherwise delegates to the backend trait.
    fn generate_direct(
        &self,
        model_name: &str,
        prompt: &str,
        params: &GenerateParams,
        encryption_key: Option<&[u8; 32]>,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let models = self.models.read().unwrap();
        let loaded = models
            .get(model_name)
            .ok_or_else(|| anyhow::anyhow!("model '{}' not loaded", model_name))?;

        if let Some(llama) = loaded.model.as_any().downcast_ref::<LlamaCppModel>() {
            return self.generate_gguf(llama, loaded, model_name, prompt, params, encryption_key, on_token);
        }
        loaded.model.generate(prompt, params, on_token)
    }

    /// A GGUF request: with prefix reuse on, in the model's live context, or
    /// beside it when it's busy, starting from the longest prefix the context
    /// or the KV caches hold; with it off, in a fresh context, using the
    /// exact-match caches when either tier is on.
    #[allow(clippy::too_many_arguments)]
    fn generate_gguf(
        &self,
        llama: &LlamaCppModel,
        loaded: &LoadedModel,
        model_name: &str,
        prompt: &str,
        params: &GenerateParams,
        encryption_key: Option<&[u8; 32]>,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let caches = (self.kv_cache.is_some() || self.kv_ram_cache.is_some()).then(|| ExactCaches {
            disk: self.kv_cache.as_deref(),
            ram: self.kv_ram_cache.as_ref(),
            model_name,
            model_digest: &loaded.digest,
            encryption_key,
        });
        if let Some(result) =
            llama.try_generate_live(prompt, params, encryption_key, caches.as_ref(), &mut *on_token)
        {
            return result;
        }
        let Some(caches) = caches else {
            return llama.generate_fresh(prompt, params, on_token);
        };
        let _turn = llama.fresh_turn();
        // n_batch == n_ctx so prefill batches always fit. Default n_batch=512
        // hits GGML_ASSERT and crashes on prompts longer than 512 tokens.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(loaded.n_ctx))
            .with_n_batch(loaded.n_ctx);
        let mut ctx = llama
            .llama_model()
            .new_context(llama.llama_backend(), ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create context: {e}"))?;
        generate_streaming_exact(llama.llama_model(), &mut ctx, prompt, params, &caches, on_token)
    }

    /// Apply the model's chat template and generate in one step.
    ///
    /// Backends that support fused template + generation (e.g. MLX) use a
    /// single FFI call, eliminating the decode → encode round-trip. All other
    /// backends fall back to `apply_chat_template` + `generate`.
    #[tracing::instrument(
        skip(self, messages, params, on_token, encryption_key),
        fields(model = model_name)
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat(
        &self,
        model_name: &str,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
        params: &GenerateParams,
        encryption_key: Option<&[u8; 32]>,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let _active = ActiveGuard::new(&self.active_requests);
        let _in_use = self.begin_use(model_name);
        let batch_tx = self
            .models
            .read()
            .unwrap()
            .get(model_name)
            .and_then(|m| m.batch_tx.clone());
        *self.last_activity.write().unwrap() = Instant::now();

        // Under the `grammar` feature, attach a lazy GBNF grammar that forces a
        // valid tool call when tool_choice requires one (no-op otherwise). Done
        // here so every llama.cpp path (batch, KV cache, direct) inherits it.
        #[cfg(feature = "grammar")]
        let grammared = params.clone().with_tool_grammar(tools, tool_choice);
        #[cfg(feature = "grammar")]
        let params = &grammared;

        let start = Instant::now();
        let result = if let Some(tx) = batch_tx {
            // Batch scheduler path is llama.cpp-only and requires a prompt string.
            let prompt = self.apply_chat_template(model_name, messages, tools, tool_choice)?;
            Self::generate_via_batch(tx, &prompt, params, &mut on_token)
        } else {
            self.generate_chat_direct(
                model_name, messages, tools, tool_choice, params, encryption_key, &mut on_token,
            )
        }
        .map_err(|e| self.explain_failure(model_name, e));

        let elapsed_us = start.elapsed().as_micros() as u64;
        match &result {
            Ok(stats) => {
                tracing::info!(
                    prompt_tokens = stats.prompt_tokens,
                    cached_tokens = stats.cached_tokens,
                    completion_tokens = stats.completion_tokens,
                    elapsed_ms = elapsed_us / 1000,
                    "generation complete"
                );
                if params.prefill_only {
                    self.metrics
                        .record_prefill(stats.prompt_tokens as u64, elapsed_us, stats.cache_hit);
                } else {
                    self.metrics.record_generate(
                        stats.prompt_tokens as u64,
                        stats.completion_tokens as u64,
                        elapsed_us,
                        stats.cache_hit,
                    );
                }
            }
            Err(e) => {
                tracing::error!(error = %e, elapsed_ms = elapsed_us / 1000, "generation failed");
                self.metrics.record_error();
            }
        }
        result
    }

    /// Per-request context path for `generate_chat`.
    #[allow(clippy::too_many_arguments)]
    fn generate_chat_direct(
        &self,
        model_name: &str,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
        params: &GenerateParams,
        encryption_key: Option<&[u8; 32]>,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let models = self.models.read().unwrap();
        let loaded = models
            .get(model_name)
            .ok_or_else(|| anyhow::anyhow!("model '{}' not loaded", model_name))?;

        // GGUF models take the prompt as a string.
        if let Some(llama) = loaded.model.as_any().downcast_ref::<LlamaCppModel>() {
            let prompt = loaded.model.apply_chat_template(messages, tools, tool_choice)?;
            return self.generate_gguf(llama, loaded, model_name, &prompt, params, encryption_key, on_token);
        }

        // All other backends (MLX): fused template + generation.
        loaded.model.generate_chat(messages, tools, tool_choice, params, on_token)
    }

    /// Run multimodal inference (text + images) on a loaded model.
    ///
    /// Bypasses the batch scheduler and KV cache — uses a direct per-request
    /// context only.  Returns an error if the model was not loaded with a
    /// multimodal projector.
    #[cfg(feature = "vision")]
    #[tracing::instrument(
        skip(self, messages, params, on_token),
        fields(model = model_name)
    )]
    pub fn generate_chat_multimodal(
        &self,
        model_name: &str,
        messages: &[crate::engine::multimodal::MultimodalMessage],
        params: &GenerateParams,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        let _active = ActiveGuard::new(&self.active_requests);
        let _in_use = self.begin_use(model_name);
        *self.last_activity.write().unwrap() = Instant::now();

        let start = Instant::now();
        let result = {
            let models = self.models.read().unwrap();
            let loaded = models
                .get(model_name)
                .ok_or_else(|| anyhow::anyhow!("model '{}' not loaded", model_name))?;

            if !loaded.model.supports_vision() {
                anyhow::bail!("model '{}' does not support vision (no mmproj loaded)", model_name);
            }

            loaded.model.generate_multimodal(messages, params, &mut on_token)
        }
        .map_err(|e| self.explain_failure(model_name, e));

        let elapsed_us = start.elapsed().as_micros() as u64;
        match &result {
            Ok(stats) => {
                tracing::info!(
                    prompt_tokens = stats.prompt_tokens,
                    completion_tokens = stats.completion_tokens,
                    elapsed_ms = elapsed_us / 1000,
                    "multimodal generation complete"
                );
                self.metrics.record_generate(
                    stats.prompt_tokens as u64,
                    stats.completion_tokens as u64,
                    elapsed_us,
                    false,
                );
            }
            Err(e) => {
                tracing::error!(error = %e, elapsed_ms = elapsed_us / 1000, "multimodal generation failed");
                self.metrics.record_error();
            }
        }
        result
    }

    /// Apply the model's built-in chat template to a list of `(role, content)` messages.
    /// Falls back to ChatML if the model has no embedded template.
    ///
    /// Returns the formatted prompt string ready for generation.
    pub fn apply_chat_template(
        &self,
        model_name: &str,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
    ) -> anyhow::Result<String> {
        let models = self.models.read().unwrap();
        let loaded = models
            .get(model_name)
            .ok_or_else(|| anyhow::anyhow!("model '{}' not loaded", model_name))?;
        *loaded.last_used.write().unwrap() = Instant::now();
        loaded.model.apply_chat_template(messages, tools, tool_choice)
    }

    /// True when `model_name`'s chat template force-opens a think block at the
    /// end of the generation prompt (see [`LoadedModel::reasoning_forced_open`]).
    /// `false` for unknown or unloaded models.
    pub fn reasoning_forced_open(&self, model_name: &str) -> bool {
        self.models
            .read()
            .unwrap()
            .get(model_name)
            .is_some_and(|m| m.reasoning_forced_open)
    }

    /// Compute an embedding vector for a text string.
    #[tracing::instrument(skip(self, text), fields(model = model_name))]
    pub fn embed(
        &self,
        model_name: &str,
        text: &str,
    ) -> anyhow::Result<crate::backend::EmbedResult> {
        let _active = ActiveGuard::new(&self.active_requests);
        let _in_use = self.begin_use(model_name);
        let models = self.models.read().unwrap();
        let loaded = models
            .get(model_name)
            .ok_or_else(|| anyhow::anyhow!("model '{}' not loaded", model_name))?;
        self.record_activity();

        let start = Instant::now();
        let result = loaded.model.embed(text);
        let elapsed_us = start.elapsed().as_micros() as u64;

        match &result {
            Ok(r) => {
                tracing::info!(
                    prompt_tokens = r.prompt_tokens,
                    embedding_dim = r.embedding.len(),
                    elapsed_ms = elapsed_us / 1000,
                    "embedding complete"
                );
                self.metrics.record_embed(r.prompt_tokens as u64, elapsed_us);
            }
            Err(e) => {
                tracing::error!(error = %e, elapsed_ms = elapsed_us / 1000, "embedding failed");
                self.metrics.record_embed_error();
            }
        }
        result
    }
}

/// Lowest priority first, oldest `last_used` as tiebreak.
fn pick_evict_victim<'a, I>(candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = (&'a str, EvictionPriority, Instant)>,
{
    candidates
        .into_iter()
        .min_by_key(|(_, p, t)| (p.evict_order(), *t))
        .map(|(name, _, _)| name)
}

/// The error for a load of `priority` that needs `needed` bytes of a RAM
/// `budget` when the models it may not evict leave it too little, or `None`
/// when they leave enough.
fn no_room_beside_kept(
    models: &HashMap<String, LoadedModel>,
    needed: u64,
    priority: EvictionPriority,
    budget: u64,
) -> Option<anyhow::Error> {
    const GB: f64 = 1_073_741_824.0;
    let mut kept: Vec<&str> = models
        .iter()
        .filter(|(_, m)| !priority.may_evict(m.priority))
        .map(|(name, _)| name.as_str())
        .collect();
    let kept_bytes: u64 = kept.iter().map(|name| loaded_model_memory_bytes(&models[*name])).sum();
    if kept_bytes + needed <= budget {
        return None;
    }
    if kept.is_empty() {
        return Some(anyhow::anyhow!("model needs {:.1} GB but budget is {:.1} GB", needed as f64 / GB, budget as f64 / GB));
    }
    kept.sort_unstable();
    Some(anyhow::anyhow!(
        "model needs {:.1} GB, more than the {:.1} GB the {:.1} GB budget has left next to models of higher priority, which a load doesn't evict ({})",
        needed as f64 / GB,
        budget.saturating_sub(kept_bytes) as f64 / GB,
        budget as f64 / GB,
        kept.join(", "),
    ))
}

/// The layers `ask` loads with when `room` bytes of the GPU are for it, and
/// the note a failed load or request adds to its error: `layers` when they
/// fit. When they don't, the most that fit; or `layers` all the same, with a
/// warning, when they were set by hand or the GPU's memory `spills` (what
/// happens to the rest). A model that can't run part of its layers on the
/// CPU and can't spill fails. `has` says what the room is, for the messages.
fn fit_on_gpu(
    name: &str,
    ask: &GpuAsk,
    layers: u32,
    room: u64,
    has: &str,
    spills: Option<&str>,
) -> anyhow::Result<(u32, Option<String>)> {
    let needed = ask.bytes(layers);
    if needed <= room {
        return Ok((layers, None));
    }
    let context = if ask.slots > 1 {
        format!("{} batch slots of {} tokens", ask.slots, ask.n_ctx)
    } else {
        format!("a {}-token context", ask.n_ctx)
    };
    let needs = format!("{name} needs about {} of GPU memory with {context}, more than {has}", gigabytes(needed));
    let over = || {
        let advice = "Put fewer of its layers on the GPU (--gpu-layers) or give it a smaller context (--ctx-size).";
        Some(format!("{needs}. {advice}"))
    };
    if ask.set {
        tracing::warn!("{needs}. Loading it with the layers set for it (--gpu-layers {layers}) all the same: it may run slowly, or fail to load.");
        return Ok((layers, over()));
    }
    if let Some(spill) = spills {
        tracing::warn!("{needs}. Loading all of it anyway: {spill}. A smaller context (--ctx-size) needs less of it.");
        return Ok((layers, over()));
    }
    if ask.whole {
        anyhow::bail!("{needs}. An MLX model runs all of its layers on the GPU, so it can't load there.");
    }
    let fit = ask.shape.layers_that_fit(room, ask.n_ctx, layers, ask.slots);
    tracing::warn!(
        "{needs}: {fit} of its {} layers go on the GPU, and the rest run on the CPU, slower. A smaller context (--ctx-size) keeps more of them on the GPU.",
        ask.shape.n_layer,
    );
    Ok((fit, None))
}

/// Which models leave the GPU, in eviction order, for `needed` more bytes to
/// fit in `room` next to the rest, for a load of `priority`: none of a higher
/// one. Each resident is (name, bytes on the GPU, priority, last used).
fn gpu_evictions<'a>(
    room: u64,
    needed: u64,
    priority: EvictionPriority,
    residents: impl IntoIterator<Item = (&'a str, u64, EvictionPriority, Instant)>,
) -> Vec<&'a str> {
    let mut left: Vec<_> = residents.into_iter().collect();
    let mut used: u64 = left.iter().map(|r| r.1).sum();
    let mut out = Vec::new();
    while used.saturating_add(needed) > room {
        let Some(victim) = pick_evict_victim(left.iter().filter(|r| priority.may_evict(r.2)).map(|r| (r.0, r.2, r.3))) else {
            break;
        };
        let i = left.iter().position(|r| r.0 == victim).expect("the victim is a resident");
        used -= left.swap_remove(i).1;
        out.push(victim);
    }
    out
}

/// Sleep idle_reload, recheck idle + active_requests + headroom, reload if safe.
async fn reload_watcher(weak: Weak<ModelManager>, spec: PendingReload) {
    loop {
        tokio::time::sleep(spec.idle_reload).await;
        let Some(mgr) = weak.upgrade() else { return };
        if mgr.is_loaded(&spec.name) {
            return;
        }
        let idle_for = mgr.last_activity.read().unwrap().elapsed();
        if idle_for < spec.idle_reload {
            continue;
        }
        if mgr.active_requests.load(Ordering::SeqCst) > 0 {
            continue;
        }
        let budget = mgr.effective_budget();
        if budget != 0 {
            let needed = match std::fs::metadata(&spec.path) {
                Ok(m) => m.len(),
                Err(e) => {
                    tracing::warn!(model = %spec.name, error = %e, "idle-reload abort: stat failed");
                    return;
                }
            };
            let used = mgr.total_loaded_bytes();
            let margin = budget / 10;
            if used.saturating_add(needed).saturating_add(margin) > budget {
                tracing::debug!(model = %spec.name, "idle-reload skipped: insufficient headroom");
                return;
            }
        }
        let opts = LoadOptions {
            gpu_layers: spec.gpu_layers,
            digest: spec.digest.clone(),
            priority: spec.priority,
            idle_reload: Some(spec.idle_reload),
            #[cfg(feature = "vision")]
            mmproj_path: spec.mmproj_path.clone(),
        };
        let mgr_blocking = mgr.clone();
        let path = spec.path.clone();
        let name = spec.name.clone();
        let res = tokio::task::spawn_blocking(move || {
            mgr_blocking.load_model_with_options(&name, &path, opts)
        })
        .await;
        match res {
            Ok(Ok(())) => tracing::info!(model = %spec.name, "idle-reloaded"),
            Ok(Err(e)) => tracing::warn!(model = %spec.name, error = %e, "idle-reload failed"),
            Err(e) => tracing::warn!(model = %spec.name, error = %e, "idle-reload task panicked"),
        }
        return;
    }
}

/// Ensure mlx.metallib is available next to the binary where MLX's
/// `load_colocated_library("mlx")` expects it.
///
/// If a sidecar file already exists and matches the embedded size, keep it.
/// Otherwise extract the embedded copy directly next to the binary.
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
fn ensure_mlx_metallib() -> bool {
    let exe_dir = match std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
    {
        Some(d) => d,
        None => return false,
    };

    let metallib = crate::backend::mlx_swift::metallib();
    let sidecar = exe_dir.join("mlx.metallib");
    if sidecar.exists() {
        let up_to_date = sidecar
            .metadata()
            .map(|m| m.len() == metallib.len() as u64)
            .unwrap_or(false);
        if up_to_date {
            return true;
        }
    }
    if exe_dir.join("Resources/mlx.metallib").exists() {
        return true;
    }

    // Extract embedded copy next to binary.
    match std::fs::write(&sidecar, metallib) {
        Ok(_) => {
            tracing::info!("extracted mlx.metallib → {}", sidecar.display());
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, "cannot write mlx.metallib next to binary");
            false
        }
    }
}

impl Drop for ModelManager {
    /// Free every model before returning, the batch schedulers' contexts
    /// included. A scheduler runs on its own thread until its model's request
    /// channel closes, so without the join a server stopping on a signal
    /// exited with that context still alive, and ggml-metal's teardown
    /// aborted the process.
    fn drop(&mut self) {
        let models = self.models.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
        models.clear();
        let threads = self.batch_threads.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
        for thread in threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::streaming::GenerateResult;

    struct FakeBackend;

    impl InferenceBackend for FakeBackend {
        fn load_model(
            &self,
            _path: &Path,
            _params: BackendLoadParams,
        ) -> anyhow::Result<Box<dyn BackendModel>> {
            Ok(Box::new(FakeModel))
        }
        fn name(&self) -> &str { "llamacpp" }
    }

    struct FakeModel;

    impl BackendModel for FakeModel {
        fn generate(
            &self,
            _prompt: &str,
            _params: &GenerateParams,
            _on_token: &mut dyn FnMut(&str) -> bool,
        ) -> anyhow::Result<GenerateResult> {
            Ok(GenerateResult::default())
        }
        fn apply_chat_template(
            &self,
            _messages: &[(String, String)],
            _tools: &[ToolSpec],
            _tool_choice: &ToolChoice,
        ) -> anyhow::Result<String> {
            Ok(String::new())
        }
        fn n_ctx(&self) -> u32 { 2048 }
        fn n_ctx_train(&self) -> u32 { 4096 }
        fn size_bytes(&self) -> u64 { 100 }
        fn kv_bytes_per_token(&self) -> u64 { 1 }
        fn as_any(&self) -> &dyn std::any::Any { self }
    }

    fn test_manager(budget: u64) -> ModelManager {
        ModelManager::with_backends(vec![Box::new(FakeBackend)], budget)
    }

    fn t(secs: u64) -> Instant {
        let base = Instant::now();
        base.checked_sub(Duration::from_secs(1_000)).unwrap_or(base)
            + Duration::from_secs(secs)
    }

    #[test]
    fn priority_evicts_low_first_even_when_recent() {
        let cands = vec![
            ("low_recent", EvictionPriority::Low, t(999)),
            ("normal_old", EvictionPriority::Normal, t(900)),
        ];
        assert_eq!(pick_evict_victim(cands), Some("low_recent"));
    }

    #[test]
    fn priority_lru_tiebreak_within_tier() {
        let cands = vec![
            ("a", EvictionPriority::Normal, t(950)),
            ("b", EvictionPriority::Normal, t(900)),
        ];
        assert_eq!(pick_evict_victim(cands), Some("b"));
    }

    #[test]
    fn high_priority_evicted_last() {
        let cands = vec![
            ("high_old", EvictionPriority::High, t(900)),
            ("normal_recent", EvictionPriority::Normal, t(999)),
        ];
        assert_eq!(pick_evict_victim(cands), Some("normal_recent"));
    }

    #[test]
    fn evict_order_total_ordering() {
        assert!(EvictionPriority::Low.evict_order() < EvictionPriority::Normal.evict_order());
        assert!(EvictionPriority::Normal.evict_order() < EvictionPriority::High.evict_order());
    }

    #[test]
    fn empty_candidates_returns_none() {
        let empty: Vec<(&str, EvictionPriority, Instant)> = vec![];
        assert_eq!(pick_evict_victim(empty), None);
    }

    fn fake_model_file(dir: &Path, name: &str, size: u64) -> PathBuf {
        let p = dir.join(name);
        let f = std::fs::File::create(&p).unwrap();
        f.set_len(size).unwrap();
        p
    }

    /// Backend whose model renders a fixed chat-template string, for probing.
    struct TemplateBackend(&'static str);

    impl InferenceBackend for TemplateBackend {
        fn load_model(
            &self,
            _path: &Path,
            _params: BackendLoadParams,
        ) -> anyhow::Result<Box<dyn BackendModel>> {
            Ok(Box::new(TemplateModel(self.0)))
        }
        fn name(&self) -> &str { "llamacpp" }
    }

    struct TemplateModel(&'static str);

    impl BackendModel for TemplateModel {
        fn generate(
            &self,
            _prompt: &str,
            _params: &GenerateParams,
            _on_token: &mut dyn FnMut(&str) -> bool,
        ) -> anyhow::Result<GenerateResult> {
            Ok(GenerateResult::default())
        }
        fn apply_chat_template(
            &self,
            _messages: &[(String, String)],
            _tools: &[ToolSpec],
            _tool_choice: &ToolChoice,
        ) -> anyhow::Result<String> {
            Ok(self.0.to_string())
        }
        fn n_ctx(&self) -> u32 { 2048 }
        fn size_bytes(&self) -> u64 { 100 }
        fn kv_bytes_per_token(&self) -> u64 { 1 }
        fn as_any(&self) -> &dyn std::any::Any { self }
    }

    #[test]
    fn missing_mlx_backend_error_names_the_remedy() {
        let mgr = ModelManager::with_backends(vec![], 4300);
        let dir = tempfile::tempdir().unwrap(); // a directory infers MLX format
        let err = mgr.load_model("m", dir.path(), None).unwrap_err().to_string();
        assert!(err.contains("no backend available for mlx format"), "{err}");
        #[cfg(not(feature = "mlx"))]
        assert!(err.contains("--features mlx"), "{err}");
        #[cfg(feature = "mlx")]
        assert!(err.contains("Apple Silicon"), "{err}");
    }

    /// Loads a [`FakeModel`] that takes batch slots.
    struct BatchingBackend;

    impl InferenceBackend for BatchingBackend {
        fn load_model(&self, _path: &Path, _params: BackendLoadParams) -> anyhow::Result<Box<dyn BackendModel>> {
            Ok(Box::new(Batching(FakeModel)))
        }
        fn name(&self) -> &str { "llamacpp" }
    }

    struct Batching(FakeModel);

    impl BackendModel for Batching {
        fn generate(
            &self,
            prompt: &str,
            params: &GenerateParams,
            on_token: &mut dyn FnMut(&str) -> bool,
        ) -> anyhow::Result<GenerateResult> {
            self.0.generate(prompt, params, on_token)
        }
        fn apply_chat_template(
            &self,
            messages: &[(String, String)],
            tools: &[ToolSpec],
            tool_choice: &ToolChoice,
        ) -> anyhow::Result<String> {
            self.0.apply_chat_template(messages, tools, tool_choice)
        }
        fn n_ctx(&self) -> u32 { self.0.n_ctx() }
        fn n_ctx_train(&self) -> u32 { self.0.n_ctx_train() }
        fn size_bytes(&self) -> u64 { self.0.size_bytes() }
        fn kv_bytes_per_token(&self) -> u64 { self.0.kv_bytes_per_token() }
        fn supports_batching(&self) -> bool { true }
        fn as_any(&self) -> &dyn std::any::Any { self }
    }

    #[test]
    fn a_batch_context_past_the_budget_refuses_the_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, [0u8; 100]).unwrap();
        let mut mgr = ModelManager::with_backends(vec![Box::new(BatchingBackend)], 5_000);
        mgr.set_batch_slots(4);
        // The weights fit, but not with 4 slots of 2,048 tokens at a byte
        // each: 8,292 bytes.
        let err = mgr.load_model("m", &path, None).unwrap_err().to_string();
        assert!(err.contains("budget is"), "{err}");
        assert!(!mgr.is_loaded("m"));
    }

    #[test]
    fn batch_slots_add_no_second_copy_of_the_weights_to_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, [0u8; 100]).unwrap();
        // 100 bytes of weights and 2 slots of 2,048: 4,196 bytes.
        let mut mgr = ModelManager::with_backends(vec![Box::new(BatchingBackend)], 4_200);
        mgr.set_batch_slots(2);
        mgr.load_model("m", &path, None).unwrap();
        assert!(mgr.is_loaded("m"));
    }

    #[test]
    #[cfg(feature = "vision")]
    fn a_load_makes_room_for_the_context_of_image_requests() {
        let dir = tempfile::tempdir().unwrap();
        let (path, mmproj) = (dir.path().join("m.gguf"), dir.path().join("mmproj.gguf"));
        std::fs::write(&path, [0u8; 100]).unwrap();
        std::fs::write(&mmproj, [0u8; 10]).unwrap();
        // 100 bytes of weights and 2 slots of 2,048 tokens fit, and the
        // context images need doesn't.
        let mut mgr = ModelManager::with_backends(vec![Box::new(BatchingBackend)], 5_000);
        mgr.set_batch_slots(2);
        mgr.load_model("text", &path, None).unwrap();
        mgr.unload_model("text").unwrap();
        let opts = LoadOptions { mmproj_path: Some(mmproj), ..Default::default() };
        let err = mgr.load_model_with_options("images", &path, opts.clone()).unwrap_err().to_string();
        assert!(err.contains("budget is"), "{err}");
        // Without slots its image requests share its one context.
        mgr.set_batch_slots(0);
        mgr.load_model_with_options("images", &path, opts).unwrap();
    }

    /// A manager whose budget was the 1,000 bytes free at its start, reads
    /// `free` when it measures again, and started `ago`.
    fn manager_with_default_budget(free: &Arc<AtomicU64>, ago: Duration) -> ModelManager {
        let free = free.clone();
        let mut mgr = ModelManager::with_backends(vec![Box::new(BatchingBackend)], 1_000);
        mgr.free_memory = Some(Box::new(move || free.load(Ordering::SeqCst)));
        mgr.started = Instant::now().checked_sub(ago).unwrap();
        mgr
    }

    fn model_file(dir: &tempfile::TempDir, bytes: usize) -> PathBuf {
        let path = dir.path().join(format!("{bytes}.gguf"));
        std::fs::write(&path, vec![0u8; bytes]).unwrap();
        path
    }

    #[test]
    fn a_load_past_the_default_budget_fits_what_is_free_by_now() {
        let dir = tempfile::tempdir().unwrap();
        let free = Arc::new(AtomicU64::new(50_000));
        let mgr = manager_with_default_budget(&free, SETTLE);
        mgr.load_model("m", &model_file(&dir, 20_000), None).unwrap();
        // It keeps the larger budget, as does the room for more contexts.
        assert_eq!(mgr.effective_budget(), 50_000);
        let spare = 50_000 - mgr.total_loaded_bytes();
        let room = mgr.context_room.as_ref().unwrap();
        assert!(room.lock().take(spare) && !room.lock().take(1));
    }

    #[test]
    fn batch_slots_past_the_default_budget_fit_what_is_free_by_now() {
        let dir = tempfile::tempdir().unwrap();
        let free = Arc::new(AtomicU64::new(50_000));
        let mut mgr = manager_with_default_budget(&free, SETTLE);
        mgr.set_batch_slots(2);
        // The file fits the 1,000 bytes, and its slots don't.
        mgr.load_model("m", &model_file(&dir, 100), None).unwrap();
        assert_eq!(mgr.effective_budget(), 50_000);
    }

    #[test]
    fn a_load_that_still_does_not_fit_is_refused_and_leaves_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let free = Arc::new(AtomicU64::new(10_000));
        let mgr = manager_with_default_budget(&free, SETTLE);
        let started = Instant::now();
        let err = mgr.load_model("m", &model_file(&dir, 20_000), None).unwrap_err().to_string();
        assert!(err.contains("budget is"), "{err}");
        assert_eq!(mgr.effective_budget(), 1_000);
        // Long after the start there is nothing to wait for.
        assert!(started.elapsed() < Duration::from_millis(500), "it took {:?}", started.elapsed());
    }

    #[test]
    fn a_load_just_after_the_start_waits_for_memory_to_come_free() {
        let dir = tempfile::tempdir().unwrap();
        let free = Arc::new(AtomicU64::new(1_000));
        let mgr = manager_with_default_budget(&free, Duration::ZERO);
        let path = model_file(&dir, 20_000);
        // The server that ran before gives its memory back a moment later.
        let other = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(250));
            free.store(50_000, Ordering::SeqCst);
        });
        mgr.load_model("m", &path, None).unwrap();
        other.join().unwrap();
        assert_eq!(mgr.effective_budget(), 50_000);
    }

    #[test]
    fn a_budget_that_was_set_stays_as_set() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = ModelManager::with_backends(vec![Box::new(FakeBackend)], 1_000);
        assert!(mgr.load_model("m", &model_file(&dir, 20_000), None).is_err());
        assert_eq!(mgr.effective_budget(), 1_000);
    }

    #[test]
    fn an_unload_waits_for_the_models_own_scheduler() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, [0u8; 100]).unwrap();
        let mgr = ModelManager::with_backends(vec![Box::new(BatchingBackend)], 0);
        mgr.load_model("m", &path, None).unwrap();
        // Ends 100 ms after its request channel closes, as a scheduler with
        // a reply to finish does.
        let scheduler = |rx: std::sync::mpsc::Receiver<BatchRequest>, ended: Arc<AtomicUsize>| {
            std::thread::Builder::new()
                .name("batch-m".into())
                .spawn(move || {
                    while rx.recv().is_ok() {}
                    std::thread::sleep(Duration::from_millis(100));
                    ended.store(1, Ordering::SeqCst);
                })
                .unwrap()
        };
        // Another load of "m" started one under the same name, still running.
        let (other_tx, other_rx) = std::sync::mpsc::channel();
        let (tx, rx) = std::sync::mpsc::channel();
        let ended = Arc::new(AtomicUsize::new(0));
        let (other, own) = (scheduler(other_rx, Arc::default()), scheduler(rx, ended.clone()));
        {
            let mut models = mgr.models.write().unwrap();
            let m = models.get_mut("m").unwrap();
            m.batch_tx = Some(tx);
            m.scheduler_thread = Some(own.thread().id());
        }
        mgr.batch_threads.lock().unwrap().extend([other, own]);

        let started = Instant::now();
        mgr.unload_model("m").unwrap();
        assert_eq!(ended.load(Ordering::SeqCst), 1, "the unload returned before its scheduler ended");
        assert!(started.elapsed() < Duration::from_secs(5), "it waited for the other scheduler");
        // The manager joins what is left as it drops.
        drop(other_tx);
    }

    /// Counts the warm-ups it's asked for.
    struct WarmCountBackend(Arc<AtomicUsize>);

    impl InferenceBackend for WarmCountBackend {
        fn load_model(
            &self,
            _path: &Path,
            _params: BackendLoadParams,
        ) -> anyhow::Result<Box<dyn BackendModel>> {
            Ok(Box::new(WarmCountModel(self.0.clone())))
        }
        fn name(&self) -> &str { "llamacpp" }
    }

    struct WarmCountModel(Arc<AtomicUsize>);

    impl BackendModel for WarmCountModel {
        fn generate(
            &self,
            _prompt: &str,
            _params: &GenerateParams,
            _on_token: &mut dyn FnMut(&str) -> bool,
        ) -> anyhow::Result<GenerateResult> {
            Ok(GenerateResult::default())
        }
        fn apply_chat_template(
            &self,
            _messages: &[(String, String)],
            _tools: &[ToolSpec],
            _tool_choice: &ToolChoice,
        ) -> anyhow::Result<String> {
            Ok(String::new())
        }
        fn warm_up(&self) -> anyhow::Result<()> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn n_ctx(&self) -> u32 { 2048 }
        fn size_bytes(&self) -> u64 { 100 }
        fn kv_bytes_per_token(&self) -> u64 { 1 }
        fn as_any(&self) -> &dyn std::any::Any { self }
    }

    #[test]
    fn only_a_server_warms_models_up_after_loading() {
        let dir = tempfile::tempdir().unwrap();
        let p = fake_model_file(dir.path(), "m.gguf", 100);
        let warm_ups = Arc::new(AtomicUsize::new(0));
        let mut mgr = ModelManager::with_backends(vec![Box::new(WarmCountBackend(warm_ups.clone()))], 4300);
        mgr.load_model("run", &p, None).unwrap();
        assert_eq!(warm_ups.load(Ordering::SeqCst), 0, "a one-shot run doesn't warm up");

        mgr.set_warm_up(true);
        mgr.load_model("served", &p, None).unwrap();
        assert_eq!(warm_ups.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn load_probes_forced_open_reasoning_template() {
        let dir = tempfile::tempdir().unwrap();
        let p = fake_model_file(dir.path(), "think.gguf", 100);
        let mgr = ModelManager::with_backends(
            vec![Box::new(TemplateBackend("<|im_start|>assistant\n<think>\n"))],
            4300,
        );
        mgr.load_model("think", &p, None).unwrap();
        assert!(mgr.reasoning_forced_open("think"));
    }

    #[test]
    fn load_probes_plain_template_as_not_forced() {
        let dir = tempfile::tempdir().unwrap();
        let p = fake_model_file(dir.path(), "plain.gguf", 100);
        let mgr = ModelManager::with_backends(
            vec![Box::new(TemplateBackend("<|im_start|>assistant\n"))],
            4300,
        );
        mgr.load_model("plain", &p, None).unwrap();
        assert!(!mgr.reasoning_forced_open("plain"));
        assert!(!mgr.reasoning_forced_open("never-loaded"));
    }

    #[cfg(feature = "vision")]
    #[test]
    fn idle_reload_preserves_mmproj_path() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = test_manager(4300);
        let p_a = fake_model_file(dir.path(), "a.gguf", 100);
        let p_b = fake_model_file(dir.path(), "b.gguf", 100);
        let mmproj = dir.path().join("mmproj.gguf");

        mgr.load_model_with_options("a", &p_a, LoadOptions {
            priority: EvictionPriority::Low,
            idle_reload: Some(Duration::from_secs(1)),
            mmproj_path: Some(mmproj.clone()),
            ..Default::default()
        }).unwrap();
        mgr.load_model_with_options("b", &p_b, LoadOptions::default()).unwrap();

        let pending = mgr.evict_for(100, EvictionPriority::Normal).unwrap();
        assert_eq!(pending[0].mmproj_path.as_deref(), Some(mmproj.as_path()));
    }

    #[tokio::test]
    async fn idle_reload_fires_after_quiet_window() {
        let dir = tempfile::tempdir().unwrap();
        // Budget fits 2 models (2*2148=4296) but not 3 (4296+100 > 4300).
        let mgr = test_manager(4300);
        let mgr = mgr.into_arc();

        let p_a = fake_model_file(dir.path(), "a.gguf", 100);
        let p_b = fake_model_file(dir.path(), "b.gguf", 100);
        let p_c = fake_model_file(dir.path(), "c.gguf", 100);

        mgr.load_model_with_options("a", &p_a, LoadOptions {
            priority: EvictionPriority::Low,
            idle_reload: Some(Duration::from_millis(50)),
            ..Default::default()
        }).unwrap();
        mgr.load_model_with_options("b", &p_b, LoadOptions {
            priority: EvictionPriority::Normal,
            ..Default::default()
        }).unwrap();
        assert!(mgr.is_loaded("a"));

        // Loading "c" triggers eviction of "a" (Low priority), arming the watcher
        mgr.load_model_with_options("c", &p_c, LoadOptions::default()).unwrap();
        assert!(!mgr.is_loaded("a"), "a should have been evicted");

        // Unload "c" to free headroom for reload
        mgr.unload_model("c").unwrap();

        // Push last_activity into the past so the idle check passes
        *mgr.last_activity.write().unwrap() = Instant::now() - Duration::from_millis(200);

        // Poll until the idle watcher reloads "a" (generous timeout for slow CI)
        let deadline = Instant::now() + Duration::from_secs(5);
        while !mgr.is_loaded("a") && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(mgr.is_loaded("a"), "model should be reloaded by idle watcher");
    }

    #[tokio::test]
    async fn idle_reload_blocks_on_insufficient_headroom() {
        let dir = tempfile::tempdir().unwrap();
        // Budget fits 2 models (4296) but not 3 (4296+100 > 4300).
        // After evict+reload check: used(4296) + needed(100) + margin(430) > 4300.
        let mgr = test_manager(4300);
        let mgr = mgr.into_arc();

        let p_a = fake_model_file(dir.path(), "a.gguf", 100);
        let p_b = fake_model_file(dir.path(), "b.gguf", 100);
        let p_c = fake_model_file(dir.path(), "c.gguf", 100);

        mgr.load_model_with_options("a", &p_a, LoadOptions {
            priority: EvictionPriority::Low,
            idle_reload: Some(Duration::from_millis(50)),
            ..Default::default()
        }).unwrap();
        mgr.load_model_with_options("b", &p_b, LoadOptions {
            priority: EvictionPriority::Normal,
            ..Default::default()
        }).unwrap();

        // Evict "a" by loading "c"
        mgr.load_model_with_options("c", &p_c, LoadOptions::default()).unwrap();
        assert!(!mgr.is_loaded("a"));

        // Don't free "c" — budget stays full. Reload should skip due to headroom.
        *mgr.last_activity.write().unwrap() = Instant::now() - Duration::from_millis(200);
        tokio::time::sleep(Duration::from_millis(300)).await;

        assert!(!mgr.is_loaded("a"), "reload should not fire when budget is full");
    }

    #[tokio::test]
    async fn into_arc_arms_self_weak() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = test_manager(4300);
        // Plain Arc::new — no Weak, so idle-reload cannot fire
        let mgr = Arc::new(mgr);

        let p_a = fake_model_file(dir.path(), "a.gguf", 100);
        let p_b = fake_model_file(dir.path(), "b.gguf", 100);
        let p_c = fake_model_file(dir.path(), "c.gguf", 100);

        mgr.load_model_with_options("a", &p_a, LoadOptions {
            priority: EvictionPriority::Low,
            idle_reload: Some(Duration::from_millis(50)),
            ..Default::default()
        }).unwrap();
        mgr.load_model_with_options("b", &p_b, LoadOptions::default()).unwrap();

        mgr.load_model_with_options("c", &p_c, LoadOptions::default()).unwrap();
        assert!(!mgr.is_loaded("a"));

        mgr.unload_model("c").unwrap();
        *mgr.last_activity.write().unwrap() = Instant::now() - Duration::from_millis(200);
        tokio::time::sleep(Duration::from_millis(300)).await;

        assert!(!mgr.is_loaded("a"), "reload must not fire without into_arc()");
    }

    #[test]
    fn a_load_that_fits_only_by_evicting_a_higher_priority_fails_and_evicts_nothing() {
        let dir = tempfile::tempdir().unwrap();
        // Two models (2 x 2148 = 4296) and the new one's file (100) need 4396.
        let mgr = test_manager(4350);
        for name in ["high", "low"] {
            let path = fake_model_file(dir.path(), &format!("{name}.gguf"), 100);
            let priority = if name == "high" { EvictionPriority::High } else { EvictionPriority::Low };
            mgr.load_model_with_options(name, &path, LoadOptions { priority, ..Default::default() }).unwrap();
        }
        let p_new = fake_model_file(dir.path(), "new.gguf", 100);
        // A low-priority load may evict "low" but not "high": 2148 of the
        // budget is left beside it, enough.
        mgr.load_model_with_options("new", &p_new, LoadOptions { priority: EvictionPriority::Low, ..Default::default() }).unwrap();
        assert!(mgr.is_loaded("high") && mgr.is_loaded("new") && !mgr.is_loaded("low"));

        // With only high-priority models left, a normal load can't fit.
        let p_high2 = fake_model_file(dir.path(), "high2.gguf", 100);
        mgr.load_model_with_options("high2", &p_high2, LoadOptions { priority: EvictionPriority::High, ..Default::default() }).unwrap();
        assert!(mgr.is_loaded("high") && mgr.is_loaded("high2"));
        let p_late = fake_model_file(dir.path(), "late.gguf", 100);
        let err = mgr.load_model_with_options("late", &p_late, LoadOptions::default()).unwrap_err().to_string();
        assert!(err.contains("models of higher priority, which a load doesn't evict (high, high2)"), "{err}");
        assert!(mgr.is_loaded("high") && mgr.is_loaded("high2"));
    }

    #[test]
    fn the_room_beside_models_a_load_may_not_evict_names_them() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = test_manager(4350);
        let path = fake_model_file(dir.path(), "high.gguf", 100);
        mgr.load_model_with_options("high", &path, LoadOptions { priority: EvictionPriority::High, ..Default::default() }).unwrap();
        let models = mgr.models.read().unwrap();
        // "high" takes 2148 of the 4350: 2202 are left beside it.
        assert!(no_room_beside_kept(&models, 2000, EvictionPriority::Normal, 4350).is_none());
        let err = no_room_beside_kept(&models, 2300, EvictionPriority::Normal, 4350).unwrap().to_string();
        assert!(err.contains("next to models of higher priority, which a load doesn't evict (high)"), "{err}");
        // A load of its priority may evict it: only the budget limits that one.
        assert!(no_room_beside_kept(&models, 2300, EvictionPriority::High, 4350).is_none());
        let err = no_room_beside_kept(&models, 5000, EvictionPriority::High, 4350).unwrap().to_string();
        assert!(err.contains("but budget is"), "{err}");
    }

    #[test]
    fn priorities_parse_from_their_names() {
        assert_eq!("high".parse::<EvictionPriority>(), Ok(EvictionPriority::High));
        assert_eq!("Low".parse::<EvictionPriority>(), Ok(EvictionPriority::Low));
        assert_eq!("normal".parse::<EvictionPriority>(), Ok(EvictionPriority::Normal));
        assert!("urgent".parse::<EvictionPriority>().unwrap_err().contains("use low, normal or high"));
    }

    #[test]
    fn evict_for_skips_high_when_low_present() {
        let dir = tempfile::tempdir().unwrap();
        // Each model costs 100 (file) + 1*2048 (kv) = 2148 in total_loaded_bytes.
        // Budget fits 3 models (6444) but not 4 (6444 + 100 file > 6500).
        let mgr = test_manager(6500);

        let p_low = fake_model_file(dir.path(), "low.gguf", 100);
        let p_norm = fake_model_file(dir.path(), "norm.gguf", 100);
        let p_high = fake_model_file(dir.path(), "high.gguf", 100);

        mgr.load_model_with_options("low", &p_low, LoadOptions {
            priority: EvictionPriority::Low, ..Default::default()
        }).unwrap();
        mgr.load_model_with_options("norm", &p_norm, LoadOptions {
            priority: EvictionPriority::Normal, ..Default::default()
        }).unwrap();
        mgr.load_model_with_options("high", &p_high, LoadOptions {
            priority: EvictionPriority::High, ..Default::default()
        }).unwrap();

        let p_new = fake_model_file(dir.path(), "new.gguf", 100);
        mgr.load_model_with_options("new", &p_new, LoadOptions::default()).unwrap();

        let models = mgr.models.read().unwrap();
        assert!(!models.contains_key("low"), "Low-priority model should be evicted");
        assert!(models.contains_key("norm"));
        assert!(models.contains_key("high"));
        assert!(models.contains_key("new"));
    }

    #[test]
    fn unload_or_alias_finds_the_canonical_key() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = test_manager(0);
        let p = fake_model_file(dir.path(), "m.gguf", 100);
        mgr.load_model_with_options("org/Model-4bit", &p, LoadOptions::default()).unwrap();

        mgr.unload_model_or_alias("org/Model-4bit", "model:4b").unwrap();
        assert!(!mgr.is_loaded("org/Model-4bit"));
    }

    /// A model auto-loaded by an inference request is keyed on the name that
    /// request used, so unload must fall back to it.
    #[test]
    fn unload_or_alias_falls_back_to_the_typed_name() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = test_manager(0);
        let p = fake_model_file(dir.path(), "m.gguf", 100);
        mgr.load_model_with_options("model:4b", &p, LoadOptions::default()).unwrap();

        mgr.unload_model_or_alias("org/Model-4bit", "model:4b").unwrap();
        assert!(!mgr.is_loaded("model:4b"));
    }

    #[test]
    fn unload_or_alias_reports_the_canonical_name_when_neither_is_loaded() {
        let mgr = test_manager(0);
        let err = mgr
            .unload_model_or_alias("org/Model-4bit", "model:4b")
            .unwrap_err()
            .to_string();
        assert!(err.contains("org/Model-4bit"), "got: {err}");
    }

    fn real_gguf_path() -> Option<PathBuf> {
        let p = PathBuf::from(std::env::var("HOME").ok()?)
            .join(".spindll/models/Qwen/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_k_m.gguf");
        p.exists().then_some(p)
    }

    #[test]
    #[ignore] // requires downloaded model: cargo test -- --ignored
    fn gguf_kv_bytes_per_token_is_positive() {
        let path = real_gguf_path().expect("GGUF model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test", &path, None).unwrap();
        let models = mgr.models.read().unwrap();
        let loaded = &models["test"];
        assert!(loaded.model.kv_bytes_per_token() > 0, "kv_bytes_per_token must be positive");
    }

    #[test]
    #[ignore]
    fn gguf_prefill_only_returns_zero_completion_tokens() {
        let path = real_gguf_path().expect("GGUF model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test", &path, None).unwrap();
        let params = crate::engine::streaming::GenerateParams {
            prefill_only: true,
            ..Default::default()
        };
        let mut token_count = 0u32;
        let result = mgr.generate("test", "Hello world", &params, None, |_| {
            token_count += 1;
            true
        }).unwrap();
        assert_eq!(result.completion_tokens, 0);
        assert_eq!(token_count, 0);
    }

    #[test]
    #[ignore]
    fn gguf_cancel_callback_stops_generation() {
        let path = real_gguf_path().expect("GGUF model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test", &path, None).unwrap();
        let params = crate::engine::streaming::GenerateParams {
            max_tokens: 100,
            ..Default::default()
        };
        let mut token_count = 0u32;
        let _ = mgr.generate("test", "Count from 1 to 50", &params, None, |_| {
            token_count += 1;
            false // cancel immediately
        });
        assert!(token_count <= 1, "expected at most 1 token, got {token_count}");
    }

    #[test]
    #[ignore]
    fn gguf_embed_produces_normalized_vector() {
        let path = real_gguf_path().expect("GGUF model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test", &path, None).unwrap();
        let result = mgr.embed("test", "Hello world").unwrap();
        assert!(!result.embedding.is_empty(), "embedding should not be empty");
        assert!(result.prompt_tokens > 0);
        let norm: f32 = result.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 0.01, "embedding should be L2-normalized, got norm={norm}");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
    fn real_mlx_path() -> Option<PathBuf> {
        let p = PathBuf::from(std::env::var("HOME").ok()?)
            .join(".spindll/models/mlx-community/Qwen2.5-3B-Instruct-4bit");
        p.exists().then_some(p)
    }

    #[test]
    #[ignore]
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
    fn mlx_kv_bytes_per_token_is_positive() {
        let path = real_mlx_path().expect("MLX model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test-mlx", &path, None).unwrap();
        let models = mgr.models.read().unwrap();
        let loaded = &models["test-mlx"];
        assert!(loaded.model.kv_bytes_per_token() > 0);
    }

    #[test]
    #[ignore]
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
    fn mlx_prefill_only_returns_zero_completion_tokens() {
        let path = real_mlx_path().expect("MLX model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test-mlx", &path, None).unwrap();
        let params = crate::engine::streaming::GenerateParams {
            prefill_only: true,
            ..Default::default()
        };
        let mut token_count = 0u32;
        let result = mgr.generate_chat("test-mlx",
            &[("user".into(), "Hello".into())],
            &[], &crate::engine::tools::ToolChoice::None,
            &params, None, |_| { token_count += 1; true },
        ).unwrap();
        assert_eq!(result.completion_tokens, 0);
        assert_eq!(token_count, 0);
    }

    #[test]
    #[ignore]
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
    fn mlx_cancel_callback_stops_generation() {
        let path = real_mlx_path().expect("MLX model not found");
        let mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.load_model("test-mlx", &path, None).unwrap();
        let params = crate::engine::streaming::GenerateParams {
            max_tokens: 100,
            ..Default::default()
        };
        let mut token_count = 0u32;
        let _ = mgr.generate_chat("test-mlx",
            &[("user".into(), "Count from 1 to 50".into())],
            &[], &crate::engine::tools::ToolChoice::None,
            &params, None, |_| { token_count += 1; false },
        );
        assert!(token_count <= 1, "expected at most 1 token, got {token_count}");
    }

    #[test]
    fn effective_budget_returns_stored_value() {
        let mgr = test_manager(8_000_000_000);
        assert_eq!(mgr.effective_budget(), 8_000_000_000);
    }
}

#[cfg(test)]
mod batch_slot_tests {
    use super::*;

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn two_requests_at_once_both_finish_on_two_batch_slots() {
        let path = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert!(path.exists(), "model not found: {}", path.display());
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.set_batch_slots(2);
        mgr.load_model("m", &path, None).unwrap();
        let mgr = mgr.into_arc();
        let start = Arc::new(std::sync::Barrier::new(2));
        let ask = |prompt: &'static str| {
            let (mgr, start) = (Arc::clone(&mgr), Arc::clone(&start));
            std::thread::spawn(move || {
                let params = GenerateParams { max_tokens: 32, temperature: 0.0, ..Default::default() };
                let mut text = String::new();
                start.wait();
                let stats = mgr.generate("m", prompt, &params, None, |p| {
                    text.push_str(p);
                    true
                });
                (stats.map(|s| s.completion_tokens), text)
            })
        };
        let a = ask("Count from 1 to 30, separated by commas:");
        let b = ask("The planets of the solar system, in order from the Sun, are");
        for (result, text) in [a.join().unwrap(), b.join().unwrap()] {
            let tokens = result.expect("a request on a batch slot failed");
            assert!(tokens > 0 && !text.is_empty());
        }
        // Dropping the manager joins the scheduler thread, freeing its context.
        drop(Arc::into_inner(mgr).expect("no other handle to the manager"));
    }

    /// It compares speeds: run it with `--test-threads=1` on an idle machine.
    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn requests_on_batch_slots_are_computed_together() {
        let path = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert!(path.exists(), "model not found: {}", path.display());
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.set_batch_slots(4);
        mgr.load_model("m", &path, None).unwrap();
        // Tokens per second of `n` requests at once, each of 4 tries.
        let speed = |n: usize| {
            let params = GenerateParams { max_tokens: 96, temperature: 0.0, ..Default::default() };
            let once = || {
                let started = Instant::now();
                let tokens: u32 = std::thread::scope(|s| {
                    let asked: Vec<_> = (0..n)
                        .map(|i| {
                            let prompt = format!("{i}. Explain in detail how a refrigerator works.");
                            let (mgr, params) = (&mgr, &params);
                            s.spawn(move || mgr.generate("m", &prompt, params, None, |_| true).unwrap().completion_tokens)
                        })
                        .collect();
                    asked.into_iter().map(|t| t.join().unwrap()).sum()
                });
                f64::from(tokens) / started.elapsed().as_secs_f64()
            };
            (0..4).map(|_| once()).collect::<Vec<f64>>()
        };
        let alone = speed(1).into_iter().fold(0.0, f64::max);
        let together = speed(4);
        // The slowest try counts: requests that share a pass only when their
        // slots happen to be in order are fast now and then.
        let slowest = together.iter().copied().fold(f64::MAX, f64::min);
        assert!(slowest > 1.5 * alone, "4 requests at once get {together:.0?} tokens/s, and one alone {alone:.0}");
    }

    /// Chats that end leave free slots between busy ones, where llama.cpp would
    /// start another pass. It compares speeds: run it with `--test-threads=1`
    /// on an idle machine with a GPU.
    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    #[cfg(target_os = "macos")]
    fn chats_with_free_slots_between_them_are_computed_together() {
        let path = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert!(path.exists(), "model not found: {}", path.display());
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.set_batch_slots(5);
        mgr.load_model("m", &path, None).unwrap();
        // Chats of these lengths, each on the slot of its place in the list:
        // tokens per second of the first once the short ones have ended.
        let speed = |lengths: &[u32]| {
            let times: Vec<Vec<Instant>> = std::thread::scope(|s| {
                let asked: Vec<_> = lengths
                    .iter()
                    .map(|&max_tokens| {
                        let mgr = &mgr;
                        let asked = s.spawn(move || {
                            let params = GenerateParams { max_tokens, temperature: 0.0, ..Default::default() };
                            let mut times = Vec::new();
                            mgr.generate("m", "Explain in detail how a refrigerator works.", &params, None, |_| {
                                times.push(Instant::now());
                                true
                            })
                            .unwrap();
                            times
                        });
                        // The next one takes the next slot.
                        std::thread::sleep(Duration::from_millis(5));
                        asked
                    })
                    .collect();
                asked.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let longest = *lengths.iter().max().unwrap();
            let from = lengths.iter().zip(&times).map(|(&n, t)| if n == longest { t[0] } else { *t.last().unwrap() }).max().unwrap();
            let late: Vec<Instant> = times[0].iter().copied().filter(|&t| t > from).collect();
            (late.len() - 1) as f64 / (*late.last().unwrap() - late[0]).as_secs_f64()
        };
        let tries = |lengths: &[u32]| (0..3).map(|_| speed(lengths)).collect::<Vec<f64>>();
        let side_by_side = tries(&[120, 120]).into_iter().fold(0.0, f64::max);
        let apart = tries(&[120, 24, 24, 24, 120]);
        let slowest = apart.iter().copied().fold(f64::MAX, f64::min);
        assert!(
            slowest > 0.7 * side_by_side,
            "two chats get {side_by_side:.0} tokens/s each side by side, and {apart:.0?} with 3 free slots between them",
        );
    }

    /// `SPINDLL_IMAGE_GGUF` and `SPINDLL_IMAGE_MMPROJ` name the model and its
    /// projector.
    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    #[cfg(feature = "vision")]
    fn a_loaded_image_model_counts_a_context_more_than_its_slots() {
        let file = |var: &str| PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var} to a GGUF")));
        let (path, mmproj) = (file("SPINDLL_IMAGE_GGUF"), file("SPINDLL_IMAGE_MMPROJ"));
        // What a model counts as next to its weights, in contexts.
        let contexts = |slots: usize, mmproj_path: Option<PathBuf>| {
            let mut mgr = ModelManager::new(2048, None, 0).unwrap();
            mgr.set_batch_slots(slots);
            mgr.load_model_with_options("m", &path, LoadOptions { mmproj_path, ..Default::default() }).unwrap();
            let models = mgr.models.read().unwrap();
            let m = &models["m"];
            let context = m.model.kv_bytes_per_token() * u64::from(m.n_ctx);
            (loaded_model_memory_bytes(m) - m.size_bytes) as f64 / context as f64
        };
        assert_eq!(contexts(4, Some(mmproj.clone())), 5.0);
        assert_eq!(contexts(4, None), 4.0);
        assert_eq!(contexts(0, Some(mmproj)), 1.0);
    }

    /// Run it with `--test-threads=1`: other tests' models would count too.
    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    #[cfg(target_os = "macos")]
    fn a_model_with_batch_slots_takes_what_it_counts_as_on_metal() {
        let path = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert!(path.exists(), "model not found: {}", path.display());
        let used = || {
            let metal = crate::backend::llamacpp::metal_gpu_memory().expect("the Metal device");
            metal.total - metal.free
        };
        let before = used();
        let mut mgr = ModelManager::new(8192, None, 0).unwrap();
        mgr.set_batch_slots(4);
        mgr.load_model("m", &path, None).unwrap();
        // The scheduler makes its context on its own thread: a reply means
        // it's there.
        let params = GenerateParams { max_tokens: 1, temperature: 0.0, ..Default::default() };
        mgr.generate("m", "Hello", &params, None, |_| true).unwrap();
        let took = (used() - before) >> 20;
        let counted = mgr.models.read().unwrap()["m"].gpu_bytes >> 20;
        assert!(took <= counted, "it took {took} MiB and counts as {counted}");
        assert!(took >= counted * 3 / 4, "it took only {took} MiB and counts as {counted}");
        // Unloading it gives the GPU all of it back before it returns.
        mgr.unload_model("m").unwrap();
        let left = used().saturating_sub(before) >> 20;
        assert!(left <= 16, "{left} MiB still on the GPU after the unload");
    }
}

#[cfg(test)]
mod prefix_reuse_tests {
    use super::*;
    use std::sync::mpsc;

    fn small_gguf() -> PathBuf {
        let p = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert!(p.exists(), "model not found: {}", p.display());
        p
    }

    fn manager() -> ModelManager {
        let mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.load_model("m", &small_gguf(), None).unwrap();
        mgr
    }

    const SYSTEM: &str = "You are a terse assistant for a geography quiz. Answer every \
        question with the name of one city and nothing else, without punctuation.";

    fn messages(question: &str) -> Vec<(String, String)> {
        vec![("system".into(), SYSTEM.into()), ("user".into(), question.into())]
    }

    fn params() -> GenerateParams {
        GenerateParams { max_tokens: 8, temperature: 0.0, ..Default::default() }
    }

    fn ask(mgr: &ModelManager, question: &str, key: Option<&[u8; 32]>) -> GenerateResult {
        mgr.generate_chat("m", &messages(question), &[], &ToolChoice::Auto, &params(), key, |_| true)
            .unwrap()
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_chat_reuses_its_system_prompt_from_the_turn_before() {
        let mgr = manager();
        assert_eq!(ask(&mgr, "What is the capital of France?", None).cached_tokens, 0);
        let second = ask(&mgr, "What is the capital of Japan?", None);
        assert!(second.cached_tokens as usize >= crate::engine::streaming::MIN_PREFIX_REUSE);
        assert!(second.cached_tokens < second.prompt_tokens);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn the_exact_match_caches_do_not_take_over_from_the_live_context() {
        // serve turns both exact-match tiers on; GGUF requests still reuse prefixes.
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        let dir = tempfile::tempdir().unwrap();
        mgr.enable_kv_cache_with_dir(dir.path().to_path_buf(), 1 << 30);
        mgr.enable_kv_ram_cache(1 << 30);
        mgr.load_model("m", &small_gguf(), None).unwrap();
        ask(&mgr, "What is the capital of France?", None);
        assert!(ask(&mgr, "What is the capital of Japan?", None).cached_tokens > 0);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn callers_with_different_keys_never_share_a_prefix() {
        let mgr = manager();
        let (a, b) = ([1u8; 32], [2u8; 32]);
        ask(&mgr, "What is the capital of Spain?", Some(&a));
        assert_eq!(ask(&mgr, "What is the capital of Spain?", Some(&b)).cached_tokens, 0);
        assert!(ask(&mgr, "What is the capital of Spain?", Some(&b)).cached_tokens > 0);
        assert_eq!(ask(&mgr, "What is the capital of Spain?", None).cached_tokens, 0);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_request_that_finds_the_context_busy_runs_in_a_fresh_one() {
        let mgr = manager().into_arc();
        ask(&mgr, "What is the capital of Italy?", None);
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = {
            let mgr = Arc::clone(&mgr);
            std::thread::spawn(move || {
                let mut first = true;
                mgr.generate_chat("m", &messages("What is the capital of Italy?"), &[], &ToolChoice::Auto,
                    &params(), None, |_| {
                        // Hold the live context until the other request is done.
                        if std::mem::take(&mut first) {
                            started_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                        }
                        true
                    })
                    .unwrap()
            })
        };
        started_rx.recv().unwrap();
        let busy = ask(&mgr, "What is the capital of Italy?", None);
        release_tx.send(()).unwrap();
        let held = holder.join().unwrap();
        assert_eq!(busy.cached_tokens, 0, "the busy request can't use the live context");
        assert!(busy.completion_tokens > 0);
        assert!(held.cached_tokens > 0);
    }

    /// A manager whose model has a digest, so the exact-match caches apply.
    fn manager_with_ram_tier() -> ModelManager {
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.enable_kv_ram_cache(1 << 30);
        mgr.load_model_with_digest("m", &small_gguf(), None, "sha256:test".into()).unwrap();
        mgr
    }

    fn prefill(mgr: &ModelManager, question: &str) -> GenerateResult {
        let params = GenerateParams { prefill_only: true, ..params() };
        mgr.generate_chat("m", &messages(question), &[], &ToolChoice::Auto, &params, None, |_| true)
            .unwrap()
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_prefilled_prompt_is_found_again_after_another_conversation() {
        let mgr = manager_with_ram_tier();
        prefill(&mgr, "What is the capital of Chile?");
        // Another conversation replaces what the live context holds.
        mgr.generate("m", "Write one word about the sea.", &params(), None, |_| true).unwrap();
        let back = ask(&mgr, "What is the capital of Chile?", None);
        assert!(back.cache_hit);
        assert_eq!(back.cached_tokens, back.prompt_tokens - 1, "the prefilled state wasn't restored");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn the_ram_tier_works_without_the_disk_tier() {
        let mut mgr = manager_with_ram_tier();
        // Off, every request takes the exact-match path.
        mgr.set_prefix_reuse(false);
        let first = ask(&mgr, "What is the capital of Kenya?", None);
        assert!(!first.cache_hit);
        let again = ask(&mgr, "What is the capital of Kenya?", None);
        assert!(again.cache_hit, "an exact repeat missed the RAM tier");
        assert_eq!(again.cached_tokens, again.prompt_tokens - 1);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn an_embedding_frees_the_idle_live_context() {
        let mgr = manager();
        ask(&mgr, "What is the capital of Egypt?", None);
        let live_len = |mgr: &ModelManager| {
            let models = mgr.models.read().unwrap();
            let llama = models["m"].model.as_any().downcast_ref::<LlamaCppModel>().unwrap();
            llama.live_len()
        };
        assert!(live_len(&mgr).is_some());
        mgr.embed("m", "the sea").unwrap();
        assert_eq!(live_len(&mgr), None, "the live context outlived the embedding context");
    }

    /// A hybrid model (attention plus short convolutions), which can't cut
    /// a sequence back.
    fn hybrid_gguf() -> PathBuf {
        let p = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/LiquidAI/LFM2-350M-GGUF/LFM2-350M-Q4_K_M.gguf");
        assert!(p.exists(), "model not found: {} (spindll pull LiquidAI/LFM2-350M-GGUF)", p.display());
        p
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_hybrid_model_keeps_a_prompt_its_next_one_extends() {
        let first = "You answer geography questions with the name of one city, then stop.\n\
            Q: What is the capital of France?\nA:";
        let second = format!("{first} Paris\nQ: What is the capital of Japan?\nA:");
        let mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.load_model("h", &hybrid_gguf(), None).unwrap();
        let prefill = GenerateParams { prefill_only: true, ..params() };
        let held = mgr.generate("h", first, &prefill, None, |_| true).unwrap();
        let mut warm = String::new();
        let next = mgr
            .generate("h", &second, &params(), None, |piece| {
                warm.push_str(piece);
                true
            })
            .unwrap();
        assert_eq!(next.cached_tokens, held.prompt_tokens, "the second prompt extends the first");

        let mut cold_mgr = ModelManager::new(1024, None, 0).unwrap();
        cold_mgr.set_prefix_reuse(false);
        cold_mgr.load_model("h", &hybrid_gguf(), None).unwrap();
        let mut cold = String::new();
        cold_mgr
            .generate("h", &second, &params(), None, |piece| {
                cold.push_str(piece);
                true
            })
            .unwrap();
        assert_eq!(warm, cold, "the kept state answered differently");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_hybrid_model_answers_a_prefilled_prompt_after_another_conversation() {
        // An exact-match state is the whole prompt, and reading its last
        // token again means cutting one token back, which a recurrent state
        // can't do.
        let prompt = "You answer geography questions with the name of one city, then stop.\n\
            Q: What is the capital of France?\nA:";
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.enable_kv_ram_cache(1 << 30);
        mgr.load_model_with_digest("h", &hybrid_gguf(), None, "sha256:test".into()).unwrap();
        let prefill = GenerateParams { prefill_only: true, ..params() };
        mgr.generate("h", prompt, &prefill, None, |_| true).unwrap();
        mgr.generate("h", "Write one word about the sea.", &params(), None, |_| true).unwrap();
        let mut text = String::new();
        let back = mgr.generate("h", prompt, &params(), None, |piece| {
            text.push_str(piece);
            true
        });
        assert!(back.is_ok(), "{:#}", back.err().unwrap());
        assert!(text.contains("Paris"), "said {text:?}");
    }

    /// A second chat's system prompt, sharing nothing with [`SYSTEM`] past
    /// the template's first few tokens.
    const OTHER_SYSTEM: &str = "Reply in English with the chemical symbol of the element the user \
        names, then stop. Never add an explanation or a greeting.";

    fn turn(role: &str, text: &str) -> (String, String) {
        (role.into(), text.into())
    }

    /// Ask with `messages`, returning the reply's text too.
    fn say(mgr: &ModelManager, messages: &[(String, String)], key: Option<&[u8; 32]>) -> (GenerateResult, String) {
        let mut text = String::new();
        let result = mgr
            .generate_chat("m", messages, &[], &ToolChoice::Auto, &params(), key, |piece| {
                text.push_str(piece);
                true
            })
            .unwrap();
        (result, text)
    }

    /// Chat A's first turn, and its second, which carries the first's reply.
    fn chat_a(reply: Option<&str>) -> Vec<(String, String)> {
        let mut messages = vec![turn("system", SYSTEM), turn("user", "What is the capital of France?")];
        if let Some(reply) = reply {
            messages.push(turn("assistant", reply));
            messages.push(turn("user", "And the capital of Japan?"));
        }
        messages
    }

    fn chat_b() -> Vec<(String, String)> {
        vec![turn("system", OTHER_SYSTEM), turn("user", "Gold")]
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_chat_another_one_replaced_comes_back_from_the_ram_tier() {
        let mgr = manager_with_ram_tier();
        let (first, reply) = say(&mgr, &chat_a(None), None);
        let (b, _) = say(&mgr, &chat_b(), None);
        assert_eq!(b.cached_tokens, 0, "chat B shares less than the floor with chat A");

        let (back, warm) = say(&mgr, &chat_a(Some(&reply)), None);
        assert!(
            back.cached_tokens >= first.prompt_tokens,
            "chat A's second turn kept {} tokens; its first turn's prompt alone is {}",
            back.cached_tokens,
            first.prompt_tokens
        );

        let mut cold = manager();
        cold.set_prefix_reuse(false);
        let (_, fresh) = say(&cold, &chat_a(Some(&reply)), None);
        assert_eq!(warm, fresh, "a restored conversation answered differently");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_busy_request_starts_from_a_saved_chat_and_saves_its_own() {
        let mgr = manager_with_ram_tier().into_arc();
        let (first, reply) = say(&mgr, &chat_a(None), None);

        // Chat B takes the live context from chat A, which goes to the RAM
        // tier, and holds it while chat A's second turn runs beside it.
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = {
            let mgr = Arc::clone(&mgr);
            std::thread::spawn(move || {
                let mut first = true;
                mgr.generate_chat("m", &chat_b(), &[], &ToolChoice::Auto, &params(), None, |_| {
                    if std::mem::take(&mut first) {
                        started_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                    }
                    true
                })
                .unwrap()
            })
        };
        started_rx.recv().unwrap();
        let (beside, second_reply) = say(&mgr, &chat_a(Some(&reply)), None);
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        assert!(beside.cached_tokens >= first.prompt_tokens, "kept only {}", beside.cached_tokens);

        // The live context holds chat B; chat A's third turn finds its second
        // in the RAM tier.
        let mut third = chat_a(Some(&reply));
        third.push(turn("assistant", &second_reply));
        third.push(turn("user", "And the capital of Italy?"));
        let (last, _) = say(&mgr, &third, None);
        assert!(
            last.cached_tokens >= beside.prompt_tokens,
            "the busy request's conversation wasn't saved: kept {} of {}",
            last.cached_tokens,
            last.prompt_tokens
        );
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_saved_chat_is_found_only_by_the_caller_who_sent_it() {
        let mgr = manager_with_ram_tier();
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let (first, reply) = say(&mgr, &chat_a(None), Some(&a));
        say(&mgr, &chat_b(), Some(&a));

        let (other, _) = say(&mgr, &chat_a(Some(&reply)), Some(&b));
        assert_eq!(other.cached_tokens, 0, "another caller picked up a saved chat");
        let (own, _) = say(&mgr, &chat_a(Some(&reply)), Some(&a));
        assert!(own.cached_tokens >= first.prompt_tokens, "kept only {}", own.cached_tokens);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn chats_taking_turns_keep_their_prefixes_when_the_budget_holds_one() {
        // Each chat's saved state is about 0.6 MiB here, so one fits and two
        // don't: saving the chat that's leaving evicts the one coming back.
        let budget = 1u64 << 20;
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.enable_kv_ram_cache(budget);
        mgr.load_model_with_digest("m", &small_gguf(), None, "sha256:test".into()).unwrap();
        let (first, reply) = say(&mgr, &chat_a(None), None);
        say(&mgr, &chat_b(), None);
        let saved_a = mgr.kv_ram_cache().unwrap().stats().1;
        let (back, _) = say(&mgr, &chat_a(Some(&reply)), None);
        let saved_b = mgr.kv_ram_cache().unwrap().stats().1;
        assert!(
            saved_a + saved_b > budget,
            "the budget holds both chats ({saved_a} + {saved_b} bytes), so this tests nothing"
        );
        assert!(back.cached_tokens >= first.prompt_tokens, "kept only {}", back.cached_tokens);
    }

    fn saved_entries(mgr: &ModelManager) -> usize {
        mgr.kv_ram_cache().unwrap().stats().0
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_growing_chat_saves_nothing_even_when_its_next_prompt_drops_the_reply() {
        // As a thinking model's does: its next prompt leaves the reasoning
        // out, so it shares the last prompt but little of the long reply.
        let mgr = manager_with_ram_tier();
        let first = vec![turn("user", "Write a long paragraph about the history of Paris.")];
        let long = GenerateParams { max_tokens: 96, ..params() };
        let reply = mgr.generate_chat("m", &first, &[], &ToolChoice::Auto, &long, None, |_| true).unwrap();
        assert!(reply.completion_tokens >= 90, "the reply must outweigh the prompt: {}", reply.completion_tokens);
        let mut next = first.clone();
        next.push(turn("assistant", "It is old."));
        next.push(turn("user", "And Rome?"));
        let (second, _) = say(&mgr, &next, None);
        assert!(second.cached_tokens >= reply.prompt_tokens, "kept only {}", second.cached_tokens);
        assert_eq!(saved_entries(&mgr), 0, "one chat saved a copy of itself");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_chat_cut_to_fit_its_context_is_not_saved() {
        // A prompt over the context keeps its start and end; the cut moves
        // every turn, so no later prompt could pick the chat up again.
        let mut mgr = ModelManager::new(512, None, 0).unwrap();
        mgr.enable_kv_ram_cache(1 << 30);
        mgr.load_model_with_digest("m", &small_gguf(), None, "sha256:test".into()).unwrap();
        let notes: String = (1..=60).map(|i| format!("Note {i}: card {i} lists a city and a river.\n")).collect();
        let (cut, _) = say(&mgr, &[turn("system", &notes), turn("user", "Name one city.")], None);
        assert!(cut.prompt_tokens < 512, "kept {} tokens", cut.prompt_tokens);
        say(&mgr, &chat_b(), None);
        assert_eq!(saved_entries(&mgr), 0);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_chat_bigger_than_the_budget_is_not_saved() {
        let mut mgr = ModelManager::new(1024, None, 0).unwrap();
        mgr.enable_kv_ram_cache(64 << 10);
        mgr.load_model_with_digest("m", &small_gguf(), None, "sha256:test".into()).unwrap();
        let (_, reply) = say(&mgr, &chat_a(None), None);
        say(&mgr, &chat_b(), None);
        assert_eq!(saved_entries(&mgr), 0);
        let (back, _) = say(&mgr, &chat_a(Some(&reply)), None);
        assert_eq!(back.cached_tokens, 0);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_prefilled_prompt_starts_a_longer_one() {
        let mut mgr = manager_with_ram_tier();
        let prefilled = prefill(&mgr, "What is the capital of Chile?");
        // Drop the live context without saving it: only the Prefill's entry is left.
        mgr.set_prefix_reuse(false);
        mgr.set_prefix_reuse(true);
        let mut longer = messages("What is the capital of Chile?");
        longer.push(turn("assistant", "Santiago"));
        longer.push(turn("user", "And of Peru?"));
        let (next, _) = say(&mgr, &longer, None);
        assert_eq!(next.cached_tokens, prefilled.prompt_tokens);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn chats_taking_turns_leave_one_saved_copy() {
        // A saved chat that a request continues goes back to the context, so
        // saving it again later doesn't leave the older copy behind.
        let mgr = manager_with_ram_tier();
        let (_, a1) = say(&mgr, &chat_a(None), None);
        let (_, b1) = say(&mgr, &chat_b(), None);
        let (_, a2) = say(&mgr, &chat_a(Some(&a1)), None);
        let mut b = chat_b();
        b.push(turn("assistant", &b1));
        b.push(turn("user", "Silver"));
        say(&mgr, &b, None);
        let mut a = chat_a(Some(&a1));
        a.push(turn("assistant", &a2));
        a.push(turn("user", "And the capital of Italy?"));
        let (a3, _) = say(&mgr, &a, None);
        assert!(a3.cached_tokens * 10 >= a3.prompt_tokens * 8, "kept only {} of {}", a3.cached_tokens, a3.prompt_tokens);
        assert_eq!(saved_entries(&mgr), 1, "only chat B, which A replaced, should be saved");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn with_prefix_reuse_off_a_replaced_chat_is_read_in_full() {
        let mut mgr = manager_with_ram_tier();
        mgr.set_prefix_reuse(false);
        let (_, reply) = say(&mgr, &chat_a(None), None);
        say(&mgr, &chat_b(), None);
        let (back, _) = say(&mgr, &chat_a(Some(&reply)), None);
        assert_eq!(back.cached_tokens, 0);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn with_prefix_reuse_off_every_prompt_is_read_in_full() {
        let mut mgr = manager();
        mgr.set_prefix_reuse(false);
        ask(&mgr, "What is the capital of Peru?", None);
        assert_eq!(ask(&mgr, "What is the capital of Peru?", None).cached_tokens, 0);
        mgr.set_prefix_reuse(true);
        ask(&mgr, "What is the capital of Peru?", None);
        assert!(ask(&mgr, "What is the capital of Peru?", None).cached_tokens > 0);
    }
}

#[cfg(test)]
mod gpu_budget_tests {
    use super::*;
    use crate::engine::streaming::GenerateResult;
    use std::sync::atomic::AtomicU64;

    const MIB: u64 = 1 << 20;

    /// A GPU of `total` bytes. Models loaded on it hold their weights there,
    /// and `others` stands for other programs.
    #[derive(Clone)]
    struct FakeGpu {
        total: u64,
        used: Arc<AtomicU64>,
        others: Arc<AtomicU64>,
    }

    impl FakeGpu {
        fn new(total: u64, others: u64) -> Self {
            Self { total, used: Arc::default(), others: Arc::new(AtomicU64::new(others)) }
        }

        fn probe(&self) -> impl Fn() -> GpuMemory + Send + Sync + 'static {
            let gpu = self.clone();
            move || {
                let used = gpu.used.load(Ordering::SeqCst) + gpu.others.load(Ordering::SeqCst);
                GpuMemory { total: gpu.total, free: gpu.total.saturating_sub(used) }
            }
        }
    }

    /// Loads models onto the fake GPU, each of their layers there with its
    /// share of the weights. A model's weights are set by its file name, so
    /// the tests need no big files. A load that would put more than
    /// `fails_above` bytes there fails, as on a GPU whose driver doesn't
    /// spill into system RAM.
    struct GpuBackend {
        /// "llamacpp", or "mlx" for models in a directory.
        name: &'static str,
        gpu: FakeGpu,
        weights: HashMap<&'static str, u64>,
        loads: Arc<Mutex<Vec<Load>>>,
        fails_above: u64,
        /// Requests on a model with more than this on the GPU fail, as when
        /// their context doesn't fit.
        requests_fail_above: u64,
    }

    /// What a load asked the backend for.
    #[derive(Debug, Clone, Copy)]
    struct Load {
        budget: u64,
        n_ctx: u32,
    }

    /// Every fake model's layers.
    const LAYERS: u32 = 10;

    impl GpuBackend {
        fn weights_of(&self, path: &Path) -> u64 {
            let file = path.file_name().unwrap().to_str().unwrap();
            self.weights[file]
        }
    }

    impl InferenceBackend for GpuBackend {
        fn load_model(
            &self,
            path: &Path,
            params: BackendLoadParams,
        ) -> anyhow::Result<Box<dyn BackendModel>> {
            self.loads.lock().unwrap().push(Load { budget: params.memory_budget, n_ctx: params.n_ctx });
            let layers = params.n_gpu_layers.unwrap_or(0).min(LAYERS);
            let weights = self.weights_of(path) * u64::from(layers) / u64::from(LAYERS);
            if weights > self.fails_above {
                anyhow::bail!("null result from llama cpp");
            }
            self.gpu.used.fetch_add(weights, Ordering::SeqCst);
            let fails = weights > self.requests_fail_above;
            Ok(Box::new(GpuModel { weights, used: self.gpu.used.clone(), fails }))
        }
        fn name(&self) -> &str { self.name }
        fn gpu_shape(&self, path: &Path, _mmproj_path: Option<&Path>) -> Option<GpuShape> {
            Some(GpuShape { weights: self.weights_of(path), n_layer: LAYERS, n_ctx_train: 4096, ..Default::default() })
        }
    }

    struct GpuModel {
        weights: u64,
        used: Arc<AtomicU64>,
        fails: bool,
    }

    impl Drop for GpuModel {
        fn drop(&mut self) {
            self.used.fetch_sub(self.weights, Ordering::SeqCst);
        }
    }

    impl BackendModel for GpuModel {
        fn generate(
            &self,
            _prompt: &str,
            _params: &GenerateParams,
            on_token: &mut dyn FnMut(&str) -> bool,
        ) -> anyhow::Result<GenerateResult> {
            if self.fails {
                anyhow::bail!("failed to create context: null reference from llama.cpp");
            }
            on_token("x");
            Ok(GenerateResult::default())
        }
        fn apply_chat_template(
            &self,
            _messages: &[(String, String)],
            _tools: &[ToolSpec],
            _tool_choice: &ToolChoice,
        ) -> anyhow::Result<String> {
            Ok(String::new())
        }
        fn n_ctx(&self) -> u32 { 2048 }
        fn size_bytes(&self) -> u64 { self.weights }
        fn kv_bytes_per_token(&self) -> u64 { 0 }
        fn as_any(&self) -> &dyn std::any::Any { self }
    }

    // A 2 GB GPU with 256 MB in use by other programs leaves 1280 MB for
    // models, after the 512 MB margin. At the default 2048-token context each
    // model also takes 16 MB of compute buffers. Each has 10 layers.
    const A: u64 = 700 * MIB; // 716 on the GPU
    const B: u64 = 600 * MIB; // 616
    const C: u64 = 400 * MIB; // 416
    const BIG: u64 = 1300 * MIB; // 1316

    struct Setup {
        mgr: ModelManager,
        gpu: FakeGpu,
        loads: Arc<Mutex<Vec<Load>>>,
        dir: tempfile::TempDir,
    }

    impl Setup {
        fn new() -> Self {
            Self::failing_above(u64::MAX)
        }

        /// A GPU whose driver doesn't spill: a load that puts more than
        /// `limit` bytes on it fails.
        fn failing_above(limit: u64) -> Self {
            Self::with_limits(limit, u64::MAX)
        }

        /// Loads that put more than `load` bytes on the GPU fail, and so do
        /// requests on a model with more than `requests` there.
        fn with_limits(load: u64, requests: u64) -> Self {
            let gpu = FakeGpu::new(2048 * MIB, 256 * MIB);
            let loads = Arc::new(Mutex::new(Vec::new()));
            let weights = HashMap::from([
                ("a.gguf", A), ("b.gguf", B), ("c.gguf", C), ("big.gguf", BIG),
                // MLX models, in directories.
                ("small-mlx", C), ("big-mlx", BIG),
            ]);
            let backend = |name| GpuBackend {
                name,
                gpu: gpu.clone(),
                weights: weights.clone(),
                loads: loads.clone(),
                fails_above: load,
                requests_fail_above: requests,
            };
            let backends: Vec<Box<dyn InferenceBackend>> = vec![Box::new(backend("llamacpp")), Box::new(backend("mlx"))];
            let mut mgr = ModelManager::with_backends(backends, 0).with_gpu(gpu.probe());
            // Every layer on the GPU, as on a CUDA or Vulkan build.
            mgr.default_gpu_layers = 999;
            Self { mgr, gpu, loads, dir: tempfile::tempdir().unwrap() }
        }

        fn layers(&self, name: &str) -> u32 {
            self.mgr.models.read().unwrap()[name].gpu_layers
        }

        fn load(&self, name: &str) -> anyhow::Result<()> {
            self.load_with(name, LoadOptions::default())
        }

        fn load_with(&self, name: &str, opts: LoadOptions) -> anyhow::Result<()> {
            let path = self.dir.path().join(format!("{name}.gguf"));
            std::fs::write(&path, b"GGUF").unwrap();
            self.mgr.load_model_with_options(name, &path, opts)
        }

        /// An MLX model: a directory.
        fn load_mlx(&self, name: &str) -> anyhow::Result<()> {
            let path = self.dir.path().join(name);
            std::fs::create_dir_all(&path).unwrap();
            self.mgr.load_model_with_options(name, &path, LoadOptions::default())
        }

        fn loaded(&self) -> Vec<String> {
            let mut names: Vec<String> = self.mgr.models.read().unwrap().keys().cloned().collect();
            names.sort();
            names
        }
    }

    #[test]
    fn a_model_that_does_not_fit_next_to_another_evicts_it() {
        let s = Setup::new();
        s.load("a").unwrap();
        s.load("b").unwrap();
        assert_eq!(s.loaded(), ["b"]);
    }

    #[test]
    fn models_that_fit_together_both_stay() {
        let s = Setup::new();
        s.load("a").unwrap();
        s.load("c").unwrap();
        assert_eq!(s.loaded(), ["a", "c"]);
        assert_eq!(s.mgr.models.read().unwrap()["a"].gpu_bytes, 716 * MIB);
    }

    #[test]
    fn a_model_too_big_for_the_empty_gpu_gets_the_layers_that_fit() {
        let s = Setup::new();
        s.load("a").unwrap();
        s.load("big").unwrap();
        // 1316 MB with all 10 layers, against 1280: 9 fit, 1186 MB with the
        // compute buffers, and a leaves to make room for them.
        assert_eq!(s.loaded(), ["big"]);
        assert_eq!(s.layers("big"), 9);
        assert_eq!(s.mgr.models.read().unwrap()["big"].gpu_bytes, 1186 * MIB);
        assert_eq!(s.gpu.used.load(Ordering::SeqCst), 1170 * MIB);
    }

    #[test]
    fn batch_slots_take_room_on_the_gpu_for_their_contexts_alone() {
        let mut s = Setup::new();
        s.mgr.set_batch_slots(8);
        s.load("big").unwrap();
        // 8 slots of 2,048 tokens take 128 MB of compute buffers: 8 layers
        // fit next to them, one fewer than without slots. A second copy of
        // the weights would leave room for 4.
        assert_eq!(s.layers("big"), 8);
        // MLX has no batch scheduler, so its models count one context.
        s.mgr.gpu.as_mut().unwrap().spill = Some(METAL_SPILL);
        s.load_mlx("small-mlx").unwrap();
        assert_eq!(s.mgr.models.read().unwrap()["small-mlx"].gpu_bytes, 416 * MIB);
    }

    #[test]
    fn a_model_past_the_gpu_says_how_many_slots_it_has() {
        let mut s = Setup::with_limits(u64::MAX, 1280 * MIB);
        s.mgr.gpu.as_mut().unwrap().spill = Some(CUDA_SPILL);
        s.mgr.set_batch_slots(8);
        s.load("big").unwrap();
        let err = s.mgr.generate("big", "hi", &GenerateParams::default(), None, |_| true).err().expect("a failure").to_string();
        assert!(err.contains("big needs about 1.4 GB of GPU memory with 8 batch slots of 2048 tokens"), "{err}");
    }

    #[test]
    fn layers_set_by_hand_load_as_asked_when_they_do_not_fit() {
        let s = Setup::new();
        s.load("a").unwrap();
        s.load_with("big", LoadOptions { gpu_layers: Some(999), ..Default::default() }).unwrap();
        // Every other model leaves the GPU for it all the same.
        assert_eq!(s.loaded(), ["big"]);
        assert_eq!(s.layers("big"), 999);
    }

    #[test]
    fn a_model_too_big_for_a_gpu_whose_driver_spills_loads_whole() {
        let mut s = Setup::new();
        s.mgr.gpu.as_mut().unwrap().spill = Some(CUDA_SPILL);
        s.load("a").unwrap();
        s.load("big").unwrap();
        // Every other model leaves the GPU, and the driver keeps what doesn't
        // fit in system RAM.
        assert_eq!(s.loaded(), ["big"]);
        assert_eq!(s.layers("big"), 999);
    }

    #[test]
    fn a_request_on_a_model_loaded_past_the_gpu_says_why_when_it_fails() {
        // The driver spills at load, but no request's context fits next to
        // the weights.
        let mut s = Setup::with_limits(u64::MAX, 1280 * MIB);
        s.mgr.gpu.as_mut().unwrap().spill = Some(CUDA_SPILL);
        s.load("big").unwrap();
        let err = s.mgr.generate("big", "hi", &GenerateParams::default(), None, |_| true).err().expect("a failure").to_string();
        assert!(err.contains("failed to create context"), "{err}");
        assert!(err.contains("big needs about 1.3 GB of GPU memory with a 2048-token context"), "{err}");
        // A model that fit has nothing to add to its errors.
        let mut s = Setup::with_limits(u64::MAX, 0);
        s.mgr.gpu.as_mut().unwrap().spill = Some(CUDA_SPILL);
        s.load("a").unwrap();
        let err = s.mgr.generate("a", "hi", &GenerateParams::default(), None, |_| true).err().expect("a failure").to_string();
        assert_eq!(err, "failed to create context: null reference from llama.cpp");
    }

    #[test]
    fn an_mlx_model_that_cant_fit_beside_one_of_a_higher_priority_fails() {
        // As on a Mac, where macOS pages past Metal's limit.
        let mut s = Setup::new();
        s.mgr.gpu.as_mut().unwrap().spill = Some(METAL_SPILL);
        s.load_with("a", LoadOptions { priority: EvictionPriority::High, ..Default::default() }).unwrap();
        // 416 MB fit in the 564 a leaves, whole.
        s.load_mlx("small-mlx").unwrap();
        assert_eq!(s.layers("small-mlx"), 999);
        // 1316 MB don't, and MLX can't move layers to the CPU.
        let err = s.load_mlx("big-mlx").unwrap_err().to_string();
        assert!(err.contains("big-mlx needs about 1.3 GB of GPU memory"), "{err}");
        assert!(err.contains("next to models of higher priority (a)"), "{err}");
        assert!(err.contains("An MLX model runs all of its layers on the GPU"), "{err}");
        assert!(s.loaded().contains(&"a".to_string()));
        // Alone, it loads whole and macOS pages the rest.
        let mut s = Setup::new();
        s.mgr.gpu.as_mut().unwrap().spill = Some(METAL_SPILL);
        s.load_mlx("big-mlx").unwrap();
        assert_eq!(s.layers("big-mlx"), 999);
    }

    #[test]
    fn gpu_layers_on_the_command_line_count_as_set_by_hand() {
        let mut s = Setup::new();
        s.mgr.gpu_layers_set = true;
        s.load("big").unwrap();
        assert_eq!(s.layers("big"), 999);
    }

    #[test]
    fn a_load_past_what_the_gpu_has_says_why_when_it_fails() {
        let s = Setup::failing_above(1280 * MIB);
        let err = s
            .load_with("big", LoadOptions { gpu_layers: Some(999), ..Default::default() })
            .unwrap_err()
            .to_string();
        assert!(err.contains("null result from llama cpp"), "{err}");
        assert!(
            err.contains("big needs about 1.3 GB of GPU memory with a 2048-token context, more than the 1.2 GB the GPU has for models (2.0 GB in all, 0.2 GB of it used by other programs)"),
            "{err}"
        );
        assert!(err.contains("--gpu-layers"), "{err}");
        // With its layers left automatic, it fits instead.
        s.load("big").unwrap();
        assert_eq!(s.layers("big"), 9);
    }

    #[test]
    fn an_automatic_context_keeps_its_size_when_the_model_fills_the_gpu() {
        let mut s = Setup::new();
        s.mgr.default_n_ctx = 0;
        s.load("big").unwrap();
        // 1332 MB at 4,096 tokens with all 10 layers: 9 fit, at that context.
        assert_eq!(s.layers("big"), 9);
        // Loaded past the GPU as set by hand, it keeps that context too.
        s.load_with("big", LoadOptions { gpu_layers: Some(999), ..Default::default() }).unwrap();
        assert_eq!(s.layers("big"), 999);
        let contexts: Vec<u32> = s.loads.lock().unwrap().iter().map(|l| l.n_ctx).collect();
        assert_eq!(contexts, [4096, 4096]);
    }

    #[test]
    fn the_least_recently_used_model_leaves_first() {
        let s = Setup::new();
        s.load("c").unwrap();
        s.load("a").unwrap();
        // c served a request after a loaded.
        *s.mgr.models.read().unwrap()["c"].last_used.write().unwrap() = Instant::now() + Duration::from_secs(1);
        s.load("b").unwrap();
        assert_eq!(s.loaded(), ["b", "c"]);
    }

    #[test]
    fn other_programs_taking_more_of_the_gpu_evict_more() {
        let s = Setup::new();
        s.load("a").unwrap();
        // Another program takes 744 MB more: a and c still fit the budget
        // measured at a's load, but not what the GPU has free now.
        s.gpu.others.store(1000 * MIB, Ordering::SeqCst);
        s.load("c").unwrap();
        assert_eq!(s.loaded(), ["c"]);
    }

    #[test]
    fn a_model_other_programs_leave_too_little_room_for_gets_the_layers_that_fit_there() {
        let s = Setup::new();
        s.load("a").unwrap();
        // Another program takes so much that c fits only in part, even once a
        // is gone: 236 MB free for models, 5 of its 10 layers.
        s.gpu.others.store(1300 * MIB, Ordering::SeqCst);
        s.load("c").unwrap();
        assert_eq!(s.loaded(), ["c"]);
        assert_eq!(s.layers("c"), 5);
    }

    #[test]
    fn other_programs_are_measured_again_once_the_gpu_is_empty() {
        let s = Setup::new();
        s.gpu.others.store(1300 * MIB, Ordering::SeqCst);
        s.load("a").unwrap();
        // 236 MB for models: 3 of a's 10 layers.
        assert_eq!(s.layers("a"), 3);
    }

    #[test]
    fn a_model_kept_on_the_cpu_leaves_the_gpu_alone() {
        let s = Setup::new();
        s.load("a").unwrap();
        s.load_with("b", LoadOptions { gpu_layers: Some(0), ..Default::default() }).unwrap();
        assert_eq!(s.loaded(), ["a", "b"]);
        assert_eq!(s.mgr.models.read().unwrap()["b"].gpu_bytes, 0);
    }

    #[test]
    fn an_auto_sized_context_gets_what_the_gpu_has_left() {
        let mut s = Setup::new();
        s.mgr.default_n_ctx = 0;
        s.load("a").unwrap();
        s.load("c").unwrap();
        // a gets the whole 1280 MB; c what a's 716 MB leave of it. (RAM
        // available for the test is more than either.)
        let budgets: Vec<u64> = s.loads.lock().unwrap().iter().map(|l| l.budget).collect();
        assert_eq!(budgets, [1280 * MIB, 564 * MIB]);
    }

    #[test]
    fn a_model_running_a_request_is_not_idle() {
        let s = Setup::new();
        s.load("c").unwrap();
        s.load("a").unwrap();
        // c started a request long before a loaded, and is still running it.
        let request = s.mgr.begin_use("c");
        *s.mgr.models.read().unwrap()["c"].last_used.write().unwrap() = t(1);
        s.load("b").unwrap();
        assert_eq!(s.loaded(), ["b", "c"]);
        drop(request);
    }

    #[test]
    fn a_request_stamps_its_end_as_well_as_its_start() {
        let s = Setup::new();
        s.load("c").unwrap();
        s.load("a").unwrap();
        // c's request started long before a loaded, and ends after.
        s.mgr
            .generate("c", "hi", &GenerateParams::default(), None, |_| {
                *s.mgr.models.read().unwrap()["c"].last_used.write().unwrap() = t(1);
                true
            })
            .unwrap();
        s.load("b").unwrap();
        assert_eq!(s.loaded(), ["b", "c"]);
    }

    #[test]
    fn without_a_discrete_gpu_nothing_changes() {
        let dir = tempfile::tempdir().unwrap();
        let gpu = FakeGpu::new(2048 * MIB, 0);
        let weights = HashMap::from([("a.gguf", A), ("big.gguf", BIG)]);
        let backend = GpuBackend { name: "llamacpp", gpu, weights, loads: Arc::default(), fails_above: u64::MAX, requests_fail_above: u64::MAX };
        let mut mgr = ModelManager::with_backends(vec![Box::new(backend)], 0);
        mgr.default_gpu_layers = 999;
        for name in ["a", "big"] {
            let path = dir.path().join(format!("{name}.gguf"));
            std::fs::write(&path, b"GGUF").unwrap();
            mgr.load_model_with_options(name, &path, LoadOptions::default()).unwrap();
        }
        assert!(mgr.is_loaded("a") && mgr.is_loaded("big"));
    }

    fn t(secs: u64) -> Instant {
        let base = Instant::now();
        base.checked_sub(Duration::from_secs(1_000)).unwrap_or(base) + Duration::from_secs(secs)
    }

    #[test]
    fn evictions_stop_once_the_model_fits() {
        let residents = [
            ("old", 500, EvictionPriority::Normal, t(1)),
            ("newer", 500, EvictionPriority::Normal, t(2)),
            ("newest", 500, EvictionPriority::Normal, t(3)),
        ];
        let normal = EvictionPriority::Normal;
        assert!(gpu_evictions(2000, 500, normal, residents).is_empty());
        assert_eq!(gpu_evictions(1500, 500, normal, residents), ["old"]);
        assert_eq!(gpu_evictions(1200, 500, normal, residents), ["old", "newer"]);
    }

    #[test]
    fn evictions_take_low_priority_first_and_high_last() {
        let residents = [
            ("high_old", 500, EvictionPriority::High, t(1)),
            ("normal", 500, EvictionPriority::Normal, t(2)),
            ("low_recent", 500, EvictionPriority::Low, t(3)),
        ];
        assert_eq!(gpu_evictions(1000, 500, EvictionPriority::High, residents), ["low_recent", "normal"]);
        assert_eq!(gpu_evictions(500, 500, EvictionPriority::High, residents), ["low_recent", "normal", "high_old"]);
    }

    #[test]
    fn a_load_evicts_no_model_of_a_higher_priority() {
        let residents = [
            ("high", 500, EvictionPriority::High, t(1)),
            ("normal", 500, EvictionPriority::Normal, t(2)),
            ("low", 500, EvictionPriority::Low, t(3)),
        ];
        assert_eq!(gpu_evictions(500, 500, EvictionPriority::Normal, residents), ["low", "normal"]);
        assert_eq!(gpu_evictions(500, 500, EvictionPriority::Low, residents), ["low"]);
    }

    #[test]
    fn a_model_next_to_one_of_a_higher_priority_gets_the_layers_that_fit_beside_it() {
        let s = Setup::new();
        s.load_with("a", LoadOptions { priority: EvictionPriority::High, ..Default::default() }).unwrap();
        s.load("b").unwrap();
        // a's 716 MB stay: b gets 9 of its 10 layers in the 564 MB left.
        assert_eq!(s.loaded(), ["a", "b"]);
        assert_eq!(s.layers("a"), 999);
        assert_eq!(s.layers("b"), 9);
        // A load of a's priority evicts it as before.
        s.load_with("c", LoadOptions { priority: EvictionPriority::High, ..Default::default() }).unwrap();
        assert!(s.loaded().contains(&"c".to_string()));
    }

    #[test]
    fn a_model_next_to_one_of_a_higher_priority_does_not_spill_into_it() {
        let mut s = Setup::new();
        s.mgr.gpu.as_mut().unwrap().spill = Some(CUDA_SPILL);
        s.load_with("a", LoadOptions { priority: EvictionPriority::High, ..Default::default() }).unwrap();
        s.load("big").unwrap();
        // Where the driver spills, big alone would load whole; next to a, it
        // gets what a leaves: 4 of its 10 layers in 564 MB.
        assert_eq!(s.loaded(), ["a", "big"]);
        assert_eq!(s.layers("big"), 4);
    }
}
