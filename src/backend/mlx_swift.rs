// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Rust FFI wrapper for the `MlxBridge` Swift static library.
//!
//! Mirrors the `Engine::generate` signature so the two backends are
//! drop-in substitutes for each other. Compiled only on
//! `aarch64-apple-darwin` with `--features mlx`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

use crate::engine::streaming::{GenerateParams, GenerateResult};
use crate::engine::tools::{ToolChoice, ToolSpec};
use super::traits::{BackendLoadParams, BackendModel, EmbedResult, InferenceBackend};
use crate::scheduler::gpu_budget::GpuShape;

// ---------------------------------------------------------------------------
// Raw C declarations (matches mlx_bridge.h)
// ---------------------------------------------------------------------------

// Opaque model handle — never dereferenced on the Rust side.
enum MlxModelHandle {}

unsafe extern "C" {
    fn mlx_model_load(model_path: *const c_char) -> *mut MlxModelHandle;
    fn mlx_model_free(handle: *mut MlxModelHandle);

    // The three generate calls return the number of tokens sampled, stop token
    // excluded, or -1 on error. Report that count as completion_tokens, never
    // the number of callback chunks: a token that does not complete a codepoint
    // yields no chunk, so counting chunks under-reports the budget spent and
    // `GenerateResult::finish_reason` reads a real cap hit as "stop" (#81). Each writes the
    // prompt's token count to `prompt_tokens` once it has one. `mlx_chat_generate` also
    // calls `reply_done` with both counts once the reply is complete, before it saves the
    // chat to its prompt cache, and returns only after that save.
    fn mlx_generate(
        handle:        *mut MlxModelHandle,
        prompt:        *const c_char,
        max_tokens:    u32,
        temperature:   f32,
        top_p:         f32,
        seed:          u32,
        callback:      unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int,
        callback_ctx:  *mut c_void,
        prompt_tokens: *mut u32,
    ) -> i32;

    fn mlx_chat_generate(
        handle:        *mut MlxModelHandle,
        messages_json: *const c_char,
        tools_json:    *const c_char,
        max_tokens:    u32,
        temperature:   f32,
        top_p:         f32,
        seed:          u32,
        callback:      unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int,
        callback_ctx:  *mut c_void,
        prompt_tokens: *mut u32,
        reply_done:    Option<unsafe extern "C" fn(i32, u32, u32, *mut c_void)>,
    ) -> i32;

    fn mlx_chat_generate_vision(
        handle:        *mut MlxModelHandle,
        messages_json: *const c_char,
        image_path:    *const c_char,
        max_tokens:    u32,
        temperature:   f32,
        top_p:         f32,
        seed:          u32,
        callback:      unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int,
        callback_ctx:  *mut c_void,
        prompt_tokens: *mut u32,
    ) -> i32;

    fn mlx_model_is_vlm(handle: *mut MlxModelHandle) -> i32;

    fn mlx_apply_chat_template(
        handle:        *mut MlxModelHandle,
        messages_json: *const c_char,
        tools_json:    *const c_char,
    ) -> *const c_char;

    fn mlx_free_string(s: *const c_char);

    fn mlx_embed(
        handle:   *mut MlxModelHandle,
        text:     *const c_char,
        out_data: *mut *mut f32,
        out_len:  *mut i32,
    ) -> i32;

    fn mlx_free_floats(data: *mut f32);

    fn mlx_set_cache_budgets(ram_bytes: u64, disk_bytes: u64);

    // 0 on success, -1 (setting unchanged) for a name mlx-swift-lm doesn't
    // know. NULL clears the scheme.
    fn mlx_set_kv_scheme(scheme: *const c_char) -> i32;
}

// ---------------------------------------------------------------------------
// The Metal library
// ---------------------------------------------------------------------------

static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mlx.metallib"));

/// The Metal library that holds MLX's GPU kernels (`mlx.metallib`), as built
/// into this binary.
///
/// MLX loads it from next to the running executable, or from `Resources/`
/// beside it. `ModelManager::new` writes this copy next to the executable when
/// the file there is missing or a different size, and leaves MLX out when it
/// can't, as in a read-only app bundle. An app that embeds spindll can write
/// these bytes into its bundle when it packages itself, instead of copying
/// `mlx.metallib` out of Cargo's target directory, which holds it next to the
/// binary only while `build.build-dir` is left at its default.
pub fn metallib() -> &'static [u8] {
    METALLIB
}

// ---------------------------------------------------------------------------
// Cache budget configuration
// ---------------------------------------------------------------------------

/// Configure the MLX prompt cache's RAM and disk byte budgets. Should be called
/// once before any MLX models are loaded — the disk tier reads `disk_bytes` on
/// first access, and each loaded model's RAM cache reads `ram_bytes` at the
/// time the model is constructed. Pass `0` for either tier to disable it.
pub fn set_cache_budgets(ram_bytes: u64, disk_bytes: u64) {
    // Safety: setter is a thin write to two module-level globals on the Swift
    // side. We expect this to be called once at startup, before any concurrent
    // model loads or chat requests, so no synchronisation is needed.
    unsafe { mlx_set_cache_budgets(ram_bytes, disk_bytes) }
}

/// Choose the KV cache compression scheme MLX generation uses, e.g.
/// `"turbo8v3"` (TurboQuant: 8-bit keys, 3-bit values), or `None` for the
/// default f16 cache. The bridge checks the name against mlx-swift-lm's own
/// list, so whatever the pinned version supports is accepted. Call once at
/// startup, before any MLX model is loaded: each model's prompt-cache
/// namespace is fixed at load time.
pub fn set_kv_scheme(scheme: Option<&str>) -> anyhow::Result<()> {
    let Some(scheme) = scheme else {
        // Safety: NULL is the documented "clear" value.
        unsafe { mlx_set_kv_scheme(std::ptr::null()) };
        return Ok(());
    };
    let c = CString::new(scheme)
        .map_err(|_| anyhow::anyhow!("KV cache scheme contains a NUL byte"))?;
    // Safety: `c` outlives the call, and the bridge copies the string.
    match unsafe { mlx_set_kv_scheme(c.as_ptr()) } {
        0 => Ok(()),
        _ => anyhow::bail!(
            "unknown KV cache scheme {scheme:?} (try turbo8v3, turbo0v4, turbo4 or affine8)"
        ),
    }
}

// ---------------------------------------------------------------------------
// Token callback — bridges from the Swift Task thread into a Rust channel
// ---------------------------------------------------------------------------

/// What the bridge sends back: text chunks, then, from `mlx_chat_generate`, the
/// reply's counts once it is complete.
enum Chunk {
    Text(String),
    Done(ReplyCounts),
}

/// A complete chat reply's counts, as `mlx_chat_generate` reports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReplyCounts {
    generated: i32,
    prompt_tokens: u32,
    /// Prompt tokens the prompt cache supplied, so the model didn't read them.
    cached_tokens: u32,
}

struct TokenSender {
    tx: mpsc::SyncSender<Chunk>,
    /// Set by the receiving side to stop generation. Unlike dropping the
    /// receiver, it leaves the channel open for the `Done` that follows.
    stop: Arc<AtomicBool>,
}

impl TokenSender {
    fn new(capacity: usize) -> (Box<Self>, mpsc::Receiver<Chunk>, Arc<AtomicBool>) {
        let (tx, rx) = mpsc::sync_channel(capacity);
        let stop = Arc::new(AtomicBool::new(false));
        (Box::new(TokenSender { tx, stop: Arc::clone(&stop) }), rx, stop)
    }
}

unsafe extern "C" fn token_callback(token: *const c_char, ctx: *mut c_void) -> c_int {
    let sender = unsafe { &*(ctx as *const TokenSender) };
    if token.is_null() || sender.stop.load(Ordering::Relaxed) {
        return 0;
    }
    let s = unsafe { CStr::from_ptr(token) }.to_string_lossy().into_owned();
    if sender.tx.send(Chunk::Text(s)).is_err() { 0 } else { 1 }
}

unsafe extern "C" fn reply_done_callback(
    generated: i32,
    prompt_tokens: u32,
    cached_tokens: u32,
    ctx: *mut c_void,
) {
    let sender = unsafe { &*(ctx as *const TokenSender) };
    let _ = sender.tx.send(Chunk::Done(ReplyCounts { generated, prompt_tokens, cached_tokens }));
}

/// Hands each text chunk to `on_token` until the bridge reports the reply
/// done, or until its thread ends without doing so. `on_token` returning false
/// stops generation; the chunks still arriving are dropped. Returns the done
/// counts, if any came.
fn drain_chunks(
    rx: &mpsc::Receiver<Chunk>,
    stop: &AtomicBool,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Option<ReplyCounts> {
    for chunk in rx {
        match chunk {
            Chunk::Text(text) => {
                // A token can decode to no new text; such chunks carry nothing.
                if text.is_empty() || stop.load(Ordering::Relaxed) {
                    continue;
                }
                if !on_token(&text) {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            Chunk::Done(counts) => return Some(counts),
        }
    }
    None
}

/// Encode active tool specs as an OpenAI JSON array `CString` for the Swift
/// bridge's `applyChatTemplate(messages:tools:)`. `None` (→ null pointer) when
/// tools are inactive: empty specs or `tool_choice` = [`ToolChoice::None`].
fn encode_tools(tools: &[ToolSpec], tool_choice: &ToolChoice) -> Option<CString> {
    if tools.is_empty() || matches!(tool_choice, ToolChoice::None) {
        return None;
    }
    let json = crate::engine::tools::tools_to_oai_json(tools)?;
    CString::new(json).ok()
}

// ---------------------------------------------------------------------------
// InferenceBackend — factory for loading MLX models
// ---------------------------------------------------------------------------

pub struct MlxBackend;

/// The bytes of a model directory's safetensors files: its weights.
fn safetensors_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .ok()
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|ext| ext == "safetensors"))
                .filter_map(|e| std::fs::metadata(e.path()).ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

impl InferenceBackend for MlxBackend {
    /// Read from `config.json` and the weights' size, without loading.
    fn gpu_shape(&self, path: &Path, _mmproj_path: Option<&Path>) -> Option<GpuShape> {
        let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).ok()?).ok()?;
        Some(GpuShape::from_mlx(&config, safetensors_bytes(path)))
    }

    fn load_model(
        &self,
        path: &Path,
        params: BackendLoadParams,
    ) -> anyhow::Result<Box<dyn BackendModel>> {
        let mut engine = MlxSwiftEngine::load(path)?;

        // Bookkeeping clamp -- TokenIterator handles ctx dynamically, but
        // n_ctx() drives KV-aware eviction in total_loaded_bytes.
        if params.n_ctx > 0 && params.n_ctx < engine.model_n_ctx {
            engine.model_n_ctx = params.n_ctx;
        }

        tracing::info!(
            n_ctx = engine.model_n_ctx,
            size_bytes = engine.model_size_bytes,
            kv_bytes_per_token = engine.kv_bytes_per_token,
            "MLX model loaded"
        );
        Ok(Box::new(engine))
    }

    fn name(&self) -> &str {
        "mlx"
    }
}

// ---------------------------------------------------------------------------
// Safe wrapper
// ---------------------------------------------------------------------------

/// MLX inference engine backed by `mlx-swift-lm` via a Swift static library.
///
/// Supports any architecture that `mlx-swift-lm` ships (Llama, Mistral,
/// Phi, Gemma, Qwen, DeepSeek, …). The model directory must be in
/// HuggingFace MLX Community format (safetensors + `config.json`).
pub struct MlxSwiftEngine {
    handle: *mut MlxModelHandle,
    pub model_n_ctx: u32,
    pub model_size_bytes: u64,
    /// Per-token KV bytes from config.json. 0 if config incomplete.
    pub kv_bytes_per_token: u64,
    /// True if the model was loaded as a VLM (supports vision input).
    pub is_vlm: bool,
    /// The thread still saving the last chat to the bridge's prompt cache after
    /// its reply ended. Every call into the bridge, and dropping the engine,
    /// waits for it first.
    pending_save: Mutex<Option<JoinHandle<(i32, u32)>>>,
}

// The handle is an opaque pointer managed by Swift ARC; it is never aliased.
unsafe impl Send for MlxSwiftEngine {}
unsafe impl Sync for MlxSwiftEngine {}

impl MlxSwiftEngine {
    /// Load a model from a local MLX-format directory.
    pub fn load(model_path: &Path) -> anyhow::Result<Self> {
        let path_str = model_path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("model path is not valid UTF-8"))?;
        let c_path = CString::new(path_str)?;

        let handle = unsafe { mlx_model_load(c_path.as_ptr()) };
        if handle.is_null() {
            anyhow::bail!("mlx_model_load returned NULL for {:?}", model_path);
        }

        let config: Option<serde_json::Value> = std::fs::read_to_string(model_path.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());

        let model_n_ctx = config
            .as_ref()
            .and_then(|v| v.get("max_position_embeddings")?.as_u64())
            .unwrap_or(4096) as u32;

        let kv_bytes_per_token = config
            .as_ref()
            .map(crate::model_store::download::kv_bpt_from_mlx_config)
            .unwrap_or(0);

        let model_size_bytes = safetensors_bytes(model_path);

        let is_vlm = unsafe { mlx_model_is_vlm(handle) } != 0;

        Ok(Self {
            handle,
            model_n_ctx,
            model_size_bytes,
            kv_bytes_per_token,
            is_vlm,
            pending_save: Mutex::new(None),
        })
    }

    /// Waits until the bridge has saved the last chat, whose reply ended before
    /// the save (see `pending_save`). The lock is held across the join, so a
    /// second caller waits here too rather than finding nothing pending and
    /// reaching the bridge mid-save.
    fn wait_for_save(&self) {
        let mut pending = self.pending_save.lock().unwrap_or_else(|e| e.into_inner());
        let Some(join) = pending.take() else { return };
        match join.join() {
            Ok((code, _)) if code < 0 => {
                tracing::warn!(code, "the MLX bridge failed after a chat's reply ended");
            }
            Ok(_) => {}
            Err(_) => tracing::warn!("the MLX thread saving a chat's cache panicked"),
        }
    }

    /// Apply the model's chat template and generate in one FFI call, avoiding
    /// the decode → encode round-trip that the two-call path incurs.
    fn chat_generate_dyn(
        &self,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        self.wait_for_save();
        let json: Vec<serde_json::Value> = messages
            .iter()
            .map(|(role, content)| serde_json::json!({ "role": role, "content": content }))
            .collect();
        let json_str = serde_json::to_string(&json)
            .map_err(|e| anyhow::anyhow!("failed to encode chat messages: {e}"))?;
        let c_json = CString::new(json_str)?;
        // Active tools, encoded as the OpenAI JSON array for swift-transformers'
        // `applyChatTemplate(messages:tools:)`; null when tools are off.
        let c_tools = encode_tools(tools, tool_choice);

        let (sender, rx, stop) = TokenSender::new(64);

        let handle_addr: usize = self.handle as usize;
        let sender_addr: usize = Box::into_raw(sender) as usize;

        let max_tok = params.max_tokens;
        let temp    = params.temperature;
        let top_p   = params.top_p;
        let seed    = params.seed;

        let join = std::thread::spawn(move || {
            let h = handle_addr as *mut MlxModelHandle;
            let s = sender_addr as *mut TokenSender;
            let tools_ptr = c_tools.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            let mut prompt_tokens = 0u32;
            let result = unsafe {
                mlx_chat_generate(
                    h,
                    c_json.as_ptr(),
                    tools_ptr,
                    max_tok,
                    temp,
                    top_p,
                    seed,
                    token_callback,
                    s as *mut c_void,
                    &mut prompt_tokens,
                    Some(reply_done_callback),
                )
            };
            drop(unsafe { Box::from_raw(s) });
            (result, prompt_tokens)
        });

        // Chunks only drive `on_token`; usage takes the bridge's sampled count.
        let done = drain_chunks(&rx, &stop, on_token);
        drop(rx);

        let (raw_result, prompt_tokens, cached_tokens) = match done {
            // The reply is complete while the bridge goes on to save the chat
            // to its prompt cache: that is left to its thread, which the next
            // call into the bridge waits for.
            Some(counts) => {
                *self.pending_save.lock().unwrap_or_else(|e| e.into_inner()) = Some(join);
                (counts.generated, counts.prompt_tokens, counts.cached_tokens)
            }
            // No done signal: the bridge failed before the reply was complete.
            None => {
                let (result, prompt_tokens) = join
                    .join()
                    .map_err(|_| anyhow::anyhow!("MLX chat generation thread panicked"))?;
                (result, prompt_tokens, 0)
            }
        };

        if raw_result < 0 {
            anyhow::bail!(
                "mlx_chat_generate returned error ({}) — check server \
                 logs for [mlx-bridge] diagnostics",
                raw_result,
            );
        }

        Ok(GenerateResult {
            prompt_tokens,
            completion_tokens: raw_result as u32,
            cache_hit: cached_tokens > 0,
            cached_tokens,
        })
    }

    /// Generate tokens from `prompt`, calling `on_token` for each text chunk.
    ///
    /// Return `false` from `on_token` to stop early.
    /// MLX generation runs on a background thread; this call blocks until done.
    pub fn generate(
        &self,
        prompt: &str,
        params: &GenerateParams,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_dyn(prompt, params, &mut on_token)
    }

    fn generate_dyn(
        &self,
        prompt: &str,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        self.wait_for_save();
        // No disk KV cache on MLX -- prefill would burn full decode then drop
        // the result. Return zeros so gRPC Prefill is a cheap no-op.
        if params.prefill_only {
            return Ok(GenerateResult {
                prompt_tokens: 0,
                completion_tokens: 0,
                cache_hit: false,
                cached_tokens: 0,
            });
        }

        let c_prompt = CString::new(prompt)?;

        // Bounded channel: Swift callback thread → this thread.
        let (sender, rx, stop) = TokenSender::new(64);

        // Transmit the two pointers as `usize` so the closure captures `Send + Copy`
        // values. We manually assert the safety: both pointers remain valid for the
        // lifetime of the spawned thread (guarded by `join.join()` below).
        let handle_addr: usize = self.handle as usize;
        let sender_addr: usize = Box::into_raw(sender) as usize;

        let max_tok = params.max_tokens;
        let temp    = params.temperature;
        let top_p   = params.top_p;
        let seed    = params.seed;

        // Spawn a thread so `mlx_generate`'s internal DispatchSemaphore.wait()
        // never blocks a Tokio worker thread.
        let join = std::thread::spawn(move || {
            let h = handle_addr as *mut MlxModelHandle;
            let s = sender_addr as *mut TokenSender;

            let mut prompt_tokens = 0u32;
            let result = unsafe {
                mlx_generate(
                    h,
                    c_prompt.as_ptr(),
                    max_tok,
                    temp,
                    top_p,
                    seed,
                    token_callback,
                    s as *mut c_void,
                    &mut prompt_tokens,
                )
            };
            // Drop the sender so the channel closes and the rx loop below ends.
            drop(unsafe { Box::from_raw(s) });
            (result, prompt_tokens)
        });

        // Chunks only drive `on_token`; usage takes the bridge's sampled count.
        drain_chunks(&rx, &stop, on_token);
        drop(rx);

        let (raw_result, prompt_tokens) = join
            .join()
            .map_err(|_| anyhow::anyhow!("MLX generation thread panicked"))?;

        if raw_result < 0 {
            anyhow::bail!("mlx_generate returned error ({})", raw_result);
        }

        Ok(GenerateResult {
            prompt_tokens,
            completion_tokens: raw_result as u32,
            cache_hit:         false,
            cached_tokens: 0,
        })
    }

    /// Vision-aware chat generation: sends messages + image bytes to the Swift
    /// VLM pipeline. The image is attached to the last user message.
    /// Vision-aware chat generation: sends messages + image file path to the
    /// Swift VLM pipeline. The image is attached to the last user message.
    #[cfg(feature = "vision")]
    fn vision_generate_dyn(
        &self,
        messages: &[crate::engine::MultimodalMessage],
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        use crate::engine::ContentPart;
        self.wait_for_save();

        // Build JSON messages (role + content text only — image goes via file path).
        let json: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| {
                let text: String = m.content.iter().filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                }).collect::<String>();
                serde_json::json!({ "role": &m.role, "content": text })
            })
            .collect();
        let json_str = serde_json::to_string(&json)
            .map_err(|e| anyhow::anyhow!("failed to encode chat messages: {e}"))?;
        let c_json = CString::new(json_str)?;

        // MLX VLM FFI takes one image path. Reject >1 (llamacpp handles multi).
        let image_count: usize = messages.iter()
            .flat_map(|m| m.content.iter())
            .filter(|p| matches!(p, ContentPart::ImageBytes { .. }))
            .count();
        if image_count > 1 {
            anyhow::bail!(
                "MLX VLM path supports only one image per request (got {}); \
                 use the llama.cpp backend for multi-image input",
                image_count
            );
        }

        // Per-call temp file + Drop guard: avoids same-PID path races + leaks on panic.
        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
        }
        let tmp_guard: Option<TempFileGuard>;
        let c_image_path: Option<CString> = {
            let image_bytes = messages.iter().find_map(|m| {
                m.content.iter().find_map(|p| match p {
                    ContentPart::ImageBytes { data, media_type } => Some((data, media_type)),
                    _ => None,
                })
            });
            if let Some((data, media_type)) = image_bytes {
                let ext = match media_type.as_deref() {
                    Some("image/jpeg") => "jpg",
                    Some("image/png") => "png",
                    Some("image/gif") => "gif",
                    Some("image/webp") => "webp",
                    _ => "jpg",
                };
                // Unique suffix: pid + counter + nanos.
                static REQ_COUNTER: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let n = REQ_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.subsec_nanos())
                    .unwrap_or(0);
                let path = std::env::temp_dir().join(format!(
                    "spindll_vlm_{}_{}_{:x}.{ext}",
                    std::process::id(), n, nanos,
                ));
                std::fs::write(&path, data)
                    .map_err(|e| anyhow::anyhow!("failed to write temp image: {e}"))?;
                let path_str = path.to_str()
                    .ok_or_else(|| anyhow::anyhow!("temp path not UTF-8"))?
                    .to_string();
                tmp_guard = Some(TempFileGuard(path));
                Some(CString::new(path_str)?)
            } else {
                tmp_guard = None;
                None
            }
        };

        let (sender, rx, stop) = TokenSender::new(64);

        let handle_addr: usize = self.handle as usize;
        let sender_addr: usize = Box::into_raw(sender) as usize;

        let max_tok = params.max_tokens;
        let temp    = params.temperature;
        let top_p   = params.top_p;
        let seed    = params.seed;

        let join = std::thread::spawn(move || {
            let h = handle_addr as *mut MlxModelHandle;
            let s = sender_addr as *mut TokenSender;
            let img_ptr = c_image_path.as_ref()
                .map(|p| p.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut prompt_tokens = 0u32;
            let result = unsafe {
                mlx_chat_generate_vision(
                    h,
                    c_json.as_ptr(),
                    img_ptr,
                    max_tok,
                    temp,
                    top_p,
                    seed,
                    token_callback,
                    s as *mut c_void,
                    &mut prompt_tokens,
                )
            };
            drop(unsafe { Box::from_raw(s) });
            (result, prompt_tokens)
        });

        // Chunks only drive `on_token`; usage takes the bridge's sampled count.
        drain_chunks(&rx, &stop, on_token);
        drop(rx);

        let (raw_result, prompt_tokens) = join
            .join()
            .map_err(|_| anyhow::anyhow!("MLX vision generation thread panicked"))?;

        drop(tmp_guard);

        if raw_result < 0 {
            anyhow::bail!(
                "mlx_chat_generate_vision returned error ({}) — check server \
                 logs for [mlx-bridge] diagnostics",
                raw_result,
            );
        }

        Ok(GenerateResult {
            prompt_tokens,
            completion_tokens: raw_result as u32,
            cache_hit: false,
            cached_tokens: 0,
        })
    }
}

impl BackendModel for MlxSwiftEngine {
    fn generate(
        &self,
        prompt: &str,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_dyn(prompt, params, on_token)
    }

    fn generate_chat(
        &self,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        // MLX has no disk KV cache; prefill is a cheap no-op.
        if params.prefill_only {
            return Ok(GenerateResult { prompt_tokens: 0, completion_tokens: 0, cache_hit: false, cached_tokens: 0 });
        }
        self.chat_generate_dyn(messages, tools, tool_choice, params, on_token)
    }

    fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        tools: &[ToolSpec],
        tool_choice: &ToolChoice,
    ) -> anyhow::Result<String> {
        self.wait_for_save();
        // Encode messages as JSON for the Swift bridge. swift-transformers'
        // applyChatTemplate(messages:tools:) takes [[String: String]] — the same
        // {role, content} shape the OpenAI/HF ecosystem uses everywhere.
        let json: Vec<serde_json::Value> = messages
            .iter()
            .map(|(role, content)| {
                serde_json::json!({ "role": role, "content": content })
            })
            .collect();
        let json_str = serde_json::to_string(&json)
            .map_err(|e| anyhow::anyhow!("failed to encode chat messages: {e}"))?;
        let c_json = CString::new(json_str)?;
        // Active tools as the OpenAI JSON array (null pointer when off).
        let c_tools = encode_tools(tools, tool_choice);
        let tools_ptr = c_tools.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());

        let raw = unsafe { mlx_apply_chat_template(self.handle, c_json.as_ptr(), tools_ptr) };
        if raw.is_null() {
            anyhow::bail!(
                "MLX tokenizer returned no chat template — model may lack \
                 tokenizer_config.json with a `chat_template` field"
            );
        }

        // Copy the Swift-allocated string into Rust ownership, then hand the
        // original pointer back to Swift for deallocation.
        let rendered = unsafe { CStr::from_ptr(raw) }
            .to_string_lossy()
            .into_owned();
        unsafe { mlx_free_string(raw) };

        Ok(rendered)
    }

    fn n_ctx(&self) -> u32 {
        self.model_n_ctx
    }

    fn size_bytes(&self) -> u64 {
        self.model_size_bytes
    }

    fn kv_bytes_per_token(&self) -> u64 {
        self.kv_bytes_per_token
    }

    fn embed(&self, text: &str) -> anyhow::Result<EmbedResult> {
        self.wait_for_save();
        let c_text = CString::new(text)?;
        let handle_addr: usize = self.handle as usize;

        let join = std::thread::spawn(move || {
            let h = handle_addr as *mut MlxModelHandle;
            let mut data_ptr: *mut f32 = std::ptr::null_mut();
            let mut len: i32 = 0;

            let result = unsafe {
                mlx_embed(h, c_text.as_ptr(), &mut data_ptr, &mut len)
            };

            if result < 0 || data_ptr.is_null() || len <= 0 {
                return Err(anyhow::anyhow!("mlx_embed failed ({})", result));
            }

            let embedding = unsafe {
                std::slice::from_raw_parts(data_ptr, len as usize)
            }.to_vec();

            unsafe { mlx_free_floats(data_ptr) };

            Ok(EmbedResult {
                embedding,
                prompt_tokens: result as u32,
            })
        });

        join.join()
            .map_err(|_| anyhow::anyhow!("MLX embed thread panicked"))?
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    #[cfg(feature = "vision")]
    fn supports_vision(&self) -> bool {
        self.is_vlm
    }

    #[cfg(feature = "vision")]
    fn generate_multimodal(
        &self,
        messages: &[crate::engine::MultimodalMessage],
        params: &GenerateParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> anyhow::Result<GenerateResult> {
        if !self.is_vlm {
            anyhow::bail!("model was loaded as text-only (LLM), not a vision model (VLM)");
        }
        self.vision_generate_dyn(messages, params, on_token)
    }
}

impl Drop for MlxSwiftEngine {
    fn drop(&mut self) {
        // The bridge may still be saving the last chat with this handle.
        self.wait_for_save();
        unsafe { mlx_model_free(self.handle) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test owns the process-wide scheme, so parallel tests never race on
    // it; it clears the setting on the way out.
    #[test]
    fn kv_scheme_takes_upstream_names_and_rejects_the_rest() {
        for name in ["turbo8v3", "turbo0v4", "turbo4", "affine8"] {
            assert!(set_kv_scheme(Some(name)).is_ok(), "{name} should be accepted");
        }

        let err = set_kv_scheme(Some("turbo9v9")).unwrap_err().to_string();
        assert!(err.contains("turbo9v9"), "error should name the scheme: {err}");
        assert!(set_kv_scheme(Some("turbo\08v3")).is_err(), "interior NUL must be refused");

        assert!(set_kv_scheme(None).is_ok());
    }

    /// A freed MLX model gives its memory back, as Metal counts it. MLX keeps
    /// freed buffers in a cache, which held all of gemma-3-1b's 718 MiB after
    /// its model was freed until the bridge cleared it.
    #[test]
    #[ignore] // requires a downloaded MLX model: SPINDLL_MLX_MODEL=<dir> cargo test -- --ignored
    fn a_freed_mlx_model_gives_its_memory_back() {
        let path = std::env::var("SPINDLL_MLX_MODEL").expect("set SPINDLL_MLX_MODEL to an MLX model directory");
        // MLX looks for its kernels next to the running binary, which for a
        // test is target/<profile>/deps.
        let sidecar = std::env::current_exe().expect("the test binary's path").with_file_name("mlx.metallib");
        if !sidecar.exists() {
            std::fs::write(&sidecar, metallib()).expect("writing mlx.metallib");
        }
        // What the process holds on the Metal device, as llama.cpp reads it:
        // MLX's arrays count in it too.
        let used = || -> u64 {
            llama_cpp_2::list_llama_ggml_backend_devices()
                .iter()
                .filter(|d| d.device_type == llama_cpp_2::LlamaBackendDeviceType::Gpu)
                .map(|d| (d.memory_total - d.memory_free) as u64)
                .sum()
        };
        let before = used();
        let engine = MlxSwiftEngine::load(Path::new(&path)).expect("the model loads");
        let weights = engine.model_size_bytes;
        let loaded = used();
        let params = GenerateParams { max_tokens: 32, temperature: 0.0, ..Default::default() };
        let messages = [("user".to_string(), "Name three colours.".to_string())];
        engine.generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |_| true).expect("chat generates");
        drop(engine);
        let freed = used();
        assert!(loaded - before >= weights * 9 / 10, "{} MiB on the GPU for {} MiB of weights", (loaded - before) >> 20, weights >> 20);
        assert!(freed <= before + (16 << 20), "{} MiB still on the GPU after the model was freed", (freed - before) >> 20);
    }

    /// The MLX model for the ignored tests below: any small chat model, such
    /// as mlx-community/Qwen2.5-0.5B-Instruct-4bit, named by SPINDLL_MLX_MODEL.
    fn test_model() -> MlxSwiftEngine {
        let path = std::env::var("SPINDLL_MLX_MODEL")
            .expect("set SPINDLL_MLX_MODEL to an MLX model directory");
        // MLX looks for its kernels next to the running binary, which for a
        // test is target/<profile>/deps; ModelManager::new would put them there.
        let exe = std::env::current_exe().expect("the test binary's path");
        let sidecar = exe.with_file_name("mlx.metallib");
        if !sidecar.exists() {
            std::fs::write(&sidecar, metallib()).expect("writing mlx.metallib");
        }
        MlxSwiftEngine::load(Path::new(&path)).expect("the model loads")
    }

    #[test]
    #[ignore] // requires a downloaded MLX model: SPINDLL_MLX_MODEL=<dir> cargo test -- --ignored
    fn generate_calls_report_the_prompts_token_count() {
        let engine = test_model();
        let params = GenerateParams { max_tokens: 4, temperature: 0.0, ..Default::default() };
        let ask = |text: &str| {
            let messages = [("user".to_string(), text.to_string())];
            engine
                .generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |_| true)
                .expect("chat generates")
        };
        let short = ask("Hi.");
        let long = ask("Hi. Name the capital of France, then the capital of Italy.");
        assert!(short.prompt_tokens > 0, "a chat reported no prompt tokens");
        assert!(
            long.prompt_tokens > short.prompt_tokens,
            "a longer question counted {} tokens, the short one {}",
            long.prompt_tokens,
            short.prompt_tokens,
        );
        let raw = engine.generate("The capital of France is", &params, |_| true).expect("generates");
        assert!(raw.prompt_tokens >= 4, "a raw prompt counted {} tokens", raw.prompt_tokens);
    }

    /// The GPU budget counts on Metal's numbers, as llama.cpp reads them, to
    /// see an MLX model's memory, and to see it go when the model is freed.
    /// MLX keeps freed buffers in a cache, which held all of gemma-3-1b's
    /// 718 MiB after its model was freed until the bridge cleared it.
    #[test]
    #[ignore] // requires a downloaded MLX model: SPINDLL_MLX_MODEL=<dir> cargo test -- --ignored
    fn an_mlx_model_shows_in_metals_memory_until_it_is_freed() {
        let used = || {
            let m = crate::backend::llamacpp::gpu_memory();
            m.total - m.free
        };
        let before = used();
        let engine = test_model();
        let weights = engine.model_size_bytes;
        let loaded = used();
        let params = GenerateParams { max_tokens: 32, temperature: 0.0, ..Default::default() };
        let messages = [("user".to_string(), "Name three colours.".to_string())];
        engine.generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |_| true).expect("chat generates");
        drop(engine);
        let freed = used();
        assert!(loaded - before >= weights * 9 / 10, "{} MiB on the GPU for {} MiB of weights", (loaded - before) >> 20, weights >> 20);
        assert!(freed <= before + (16 << 20), "{} MiB still on the GPU after the model was freed", (freed - before) >> 20);
    }

    /// The callbacks as the bridge drives them, on one thread: text, then the
    /// reply's counts, which end the reply even after `on_token` stopped it.
    #[test]
    fn a_reply_ends_at_the_bridges_done_signal_even_when_stopped() {
        let one = CString::new("one").unwrap();
        let two = CString::new(" two").unwrap();

        let (sender, rx, stop) = TokenSender::new(8);
        let ctx = Box::into_raw(sender) as *mut c_void;
        unsafe {
            assert_eq!(token_callback(one.as_ptr(), ctx), 1);
            assert_eq!(token_callback(two.as_ptr(), ctx), 1);
            reply_done_callback(2, 17, 12, ctx);
        }
        let mut seen = Vec::new();
        let done = drain_chunks(&rx, &stop, &mut |t| {
            seen.push(t.to_owned());
            true
        });
        assert_eq!(done, Some(ReplyCounts { generated: 2, prompt_tokens: 17, cached_tokens: 12 }));
        assert_eq!(seen, ["one", " two"]);

        // `on_token` stops at the first chunk: the second is dropped, the
        // counts still come through, and the bridge's next callback is told
        // to stop.
        let (sender, rx, stop) = TokenSender::new(8);
        let stopped = Box::into_raw(sender) as *mut c_void;
        unsafe {
            token_callback(one.as_ptr(), stopped);
            token_callback(two.as_ptr(), stopped);
            reply_done_callback(1, 9, 0, stopped);
        }
        let mut seen = Vec::new();
        let done = drain_chunks(&rx, &stop, &mut |t| {
            seen.push(t.to_owned());
            false
        });
        assert_eq!(done, Some(ReplyCounts { generated: 1, prompt_tokens: 9, cached_tokens: 0 }));
        assert_eq!(seen, ["one"]);
        assert_eq!(unsafe { token_callback(one.as_ptr(), stopped) }, 0, "the bridge wasn't told to stop");

        // A bridge that ends without the signal, as on an error, closes the
        // channel instead.
        let (sender, rx, stop) = TokenSender::new(8);
        let failed = Box::into_raw(sender) as *mut c_void;
        unsafe { token_callback(one.as_ptr(), failed) };
        drop(unsafe { Box::from_raw(failed as *mut TokenSender) });
        assert_eq!(drain_chunks(&rx, &stop, &mut |_| true), None);

        drop(unsafe { Box::from_raw(ctx as *mut TokenSender) });
        drop(unsafe { Box::from_raw(stopped as *mut TokenSender) });
    }

    /// A chat's reply returns before the bridge saves the chat to its prompt
    /// cache, for 5,000 tokens of Llama 3.1 8B a 0.5 to 1.5 s write. The next
    /// turn waits for that save and runs on the saved chat.
    #[test]
    #[ignore] // requires a downloaded MLX model: SPINDLL_MLX_MODEL=<dir> cargo test -- --ignored
    fn a_chat_reply_returns_before_its_cache_is_saved() {
        let engine = test_model();
        let params = GenerateParams { max_tokens: 8, temperature: 0.0, ..Default::default() };
        let mut messages = vec![("user".to_string(), "Name three colours.".to_string())];
        let mut reply = String::new();
        let first = engine
            .generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |t| {
                reply.push_str(t);
                true
            })
            .expect("chat generates");
        assert!(
            first.completion_tokens > 0 && first.prompt_tokens > 0,
            "{} tokens out, {} in",
            first.completion_tokens,
            first.prompt_tokens,
        );
        assert!(
            engine.pending_save.lock().unwrap().is_some(),
            "the reply waited for the bridge to save the chat"
        );

        messages.push(("assistant".to_string(), reply));
        messages.push(("user".to_string(), "And one more?".to_string()));
        let second = engine
            .generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |_| true)
            .expect("the next turn generates after the save");
        assert!(
            second.prompt_tokens > first.prompt_tokens,
            "the second turn counted {} prompt tokens, the first {}",
            second.prompt_tokens,
            first.prompt_tokens,
        );

        // A reply stopped by its caller still returns its counts.
        let long = GenerateParams { max_tokens: 64, ..params.clone() };
        let stopped = engine
            .generate_chat(&messages, &[], &ToolChoice::None, &long, &mut |_| false)
            .expect("a stopped reply returns");
        assert!(
            (1..64).contains(&stopped.completion_tokens),
            "a reply stopped at its first chunk reported {} tokens",
            stopped.completion_tokens,
        );
        // Dropping the engine waits for the last save before freeing the model.
        drop(engine);
    }

    /// A chat's second turn reports the prompt tokens the prompt cache
    /// supplied, as GGUF does, so its usage can say they weren't read again.
    #[test]
    #[ignore] // requires a downloaded MLX model: SPINDLL_MLX_MODEL=<dir> cargo test -- --ignored
    fn a_returning_chat_reports_the_tokens_its_cache_supplied() {
        let engine = test_model();
        let params = GenerateParams { max_tokens: 8, temperature: 0.0, ..Default::default() };
        let mut messages = vec![("user".to_string(), "Name three colours.".to_string())];
        let mut reply = String::new();
        let first = engine
            .generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |t| {
                reply.push_str(t);
                true
            })
            .expect("chat generates");
        assert!(
            !first.cache_hit && first.cached_tokens == 0,
            "a new chat reported {} cached tokens",
            first.cached_tokens,
        );

        messages.push(("assistant".to_string(), reply));
        messages.push(("user".to_string(), "And one more?".to_string()));
        let second = engine
            .generate_chat(&messages, &[], &ToolChoice::None, &params, &mut |_| true)
            .expect("the next turn generates");
        assert!(second.cache_hit, "the second turn reported no cache hit");
        assert!(
            second.cached_tokens >= first.prompt_tokens && second.cached_tokens < second.prompt_tokens,
            "the second turn reported {} of its {} prompt tokens cached, the first turn read {}",
            second.cached_tokens,
            second.prompt_tokens,
            first.prompt_tokens,
        );
    }

    #[test]
    fn metallib_is_a_metal_library() {
        // Every compiled Metal library starts with these four bytes.
        let head = &metallib()[..metallib().len().min(4)];
        assert_eq!(head, b"MTLB", "not a Metal library");
    }
}
