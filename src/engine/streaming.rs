// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::LlamaStateSeqFlags;

use super::kv_cache::{DISK_MIN_TOKENS, DiskConversation, KvCache, load_state_from_disk, save_state_to_disk};
use super::kv_ram_cache::{Found, KvRamCache};
use super::seq_bytes::SeqBytes;
use super::tools::{ToolChoice, ToolSpec};

/// Sampling and generation parameters for a single inference request.
#[derive(Clone)]
pub struct GenerateParams {
    /// Maximum number of tokens to generate.
    pub max_tokens: u32,
    /// Sampling temperature (higher = more random). 0.0 is greedy.
    pub temperature: f32,
    /// Nucleus sampling threshold.
    pub top_p: f32,
    /// Top-K sampling cutoff.
    pub top_k: i32,
    /// RNG seed for reproducible output.
    pub seed: u32,
    /// If `true`, only encode the prompt into the KV cache without generating tokens.
    pub prefill_only: bool,
    /// Optional GBNF grammar constraining generation (llama.cpp backend only).
    /// Set by the tool path under the `grammar` feature to force valid tool-call
    /// output; `None` leaves sampling unconstrained. Ignored without the feature.
    pub grammar: Option<String>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            seed: 42,
            prefill_only: false,
            grammar: None,
        }
    }
}

impl GenerateParams {
    /// Attach a tool-call grammar (under the `grammar` feature) that forces a
    /// syntactically valid tool call when `tool_choice` requires one. A no-op
    /// otherwise, and entirely compiled out without the feature.
    #[cfg_attr(not(feature = "grammar"), allow(unused_mut, unused_variables))]
    pub fn with_tool_grammar(mut self, tools: &[ToolSpec], tool_choice: &ToolChoice) -> Self {
        #[cfg(feature = "grammar")]
        {
            self.grammar = super::grammar::tool_call_grammar(tools, tool_choice);
        }
        self
    }
}

/// Build the lazy grammar sampler for `params.grammar`, or `None` when there is
/// no grammar (or it fails to compile — generation then falls back to
/// unconstrained). The sampler triggers only after a tool-call opener so plain
/// text is never constrained.
#[cfg(feature = "grammar")]
pub(crate) fn grammar_sampler(model: &LlamaModel, params: &GenerateParams) -> Option<LlamaSampler> {
    let grammar = params.grammar.as_deref()?;
    match LlamaSampler::grammar_lazy(
        model,
        grammar,
        "root",
        super::grammar::TOOL_CALL_TRIGGERS.iter().copied(),
        &[],
    ) {
        Ok(sampler) => Some(sampler),
        Err(e) => {
            tracing::warn!("grammar sampler init failed ({e}); generating unconstrained");
            None
        }
    }
}

/// Truncate `tokens` to fit `n_ctx`, reserving `reserve_completion` tokens for
/// generation. Mirrors ollama's behavior: keeps the first `keep` tokens (BOS +
/// system prompt) and the most recent tail.
///
/// Returns `(truncated_tokens, was_truncated)`.
pub(crate) fn truncate_to_fit(
    tokens: Vec<llama_cpp_2::token::LlamaToken>,
    n_ctx: u32,
    reserve_completion: u32,
    keep: usize,
) -> (Vec<llama_cpp_2::token::LlamaToken>, bool) {
    // Reserve space for generation. Clamp into [256, n_ctx/4] so an unset
    // max_tokens (=0) still leaves room to generate, and an absurdly large
    // max_tokens doesn't wipe the prompt entirely.
    let reserve = reserve_completion
        .max(256)
        .min(n_ctx / 4)
        .max(64);
    let limit = n_ctx.saturating_sub(reserve).max(1) as usize;
    if tokens.len() <= limit {
        return (tokens, false);
    }
    let keep = keep.min(limit / 4);
    let tail = limit - keep;
    let mut out = Vec::with_capacity(limit);
    out.extend_from_slice(&tokens[..keep]);
    out.extend_from_slice(&tokens[tokens.len() - tail..]);
    (out, true)
}

/// Statistics returned after a generation request completes.
#[derive(Default)]
pub struct GenerateResult {
    /// Number of tokens in the encoded prompt.
    pub prompt_tokens: u32,
    /// Number of tokens generated (0 if `prefill_only` was set).
    pub completion_tokens: u32,
    /// Whether the KV cache was hit for this prompt.
    pub cache_hit: bool,
    /// Prompt tokens kept from an earlier request instead of being read again:
    /// by a GGUF model (see [`generate_streaming_live`]) or by the MLX prompt
    /// cache. 0 when nothing was reused.
    pub cached_tokens: u32,
}

/// The shortest shared prefix worth keeping, as in the MLX prompt cache: a
/// shorter match is mostly the chat template's opening, cheap to read again.
pub(crate) const MIN_PREFIX_REUSE: usize = 16;

/// How many of the `held` tokens, the ones a live context's KV cache holds,
/// a request for `prompt` keeps: their longest common prefix, minus the
/// prompt's last token when the prompt ends inside it (that token is decoded
/// again for its logits), and 0 below [`MIN_PREFIX_REUSE`]. A model that
/// can't drop part of a sequence (`can_trim` false: recurrent and hybrid
/// models) keeps the prefix only when the prompt extends everything held.
pub(crate) fn reuse_len<T: PartialEq>(held: &[T], prompt: &[T], can_trim: bool) -> usize {
    let common = held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let keep = common.min(prompt.len().saturating_sub(1));
    if keep < MIN_PREFIX_REUSE || (keep < held.len() && !can_trim) {
        return 0;
    }
    keep
}

impl GenerateResult {
    /// OpenAI's `finish_reason` for a generation that called no tool:
    /// `"length"` when it spent its `max_tokens` budget, `"stop"` otherwise.
    /// Both backends stop at the cap and count every token they sample, so
    /// reaching the cap is the signal. A `max_tokens` of 0 sets no cap.
    pub fn finish_reason(&self, max_tokens: u32) -> &'static str {
        if max_tokens > 0 && self.completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        }
    }
}

/// Tokenize `prompt`, prepending BOS but collapsing a double BOS.
///
/// Chat templates emit `bos_token` themselves, so the rendered prompt already
/// starts with `<bos>` (parsed as the BOS token). Tokenizing with
/// `add_special` then prepends a *second* BOS. A double BOS degrades output
/// and, on models whose BOS/EOS differ from the Llama defaults (e.g. Gemma /
/// Gemma 4), makes the model emit end-of-turn immediately — empty output. We
/// keep `add_special` (so raw, non-templated prompts still get a BOS) and
/// drop the duplicate when the text already supplied one.
pub(crate) fn tokenize_prompt(model: &LlamaModel, prompt: &str) -> Vec<llama_cpp_2::token::LlamaToken> {
    let vocab = model.vocab();
    let mut tokens = vocab.tokenize(prompt.as_bytes(), true, true); // add_special, parse_special
    collapse_double_bos(&mut tokens, vocab.bos());
    tokens
}

/// Drop the second of two leading `bos` tokens (see [`tokenize_prompt`]).
fn collapse_double_bos<T: PartialEq>(tokens: &mut Vec<T>, bos: T) {
    if tokens.len() >= 2 && tokens[0] == bos && tokens[1] == bos {
        tokens.remove(1);
    }
}

/// Generate tokens from a prompt, calling `on_token` for each piece of text produced.
#[tracing::instrument(skip_all, fields(prompt_tokens, completion_tokens))]
pub fn generate_streaming(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    prompt: &str,
    params: &GenerateParams,
    mut on_token: impl FnMut(&str) -> bool, // return false to stop
) -> anyhow::Result<GenerateResult> {
    let tokens = tokenize_prompt(model, prompt);
    if tokens.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }

    let n_ctx = ctx.n_ctx();
    let original_tokens = tokens.len();
    let (tokens, truncated) = truncate_to_fit(tokens, n_ctx, params.max_tokens, 5);
    tracing::info!(
        original_tokens,
        kept = tokens.len(),
        n_ctx,
        truncated,
        "tokenized prompt"
    );

    let mut batch = LlamaBatch::new(tokens.len().max(512), 1);
    let last_idx = tokens.len() as i32 - 1;
    for (i, token) in (0_i32..).zip(tokens.iter()) {
        batch.add(*token, i, &[0], i == last_idx)?;
    }

    ctx.decode(&mut batch)?;

    let prompt_token_count = tokens.len() as u32;
    tracing::Span::current().record("prompt_tokens", prompt_token_count);

    if params.prefill_only {
        return Ok(GenerateResult {
            prompt_tokens: prompt_token_count,
            ..Default::default()
        });
    }

    let n_cur = batch.n_tokens();
    let completion_tokens =
        sample_reply(model, ctx, params, &mut batch, last_idx, n_cur, &mut on_token, |_| {})?;
    tracing::Span::current().record("completion_tokens", completion_tokens);

    Ok(GenerateResult {
        prompt_tokens: prompt_token_count,
        completion_tokens,
        ..Default::default()
    })
}

/// Sample up to `params.max_tokens` reply tokens, the first from the logits at
/// `logit_idx` in the batch just decoded, and decode each into the KV cache at
/// the next position from `n_cur`. `decoded` sees each token that went in. An
/// end-of-generation token, or `on_token` returning false, ends the reply
/// without decoding that token.
#[allow(clippy::too_many_arguments)]
fn sample_reply(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    params: &GenerateParams,
    batch: &mut LlamaBatch,
    mut logit_idx: i32,
    mut n_cur: i32,
    on_token: &mut impl FnMut(&str) -> bool,
    mut decoded: impl FnMut(llama_cpp_2::token::LlamaToken),
) -> anyhow::Result<u32> {
    let base = base_samplers(params);
    // A grammar sampler (when set) goes first so it constrains the token set
    // before temperature/top-k/top-p narrow it.
    #[cfg(feature = "grammar")]
    let mut sampler =
        LlamaSampler::chain_simple(grammar_sampler(model, params).into_iter().chain(base));
    #[cfg(not(feature = "grammar"))]
    let mut sampler = LlamaSampler::chain_simple(base);

    let vocab = model.vocab();
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut completion_tokens = 0u32;

    // n_cur tracks the KV position (non-zero base), so enumerate doesn't apply.
    #[allow(clippy::explicit_counter_loop)]
    for _ in 0..params.max_tokens {
        let token = sampler.sample(ctx, logit_idx);
        sampler.accept(token);

        if vocab.is_eog(token) {
            break;
        }

        completion_tokens += 1;
        let piece = super::token_piece(&vocab, token, &mut decoder);

        if !on_token(&piece) {
            break;
        }

        batch.clear();
        batch.add(token, n_cur, &[0], true)?;
        ctx.decode(batch)?;
        decoded(token);
        logit_idx = 0;
        n_cur += 1;
    }
    Ok(completion_tokens)
}

/// What a context kept between requests holds for sequence 0.
#[derive(Default)]
pub(crate) struct Held {
    /// The tokens its KV cache holds, in order: the last request's prompt,
    /// then the reply decoded after it.
    pub(crate) tokens: Vec<llama_cpp_2::token::LlamaToken>,
    /// How many of `tokens` were that prompt.
    pub(crate) prompt_len: usize,
    /// Whether that prompt was cut to fit the context. The cut moves as a
    /// chat grows, so no later prompt shares more than its first tokens.
    pub(crate) truncated: bool,
}

impl Held {
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Generate in a context kept open between requests. `held` lists the tokens
/// its KV cache holds for sequence 0; the request keeps the KV state of the
/// longest prefix its prompt shares with them ([`reuse_len`]), drops the
/// rest, and decodes only what's new. `held` comes back listing the prompt
/// and every reply token decoded after it, ready for the next request.
/// `can_trim` is false for models that can't drop part of a sequence.
///
/// With `exact` given, a prompt the context doesn't hold in full starts from
/// the state in the RAM tier it shares the most with ([`find_ram_prefix`]),
/// or else from the disk tier's state for this exact prompt, if there is
/// one. A request that keeps less than half of the last prompt is another
/// conversation, so the one held is saved to the RAM tier before it goes
/// ([`save_conversation`]). A `prefill_only` request saves its prompt to both
/// tiers.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, fields(prompt_tokens, cached_tokens, completion_tokens))]
pub(crate) fn generate_streaming_live(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    held: &mut Held,
    can_trim: bool,
    prompt: &str,
    params: &GenerateParams,
    exact: Option<&ExactCaches>,
    mut on_token: impl FnMut(&str) -> bool,
) -> anyhow::Result<GenerateResult> {
    let tokens = tokenize_prompt(model, prompt);
    if tokens.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    let n_ctx = ctx.n_ctx();
    let original_tokens = tokens.len();
    let (tokens, truncated) = truncate_to_fit(tokens, n_ctx, params.max_tokens, 5);
    tracing::info!(original_tokens, kept = tokens.len(), n_ctx, truncated, "tokenized prompt");

    let mut keep = reuse_len(&held.tokens, &tokens, can_trim);
    // A sliding-window cache that isn't full-size (swa_full off) drops the
    // start of a sequence as it goes; then nothing held is a usable prefix.
    // A recurrent state sits at the sequence's last position, so this test
    // only means something for a model that can cut its cache.
    if can_trim && keep > 0 && ctx.kv_cache_seq_pos_min(0) > 0 {
        keep = 0;
    }
    let exact = exact.filter(|caches| caches.cacheable());
    let owner = exact.and_then(|caches| owner_of(caches.encryption_key));
    // Find a better start before saving what's held, since saving can evict
    // it; the handle found keeps its state alive either way. A state read
    // from disk is held in memory from here on for the same reason.
    let found = match exact {
        Some(caches) if keep + 1 < tokens.len() => {
            let ram = find_ram_prefix(caches, owner.as_ref(), keep, &tokens, can_trim, n_ctx)
                .map(|(rc, found)| Saved::Ram(rc, found));
            let beat = ram.as_ref().map_or(keep, Saved::score);
            find_disk_prefix(caches, owner.as_ref(), beat, &tokens, can_trim, n_ctx)
                .map(|(disk, found, state)| Saved::Disk(disk, found, state))
                .or(ram)
        }
        _ => None,
    };
    if 2 * keep < held.prompt_len
        && let Some(caches) = exact
    {
        save_conversation(ctx, caches, owner.as_ref(), held, can_trim);
    }
    let mut exact_hit = false;
    if let Some(saved) = found {
        let mut restored = restore_seq0(ctx, saved.state());
        // As for the live context above: a state whose start a sliding window
        // dropped can't be cut back to a prefix.
        if restored && can_trim && saved.score() < saved.tokens().len() && ctx.kv_cache_seq_pos_min(0) > 0 {
            ctx.clear_kv_cache();
            restored = false;
        }
        // A conversation this request continues lives on in the context, and
        // is saved again when it goes; a state that can't be restored is no
        // use to anyone.
        if !restored || saved.prompt_len().is_some_and(|len| 2 * saved.score() >= len) {
            saved.forget();
        }
        if restored {
            tracing::info!(
                saved_tokens = saved.tokens().len(),
                keep = saved.score(),
                tier = saved.tier(),
                "restored a saved state"
            );
            let score = saved.score();
            let saved_tokens = saved.into_tokens();
            exact_hit = saved_tokens.len() == tokens.len() && saved_tokens.iter().zip(&tokens).all(|(a, b)| *a == b.0);
            held.tokens = saved_tokens.into_iter().map(llama_cpp_2::token::LlamaToken).collect();
            keep = score;
        } else {
            held.clear();
            keep = 0;
        }
    }
    if keep + 1 < tokens.len()
        && let Some(caches) = exact
    {
        match restore_exact_disk(ctx, caches, prompt, &tokens) {
            Exact::Hit => {
                held.tokens = tokens.clone();
                keep = tokens.len() - 1;
                exact_hit = true;
            }
            Exact::Cleared => {
                held.clear();
                keep = 0;
            }
            Exact::Untouched => {}
        }
    }
    if keep < held.tokens.len() {
        // A partial removal can still fail; then start from an empty cache.
        let cut = keep > 0
            && ctx
                .clear_kv_cache_seq(Some(0), Some(keep as u32), None)
                .unwrap_or(false);
        if !cut {
            ctx.clear_kv_cache();
            keep = 0;
        }
    }
    held.tokens.truncate(keep);
    held.prompt_len = tokens.len();
    held.truncated = truncated;

    let result = live_turn(model, ctx, &mut held.tokens, &tokens, keep, params, &mut on_token);
    match &result {
        // The KV cache holds exactly the prompt: keep it for later.
        Ok(_) if params.prefill_only && !exact_hit => {
            if let Some(caches) = exact {
                save_exact(ctx, caches, prompt, &tokens);
            }
        }
        // The KV cache and `held` may no longer agree: forget both.
        Err(_) => {
            ctx.clear_kv_cache();
            held.clear();
        }
        Ok(_) => {}
    }
    result
}

/// The rest of [`generate_streaming_live`], once the KV cache holds exactly
/// the first `keep` prompt tokens.
fn live_turn(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    held: &mut Vec<llama_cpp_2::token::LlamaToken>,
    tokens: &[llama_cpp_2::token::LlamaToken],
    keep: usize,
    params: &GenerateParams,
    on_token: &mut impl FnMut(&str) -> bool,
) -> anyhow::Result<GenerateResult> {
    // reuse_len keeps at most all but the last token, so there's always one.
    let new = &tokens[keep..];
    let mut batch = LlamaBatch::new(new.len().max(512), 1);
    let last_idx = new.len() as i32 - 1;
    for (i, token) in (0_i32..).zip(new.iter()) {
        batch.add(*token, keep as i32 + i, &[0], i == last_idx)?;
    }
    ctx.decode(&mut batch)?;
    held.extend_from_slice(new);

    let span = tracing::Span::current();
    span.record("prompt_tokens", tokens.len());
    span.record("cached_tokens", keep);
    if keep > 0 {
        tracing::info!(cached_tokens = keep, prompt_tokens = tokens.len(), "reused a prompt prefix");
    }
    let stats = GenerateResult {
        prompt_tokens: tokens.len() as u32,
        cache_hit: keep > 0,
        cached_tokens: keep as u32,
        ..Default::default()
    };
    if params.prefill_only {
        return Ok(stats);
    }

    let n_cur = tokens.len() as i32;
    let completion_tokens =
        sample_reply(model, ctx, params, &mut batch, last_idx, n_cur, on_token, |t| held.push(t))?;
    span.record("completion_tokens", completion_tokens);
    Ok(GenerateResult { completion_tokens, ..stats })
}

/// The samplers that pick each token for `params`, after any grammar. At
/// temperature 0 that's the most likely token every time, which greedy takes
/// directly. The temperature, top-k, top-p and draw chain takes the same
/// token, but its temperature step first sets every other logit to minus
/// infinity, and top-k then sorts all of them, the whole vocabulary, on every
/// token: on an RTX 3080 that was 0.1 ms of a Llama 3.1 8B's 8.9 ms a token.
pub(crate) fn base_samplers(params: &GenerateParams) -> Vec<LlamaSampler> {
    if params.temperature <= 0.0 {
        return vec![LlamaSampler::greedy()];
    }
    vec![
        LlamaSampler::temp(params.temperature),
        LlamaSampler::top_k(params.top_k),
        LlamaSampler::top_p(params.top_p, 1),
        LlamaSampler::dist(params.seed),
    ]
}

/// Snapshot sequence 0's KV state, which holds exactly a prompt's `tokens`,
/// into the RAM cache: found by `hash`, and within `scope` by
/// [`find_ram_prefix`].
fn snapshot_to_ram(ctx: &LlamaContext, rc: &KvRamCache, hash: &str, scope: &str, tokens: &[i32]) {
    match SeqBytes::capture(ctx, 0) {
        Some(state) => rc.insert_in_scope(hash, scope, state, tokens),
        None => tracing::warn!("kv ram cache: snapshot failed, skipping insert"),
    }
}

/// A hash of a caller's encryption key: what keeps callers' prefixes apart.
pub(crate) fn owner_of(encryption_key: Option<&[u8; 32]>) -> Option<[u8; 32]> {
    use sha2::Digest;
    encryption_key.map(|key| sha2::Sha256::digest(key).into())
}

/// Save what a context holds for sequence 0, `held`, to the RAM tier as a
/// conversation `owner` can pick up again ([`find_ram_prefix`]): one this
/// context is about to drop for another. If the RAM tier pushes it out later,
/// or can't hold it at all, the disk tier may keep it ([`find_disk_prefix`]).
pub(crate) fn save_conversation(
    ctx: &LlamaContext,
    caches: &ExactCaches,
    owner: Option<&[u8; 32]>,
    held: &Held,
    can_trim: bool,
) {
    let Some(rc) = caches.ram else {
        return;
    };
    // Too short to be worth a copy. A prompt cut to fit moves its cut every
    // turn, so no later prompt can pick the conversation up. Without a digest
    // an entry could be restored into other weights. And a sliding window
    // that dropped the sequence's start leaves less than `held` in the cache.
    if held.tokens.len() < MIN_PREFIX_REUSE
        || held.truncated
        || caches.model_digest.is_empty()
        || (can_trim && ctx.kv_cache_seq_pos_min(0) > 0)
    {
        return;
    }
    // The caller's key goes with the conversation, so that a copy on disk is
    // sealed with it. A conversation this request's caller doesn't own has no
    // key here, and isn't saved.
    if owner_of(caches.encryption_key).as_ref() != owner {
        return;
    }
    // Counting the bytes copies nothing; a state no tier would keep would be
    // copied only to be dropped.
    let bytes = ctx.state_seq_get_size_ext(0, LlamaStateSeqFlags::empty());
    let kept = rc.fits(bytes as u64) || (rc.can_spill() && held.tokens.len() >= DISK_MIN_TOKENS);
    if !kept {
        tracing::debug!(bytes, "kv ram cache: conversation larger than the budget, not saved");
        return;
    }
    let ids: Vec<i32> = held.tokens.iter().map(|t| t.0).collect();
    match SeqBytes::capture(ctx, 0) {
        Some(state) => {
            tracing::debug!(tokens = ids.len(), "kv ram cache: saved a conversation");
            let key = caches.encryption_key.copied();
            rc.insert_conversation(&caches.scope(owner), state, &ids, held.prompt_len, key);
        }
        None => tracing::warn!("kv ram cache: snapshot failed, conversation not saved"),
    }
}

/// The state in the RAM tier, among those `owner` saved for this model, that
/// lets `tokens` keep the longest prefix ([`reuse_len`]), with the cache it
/// came from. It must keep at least [`MIN_PREFIX_REUSE`] tokens more than
/// the `keep` the context offers now, and fit a context of `n_ctx`. The
/// caller restores it and cuts it back to the shared prefix.
fn find_ram_prefix<'a>(
    caches: &ExactCaches<'a>,
    owner: Option<&[u8; 32]>,
    keep: usize,
    tokens: &[llama_cpp_2::token::LlamaToken],
    can_trim: bool,
    n_ctx: u32,
) -> Option<(&'a KvRamCache, Found<SeqBytes>)> {
    let rc = caches.ram?;
    let ids: Vec<i32> = tokens.iter().map(|t| t.0).collect();
    let floor = keep + MIN_PREFIX_REUSE;
    let found = rc.lookup_best(&caches.scope(owner), floor, |saved| {
        let reuse = reuse_len(saved, &ids, can_trim);
        // Copying a state in costs far less than reading its tokens, but
        // not nothing: a long one has to save an eighth of its length.
        if saved.len() > n_ctx as usize || reuse < floor || (reuse - keep) * 8 < saved.len() {
            0
        } else {
            reuse
        }
    })?;
    Some((rc, found))
}

/// How many more tokens than the best start already found a conversation on
/// disk must let a request keep, since reading its file costs more than
/// copying a state in memory.
const DISK_MIN_GAIN: usize = 64;

/// The conversation on disk, among those `owner` saved for this model, that
/// lets `tokens` keep the longest prefix ([`reuse_len`]), read back. Only for
/// a prompt of [`DISK_MIN_TOKENS`] or more, and only one that keeps at least
/// [`DISK_MIN_GAIN`] tokens more than `beat`, the best start found so far, at
/// least half of what the file holds, and that fits a context of `n_ctx`.
fn find_disk_prefix<'a>(
    caches: &ExactCaches<'a>,
    owner: Option<&[u8; 32]>,
    beat: usize,
    tokens: &[llama_cpp_2::token::LlamaToken],
    can_trim: bool,
    n_ctx: u32,
) -> Option<(&'a KvCache, DiskConversation, SeqBytes)> {
    let disk = caches.disk?;
    if tokens.len() < DISK_MIN_TOKENS {
        return None;
    }
    let ids: Vec<i32> = tokens.iter().map(|t| t.0).collect();
    let floor = beat + DISK_MIN_GAIN;
    let found = disk.lookup_conversation(&caches.scope(owner), caches.encryption_key, floor, |saved| {
        let reuse = reuse_len(saved, &ids, can_trim);
        if saved.len() > n_ctx as usize || reuse < floor || (reuse - beat) * 2 < saved.len() {
            0
        } else {
            reuse
        }
    })?;
    let state = disk.load_conversation(&found, caches.encryption_key)?;
    Some((disk, found, state))
}

/// A saved state a request can start from, from either tier.
enum Saved<'a> {
    Ram(&'a KvRamCache, Found<SeqBytes>),
    Disk(&'a KvCache, DiskConversation, SeqBytes),
}

impl Saved<'_> {
    fn state(&self) -> &SeqBytes {
        match self {
            Saved::Ram(_, found) => &found.state,
            Saved::Disk(_, _, state) => state,
        }
    }

    fn tokens(&self) -> &[i32] {
        match self {
            Saved::Ram(_, found) => &found.tokens,
            Saved::Disk(_, found, _) => &found.tokens,
        }
    }

    /// How many of the request's tokens it keeps.
    fn score(&self) -> usize {
        match self {
            Saved::Ram(_, found) => found.score,
            Saved::Disk(_, found, _) => found.score,
        }
    }

    /// For a saved conversation, how many of its tokens were its last prompt.
    fn prompt_len(&self) -> Option<usize> {
        match self {
            Saved::Ram(_, found) => found.prompt_len,
            Saved::Disk(_, found, _) => Some(found.prompt_len),
        }
    }

    /// Drop it from its tier.
    fn forget(&self) {
        match self {
            Saved::Ram(rc, found) => rc.remove(&found.key),
            Saved::Disk(disk, found, _) => disk.remove_conversation(&found.key),
        }
    }

    fn tier(&self) -> &'static str {
        match self {
            Saved::Ram(..) => "memory",
            Saved::Disk(..) => "disk",
        }
    }

    fn into_tokens(self) -> Vec<i32> {
        match self {
            Saved::Ram(_, found) => found.tokens,
            Saved::Disk(_, found, _) => found.tokens,
        }
    }
}

/// Restore a saved snapshot into sequence 0. llama.cpp gets the buffer length,
/// so a snapshot that does not fit this context is refused instead of being
/// read past its end. A refused restore counts as a miss, and the KV cache is
/// cleared so the prefill that follows starts clean.
fn restore_seq0(ctx: &mut LlamaContext, state: &SeqBytes) -> bool {
    if state.restore(ctx, 0) {
        return true;
    }
    tracing::warn!("kv cache: restore refused; falling back to prefill");
    ctx.clear_kv_cache();
    false
}

/// The KV caches, an in-memory tier and a disk tier, each optional, and what
/// keys their entries. A prompt found in one restores its saved state instead
/// of being read: the disk tier matches whole prompts, and the in-memory tier
/// also finds a saved prompt or conversation by the longest prefix it shares
/// with a request ([`find_ram_prefix`]).
pub struct ExactCaches<'a> {
    pub disk: Option<&'a KvCache>,
    pub ram: Option<&'a KvRamCache>,
    pub model_name: &'a str,
    pub model_digest: &'a str,
    pub encryption_key: Option<&'a [u8; 32]>,
}

impl ExactCaches<'_> {
    /// With no content digest, this model's entries can't be told apart from
    /// another model's under the same name, so they could be restored into
    /// the wrong weights. Such a model runs uncached; re-importing it records
    /// a digest.
    fn cacheable(&self) -> bool {
        if self.model_digest.is_empty() {
            tracing::warn!(
                model = self.model_name,
                "kv cache: model has no content digest; running uncached (re-import it to cache)"
            );
            return false;
        }
        self.disk.is_some() || self.ram.is_some()
    }

    fn ram_hash(&self, prompt: &str) -> String {
        KvRamCache::hash_key(prompt, self.model_name, self.model_digest, self.encryption_key)
    }

    /// The RAM tier scope of this model's entries for the caller `owner`
    /// ([`owner_of`]).
    fn scope(&self, owner: Option<&[u8; 32]>) -> String {
        KvRamCache::scope_key(self.model_name, self.model_digest, owner)
    }

    /// The scope of the caller these caches are for.
    fn own_scope(&self) -> String {
        self.scope(owner_of(self.encryption_key).as_ref())
    }
}

/// What [`restore_exact`] did to the KV cache.
enum Exact {
    /// It holds exactly the prompt's tokens.
    Hit,
    /// Nothing was found; the cache is as it was.
    Untouched,
    /// A saved state was found but couldn't be used; the cache is empty.
    Cleared,
}

/// Look `prompt` up in the RAM tier, then the disk tier, and restore the
/// first saved state whose tokens are exactly `tokens`. A disk hit is copied
/// into the RAM tier for next time.
fn restore_exact(
    ctx: &mut LlamaContext,
    caches: &ExactCaches,
    prompt: &str,
    tokens: &[llama_cpp_2::token::LlamaToken],
) -> Exact {
    let token_ids: Vec<i32> = tokens.iter().map(|t| t.0).collect();
    if let Some(rc) = caches.ram
        && let Some((state, cached_tokens)) = rc.lookup(&caches.ram_hash(prompt))
        && cached_tokens == token_ids
    {
        if restore_seq0(ctx, &state) {
            tracing::debug!("kv cache: ram hit");
            return Exact::Hit;
        }
        return Exact::Cleared;
    }
    restore_exact_disk(ctx, caches, prompt, tokens)
}

/// The disk half of [`restore_exact`].
fn restore_exact_disk(
    ctx: &mut LlamaContext,
    caches: &ExactCaches,
    prompt: &str,
    tokens: &[llama_cpp_2::token::LlamaToken],
) -> Exact {
    let Some(disk) = caches.disk else {
        return Exact::Untouched;
    };
    let key = caches.encryption_key;
    let Some(cache_path) = disk.lookup(prompt, caches.model_name, caches.model_digest, key) else {
        return Exact::Untouched;
    };
    let n_ctx = ctx.n_ctx() as usize;
    let mut load = |path: &std::path::Path| ctx.state_load_file(path, n_ctx).ok();
    let from_plain = |plain: Vec<u8>, load: &mut dyn FnMut(&std::path::Path) -> Option<Vec<llama_cpp_2::token::LlamaToken>>| {
        let tmp = cache_path.with_extension("tmp");
        std::fs::write(&tmp, &plain).ok()?;
        let result = load(&tmp);
        std::fs::remove_file(&tmp).ok();
        result
    };
    let loaded = match load_state_from_disk(&cache_path, key) {
        Some(plain) => from_plain(plain, &mut load),
        None => None,
    }
    // An unencrypted entry from before the compressed format.
    .or_else(|| if key.is_none() { load(&cache_path) } else { None });
    match loaded {
        Some(cached_tokens) if cached_tokens == tokens => {
            if let Some(rc) = caches.ram {
                let token_ids: Vec<i32> = tokens.iter().map(|t| t.0).collect();
                snapshot_to_ram(ctx, rc, &caches.ram_hash(prompt), &caches.own_scope(), &token_ids);
            }
            Exact::Hit
        }
        // state_load_file may have installed state before the tokens were
        // compared: clear it rather than build on it.
        _ => {
            ctx.clear_kv_cache();
            Exact::Cleared
        }
    }
}

/// Save the context's state, which must hold exactly `tokens`, the prompt's,
/// to the exact-match caches.
fn save_exact(
    ctx: &LlamaContext,
    caches: &ExactCaches,
    prompt: &str,
    tokens: &[llama_cpp_2::token::LlamaToken],
) {
    if let Some(rc) = caches.ram {
        let token_ids: Vec<i32> = tokens.iter().map(|t| t.0).collect();
        snapshot_to_ram(ctx, rc, &caches.ram_hash(prompt), &caches.own_scope(), &token_ids);
    }
    let Some(disk) = caches.disk else {
        return;
    };
    let key = caches.encryption_key;
    let save_path = disk.save_path(prompt, caches.model_name, caches.model_digest, key);
    let tmp = save_path.with_extension("tmp");
    if ctx.state_save_file(&tmp, tokens).is_ok() {
        if let Ok(raw) = std::fs::read(&tmp)
            && save_state_to_disk(&save_path, &raw, key).is_ok()
        {
            disk.register(prompt, caches.model_name, caches.model_digest, key);
        }
        std::fs::remove_file(&tmp).ok();
    }
}

/// Generate with KV cache support. On cache hit, restores saved state instead
/// of re-encoding the prompt. On miss, saves the post-prompt state for next time.
///
/// Three-tier lookup: RAM cache → disk cache → full prefill.
#[allow(clippy::too_many_arguments)]
pub fn generate_streaming_cached(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    prompt: &str,
    params: &GenerateParams,
    model_name: &str,
    model_digest: &str,
    cache: &KvCache,
    ram_cache: Option<&KvRamCache>,
    encryption_key: Option<&[u8; 32]>,
    on_token: impl FnMut(&str) -> bool,
) -> anyhow::Result<GenerateResult> {
    let caches = ExactCaches { disk: Some(cache), ram: ram_cache, model_name, model_digest, encryption_key };
    generate_streaming_exact(model, ctx, prompt, params, &caches, on_token)
}

/// [`generate_streaming_cached`], with either exact-match tier optional.
#[tracing::instrument(skip_all, fields(prompt_tokens, completion_tokens, cache_hit))]
pub fn generate_streaming_exact(
    model: &LlamaModel,
    ctx: &mut LlamaContext,
    prompt: &str,
    params: &GenerateParams,
    caches: &ExactCaches,
    mut on_token: impl FnMut(&str) -> bool,
) -> anyhow::Result<GenerateResult> {
    let tokens = tokenize_prompt(model, prompt);
    if tokens.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }

    let n_ctx_u32 = ctx.n_ctx();
    let (tokens, truncated) = truncate_to_fit(tokens, n_ctx_u32, params.max_tokens, 5);
    if truncated {
        tracing::warn!(limit = n_ctx_u32, kept = tokens.len(), "truncating input prompt");
    }

    let prompt_token_count = tokens.len() as u32;
    tracing::Span::current().record("prompt_tokens", prompt_token_count);

    let cacheable = caches.cacheable();
    let cache_hit = cacheable && matches!(restore_exact(ctx, caches, prompt, &tokens), Exact::Hit);
    if !cache_hit {
        encode_prompt(model, ctx, &tokens)?;
    }
    tracing::Span::current().record("cache_hit", cache_hit);

    // ── Save on miss ───────────────────────────────────────────────────
    if !cache_hit && cacheable {
        save_exact(ctx, caches, prompt, &tokens);
    }

    let prompt_token_count_result = prompt_token_count;
    // On a hit every prompt token but the last, which is decoded again for
    // its logits, came from the cache.
    let cached_tokens = if cache_hit { prompt_token_count - 1 } else { 0 };

    if params.prefill_only {
        return Ok(GenerateResult {
            prompt_tokens: prompt_token_count_result,
            cache_hit,
            cached_tokens,
            ..Default::default()
        });
    }

    let n_cur = tokens.len() as i32;
    let mut batch = LlamaBatch::new(tokens.len().max(512), 1);

    // On cache miss, encode_prompt already decoded the full prompt batch and
    // logits sit at index tokens.len()-1.  On cache hit, restored state has
    // no logits so we re-eval the last prompt token in a fresh batch. That
    // means cutting the token back first, and llama.cpp refuses to roll a
    // recurrent or hybrid model's state back one token: then the prompt is
    // read in full, as on a miss.
    let mut reread = false;
    let logit_idx = if cache_hit {
        let last_pos = (tokens.len() - 1) as u32;
        let cut = ctx
            .clear_kv_cache_seq(Some(0), Some(last_pos), Some(last_pos + 1))
            .map_err(|e| anyhow::anyhow!("failed to clear last KV position: {e}"))?;
        if cut {
            batch.add(tokens[tokens.len() - 1], n_cur - 1, &[0], true)?;
            ctx.decode(&mut batch)?;
            0
        } else {
            tracing::debug!("kv cache: the model can't cut its state back one token; reading the prompt in full");
            ctx.clear_kv_cache();
            encode_prompt(model, ctx, &tokens)?;
            reread = true;
            tokens.len() as i32 - 1
        }
    } else {
        tokens.len() as i32 - 1
    };

    let completion_tokens =
        sample_reply(model, ctx, params, &mut batch, logit_idx, n_cur, &mut on_token, |_| {})?;
    tracing::Span::current().record("completion_tokens", completion_tokens);

    Ok(GenerateResult {
        prompt_tokens: prompt_token_count_result,
        completion_tokens,
        // A prompt read again in full reused nothing.
        cache_hit: cache_hit && !reread,
        cached_tokens: if reread { 0 } else { cached_tokens },
    })
}

/// Encode the full prompt into the context via batch decode.
fn encode_prompt(
    _model: &LlamaModel,
    ctx: &mut LlamaContext,
    tokens: &[llama_cpp_2::token::LlamaToken],
) -> anyhow::Result<()> {
    let mut batch = LlamaBatch::new(tokens.len().max(512), 1);
    let last_idx = tokens.len() as i32 - 1;
    for (i, token) in (0_i32..).zip(tokens.iter()) {
        batch.add(*token, i, &[0], i == last_idx)?;
    }
    ctx.decode(&mut batch)?;
    Ok(())
}

#[cfg(test)]
mod finish_reason_tests {
    use super::GenerateResult;

    fn spent(completion_tokens: u32) -> GenerateResult {
        GenerateResult { completion_tokens, ..Default::default() }
    }

    #[test]
    fn a_reply_that_reaches_its_budget_finishes_with_length() {
        assert_eq!(spent(8).finish_reason(8), "length");
        assert_eq!(spent(7).finish_reason(8), "stop");
        assert_eq!(spent(500).finish_reason(0), "stop", "0 sets no cap");
    }
}

#[cfg(test)]
mod kv_restore_tests {
    use super::*;
    use crate::backend::llamacpp::shared_backend;
    use llama_cpp_2::context::params::LlamaContextParams;
    use llama_cpp_2::model::params::LlamaModelParams;
    use std::num::NonZeroU32;
    use std::path::PathBuf;

    fn small_model() -> LlamaModel {
        let path = PathBuf::from(std::env::var("HOME").unwrap()).join(
            ".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        );
        assert!(path.exists(), "model not found: {}", path.display());
        LlamaModel::load_from_file(shared_backend(), &path, &LlamaModelParams::default()).unwrap()
    }

    fn context(model: &LlamaModel, n_ctx: u32) -> LlamaContext<'_> {
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_ctx);
        model.new_context(shared_backend(), params).unwrap()
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn ram_hit_reproduces_the_prefill_output() {
        let model = small_model();
        let dir = tempfile::tempdir().unwrap();
        let disk = KvCache::with_dir(dir.path().to_path_buf(), 1 << 30);
        let ram = KvRamCache::new(1 << 30);
        let params = GenerateParams { max_tokens: 12, temperature: 0.0, ..Default::default() };

        let run = || {
            let mut ctx = context(&model, 512);
            let mut out = String::new();
            let result = generate_streaming_cached(
                &model, &mut ctx, "The capital of France is", &params,
                "m", "d", &disk, Some(&ram), None,
                |piece| { out.push_str(piece); true },
            )
            .unwrap();
            (result.cache_hit, out)
        };
        let (first_hit, first) = run();
        let (second_hit, second) = run();

        assert!(!first_hit, "the first run must miss");
        assert!(second_hit, "the second run must hit the RAM tier");
        assert!(!first.is_empty());
        assert_eq!(first, second, "a restored state must generate what a prefill does");
    }

    /// A hybrid model (attention plus short convolutions), whose state
    /// can't be rolled back one token.
    fn hybrid_model() -> LlamaModel {
        let path = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".spindll/models/LiquidAI/LFM2-350M-GGUF/LFM2-350M-Q4_K_M.gguf");
        assert!(path.exists(), "model not found: {} (spindll pull LiquidAI/LFM2-350M-GGUF)", path.display());
        LlamaModel::load_from_file(shared_backend(), &path, &LlamaModelParams::default()).unwrap()
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_hybrid_model_answers_a_cached_prompt_again() {
        let model = hybrid_model();
        let dir = tempfile::tempdir().unwrap();
        let disk = KvCache::with_dir(dir.path().to_path_buf(), 1 << 30);
        let ram = KvRamCache::new(1 << 30);
        let params = GenerateParams { max_tokens: 8, temperature: 0.0, ..Default::default() };
        let prompt = "You answer geography questions with the name of one city.\nQ: What is the capital of France?\nA:";

        let run = || {
            let mut ctx = context(&model, 512);
            let mut out = String::new();
            let result = generate_streaming_cached(
                &model, &mut ctx, prompt, &params, "h", "d", &disk, Some(&ram), None,
                |piece| { out.push_str(piece); true },
            );
            (result.map(|r| r.cache_hit), out)
        };
        let (first, cold) = run();
        let (second, warm) = run();

        assert!(!first.unwrap(), "the first run must miss");
        let second = second.expect("a cached prompt must not fail on a hybrid model");
        assert!(!second, "a prompt read in full again isn't a cache hit");
        assert!(cold.contains("Paris"), "said {cold:?}");
        assert_eq!(warm, cold);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn greedy_picks_what_the_full_chain_picks_at_temperature_zero() {
        let model = small_model();
        let mut ctx = context(&model, 512);
        let prompt = tokenize_prompt(&model, "The history of computing is a story of layers. Early machines were");
        encode_prompt(&model, &mut ctx, &prompt).unwrap();
        let params = GenerateParams { temperature: 0.0, ..Default::default() };
        let mut chain = LlamaSampler::chain_simple([
            LlamaSampler::temp(0.0),
            LlamaSampler::top_k(params.top_k),
            LlamaSampler::top_p(params.top_p, 1),
            LlamaSampler::dist(params.seed),
        ]);
        let mut greedy = LlamaSampler::chain_simple(base_samplers(&params));
        let mut batch = LlamaBatch::new(512, 1);
        for (step, n_cur) in (prompt.len() as i32..).take(48).enumerate() {
            let token = chain.sample(&ctx, -1);
            assert_eq!(greedy.sample(&ctx, -1), token, "step {step}");
            batch.clear();
            batch.add(token, n_cur, &[0], true).unwrap();
            ctx.decode(&mut batch).unwrap();
        }
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_conversation_pushed_to_disk_picks_up_where_it_left_off() {
        use crate::engine::kv_cache::spill_into;
        use std::sync::Arc;

        let model = small_model();
        let dir = tempfile::tempdir().unwrap();
        let disk = Arc::new(KvCache::with_dir(dir.path().to_path_buf(), 1 << 30));
        // Room for one of these conversations in memory: setting a second one
        // aside pushes the first to disk.
        let mut ram = KvRamCache::new(10 * 1_048_576);
        ram.set_spill(spill_into(&disk));
        let caches = ExactCaches { disk: Some(&disk), ram: Some(&ram), model_name: "m", model_digest: "d", encryption_key: None };
        let params = GenerateParams { max_tokens: 8, temperature: 0.0, ..Default::default() };
        let chat = |n: usize| format!("Chat {n}. {}", "The history of computing is a story of layers. ".repeat(60));
        assert!(tokenize_prompt(&model, &chat(1)).len() >= DISK_MIN_TOKENS, "chat 1 must be long enough for the disk");

        let mut ctx = context(&model, 2048);
        let mut held = Held::default();
        let mut reply = String::new();
        generate_streaming_live(&model, &mut ctx, &mut held, true, &chat(1), &params, Some(&caches), |p| {
            reply.push_str(p);
            true
        })
        .unwrap();
        for n in [2, 3] {
            generate_streaming_live(&model, &mut ctx, &mut held, true, &chat(n), &params, Some(&caches), |_| true)
                .unwrap();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while disk.stats().0 == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(disk.stats().0, 1, "chat 1 went to disk");

        let again = format!("{}{reply} And then?", chat(1));
        let mut warm = String::new();
        let result = generate_streaming_live(&model, &mut ctx, &mut held, true, &again, &params, Some(&caches), |p| {
            warm.push_str(p);
            true
        })
        .unwrap();
        let shared = tokenize_prompt(&model, &chat(1)).len() as u32;
        assert!(result.cached_tokens >= shared, "reused {} of chat 1's {shared} tokens", result.cached_tokens);

        let mut fresh_ctx = context(&model, 2048);
        let mut cold = String::new();
        generate_streaming(&model, &mut fresh_ctx, &again, &params, |p| {
            cold.push_str(p);
            true
        })
        .unwrap();
        assert_eq!(warm, cold, "a state read back from disk must generate what a prefill does");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn snapshot_that_cannot_fit_is_refused_and_the_context_stays_usable() {
        let model = small_model();
        let long = "The quick brown fox jumps over the lazy dog. ".repeat(30);
        let tokens = tokenize_prompt(&model, &long);
        assert!(tokens.len() > 256, "need more cells than the small context holds");

        let mut big = context(&model, 1024);
        encode_prompt(&model, &mut big, &tokens).unwrap();
        let snapshot = SeqBytes::capture(&big, 0).unwrap();

        let mut small = context(&model, 256);
        assert!(!restore_seq0(&mut small, &snapshot), "a snapshot that cannot fit must be refused");

        let short = tokenize_prompt(&model, "Hello");
        encode_prompt(&model, &mut small, &short)
            .expect("the context must stay usable after a refused restore");
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn model_without_a_digest_runs_uncached() {
        // Without a content digest this model's entries cannot be told apart
        // from another model's under the same name, so it must not use them.
        let model = small_model();
        let dir = tempfile::tempdir().unwrap();
        let disk = KvCache::with_dir(dir.path().to_path_buf(), 1 << 30);
        let ram = KvRamCache::new(1 << 30);
        let params = GenerateParams { max_tokens: 4, temperature: 0.0, ..Default::default() };

        for _ in 0..2 {
            let mut ctx = context(&model, 512);
            let result = generate_streaming_cached(
                &model, &mut ctx, "Hello", &params, "m", "", &disk, Some(&ram), None, |_| true,
            )
            .unwrap();
            assert!(!result.cache_hit, "a model without a digest must never hit");
        }
        assert_eq!(ram.stats().0, 0, "nothing may be cached in RAM");
        assert!(disk.lookup("Hello", "m", "", None).is_none(), "nothing may be cached on disk");
    }

    #[test]
    fn cache_path_never_hands_raw_bytes_to_llama() {
        // The RAM tier used to restore raw bytes through llama.cpp's unsized
        // whole-context setter, so a snapshot taken from a differently shaped
        // context could read past the end of its buffer. Keep those calls out.
        // The names are built from parts so this test does not match itself.
        let banned = [
            ["set_", "state_data"].concat(),
            ["copy_", "state_data"].concat(),
        ];
        let sources = [
            ("streaming.rs", include_str!("streaming.rs")),
            ("kv_ram_cache.rs", include_str!("kv_ram_cache.rs")),
        ];
        for (file, src) in sources {
            for call in &banned {
                assert!(!src.contains(call.as_str()), "{file} calls {call}");
            }
        }
    }
}

#[cfg(test)]
mod bos_tests {
    use super::collapse_double_bos;

    #[test]
    fn a_doubled_start_token_becomes_one() {
        let mut doubled = vec![2, 2, 9, 9];
        collapse_double_bos(&mut doubled, 2);
        assert_eq!(doubled, [2, 9, 9]);
        let mut single = vec![2, 9, 2];
        collapse_double_bos(&mut single, 2);
        assert_eq!(single, [2, 9, 2]);
        let mut none = vec![9, 2, 2];
        collapse_double_bos(&mut none, 2);
        assert_eq!(none, [9, 2, 2], "only the start counts");
    }
}

#[cfg(test)]
mod prefix_reuse_tests {
    use super::*;
    use crate::backend::llamacpp::shared_backend;
    use llama_cpp_2::context::params::LlamaContextParams;
    use llama_cpp_2::model::params::LlamaModelParams;
    use std::num::NonZeroU32;
    use std::path::PathBuf;

    fn ids(n: usize) -> Vec<u32> {
        (0..n as u32).collect()
    }

    #[test]
    fn keeps_the_shared_prefix_of_a_longer_prompt() {
        let held = ids(40);
        let mut prompt = ids(30);
        prompt.extend([900, 901, 902]);
        assert_eq!(reuse_len(&held, &prompt, true), 30);
    }

    #[test]
    fn an_exact_repeat_decodes_its_last_token_again() {
        let held = ids(40);
        assert_eq!(reuse_len(&held, &ids(40), true), 39);
        // A prompt that ends inside what's held, too.
        assert_eq!(reuse_len(&held, &ids(25), true), 24);
    }

    #[test]
    fn a_match_under_the_floor_starts_over() {
        let held = ids(40);
        let mut prompt = ids(MIN_PREFIX_REUSE - 1);
        prompt.push(999);
        assert_eq!(reuse_len(&held, &prompt, true), 0);
        let mut prompt = ids(MIN_PREFIX_REUSE);
        prompt.push(999);
        assert_eq!(reuse_len(&held, &prompt, true), MIN_PREFIX_REUSE);
        assert_eq!(reuse_len(&[], &ids(40), true), 0);
    }

    #[test]
    fn a_model_that_cannot_cut_reuses_only_what_the_prompt_extends() {
        let held = ids(40);
        let mut extends = ids(40);
        extends.push(999);
        assert_eq!(reuse_len(&held, &extends, false), 40);
        let mut diverges = ids(30);
        diverges.push(999);
        assert_eq!(reuse_len(&held, &diverges, false), 0);
        // An exact repeat would have to cut its last token.
        assert_eq!(reuse_len(&held, &ids(40), false), 0);
    }

    fn small_model() -> LlamaModel {
        let path = PathBuf::from(std::env::var("HOME").unwrap()).join(
            ".spindll/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        );
        assert!(path.exists(), "model not found: {}", path.display());
        LlamaModel::load_from_file(shared_backend(), &path, &LlamaModelParams::default()).unwrap()
    }

    fn context(model: &LlamaModel) -> LlamaContext<'_> {
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(1024))
            .with_n_batch(1024);
        model.new_context(shared_backend(), params).unwrap()
    }

    const SYSTEM: &str = "<|im_start|>system\nYou are a terse assistant for a geography quiz. \
        Answer every question with the name of one city and nothing else.<|im_end|>\n";

    fn chat(question: &str) -> String {
        format!("{SYSTEM}<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    }

    fn greedy() -> GenerateParams {
        GenerateParams { max_tokens: 8, temperature: 0.0, ..Default::default() }
    }

    fn fresh(model: &LlamaModel, prompt: &str) -> String {
        let mut out = String::new();
        let mut ctx = context(model);
        generate_streaming(model, &mut ctx, prompt, &greedy(), |p| {
            out.push_str(p);
            true
        })
        .unwrap();
        out
    }

    fn live(
        model: &LlamaModel,
        ctx: &mut LlamaContext,
        held: &mut Held,
        prompt: &str,
    ) -> (GenerateResult, String) {
        let mut out = String::new();
        let stats = generate_streaming_live(model, ctx, held, true, prompt, &greedy(), None, |p| {
            out.push_str(p);
            true
        })
        .unwrap();
        (stats, out)
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn a_second_question_reads_only_what_it_adds_and_answers_as_a_fresh_context_does() {
        let model = small_model();
        let mut ctx = context(&model);
        let mut held = Held::default();

        let (first, _) = live(&model, &mut ctx, &mut held, &chat("What is the capital of France?"));
        assert_eq!(first.cached_tokens, 0);

        let second_prompt = chat("What is the capital of Japan?");
        let (second, reply) = live(&model, &mut ctx, &mut held, &second_prompt);
        let a = tokenize_prompt(&model, &chat("What is the capital of France?"));
        let b = tokenize_prompt(&model, &second_prompt);
        let shared = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        assert!(shared >= MIN_PREFIX_REUSE, "test prompts share only {shared} tokens");
        assert_eq!(second.cached_tokens as usize, shared);
        assert_eq!(second.prompt_tokens as usize, b.len());
        assert!(second.cache_hit);
        assert_eq!(reply, fresh(&model, &second_prompt));
        // `held` lists the prompt and the reply tokens that went into the cache.
        assert_eq!(&held.tokens[..b.len()], &b[..]);
        assert_eq!(held.tokens.len(), b.len() + second.completion_tokens as usize);
        assert_eq!(held.prompt_len, b.len());
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn an_exact_repeat_reads_one_token_and_gives_the_same_reply() {
        let model = small_model();
        let mut ctx = context(&model);
        let mut held = Held::default();
        let prompt = chat("What is the capital of Italy?");
        let (cold, first) = live(&model, &mut ctx, &mut held, &prompt);
        let (warm, again) = live(&model, &mut ctx, &mut held, &prompt);
        assert_eq!(warm.cached_tokens, cold.prompt_tokens - 1);
        assert_eq!(again, first);
    }

    #[test]
    #[ignore] // requires a downloaded model: cargo test -- --ignored
    fn an_unrelated_prompt_starts_from_an_empty_cache() {
        let model = small_model();
        let mut ctx = context(&model);
        let mut held = Held::default();
        live(&model, &mut ctx, &mut held, &chat("What is the capital of Spain?"));
        let other = "<|im_start|>user\nName one prime number.<|im_end|>\n<|im_start|>assistant\n";
        let (stats, reply) = live(&model, &mut ctx, &mut held, other);
        assert_eq!(stats.cached_tokens, 0);
        assert_eq!(reply, fresh(&model, other));
    }
}
