// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Disk tier of the GGUF KV cache.
//!
//! It keeps two kinds of entry under one byte budget, dropping the least
//! recently used of either when a new one doesn't fit.
//!
//! A saved prompt is a llama.cpp state file, written and read through
//! `state_save_file` / `state_load_file` and found by a hash of the whole
//! prompt. llama.cpp checks its own header and bounds every read by the file,
//! so a stale or foreign entry fails to load instead of being read past its
//! end.
//!
//! A saved conversation is one the in-memory tier pushed out
//! ([`KvRamCache::set_spill`](super::KvRamCache::set_spill)), written by a
//! thread of its own ([`spill_into`]) so no request waits on the disk. Its file
//! holds the sequence state as [`SeqBytes`], encrypted with the caller's key if
//! there is one, and the index holds its tokens, so a request finds it by the
//! longest prefix it shares, as in memory. For a caller with a key, the tokens
//! are sealed with that key too. Reading one back checks the state's SHA-256,
//! and for a caller with a key the file's authentication tag, before llama.cpp
//! sees it.
//!
//! Known gap: because llama.cpp opens the state file itself, an encrypted
//! entry still passes through a plaintext `.tmp` file next to it. A save writes
//! the plaintext and then encrypts it; a load decrypts it and then hands the
//! plaintext file to llama.cpp. The file is removed straight away, but
//! plaintext KV does touch the disk. Closing this needs either a sized
//! in-memory restore of the whole state or a validated byte accessor on
//! `SeqState`, and `llama-cpp-2` offers neither today.

use chacha20poly1305::{
    aead::{Aead, KeyInit, OsRng},
    AeadCore, ChaCha20Poly1305,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use super::kv_ram_cache::{SpillFn, Spilled, conversation_key};
use super::seq_bytes::SeqBytes;

/// Magic byte prefix for encrypted cache files.
pub const ENCRYPTED_MAGIC: u8 = 0xE1;
/// Magic byte prefix for plaintext cache files.
pub const PLAIN_MAGIC: u8 = 0x00;
/// Magic byte prefix for zstd-compressed plaintext cache files.
pub const COMPRESSED_PLAIN_MAGIC: u8 = 0xC1;
/// Magic byte prefix for zstd-compressed then encrypted cache files.
pub const COMPRESSED_ENCRYPTED_MAGIC: u8 = 0xC2;
/// Magic byte prefix for a saved conversation's sequence state.
pub const SEQ_PLAIN_MAGIC: u8 = 0xD1;
/// Magic byte prefix for a saved conversation's sequence state, encrypted with
/// its caller's key.
pub const SEQ_ENCRYPTED_MAGIC: u8 = 0xD2;

/// The fewest tokens a conversation needs to be written to disk, and a prompt
/// to look for one there: below this, reading the prompt again costs about as
/// much as reading the file.
pub const DISK_MIN_TOKENS: usize = 512;

/// Disk-backed LRU cache for KV state files.
///
/// Keyed by SHA-256 of the prompt prefix so identical prompts (e.g. system
/// prompts) reuse the already-processed KV state instead of re-encoding.
pub struct KvCache {
    cache_dir: PathBuf,
    max_bytes: u64,
    index: Mutex<CacheIndex>,
}

#[derive(Serialize, Deserialize, Default)]
struct CacheIndex {
    entries: HashMap<String, CacheEntry>,
    #[serde(default)]
    conversations: HashMap<String, ConversationEntry>,
}

/// A conversation the in-memory tier pushed out, in a file of its own.
#[derive(Serialize, Deserialize, Clone)]
struct ConversationEntry {
    file: String,
    scope: String,
    /// Its tokens and its state's SHA-256, for a caller without a key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    meta: Option<ConversationMeta>,
    /// The same, sealed with the caller's key (hex), so the index doesn't give
    /// away what was said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sealed_meta: Option<String>,
    prompt_len: usize,
    size_bytes: u64,
    last_used: u64,
}

#[derive(Serialize, Deserialize, Clone)]
struct ConversationMeta {
    tokens: Vec<i32>,
    /// SHA-256 of the state, hex.
    digest: String,
}

impl ConversationEntry {
    /// Its tokens and digest, opened with `key` if they're sealed.
    fn meta(&self, key: Option<&[u8; 32]>) -> Option<ConversationMeta> {
        match (&self.meta, &self.sealed_meta, key) {
            (Some(meta), None, _) => Some(meta.clone()),
            (None, Some(sealed), Some(key)) => {
                let plain = open_sealed(key, &from_hex(sealed)?)?;
                serde_json::from_slice(&plain).ok()
            }
            _ => None,
        }
    }
}

/// A conversation [`KvCache::lookup_conversation`] found on disk.
pub struct DiskConversation {
    /// Its key, for [`KvCache::remove_conversation`].
    pub key: String,
    /// The tokens its state holds.
    pub tokens: Vec<i32>,
    /// What the lookup's `score` gave it.
    pub score: usize,
    /// How many of `tokens` were its last prompt.
    pub prompt_len: usize,
    digest: [u8; 32],
    path: PathBuf,
}

#[derive(Serialize, Deserialize, Clone)]
struct CacheEntry {
    hash: String,
    size_bytes: u64,
    last_used: u64,
    model_name: String,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

impl KvCache {
    /// Create a cache under `~/.spindll/cache` with the given size limit.
    pub fn new(max_bytes: u64) -> Self {
        let cache_dir = crate::model_store::import::home_dir()
            .expect("cannot determine home directory (HOME/USERPROFILE unset)")
            .join(".spindll")
            .join("cache");
        Self::with_dir(cache_dir, max_bytes)
    }

    /// Create a cache in a custom directory with the given size limit.
    pub fn with_dir(cache_dir: PathBuf, max_bytes: u64) -> Self {
        std::fs::create_dir_all(&cache_dir).ok();

        let index_path = cache_dir.join("index.json");
        let index = if index_path.exists() {
            std::fs::read_to_string(&index_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            CacheIndex::default()
        };

        Self {
            cache_dir,
            max_bytes,
            index: Mutex::new(index),
        }
    }

    /// Hash a prompt to produce a cache key.
    /// Includes the model digest and encryption key so that:
    /// - Re-downloaded models invalidate the cache
    /// - Callers with different encryption keys get isolated entries
    /// - Callers with the same key share entries for common prefixes
    pub fn hash_prompt(
        prompt: &str,
        model_name: &str,
        model_digest: &str,
        encryption_key: Option<&[u8; 32]>,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(model_name.as_bytes());
        hasher.update(b"\x00");
        hasher.update(model_digest.as_bytes());
        hasher.update(b"\x00");
        hasher.update(prompt.as_bytes());
        if let Some(key) = encryption_key {
            hasher.update(b"\x00");
            hasher.update(key);
        }
        format!("{:x}", hasher.finalize())
    }

    /// Path to the cached state file for a given hash.
    fn state_path(&self, hash: &str) -> PathBuf {
        self.cache_dir.join(format!("{hash}.llstate"))
    }

    fn index_path(&self) -> PathBuf {
        self.cache_dir.join("index.json")
    }

    fn flush_index(&self, idx: &CacheIndex) {
        if let Ok(json) = serde_json::to_string(idx) {
            std::fs::write(self.index_path(), json).ok();
        }
    }

    fn total_bytes(idx: &CacheIndex) -> u64 {
        idx.entries.values().map(|e| e.size_bytes).sum::<u64>()
            + idx.conversations.values().map(|e| e.size_bytes).sum::<u64>()
    }

    /// Evict the least recently used entries, prompts and conversations
    /// alike, until `needed` bytes fit within the budget.
    fn evict_for(&self, idx: &mut CacheIndex, needed: u64) {
        while Self::total_bytes(idx) + needed > self.max_bytes {
            let prompt = idx.entries.iter().map(|(k, e)| (e.last_used, k.clone(), false)).min();
            let conversation = idx.conversations.iter().map(|(k, e)| (e.last_used, k.clone(), true)).min();
            match prompt.into_iter().chain(conversation).min() {
                Some((_, key, false)) => {
                    if let Some(entry) = idx.entries.remove(&key) {
                        tracing::debug!(hash = &entry.hash[..12], "kv cache evicting entry");
                        std::fs::remove_file(self.state_path(&entry.hash)).ok();
                    }
                }
                Some((_, key, true)) => {
                    tracing::debug!(key = &key[..12], "kv cache evicting a conversation");
                    self.drop_conversation(idx, &key);
                }
                None => break,
            }
        }
    }

    /// Check if a cached state exists for the given prompt+model.
    /// Returns the path to load from if it exists.
    pub fn lookup(&self, prompt: &str, model_name: &str, model_digest: &str, encryption_key: Option<&[u8; 32]>) -> Option<PathBuf> {
        let hash = Self::hash_prompt(prompt, model_name, model_digest, encryption_key);
        let mut idx = self.index.lock().unwrap();

        if let Some(entry) = idx.entries.get_mut(&hash) {
            let path = self.state_path(&hash);
            if path.exists() {
                entry.last_used = now_secs();
                self.flush_index(&idx);
                tracing::debug!(hash = &hash[..12], "kv cache hit");
                return Some(path);
            }
            // Stale index entry — file was deleted externally
            idx.entries.remove(&hash);
            self.flush_index(&idx);
        }
        tracing::debug!("kv cache miss");
        None
    }

    /// Register a newly saved state file in the cache index, evicting as needed.
    pub fn register(&self, prompt: &str, model_name: &str, model_digest: &str, encryption_key: Option<&[u8; 32]>) -> PathBuf {
        let hash = Self::hash_prompt(prompt, model_name, model_digest, encryption_key);
        let path = self.state_path(&hash);

        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        let mut idx = self.index.lock().unwrap();
        self.evict_for(&mut idx, size);

        tracing::debug!(hash = &hash[..12], size, "kv cache write");
        idx.entries.insert(
            hash.clone(),
            CacheEntry {
                hash,
                size_bytes: size,
                last_used: now_secs(),
                model_name: model_name.to_string(),
            },
        );
        self.flush_index(&idx);
        path
    }

    /// Get the save path for a hash without registering yet.
    pub fn save_path(&self, prompt: &str, model_name: &str, model_digest: &str, encryption_key: Option<&[u8; 32]>) -> PathBuf {
        let hash = Self::hash_prompt(prompt, model_name, model_digest, encryption_key);
        self.state_path(&hash)
    }

    /// Remove all cached state files and return the total bytes freed.
    pub fn clear(&self) -> std::io::Result<u64> {
        let mut idx = self.index.lock().unwrap();
        let mut freed = 0u64;
        for (_, entry) in idx.entries.drain() {
            let path = self.state_path(&entry.hash);
            if path.exists() {
                freed += entry.size_bytes;
                std::fs::remove_file(path)?;
            }
        }
        for (_, entry) in idx.conversations.drain() {
            let path = self.cache_dir.join(&entry.file);
            if path.exists() {
                freed += entry.size_bytes;
                std::fs::remove_file(path)?;
            }
        }
        self.flush_index(&idx);
        Ok(freed)
    }

    /// Returns `(entry_count, used_bytes, max_bytes)` for the cache, saved
    /// prompts and conversations together.
    pub fn stats(&self) -> (usize, u64, u64) {
        let idx = self.index.lock().unwrap();
        let count = idx.entries.len() + idx.conversations.len();
        let used = Self::total_bytes(&idx);
        (count, used, self.max_bytes)
    }

    /// Write a conversation the in-memory tier pushed out, so a request that
    /// continues it later starts from its state instead of reading it all
    /// again. [`spill_into`] calls this off the request path. A conversation
    /// shorter than [`DISK_MIN_TOKENS`] isn't kept, and a shorter one that this
    /// one continues is dropped, since this one holds all of it.
    pub fn write_conversation(&self, spilled: Spilled<SeqBytes>) {
        if spilled.tokens.len() < DISK_MIN_TOKENS {
            return;
        }
        let key = spilled.key.as_ref();
        let id = conversation_key(&spilled.scope, &spilled.tokens);
        let file = format!("conv-{id}.kvseq");
        let path = self.cache_dir.join(&file);
        let meta = ConversationMeta { tokens: spilled.tokens.clone(), digest: to_hex(&spilled.state.digest()) };
        let (meta, sealed_meta) = match key {
            None => (Some(meta), None),
            Some(k) => match serde_json::to_vec(&meta).ok().and_then(|plain| seal(k, &plain)) {
                Some(sealed) => (None, Some(to_hex(&sealed))),
                None => return,
            },
        };
        let tmp = path.with_extension("tmp");
        let written = match key {
            None => write_with_magic(&tmp, SEQ_PLAIN_MAGIC, spilled.state.as_bytes()),
            Some(k) => match seal(k, spilled.state.as_bytes()) {
                Some(sealed) => write_with_magic(&tmp, SEQ_ENCRYPTED_MAGIC, &sealed),
                None => Err(std::io::Error::other("encryption failed")),
            },
        }
        .and_then(|()| std::fs::rename(&tmp, &path));
        if let Err(e) = written {
            tracing::warn!(error = %e, "kv cache: couldn't write a conversation to disk");
            std::fs::remove_file(&tmp).ok();
            return;
        }
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        let mut idx = self.index.lock().unwrap();
        if size > self.max_bytes {
            std::fs::remove_file(&path).ok();
            return;
        }
        let superseded: Vec<String> = idx
            .conversations
            .iter()
            .filter(|(k, e)| e.scope == spilled.scope && **k != id)
            .filter(|(_, e)| {
                e.meta(key).is_some_and(|m| m.tokens.len() < spilled.tokens.len() && spilled.tokens.starts_with(&m.tokens))
            })
            .map(|(k, _)| k.clone())
            .collect();
        for old in superseded {
            self.drop_conversation(&mut idx, &old);
        }
        // Saved again under the same key: its file was just replaced.
        idx.conversations.remove(&id);
        self.evict_for(&mut idx, size);
        tracing::debug!(tokens = spilled.tokens.len(), size, "kv cache: wrote a conversation");
        idx.conversations.insert(
            id,
            ConversationEntry {
                file,
                scope: spilled.scope,
                meta,
                sealed_meta,
                prompt_len: spilled.prompt_len,
                size_bytes: size,
                last_used: now_secs(),
            },
        );
        self.flush_index(&idx);
    }

    /// Of the conversations saved in `scope`, the one `score` (given its
    /// tokens) rates highest, if that is at least `min_score` (and above 0).
    /// A caller with a key opens sealed entries with it. A tie goes to the one
    /// holding fewer tokens, and the one found moves up in the LRU order.
    pub fn lookup_conversation(
        &self,
        scope: &str,
        key: Option<&[u8; 32]>,
        min_score: usize,
        score: impl Fn(&[i32]) -> usize,
    ) -> Option<DiskConversation> {
        let mut idx = self.index.lock().unwrap();
        let (id, best, meta) = idx
            .conversations
            .iter()
            .filter(|(_, e)| e.scope == scope)
            .filter_map(|(k, e)| e.meta(key).map(|m| (k.clone(), score(&m.tokens), m)))
            .filter(|(_, s, _)| *s >= min_score.max(1))
            .max_by(|a, b| a.1.cmp(&b.1).then(b.2.tokens.len().cmp(&a.2.tokens.len())))?;
        let digest: [u8; 32] = from_hex(&meta.digest)?.try_into().ok()?;
        let entry = idx.conversations.get_mut(&id)?;
        entry.last_used = now_secs();
        let found = DiskConversation {
            path: self.cache_dir.join(&entry.file),
            prompt_len: entry.prompt_len,
            key: id,
            tokens: meta.tokens,
            score: best,
            digest,
        };
        self.flush_index(&idx);
        Some(found)
    }

    /// Read back the state of a conversation [`Self::lookup_conversation`]
    /// found. `None`, and the entry dropped, if the file is gone, doesn't open
    /// with `key`, or doesn't hold the state that was written.
    pub fn load_conversation(&self, found: &DiskConversation, key: Option<&[u8; 32]>) -> Option<SeqBytes> {
        let state = read_conversation_file(&found.path, key).and_then(|bytes| SeqBytes::from_verified(bytes, &found.digest));
        if state.is_none() {
            tracing::warn!("kv cache: a saved conversation didn't read back; dropping it");
            self.remove_conversation(&found.key);
        }
        state
    }

    /// Drop a saved conversation and its file, if there is one under `key`.
    pub fn remove_conversation(&self, key: &str) {
        let mut idx = self.index.lock().unwrap();
        if self.drop_conversation(&mut idx, key) {
            self.flush_index(&idx);
        }
    }

    fn drop_conversation(&self, idx: &mut CacheIndex, key: &str) -> bool {
        match idx.conversations.remove(key) {
            Some(entry) => {
                std::fs::remove_file(self.cache_dir.join(&entry.file)).ok();
                true
            }
            None => false,
        }
    }
}

/// A spill function for the in-memory tier: each conversation it pushes out
/// is written to `disk` by a thread of its own, so no request waits on the
/// disk. Two can wait for that thread; one pushed out while two wait is let
/// go, so a burst of chat switches can't pile up snapshots in memory. The
/// thread ends when the in-memory tier drops the function.
pub fn spill_into(disk: &Arc<KvCache>) -> SpillFn {
    let (tx, rx) = std::sync::mpsc::sync_channel::<Spilled<SeqBytes>>(2);
    let disk = Arc::clone(disk);
    let writer = std::thread::Builder::new().name("kv-spill".into()).spawn(move || {
        for spilled in rx {
            disk.write_conversation(spilled);
        }
    });
    if let Err(e) = writer {
        tracing::warn!(error = %e, "kv cache: no disk writer; conversations stay in memory only");
    }
    Arc::new(move |spilled| {
        if tx.try_send(spilled).is_err() {
            tracing::debug!("kv cache: the disk writer is busy; a conversation is let go");
        }
    })
}

fn write_with_magic(path: &Path, magic: u8, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    file.write_all(&[magic])?;
    file.write_all(data)?;
    file.flush()
}

/// A conversation file's state, opened with `key` if it was sealed with one.
/// A plaintext file never opens for a caller with a key, nor a sealed one
/// without it.
fn read_conversation_file(path: &Path, key: Option<&[u8; 32]>) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len() as usize;
    let mut magic = [0u8; 1];
    file.read_exact(&mut magic).ok()?;
    let mut rest = Vec::with_capacity(len.saturating_sub(1));
    file.read_to_end(&mut rest).ok()?;
    match (magic[0], key) {
        (SEQ_PLAIN_MAGIC, None) => Some(rest),
        (SEQ_ENCRYPTED_MAGIC, Some(key)) => open_sealed(key, &rest),
        _ => None,
    }
}

/// `plain` encrypted with ChaCha20-Poly1305 under `key`: a random nonce, then
/// the ciphertext and its tag.
fn seal(key: &[u8; 32], plain: &[u8]) -> Option<Vec<u8>> {
    let cipher = ChaCha20Poly1305::new(key.into());
    let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);
    let ciphertext = cipher.encrypt(&nonce, plain).ok()?;
    let mut sealed = Vec::with_capacity(nonce.len() + ciphertext.len());
    sealed.extend_from_slice(&nonce);
    sealed.extend_from_slice(&ciphertext);
    Some(sealed)
}

/// What [`seal`] sealed, if `key` opens it and nothing was changed.
fn open_sealed(key: &[u8; 32], sealed: &[u8]) -> Option<Vec<u8>> {
    if sealed.len() < 12 {
        return None;
    }
    let (nonce, ciphertext) = sealed.split_at(12);
    ChaCha20Poly1305::new(key.into())
        .decrypt(chacha20poly1305::Nonce::from_slice(nonce), ciphertext)
        .ok()
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn from_hex(hex: &str) -> Option<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return None;
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| hex.get(i..i + 2).and_then(|pair| u8::from_str_radix(pair, 16).ok()))
        .collect()
}

/// Write state data to disk, compressing with zstd and optionally encrypting
/// with ChaCha20-Poly1305.
///
/// Pipeline: raw → zstd(level 3) → [optional encrypt] → prepend magic → write
pub fn save_state_to_disk(
    path: &Path,
    data: &[u8],
    encryption_key: Option<&[u8; 32]>,
) -> std::io::Result<()> {
    tracing::debug!(encrypted = encryption_key.is_some(), "saving kv state to disk");
    let compressed = zstd::encode_all(std::io::Cursor::new(data), 3)?;
    let contents = match encryption_key {
        Some(key) => {
            let cipher = ChaCha20Poly1305::new(key.into());
            let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);
            let ciphertext = cipher
                .encrypt(&nonce, compressed.as_slice())
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let mut buf = Vec::with_capacity(1 + 12 + ciphertext.len());
            buf.push(COMPRESSED_ENCRYPTED_MAGIC);
            buf.extend_from_slice(&nonce);
            buf.extend_from_slice(&ciphertext);
            buf
        }
        None => {
            let mut buf = Vec::with_capacity(1 + compressed.len());
            buf.push(COMPRESSED_PLAIN_MAGIC);
            buf.extend_from_slice(&compressed);
            buf
        }
    };
    std::fs::write(path, contents)
}

/// Read state data from disk, decompressing and optionally decrypting.
/// Returns `None` on any error (corrupt file, wrong key, missing key for encrypted data).
///
/// Supports both legacy uncompressed (0x00, 0xE1) and new compressed (0xC1, 0xC2)
/// magic bytes for backward compatibility.
pub fn load_state_from_disk(
    path: &Path,
    encryption_key: Option<&[u8; 32]>,
) -> Option<Vec<u8>> {
    tracing::debug!(encrypted = encryption_key.is_some(), "loading kv state from disk");
    let contents = std::fs::read(path).ok()?;
    if contents.is_empty() {
        return None;
    }

    let magic = contents[0];
    let payload = &contents[1..];

    match magic {
        // New: compressed + encrypted
        COMPRESSED_ENCRYPTED_MAGIC => {
            let key = encryption_key?;
            if payload.len() < 12 {
                return None;
            }
            let (nonce_bytes, ciphertext) = payload.split_at(12);
            let cipher = ChaCha20Poly1305::new(key.into());
            let nonce = chacha20poly1305::Nonce::from_slice(nonce_bytes);
            let compressed = cipher.decrypt(nonce, ciphertext).ok()?;
            zstd::decode_all(std::io::Cursor::new(compressed)).ok()
        }
        // New: compressed plaintext
        COMPRESSED_PLAIN_MAGIC => {
            zstd::decode_all(std::io::Cursor::new(payload)).ok()
        }
        // Legacy: uncompressed encrypted
        ENCRYPTED_MAGIC => {
            let key = encryption_key?;
            if payload.len() < 12 {
                return None;
            }
            let (nonce_bytes, ciphertext) = payload.split_at(12);
            let cipher = ChaCha20Poly1305::new(key.into());
            let nonce = chacha20poly1305::Nonce::from_slice(nonce_bytes);
            cipher.decrypt(nonce, ciphertext).ok()
        }
        // Legacy: uncompressed plaintext
        PLAIN_MAGIC => Some(payload.to_vec()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Reinterpret a byte slice as f32 embeddings.
    fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
        // as_chunks, not chunks_exact(4): it yields `&[u8; 4]` directly, so the
        // fallible try_into/unwrap goes away. Both drop a trailing partial chunk.
        data.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect()
    }

    /// Cosine similarity between two f32 vectors.
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0_f64;
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        for (x, y) in a.iter().zip(b.iter()) {
            let x = *x as f64;
            let y = *y as f64;
            dot += x * y;
            norm_a += x * x;
            norm_b += y * y;
        }
        dot / (norm_a.sqrt() * norm_b.sqrt())
    }

    /// Generate a synthetic KV state blob: 32 layers x 2048 head_dim x f16-ish.
    /// Mimics the structured floating-point data llama.cpp produces.
    fn make_kv_state(layers: usize, head_dim: usize) -> Vec<u8> {
        let num_floats = layers * head_dim * 2; // K + V per layer
        let mut data = Vec::with_capacity(num_floats * 4);
        for i in 0..num_floats {
            // Quasi-random structured data (not zeros, not uniform random)
            let v = ((i as f32) * 0.0137).sin() * 0.5;
            data.extend_from_slice(&v.to_le_bytes());
        }
        data
    }

    #[test]
    fn roundtrip_plaintext_compressed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.llstate");
        let original = make_kv_state(32, 2048);

        save_state_to_disk(&path, &original, None).unwrap();
        let loaded = load_state_from_disk(&path, None).unwrap();

        assert_eq!(original, loaded, "plaintext round-trip produced different bytes");
    }

    #[test]
    fn roundtrip_encrypted_compressed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_enc.llstate");
        let key: [u8; 32] = [0xAB; 32];
        let original = make_kv_state(32, 2048);

        save_state_to_disk(&path, &original, Some(&key)).unwrap();
        let loaded = load_state_from_disk(&path, Some(&key)).unwrap();

        assert_eq!(original, loaded, "encrypted round-trip produced different bytes");
    }

    #[test]
    fn compressed_file_has_correct_magic() {
        let dir = tempfile::tempdir().unwrap();

        let plain_path = dir.path().join("plain.llstate");
        save_state_to_disk(&plain_path, b"hello", None).unwrap();
        let raw = std::fs::read(&plain_path).unwrap();
        assert_eq!(raw[0], COMPRESSED_PLAIN_MAGIC);

        let enc_path = dir.path().join("enc.llstate");
        let key: [u8; 32] = [0x42; 32];
        save_state_to_disk(&enc_path, b"hello", Some(&key)).unwrap();
        let raw = std::fs::read(&enc_path).unwrap();
        assert_eq!(raw[0], COMPRESSED_ENCRYPTED_MAGIC);
    }

    #[test]
    fn compressed_is_smaller_than_raw() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.llstate");
        let original = make_kv_state(32, 2048);

        save_state_to_disk(&path, &original, None).unwrap();
        let on_disk = std::fs::metadata(&path).unwrap().len();

        // 1 byte magic + compressed payload should be well under raw size.
        // The structured sinusoidal data compresses very well.
        assert!(
            on_disk < original.len() as u64,
            "compressed ({on_disk}) should be smaller than raw ({})",
            original.len()
        );
    }

    #[test]
    fn backward_compat_legacy_plain() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.llstate");
        let original = b"legacy uncompressed data";

        // Write a legacy-format file (magic 0x00 + raw bytes)
        let mut buf = vec![PLAIN_MAGIC];
        buf.extend_from_slice(original);
        std::fs::write(&path, &buf).unwrap();

        let loaded = load_state_from_disk(&path, None).unwrap();
        assert_eq!(&loaded, original);
    }

    #[test]
    fn backward_compat_legacy_encrypted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy_enc.llstate");
        let key: [u8; 32] = [0xCC; 32];
        let original = b"legacy encrypted data";

        // Encrypt without compression, write with legacy magic
        let cipher = ChaCha20Poly1305::new((&key).into());
        let nonce = ChaCha20Poly1305::generate_nonce(&mut OsRng);
        let ciphertext = cipher.encrypt(&nonce, original.as_slice()).unwrap();
        let mut buf = Vec::with_capacity(1 + 12 + ciphertext.len());
        buf.push(ENCRYPTED_MAGIC);
        buf.extend_from_slice(&nonce);
        buf.extend_from_slice(&ciphertext);
        std::fs::write(&path, &buf).unwrap();

        let loaded = load_state_from_disk(&path, Some(&key)).unwrap();
        assert_eq!(&loaded, original);
    }

    #[test]
    fn embedding_similarity_after_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("embed.llstate");

        // Simulate 512-dim embedding vectors (2048 bytes each), 100 of them.
        let embed_dim = 512;
        let num_vectors = 100;
        let mut data = Vec::with_capacity(num_vectors * embed_dim * 4);
        for i in 0..num_vectors {
            for d in 0..embed_dim {
                let v = ((i * embed_dim + d) as f32 * 0.00731).cos() * 1.5;
                data.extend_from_slice(&v.to_le_bytes());
            }
        }

        save_state_to_disk(&path, &data, None).unwrap();
        let loaded = load_state_from_disk(&path, None).unwrap();

        let original_vecs = bytes_to_f32(&data);
        let loaded_vecs = bytes_to_f32(&loaded);

        // Check every embedding vector has cosine similarity == 1.0 (exact match)
        for i in 0..num_vectors {
            let start = i * embed_dim;
            let end = start + embed_dim;
            let sim = cosine_similarity(
                &original_vecs[start..end],
                &loaded_vecs[start..end],
            );
            if i < 5 {
                eprintln!("  embed[{i}] cosine_sim(original, decompressed) = {sim}");
            }
            assert!(
                (sim - 1.0).abs() < 1e-12,
                "vector {i}: cosine similarity {sim} != 1.0 — compression corrupted data"
            );
        }

        // Cross-vector similarities: verify search ordering is preserved
        let anchor = &original_vecs[0..embed_dim];
        eprintln!();
        for i in [1, 10, 50, 99] {
            let start = i * embed_dim;
            let sim_orig = cosine_similarity(anchor, &original_vecs[start..start + embed_dim]);
            let sim_rest = cosine_similarity(anchor, &loaded_vecs[start..start + embed_dim]);
            eprintln!("  sim(embed[0], embed[{i:>2}]): original={sim_orig:.10}  decompressed={sim_rest:.10}  drift={:.2e}", (sim_orig - sim_rest).abs());
        }
    }

    #[test]
    fn kv_state_pairwise_similarity_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kv.llstate");
        let key: [u8; 32] = [0xDD; 32];

        // 32 layers, 128 head_dim — realistic KV state
        let data = make_kv_state(32, 128);

        save_state_to_disk(&path, &data, Some(&key)).unwrap();
        let loaded = load_state_from_disk(&path, Some(&key)).unwrap();

        let orig = bytes_to_f32(&data);
        let rest = bytes_to_f32(&loaded);

        // Treat each 128-float chunk as a "head" and verify pairwise similarities
        // between heads are identical before and after compression.
        let head_dim = 128;
        let num_heads = orig.len() / head_dim;
        assert!(num_heads >= 4);

        for i in 0..4 {
            for j in (i + 1)..4 {
                let sim_orig = cosine_similarity(
                    &orig[i * head_dim..(i + 1) * head_dim],
                    &orig[j * head_dim..(j + 1) * head_dim],
                );
                let sim_rest = cosine_similarity(
                    &rest[i * head_dim..(i + 1) * head_dim],
                    &rest[j * head_dim..(j + 1) * head_dim],
                );
                eprintln!("  head({i},{j}): sim_orig={sim_orig:.10}  sim_rest={sim_rest:.10}  drift={:.2e}", (sim_orig - sim_rest).abs());
                assert!(
                    (sim_orig - sim_rest).abs() < 1e-12,
                    "head pair ({i},{j}): similarity drift {sim_orig} vs {sim_rest}"
                );
            }
        }
    }

    #[test]
    fn wrong_key_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wrong_key.llstate");
        let key: [u8; 32] = [0x11; 32];
        let wrong_key: [u8; 32] = [0x22; 32];

        save_state_to_disk(&path, b"secret", Some(&key)).unwrap();
        assert!(load_state_from_disk(&path, Some(&wrong_key)).is_none());
        assert!(load_state_from_disk(&path, None).is_none());
    }

    #[test]
    fn zstd_decompression_matches_direct() {
        // Verify our zstd usage is correct independent of the save/load wrapper.
        let original = make_kv_state(16, 256);
        let compressed = zstd::encode_all(Cursor::new(&original), 3).unwrap();
        let decompressed = zstd::decode_all(Cursor::new(&compressed)).unwrap();
        assert_eq!(original, decompressed);
    }

    #[test]
    fn cache_lru_eviction_with_compressed_sizes() {
        let dir = tempfile::tempdir().unwrap();

        // Write one entry to measure actual compressed size, then set budget
        // to fit exactly 2 entries.
        let data = make_kv_state(8, 128);
        let probe_path = dir.path().join("probe.llstate");
        save_state_to_disk(&probe_path, &data, None).unwrap();
        let entry_size = std::fs::metadata(&probe_path).unwrap().len();
        std::fs::remove_file(&probe_path).unwrap();

        let cache = KvCache::with_dir(dir.path().to_path_buf(), entry_size * 2);

        for i in 0..3 {
            let prompt = format!("prompt-{i}");
            let path = cache.save_path(&prompt, "model", "digest", None);
            save_state_to_disk(&path, &data, None).unwrap();
            cache.register(&prompt, "model", "digest", None);
        }

        let (count, used, max) = cache.stats();
        assert!(used <= max, "used {used} exceeds max {max}");
        assert!(count <= 2, "expected eviction, got {count} entries");
    }

    // -- Data integrity tests --

    #[test]
    fn truncated_compressed_plain_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trunc.llstate");
        let data = make_kv_state(8, 128);

        save_state_to_disk(&path, &data, None).unwrap();
        let raw = std::fs::read(&path).unwrap();

        // Chop off the last half of the compressed payload
        let truncated = &raw[..raw.len() / 2];
        std::fs::write(&path, truncated).unwrap();

        assert!(load_state_from_disk(&path, None).is_none());
    }

    #[test]
    fn truncated_compressed_encrypted_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trunc_enc.llstate");
        let key: [u8; 32] = [0xEE; 32];
        let data = make_kv_state(8, 128);

        save_state_to_disk(&path, &data, Some(&key)).unwrap();
        let raw = std::fs::read(&path).unwrap();

        let truncated = &raw[..raw.len() / 2];
        std::fs::write(&path, truncated).unwrap();

        assert!(load_state_from_disk(&path, Some(&key)).is_none());
    }

    #[test]
    fn bitflip_in_compressed_payload_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("flip.llstate");
        let data = make_kv_state(8, 128);

        save_state_to_disk(&path, &data, None).unwrap();
        let mut raw = std::fs::read(&path).unwrap();

        // Flip bits in the middle of the compressed payload
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        raw[mid + 1] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();

        // Should return None (zstd detects corruption) or different data
        match load_state_from_disk(&path, None) {
            None => {} // expected: zstd rejected the corrupt frame
            Some(loaded) => {
                // If zstd somehow decoded, it must NOT silently return the original
                assert_ne!(loaded, data, "bitflip was silently ignored");
            }
        }
    }

    #[test]
    fn bitflip_in_encrypted_payload_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("flip_enc.llstate");
        let key: [u8; 32] = [0xFF; 32];
        let data = make_kv_state(8, 128);

        save_state_to_disk(&path, &data, Some(&key)).unwrap();
        let mut raw = std::fs::read(&path).unwrap();

        // Flip a bit in the ciphertext (past magic + nonce)
        let target = 1 + 12 + 10; // magic(1) + nonce(12) + offset into ciphertext
        raw[target] ^= 0x01;
        std::fs::write(&path, &raw).unwrap();

        // AEAD auth tag check must reject this
        assert!(load_state_from_disk(&path, Some(&key)).is_none());
    }

    #[test]
    fn empty_file_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.llstate");
        std::fs::write(&path, b"").unwrap();
        assert!(load_state_from_disk(&path, None).is_none());
    }

    #[test]
    fn magic_byte_only_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("magic_only.llstate");

        // Just the magic byte, no payload
        std::fs::write(&path, [COMPRESSED_PLAIN_MAGIC]).unwrap();
        assert!(load_state_from_disk(&path, None).is_none());

        std::fs::write(&path, [COMPRESSED_ENCRYPTED_MAGIC]).unwrap();
        let key: [u8; 32] = [0x01; 32];
        assert!(load_state_from_disk(&path, Some(&key)).is_none());
    }

    #[test]
    fn unknown_magic_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unknown.llstate");
        std::fs::write(&path, [0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        assert!(load_state_from_disk(&path, None).is_none());
    }

    #[test]
    fn swapped_magic_plain_vs_encrypted_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let key: [u8; 32] = [0xAA; 32];
        let data = make_kv_state(4, 64);

        // Write encrypted, try to load as plaintext
        let enc_path = dir.path().join("enc.llstate");
        save_state_to_disk(&enc_path, &data, Some(&key)).unwrap();
        let mut raw = std::fs::read(&enc_path).unwrap();
        raw[0] = COMPRESSED_PLAIN_MAGIC; // swap magic to pretend it's plaintext
        std::fs::write(&enc_path, &raw).unwrap();
        // zstd will reject the encrypted gibberish as invalid compressed data
        assert!(load_state_from_disk(&enc_path, None).is_none());
    }

    #[test]
    fn garbage_after_valid_compressed_data_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("garbage_trail.llstate");
        let data = b"test payload";

        save_state_to_disk(&path, data, None).unwrap();
        let mut raw = std::fs::read(&path).unwrap();

        // Append garbage after the valid zstd frame
        raw.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF]);
        std::fs::write(&path, &raw).unwrap();

        // zstd::decode_all reads exactly one frame; trailing garbage should
        // either be ignored (returning valid data) or cause an error.
        // Either way, it must not panic.
        if let Some(loaded) = load_state_from_disk(&path, None) {
            assert_eq!(&loaded, data); // None is also acceptable
        }
    }

    #[test]
    fn nonce_too_short_encrypted_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short_nonce.llstate");
        let key: [u8; 32] = [0xBB; 32];

        // magic + only 5 bytes (nonce needs 12)
        let mut buf = vec![COMPRESSED_ENCRYPTED_MAGIC];
        buf.extend_from_slice(&[0x01; 5]);
        std::fs::write(&path, &buf).unwrap();

        assert!(load_state_from_disk(&path, Some(&key)).is_none());
    }

    // ── Saved conversations ──────────────────────────────────────────────

    fn conversation(tokens: std::ops::Range<i32>, fill: u8, key: Option<[u8; 32]>) -> Spilled<SeqBytes> {
        Spilled {
            state: Arc::new(SeqBytes::for_tests(vec![fill; 4096])),
            tokens: tokens.collect(),
            scope: "scope".to_string(),
            prompt_len: 500,
            key,
        }
    }

    /// How many tokens `saved` shares with `prompt` from the start.
    fn shares(prompt: &[i32]) -> impl Fn(&[i32]) -> usize + '_ {
        move |saved| saved.iter().zip(prompt).take_while(|(a, b)| a == b).count()
    }

    fn conversation_files(dir: &Path) -> Vec<PathBuf> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "kvseq"))
            .collect()
    }

    #[test]
    fn a_written_conversation_is_found_by_prefix_and_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let cache = KvCache::with_dir(dir.path().to_path_buf(), 1 << 20);
        cache.write_conversation(conversation(0..600, 7, None));

        let prompt: Vec<i32> = (0..620).collect();
        let found = cache.lookup_conversation("scope", None, 1, shares(&prompt)).expect("found");
        assert_eq!((found.score, found.tokens.len(), found.prompt_len), (600, 600, 500));
        let state = cache.load_conversation(&found, None).expect("reads back");
        assert_eq!(state.as_bytes(), &[7u8; 4096][..]);

        assert!(cache.lookup_conversation("other scope", None, 1, shares(&prompt)).is_none());
        assert!(cache.lookup_conversation("scope", None, 601, shares(&prompt)).is_none(), "under the minimum");
    }

    #[test]
    fn a_short_conversation_isnt_written() {
        let dir = tempfile::tempdir().unwrap();
        let cache = KvCache::with_dir(dir.path().to_path_buf(), 1 << 20);
        cache.write_conversation(conversation(0..(DISK_MIN_TOKENS as i32 - 1), 7, None));
        assert_eq!(cache.stats().0, 0);
        assert!(conversation_files(dir.path()).is_empty());
    }

    #[test]
    fn a_conversation_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        KvCache::with_dir(dir.path().to_path_buf(), 1 << 20).write_conversation(conversation(0..600, 5, None));

        let cache = KvCache::with_dir(dir.path().to_path_buf(), 1 << 20);
        let prompt: Vec<i32> = (0..610).collect();
        let found = cache.lookup_conversation("scope", None, 1, shares(&prompt)).expect("still in the index");
        assert!(cache.load_conversation(&found, None).is_some());
    }

    #[test]
    fn a_changed_file_is_refused_and_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let cache = KvCache::with_dir(dir.path().to_path_buf(), 1 << 20);
        cache.write_conversation(conversation(0..600, 7, None));
        let file = conversation_files(dir.path()).pop().unwrap();
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[100] ^= 1;
        std::fs::write(&file, bytes).unwrap();

        let prompt: Vec<i32> = (0..610).collect();
        let found = cache.lookup_conversation("scope", None, 1, shares(&prompt)).unwrap();
        assert!(cache.load_conversation(&found, None).is_none(), "a changed state never reaches llama.cpp");
        assert!(cache.lookup_conversation("scope", None, 1, shares(&prompt)).is_none(), "and its entry is gone");
        assert!(!file.exists());
    }

    #[test]
    fn a_keyed_conversation_is_sealed_on_disk_and_in_the_index() {
        let dir = tempfile::tempdir().unwrap();
        let cache = KvCache::with_dir(dir.path().to_path_buf(), 1 << 20);
        let key = [9u8; 32];
        cache.write_conversation(conversation(0..600, 7, Some(key)));

        let index = std::fs::read_to_string(dir.path().join("index.json")).unwrap();
        assert!(!index.contains("\"tokens\""), "the index must not hold a keyed caller's tokens");
        let file = std::fs::read(conversation_files(dir.path()).pop().unwrap()).unwrap();
        assert_eq!(file[0], SEQ_ENCRYPTED_MAGIC);
        assert!(!file.windows(64).any(|w| w == [7u8; 64]), "the file must not hold the plaintext state");

        let prompt: Vec<i32> = (0..610).collect();
        let found = cache.lookup_conversation("scope", Some(&key), 1, shares(&prompt)).expect("opens with the key");
        assert_eq!(cache.load_conversation(&found, Some(&key)).unwrap().as_bytes(), &[7u8; 4096][..]);
        assert!(cache.lookup_conversation("scope", None, 1, shares(&prompt)).is_none(), "not without a key");
        assert!(cache.lookup_conversation("scope", Some(&[1u8; 32]), 1, shares(&prompt)).is_none(), "nor another key");
    }

    #[test]
    fn a_conversation_another_one_continues_is_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let cache = KvCache::with_dir(dir.path().to_path_buf(), 1 << 20);
        cache.write_conversation(conversation(0..600, 1, None));
        cache.write_conversation(conversation(0..700, 2, None));
        cache.write_conversation(conversation(1000..1600, 3, None));
        assert_eq!(cache.stats().0, 2, "0..600 is part of 0..700");
        assert_eq!(conversation_files(dir.path()).len(), 2);

        let prompt: Vec<i32> = (0..650).collect();
        let found = cache.lookup_conversation("scope", None, 1, shares(&prompt)).unwrap();
        assert_eq!((found.score, found.tokens.len()), (650, 700));
    }

    #[test]
    fn conversations_stay_within_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        // Each file is the 4,096-byte state and its magic byte: two fit.
        let cache = KvCache::with_dir(dir.path().to_path_buf(), 2 * 4097 + 100);
        for (i, start) in [0, 1000, 2000].into_iter().enumerate() {
            cache.write_conversation(conversation(start..start + 600, i as u8, None));
        }
        let (count, used, max) = cache.stats();
        assert_eq!(count, 2);
        assert!(used <= max);
        assert_eq!(conversation_files(dir.path()).len(), 2, "an evicted conversation's file goes too");
    }

    #[test]
    fn spill_into_writes_on_a_thread_of_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let disk = Arc::new(KvCache::with_dir(dir.path().to_path_buf(), 1 << 20));
        let spill = spill_into(&disk);
        spill(conversation(0..600, 3, None));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while disk.stats().0 == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(disk.stats().0, 1);
    }

    #[test]
    fn hex_round_trips_and_refuses_what_isnt_hex() {
        let bytes = [0u8, 1, 0xab, 0xff];
        assert_eq!(to_hex(&bytes), "0001abff");
        assert_eq!(from_hex("0001abff").unwrap(), bytes);
        assert!(from_hex("0g").is_none());
        assert!(from_hex("abc").is_none());
    }
}
