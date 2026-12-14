// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! In-memory KV state cache for the llama.cpp backend.
//!
//! [`KvRamCache::lookup`] finds an entry by an exact key, the hash of its
//! prompt. An entry inserted with a scope (a model and a caller, see
//! [`KvRamCache::scope_key`]) can also be found by [`KvRamCache::lookup_best`],
//! which picks the entry in that scope whose tokens best fit a new prompt: a
//! saved prompt ([`KvRamCache::insert_in_scope`]) or a saved conversation
//! ([`KvRamCache::insert_conversation`]), picked up again where a new request
//! extends it. The shared `--kv-ram-cache` budget flag also budgets MLX prefix
//! caching, but MLX keeps that cache itself.
//!
//! Entries are [`SeqBytes`] snapshots of sequence 0: the bytes llama.cpp
//! wrote for it, which only llama.cpp can have produced (see
//! [`super::seq_bytes`]). The restore hands llama.cpp the buffer length, so a
//! snapshot that does not fit the context it is restored into (another model
//! under the same name, a smaller context, a different KV type) is rejected
//! instead of being read past its end. Snapshots are stored uncompressed.
//!
//! A saved conversation the budget pushes out goes to [`KvRamCache::set_spill`]'s
//! function if one is set, which writes it to the disk tier, so a chat that
//! comes back after many others still starts from its saved state.

use super::seq_bytes::SeqBytes;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Monotonic counter for LRU ordering (avoids timestamp granularity issues).
static ACCESS_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_access_id() -> u64 {
    ACCESS_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// A cached KV snapshot, charged against the budget at its byte length.
///
/// The cache only ever holds [`SeqBytes`] in production. The trait exists so
/// the LRU and budget logic can be tested without loading a model, since a
/// `SeqBytes` restore needs a live context.
pub trait KvSnapshot {
    fn byte_len(&self) -> usize;
}

struct KvRamEntry<S> {
    /// Shared so a hit hands out the snapshot without copying it under the lock.
    state: Arc<S>,
    /// Token IDs associated with this state, for validation on restore.
    tokens: Vec<i32>,
    /// The scope [`KvRamCache::lookup_best`] finds this entry in, if any.
    scope: Option<String>,
    /// For a saved conversation, how many of `tokens` were its last prompt.
    prompt_len: Option<usize>,
    /// For a saved conversation, its caller's encryption key, so that the copy
    /// the disk tier may keep is encrypted with it.
    key: Option<[u8; 32]>,
    /// Snapshot size in bytes.
    size_bytes: u64,
    /// Monotonic access ID for LRU ordering.
    last_used: u64,
}

/// A saved conversation the budget pushed out, for [`KvRamCache::set_spill`].
pub struct Spilled<S = SeqBytes> {
    pub state: Arc<S>,
    /// The tokens its state holds.
    pub tokens: Vec<i32>,
    /// The scope it was saved in.
    pub scope: String,
    /// How many of `tokens` were its last prompt.
    pub prompt_len: usize,
    /// Its caller's encryption key, if it had one.
    pub key: Option<[u8; 32]>,
}

/// What [`KvRamCache::set_spill`] calls with each conversation it pushes out.
pub type SpillFn<S = SeqBytes> = Arc<dyn Fn(Spilled<S>) + Send + Sync>;

/// In-memory LRU cache of KV snapshots.
///
/// Sits in front of the disk-backed [`super::KvCache`] to eliminate all I/O on
/// a RAM hit.
pub struct KvRamCache<S = SeqBytes> {
    entries: Mutex<HashMap<String, KvRamEntry<S>>>,
    max_bytes: u64,
    spill: Option<SpillFn<S>>,
}

impl KvRamCache {
    /// Compute the RAM cache key.
    ///
    /// `encryption_key` is mixed into the hash even though RAM entries are
    /// stored plaintext — without it, two callers with the same prompt but
    /// different keys would share a cache slot, leaking plaintext KV state
    /// across encryption (tenant) boundaries. Matches `KvCache::hash_prompt`.
    pub fn hash_key(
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
        if let Some(key) = encryption_key {
            hasher.update(b"enc:");
            hasher.update(key);
            hasher.update(b"\x00");
        }
        hasher.update(prompt.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// The scope a model's entries for one caller share, so that
    /// [`Self::lookup_best`] never hands one caller's state to another, or one
    /// model's to another model. `owner` is a hash of the caller's encryption
    /// key, which keeps callers apart as [`Self::hash_key`] does.
    pub fn scope_key(model_name: &str, model_digest: &str, owner: Option<&[u8; 32]>) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"scope\x00");
        hasher.update(model_name.as_bytes());
        hasher.update(b"\x00");
        hasher.update(model_digest.as_bytes());
        hasher.update(b"\x00");
        if let Some(owner) = owner {
            hasher.update(b"owner:");
            hasher.update(owner);
        }
        format!("{:x}", hasher.finalize())
    }

}

/// The key of a saved conversation: its scope and the tokens it holds.
pub(crate) fn conversation_key(scope: &str, tokens: &[i32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"conversation\x00");
    hasher.update(scope.as_bytes());
    hasher.update(b"\x00");
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// An entry [`KvRamCache::lookup_best`] found.
pub struct Found<S> {
    /// Its key, for [`KvRamCache::remove`].
    pub key: String,
    pub state: Arc<S>,
    /// The tokens its state holds.
    pub tokens: Vec<i32>,
    /// What the lookup's `score` gave it.
    pub score: usize,
    /// For a saved conversation, how many of `tokens` were its last prompt;
    /// `None` for a saved prompt.
    pub prompt_len: Option<usize>,
}

impl<S: KvSnapshot> KvRamCache<S> {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            max_bytes,
            spill: None,
        }
    }

    /// Hand each saved conversation the budget pushes out to `spill`, called
    /// outside the cache's lock. An entry that is replaced, removed or cleared
    /// isn't handed over.
    pub fn set_spill(&mut self, spill: SpillFn<S>) {
        self.spill = Some(spill);
    }

    /// Whether conversations this cache can't keep go somewhere else.
    pub fn can_spill(&self) -> bool {
        self.spill.is_some()
    }

    /// Look up a cached entry. Returns `(snapshot, token IDs)` on hit,
    /// updating the LRU position, or `None` on miss.
    pub fn lookup(&self, hash: &str) -> Option<(Arc<S>, Vec<i32>)> {
        let mut entries = self.entries.lock().unwrap();
        let entry = entries.get_mut(hash)?;
        entry.last_used = next_access_id();
        tracing::debug!(hash = &hash[..hash.len().min(12)], "kv ram cache hit");
        Some((Arc::clone(&entry.state), entry.tokens.clone()))
    }

    /// Of the entries in `scope`, the one `score` (given an entry's tokens)
    /// rates highest, if that is at least `min_score` (and above 0). A tie
    /// goes to the entry holding fewer tokens, the cheaper one to restore.
    /// The entry found moves up in the LRU order.
    pub fn lookup_best(&self, scope: &str, min_score: usize, score: impl Fn(&[i32]) -> usize) -> Option<Found<S>> {
        let mut entries = self.entries.lock().unwrap();
        let (key, best) = entries
            .iter()
            .filter(|(_, e)| e.scope.as_deref() == Some(scope))
            .map(|(k, e)| (k, score(&e.tokens), e.tokens.len()))
            .filter(|&(_, s, _)| s >= min_score.max(1))
            .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2)))
            .map(|(k, s, _)| (k.clone(), s))?;
        let entry = entries.get_mut(&key)?;
        entry.last_used = next_access_id();
        Some(Found {
            state: Arc::clone(&entry.state),
            tokens: entry.tokens.clone(),
            score: best,
            prompt_len: entry.prompt_len,
            key,
        })
    }

    /// Whether a snapshot of `bytes` fits the budget at all, so a caller can
    /// skip taking one that [`Self::insert`] would drop.
    pub fn fits(&self, bytes: u64) -> bool {
        bytes <= self.max_bytes
    }

    /// Drop the entry under `key`, if there is one.
    pub fn remove(&self, key: &str) {
        self.entries.lock().unwrap().remove(key);
    }

    /// Insert a snapshot, evicting LRU entries if the budget would be exceeded.
    /// A snapshot larger than the whole budget is skipped.
    pub fn insert(&self, hash: &str, state: S, tokens: &[i32]) {
        self.insert_entry(hash, None, None, None, state, tokens);
    }

    /// [`Self::insert`] for a saved prompt, which [`Self::lookup_best`] also
    /// finds in `scope`.
    pub fn insert_in_scope(&self, hash: &str, scope: &str, state: S, tokens: &[i32]) {
        self.insert_entry(hash, Some(scope), None, None, state, tokens);
    }

    /// Insert a saved conversation, which [`Self::lookup_best`] finds in
    /// `scope`: the state of a context holding `tokens`, of which the first
    /// `prompt_len` were its last prompt and the rest that prompt's reply.
    /// `key` is the caller's encryption key, for the disk tier's copy, if the
    /// budget pushes the conversation out. Saving the same tokens again in the
    /// same scope replaces the entry.
    pub fn insert_conversation(&self, scope: &str, state: S, tokens: &[i32], prompt_len: usize, key: Option<[u8; 32]>) {
        self.insert_entry(&conversation_key(scope, tokens), Some(scope), Some(prompt_len), key, state, tokens);
    }

    fn insert_entry(
        &self,
        hash: &str,
        scope: Option<&str>,
        prompt_len: Option<usize>,
        key: Option<[u8; 32]>,
        state: S,
        tokens: &[i32],
    ) {
        let size = state.byte_len() as u64;

        if size > self.max_bytes {
            // A conversation too large for the budget goes straight on.
            if let (Some(spill), Some(scope), Some(prompt_len)) = (&self.spill, scope, prompt_len) {
                let (state, tokens, scope) = (Arc::new(state), tokens.to_vec(), scope.to_string());
                spill(Spilled { state, tokens, scope, prompt_len, key });
            } else {
                tracing::debug!("kv ram cache: entry too large for budget, skipping");
            }
            return;
        }

        let mut entries = self.entries.lock().unwrap();
        // Remove existing entry for this key (if any) before eviction accounting.
        entries.remove(hash);
        let evicted = Self::evict_for(&mut entries, self.max_bytes, size);

        tracing::debug!(
            hash = &hash[..hash.len().min(12)],
            size_mb = size / 1_048_576,
            "kv ram cache insert"
        );
        entries.insert(
            hash.to_string(),
            KvRamEntry {
                state: Arc::new(state),
                tokens: tokens.to_vec(),
                scope: scope.map(str::to_string),
                prompt_len,
                key,
                size_bytes: size,
                last_used: next_access_id(),
            },
        );
        drop(entries);
        if let Some(spill) = &self.spill {
            for entry in evicted {
                if let (Some(scope), Some(prompt_len)) = (entry.scope, entry.prompt_len) {
                    spill(Spilled { state: entry.state, tokens: entry.tokens, scope, prompt_len, key: entry.key });
                }
            }
        }
    }

    /// Returns `(entry_count, used_bytes, max_bytes)`.
    pub fn stats(&self) -> (usize, u64, u64) {
        let entries = self.entries.lock().unwrap();
        let used = Self::total_bytes(&entries);
        (entries.len(), used, self.max_bytes)
    }

    /// Remove all entries.
    pub fn clear(&self) {
        self.entries.lock().unwrap().clear();
    }

    fn total_bytes(entries: &HashMap<String, KvRamEntry<S>>) -> u64 {
        entries.values().map(|e| e.size_bytes).sum()
    }

    /// Drop least recently used entries until `needed` more bytes fit, and
    /// return them.
    fn evict_for(entries: &mut HashMap<String, KvRamEntry<S>>, max_bytes: u64, needed: u64) -> Vec<KvRamEntry<S>> {
        let mut evicted = Vec::new();
        loop {
            let used = Self::total_bytes(entries);
            if used + needed <= max_bytes {
                return evicted;
            }
            let lru = entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            match lru.and_then(|key| entries.remove_entry(&key)) {
                Some((key, entry)) => {
                    tracing::debug!(hash = &key[..key.len().min(12)], "kv ram cache: evicting");
                    evicted.push(entry);
                }
                None => return evicted,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stand-in for `SeqBytes`, whose restore needs a live context.
    #[derive(Debug, PartialEq)]
    struct FakeState(Vec<u8>);

    impl KvSnapshot for FakeState {
        fn byte_len(&self) -> usize {
            self.0.len()
        }
    }

    fn make_state(size: usize) -> FakeState {
        FakeState((0..size).map(|i| (i % 251) as u8).collect())
    }

    fn cache(max_bytes: u64) -> KvRamCache<FakeState> {
        KvRamCache::new(max_bytes)
    }

    /// What a test's spill function was handed.
    type Handed = Arc<Mutex<Vec<Spilled<FakeState>>>>;

    /// A cache whose spill function records what it's handed.
    fn spilling(max_bytes: u64) -> (KvRamCache<FakeState>, Handed) {
        let spilled = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&spilled);
        let mut cache = cache(max_bytes);
        cache.set_spill(Arc::new(move |s| sink.lock().unwrap().push(s)));
        (cache, spilled)
    }

    #[test]
    fn a_conversation_pushed_out_goes_to_the_spill_function() {
        let (cache, spilled) = spilling(256);
        cache.insert_conversation("s", make_state(128), &[1, 2, 3], 2, Some([7; 32]));
        cache.insert_in_scope("prompt", "s", make_state(64), &[1, 2]);
        // Needs 128 more bytes: the oldest entry, the first conversation, goes.
        cache.insert_conversation("s", make_state(128), &[4, 5, 6], 2, None);

        let spilled = spilled.lock().unwrap();
        assert_eq!(spilled.len(), 1);
        assert_eq!(spilled[0].tokens, vec![1, 2, 3]);
        assert_eq!(spilled[0].scope, "s");
        assert_eq!(spilled[0].prompt_len, 2);
        assert_eq!(spilled[0].key, Some([7; 32]), "the caller's key goes with it");
        assert_eq!(*spilled[0].state, make_state(128));
    }

    #[test]
    fn only_conversations_the_budget_pushes_out_are_spilled() {
        let (cache, spilled) = spilling(256);
        cache.insert_in_scope("prompt", "s", make_state(128), &[1, 2]);
        cache.insert("exact", make_state(64), &[3]);
        cache.insert_conversation("s", make_state(64), &[1, 2, 3], 2, None);
        cache.insert_conversation("s", make_state(64), &[1, 2, 3], 2, None);
        // Takes the whole budget, so everything else goes.
        cache.insert_conversation("s", make_state(256), &[9, 9, 9], 2, None);
        let tokens: Vec<Vec<i32>> = spilled.lock().unwrap().iter().map(|s| s.tokens.clone()).collect();
        assert_eq!(tokens, vec![vec![1, 2, 3]], "a saved prompt, an exact entry or a replaced copy isn't spilled");

        let found = cache.lookup_best("s", 1, shared(&[9, 9, 9])).unwrap();
        cache.remove(&found.key);
        cache.insert_conversation("s", make_state(64), &[4, 4, 4], 2, None);
        cache.clear();
        assert_eq!(spilled.lock().unwrap().len(), 1, "a removed or cleared entry isn't spilled");
    }

    #[test]
    fn a_conversation_larger_than_the_budget_goes_straight_to_the_spill_function() {
        let (cache, spilled) = spilling(256);
        assert!(cache.can_spill());
        cache.insert_conversation("s", make_state(512), &[1, 2, 3], 2, None);
        cache.insert_in_scope("prompt", "s", make_state(512), &[1, 2]);
        assert_eq!(cache.stats().0, 0, "neither is kept in memory");
        let spilled = spilled.lock().unwrap();
        assert_eq!(spilled.len(), 1, "only the conversation goes on");
        assert_eq!(*spilled[0].state, make_state(512));
        assert!(!KvRamCache::<FakeState>::new(256).can_spill());
    }

    #[test]
    fn insert_and_lookup_roundtrip() {
        let cache = cache(1_048_576); // 1 MB
        let tokens = vec![1i32, 2, 3, 42];
        let hash = KvRamCache::hash_key("hello", "model", "digest", None);

        cache.insert(&hash, make_state(4096), &tokens);
        let (loaded, loaded_tokens) = cache.lookup(&hash).expect("should hit");

        assert_eq!(*loaded, make_state(4096));
        assert_eq!(tokens, loaded_tokens);
    }

    #[test]
    fn lookup_miss_returns_none() {
        assert!(cache(1_048_576).lookup("nonexistent").is_none());
    }

    #[test]
    fn lookup_shares_the_snapshot_instead_of_copying_it() {
        let cache = cache(1_048_576);
        cache.insert("k", make_state(1024), &[1]);

        let (a, _) = cache.lookup("k").unwrap();
        let (b, _) = cache.lookup("k").unwrap();
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn lru_eviction() {
        // Snapshots are charged at their byte length: this budget fits exactly 2.
        let cache = cache(2048);

        cache.insert("a", make_state(1024), &[1]);
        cache.insert("b", make_state(1024), &[2]);
        cache.insert("c", make_state(1024), &[3]); // should evict "a"

        assert!(cache.lookup("a").is_none(), "a should be evicted");
        assert!(cache.lookup("b").is_some());
        assert!(cache.lookup("c").is_some());
    }

    #[test]
    fn lru_promotes_on_access() {
        let cache = cache(2048);

        cache.insert("a", make_state(1024), &[1]);
        cache.insert("b", make_state(1024), &[2]);

        // Access "a" to make it most-recently-used.
        cache.lookup("a");

        // Insert "c" — should evict "b" (the LRU), not "a".
        cache.insert("c", make_state(1024), &[3]);

        assert!(cache.lookup("a").is_some(), "a should survive (MRU)");
        assert!(cache.lookup("b").is_none(), "b should be evicted (LRU)");
        assert!(cache.lookup("c").is_some());
    }

    #[test]
    fn entry_too_large_for_budget_is_skipped() {
        let cache = cache(16); // tiny budget

        cache.insert("big", make_state(4096), &[1]);
        assert!(cache.lookup("big").is_none());

        let (count, used, _) = cache.stats();
        assert_eq!(count, 0);
        assert_eq!(used, 0);
    }

    #[test]
    fn stats_reports_correctly() {
        let cache = cache(1_048_576);

        cache.insert("x", make_state(1024), &[1]);
        let (count, used, max) = cache.stats();

        assert_eq!(count, 1);
        assert_eq!(used, 1024);
        assert_eq!(max, 1_048_576);
    }

    #[test]
    fn clear_empties_cache() {
        let cache = cache(1_048_576);
        cache.insert("x", make_state(1024), &[1]);
        cache.insert("y", make_state(1024), &[2]);

        cache.clear();

        let (count, used, _) = cache.stats();
        assert_eq!(count, 0);
        assert_eq!(used, 0);
    }

    #[test]
    fn hash_key_includes_encryption() {
        // Two callers with no encryption key share the same slot — expected.
        let h_a = KvRamCache::hash_key("prompt", "model", "digest", None);
        let h_b = KvRamCache::hash_key("prompt", "model", "digest", None);
        assert_eq!(h_a, h_b);

        // Different keys must hash differently — otherwise plaintext KV state
        // leaks across encryption boundaries.
        let h_k1 = KvRamCache::hash_key("prompt", "model", "digest", Some(&[0xAA; 32]));
        let h_k2 = KvRamCache::hash_key("prompt", "model", "digest", Some(&[0xBB; 32]));
        assert_ne!(h_a, h_k1);
        assert_ne!(h_k1, h_k2);
    }

    /// How many leading tokens an entry shares with `prompt`.
    fn shared(prompt: &[i32]) -> impl Fn(&[i32]) -> usize + '_ {
        move |held| held.iter().zip(prompt).take_while(|(a, b)| a == b).count()
    }

    #[test]
    fn lookup_best_picks_the_entry_sharing_the_most_with_the_prompt() {
        let cache = cache(1_048_576);
        cache.insert_in_scope("short", "s", make_state(8), &[1, 2]);
        cache.insert_conversation("s", make_state(8), &[1, 2, 3, 9], 3, None);
        cache.insert_in_scope("off", "s", make_state(8), &[7, 7, 7, 7]);

        let found = cache.lookup_best("s", 1, shared(&[1, 2, 3, 4])).unwrap();
        assert_eq!(found.tokens, vec![1, 2, 3, 9]);
        assert_eq!(found.score, 3);
        assert_eq!(found.prompt_len, Some(3), "a conversation reports its prompt's length");
    }

    #[test]
    fn lookup_best_only_looks_in_its_scope() {
        let cache = cache(1_048_576);
        cache.insert_in_scope("theirs", "other caller", make_state(8), &[1, 2, 3]);
        cache.insert("unscoped", make_state(8), &[1, 2, 3]);

        assert!(cache.lookup_best("mine", 1, shared(&[1, 2, 3])).is_none());
    }

    #[test]
    fn lookup_best_ignores_a_score_under_the_minimum() {
        let cache = cache(1_048_576);
        cache.insert_in_scope("k", "s", make_state(8), &[1, 2, 3]);

        assert!(cache.lookup_best("s", 4, shared(&[1, 2, 3, 4])).is_none());
        let found = cache.lookup_best("s", 3, shared(&[1, 2, 3, 4])).unwrap();
        assert_eq!(found.prompt_len, None, "a saved prompt has no reply");
        assert!(cache.lookup_best("s", 0, shared(&[5])).is_none(), "a score of 0 is never a match");
    }

    #[test]
    fn lookup_best_breaks_a_tie_with_the_smaller_entry() {
        let cache = cache(1_048_576);
        cache.insert_in_scope("big", "s", make_state(8), &[1, 2, 3, 4, 5, 6]);
        cache.insert_in_scope("small", "s", make_state(8), &[1, 2, 3, 8]);

        let found = cache.lookup_best("s", 1, shared(&[1, 2, 3, 7])).unwrap();
        assert_eq!(found.tokens, vec![1, 2, 3, 8]);
        assert_eq!(found.key, "small");
    }

    #[test]
    fn lookup_best_moves_its_entry_up_the_lru_order() {
        let cache = cache(2048);
        cache.insert_in_scope("a", "s", make_state(1024), &[1]);
        cache.insert_in_scope("b", "s", make_state(1024), &[2]);

        cache.lookup_best("s", 1, shared(&[1]));
        cache.insert("c", make_state(1024), &[3]);

        assert!(cache.lookup("a").is_some(), "a was used last");
        assert!(cache.lookup("b").is_none());
    }

    #[test]
    fn a_conversation_is_keyed_by_its_scope_and_tokens() {
        let cache = cache(1_048_576);
        cache.insert_conversation("s", make_state(64), &[1, 2, 3], 2, None);
        cache.insert_conversation("s", make_state(128), &[1, 2, 3], 3, None);
        assert_eq!(cache.stats().0, 1, "the same tokens saved again replace the entry");
        assert_eq!(cache.lookup_best("s", 1, shared(&[1, 2, 3])).unwrap().prompt_len, Some(3));

        cache.insert_conversation("s", make_state(64), &[1, 2, 4], 2, None);
        cache.insert_conversation("t", make_state(64), &[1, 2, 3], 2, None);
        assert_eq!(cache.stats(), (3, 128 + 64 + 64, 1_048_576));
    }

    #[test]
    fn remove_drops_an_entry_and_its_bytes() {
        let cache = cache(1_048_576);
        cache.insert_conversation("s", make_state(64), &[1, 2, 3], 2, None);
        cache.insert_in_scope("prompt", "s", make_state(32), &[1, 2]);

        let found = cache.lookup_best("s", 1, shared(&[1, 2, 3, 4])).unwrap();
        cache.remove(&found.key);
        cache.remove("no such key");

        assert_eq!(cache.stats().0, 1);
        assert_eq!(cache.stats().1, 32);
        assert_eq!(cache.lookup_best("s", 1, shared(&[1, 2, 3, 4])).unwrap().key, "prompt");
    }

    #[test]
    fn fits_compares_with_the_whole_budget() {
        let cache = cache(1024);
        assert!(cache.fits(1024));
        assert!(!cache.fits(1025));
    }

    #[test]
    fn scope_keys_tell_callers_and_models_apart() {
        let none = KvRamCache::scope_key("model", "digest", None);
        let a = KvRamCache::scope_key("model", "digest", Some(&[0xAA; 32]));
        let b = KvRamCache::scope_key("model", "digest", Some(&[0xBB; 32]));
        let other = KvRamCache::scope_key("model", "other digest", None);
        assert_eq!(none, KvRamCache::scope_key("model", "digest", None));
        assert!(none != a && a != b && none != other);
        assert_ne!(conversation_key(&a, &[1, 2, 3]), conversation_key(&b, &[1, 2, 3]));
        assert_ne!(conversation_key(&a, &[1, 2, 3]), conversation_key(&a, &[1, 2, 4]));
    }

    #[test]
    fn replace_existing_key() {
        let cache = cache(1_048_576);

        cache.insert("k", make_state(1024), &[1]);
        cache.insert("k", make_state(2048), &[2, 3]);

        let (loaded, tokens) = cache.lookup("k").unwrap();
        assert_eq!(*loaded, make_state(2048));
        assert_eq!(tokens, vec![2, 3]);

        let (count, used, _) = cache.stats();
        assert_eq!(count, 1);
        assert_eq!(used, 2048);
    }
}
