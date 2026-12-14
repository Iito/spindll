// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! One sequence's KV state, as the bytes llama.cpp wrote for it.
//!
//! The in-memory tier keeps its snapshots this way, rather than as
//! llama-cpp-2's opaque `SeqState`, so that a conversation it drops can still
//! be written to the disk tier: a `SeqState`'s bytes can't be read, and by the
//! time the in-memory tier drops a conversation, the context that held it
//! holds another. The price is llama-cpp-2's two raw state calls, which are
//! `unsafe`. They live in this file and nowhere else.
//!
//! A [`SeqBytes`] comes into being in two ways only, so its bytes are always
//! ones llama.cpp produced. [`SeqBytes::capture`] copies them out of a context.
//! [`SeqBytes::from_verified`] takes bytes read back from disk only if their
//! SHA-256 is the one recorded when captured bytes were written, and for a
//! caller with a key, the disk tier has also checked the file's authentication
//! tag. Nothing changes the bytes afterwards. [`SeqBytes::restore`] hands
//! llama.cpp their length too, so a state that doesn't fit the context it goes
//! into is refused instead of read past its end.
//!
//! The disk tier's files and its index are spindll's own. A process that can
//! rewrite both could hand llama.cpp bytes it crafted, as it already could
//! through the whole-state files that tier loads with `state_load_file`.

use llama_cpp_2::LlamaStateSeqFlags;
use llama_cpp_2::context::LlamaContext;
use sha2::{Digest, Sha256};

use super::kv_ram_cache::KvSnapshot;

/// The flags every snapshot is taken and restored with: the whole sequence,
/// copied to the host.
const FLAGS: LlamaStateSeqFlags = LlamaStateSeqFlags::empty();

/// A sequence's KV state, copied out of llama.cpp.
pub struct SeqBytes {
    bytes: Vec<u8>,
}

impl SeqBytes {
    /// Copy sequence `seq`'s state out of `ctx`. `None` if llama.cpp holds
    /// nothing for it, or writes another number of bytes than it reported.
    pub fn capture(ctx: &LlamaContext<'_>, seq: i32) -> Option<Self> {
        let size = ctx.state_seq_get_size_ext(seq, FLAGS);
        if size == 0 {
            return None;
        }
        let mut bytes = vec![0u8; size];
        // SAFETY: `bytes` holds exactly the size llama.cpp just reported for
        // this sequence and these flags, and the context can't change between
        // the two calls: `ctx` is borrowed for both, and a llama.cpp context is
        // never shared across threads.
        let written = unsafe { ctx.state_seq_get_data_ext(bytes.as_mut_ptr(), seq, FLAGS) };
        (written == size).then_some(Self { bytes })
    }

    /// Load this state into sequence `seq` of `ctx`. `false` if llama.cpp
    /// refuses it, for instance because it doesn't fit the context.
    pub fn restore(&self, ctx: &mut LlamaContext<'_>, seq: i32) -> bool {
        // SAFETY: the bytes are ones llama.cpp produced and nothing has changed
        // since (see the module docs), and llama.cpp is given their length, so
        // it checks the state against it instead of reading past the end.
        unsafe { ctx.state_seq_set_data_ext(&self.bytes, seq, FLAGS) }
    }

    /// The bytes, to write to disk.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Their SHA-256, recorded beside them on disk.
    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(&self.bytes).into()
    }

    /// Bytes read back from disk, if their SHA-256 is `digest`, the one
    /// recorded when captured bytes were written. A file cut short, damaged or
    /// swapped for another gives `None`.
    pub fn from_verified(bytes: Vec<u8>, digest: &[u8; 32]) -> Option<Self> {
        let actual: [u8; 32] = Sha256::digest(&bytes).into();
        (actual == *digest).then_some(Self { bytes })
    }

    /// Bytes no llama.cpp produced, for tests that never restore them.
    #[cfg(test)]
    pub(crate) fn for_tests(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }
}

impl KvSnapshot for SeqBytes {
    fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_come_back_only_with_the_digest_they_were_written_with() {
        let written = SeqBytes::for_tests((0..=255u8).cycle().take(4096).collect());
        let digest = written.digest();

        let back = SeqBytes::from_verified(written.as_bytes().to_vec(), &digest).expect("the same bytes");
        assert_eq!(back.as_bytes(), written.as_bytes());

        let mut flipped = written.as_bytes().to_vec();
        flipped[100] ^= 1;
        assert!(SeqBytes::from_verified(flipped, &digest).is_none(), "a changed byte");

        let cut = written.as_bytes()[..4000].to_vec();
        assert!(SeqBytes::from_verified(cut, &digest).is_none(), "a file cut short");
    }

    #[test]
    fn only_this_file_calls_the_raw_state_functions() {
        // The names are built from parts so this test doesn't match itself.
        let raw = [
            ["state_seq_get_", "data_ext"].concat(),
            ["state_seq_set_", "data_ext"].concat(),
        ];
        let others = [
            ("streaming.rs", include_str!("streaming.rs")),
            ("kv_ram_cache.rs", include_str!("kv_ram_cache.rs")),
            ("kv_cache.rs", include_str!("kv_cache.rs")),
            ("manager.rs", include_str!("manager.rs")),
            ("../backend/llamacpp.rs", include_str!("../backend/llamacpp.rs")),
        ];
        for (file, src) in others {
            for call in &raw {
                assert!(!src.contains(call.as_str()), "{file} calls {call}: go through SeqBytes");
            }
        }
    }
}
