// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

import Foundation
import SpindllFFI

/// A few-MB model that scores how well a word fits after a context, where
/// `Scorer` needs a language model of a hundred. Its file stays
/// memory-mapped, so the weights don't count toward an extension's memory.
///
/// The ranker takes numbers, not text. A word, or a context token, is the
/// bucket ids of its character n-grams, hashed the way the model was trained
/// (each below `info.buckets`), and each word comes with `info.featureCount`
/// features. The app does the tokenizing, hashing and feature building.
///
/// A ranker runs its calls one at a time, so it can be shared across threads.
public final class Ranker: @unchecked Sendable {
    /// Shape of a ranker, from its file header.
    public struct Info: Sendable {
        public let buckets: Int
        /// Width of the context vector.
        public let dimension: Int
        public let layers: Int
        /// Context tokens the model reads: the most recent ones.
        public let contextLength: Int
        /// N-grams the model was trained to read per word.
        public let maxNgrams: Int
        /// Features per word.
        public let featureCount: Int
        public let languageCount: Int
        /// Experts in the head; 0 for a single dense head.
        public let experts: Int
        /// Hidden units of the shared head.
        public let hidden: Int
        /// Hidden units of each expert, or of the dense head.
        public let expertHidden: Int
        /// Whether the file holds an always-on head that adds to the chosen
        /// expert's score. A dense model's is ignored, as in the trainer.
        public let hasSharedHead: Bool
    }

    private let handle: OpaquePointer
    public let info: Info

    /// Maps a `.rank` file. Throws unless the file is exactly as long as its
    /// header says.
    public init(path: String) throws {
        guard let handle = spindll_ranker_load(path) else { throw SpindllError.last() }
        var raw = SpindllRankerInfo()
        guard spindll_ranker_info(handle, &raw) == 0 else {
            spindll_ranker_free(handle)
            throw SpindllError.last()
        }
        self.handle = handle
        info = Info(
            buckets: Int(raw.buckets),
            dimension: Int(raw.dim),
            layers: Int(raw.layers),
            contextLength: Int(raw.ctx_len),
            maxNgrams: Int(raw.max_ngrams),
            featureCount: Int(raw.n_feat),
            languageCount: Int(raw.n_lang),
            experts: Int(raw.experts),
            hidden: Int(raw.hidden),
            expertHidden: Int(raw.expert_hidden),
            hasSharedHead: raw.has_shared
        )
    }

    deinit {
        spindll_ranker_free(handle)
    }

    /// Makes `tokens` (at least one; the last `info.contextLength` are read)
    /// the context for later calls. Bit `l` of `languages` enables language
    /// `l`. `heads` is the number of attention heads, which the file doesn't
    /// record; it must divide `info.dimension`.
    public func setContext(_ tokens: [[UInt32]], languages: UInt32, heads: Int) throws {
        let (ids, offsets) = Self.flatten(tokens)
        guard spindll_ranker_set_context(handle, ids, offsets, Int32(tokens.count), languages, Int32(heads)) == 0
        else { throw SpindllError.last() }
    }

    /// The context vector and the expert chosen for it (0 for a dense head).
    public func context() throws -> (vector: [Float], expert: Int) {
        var vector = [Float](repeating: 0, count: info.dimension)
        let expert = spindll_ranker_context(handle, &vector)
        guard expert >= 0 else { throw SpindllError.last() }
        return (vector, Int(expert))
    }

    /// How well each word fits after the context. `features` holds
    /// `info.featureCount` values per word, word after word, none of them
    /// NaN or infinite.
    public func score(_ words: [[UInt32]], features: [Float]) throws -> [Float] {
        precondition(features.count == words.count * info.featureCount, "features needs featureCount values per word")
        let (ids, offsets) = Self.flatten(words)
        var scores = [Float](repeating: 0, count: words.count)
        guard spindll_ranker_score(handle, ids, offsets, Int32(words.count), features, &scores) == 0 else {
            throw SpindllError.last()
        }
        return scores
    }

    /// Prepares a fixed list of words (say, the frequent words suggestions
    /// are picked from) for `shortlistScores`, with features as in `score`.
    /// It replaces the previous list and costs
    /// `words × (dimension + featureCount + 1)` floats; an empty list frees
    /// them.
    public func buildShortlist(_ words: [[UInt32]], features: [Float]) throws {
        precondition(features.count == words.count * info.featureCount, "features needs featureCount values per word")
        let (ids, offsets) = Self.flatten(words)
        try shortlistLock.withLock {
            guard spindll_ranker_build_shortlist(handle, ids, offsets, Int32(words.count), features) == 0 else {
                throw SpindllError.last()
            }
            shortlistCount = words.count
        }
    }

    /// Scores every shortlist word after the current context, as `score`
    /// would but all at once: a fraction of a millisecond for 2000 words.
    public func shortlistScores() throws -> [Float] {
        try shortlistLock.withLock {
            var scores = [Float](repeating: 0, count: shortlistCount)
            let n = scores.withUnsafeMutableBufferPointer {
                // A non-NULL pointer even for an empty list.
                spindll_ranker_shortlist_scores(handle, $0.baseAddress, Int32($0.count))
            }
            guard n >= 0 else { throw SpindllError.last() }
            return Array(scores.prefix(Int(n)))
        }
    }

    /// Held across each shortlist call into the C API together with the
    /// count that goes with it, so a `shortlistScores` on one thread sizes
    /// its buffer for the list a `buildShortlist` on another left behind.
    private let shortlistLock = NSLock()
    /// Words in the shortlist, under `shortlistLock`.
    private var shortlistCount = 0

    /// The C API's two arrays: every id, and where each word starts (plus
    /// the end of the last).
    private static func flatten(_ words: [[UInt32]]) -> (ids: [UInt32], offsets: [UInt32]) {
        var ids: [UInt32] = []
        var offsets: [UInt32] = [0]
        ids.reserveCapacity(words.reduce(0) { $0 + $1.count })
        offsets.reserveCapacity(words.count + 1)
        for word in words {
            ids.append(contentsOf: word)
            offsets.append(UInt32(ids.count))
        }
        return (ids, offsets)
    }
}
