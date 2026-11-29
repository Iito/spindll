// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>
//
// spindll C API: score text with a small language model, or words with a
// much smaller ranker, for keyboards and other apps that rank text instead
// of generating it.
//
// Errors: functions return NULL or a negative number on failure, and
// spindll_last_error() describes the most recent failure on the calling
// thread. That string stays valid until the next failure on the same thread.
//
// Threads: a scorer or a ranker runs its calls one at a time, so it can be
// shared across threads.
//
// Ids: the scorer's token ids are int32_t, and a "token flags" array holds
// one bool per token id: spindll_scorer_n_vocab() entries. The ranker's ids
// are uint32_t n-gram bucket ids, described with the ranker below.
//
// Pointers: every pointer must be valid for the length documented next to
// it. Pointers to zero-length arrays may be NULL.

#ifndef SPINDLL_H
#define SPINDLL_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpindllScorer SpindllScorer;

typedef struct SpindllScorerConfig {
    /// KV cache size in tokens: the context plus every candidate's tokens.
    uint32_t n_ctx;
    /// Tokens per decode. Also caps the logits buffer at n_batch rows.
    uint32_t n_batch;
    /// Candidates scored side by side.
    uint32_t parallel;
    /// Context tokens kept: the start token and the most recent ones.
    uint32_t max_context_tokens;
    /// Candidates longer than this, in tokens, score -INFINITY.
    uint32_t max_candidate_tokens;
    int32_t threads;
    /// Layers on the GPU. 0 keeps everything on the CPU.
    uint32_t gpu_layers;
} SpindllScorerConfig;

/// Fills `config` with the defaults, which suit a keyboard extension running
/// Gemma 3 270M under iOS's ~76 MB limit.
void spindll_scorer_config_default(SpindllScorerConfig *config);

/// Loads a GGUF model. `config` may be NULL for the defaults.
/// Returns NULL on failure.
SpindllScorer *spindll_scorer_load(const char *path, const SpindllScorerConfig *config);

/// Frees the scorer and its model. NULL is a no-op.
void spindll_scorer_free(SpindllScorer *scorer);

/// The most recent failure on this thread, or NULL if there was none.
const char *spindll_last_error(void);

int32_t spindll_scorer_n_vocab(const SpindllScorer *scorer);
int32_t spindll_scorer_bos(const SpindllScorer *scorer);
int32_t spindll_scorer_eos(const SpindllScorer *scorer);

/// The text of `token`, as UTF-8 without a NUL terminator. Writes at most
/// `capacity` bytes to `buffer` and returns the full length, or -1.
int32_t spindll_scorer_piece(SpindllScorer *scorer, int32_t token, char *buffer, int32_t capacity);

/// Tokenizes NUL-terminated UTF-8 `text`. Writes at most `capacity` tokens to
/// `tokens` and returns the full count, or -1.
int32_t spindll_scorer_tokenize(SpindllScorer *scorer, const char *text, bool add_bos,
                                int32_t *tokens, int32_t capacity);

/// Makes `text` the context for later calls. Only the tokens past the prefix
/// it shares with the previous context are decoded. Returns 0, or -1.
int32_t spindll_scorer_set_context(SpindllScorer *scorer, const char *text);

/// Like spindll_scorer_set_context, from `count` token ids.
int32_t spindll_scorer_set_context_tokens(SpindllScorer *scorer, const int32_t *tokens, int32_t count);

/// Writes to `logprobs` the log-probability of each of `count` tokens coming
/// right after the context. Returns 0, or -1.
int32_t spindll_scorer_next_logprobs(SpindllScorer *scorer, const int32_t *tokens, int32_t count,
                                     float *logprobs);

/// The `k` most likely next tokens, best first, among `allowed` (token
/// flags, or NULL for every token). `tokens` and `logprobs` hold `k` entries.
/// Returns how many were written, or -1.
int32_t spindll_scorer_top_next(SpindllScorer *scorer, int32_t k, const bool *allowed,
                                int32_t *tokens, float *logprobs);

/// For each of `count` texts, writes to `scores` log P(text right after the
/// context), plus log P(any of `terminators` right after it) when
/// `terminator_count` > 0. Returns 0, or -1.
int32_t spindll_scorer_score(SpindllScorer *scorer, const char *const *texts, int32_t count,
                             const int32_t *terminators, int32_t terminator_count, float *scores);

/// Extends each of `count` start tokens greedily, at most `max_steps` tokens,
/// while the most likely next token is flagged in `keep_going` (token flags).
/// Run i is written to tokens[i * (max_steps + 1)] onward, starting with its
/// start token, and lengths[i] is its length. `tokens` holds
/// count * (max_steps + 1) entries. Returns 0, or -1.
int32_t spindll_scorer_extend_greedy(SpindllScorer *scorer, const int32_t *starts, int32_t count,
                                     int32_t max_steps, const bool *keep_going, int32_t *tokens,
                                     int32_t *lengths);

// Ranker: a few-MB model that scores how well a word fits after a context.
// On unix targets, iOS and macOS included, the file stays memory-mapped;
// elsewhere it is read into memory. The caller does everything that touches
// text; the ranker takes numbers.
//
// A word, or a context token, is its n-gram bucket ids (each below
// `buckets`). `count` words are passed as two arrays: `offsets` holds
// count + 1 entries, never NULL, and word i is ids[offsets[i]] up to
// ids[offsets[i + 1]], not included.

typedef struct SpindllRanker SpindllRanker;

/// Shape of a ranker, from its file header.
typedef struct SpindllRankerInfo {
    uint32_t buckets;
    /// Width of the context vector.
    uint32_t dim;
    uint32_t layers;
    /// Context tokens the model reads: the most recent ones.
    uint32_t ctx_len;
    /// N-grams the model was trained to read per word.
    uint32_t max_ngrams;
    /// Features per word.
    uint32_t n_feat;
    uint32_t n_lang;
    /// Experts in the head; 0 for a single dense head.
    uint32_t experts;
    /// Hidden units of the shared head.
    uint32_t hidden;
    /// Hidden units of each expert, or of the dense head.
    uint32_t expert_hidden;
    /// Whether the file holds an always-on head that adds to the chosen
    /// expert's score. A dense model's is ignored, as in the trainer.
    bool has_shared;
} SpindllRankerInfo;

/// Opens a .rank file (TKR3 or TKR4). Returns NULL on failure, including a
/// file whose length differs from what its header describes.
SpindllRanker *spindll_ranker_load(const char *path);

/// Frees the ranker and releases its file. NULL is a no-op.
void spindll_ranker_free(SpindllRanker *ranker);

/// Fills `info`. Returns 0, or -1.
int32_t spindll_ranker_info(const SpindllRanker *ranker, SpindllRankerInfo *info);

/// Makes `count` tokens (at least one; the last ctx_len are read) the
/// context for later calls. Bit l of `languages` enables language l. `heads`
/// is the number of attention heads, which the file doesn't record; it must
/// divide dim. Returns 0, or -1.
int32_t spindll_ranker_set_context(SpindllRanker *ranker, const uint32_t *ids, const uint32_t *offsets,
                                   int32_t count, uint32_t languages, int32_t heads);

/// Writes the context vector, `dim` values, to `vector`. Returns the expert
/// chosen for this context (0 for a dense head), or -1 if no context is set.
int32_t spindll_ranker_context(SpindllRanker *ranker, float *vector);

/// Writes to `scores` how well each of `count` words fits after the context.
/// `features` holds n_feat values per word, none of them NaN or infinite.
/// Returns 0, or -1.
int32_t spindll_ranker_score(SpindllRanker *ranker, const uint32_t *ids, const uint32_t *offsets,
                             int32_t count, const float *features, float *scores);

/// Prepares a fixed list of `count` words, with n_feat finite `features`
/// each, for spindll_ranker_shortlist_scores. It replaces the previous
/// list and costs count * (dim + n_feat + 1) floats; an empty list frees
/// them. Returns 0, or -1.
int32_t spindll_ranker_build_shortlist(SpindllRanker *ranker, const uint32_t *ids,
                                       const uint32_t *offsets, int32_t count, const float *features);

/// Scores every shortlist word after the current context, as
/// spindll_ranker_score would but all at once. `scores` holds `capacity`
/// entries, at least the shortlist's count. Returns the count, or -1.
/// A caller that builds the shortlist on one thread and scores it on
/// another keeps that count in step with the list under a lock of its own,
/// as SpindllKit does.
int32_t spindll_ranker_shortlist_scores(SpindllRanker *ranker, float *scores, int32_t capacity);

#ifdef __cplusplus
}
#endif

#endif
