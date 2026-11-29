// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! A small candidate ranker for keyboards: a few MB that score how well a
//! word fits after a context, where [`super::Scorer`] needs a language model
//! of a hundred.
//!
//! Words are bags of hashed character n-grams, so there is no vocabulary. The
//! context is a small transformer over the last few tokens; its last-token
//! vector `h` feeds a head that scores one word at a time: a dense MLP, or a
//! mixture of experts where a router picks one expert per context, with an
//! optional always-on shared head.
//!
//! The caller owns everything that touches text: it tokenizes the context,
//! hashes each word into n-gram bucket ids and builds the per-word feature
//! rows (word frequencies and flags). This module owns the weights and the
//! arithmetic: ids and features in, floats out.
//!
//! The model file (`.rank`, written by TsumuKey's `export.py`) is read in
//! place: embeddings as the quantized integers they are stored as, every
//! other tensor as 16-bit floats widened when used. On unix targets, iOS and
//! macOS included, it stays memory-mapped: clean file-backed pages don't
//! count toward the memory iOS allows a keyboard extension, where copies of
//! the weights on the heap would. Elsewhere, Windows included, the file is
//! read into memory.
//!
//! File layout, little endian: `TKR3` or `TKR4`, then u32 buckets, dim,
//! layers, hidden, experts, context length, max n-grams, embedding bits (8,
//! else 6), shared head (1 or 0), expert hidden, features per word, and in
//! `TKR4` the number of languages (4 in `TKR3`). Then the tensors in the
//! order [`Tensors`] lists them, with nothing after the last one.

use std::fs::File;
use std::path::Path;

use anyhow::{Context as _, anyhow, bail, ensure};

/// Shape of a ranker, from its file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankerInfo {
    /// N-gram ids are below this.
    pub buckets: usize,
    /// Width of word vectors and of the context vector.
    pub dim: usize,
    pub layers: usize,
    /// Tokens the transformer sees, the most recent ones.
    pub ctx_len: usize,
    /// N-grams the model was trained to read per word.
    pub max_ngrams: usize,
    /// Features per word, next to its n-grams.
    pub n_feat: usize,
    pub n_lang: usize,
    /// Experts in the head; 0 for a single dense head.
    pub experts: usize,
    /// Hidden units of the shared head.
    pub hidden: usize,
    /// Hidden units of each expert, or of the dense head.
    pub expert_hidden: usize,
    /// Whether the file holds an always-on head that adds to the chosen
    /// expert's score. A dense model's is ignored, as in the trainer.
    pub has_shared: bool,
}

/// `len` 16-bit floats starting `at` bytes into the file.
#[derive(Debug, Clone, Copy, Default)]
struct F16s {
    at: usize,
    len: usize,
}

impl F16s {
    fn part(self, from: usize, len: usize) -> F16s {
        assert!(from + len <= self.len, "tensor part out of range");
        F16s { at: self.at + from * 2, len }
    }
}

/// One transformer block: pre-norm attention, then a pre-norm MLP twice as
/// wide as the model.
#[derive(Debug, Clone, Copy)]
struct Block {
    n1_w: F16s,
    n1_b: F16s,
    qkv_w: F16s,
    qkv_b: F16s,
    o_w: F16s,
    o_b: F16s,
    n2_w: F16s,
    n2_b: F16s,
    f1_w: F16s,
    f1_b: F16s,
    f2_w: F16s,
    f2_b: F16s,
}

/// Where each tensor is in the file, in file order.
#[derive(Debug)]
struct Tensors {
    /// One scale per embedding row.
    emb_scale: F16s,
    /// Byte offset of the quantized embedding rows.
    emb: usize,
    pos: F16s,
    lang_w: F16s,
    lang_b: F16s,
    blocks: Vec<Block>,
    norm_w: F16s,
    norm_b: F16s,
    cproj_w: F16s,
    cproj_b: F16s,
    /// Per expert, [input][hidden unit].
    w1: F16s,
    b1: F16s,
    w2: F16s,
    b2: F16s,
    router_w: F16s,
    router_b: F16s,
    sw1: F16s,
    sb1: F16s,
    sw2: F16s,
    sb2: F16s,
}

/// One scoring head: `relu(input · w1 + b1) · w2 + b2`.
#[derive(Debug, Clone, Copy)]
struct Head {
    /// [input][hidden unit].
    w1: F16s,
    b1: F16s,
    w2: F16s,
    b2: f32,
    units: usize,
}

/// Walks the file layout, checking every size against overflow.
struct Layout {
    at: usize,
}

impl Layout {
    fn bytes(&mut self, count: usize) -> anyhow::Result<usize> {
        let at = self.at;
        self.at = at.checked_add(count).ok_or_else(|| anyhow!("ranker header describes an impossible size"))?;
        Ok(at)
    }

    /// A tensor of 16-bit floats whose shape is `dims`.
    fn f16s(&mut self, dims: &[usize]) -> anyhow::Result<F16s> {
        let len = product(dims)?;
        let at = self.bytes(product(&[len, 2])?)?;
        Ok(F16s { at, len })
    }
}

fn product(dims: &[usize]) -> anyhow::Result<usize> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| anyhow!("ranker header describes an impossible size"))
}

/// The weights: the file and where things are in it.
struct Model {
    map: Map,
    info: RankerInfo,
    /// 8, or anything else for four 6-bit values packed in three bytes.
    emb_bits: u32,
    tensors: Tensors,
}

impl Model {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let map = Map::open(path).with_context(|| format!("can't read ranker {}", path.display()))?;
        let data = map.bytes();
        ensure!(data.len() > 48, "not a ranker file: too short");
        let has_languages = match &data[..4] {
            b"TKR3" => false,
            b"TKR4" => true,
            _ => bail!("not a ranker file: no TKR3 or TKR4 tag"),
        };
        let fields = if has_languages { 12 } else { 11 };
        ensure!(data.len() >= 4 + fields * 4, "not a ranker file: too short");
        let field = |i: usize| {
            let at = 4 + i * 4;
            u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
        };
        let size = |i: usize| field(i) as usize;
        let info = RankerInfo {
            buckets: size(0),
            dim: size(1),
            layers: size(2),
            hidden: size(3),
            experts: size(4),
            ctx_len: size(5),
            max_ngrams: size(6),
            has_shared: field(8) == 1,
            expert_hidden: size(9),
            n_feat: size(10),
            n_lang: if has_languages { size(11) } else { 4 },
        };
        let emb_bits = field(7);
        ensure!(info.buckets > 0 && info.dim > 0 && info.ctx_len > 0, "ranker header has an empty dimension");
        ensure!(
            info.expert_hidden > 0 && (info.hidden > 0 || !info.has_shared),
            "ranker header has a head with no hidden units"
        );

        let d = info.dim;
        let mut layout = Layout { at: 4 + fields * 4 };
        let emb_scale = layout.f16s(&[info.buckets])?;
        let values = product(&[info.buckets, d])?;
        // export.py packs whole groups of four, so a partial group means a bad header.
        ensure!(emb_bits == 8 || values % 4 == 0, "a 6-bit embedding holds whole groups of 4 values, not {values}");
        let emb = layout.bytes(if emb_bits == 8 { values } else { values / 4 * 3 })?;
        let pos = layout.f16s(&[info.ctx_len, d])?;
        let lang_w = layout.f16s(&[d, info.n_lang])?;
        let lang_b = layout.f16s(&[d])?;
        let mut blocks = Vec::new();
        for _ in 0..info.layers {
            // A header claiming billions of layers runs past the file within a few.
            ensure!(layout.at <= data.len(), "ranker file is shorter than its header says");
            blocks.push(Block {
                n1_w: layout.f16s(&[d])?,
                n1_b: layout.f16s(&[d])?,
                qkv_w: layout.f16s(&[3, d, d])?,
                qkv_b: layout.f16s(&[3, d])?,
                o_w: layout.f16s(&[d, d])?,
                o_b: layout.f16s(&[d])?,
                n2_w: layout.f16s(&[d])?,
                n2_b: layout.f16s(&[d])?,
                f1_w: layout.f16s(&[2, d, d])?,
                f1_b: layout.f16s(&[2, d])?,
                f2_w: layout.f16s(&[2, d, d])?,
                f2_b: layout.f16s(&[d])?,
            });
        }
        let norm_w = layout.f16s(&[d])?;
        let norm_b = layout.f16s(&[d])?;
        let cproj_w = layout.f16s(&[d, d])?;
        let cproj_b = layout.f16s(&[d])?;
        let inputs = product(&[3, d])?.checked_add(info.n_feat).ok_or_else(|| anyhow!("too many features"))?;
        let heads = info.experts.max(1);
        let w1 = layout.f16s(&[heads, inputs, info.expert_hidden])?;
        let b1 = layout.f16s(&[heads, info.expert_hidden])?;
        let w2 = layout.f16s(&[heads, info.expert_hidden])?;
        let b2 = layout.f16s(&[heads])?;
        let (router_w, router_b) = if info.experts > 0 {
            (layout.f16s(&[info.experts, d])?, layout.f16s(&[info.experts])?)
        } else {
            (F16s::default(), F16s::default())
        };
        let (sw1, sb1, sw2, sb2) = if info.has_shared {
            (
                layout.f16s(&[inputs, info.hidden])?,
                layout.f16s(&[info.hidden])?,
                layout.f16s(&[info.hidden])?,
                layout.f16s(&[1])?,
            )
        } else {
            (F16s::default(), F16s::default(), F16s::default(), F16s::default())
        };
        // Every tensor is inside the file exactly when the last one ends it.
        ensure!(
            layout.at == data.len(),
            "ranker file is {} bytes but its header describes {}",
            data.len(),
            layout.at
        );
        let tensors = Tensors {
            emb_scale,
            emb,
            pos,
            lang_w,
            lang_b,
            blocks,
            norm_w,
            norm_b,
            cproj_w,
            cproj_b,
            w1,
            b1,
            w2,
            b2,
            router_w,
            router_b,
            sw1,
            sb1,
            sw2,
            sb2,
        };
        Ok(Self { map, info, emb_bits, tensors })
    }

    /// Value `i` of tensor `t`.
    fn half(&self, t: F16s, i: usize) -> f32 {
        assert!(i < t.len, "tensor index out of range");
        let data = self.map.bytes();
        half_to_f32(u16::from_le_bytes([data[t.at + i * 2], data[t.at + i * 2 + 1]]))
    }

    /// Widens `t` into `out`, which is resized to hold it.
    fn decode(&self, t: F16s, out: &mut Vec<f32>) {
        out.resize(t.len, 0.0);
        halves_to_f32(&self.map.bytes()[t.at..t.at + t.len * 2], out);
    }

    /// `t` widened, for the small tensors (biases, norms).
    fn f32s(&self, t: F16s) -> Vec<f32> {
        let mut out = Vec::new();
        self.decode(t, &mut out);
        out
    }

    /// Embedding value `i`, still quantized.
    fn embedding(&self, i: usize) -> f32 {
        let data = self.map.bytes();
        if self.emb_bits == 8 {
            return f32::from(data[self.tensors.emb + i] as i8);
        }
        // Four 6-bit values in three bytes, each offset by 32. The load
        // checked that every group is whole.
        let at = self.tensors.emb + i / 4 * 3;
        let packed = u32::from(data[at]) | u32::from(data[at + 1]) << 8 | u32::from(data[at + 2]) << 16;
        ((packed >> (6 * (i % 4))) & 63) as f32 - 32.0
    }

    /// Mean of the word's n-gram embedding rows, written to `out` (dim values).
    fn word_vector(&self, ids: &[u32], out: &mut [f32]) {
        let d = self.info.dim;
        out.fill(0.0);
        for &id in ids {
            let id = id as usize;
            let scale = self.half(self.tensors.emb_scale, id);
            for (j, value) in out.iter_mut().enumerate() {
                *value += self.embedding(id * d + j) * scale;
            }
        }
        let n = ids.len().max(1) as f32;
        for value in out.iter_mut() {
            *value /= n;
        }
    }

    /// The head for a context: the chosen expert (or the dense head), and the
    /// shared head if the model has one. A dense model's shared head is left
    /// out: the trainer adds it only to an expert, so its weights never train.
    fn heads(&self, expert: usize) -> (Head, Option<Head>) {
        let (t, info) = (&self.tensors, &self.info);
        let (inputs, units) = (3 * info.dim + info.n_feat, info.expert_hidden);
        let main = Head {
            w1: t.w1.part(expert * inputs * units, inputs * units),
            b1: t.b1.part(expert * units, units),
            w2: t.w2.part(expert * units, units),
            b2: self.half(t.b2, expert),
            units,
        };
        let shared = (info.has_shared && info.experts > 0).then(|| Head {
            w1: t.sw1,
            b1: t.sb1,
            w2: t.sw2,
            b2: self.half(t.sb2, 0),
            units: info.hidden,
        });
        (main, shared)
    }
}

/// Words as n-gram ids: word `i` is `ids[offsets[i]..offsets[i + 1]]`.
#[derive(Clone, Copy)]
struct Words<'a> {
    ids: &'a [u32],
    offsets: &'a [u32],
}

impl<'a> Words<'a> {
    fn new(ids: &'a [u32], offsets: &'a [u32], buckets: usize) -> anyhow::Result<Self> {
        ensure!(offsets.windows(2).all(|w| w[0] <= w[1]), "word offsets go backwards");
        ensure!(offsets.last().is_none_or(|&end| end as usize <= ids.len()), "word offsets run past the ids");
        ensure!(ids.iter().all(|&id| (id as usize) < buckets), "an n-gram id is out of range");
        Ok(Self { ids, offsets })
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn word(&self, i: usize) -> &'a [u32] {
        &self.ids[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

/// `n_feat` features per word, each finite: the two scoring paths' ReLUs
/// would treat a NaN differently, `score`'s dropping it and the
/// shortlist's keeping it.
fn check_features(features: &[f32], words: usize, n_feat: usize) -> anyhow::Result<()> {
    ensure!(features.len() == words * n_feat, "features must hold {n_feat} values per word");
    if let Some(i) = features.iter().position(|f| !f.is_finite()) {
        bail!("feature {} of word {} is {}; features must be finite", i % n_feat, i / n_feat, features[i]);
    }
    Ok(())
}

/// Rows of words handled per pass, to bound the scratch buffers: 256 rows of
/// hidden activations are 128 KB where a 2000-word shortlist at once is 1 MB.
const CHUNK: usize = 256;

/// Buffers reused between calls, so a keystroke allocates nothing large.
#[derive(Default)]
struct Scratch {
    /// The weight matrix in use, widened.
    weights: Vec<f32>,
    /// Head inputs or hidden activations, [word][value].
    rows: Vec<f32>,
    /// Word vectors of a chunk, [word][dim].
    vectors: Vec<f32>,
    /// A head's weights with the context folded in.
    folded: Vec<f32>,
}

/// A loaded ranker and its current context. See the module docs.
pub struct Ranker {
    model: Model,
    /// Context vector; empty until a context is set.
    h: Vec<f32>,
    /// Expert the router picked for `h`.
    expert: usize,
    /// [word][c (dim) | features | 1]: what a shortlist word feeds the head,
    /// apart from the context.
    shortlist: Vec<f32>,
    shortlist_len: usize,
    scratch: Scratch,
}

impl Ranker {
    /// Opens a `.rank` file, memory-mapped on unix targets and read into
    /// memory elsewhere. Fails unless the file is exactly as long as its
    /// header says.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            model: Model::load(path)?,
            h: Vec::new(),
            expert: 0,
            shortlist: Vec::new(),
            shortlist_len: 0,
            scratch: Scratch::default(),
        })
    }

    pub fn info(&self) -> &RankerInfo {
        &self.model.info
    }

    /// The context vector (`dim` values), empty before the first context.
    pub fn context(&self) -> &[f32] {
        &self.h
    }

    /// The expert the router picked for the context; 0 for a dense head.
    pub fn expert(&self) -> usize {
        if self.model.info.experts > 0 { self.expert } else { 0 }
    }

    /// Number of words in the shortlist.
    pub fn shortlist_len(&self) -> usize {
        self.shortlist_len
    }

    /// Runs the transformer over the context tokens (n-gram ids as in
    /// [`Ranker::score`]; the last `ctx_len` are used) and picks the expert.
    /// Bit `l` of `languages` says language `l` is enabled. `heads` is the
    /// number of attention heads, which the file doesn't record; it must
    /// divide `dim`.
    pub fn set_context(&mut self, ids: &[u32], offsets: &[u32], languages: u32, heads: usize) -> anyhow::Result<()> {
        let Self { model, scratch, .. } = self;
        let (info, t) = (&model.info, &model.tensors);
        let (d, ctx) = (info.dim, info.ctx_len);
        let tokens = Words::new(ids, offsets, info.buckets)?;
        ensure!(tokens.len() > 0, "the context has no tokens");
        // Each head reads dim / heads values, as in the trainer's view(..., D // h).
        ensure!((1..=d).contains(&heads) && d % heads == 0, "heads must divide the model's dim, {d}");
        let used = tokens.len().min(ctx);
        let (first, pad) = (tokens.len() - used, ctx - used);

        // x[t] = word vector + position. Rows before `pad` are padding, which
        // nothing reads: attention only looks at pad.. and so does the rest.
        let pos = model.f32s(t.pos);
        let mut x = vec![0f32; ctx * d];
        for i in 0..used {
            let row = &mut x[(pad + i) * d..(pad + i + 1) * d];
            model.word_vector(tokens.word(first + i), row);
            for (value, p) in row.iter_mut().zip(&pos[(pad + i) * d..]) {
                *value += p;
            }
        }
        for block in &t.blocks {
            model.block(block, &mut x, pad, heads, &mut scratch.weights);
        }

        let mut h = vec![0f32; d];
        layer_norm(&x[(ctx - 1) * d..], &model.f32s(t.norm_w), &model.f32s(t.norm_b), &mut h);
        let (lang_w, lang_b) = (model.f32s(t.lang_w), model.f32s(t.lang_b));
        for j in 0..d {
            let mut s = lang_b[j];
            for l in 0..info.n_lang {
                let bit = if l < 32 && languages >> l & 1 == 1 { 1.0 } else { 0.0 };
                s += lang_w[j * info.n_lang + l] * bit;
            }
            h[j] += s;
        }
        // Only a NaN or infinite weight in the file gets here.
        if let Some(v) = h.iter().find(|v| !v.is_finite()) {
            bail!("the context vector holds {v}; is the ranker file corrupt?");
        }

        // Picked afresh each time, so a context scores the same whatever came
        // before it.
        let mut expert = 0;
        if info.experts > 0 {
            let (router_w, router_b) = (model.f32s(t.router_w), model.f32s(t.router_b));
            let mut best = f32::NEG_INFINITY;
            for e in 0..info.experts {
                let mut s = router_b[e];
                for j in 0..d {
                    s += router_w[e * d + j] * h[j];
                }
                ensure!(s.is_finite(), "the router scores expert {e} {s}; is the ranker file corrupt?");
                if s > best {
                    best = s;
                    expert = e;
                }
            }
        }
        self.expert = expert;
        self.h = h;
        Ok(())
    }

    /// Scores each word as the next word after the context. `features` holds
    /// `n_feat` finite values per word.
    pub fn score(&mut self, ids: &[u32], offsets: &[u32], features: &[f32]) -> anyhow::Result<Vec<f32>> {
        let expert = self.expert();
        let Self { model, scratch, h, .. } = self;
        let (info, t) = (&model.info, &model.tensors);
        let (d, n_feat) = (info.dim, info.n_feat);
        let words = Words::new(ids, offsets, info.buckets)?;
        let n = words.len();
        check_features(features, n, n_feat)?;
        ensure!(!h.is_empty(), "no context set");

        let inputs = 3 * d + n_feat;
        let cproj_b = model.f32s(t.cproj_b);
        let (main, shared) = model.heads(expert);
        let mut scores = vec![0f32; n];
        let mut v = vec![0f32; d];
        for start in (0..n).step_by(CHUNK) {
            let count = (n - start).min(CHUNK);
            // Each word's head input: [h | c | h*c | features], c its vector
            // projected into the context's space.
            model.decode(t.cproj_w, &mut scratch.weights);
            scratch.rows.resize(count * inputs, 0.0);
            for r in 0..count {
                let input = &mut scratch.rows[r * inputs..(r + 1) * inputs];
                model.word_vector(words.word(start + r), &mut v);
                for i in 0..d {
                    let mut sum = 0f32;
                    for (w, x) in scratch.weights[i * d..(i + 1) * d].iter().zip(&v) {
                        sum += w * x;
                    }
                    let c = cproj_b[i] + sum;
                    input[i] = h[i];
                    input[d + i] = c;
                    input[2 * d + i] = h[i] * c;
                }
                input[3 * d..].copy_from_slice(&features[(start + r) * n_feat..(start + r + 1) * n_feat]);
            }
            for (k, head) in [Some(main), shared].into_iter().flatten().enumerate() {
                model.decode(head.w1, &mut scratch.weights);
                let (b1, w2) = (model.f32s(head.b1), model.f32s(head.w2));
                let mut a = vec![0f32; head.units];
                for r in 0..count {
                    let input = &scratch.rows[r * inputs..(r + 1) * inputs];
                    let s = mlp(input, &scratch.weights, &b1, &w2, head.b2, &mut a);
                    if k == 0 {
                        scores[start + r] = s;
                    } else {
                        scores[start + r] += s;
                    }
                }
            }
        }
        Ok(scores)
    }

    /// Prepares a fixed list of words (the frequent words suggestions are
    /// picked from) for [`Ranker::shortlist_scores`], with features as in
    /// [`Ranker::score`]. Costs `words × (dim + n_feat + 1)` floats until the
    /// next call; an empty list frees them.
    pub fn build_shortlist(&mut self, ids: &[u32], offsets: &[u32], features: &[f32]) -> anyhow::Result<()> {
        let Self { model, scratch, .. } = self;
        let (info, t) = (&model.info, &model.tensors);
        let (d, n_feat) = (info.dim, info.n_feat);
        let words = Words::new(ids, offsets, info.buckets)?;
        let n = words.len();
        check_features(features, n, n_feat)?;

        let cols = d + n_feat + 1;
        let cproj_b = model.f32s(t.cproj_b);
        model.decode(t.cproj_w, &mut scratch.weights);
        let mut x = vec![0f32; n * cols];
        for start in (0..n).step_by(CHUNK) {
            let count = (n - start).min(CHUNK);
            scratch.vectors.resize(count * d, 0.0);
            for r in 0..count {
                model.word_vector(words.word(start + r), &mut scratch.vectors[r * d..(r + 1) * d]);
            }
            // c = v · cprojᵀ + bias, the chunk's words at once.
            scratch.rows.resize(count * d, 0.0);
            gemm(true, count, d, d, &scratch.vectors, &scratch.weights, &mut scratch.rows);
            for r in 0..count {
                let row = &mut x[(start + r) * cols..(start + r + 1) * cols];
                for i in 0..d {
                    row[i] = scratch.rows[r * d + i] + cproj_b[i];
                }
                row[d..d + n_feat].copy_from_slice(&features[(start + r) * n_feat..(start + r + 1) * n_feat]);
                row[cols - 1] = 1.0;
            }
        }
        self.shortlist = x;
        self.shortlist_len = n;
        Ok(())
    }

    /// Scores every shortlist word after the context: the same math as
    /// [`Ranker::score`], as matrix products over the whole list.
    ///
    /// A word's head input is [h | c | h*c | features], and since
    /// (h*c)·W = c·(diag(h)·W), the context folds into one small matrix K
    /// per call; every word then scores as relu(X·K)·w2, with
    /// X = [c | features | 1] built once per shortlist.
    pub fn shortlist_scores(&mut self) -> anyhow::Result<Vec<f32>> {
        ensure!(!self.h.is_empty(), "no context set");
        let expert = self.expert();
        let (main, shared) = self.model.heads(expert);
        let mut scores = vec![main.b2 + shared.map_or(0.0, |s| s.b2); self.shortlist_len];
        for head in [Some(main), shared].into_iter().flatten() {
            self.shortlist_head(head, &mut scores);
        }
        Ok(scores)
    }

    /// scores += relu(X·K)·w2 for one head.
    fn shortlist_head(&mut self, head: Head, scores: &mut [f32]) {
        let Self { model, scratch, h, shortlist, shortlist_len, .. } = self;
        let (d, n_feat, units) = (model.info.dim, model.info.n_feat, head.units);
        let cols = d + n_feat + 1;

        // K's rows: for c, W[c] + diag(h)·W[h*c]; for the features, theirs
        // from W; last, the bias row b1 + hᵀ·W[h], which meets X's column of 1s.
        model.decode(head.w1, &mut scratch.weights);
        let w = &scratch.weights;
        let k = &mut scratch.folded;
        k.resize(cols * units, 0.0);
        let (for_c, for_hc) = (&w[d * units..2 * d * units], &w[2 * d * units..3 * d * units]);
        for (i, row) in k[..d * units].chunks_exact_mut(units).enumerate() {
            let (c, hc) = (&for_c[i * units..(i + 1) * units], &for_hc[i * units..(i + 1) * units]);
            for ((value, c), hc) in row.iter_mut().zip(c).zip(hc) {
                *value = c + h[i] * hc;
            }
        }
        k[d * units..(d + n_feat) * units].copy_from_slice(&w[3 * d * units..(3 * d + n_feat) * units]);
        let bias = &mut k[(d + n_feat) * units..];
        halves_to_f32(&model.map.bytes()[head.b1.at..head.b1.at + units * 2], bias);
        gemv(true, d, units, &w[..d * units], h, bias);

        let w2 = model.f32s(head.w2);
        for start in (0..*shortlist_len).step_by(CHUNK) {
            let count = (*shortlist_len - start).min(CHUNK);
            let a = &mut scratch.rows;
            a.resize(count * units, 0.0);
            gemm(false, count, units, cols, &shortlist[start * cols..(start + count) * cols], k, a);
            for value in a.iter_mut() {
                if *value < 0.0 {
                    *value = 0.0;
                }
            }
            gemv(false, count, units, a, &w2, &mut scores[start..start + count]);
        }
    }
}

impl Model {
    /// One transformer block over rows `pad..` of `x` ([token][dim]), in place.
    fn block(&self, b: &Block, x: &mut [f32], pad: usize, heads: usize, weights: &mut Vec<f32>) {
        let (ctx, d) = (self.info.ctx_len, self.info.dim);
        let head_dim = d / heads;
        let mut normed = vec![0f32; d];

        // Per token: [q | k | v], each split across the heads.
        let (n1_w, n1_b, qkv_b) = (self.f32s(b.n1_w), self.f32s(b.n1_b), self.f32s(b.qkv_b));
        self.decode(b.qkv_w, weights);
        let mut qkv = vec![0f32; ctx * 3 * d];
        for t in pad..ctx {
            layer_norm(&x[t * d..(t + 1) * d], &n1_w, &n1_b, &mut normed);
            affine(weights, &qkv_b, &normed, &mut qkv[t * 3 * d..(t + 1) * 3 * d]);
        }

        let mut att = vec![0f32; ctx * d];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut w = vec![0f32; ctx];
        for t in pad..ctx {
            for head in 0..heads {
                let q = &qkv[t * 3 * d + head * head_dim..][..head_dim];
                let mut top = f32::NEG_INFINITY;
                for u in pad..ctx {
                    let k = &qkv[u * 3 * d + d + head * head_dim..][..head_dim];
                    let mut s = 0f32;
                    for j in 0..head_dim {
                        s += q[j] * k[j];
                    }
                    w[u] = s * scale;
                    if w[u] >= top {
                        top = w[u];
                    }
                }
                let mut sum = 0f32;
                for value in &mut w[pad..] {
                    *value = (*value - top).exp();
                    sum += *value;
                }
                for u in pad..ctx {
                    let p = w[u] / sum;
                    let v = &qkv[u * 3 * d + 2 * d + head * head_dim..][..head_dim];
                    let out = &mut att[t * d + head * head_dim..][..head_dim];
                    for j in 0..head_dim {
                        out[j] += p * v[j];
                    }
                }
            }
        }

        // The tokens are independent from here on, so each weight matrix is
        // widened once and applied to all of them before the next one.
        let mut delta = vec![0f32; d];
        self.decode(b.o_w, weights);
        let o_b = self.f32s(b.o_b);
        for t in pad..ctx {
            affine(weights, &o_b, &att[t * d..(t + 1) * d], &mut delta);
            add(&mut x[t * d..(t + 1) * d], &delta);
        }
        let (n2_w, n2_b, f1_b) = (self.f32s(b.n2_w), self.f32s(b.n2_b), self.f32s(b.f1_b));
        self.decode(b.f1_w, weights);
        let mut wide = vec![0f32; ctx * 2 * d];
        for t in pad..ctx {
            layer_norm(&x[t * d..(t + 1) * d], &n2_w, &n2_b, &mut normed);
            let f = &mut wide[t * 2 * d..(t + 1) * 2 * d];
            affine(weights, &f1_b, &normed, f);
            for value in f.iter_mut() {
                if 0.0 >= *value {
                    *value = 0.0;
                }
            }
        }
        self.decode(b.f2_w, weights);
        let f2_b = self.f32s(b.f2_b);
        for t in pad..ctx {
            affine(weights, &f2_b, &wide[t * 2 * d..(t + 1) * 2 * d], &mut delta);
            add(&mut x[t * d..(t + 1) * d], &delta);
        }
    }
}

/// out[i] = bias[i] + weights[i] · input, weights being [out][input].
fn affine(weights: &[f32], bias: &[f32], input: &[f32], out: &mut [f32]) {
    let n = input.len();
    for (i, value) in out.iter_mut().enumerate() {
        let mut s = bias[i];
        for (w, x) in weights[i * n..(i + 1) * n].iter().zip(input) {
            s += w * x;
        }
        *value = s;
    }
}

fn add(x: &mut [f32], delta: &[f32]) {
    for (value, d) in x.iter_mut().zip(delta) {
        *value += d;
    }
}

fn layer_norm(v: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = v.len() as f32;
    let mean = v.iter().fold(0f32, |sum, x| sum + x) / n;
    let variance = v.iter().fold(0f32, |sum, x| sum + (x - mean) * (x - mean)) / n;
    let r = 1.0 / (variance + 1e-5).sqrt();
    for (i, value) in out.iter_mut().enumerate() {
        *value = (v[i] - mean) * r * weight[i] + bias[i];
    }
}

/// relu(input · w1 + b1) · w2 + b2, with `w1` as [input][hidden unit] and
/// `a` as scratch for the hidden layer.
fn mlp(input: &[f32], w1: &[f32], b1: &[f32], w2: &[f32], b2: f32, a: &mut [f32]) -> f32 {
    let units = a.len();
    a.copy_from_slice(b1);
    for (i, &x) in input.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        for (value, w) in a.iter_mut().zip(&w1[i * units..(i + 1) * units]) {
            *value += x * w;
        }
    }
    let mut s = b2;
    for (value, w) in a.iter().zip(w2) {
        if *value > 0.0 {
            s += value * w;
        }
    }
    s
}

/// An IEEE 754 half as the f32 with the same value (every half has one).
fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let fraction = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 if fraction == 0 => 0,
        0 => {
            // Subnormal: shift the top set bit up to where the implicit one goes.
            let shift = fraction.leading_zeros() - 21;
            (113 - shift) << 23 | (fraction << shift & 0x3ff) << 13
        }
        31 => 0x7f80_0000 | fraction << 13,
        _ => (exponent + 112) << 23 | fraction << 13,
    };
    f32::from_bits(sign | magnitude)
}

/// Widens little-endian halves in `src` (two bytes each, at any alignment).
fn halves_to_f32(src: &[u8], out: &mut [f32]) {
    assert_eq!(src.len(), out.len() * 2, "one half per output value");
    #[cfg(all(target_vendor = "apple", target_endian = "little"))]
    {
        if !out.is_empty() {
            accelerate::halves_to_f32(src, out);
        }
    }
    #[cfg(not(all(target_vendor = "apple", target_endian = "little")))]
    for (value, half) in out.iter_mut().zip(src.as_chunks::<2>().0) {
        *value = half_to_f32(u16::from_le_bytes(*half));
    }
}

/// c = a · b, or with `transpose_b` a · bᵀ: `c` is [m][n], `a` is [m][k] and
/// `b` is [k][n], or [n][k] when transposed.
fn gemm(transpose_b: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n, "matrix too small");
    if m == 0 || n == 0 || k == 0 {
        c[..m * n].fill(0.0);
        return;
    }
    #[cfg(target_vendor = "apple")]
    accelerate::gemm(transpose_b, m, n, k, a, b, c);
    // A row of c at a time, reading b in the order it's stored: a row of b
    // adds into the whole row of c, or with b transposed, each row of b is a
    // dot product. Each value of c sums its terms in the same order either way.
    #[cfg(not(target_vendor = "apple"))]
    for (x, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)).take(m) {
        if transpose_b {
            for (value, column) in out.iter_mut().zip(b.chunks_exact(k)) {
                *value = x.iter().zip(column).fold(0.0, |s, (x, w)| s + x * w);
            }
        } else {
            out.fill(0.0);
            for (&x, row) in x.iter().zip(b.chunks_exact(n)) {
                for (value, w) in out.iter_mut().zip(row) {
                    *value += x * w;
                }
            }
        }
    }
}

/// y += a · x, or with `transpose` aᵀ · x, `a` being [rows][cols].
fn gemv(transpose: bool, rows: usize, cols: usize, a: &[f32], x: &[f32], y: &mut [f32]) {
    let (x_len, y_len) = if transpose { (rows, cols) } else { (cols, rows) };
    assert!(a.len() >= rows * cols && x.len() >= x_len && y.len() >= y_len, "matrix too small");
    if rows == 0 || cols == 0 {
        return;
    }
    #[cfg(target_vendor = "apple")]
    accelerate::gemv(transpose, rows, cols, a, x, y);
    #[cfg(not(target_vendor = "apple"))]
    for row in 0..rows {
        for col in 0..cols {
            if transpose {
                y[col] += a[row * cols + col] * x[row];
            } else {
                y[row] += a[row * cols + col] * x[col];
            }
        }
    }
}

/// Apple's BLAS and vImage. A 2000-word shortlist scores in a fraction of a
/// millisecond with them, against several with plain loops.
#[cfg(target_vendor = "apple")]
mod accelerate {
    use std::ffi::{c_int, c_void};

    const ROW_MAJOR: c_int = 101;
    const NO_TRANS: c_int = 111;
    const TRANS: c_int = 112;
    /// kvImageDoNotTile: stay on the calling thread.
    #[cfg(target_endian = "little")]
    const DO_NOT_TILE: u32 = 16;

    #[cfg(target_endian = "little")]
    #[repr(C)]
    struct VImageBuffer {
        data: *mut c_void,
        height: usize,
        width: usize,
        row_bytes: usize,
    }

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
        fn cblas_sgemv(
            order: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            inc_x: c_int,
            beta: f32,
            y: *mut f32,
            inc_y: c_int,
        );
        #[cfg(target_endian = "little")]
        fn vImageConvert_Planar16FtoPlanarF(src: *const VImageBuffer, dest: *const VImageBuffer, flags: u32) -> isize;
    }

    fn int(n: usize) -> c_int {
        c_int::try_from(n).expect("matrix dimension fits a C int")
    }

    /// The caller (`super::gemm`) has checked the slices against the shapes.
    pub fn gemm(transpose_b: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        let (trans_b, ldb) = if transpose_b { (TRANS, k) } else { (NO_TRANS, n) };
        // SAFETY: a holds m×k values, b k×n (n×k transposed) and c m×n.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                trans_b,
                int(m),
                int(n),
                int(k),
                1.0,
                a.as_ptr(),
                int(k),
                b.as_ptr(),
                int(ldb),
                0.0,
                c.as_mut_ptr(),
                int(n),
            );
        }
    }

    /// The caller (`super::gemv`) has checked the slices against the shape.
    pub fn gemv(transpose: bool, rows: usize, cols: usize, a: &[f32], x: &[f32], y: &mut [f32]) {
        let trans = if transpose { TRANS } else { NO_TRANS };
        // SAFETY: a holds rows×cols values; x and y hold cols and rows, or
        // rows and cols when transposed.
        unsafe {
            cblas_sgemv(ROW_MAJOR, trans, int(rows), int(cols), 1.0, a.as_ptr(), int(cols), x.as_ptr(), 1, 1.0, y.as_mut_ptr(), 1);
        }
    }

    /// The caller (`super::halves_to_f32`) has checked `src` is two bytes per
    /// value of `out`, and that there is at least one.
    #[cfg(target_endian = "little")]
    pub fn halves_to_f32(src: &[u8], out: &mut [f32]) {
        let n = out.len();
        let from = VImageBuffer { data: src.as_ptr().cast_mut().cast(), height: 1, width: n, row_bytes: n * 2 };
        let to = VImageBuffer { data: out.as_mut_ptr().cast(), height: 1, width: n, row_bytes: n * 4 };
        // SAFETY: both buffers hold one row of n values; vImage reads the
        // source, at any alignment, and writes only the destination.
        let status = unsafe { vImageConvert_Planar16FtoPlanarF(&from, &to, DO_NOT_TILE) };
        assert_eq!(status, 0, "vImage half conversion failed");
    }
}

/// A file mapped read-only, so its pages stay clean and the kernel can drop
/// them under memory pressure. Off unix, the file's bytes on the heap.
struct Map {
    #[cfg(unix)]
    ptr: *mut libc::c_void,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    data: Vec<u8>,
}

// SAFETY: the mapping is read-only and private to this struct until unmapped.
#[cfg(unix)]
unsafe impl Send for Map {}
#[cfg(unix)]
unsafe impl Sync for Map {}

impl Map {
    #[cfg(unix)]
    fn open(path: &Path) -> anyhow::Result<Self> {
        use std::os::fd::AsRawFd;

        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())?;
        ensure!(len > 0, "the file is empty");
        // SAFETY: a fresh read-only private mapping of a file we hold open;
        // the mapping outlives the descriptor, which mmap allows.
        let ptr =
            unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        ensure!(ptr != libc::MAP_FAILED, "mmap failed: {}", std::io::Error::last_os_error());
        Ok(Self { ptr, len })
    }

    #[cfg(not(unix))]
    fn open(path: &Path) -> anyhow::Result<Self> {
        use std::io::Read;

        let mut data = Vec::new();
        File::open(path)?.read_to_end(&mut data)?;
        Ok(Self { data })
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        // SAFETY: ptr..ptr+len is mapped readable until drop. Truncating the
        // file under us would fault, as with any mapped file.
        unsafe {
            std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len)
        }
        #[cfg(not(unix))]
        &self.data
    }
}

#[cfg(unix)]
impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `open`, unmapped once.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The f32 value as the bytes of a half; only for values a half holds exactly.
    fn half(value: f32) -> [u8; 2] {
        let bits = value.to_bits();
        if value == 0.0 {
            return [0, 0];
        }
        let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..31).contains(&exponent) && bits & 0x1fff == 0, "{value} is not exactly a normal half");
        let half = ((bits >> 16) & 0x8000) as u16 | (exponent as u16) << 10 | ((bits >> 13) & 0x3ff) as u16;
        half.to_le_bytes()
    }

    /// Builds a `.rank` file tensor by tensor.
    struct FileBuilder {
        bytes: Vec<u8>,
    }

    impl FileBuilder {
        fn new(tag: &[u8; 4], header: &[u32]) -> Self {
            let mut bytes = tag.to_vec();
            for field in header {
                bytes.extend_from_slice(&field.to_le_bytes());
            }
            Self { bytes }
        }

        fn f16s(&mut self, values: &[f32]) -> &mut Self {
            for &v in values {
                self.bytes.extend_from_slice(&half(v));
            }
            self
        }

        fn zeros(&mut self, count: usize) -> &mut Self {
            self.f16s(&vec![0.0; count])
        }

        fn write(&self) -> tempfile::NamedTempFile {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), &self.bytes).unwrap();
            file
        }
    }

    /// A model small enough to check by hand: 4 buckets, 2 dims, no
    /// transformer layer, a dense head of 2 hidden units over 1 feature, and
    /// a context of 2 tokens. With no layer, h is the layer norm of the last
    /// token's vector plus its position, plus the language term. With one
    /// expert, that head is behind a router that can only pick it, which is
    /// how a shared head gets used.
    fn tiny(tag: &[u8; 4], bits: u32, experts: u32, shared: bool) -> FileBuilder {
        assert!(experts <= 1, "tiny has one head's weights");
        let (buckets, dim, hidden, n_feat) = (4u32, 2u32, 2u32, 1u32);
        let mut header = vec![buckets, dim, 0, hidden, experts, 2, 8, bits, u32::from(shared), 2, n_feat];
        if tag == b"TKR4" {
            header.push(2);
        }
        let n_lang = if tag == b"TKR4" { 2 } else { 4 };
        let mut f = FileBuilder::new(tag, &header);
        f.f16s(&[1.0, 0.5, 2.0, 1.0]); // embedding scales
        // Embedding rows: [1, 2], [3, -4], [-2, 6], [0, 8].
        if bits == 8 {
            f.bytes.extend([1i8, 2, 3, -4, -2, 6, 0, 8].map(|v| v as u8));
        } else {
            for group in [[1i32, 2, 3, -4], [-2, 6, 0, 8]] {
                let packed = group.iter().enumerate().fold(0u32, |p, (j, v)| p | ((v + 32) as u32) << (6 * j));
                f.bytes.extend_from_slice(&packed.to_le_bytes()[..3]);
            }
        }
        f.f16s(&[0.0, 0.0, 1.0, 0.0]); // positions: the last token gets [1, 0]
        f.zeros(2 * n_lang); // language weights, patched by the tests that need them
        f.f16s(&[0.0, 0.0]); // language bias
        f.f16s(&[1.0, 1.0]).f16s(&[0.0, 0.0]); // final norm: identity
        f.f16s(&[1.0, 0.0, 0.0, 1.0]).f16s(&[0.5, -0.5]); // cproj: identity, bias [0.5, -0.5]
        // Head inputs: h0 h1 c0 c1 h0*c0 h1*c1 feature; two hidden units.
        f.f16s(&[1.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.0, 2.0, 0.5, 0.0, 0.0, 0.5, 4.0, 4.0]);
        f.f16s(&[0.25, -0.25]); // b1
        f.f16s(&[2.0, -1.0]); // w2
        f.f16s(&[0.125]); // b2
        if experts == 1 {
            f.zeros(dim as usize + 1); // router weights and bias
        }
        if shared {
            // Shared head: 2 hidden units that only read the feature.
            f.zeros(12).f16s(&[1.0, -1.0]);
            f.f16s(&[0.0, 0.0]).f16s(&[3.0, 5.0]).f16s(&[1.0]);
        }
        f
    }

    /// Header fields of a test file.
    #[derive(Clone, Copy)]
    struct Shape {
        buckets: u32,
        dim: u32,
        layers: u32,
        hidden: u32,
        experts: u32,
        ctx: u32,
        bits: u32,
        shared: bool,
        expert_hidden: u32,
        n_feat: u32,
        n_lang: u32,
    }

    /// One layer, two experts and a shared head, every size small.
    const SMALL: Shape = Shape {
        buckets: 4,
        dim: 4,
        layers: 1,
        hidden: 2,
        experts: 2,
        ctx: 2,
        bits: 8,
        shared: true,
        expert_hidden: 2,
        n_feat: 1,
        n_lang: 2,
    };

    /// A TKR4 file of `shape` with every weight zero, sized the way
    /// `Model::load` reads it.
    fn zeros(s: Shape) -> FileBuilder {
        let header = [
            s.buckets,
            s.dim,
            s.layers,
            s.hidden,
            s.experts,
            s.ctx,
            8,
            s.bits,
            u32::from(s.shared),
            s.expert_hidden,
            s.n_feat,
            s.n_lang,
        ];
        let mut f = FileBuilder::new(b"TKR4", &header);
        let [buckets, d, layers, hidden, experts, ctx, eh, n_feat, n_lang] =
            [s.buckets, s.dim, s.layers, s.hidden, s.experts, s.ctx, s.expert_hidden, s.n_feat, s.n_lang]
                .map(|n| n as usize);
        f.zeros(buckets);
        let values = buckets * d;
        f.bytes.resize(f.bytes.len() + if s.bits == 8 { values } else { values / 4 * 3 }, 0);
        f.zeros(ctx * d + d * n_lang + d);
        f.zeros(layers * (8 * d * d + 11 * d));
        f.zeros(2 * d + d * d + d);
        let (inputs, heads) = (3 * d + n_feat, experts.max(1));
        f.zeros(heads * (inputs * eh + 2 * eh + 1));
        f.zeros(experts * (d + 1));
        if s.shared {
            f.zeros(inputs * hidden + 2 * hidden + 1);
        }
        f
    }

    /// What `tiny` scores for a word, worked out with plain arithmetic.
    fn expected_tiny(h: [f32; 2], v: [f32; 2], feature: f32) -> f32 {
        let c = [v[0] + 0.5, v[1] - 0.5];
        let input = [h[0], h[1], c[0], c[1], h[0] * c[0], h[1] * c[1], feature];
        let w1 = [[1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [0.0, 2.0], [0.5, 0.0], [0.0, 0.5], [4.0, 4.0]];
        let a0: f32 = 0.25 + input.iter().zip(w1).map(|(x, w)| x * w[0]).sum::<f32>();
        let a1: f32 = -0.25 + input.iter().zip(w1).map(|(x, w)| x * w[1]).sum::<f32>();
        0.125 + a0.max(0.0) * 2.0 - a1.max(0.0)
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * (1.0 + b.abs())
    }

    #[test]
    fn halves_widen_to_the_same_value() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x3555), 0.333_251_95);
        assert_eq!(half_to_f32(0x7bff), 65504.0);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(half_to_f32(0x0400), 2f32.powi(-14));
        assert_eq!(half_to_f32(0x8000).to_bits(), (-0f32).to_bits());
        assert_eq!(half_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn the_bulk_conversion_agrees_with_the_scalar_one_on_every_half() {
        // Odd offset: the file's tensors are not aligned.
        let mut bytes = vec![0u8];
        for bits in 0..=u16::MAX {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let mut out = vec![0f32; 1 << 16];
        halves_to_f32(&bytes[1..], &mut out);
        for (bits, value) in out.iter().enumerate() {
            let expected = half_to_f32(bits as u16);
            if expected.is_nan() {
                assert!(value.is_nan(), "half {bits:#06x}");
            } else {
                assert_eq!(value.to_bits(), expected.to_bits(), "half {bits:#06x}");
            }
        }
    }

    #[test]
    fn matrix_products_match_hand_computed_ones() {
        // [[1, 2, 3], [4, 5, 6]] · [[1, 0], [0, 1], [2, -1]]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0, 0.0, 0.0, 1.0, 2.0, -1.0];
        let mut c = [0f32; 4];
        gemm(false, 2, 2, 3, &a, &b, &mut c);
        assert_eq!(c, [7.0, -1.0, 16.0, -1.0]);
        // The same product with b given transposed.
        let bt = [1.0, 0.0, 2.0, 0.0, 1.0, -1.0];
        gemm(true, 2, 2, 3, &a, &bt, &mut c);
        assert_eq!(c, [7.0, -1.0, 16.0, -1.0]);

        let mut y = [1.0, 1.0];
        gemv(false, 2, 3, &a, &[1.0, 1.0, 1.0], &mut y);
        assert_eq!(y, [7.0, 16.0]);
        let mut y = [0.0, 0.0, 1.0];
        gemv(true, 2, 3, &a, &[1.0, -1.0], &mut y);
        assert_eq!(y, [-3.0, -3.0, -2.0]);
    }

    #[test]
    fn the_header_is_read_and_the_length_must_match_exactly() {
        let file = tiny(b"TKR4", 8, 1, true).write();
        let ranker = Ranker::load(file.path()).unwrap();
        assert_eq!(
            *ranker.info(),
            RankerInfo {
                buckets: 4,
                dim: 2,
                layers: 0,
                ctx_len: 2,
                max_ngrams: 8,
                n_feat: 1,
                n_lang: 2,
                experts: 1,
                hidden: 2,
                expert_hidden: 2,
                has_shared: true,
            }
        );
        assert_eq!(Ranker::load(tiny(b"TKR3", 8, 0, false).write().path()).unwrap().info().n_lang, 4);

        let mut longer = tiny(b"TKR4", 8, 1, true);
        longer.bytes.push(0);
        let error = Ranker::load(longer.write().path()).err().unwrap();
        assert!(format!("{error:#}").contains("its header describes"), "{error:#}");

        let mut shorter = tiny(b"TKR4", 8, 1, true);
        shorter.bytes.pop();
        assert!(Ranker::load(shorter.write().path()).is_err());

        let mut other = tiny(b"TKR4", 8, 1, true);
        other.bytes[3] = b'9';
        let error = Ranker::load(other.write().path()).err().unwrap();
        assert!(format!("{error:#}").contains("no TKR3 or TKR4 tag"), "{error:#}");
    }

    #[test]
    fn a_header_with_absurd_sizes_is_an_error_not_a_crash() {
        let mut f = tiny(b"TKR4", 8, 0, false);
        for field in [0, 1, 2, 4, 9, 10] {
            let mut bytes = f.bytes.clone();
            bytes[4 + field * 4..8 + field * 4].copy_from_slice(&u32::MAX.to_le_bytes());
            std::mem::swap(&mut f.bytes, &mut bytes);
            assert!(Ranker::load(f.write().path()).is_err(), "header field {field}");
            std::mem::swap(&mut f.bytes, &mut bytes);
        }
    }

    #[test]
    fn a_head_with_no_hidden_units_is_an_error() {
        Ranker::load(zeros(SMALL).write().path()).unwrap();
        for shape in [Shape { expert_hidden: 0, ..SMALL }, Shape { hidden: 0, ..SMALL }] {
            let error = Ranker::load(zeros(shape).write().path()).err().unwrap();
            assert!(format!("{error:#}").contains("no hidden units"), "{error:#}");
        }
        // Without a shared head, its size doesn't matter.
        Ranker::load(zeros(Shape { hidden: 0, shared: false, ..SMALL }).write().path()).unwrap();
    }

    #[test]
    fn a_6_bit_embedding_must_be_whole_groups_of_four() {
        // 3 buckets of 2 dims: one group of four and two values left over.
        let partial = Shape { buckets: 3, dim: 2, bits: 6, ..SMALL };
        let error = Ranker::load(zeros(partial).write().path()).err().unwrap();
        assert!(format!("{error:#}").contains("whole groups of 4"), "{error:#}");
        Ranker::load(zeros(Shape { buckets: 2, ..partial }).write().path()).unwrap();
    }

    /// Byte offset of a tensor in a test file, as `Model::load` lays it out.
    fn offset(f: &FileBuilder, tensor: fn(&Tensors) -> F16s) -> usize {
        tensor(&Ranker::load(f.write().path()).unwrap().model.tensors).at
    }

    #[test]
    fn a_context_the_model_cant_score_is_an_error() {
        // With every other weight zero, h is zero, and router bias [0, 1]
        // picks expert 1 for every context.
        let mut f = zeros(SMALL);
        let router_b = offset(&f, |t| t.router_b);
        f.bytes[router_b + 2..router_b + 4].copy_from_slice(&half(1.0));
        let mut ranker = Ranker::load(f.write().path()).unwrap();
        ranker.set_context(&[0], &[0, 1], 0, 1).unwrap();
        assert_eq!(ranker.expert(), 1);

        // A NaN scale for bucket 1: a context reading it gets a NaN h.
        let mut nan_scale = FileBuilder { bytes: f.bytes.clone() };
        let scale = offset(&nan_scale, |t| t.emb_scale) + 2;
        nan_scale.bytes[scale..scale + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let mut ranker = Ranker::load(nan_scale.write().path()).unwrap();
        ranker.set_context(&[0], &[0, 1], 0, 1).unwrap();
        let error = ranker.set_context(&[1], &[0, 1], 0, 1).err().unwrap();
        assert!(format!("{error:#}").contains("context vector holds NaN"), "{error:#}");
        assert_eq!(ranker.expert(), 1, "a failed call leaves the last context");

        // A -inf router weight times h's zero: NaN for expert 0.
        let mut inf_router = FileBuilder { bytes: f.bytes.clone() };
        let router_w = offset(&inf_router, |t| t.router_w);
        inf_router.bytes[router_w..router_w + 2].copy_from_slice(&0xfc00u16.to_le_bytes());
        let mut ranker = Ranker::load(inf_router.write().path()).unwrap();
        let error = ranker.set_context(&[0], &[0, 1], 0, 1).err().unwrap();
        assert!(format!("{error:#}").contains("router scores expert 0 NaN"), "{error:#}");
    }

    #[test]
    fn heads_must_divide_the_dim() {
        let file = zeros(SMALL).write();
        let mut ranker = Ranker::load(file.path()).unwrap();
        for heads in [1, 2, 4] {
            ranker.set_context(&[0], &[0, 1], 0, heads).unwrap();
        }
        let error = ranker.set_context(&[0], &[0, 1], 0, 3).err().unwrap();
        assert!(format!("{error:#}").contains("heads must divide"), "{error:#}");
    }

    #[test]
    fn the_context_vector_is_the_normed_last_token_plus_the_language_term() {
        let mut f = tiny(b"TKR4", 8, 0, false);
        // Language weights [dim][language]: language 1 adds [0.5, -1] to h.
        let lang_w = 4 + 12 * 4 + 4 * 2 + 8 + 4 * 2;
        f.bytes[lang_w..lang_w + 8].copy_from_slice(&[half(0.0), half(0.5), half(0.0), half(-1.0)].concat());
        let file = f.write();
        let mut ranker = Ranker::load(file.path()).unwrap();
        assert!(ranker.context().is_empty());

        // One token of buckets 0 and 1: mean of [1, 2]·1 and [3, -4]·0.5 is
        // [1.25, 0]; plus the last position [1, 0] gives [2.25, 0], whose
        // layer norm is [1, -1] (up to the epsilon).
        ranker.set_context(&[0, 1], &[0, 2], 0b01, 1).unwrap();
        let h = ranker.context().to_vec();
        assert!(close(h[0], 1.0) && close(h[1], -1.0), "{h:?}");
        assert_eq!(ranker.expert(), 0);

        ranker.set_context(&[0, 1], &[0, 2], 0b10, 1).unwrap();
        let with_language = ranker.context().to_vec();
        assert!(close(with_language[0], 1.5) && close(with_language[1], -2.0), "{with_language:?}");

        // Only the last ctx_len tokens count, and a shorter context is padded
        // in front, so the last token still sits at the last position.
        ranker.set_context(&[3, 2, 0, 1], &[0, 1, 2, 4], 0b01, 1).unwrap();
        assert_eq!(ranker.context(), h);
    }

    #[test]
    fn scores_match_the_head_worked_out_by_hand() {
        for (tag, bits) in [(b"TKR4", 8), (b"TKR3", 8), (b"TKR4", 6)] {
            let file = tiny(tag, bits, 0, false).write();
            let mut ranker = Ranker::load(file.path()).unwrap();
            ranker.set_context(&[0, 1], &[0, 2], 0, 1).unwrap();
            let h = [ranker.context()[0], ranker.context()[1]];
            // Words: bucket 2 alone ([-2, 6]·2), buckets 1 and 3 (mean of
            // [1.5, -2] and [0, 8]), and a word with no n-grams (zeros).
            let scores = ranker.score(&[2, 1, 3], &[0, 1, 3, 3], &[0.0, 1.0, 0.5]).unwrap();
            let expected = [
                expected_tiny(h, [-4.0, 12.0], 0.0),
                expected_tiny(h, [0.75, 3.0], 1.0),
                expected_tiny(h, [0.0, 0.0], 0.5),
            ];
            for (score, expected) in scores.iter().zip(expected) {
                assert!(close(*score, expected), "{tag:?} {bits}-bit: {scores:?} vs {expected:?}");
            }
        }
    }

    #[test]
    fn the_shared_head_adds_to_the_score() {
        let plain = tiny(b"TKR4", 8, 1, false).write();
        let shared = tiny(b"TKR4", 8, 1, true).write();
        let (mut a, mut b) = (Ranker::load(plain.path()).unwrap(), Ranker::load(shared.path()).unwrap());
        a.set_context(&[0], &[0, 1], 0, 1).unwrap();
        b.set_context(&[0], &[0, 1], 0, 1).unwrap();
        let without = a.score(&[2, 2], &[0, 1, 2], &[2.0, -2.0]).unwrap();
        let with = b.score(&[2, 2], &[0, 1, 2], &[2.0, -2.0]).unwrap();
        // The shared head is relu(±feature) · [3, 5] + 1.
        assert!(close(with[0] - without[0], 2.0 * 3.0 + 1.0), "{with:?} {without:?}");
        assert!(close(with[1] - without[1], 2.0 * 5.0 + 1.0), "{with:?} {without:?}");
    }

    #[test]
    fn features_must_be_finite() {
        let file = tiny(b"TKR4", 8, 0, false).write();
        let mut ranker = Ranker::load(file.path()).unwrap();
        ranker.set_context(&[0], &[0, 1], 0, 1).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let features = [0.5, bad];
            let error = ranker.score(&[0, 1], &[0, 1, 2], &features).err().unwrap();
            assert!(format!("{error:#}").contains("feature 0 of word 1"), "{error:#}");
            let error = ranker.build_shortlist(&[0, 1], &[0, 1, 2], &features).err().unwrap();
            assert!(format!("{error:#}").contains("must be finite"), "{error:#}");
        }
    }

    #[test]
    fn a_dense_model_ignores_its_shared_head() {
        // model.py's head() returns before the shared head when there are no
        // experts, so a dense file's shared weights are untrained.
        let plain = tiny(b"TKR4", 8, 0, false).write();
        let shared = tiny(b"TKR4", 8, 0, true).write();
        let (mut a, mut b) = (Ranker::load(plain.path()).unwrap(), Ranker::load(shared.path()).unwrap());
        assert!(b.info().has_shared);
        let (ids, offsets, features) = ([2, 2], [0, 1, 2], [2.0, -2.0]);
        a.set_context(&[0], &[0, 1], 0, 1).unwrap();
        b.set_context(&[0], &[0, 1], 0, 1).unwrap();
        let expected = a.score(&ids, &offsets, &features).unwrap();
        assert_eq!(b.score(&ids, &offsets, &features).unwrap(), expected);
        b.build_shortlist(&ids, &offsets, &features).unwrap();
        for (score, expected) in b.shortlist_scores().unwrap().iter().zip(&expected) {
            assert!(close(*score, *expected), "{score} vs {expected}");
        }
    }

    #[test]
    fn the_shortlist_gives_the_scores_of_score() {
        for shared in [false, true] {
            let file = tiny(b"TKR4", 8, u32::from(shared), shared).write();
            let mut ranker = Ranker::load(file.path()).unwrap();
            // More words than one chunk, to cross a chunk boundary.
            let n = CHUNK + 3;
            let ids: Vec<u32> = (0..n as u32 * 2).map(|i| (i * 7 + i / 3) % 4).collect();
            let offsets: Vec<u32> = (0..=n as u32).map(|i| i * 2).collect();
            let features: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
            ranker.build_shortlist(&ids, &offsets, &features).unwrap();
            assert_eq!(ranker.shortlist_len(), n);
            assert!(ranker.shortlist_scores().is_err(), "no context yet");

            for context in [[0u32, 1], [3, 2]] {
                ranker.set_context(&context, &[0, 1, 2], 0, 2).unwrap();
                let one_by_one = ranker.score(&ids, &offsets, &features).unwrap();
                let at_once = ranker.shortlist_scores().unwrap();
                assert_eq!(at_once.len(), n);
                for (a, b) in at_once.iter().zip(&one_by_one) {
                    assert!(close(*a, *b), "{a} vs {b}");
                }
            }

            ranker.build_shortlist(&[], &[], &[]).unwrap();
            assert!(ranker.shortlist_scores().unwrap().is_empty());
        }
    }

    #[test]
    fn bad_input_is_an_error() {
        let file = tiny(b"TKR4", 8, 0, false).write();
        let mut ranker = Ranker::load(file.path()).unwrap();
        assert!(ranker.score(&[0], &[0, 1], &[0.0]).is_err(), "no context yet");
        assert!(ranker.set_context(&[], &[], 0, 1).is_err(), "no tokens");
        assert!(ranker.set_context(&[4], &[0, 1], 0, 1).is_err(), "id past the buckets");
        assert!(ranker.set_context(&[0], &[0, 2], 0, 1).is_err(), "offsets past the ids");
        assert!(ranker.set_context(&[0, 1], &[1, 0], 0, 1).is_err(), "offsets going backwards");
        assert!(ranker.set_context(&[0], &[0, 1], 0, 0).is_err(), "no heads");
        assert!(ranker.set_context(&[0], &[0, 1], 0, 3).is_err(), "more heads than dims");
        ranker.set_context(&[0], &[0, 1], 0, 1).unwrap();
        assert!(ranker.score(&[0], &[0, 1], &[]).is_err(), "missing features");
        assert!(ranker.build_shortlist(&[0], &[0, 1], &[0.0, 0.0]).is_err(), "too many features");
    }

    /// A ranker the trainer made: one transformer layer, a router over two
    /// experts and a shared head, written by TsumuKey's export.py. The
    /// expected values are the trainer's own forward pass over the same
    /// weights, and `testdata/make_ranker_fixture.py` makes both.
    #[test]
    fn a_trained_model_scores_what_the_trainer_scores() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), include_bytes!("testdata/ranker-moe-tiny.rank")).unwrap();
        let mut ranker = Ranker::load(file.path()).unwrap();
        assert_eq!(
            *ranker.info(),
            RankerInfo {
                buckets: 16,
                dim: 8,
                layers: 1,
                ctx_len: 4,
                max_ngrams: 8,
                n_feat: 4,
                n_lang: 2,
                experts: 2,
                hidden: 5,
                expert_hidden: 3,
                has_shared: true,
            }
        );
        let fixture: serde_json::Value = serde_json::from_str(include_str!("testdata/ranker-moe-tiny.json")).unwrap();
        let floats = |v: &serde_json::Value| -> Vec<f32> {
            v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
        };
        // Words, or context tokens, as the two arrays the ranker takes.
        let flatten = |v: &serde_json::Value| -> (Vec<u32>, Vec<u32>) {
            let (mut ids, mut offsets) = (Vec::new(), vec![0]);
            for word in v.as_array().unwrap() {
                ids.extend(word.as_array().unwrap().iter().map(|id| id.as_u64().unwrap() as u32));
                offsets.push(ids.len() as u32);
            }
            (ids, offsets)
        };
        let heads = fixture["heads"].as_u64().unwrap() as usize;
        let (word_ids, word_offsets) = flatten(&fixture["words"]);
        let features = floats(&fixture["features"]);
        ranker.build_shortlist(&word_ids, &word_offsets, &features).unwrap();

        let mut worst = 0f32;
        let mut experts = [0; 2];
        for (n, case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
            let (ids, offsets) = flatten(&case["tokens"]);
            ranker.set_context(&ids, &offsets, case["languages"].as_u64().unwrap() as u32, heads).unwrap();
            let expert = case["expert"].as_u64().unwrap() as usize;
            assert_eq!(ranker.expert(), expert, "case {n}");
            experts[expert] += 1;
            let one_by_one = ranker.score(&word_ids, &word_offsets, &features).unwrap();
            let at_once = ranker.shortlist_scores().unwrap();
            let got = ranker.context().iter().chain(&one_by_one).chain(&at_once);
            let expected = floats(&case["context"]).into_iter().chain(floats(&case["scores"]).repeat(2));
            for (a, b) in got.zip(expected) {
                worst = worst.max((a - b).abs() / (1.0 + b.abs()));
            }
        }
        eprintln!("worst relative difference from the trainer: {worst:e}");
        assert!(worst < 1e-5, "{worst:e}");
        assert!(experts.iter().all(|&count| count >= 2), "cases per expert: {experts:?}");
    }

    /// With `SPINDLL_RANKER` set to a real `.rank` file: two heads and many
    /// contexts through a trained transformer, checking the two scoring paths
    /// against each other. `cargo test ranker -- --ignored`.
    #[test]
    #[ignore] // requires a ranker file
    fn a_real_model_scores_its_shortlist_as_it_scores_words() {
        let path = std::env::var("SPINDLL_RANKER").expect("set SPINDLL_RANKER to a .rank file");
        let mut ranker = Ranker::load(Path::new(&path)).unwrap();
        let info = ranker.info().clone();
        let n = 600;
        let per_word = info.max_ngrams.min(12) as u32;
        let ids: Vec<u32> = (0..n * per_word).map(|i| i.wrapping_mul(2_654_435_761) % info.buckets as u32).collect();
        let offsets: Vec<u32> = (0..=n).map(|i| i * per_word).collect();
        let features: Vec<f32> = (0..n as usize * info.n_feat).map(|i| (i % 7) as f32 / 8.0).collect();
        ranker.build_shortlist(&ids, &offsets, &features).unwrap();
        for tokens in 1..=info.ctx_len + 2 {
            let count = tokens * per_word as usize;
            ranker.set_context(&ids[..count], &offsets[..=tokens], 0b11, 4).unwrap();
            assert!(ranker.context().iter().all(|v| v.is_finite()));
            let one_by_one = ranker.score(&ids, &offsets, &features).unwrap();
            let at_once = ranker.shortlist_scores().unwrap();
            for (a, b) in at_once.iter().zip(&one_by_one) {
                assert!((a - b).abs() < 1e-3, "{a} vs {b} with {tokens} tokens");
            }
        }
    }
}
