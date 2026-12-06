// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use hf_hub::api::sync::Api;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Quant selection
// ---------------------------------------------------------------------------

/// Quant preference order for default GGUF selection. Lower index = more
/// preferred. q4_k_m is the de-facto local-inference standard; fp16/bf16/f32
/// are research-precision and 3–4× the size, so they're deprioritized.
/// Override with `--quant` to pick a specific variant.
pub(crate) const QUANT_PRIORITY: &[&str] = &[
    "q4_k_m", "q5_k_m", "q4_k_s", "q5_k_s",
    "q4_0", "q5_0",
    "q3_k_m", "q3_k_s",
    "q8_0", "q2_k",
];

/// Full-precision tags used as fallback quant labels when no quantized
/// variant string appears in the filename. `f16` comes after `bf16`, which
/// contains it: ggml-org's GGUFs spell half precision `f16`, others `fp16`.
const FULL_PRECISION: &[&str] = &["fp16", "bf16", "f32", "f16"];

/// Repo files worth mirroring for an MLX model: weights, configs/tokenizers,
/// and the standalone `chat_template.jinja` newer repos ship — the template
/// used to live inside tokenizer_config.json, and without the file the MLX
/// bridge falls back to generic ChatML, which breaks VLM image-token
/// insertion (#82).
fn is_mlx_repo_file(name: &str) -> bool {
    name.ends_with(".safetensors")
        || name.ends_with(".json")
        || name.ends_with(".txt")
        || name.ends_with(".model")
        || name.ends_with(".jinja")
}

/// Whether `--quant <quant>` names `filename`. Repos spell quants in either
/// case (`qwen2.5-0.5b-instruct-q4_k_m.gguf`, `SmolVLM-256M-Instruct-Q8_0.gguf`),
/// and `list` always prints them lowercase, so the match ignores case.
fn quant_matches(filename: &str, quant: &str) -> bool {
    filename.to_lowercase().contains(&quant.to_lowercase())
}

/// Extract a quant tag from a GGUF filename, e.g.
///   "qwen2.5-3b-instruct-q4_k_m.gguf" -> Some("q4_k_m")
///   "qwen2.5-3b-instruct-fp16-00001-of-00002.gguf" -> Some("fp16")
///   "model.gguf" -> None
pub(crate) fn extract_quant(filename: &str) -> Option<&'static str> {
    let lower = filename.to_lowercase();
    QUANT_PRIORITY.iter().chain(FULL_PRECISION.iter()).find(|&q| lower.contains(q)).map(|v| v as _)
}

/// If `filename` matches the split-GGUF naming pattern
/// (e.g. `model-fp16-00001-of-00002.gguf`), returns the common stem
/// shared by all shards (`model-fp16`).
fn split_shard_stem(filename: &str) -> Option<&str> {
    let base = filename.strip_suffix(".gguf")?;
    let dash_of = base.rfind("-of-")?;
    let after_of = &base[dash_of + 4..];
    if after_of.is_empty() || !after_of.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let before_of = &base[..dash_of];
    let last_dash = before_of.rfind('-')?;
    let part_num = &before_of[last_dash + 1..];
    if part_num.is_empty() || !part_num.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(&before_of[..last_dash])
}

/// Lower rank = more preferred. Files that don't match any known quant
/// fall between the priority list and full-precision; fp16/bf16/f32/f16 sort
/// last so we don't accidentally pull a 6 GB research weight when a 2 GB
/// inference quant exists alongside it.
pub(crate) fn rank_quant(filename: &str) -> usize {
    let lower = filename.to_lowercase();
    for (i, q) in QUANT_PRIORITY.iter().enumerate() {
        if lower.contains(q) {
            return i;
        }
    }
    if FULL_PRECISION.iter().any(|tag| lower.contains(tag)) {
        return usize::MAX;
    }
    QUANT_PRIORITY.len()
}

// ---------------------------------------------------------------------------
// Combined HF downloader (auto-detects GGUF vs MLX from repo contents)
// ---------------------------------------------------------------------------

/// Result of an auto-detected HuggingFace download.
pub enum HfDownload {
    /// A single GGUF file was downloaded.
    Gguf {
        /// Path to the downloaded (or symlinked) GGUF file.
        path: PathBuf,
        /// Filename portion, used as the registry key suffix.
        filename: String,
        /// File size in bytes.
        size: u64,
        /// SHA-256 digest.
        digest: String,
        /// Path to the multimodal projector GGUF, if one was found alongside.
        mmproj_path: Option<PathBuf>,
    },
    /// An MLX safetensors directory was downloaded.
    Mlx {
        /// Path to the directory containing config.json + safetensors shards.
        dir: PathBuf,
        /// Sum of all downloaded file sizes.
        size: u64,
        /// SHA-256 digest of `config.json` (model version identifier).
        digest: String,
    },
}

/// Download a model from HuggingFace, auto-detecting the format:
/// - Repo contains `.gguf` files → downloads the best-matching GGUF.
/// - Repo contains `config.json` + `.safetensors` but no GGUF → downloads MLX directory.
pub fn download_hf_auto(
    repo_id: &str,
    quant: Option<&str>,
    dest_dir: &Path,
) -> anyhow::Result<HfDownload> {
    let api = Api::new()?;
    let repo = api.model(repo_id.to_string());
    let info = repo.info()?;

    // Exclude mmproj GGUFs (vision adapter, not language weights).
    let gguf_files: Vec<_> = info
        .siblings
        .iter()
        .filter(|s| {
            let name = s.rfilename.as_str();
            name.ends_with(".gguf") && !name.to_lowercase().contains("mmproj")
        })
        .collect();

    if !gguf_files.is_empty() {
        // --- GGUF path ---
        let target = if let Some(q) = quant {
            gguf_files
                .iter()
                .find(|s| quant_matches(&s.rfilename, q))
                .ok_or_else(|| anyhow::anyhow!("no file matching '{q}' in {repo_id}"))?
        } else {
            // No quant specified — pick the lowest-ranked variant. Stable: ties
            // resolve in API order via min_by_key's first-wins semantics.
            let picked = gguf_files
                .iter()
                .min_by_key(|s| rank_quant(&s.rfilename))
                .expect("non-empty checked above");
            tracing::info!(
                file = %picked.rfilename,
                "no --quant specified, picked default by quant priority (q4_k_m > q5_k_m > q4_0 > … > fp16); pass --quant to override"
            );
            picked
        };

        // Collect all shards if the target is part of a split GGUF.
        let targets: Vec<&str> = if let Some(stem) = split_shard_stem(&target.rfilename) {
            let mut shards: Vec<&str> = gguf_files
                .iter()
                .filter(|s| split_shard_stem(&s.rfilename) == Some(stem))
                .map(|s| s.rfilename.as_str())
                .collect();
            shards.sort();
            shards
        } else {
            vec![&target.rfilename]
        };

        std::fs::create_dir_all(dest_dir)?;
        let mut total_size: u64 = 0;
        let mut first_dest = None;

        for filename in &targets {
            tracing::info!(file = %filename, "downloading GGUF");
            let cached = repo.get(filename)?;
            let dest = dest_dir.join(filename);
            super::link_or_copy_if_missing(&cached, &dest)?;
            total_size += std::fs::metadata(&cached)?.len();
            if first_dest.is_none() {
                first_dest = Some(dest);
            }
        }

        let first = first_dest.expect("targets is non-empty");
        let digest = sha256_file(&first)?;

        // Download mmproj sibling if present (e.g. *mmproj*.gguf).
        let mmproj_path = {
            let mmproj_sibling = info
                .siblings
                .iter()
                .find(|s| {
                    let lower = s.rfilename.to_lowercase();
                    lower.contains("mmproj") && lower.ends_with(".gguf")
                });
            if let Some(mmproj) = mmproj_sibling {
                tracing::info!(file = %mmproj.rfilename, "downloading mmproj");
                let cached = repo.get(&mmproj.rfilename)?;
                let dest = dest_dir.join(&mmproj.rfilename);
                super::link_or_copy_if_missing(&cached, &dest)?;
                Some(dest)
            } else {
                None
            }
        };

        tracing::info!(path = %first.display(), shards = targets.len(), "GGUF download complete");
        return Ok(HfDownload::Gguf {
            path: first,
            filename: target.rfilename.clone(),
            size: total_size,
            digest,
            mmproj_path,
        });
    }

    // --- MLX path ---
    let mlx_files: Vec<_> = info
        .siblings
        .iter()
        .filter(|s| is_mlx_repo_file(&s.rfilename))
        .collect();

    let has_safetensors = mlx_files.iter().any(|s| s.rfilename.ends_with(".safetensors"));
    let has_config      = mlx_files.iter().any(|s| s.rfilename == "config.json");

    if !has_safetensors || !has_config {
        anyhow::bail!(
            "no GGUF files found and no MLX safetensors + config.json in '{repo_id}'"
        );
    }

    std::fs::create_dir_all(dest_dir)?;
    let mut total_size = 0u64;

    for sibling in &mlx_files {
        tracing::info!(file = %sibling.rfilename, "downloading MLX");
        let cached = repo.get(&sibling.rfilename)?;

        let dest = dest_dir.join(&sibling.rfilename);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        super::link_or_copy_if_missing(&cached, &dest)?;

        total_size += std::fs::metadata(&cached).map(|m| m.len()).unwrap_or(0);
    }

    let config_path = dest_dir.join("config.json");
    let digest = sha256_file(&config_path)?;

    tracing::info!(
        path  = %dest_dir.display(),
        files = mlx_files.len(),
        "MLX download complete"
    );
    Ok(HfDownload::Mlx {
        dir: dest_dir.to_path_buf(),
        size: total_size,
        digest,
    })
}

/// MLX per-token KV bytes from `config.json`:
/// `2 (K+V) × n_layers × n_kv_heads × head_dim × 2 (fp16)`. 0 if missing fields.
pub fn kv_bpt_from_mlx_config(config: &serde_json::Value) -> u64 {
    fn calc(c: &serde_json::Value) -> Option<u64> {
        let n_layers = c.get("num_hidden_layers")?.as_u64()?;
        let n_heads = c.get("num_attention_heads")?.as_u64()?;
        let n_kv_heads = c
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(n_heads);
        // gemma-3 and Qwen3 name a head size hidden_size / heads gets wrong.
        let head_dim = match c.get("head_dim").and_then(|v| v.as_u64()) {
            Some(d) => d,
            None => c.get("hidden_size")?.as_u64()?.checked_div(n_heads)?,
        };
        (head_dim > 0).then(|| 2 * n_layers * n_kv_heads * head_dim * 2)
    }
    // A vision model keeps its language model's settings in text_config.
    calc(config)
        .or_else(|| calc(config.get("text_config")?))
        .unwrap_or(0)
}

/// Read `model_type` and `_name_or_path` from an MLX model's `config.json`.
///
/// Returns `(architecture, model_name)`.
pub fn read_mlx_metadata(dir: &Path) -> (String, String) {
    let Ok(content) = std::fs::read_to_string(dir.join("config.json")) else {
        return (String::new(), String::new());
    };
    let Ok(json): Result<serde_json::Value, _> = serde_json::from_str(&content) else {
        return (String::new(), String::new());
    };

    let arch = json
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let name = json
        .get("_name_or_path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    (arch, name)
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Compute SHA-256 digest of a file, returned as `"sha256:<hex>"`.
pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

/// Check that a file starts with the GGUF magic bytes.
pub fn validate_gguf(path: &Path) -> anyhow::Result<()> {
    let mut f = std::fs::File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;

    if &magic != b"GGUF" {
        anyhow::bail!(
            "not a valid GGUF file (magic: {:02x}{:02x}{:02x}{:02x}): {}",
            magic[0], magic[1], magic[2], magic[3],
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_matches_whatever_the_case() {
        // `list` prints q8_0 for this file, and that is what users type.
        assert!(quant_matches("SmolVLM-256M-Instruct-Q8_0.gguf", "q8_0"));
        assert!(quant_matches("SmolVLM-256M-Instruct-Q8_0.gguf", "Q8_0"));
        assert!(quant_matches("qwen2.5-0.5b-instruct-q4_k_m.gguf", "Q4_K_M"));
        assert!(!quant_matches("qwen2.5-0.5b-instruct-q4_k_m.gguf", "q8_0"));
    }

    #[test]
    fn f16_is_a_full_precision_tag() {
        // ggml-org's GGUFs spell half precision `f16`, not `fp16`.
        assert_eq!(extract_quant("SmolVLM-256M-Instruct-f16.gguf"), Some("f16"));
        assert_eq!(extract_quant("model-bf16.gguf"), Some("bf16"));
        assert_eq!(extract_quant("model-fp16.gguf"), Some("fp16"));
        assert_eq!(rank_quant("SmolVLM-256M-Instruct-f16.gguf"), usize::MAX);
        assert!(rank_quant("SmolVLM-256M-Instruct-Q8_0.gguf") < rank_quant("SmolVLM-256M-Instruct-f16.gguf"));
    }

    #[test]
    fn q4_k_m_beats_fp16_and_q8() {
        let files = [
            "qwen2.5-3b-instruct-fp16-00001-of-00002.gguf",
            "qwen2.5-3b-instruct-q4_k_m.gguf",
            "qwen2.5-3b-instruct-q8_0.gguf",
        ];
        let picked = files.iter().min_by_key(|f| rank_quant(f)).unwrap();
        assert_eq!(*picked, "qwen2.5-3b-instruct-q4_k_m.gguf");
    }

    #[test]
    fn q5_k_m_beats_q8_when_no_q4() {
        let files = [
            "model-q8_0.gguf",
            "model-q5_k_m.gguf",
            "model-fp16.gguf",
        ];
        let picked = files.iter().min_by_key(|f| rank_quant(f)).unwrap();
        assert_eq!(*picked, "model-q5_k_m.gguf");
    }

    #[test]
    fn unknown_quant_beats_fp16() {
        let files = ["model-iq4_xs.gguf", "model-fp16.gguf"];
        let picked = files.iter().min_by_key(|f| rank_quant(f)).unwrap();
        assert_eq!(*picked, "model-iq4_xs.gguf");
    }

    #[test]
    fn case_insensitive() {
        assert_eq!(rank_quant("Model-Q4_K_M.gguf"), 0);
        assert_eq!(rank_quant("Model-FP16.gguf"), usize::MAX);
    }

    #[test]
    fn fp16_only_repo_picks_first() {
        // Pathological case: only fp16 variants available. Ties go to API
        // order — caller still gets *something*.
        let files = ["model-fp16-2.gguf", "model-fp16-1.gguf"];
        let picked = files.iter().min_by_key(|f| rank_quant(f)).unwrap();
        assert_eq!(*picked, "model-fp16-2.gguf");
    }

    #[test]
    fn mlx_repo_file_filter_includes_chat_template_jinja() {
        assert!(is_mlx_repo_file("chat_template.jinja"));
        assert!(is_mlx_repo_file("model-00001-of-00002.safetensors"));
        assert!(is_mlx_repo_file("tokenizer_config.json"));
        assert!(is_mlx_repo_file("merges.txt"));
        assert!(!is_mlx_repo_file("README.md"));
        assert!(!is_mlx_repo_file("model.gguf"));
    }

    #[test]
    fn extract_quant_finds_q4_k_m() {
        assert_eq!(extract_quant("qwen2.5-3b-instruct-q4_k_m.gguf"), Some("q4_k_m"));
    }

    #[test]
    fn extract_quant_finds_fp16_in_sharded_name() {
        assert_eq!(
            extract_quant("qwen2.5-3b-instruct-fp16-00001-of-00002.gguf"),
            Some("fp16")
        );
    }

    #[test]
    fn extract_quant_case_insensitive() {
        assert_eq!(extract_quant("Model-Q4_K_M.gguf"), Some("q4_k_m"));
        assert_eq!(extract_quant("Model-FP16.gguf"), Some("fp16"));
    }

    #[test]
    fn extract_quant_returns_none_when_no_match() {
        assert_eq!(extract_quant("model.gguf"), None);
    }

    #[test]
    fn split_shard_stem_detects_sharded_gguf() {
        assert_eq!(
            split_shard_stem("qwen2.5-3b-instruct-fp16-00001-of-00002.gguf"),
            Some("qwen2.5-3b-instruct-fp16")
        );
        assert_eq!(
            split_shard_stem("qwen2.5-3b-instruct-fp16-00002-of-00002.gguf"),
            Some("qwen2.5-3b-instruct-fp16")
        );
    }

    #[test]
    fn split_shard_stem_returns_none_for_single_file() {
        assert_eq!(split_shard_stem("model-q4_k_m.gguf"), None);
        assert_eq!(split_shard_stem("model-fp16.gguf"), None);
    }

    #[test]
    fn shard_collection_filters_and_sorts() {
        let files = [
            "model-fp16-00003-of-00003.gguf",
            "model-fp16-00001-of-00003.gguf",
            "README.md",
            "model-q4_k_m.gguf",
            "model-fp16-00002-of-00003.gguf",
        ];
        let stem = split_shard_stem("model-fp16-00001-of-00003.gguf").unwrap();
        let mut shards: Vec<&str> = files
            .iter()
            .filter(|f| split_shard_stem(f) == Some(stem))
            .copied()
            .collect();
        shards.sort();
        assert_eq!(shards, vec![
            "model-fp16-00001-of-00003.gguf",
            "model-fp16-00002-of-00003.gguf",
            "model-fp16-00003-of-00003.gguf",
        ]);
    }

    /// Regression: locks KV math. Numbers from Qwen3-0.6B-4bit config.json,
    /// whose heads are 128 wide, not hidden_size / heads = 64.
    #[test]
    fn kv_bpt_matches_qwen3_0_6b_shape() {
        let cfg = serde_json::json!({
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "hidden_size": 1024,
            "head_dim": 128,
        });
        // 2 × 28 × 8 × 128 × 2
        assert_eq!(kv_bpt_from_mlx_config(&cfg), 114_688);
    }

    /// From the configs of mlx-community's 4-bit conversions.
    #[test]
    fn kv_bpt_reads_the_head_size_and_a_vision_models_text_config() {
        let gemma_3_1b = serde_json::json!({
            "num_hidden_layers": 26, "num_attention_heads": 4, "num_key_value_heads": 1,
            "hidden_size": 1152, "head_dim": 256,
        });
        // 2 × 26 × 1 × 256 × 2, where hidden_size / heads would give 288.
        assert_eq!(kv_bpt_from_mlx_config(&gemma_3_1b), 26_624);
        let smolvlm_256m = serde_json::json!({
            "model_type": "idefics3",
            "text_config": {
                "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
                "hidden_size": 576, "head_dim": 64,
            },
        });
        assert_eq!(kv_bpt_from_mlx_config(&smolvlm_256m), 23_040);
        // No head_dim: hidden_size / heads, 896 / 14.
        let qwen25_05b = serde_json::json!({
            "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2,
            "hidden_size": 896,
        });
        assert_eq!(kv_bpt_from_mlx_config(&qwen25_05b), 12_288);
    }

    #[test]
    fn kv_bpt_returns_zero_when_field_missing() {
        let cfg = serde_json::json!({
            "num_hidden_layers": 28,
            // num_attention_heads missing
            "hidden_size": 1024,
        });
        assert_eq!(kv_bpt_from_mlx_config(&cfg), 0);
    }
}
