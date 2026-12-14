// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! What each machine setup is expected to do, and the models the checks use.

use clap::ValueEnum;

/// The machine setup under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Profile {
    /// Apple Silicon with the release build: MLX, and GGUF on Metal.
    MacMlx,
    /// Apple Silicon with a build without MLX: GGUF on Metal only.
    MacMetal,
    /// Windows with a Vulkan build, like the release download.
    WindowsVulkan,
    /// Windows with a CUDA build.
    WindowsCuda,
    /// Linux. Runs on the CPU unless `--device` says otherwise: WSL has no
    /// GPU Vulkan driver out of the box.
    Linux,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::MacMlx => "mac-mlx",
            Profile::MacMetal => "mac-metal",
            Profile::WindowsVulkan => "windows-vulkan",
            Profile::WindowsCuda => "windows-cuda",
            Profile::Linux => "linux",
        }
    }

    /// Where GGUF models should run.
    pub fn device(self) -> Device {
        match self {
            Profile::MacMlx | Profile::MacMetal => Device::Metal,
            Profile::WindowsVulkan => Device::Vulkan,
            Profile::WindowsCuda => Device::Cuda,
            Profile::Linux => Device::Cpu,
        }
    }

    pub fn has_mlx(self) -> bool {
        self == Profile::MacMlx
    }
}

/// Where llama.cpp should put a GGUF model's layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Device {
    Metal,
    Vulkan,
    Cuda,
    Cpu,
}

impl Device {
    /// Whether models run in a GPU's own memory, which spindll budgets
    /// apart from system RAM.
    pub fn is_discrete_gpu(self) -> bool {
        matches!(self, Device::Vulkan | Device::Cuda)
    }

    pub fn name(self) -> &'static str {
        match self {
            Device::Metal => "metal",
            Device::Vulkan => "vulkan",
            Device::Cuda => "cuda",
            Device::Cpu => "cpu",
        }
    }

    /// The prefix llama.cpp gives this backend's devices, as in
    /// "using device MTL0", "Vulkan1" or "CUDA0". `None` for the CPU, which
    /// llama.cpp never lists as a device.
    pub fn prefix(self) -> Option<&'static str> {
        match self {
            Device::Metal => Some("MTL"),
            Device::Vulkan => Some("Vulkan"),
            Device::Cuda => Some("CUDA"),
            Device::Cpu => None,
        }
    }

    /// The lowest acceptable speed for the small text model, in tokens/s.
    /// Coarse on purpose: it catches a model running somewhere it shouldn't
    /// (the Vulkan slowdown ran an RTX 3080 at CPU speed), it doesn't track
    /// performance. `--min-tok-s` sets it per machine.
    pub fn default_min_tok_s(self) -> f64 {
        match self {
            Device::Metal => 40.0,
            Device::Vulkan | Device::Cuda => 150.0,
            Device::Cpu => 5.0,
        }
    }
}

/// A GGUF in a HuggingFace repo, pulled with `--gguf --quant`.
pub struct Gguf {
    pub repo: &'static str,
    pub quant: &'static str,
    pub file: &'static str,
    /// The repo's revision when these checks were written. A different one
    /// is reported, since its answers may differ.
    pub revision: &'static str,
}

/// Small enough to download in a minute and to run anywhere: 491 MB.
pub const TEXT: Gguf = Gguf {
    repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    quant: "q4_k_m",
    file: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    revision: "9217f5db79a29953eb74d5343926648285ec7e67",
};

/// A vision model with two quants and their projectors, so removing one quant
/// can be checked against the one kept: 175 MB and 328 MB. The quants are
/// spelled as in the file names: `--quant` matches them case-sensitively
/// (`q8_0` finds nothing in `SmolVLM-256M-Instruct-Q8_0.gguf`).
pub const VISION_REPO: &str = "ggml-org/SmolVLM-256M-Instruct-GGUF";
pub const VISION_KEPT: &str = "Q8_0";
pub const VISION_REMOVED: &str = "f16";
/// `rm` takes `<repo>/<file>` for any variant, whatever `list` calls it.
pub const VISION_REMOVED_FILE: &str = "SmolVLM-256M-Instruct-f16.gguf";
pub const VISION_REVISION: &str = "b9e4379657e1450d04d02eec8e345667265b0a00";

/// The MLX twin of the text model: 278 MB.
pub const MLX_TEXT: &str = "mlx-community/Qwen2.5-0.5B-Instruct-4bit";
pub const MLX_REVISION: &str = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3";

/// The copy of SmolVLM `pull` picks on a Mac: 150 MB. Its vision tower takes
/// 512 px images, and its chat template wants message text as typed parts.
pub const MLX_VISION: &str = "mlx-community/SmolVLM-256M-Instruct-4bit";
pub const MLX_VISION_REVISION: &str = "69cb5195f414ceb6398c5581254673d2c6c8d0d8";

/// A model that ends its turn with `<end_of_turn>`, which its config.json
/// doesn't name as a stop token: 770 MB.
pub const MLX_STOP: &str = "mlx-community/gemma-3-1b-it-4bit";
pub const MLX_STOP_REVISION: &str = "2d44e83dc9e80843d22fb941d3d699a0b1351aa6";

/// Two models that don't both fit a 10 GB GPU at [`GPU_CTX`] tokens: about
/// 7.0 GB and 6.0 GB by spindll's estimate, each fine alone. 4.9 GB and
/// 3.3 GB to download, so the `gpu` group runs only when named.
pub const GPU_FIRST: Gguf = Gguf {
    repo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    quant: "Q4_K_M",
    file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    revision: "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
};
pub const GPU_SECOND: Gguf = Gguf {
    repo: "ggml-org/gemma-3-4b-it-GGUF",
    quant: "Q4_K_M",
    file: "gemma-3-4b-it-Q4_K_M.gguf",
    revision: "d0976223747697cb51e056d85c532013931fe52e",
};
pub const GPU_CTX: &str = "16384";

/// The smallest chat model in the Ollama library: 92 MB. Ollama pulls land in
/// spindll's own store, so every run downloads it again.
pub const OLLAMA_TEXT: &str = "smollm:135m";

/// A question every model here answers the same way.
pub const CAPITAL_PROMPT: &str = "What is the capital of France? Answer with one word.";
pub const CAPITAL_ANSWER: &str = "paris";

/// A prompt that keeps a model talking, for speed and length limits.
pub const LONG_PROMPT: &str = "Count from 1 to 200, separated by commas.";

pub const IMAGE_PROMPT: &str = "What color is the circle? Answer with one word.";
pub const IMAGE_ANSWER: &str = "red";
