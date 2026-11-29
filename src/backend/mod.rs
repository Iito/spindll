// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

mod traits;
pub mod llamacpp;
pub use traits::{BackendLoadParams, BackendModel, EmbedResult, InferenceBackend};
mod vulkan_gpus;

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
pub mod mlx_swift;

/// Keep integrated GPUs out of llama.cpp's Vulkan backend when a discrete GPU
/// is present, by setting `GGML_VK_VISIBLE_DEVICES` to the discrete ones: next
/// to an RTX 3080, an Intel UHD Graphics 770 in the list made a Vulkan build 9x
/// slower on text. Returns a line worth logging when it changed something.
///
/// It does nothing in builds without the `vulkan` feature, on platforms other
/// than Windows and Linux, when `GGML_VK_VISIBLE_DEVICES` is already set, and
/// after its first call. The CLI calls it before it starts any thread, and on
/// Windows the backend also calls it before the first model loads. A program
/// that embeds spindll on Linux should call it at start-up.
///
/// # Safety
///
/// It may set an environment variable, which is only sound while no other
/// thread can read the environment, except on Windows, where it is always
/// sound. Call it before the first model loads: ggml-vulkan reads the
/// variable once, when it starts.
pub unsafe fn prefer_discrete_gpu() -> Option<String> {
    #[cfg(all(feature = "vulkan", any(target_os = "windows", target_os = "linux")))]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static RAN: AtomicBool = AtomicBool::new(false);
        if RAN.swap(true, Ordering::SeqCst) {
            return None;
        }
        // SAFETY: the caller's guarantee, passed on.
        unsafe { vulkan_gpus::hide_integrated_gpus() }
    }
    #[cfg(not(all(feature = "vulkan", any(target_os = "windows", target_os = "linux"))))]
    {
        None
    }
}

/// Layers llama.cpp offloads when the caller leaves it unset: all of them
/// wherever a GPU backend is built in, none otherwise. On iOS that means CPU
/// unless the `metal` feature is on, and small models are faster there anyway
/// (83 vs 37 tok/s for Gemma 3 270M on an iPhone 16 Pro Max). Never on the
/// Simulator: its Metal returns garbage for llama.cpp's kernels, which is why
/// llama.cpp's own iOS example runs it on the CPU too.
pub(crate) const fn default_gpu_layers() -> u32 {
    let gpu_built = cfg!(target_os = "macos")
        || cfg!(feature = "cuda")
        || cfg!(feature = "metal")
        || cfg!(feature = "vulkan");
    if gpu_built && !cfg!(all(target_os = "ios", target_abi = "sim")) {
        999
    } else {
        0
    }
}
