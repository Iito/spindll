// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Keep integrated GPUs out of llama.cpp's Vulkan backend when a discrete GPU
//! is present.
//!
//! ggml-vulkan's default device list takes every discrete and integrated GPU.
//! On a PC with an Intel UHD Graphics 770 next to an RTX 3080, that made a
//! Vulkan build 9x slower on text and 49x slower on an image chat than the
//! same binary with only the 3080 visible (`GGML_VK_VISIBLE_DEVICES=1`). So
//! before ggml-vulkan starts, spindll lists the GPUs through the Vulkan loader
//! and, when it finds both kinds, sets `GGML_VK_VISIBLE_DEVICES` to the
//! discrete ones. A value the user set is left alone.

// Without the Vulkan loader calls below, only the tests use the rest.
#![cfg_attr(
    not(all(feature = "vulkan", any(target_os = "windows", target_os = "linux"))),
    allow(dead_code)
)]

/// The variable ggml-vulkan reads once, when it starts, to pick its devices.
pub(crate) const VISIBLE_DEVICES: &str = "GGML_VK_VISIBLE_DEVICES";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuKind {
    Discrete,
    Integrated,
    /// A virtual GPU, a CPU renderer such as lavapipe, or anything else.
    Other,
}

/// A GPU as the Vulkan loader lists it. Its position in that list is the
/// index `GGML_VK_VISIBLE_DEVICES` takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VulkanGpu {
    pub name: String,
    pub kind: GpuKind,
}

const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: i32 = 1;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: i32 = 2;
const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

/// A device's kind from its `VkPhysicalDeviceProperties`. ggml-vulkan skips
/// devices without 16-bit storage buffers, a Vulkan 1.2-era feature, so a
/// discrete GPU whose driver is older than 1.2 counts as `Other`: hiding the
/// integrated GPU in its favour could leave nothing ggml can use.
pub(crate) fn classify(device_type: i32, api_version: u32) -> GpuKind {
    match device_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU if api_version >= VK_API_VERSION_1_2 => GpuKind::Discrete,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => GpuKind::Integrated,
        _ => GpuKind::Other,
    }
}

/// The `GGML_VK_VISIBLE_DEVICES` value that keeps only the discrete GPUs, or
/// `None` to leave ggml-vulkan's choice alone: with no integrated GPU there is
/// nothing to hide, and with no discrete one the integrated GPU is the best
/// there is.
pub(crate) fn discrete_only(gpus: &[VulkanGpu]) -> Option<String> {
    let has_integrated = gpus.iter().any(|g| g.kind == GpuKind::Integrated);
    let discrete: Vec<String> = gpus
        .iter()
        .enumerate()
        .filter(|(_, g)| g.kind == GpuKind::Discrete)
        .map(|(index, _)| index.to_string())
        .collect();
    (has_integrated && !discrete.is_empty()).then(|| discrete.join(","))
}

/// One log line saying which GPUs Vulkan keeps and which it hides.
pub(crate) fn describe(gpus: &[VulkanGpu], value: &str) -> String {
    let names = |kind: GpuKind| {
        gpus.iter()
            .filter(|g| g.kind == kind)
            .map(|g| g.name.as_str())
            .collect::<Vec<_>>()
    };
    let hidden = names(GpuKind::Integrated);
    let noun = if hidden.len() == 1 { "GPU" } else { "GPUs" };
    format!(
        "Vulkan: using {} and hiding the integrated {noun} {} ({VISIBLE_DEVICES}={value}; set it yourself to choose other devices)",
        names(GpuKind::Discrete).join(", "),
        hidden.join(", "),
    )
}

/// Hide integrated GPUs from ggml-vulkan when a discrete one is present.
/// Returns the line to log when it changed something.
///
/// # Safety
///
/// It may set an environment variable: see [`super::prefer_discrete_gpu`].
#[cfg(all(feature = "vulkan", any(target_os = "windows", target_os = "linux")))]
pub(crate) unsafe fn hide_integrated_gpus() -> Option<String> {
    if std::env::var_os(VISIBLE_DEVICES).is_some() {
        return None;
    }
    let gpus = loader::list_gpus()?;
    let value = discrete_only(&gpus)?;
    // SAFETY: the caller guarantees nothing else reads the environment now.
    unsafe { set_env_for_c(VISIBLE_DEVICES, &value) };
    Some(describe(&gpus, &value))
}

/// Set an environment variable where C code's `getenv` sees it. On Windows,
/// `std::env::set_var` only updates the Win32 environment, while the C runtime
/// that ggml-vulkan reads keeps its own copy, so the variable never reached
/// it. `_putenv_s` updates both.
///
/// # Safety
///
/// As for `std::env::set_var`: nothing else may read the environment now.
#[cfg(all(feature = "vulkan", any(target_os = "windows", target_os = "linux")))]
unsafe fn set_env_for_c(name: &str, value: &str) {
    #[cfg(windows)]
    {
        use std::ffi::{CString, c_char};
        unsafe extern "C" {
            fn _putenv_s(name: *const c_char, value: *const c_char) -> i32;
        }
        if let (Ok(n), Ok(v)) = (CString::new(name), CString::new(value)) {
            // SAFETY: both strings are NUL-terminated and outlive the call.
            if unsafe { _putenv_s(n.as_ptr(), v.as_ptr()) } == 0 {
                return;
            }
        }
    }
    // SAFETY: the caller's guarantee, passed on.
    unsafe { std::env::set_var(name, value) };
}

/// Just enough of the Vulkan 1.0 API to list the physical devices and their
/// types. The loader library is already linked: llama-cpp-sys-2 links it
/// (`vulkan-1` on Windows, `vulkan` on Linux) for ggml-vulkan.
#[cfg(all(feature = "vulkan", any(target_os = "windows", target_os = "linux")))]
mod loader {
    use super::{VulkanGpu, classify};
    use std::ffi::{c_char, c_void};
    use std::ptr;

    const VK_SUCCESS: i32 = 0;
    const VK_INCOMPLETE: i32 = 5;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: i32 = 1;

    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: i32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const c_void,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    /// `VkPhysicalDeviceProperties` through the device name. `rest` stands in
    /// for the pipeline-cache UUID, the limits and the sparse properties, with
    /// room to spare, so the driver's write always stays inside the struct.
    #[repr(C)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: i32,
        device_name: [c_char; 256],
        rest: [u64; 128],
    }

    /// The real `VkPhysicalDeviceProperties` is 824 bytes on 64-bit targets
    /// (`VkPhysicalDeviceLimits` alone is 504). Ours must be at least that.
    const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties>() >= 824);

    unsafe extern "system" {
        fn vkCreateInstance(
            create_info: *const VkInstanceCreateInfo,
            allocator: *const c_void,
            instance: *mut VkInstance,
        ) -> i32;
        fn vkDestroyInstance(instance: VkInstance, allocator: *const c_void);
        fn vkEnumeratePhysicalDevices(
            instance: VkInstance,
            count: *mut u32,
            devices: *mut VkPhysicalDevice,
        ) -> i32;
        fn vkGetPhysicalDeviceProperties(
            device: VkPhysicalDevice,
            properties: *mut VkPhysicalDeviceProperties,
        );
    }

    /// The GPUs in the loader's order, or `None` if Vulkan can't list them.
    pub(super) fn list_gpus() -> Option<Vec<VulkanGpu>> {
        let info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: ptr::null(),
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        // SAFETY: `info` is a valid create-info with no layers or extensions,
        // and `instance` is a valid place for the handle.
        if unsafe { vkCreateInstance(&info, ptr::null(), &mut instance) } != VK_SUCCESS
            || instance.is_null()
        {
            return None;
        }
        let gpus = physical_devices(instance);
        // SAFETY: `instance` came from vkCreateInstance and nothing else uses it.
        unsafe { vkDestroyInstance(instance, ptr::null()) };
        gpus
    }

    fn physical_devices(instance: VkInstance) -> Option<Vec<VulkanGpu>> {
        let mut count = 0u32;
        // SAFETY: a null device array asks for the count only.
        if unsafe { vkEnumeratePhysicalDevices(instance, &mut count, ptr::null_mut()) } != VK_SUCCESS {
            return None;
        }
        let mut devices: Vec<VkPhysicalDevice> = vec![ptr::null_mut(); count as usize];
        // SAFETY: `devices` has room for `count` handles.
        let result = unsafe { vkEnumeratePhysicalDevices(instance, &mut count, devices.as_mut_ptr()) };
        if result != VK_SUCCESS && result != VK_INCOMPLETE {
            return None;
        }
        devices.truncate(count as usize);
        let gpus = devices
            .into_iter()
            .map(|device| {
                // SAFETY: all-zero is a valid value for this plain-data struct.
                let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
                // SAFETY: `device` came from vkEnumeratePhysicalDevices on a live
                // instance, and `props` is larger than the struct the driver fills.
                unsafe { vkGetPhysicalDeviceProperties(device, &mut props) };
                let name: Vec<u8> = props
                    .device_name
                    .iter()
                    .take_while(|&&c| c != 0)
                    .map(|&c| c as u8)
                    .collect();
                VulkanGpu {
                    name: String::from_utf8_lossy(&name).into_owned(),
                    kind: classify(props.device_type, props.api_version),
                }
            })
            .collect();
        Some(gpus)
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuKind, VK_API_VERSION_1_2, VulkanGpu, classify, describe, discrete_only};

    fn gpu(name: &str, kind: GpuKind) -> VulkanGpu {
        VulkanGpu { name: name.to_string(), kind }
    }

    #[test]
    fn classifies_by_device_type_and_driver_version() {
        let vk_1_3 = (1 << 22) | (3 << 12);
        let vk_1_1 = (1 << 22) | (1 << 12);
        assert_eq!(classify(2, vk_1_3), GpuKind::Discrete);
        assert_eq!(classify(2, VK_API_VERSION_1_2), GpuKind::Discrete);
        // Too old for ggml-vulkan, so not one to keep in place of the integrated GPU.
        assert_eq!(classify(2, vk_1_1), GpuKind::Other);
        assert_eq!(classify(1, vk_1_3), GpuKind::Integrated);
        assert_eq!(classify(1, vk_1_1), GpuKind::Integrated);
        // Virtual GPU, CPU renderer, other.
        for device_type in [0, 3, 4] {
            assert_eq!(classify(device_type, vk_1_3), GpuKind::Other);
        }
    }

    #[test]
    fn hides_the_integrated_gpu_next_to_a_discrete_one() {
        // vulkaninfo's order on the PC that measured the slowdown.
        let gpus = [
            gpu("Intel(R) UHD Graphics 770", GpuKind::Integrated),
            gpu("NVIDIA GeForce RTX 3080", GpuKind::Discrete),
        ];
        assert_eq!(discrete_only(&gpus).as_deref(), Some("1"));
    }

    #[test]
    fn keeps_every_discrete_gpu() {
        let gpus = [
            gpu("NVIDIA GeForce RTX 4090", GpuKind::Discrete),
            gpu("AMD Radeon(TM) Graphics", GpuKind::Integrated),
            gpu("NVIDIA GeForce RTX 3080", GpuKind::Discrete),
            gpu("llvmpipe (LLVM 19.1.1, 256 bits)", GpuKind::Other),
        ];
        assert_eq!(discrete_only(&gpus).as_deref(), Some("0,2"));
    }

    #[test]
    fn leaves_the_default_alone_without_both_kinds() {
        assert_eq!(discrete_only(&[]), None);
        assert_eq!(discrete_only(&[gpu("NVIDIA GeForce RTX 3080", GpuKind::Discrete)]), None);
        // A laptop with only its integrated GPU keeps using it.
        assert_eq!(discrete_only(&[gpu("Intel(R) Iris(R) Xe Graphics", GpuKind::Integrated)]), None);
        // A CPU renderer is not a discrete GPU to fall back on.
        assert_eq!(
            discrete_only(&[
                gpu("Intel(R) UHD Graphics 770", GpuKind::Integrated),
                gpu("llvmpipe (LLVM 19.1.1, 256 bits)", GpuKind::Other),
            ]),
            None
        );
    }

    #[test]
    fn describes_what_it_kept_and_hid() {
        let gpus = [
            gpu("Intel(R) UHD Graphics 770", GpuKind::Integrated),
            gpu("NVIDIA GeForce RTX 3080", GpuKind::Discrete),
        ];
        assert_eq!(
            describe(&gpus, "1"),
            "Vulkan: using NVIDIA GeForce RTX 3080 and hiding the integrated GPU Intel(R) UHD Graphics 770 (GGML_VK_VISIBLE_DEVICES=1; set it yourself to choose other devices)"
        );
        let two = [
            gpu("AMD Radeon(TM) Graphics", GpuKind::Integrated),
            gpu("NVIDIA GeForce RTX 4090", GpuKind::Discrete),
            gpu("Intel(R) UHD Graphics 770", GpuKind::Integrated),
        ];
        assert_eq!(
            describe(&two, "1"),
            "Vulkan: using NVIDIA GeForce RTX 4090 and hiding the integrated GPUs AMD Radeon(TM) Graphics, Intel(R) UHD Graphics 770 (GGML_VK_VISIBLE_DEVICES=1; set it yourself to choose other devices)"
        );
    }
}
