// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

#[cfg(not(target_os = "ios"))]
use sysinfo::System;

/// System memory information and the computed budget for model loading.
pub struct MemoryBudget {
    /// Total physical RAM in bytes.
    pub total_ram: u64,
    /// RAM a model can take right now before the system starts swapping,
    /// in bytes.
    pub available_ram: u64,
    /// Maximum bytes allowed for loaded models (user-configured, or
    /// `available_ram` if omitted).
    pub budget: u64,
}

impl MemoryBudget {
    /// Detect system memory. If budget_str is provided (e.g. "8G"), use that
    /// (clamped to total RAM). `"0"` means total RAM. If omitted, use what
    /// a model can take before the system starts swapping: the kernel's own
    /// estimate on Linux, `bytes_before_swap` on macOS.
    pub fn detect(budget_str: Option<&str>) -> Self {
        let (total_ram, available_ram) = memory_snapshot();

        let budget = match budget_str {
            Some(s) => match parse_size(s) {
                Some(0) => total_ram,
                Some(n) => std::cmp::min(n, total_ram),
                None => available_ram,
            },
            None => available_ram,
        };

        Self {
            total_ram,
            available_ram,
            budget,
        }
    }

    /// Calculate the load budget for a model, accounting for scheduler overhead.
    ///
    /// Takes the minimum of the configured budget and available RAM, then subtracts
    /// any scheduler overhead. This ensures the backend has accurate memory headroom
    /// for context window sizing, and reserves space for batch scheduler threads if needed.
    pub fn load_budget_with_scheduler(&self, scheduler_overhead: u64) -> u64 {
        let working_budget = std::cmp::min(self.budget, self.available_ram);
        working_budget.saturating_sub(scheduler_overhead)
    }

    /// Check if a model of the given size can be loaded within budget.
    pub fn can_fit(&self, model_size: u64) -> bool {
        model_size <= self.budget
    }
}

/// The room the memory budget leaves for contexts that requests open beside
/// their model's own. The budget counts one context with each model; a
/// request that finds its model's one busy gets another only while this room
/// covers it, and otherwise waits for a context to come free. Before, every
/// request that overlapped another opened a context: four 4,096-token chats
/// at once took a 16 GB Mac 1 GB into swap.
pub struct ContextRoom {
    room: Mutex<Room>,
    freed: Condvar,
}

/// What [`ContextRoom`] guards.
pub struct Room {
    /// The budget less what the loaded models take.
    spare: u64,
    /// What the contexts open beside their models take now.
    taken: u64,
}

/// How long a waiting request sleeps before it looks again, should a wake-up
/// never come (a request that panicked holding its model's context).
const LOOK_AGAIN: Duration = Duration::from_millis(250);

impl Room {
    /// Takes `bytes` for a context, if the room covers them.
    pub fn take(&mut self, bytes: u64) -> bool {
        let fits = self.taken.saturating_add(bytes) <= self.spare;
        if fits {
            self.taken += bytes;
        }
        fits
    }
}

impl ContextRoom {
    pub fn new(spare: u64) -> Self {
        Self { room: Mutex::new(Room { spare, taken: 0 }), freed: Condvar::new() }
    }

    /// Sets the room left after the loaded models, when one loads or goes.
    pub fn set_spare(&self, spare: u64) {
        self.lock().spare = spare;
        self.freed.notify_all();
    }

    pub fn lock(&self) -> MutexGuard<'_, Room> {
        self.room.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits, with the room unlocked, until a context comes free.
    pub fn wait<'a>(&self, room: MutexGuard<'a, Room>) -> MutexGuard<'a, Room> {
        match self.freed.wait_timeout(room, LOOK_AGAIN) {
            Ok((room, _)) => room,
            Err(poisoned) => poisoned.into_inner().0,
        }
    }

    /// Gives back what a context beside its model took.
    pub fn give_back(&self, bytes: u64) {
        let mut room = self.lock();
        room.taken = room.taken.saturating_sub(bytes);
        drop(room);
        self.freed.notify_all();
    }

    /// Wakes the waiting requests: a model's own context came free. It takes
    /// the lock first, so a request that has just found that context busy,
    /// and holds the lock until it waits, can't miss this.
    pub fn came_free(&self) {
        drop(self.lock());
        self.freed.notify_all();
    }
}

/// On macOS, sysinfo's `available_memory()` only returns free pages; this
/// counts what a model can take before macOS starts swapping instead.
#[cfg(target_os = "macos")]
fn available_memory_platform(sys: &System) -> u64 {
    match vm_pages() {
        Some((pages, page_size)) => bytes_before_swap(&pages, page_size),
        None => sys.available_memory(),
    }
}

/// The page counts [`bytes_before_swap`] works from.
#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug)]
struct VmPages {
    /// Free pages, the speculative ones (file-cache prefetch) included.
    free: u64,
    active: u64,
    inactive: u64,
    purgeable: u64,
    /// Pages the compressor occupies.
    compressor: u64,
    /// Pages the compressor holds, counted before compression.
    compressed: u64,
}

/// macOS starts swapping once its compressor holds this share of the memory
/// that isn't wired: xnu's swap threshold on a Mac with more than 3 GB.
/// Swap began at 59 to 60% in both probe runs that reached it on a 16 GB M4.
#[cfg(any(target_os = "macos", test))]
const SWAP_LINE: f64 = 0.6;

/// The compression ratio assumed while the compressor is empty.
#[cfg(any(target_os = "macos", test))]
const EMPTY_COMPRESSOR_RATIO: f64 = 2.0;

/// What a model can take before macOS starts swapping, in bytes.
///
/// macOS makes room for an allocation by handing out free and purgeable
/// pages, dropping file cache and compressing other programs' memory, and it
/// starts swapping once the compressor holds [`SWAP_LINE`] of the memory that
/// isn't wired. Counting free, inactive and purgeable pages as available
/// overstates that on a busy Mac, where most inactive pages hold other
/// programs' memory.
///
/// This takes free and purgeable pages as given and assumes everything past
/// them comes from compression at the compressor's current ratio, the case
/// that fills it fastest, then stops where the compressor would reach the
/// line. It never counts more than free, inactive and purgeable pages, nor
/// less than one page: a budget of 0 would mean all of RAM.
#[cfg(any(target_os = "macos", test))]
fn bytes_before_swap(p: &VmPages, page_size: u64) -> u64 {
    let given = (p.free + p.purgeable) as f64;
    let unwired = (p.free + p.active + p.inactive) as f64;
    let compressor = p.compressor as f64;
    let ratio = if p.compressor > 0 && p.compressed > p.compressor {
        p.compressed as f64 / compressor
    } else {
        EMPTY_COMPRESSOR_RATIO
    };
    // Each page compression frees adds 1 / (ratio - 1) pages to the compressor.
    let growth = 1.0 / (ratio - 1.0);
    // Taking g pages leaves unwired + compressor - g pages that aren't wired,
    // and swapping starts once the compressor holds SWAP_LINE of them.
    let keep = 1.0 - SWAP_LINE;
    let without_compressing = unwired - compressor * keep / SWAP_LINE;
    let pages = if without_compressing <= given {
        without_compressing
    } else {
        (SWAP_LINE * unwired - keep * compressor + growth * given) / (SWAP_LINE + growth)
    };
    let available = p.free + p.inactive + p.purgeable;
    (pages.max(1.0) as u64).min(available).max(1) * page_size
}

/// Page counts from `host_statistics64`, and the page size.
#[cfg(target_os = "macos")]
fn vm_pages() -> Option<(VmPages, u64)> {
    use std::mem::{MaybeUninit, size_of};

    const HOST_VM_INFO64: i32 = 4;
    const KERN_SUCCESS: i32 = 0;

    #[repr(C)]
    #[allow(non_camel_case_types)]
    struct vm_statistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_statistics64(host: u32, flavor: i32, info: *mut vm_statistics64, count: *mut u32) -> i32;
    }

    const VM_STATS_COUNT: u32 = (size_of::<vm_statistics64>() / size_of::<u32>()) as u32;

    unsafe {
        let host = mach_host_self();
        let mut info = MaybeUninit::<vm_statistics64>::zeroed();
        let mut count = VM_STATS_COUNT;

        let ret = host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count);
        if ret != KERN_SUCCESS {
            return None;
        }

        let info = info.assume_init();

        // hw.pagesize — always 16384 on Apple Silicon, 4096 on Intel Macs.
        let mut page_size: u64 = 0;
        let mut len = size_of::<u64>();
        let name = b"hw.pagesize\0";
        libc_sysctl(name.as_ptr().cast(), &mut page_size as *mut u64 as *mut _, &mut len);
        if page_size == 0 {
            page_size = 16384;
        }

        let pages = VmPages {
            // The free count already holds the speculative pages
            // (mach/vm_statistics.h).
            free: info.free_count as u64,
            active: info.active_count as u64,
            inactive: info.inactive_count as u64,
            purgeable: info.purgeable_count as u64,
            compressor: info.compressor_page_count as u64,
            compressed: info.total_uncompressed_pages_in_compressor,
        };
        Some((pages, page_size))
    }
}

#[cfg(target_os = "macos")]
unsafe fn libc_sysctl(name: *const i8, val: *mut std::ffi::c_void, len: *mut usize) {
    unsafe extern "C" {
        fn sysctlbyname(name: *const i8, oldp: *mut std::ffi::c_void, oldlenp: *mut usize, newp: *mut std::ffi::c_void, newlen: usize) -> i32;
    }
    unsafe { sysctlbyname(name, val, len, std::ptr::null_mut(), 0); }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn available_memory_platform(sys: &System) -> u64 {
    sys.available_memory()
}

/// `(total RAM, RAM available for models)` in bytes.
#[cfg(not(target_os = "ios"))]
fn memory_snapshot() -> (u64, u64) {
    // Memory only: `System::new_all()` also walks every process, disk and
    // network interface, which costs milliseconds and none of it is used here.
    let mut sys = System::new();
    sys.refresh_memory();
    (sys.total_memory(), available_memory_platform(&sys))
}

/// iOS terminates a process that crosses its jetsam limit, which sits far
/// below physical RAM and depends on the process: an app on an iPhone 16 Pro
/// Max starts with about 3.4 GB of headroom, a keyboard extension on an
/// iPhone 15 with about 76 MB. That headroom is the real budget, so it stands
/// in for both values.
#[cfg(target_os = "ios")]
fn memory_snapshot() -> (u64, u64) {
    unsafe extern "C" {
        /// Bytes this process can still allocate before iOS terminates it.
        fn os_proc_available_memory() -> usize;
    }
    let headroom = unsafe { os_proc_available_memory() } as u64;
    (headroom, headroom)
}

/// Memory the model manager budgets against when none is configured:
/// physical RAM, or on iOS this process's headroom under its jetsam limit.
pub fn total_memory_bytes() -> u64 {
    memory_snapshot().0
}

fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = if s.ends_with('G') || s.ends_with('g') {
        (s[..s.len() - 1].parse::<f64>().ok()?, 1_073_741_824.0)
    } else if s.ends_with('M') || s.ends_with('m') {
        (s[..s.len() - 1].parse::<f64>().ok()?, 1_048_576.0)
    } else {
        (s.parse::<f64>().ok()?, 1.0)
    };
    Some((num * mult) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_snapshot_is_consistent() {
        let (total, available) = memory_snapshot();
        assert!(total > 0, "total must be nonzero");
        assert!(available <= total, "available {available} exceeds total {total}");
        assert_eq!(total_memory_bytes(), total);
    }

    #[test]
    fn parse_size_units() {
        assert_eq!(parse_size("8G"), Some(8 * 1_073_741_824));
        assert_eq!(parse_size("512M"), Some(512 * 1_048_576));
        assert_eq!(parse_size("1024"), Some(1024));
        assert_eq!(parse_size("bad"), None);
    }

    #[test]
    fn parse_size_zero_is_some_zero() {
        // "0" must parse to Some(0) so detect() maps it to total_ram.
        assert_eq!(parse_size("0"), Some(0));
    }

    // Item 10: --budget 0 should set budget = total_ram, not zero.
    #[test]
    fn budget_zero_means_total_ram() {
        let m = MemoryBudget::detect(Some("0"));
        assert!(m.total_ram > 0, "total_ram must be nonzero");
        assert_eq!(m.budget, m.total_ram, "--budget 0 must equal total_ram");
    }

    // Item 10: an explicit value larger than total RAM must be clamped.
    #[test]
    fn explicit_budget_clamped_to_total_ram() {
        let m = MemoryBudget::detect(Some("99999G"));
        assert_eq!(m.budget, m.total_ram, "oversized budget must clamp to total_ram");
    }

    // Item 10: explicit budget within total RAM is honoured as-is.
    #[test]
    fn explicit_budget_within_total_ram_honoured() {
        let m8 = MemoryBudget::detect(Some("8G"));
        let eight_gb = 8u64 * 1_073_741_824;
        if m8.total_ram >= eight_gb {
            assert_eq!(m8.budget, eight_gb);
        } else {
            assert_eq!(m8.budget, m8.total_ram);
        }
    }

    // Item 10: invalid string falls back to available RAM, not zero.
    #[test]
    fn invalid_budget_string_falls_back_to_available() {
        let m = MemoryBudget::detect(Some("not_a_number"));
        assert_eq!(m.budget, m.available_ram, "unparseable budget must fall back to available_ram");
    }

    // Item 10: no budget string → full available RAM (no 80% margin).
    #[test]
    fn no_budget_equals_full_available_ram() {
        let m = MemoryBudget::detect(None);
        assert_eq!(m.budget, m.available_ram, "default budget must equal available_ram (no margin)");
        assert!(m.available_ram > 0, "available_ram must be nonzero");
        assert!(m.available_ram <= m.total_ram);
    }

    // Item 12: smoke test — available_ram is a sane fraction of total on all platforms.
    #[test]
    fn available_ram_is_sane() {
        let m = MemoryBudget::detect(None);
        assert!(m.available_ram > 0, "available_ram should be nonzero");
        assert!(m.available_ram <= m.total_ram, "available must not exceed total");
    }

    // macOS: the live page counts come through, and the budget stays within
    // free, inactive and purgeable pages. A busy Mac can be close to its swap
    // line, so there's no floor to check beyond one page.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_reads_the_page_counts() {
        let (pages, page_size) = vm_pages().expect("host_statistics64");
        assert!(pages.free + pages.active + pages.inactive > 0);
        let available = (pages.free + pages.inactive + pages.purgeable).max(1) * page_size;
        let budget = bytes_before_swap(&pages, page_size);
        assert!((page_size..=available).contains(&budget), "{budget} of {available}");
    }

    /// Page counts in MiB, as a probe read them, turned into 16 KiB pages.
    fn mib_pages(free: u64, active: u64, inactive: u64, purgeable: u64, compressor: u64, compressed: u64) -> VmPages {
        const PAGES: u64 = 64;
        VmPages {
            free: free * PAGES,
            active: active * PAGES,
            inactive: inactive * PAGES,
            purgeable: purgeable * PAGES,
            compressor: compressor * PAGES,
            compressed: compressed * PAGES,
        }
    }

    fn mib_before_swap(pages: &VmPages) -> u64 {
        bytes_before_swap(pages, 16_384) / 1_048_576
    }

    // A 16 GB M4 with 3 GB already in its compressor and 7.2 GB free,
    // inactive or purgeable. Wiring 8.5 GB within a second, just past the
    // 8.4 GB it was counted as having before, pushed it 1.2 GB into swap.
    #[test]
    fn a_busy_mac_keeps_back_what_compression_would_push_into_swap() {
        let busy = mib_pages(4894, 3508, 2314, 173, 3092, 10_424);
        let budget = mib_before_swap(&busy);
        assert!((7_000..7_300).contains(&budget), "{budget} MiB");
    }

    // The same Mac earlier with 2 GB compressed: wiring 32 MiB at a time, it
    // took 7.1 GB before the first swap-out. Far from the line, the budget is
    // all its free, inactive and purgeable pages.
    #[test]
    fn a_mac_far_from_the_line_gets_its_free_inactive_and_purgeable_pages() {
        let calm = mib_pages(300, 5742, 5746, 772, 2033, 7800);
        assert_eq!(mib_before_swap(&calm), 300 + 5746 + 772);
    }

    // A 24 GB M4 Pro holding 14 GB of file cache wired 9.3 GB within a second
    // without swapping. Counting all of it as compressible keeps 1.4 GB back,
    // but the budget still covers that grab.
    #[test]
    fn a_mac_full_of_file_cache_still_covers_a_grab_that_did_not_swap() {
        let cached = mib_pages(550, 8983, 10_577, 192, 583, 1487);
        let budget = mib_before_swap(&cached);
        assert!((9_472..550 + 10_577 + 192).contains(&budget), "{budget} MiB");
    }

    #[test]
    fn a_mac_past_the_line_gets_one_page_not_zero() {
        // The compressor holds 70% of the memory that isn't wired.
        let swapping = mib_pages(100, 1000, 900, 0, 4667, 14_000);
        assert_eq!(bytes_before_swap(&swapping, 16_384), 16_384);
    }

    #[test]
    fn a_compressor_holding_less_than_it_occupies_counts_two_to_one() {
        // A reading taken mid-update can show fewer pages compressed than
        // the compressor occupies, which is no ratio at all.
        let odd = mib_pages(1024, 2048, 3072, 0, 500, 400);
        let two_to_one = mib_pages(1024, 2048, 3072, 0, 500, 1000);
        assert_eq!(bytes_before_swap(&odd, 16_384), bytes_before_swap(&two_to_one, 16_384));
    }

    #[test]
    fn an_empty_compressor_counts_two_to_one() {
        // Past the free gigabyte each page taken adds one to the compressor:
        // (0.6 * 6144 + 1024) / (0.6 + 1) = 2944 MiB, give or take a page of
        // rounding.
        let fresh = mib_pages(1024, 2048, 3072, 0, 0, 0);
        let bytes = bytes_before_swap(&fresh, 16_384);
        assert!(bytes.abs_diff(2944 * 1_048_576) <= 16_384, "{bytes}");
    }

    // Default-mode clamp: when no explicit budget is set, load_budget_with_scheduler
    // should clamp to min(budget, available_ram) and subtract scheduler overhead.
    #[test]
    fn default_mode_clamps_to_available_with_scheduler_offset() {
        let m = MemoryBudget::detect(None);
        let scheduler_overhead = 100 * 1_048_576; // 100 MB

        let load_budget = m.load_budget_with_scheduler(scheduler_overhead);

        // The effective working budget is min(configured budget, available_ram).
        // Since budget == available_ram when no explicit budget is set, we should get:
        let expected = m.available_ram.saturating_sub(scheduler_overhead);
        assert_eq!(load_budget, expected, "default-mode clamp must account for scheduler overhead");
    }

    // Explicit budget clamped correctly with scheduler offset: ensure that
    // explicit budgets are clamped to available_ram before scheduler subtraction.
    #[test]
    fn explicit_budget_clamped_then_scheduler_offset_applied() {
        let m = MemoryBudget::detect(Some("8G"));
        let scheduler_overhead = 50 * 1_048_576; // 50 MB

        let load_budget = m.load_budget_with_scheduler(scheduler_overhead);

        // load_budget should be min(8GB, available_ram) - scheduler_overhead
        let expected = std::cmp::min(m.budget, m.available_ram).saturating_sub(scheduler_overhead);
        assert_eq!(load_budget, expected, "explicit budget must be clamped then scheduler-offset applied");
    }

    #[test]
    fn the_room_covers_contexts_up_to_its_spare_bytes() {
        let room = ContextRoom::new(250);
        assert!(room.lock().take(100));
        assert!(room.lock().take(100));
        assert!(!room.lock().take(100), "a third context would pass the spare 250 bytes");
        room.give_back(100);
        assert!(room.lock().take(100));
    }

    #[test]
    fn a_model_loading_shrinks_the_room_for_the_next_context() {
        let room = ContextRoom::new(300);
        assert!(room.lock().take(100));
        room.set_spare(150);
        assert!(!room.lock().take(100));
        room.set_spare(200);
        assert!(room.lock().take(100));
    }

    #[test]
    fn a_waiting_request_wakes_when_a_context_is_given_back() {
        let room = std::sync::Arc::new(ContextRoom::new(100));
        assert!(room.lock().take(100));
        let giver = {
            let room = room.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                room.give_back(100);
            })
        };
        let started = std::time::Instant::now();
        let mut held = room.lock();
        while !held.take(100) {
            held = room.wait(held);
        }
        drop(held);
        giver.join().unwrap();
        assert!(started.elapsed() < LOOK_AGAIN, "woken by the give-back, not by the timeout");
    }
}
