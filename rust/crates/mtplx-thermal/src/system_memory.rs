//! What the rest of the Mac has left: memory the kernel can hand out without
//! compressing (the port of Python's `mtplx/system_memory.py`).
//!
//! The allocator guard measures the engine against its own Metal limit, sized
//! from total RAM when the daemon starts; it says nothing about the other apps
//! on the desktop. A long cold prefill adds 10 to 15 GiB on top of the
//! resident weights, and when an editor and two browsers already hold the rest
//! macOS compresses and swaps the desktop until the UI stops answering.
//!
//! The supply is read from `host_statistics64(HOST_VM_INFO64)`: free pages
//! (the kernel's free count already includes speculative pages), purgeable
//! pages, and the file-backed pages that are not speculative (speculative
//! pages are in both counters, so they are taken once). File-backed pages are
//! credited in full because the kernel reclaims clean file pages without
//! compressing; the floors are the margin for the dirty or busy share, and the
//! death signature catches a Mac whose file cache is large while reclaim
//! stalls anyway. `kern.memorystatus_level` is kept as a coarse reported
//! signal only: it counts every app's anonymous memory as available.
//!
//! The floor scales with what is wired, because wired pages cannot be
//! compressed or paged. On Macs at or above 48 GiB it is the largest of
//! 1 GiB, 2.5 percent of RAM and a sixteenth of wired; below 48 GiB the
//! admission floor eases quadratically from `512 MiB + wired // 64` at
//! 16 GiB up to that rule at 48 GiB. In-flight crash detectors read
//! [`crash_guard_floors`], which keeps the full ceiling so tightening
//! admission headroom below 48 GiB never blinds swap-thrash or
//! compressor-full aborts. The shed floor is twice the abort floor.
//!
//! Everything here degrades to "unknown" and never to a refusal: a guard that
//! cannot read the machine takes no action.

use std::ptr;
use std::sync::{Mutex, OnceLock, PoisonError};

use serde_json::{Map, Value};

use crate::{f64_to_i64, py_float, py_strip, wide_f64};

/// One gibibyte in bytes, Python's `GIB`.
pub const GIB: u64 = 1024 * 1024 * 1024;
/// One mebibyte in bytes, Python's `MIB`.
pub const MIB: u64 = 1024 * 1024;

/// Python's `_ABORT_FLOOR_FRACTION`: 2.5 percent of RAM.
const ABORT_FLOOR_FRACTION: f64 = 0.025;
/// Python's `_ABORT_FLOOR_MIN_BYTES`.
const ABORT_FLOOR_MIN_BYTES: u64 = GIB;
/// Python's `_ABORT_FLOOR_WIRED_DIVISOR`.
const ABORT_FLOOR_WIRED_DIVISOR: u64 = 16;
/// Python's `_SMALL_MAC_RAM_FLOOR_BYTES`.
const SMALL_MAC_RAM_FLOOR_BYTES: u64 = 16 * GIB;
/// Python's `_SMALL_MAC_RAM_CUTOFF_BYTES`.
const SMALL_MAC_RAM_CUTOFF_BYTES: u64 = 48 * GIB;
/// Python's `_SMALL_MAC_ABORT_FLOOR_MIN_BYTES`.
const SMALL_MAC_ABORT_FLOOR_MIN_BYTES: u64 = 512 * MIB;
/// Python's `_SMALL_MAC_WIRED_DIVISOR`.
const SMALL_MAC_WIRED_DIVISOR: u64 = 64;
/// Python's `_SHED_FLOOR_MULTIPLE`.
const SHED_FLOOR_MULTIPLE: u64 = 2;
/// Python's `_ABORT_FLOOR_WIRED_DIVISOR // _SHED_FLOOR_MULTIPLE`.
const SHED_FLOOR_WIRED_DIVISOR: u64 = ABORT_FLOOR_WIRED_DIVISOR / SHED_FLOOR_MULTIPLE;

/// Python's `_THRASH_COMPRESSOR_BYTES_PER_S`.
const THRASH_COMPRESSOR_BYTES_PER_S: u64 = 256 * MIB;
/// Python's `_THRASH_SWAP_BYTES_PER_S`.
const THRASH_SWAP_BYTES_PER_S: u64 = 64 * MIB;
/// Python's `_THRASH_MIN_GROWTH_BYTES`.
const THRASH_MIN_GROWTH_BYTES: u64 = 256 * MIB;
/// Python's `_KERNEL_FREE_TARGET_FALLBACK_PAGES`.
const KERNEL_FREE_TARGET_FALLBACK_PAGES: u64 = 4000;
/// Python's `_KERNEL_PAGE_SIZE_FALLBACK_BYTES`.
const KERNEL_PAGE_SIZE_FALLBACK_BYTES: u64 = 16 * 1024;
/// Python's `_RUNAWAY_COMPRESSOR_RAM_DIVISOR`.
const RUNAWAY_COMPRESSOR_RAM_DIVISOR: u64 = 8;
/// Python's `_RUNAWAY_COMPRESSOR_MIN_BYTES`.
const RUNAWAY_COMPRESSOR_MIN_BYTES: u64 = 4 * GIB;
/// Python's `_RUNAWAY_EPISODE_QUIET_S`.
const RUNAWAY_EPISODE_QUIET_S: f64 = 300.0;
/// Python's `_FULL_COMPRESSOR_RAM_DIVISOR`.
const FULL_COMPRESSOR_RAM_DIVISOR: u64 = 4;
/// Python's `_FULL_COMPRESSOR_MIN_BYTES`.
const FULL_COMPRESSOR_MIN_BYTES: u64 = 8 * GIB;
/// Python's `_STARVED_SWAP_MIN_GROWTH_BYTES`.
const STARVED_SWAP_MIN_GROWTH_BYTES: u64 = 64 * MIB;
/// Python's `_THRASH_WINDOW_S`: the guard loop's own tick.
const THRASH_WINDOW_S: f64 = 10.0;
/// Python's `_INACTIVE_CREDIT_MIN_RAM_BYTES`.
const INACTIVE_CREDIT_MIN_RAM_BYTES: u64 = 96 * GIB;
/// Python's `_INACTIVE_CREDIT_DIVISOR`.
const INACTIVE_CREDIT_DIVISOR: u64 = 4;
/// Python's `_INACTIVE_CREDIT_MAX_BYTES`.
const INACTIVE_CREDIT_MAX_BYTES: u64 = 4 * GIB;
/// Python's `_INACTIVE_CREDIT_MAX_SWAP_BYTES`.
const INACTIVE_CREDIT_MAX_SWAP_BYTES: u64 = 8 * GIB;

/// Python's `MTPLX_SYSTEM_MEMORY_GUARD`.
const SYSTEM_MEMORY_GUARD_ENV: &str = "MTPLX_SYSTEM_MEMORY_GUARD";
/// Python's `MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES`.
const REHEARSAL_ENV: &str = "MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES";
/// Python's `MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES`.
const ABORT_FLOOR_ENV: &str = "MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES";
/// Python's `MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES`.
const SHED_FLOOR_ENV: &str = "MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES";
/// Python's `_INACTIVE_CREDIT_ENV`.
const INACTIVE_CREDIT_ENV: &str = "MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT";

/// One reading of the kernel's memory accounting, Python's `SystemMemory`.
///
/// `available_bytes` is the supply: what the kernel can hand out without
/// compressing or swapping (free, purgeable and file-backed pages).
/// `free_bytes` is the part that needs no reclaim at all (free, which
/// includes speculative, plus purgeable). `level_percent` is
/// `kern.memorystatus_level`, reported for comparison only. The optional
/// `inactive_bytes`, `purgeable_bytes`, `speculative_bytes` and
/// `internal_bytes` carry the `vm_statistics64` breakdown for observability
/// and Law-5-bounded reclaimable-inactive admission credit.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemMemory {
    /// Kernel supply in bytes: `min(total, free + file-backed)`.
    pub available_bytes: u64,
    /// Physical RAM in bytes (`hw.memsize`).
    pub total_bytes: u64,
    /// `kern.memorystatus_level` in `0..=100`, or -1 when unreadable.
    pub level_percent: i32,
    /// Free plus purgeable bytes, or `None` when not a kernel reading.
    pub free_bytes: Option<u64>,
    /// Clean file-backed bytes excluding speculative pages.
    pub file_backed_bytes: Option<u64>,
    /// Wired bytes (`wire_count * page`).
    pub wired_bytes: Option<u64>,
    /// Compressor bytes (`compressor_page_count * page`).
    pub compressor_bytes: Option<u64>,
    /// Swap in use (`vm.swapusage`'s `xsu_used`).
    pub swap_used_bytes: Option<u64>,
    /// Seconds on the process monotonic clock.
    pub monotonic_s: f64,
    /// Inactive pages in bytes.
    pub inactive_bytes: Option<u64>,
    /// Purgeable pages in bytes.
    pub purgeable_bytes: Option<u64>,
    /// Speculative pages in bytes.
    pub speculative_bytes: Option<u64>,
    /// Internal (anonymous) pages in bytes.
    pub internal_bytes: Option<u64>,
}

/// Python's dataclass defaults: `wired_bytes` defaults to 0, everything else
/// optional to `None`, and the three required fields to zero.
impl Default for SystemMemory {
    fn default() -> Self {
        Self {
            available_bytes: 0,
            total_bytes: 0,
            level_percent: 0,
            free_bytes: None,
            file_backed_bytes: None,
            wired_bytes: Some(0),
            compressor_bytes: None,
            swap_used_bytes: None,
            monotonic_s: 0.0,
            inactive_bytes: None,
            purgeable_bytes: None,
            speculative_bytes: None,
            internal_bytes: None,
        }
    }
}

/// The environment the probe reads, or an explicit map so tests can drive
/// every switch without touching the process environment.
struct Env<'a> {
    process: bool,
    pairs: &'a [(&'a str, &'a str)],
}

impl Env<'_> {
    fn process() -> Env<'static> {
        Env {
            process: true,
            pairs: &[],
        }
    }

    #[cfg(test)]
    fn pairs<'a>(pairs: &'a [(&'a str, &'a str)]) -> Env<'a> {
        Env {
            process: false,
            pairs,
        }
    }

    /// Python's `os.environ.get(name)`: missing and non-Unicode values differ
    /// only in that a non-Unicode value is never one of the off tokens.
    fn get(&self, name: &str) -> Option<String> {
        if self.process {
            std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
        } else {
            self.pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }
}

fn optional_u64(value: Option<u64>) -> Value {
    value.map_or(Value::Null, Value::from)
}

impl SystemMemory {
    /// Python's `to_dict`: insertion-ordered JSON with its keys and nulls.
    ///
    /// Always present: `available_bytes`, `free_bytes`, `file_backed_bytes`,
    /// `wired_bytes`, `compressor_bytes`, `swap_used_bytes`, `total_bytes` and
    /// `memorystatus_level`. `inactive_bytes`, `purgeable_bytes`,
    /// `speculative_bytes` and `internal_bytes` appear when read, and
    /// `reclaimable_inactive_credit_bytes` only when the credit is positive.
    #[must_use]
    pub fn to_json(&self) -> Value {
        self.to_json_with(&Env::process())
    }

    fn to_json_with(&self, env: &Env<'_>) -> Value {
        self.to_json_with_starved(env, starved_free_bytes())
    }

    fn to_json_with_starved(&self, env: &Env<'_>, starved_bytes: u64) -> Value {
        let mut payload = Map::new();
        payload.insert(
            "available_bytes".to_owned(),
            Value::from(self.available_bytes),
        );
        payload.insert("free_bytes".to_owned(), optional_u64(self.free_bytes));
        payload.insert(
            "file_backed_bytes".to_owned(),
            optional_u64(self.file_backed_bytes),
        );
        payload.insert("wired_bytes".to_owned(), optional_u64(self.wired_bytes));
        payload.insert(
            "compressor_bytes".to_owned(),
            optional_u64(self.compressor_bytes),
        );
        payload.insert(
            "swap_used_bytes".to_owned(),
            optional_u64(self.swap_used_bytes),
        );
        payload.insert("total_bytes".to_owned(), Value::from(self.total_bytes));
        payload.insert(
            "memorystatus_level".to_owned(),
            Value::from(self.level_percent),
        );
        if let Some(value) = self.inactive_bytes {
            payload.insert("inactive_bytes".to_owned(), Value::from(value));
        }
        if let Some(value) = self.purgeable_bytes {
            payload.insert("purgeable_bytes".to_owned(), Value::from(value));
        }
        if let Some(value) = self.speculative_bytes {
            payload.insert("speculative_bytes".to_owned(), Value::from(value));
        }
        if let Some(value) = self.internal_bytes {
            payload.insert("internal_bytes".to_owned(), Value::from(value));
        }
        let credit = reclaimable_credit_with_starved(Some(self), env, starved_bytes);
        if credit > 0 {
            payload.insert(
                "reclaimable_inactive_credit_bytes".to_owned(),
                Value::from(credit),
            );
        }
        Value::Object(payload)
    }
}

/// Python's off-switch parse: blank and any value other than `0`, `off`,
/// `false` or `no` (trimmed, case-insensitive) leaves a default-on feature on.
fn guard_enabled_from(raw: Option<&str>) -> bool {
    let text = raw.unwrap_or("1").trim().to_lowercase();
    !matches!(text.as_str(), "0" | "off" | "false" | "no")
}

/// Python's `system_memory_guard_enabled`: whether the guard runs.
///
/// `MTPLX_SYSTEM_MEMORY_GUARD` defaults to on; `0`, `off`, `false` and `no`
/// (trimmed, case-insensitive) turn it off.
#[must_use]
pub fn system_memory_guard_enabled() -> bool {
    guard_enabled_from(Env::process().get(SYSTEM_MEMORY_GUARD_ENV).as_deref())
}

const BYTE_SUFFIXES: [(&str, u64); 9] = [
    ("KIB", 1024),
    ("KB", 1024),
    ("K", 1024),
    ("MIB", MIB),
    ("MB", MIB),
    ("M", MIB),
    ("GIB", GIB),
    ("GB", GIB),
    ("G", GIB),
];

/// Python's `_parse_bytes`: an integer byte count with an optional K/M/G
/// suffix (`KB`/`KiB`/`K`, checked in that order), read through `float()` and
/// truncated toward zero. `None` for blank or unparseable text and for
/// non-finite values (Python's `nan` raises `ValueError`; its `inf` raises
/// `OverflowError`, where this degrades to `None`).
fn parse_bytes(raw: &str) -> Option<i64> {
    let mut text = py_strip(raw).to_uppercase();
    if text.is_empty() {
        return None;
    }
    let mut scale: u64 = 1;
    for (suffix, factor) in BYTE_SUFFIXES {
        if let Some(stripped) = text.strip_suffix(suffix) {
            text = stripped.to_owned();
            scale = factor;
            break;
        }
    }
    let value = py_float(&text)?;
    if !value.is_finite() {
        return None;
    }
    Some(f64_to_i64(value * wide_f64(i128::from(scale))))
}

/// Python's `_read_kernel` (macOS), or `None` when the machine cannot be read.
#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::CStr;
    use std::mem::size_of;
    use std::ptr;
    use std::sync::OnceLock;

    use libc::c_void;

    use super::SystemMemory;
    use crate::wide_f64;

    /// Python's `_HOST_VM_INFO64`.
    const HOST_VM_INFO64: libc::c_int = 4;
    /// Python's `_VMStatistics64` is 160 bytes, passed to
    /// `host_statistics64` as 40 32-bit words.
    const VM_STATISTICS64_WORDS: libc::mach_msg_type_number_t = 40;

    /// `struct xsw_usage` behind `sysctl vm.swapusage` (32 bytes, matching
    /// Python's `_XswUsage`).
    #[repr(C)]
    struct XswUsage {
        _xsu_total: u64,
        _xsu_avail: u64,
        xsu_used: u64,
        _xsu_pagesize: u32,
        _xsu_encrypted: i32,
    }

    /// The frozen `xsw_usage` size: a layout slip fails the build.
    const _: () = assert!(size_of::<XswUsage>() == 32);

    #[link(name = "System", kind = "dylib")]
    unsafe extern "C" {
        fn host_page_size(
            host: libc::host_t,
            out_page_size: *mut libc::vm_size_t,
        ) -> libc::kern_return_t;
        /// The Mach trap behind Python's `libc.mach_host_self()`; declared
        /// here because libc's wrapper is deprecated.
        fn mach_host_self() -> libc::mach_port_t;
    }

    /// Python's `_host_port`: one `mach_host_self` send right for the life of
    /// the process. Every `mach_host_self` call adds a user reference to the
    /// host port, and the guard reads the machine for as long as the daemon
    /// runs; `OnceLock` keeps two first calls on different threads from taking
    /// two, as Python's lock does.
    fn host_port() -> libc::mach_port_t {
        static HOST_PORT: OnceLock<libc::mach_port_t> = OnceLock::new();
        *HOST_PORT.get_or_init(|| {
            // SAFETY: `mach_host_self` takes no arguments and always returns
            // the process's host port send right; it cannot fault.
            unsafe { mach_host_self() }
        })
    }

    /// Python's `_sysctl_int(name, 4)`: a signed 32-bit sysctl.
    pub(super) fn sysctl_i32(name: &CStr) -> Option<i32> {
        let mut value: i32 = 0;
        let mut size = size_of::<i32>();
        // SAFETY: `name` is NUL-terminated; `value` and `size` are valid
        // writable pointers for a 4-byte reply, and `newp` is null so nothing
        // is written to the kernel.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast::<c_void>(),
                &raw mut size,
                ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(value)
    }

    /// Python's `_sysctl_int(name, 8)`: an unsigned 64-bit sysctl.
    pub(super) fn sysctl_u64(name: &CStr) -> Option<u64> {
        let mut value: u64 = 0;
        let mut size = size_of::<u64>();
        // SAFETY: `name` is NUL-terminated; `value` and `size` are valid
        // writable pointers for an 8-byte reply, and `newp` is null so nothing
        // is written to the kernel.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast::<c_void>(),
                &raw mut size,
                ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(value)
    }

    /// Python's `time.monotonic()` on macOS: `CLOCK_UPTIME_RAW` seconds.
    pub(super) fn monotonic_s() -> f64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `CLOCK_UPTIME_RAW` is a valid clock id and `ts` is a valid
        // writable `timespec`; the call cannot fault.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &raw mut ts) };
        if rc != 0 {
            return 0.0;
        }
        wide_f64(i128::from(ts.tv_sec)) + wide_f64(i128::from(ts.tv_nsec)) / 1_000_000_000.0
    }

    /// Python's `_read_vm_statistics`: `host_statistics64(HOST_VM_INFO64)`
    /// and the host page size; `None` on any failure or a zero page size.
    pub(super) fn read_vm_statistics() -> Option<(libc::vm_statistics64, u64)> {
        // SAFETY: `vm_statistics64` holds only integers and byte arrays, so
        // an all-zero value is valid.
        let mut info: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count: libc::mach_msg_type_number_t = VM_STATISTICS64_WORDS;
        // SAFETY: `host_port` is the process host port; `info` is a writable
        // buffer whose first 160 bytes (the word count Python passes) cover
        // every field `vm_statistics64` defines here; `count` is a valid
        // in/out pointer to the buffer's 32-bit word count.
        let rc = unsafe {
            libc::host_statistics64(
                host_port(),
                HOST_VM_INFO64,
                (&raw mut info).cast::<libc::integer_t>(),
                &raw mut count,
            )
        };
        if rc != 0 {
            return None;
        }
        let mut page: libc::vm_size_t = 0;
        // SAFETY: `host_port` is the process host port and `page` is a valid
        // writable `vm_size_t`.
        let rc = unsafe { host_page_size(host_port(), &raw mut page) };
        if rc != 0 {
            return None;
        }
        let page = u64::try_from(page).ok()?;
        if page == 0 {
            return None;
        }
        Some((info, page))
    }

    /// Python's `_read_swap_used_bytes`: `vm.swapusage`'s `xsu_used`.
    fn read_swap_used_bytes() -> Option<u64> {
        // SAFETY: `XswUsage` holds only integers, so an all-zero value is
        // valid.
        let mut usage: XswUsage = unsafe { std::mem::zeroed() };
        let mut size = size_of::<XswUsage>();
        // SAFETY: `usage` is a writable 32-byte buffer and `size` says so;
        // `newp` is null, so nothing is written to the kernel.
        let rc = unsafe {
            libc::sysctlbyname(
                c"vm.swapusage".as_ptr(),
                (&raw mut usage).cast::<c_void>(),
                &raw mut size,
                ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(usage.xsu_used)
    }

    /// Python's `_supply_from_statistics`: `(free_bytes, file_backed_bytes)`.
    ///
    /// `free_count` already includes speculative pages, and so does
    /// `external_page_count` (a speculative page is a file page read ahead):
    /// the file-backed credit leaves them out so they count once.
    fn supply_from_statistics(info: &libc::vm_statistics64, page: u64) -> (u64, u64) {
        let speculative = u64::from(info.speculative_count);
        let free_pages = u64::from(info.free_count) + u64::from(info.purgeable_count);
        let free = free_pages * page;
        let file_backed = u64::from(info.external_page_count).saturating_sub(speculative) * page;
        (free, file_backed)
    }

    /// Python's `_read_kernel`: one complete kernel reading, or `None`.
    pub(super) fn read_kernel() -> Option<SystemMemory> {
        let total = sysctl_u64(c"hw.memsize")?;
        if total == 0 {
            return None;
        }
        let (info, page) = read_vm_statistics()?;
        let (free, file_backed) = supply_from_statistics(&info, page);
        let level = sysctl_i32(c"kern.memorystatus_level");
        let level_percent = match level {
            Some(value) if (0..=100).contains(&value) => value,
            _ => -1,
        };
        let swap_used_bytes = read_swap_used_bytes();
        let monotonic_s = monotonic_s();
        let page_bytes = |count: libc::natural_t| u64::from(count) * page;
        Some(SystemMemory {
            available_bytes: total.min(free.saturating_add(file_backed)),
            total_bytes: total,
            level_percent,
            free_bytes: Some(free),
            file_backed_bytes: Some(file_backed),
            wired_bytes: Some(page_bytes(info.wire_count)),
            compressor_bytes: Some(page_bytes(info.compressor_page_count)),
            swap_used_bytes,
            monotonic_s,
            inactive_bytes: Some(page_bytes(info.inactive_count)),
            purgeable_bytes: Some(page_bytes(info.purgeable_count)),
            speculative_bytes: Some(page_bytes(info.speculative_count)),
            internal_bytes: Some(page_bytes(info.internal_page_count)),
        })
    }

    /// Python's `kern.memorystatus_vm_pressure_level` read.
    pub(super) fn pressure_level() -> u8 {
        super::pressure_level_from(sysctl_i32(c"kern.memorystatus_vm_pressure_level"))
    }

    /// Python's `vm.vm_page_free_target` and `hw.pagesize` reads.
    pub(super) fn free_target_and_page_size() -> (Option<i64>, Option<u64>) {
        (
            sysctl_i32(c"vm.vm_page_free_target").map(i64::from),
            sysctl_u64(c"hw.pagesize"),
        )
    }
}

/// Safe degradation on non-macOS hosts: the probe reads nothing.
#[cfg(not(target_os = "macos"))]
mod platform {
    use super::SystemMemory;

    pub(super) fn read_kernel() -> Option<SystemMemory> {
        None
    }

    pub(super) fn pressure_level() -> u8 {
        0
    }

    pub(super) fn free_target_and_page_size() -> (Option<i64>, Option<u64>) {
        (None, None)
    }
}

/// The kernel's reading, or `None` when the guard is off or the machine
/// cannot be read.
///
/// `MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES` replaces the supply figure
/// with a fixed value (free pages are capped at it too) so the shed, refuse
/// and abort paths can be exercised on a machine that is not actually short
/// of memory. A rehearsal reading keeps only the base datapoints: the
/// inactive, purgeable, speculative and internal breakdown is omitted.
#[must_use]
pub fn read_system_memory() -> Option<SystemMemory> {
    read_system_memory_with(&Env::process(), &platform::read_kernel)
}

fn read_system_memory_with<F>(env: &Env<'_>, reader: &F) -> Option<SystemMemory>
where
    F: Fn() -> Option<SystemMemory> + ?Sized,
{
    if !guard_enabled_from(env.get(SYSTEM_MEMORY_GUARD_ENV).as_deref()) {
        return None;
    }
    let reading = reader()?;
    let Some(rehearsal) = env.get(REHEARSAL_ENV).and_then(|raw| parse_bytes(&raw)) else {
        return Some(reading);
    };
    let total = reading.total_bytes;
    if total == 0 {
        // Python's rehearsal would divide by zero here; a zero-RAM reading
        // cannot be a real probe result, so degrade to unknown instead.
        return None;
    }
    let available = if rehearsal <= 0 {
        0
    } else {
        u64::try_from(rehearsal).unwrap_or(u64::MAX).min(total)
    };
    let level = u128::from(available) * 100 / u128::from(total);
    let level_percent = i32::try_from(level).unwrap_or(-1);
    Some(SystemMemory {
        available_bytes: available,
        total_bytes: total,
        level_percent,
        free_bytes: reading.free_bytes.map(|free| free.min(available)),
        file_backed_bytes: reading.file_backed_bytes,
        wired_bytes: reading.wired_bytes,
        compressor_bytes: reading.compressor_bytes,
        swap_used_bytes: reading.swap_used_bytes,
        monotonic_s: reading.monotonic_s,
        ..SystemMemory::default()
    })
}

/// Python's `_memory_pressure_level` (`server/openai.py`): the kernel's
/// `kern.memorystatus_vm_pressure_level`, 1 normal, 2 warning, 4 critical,
/// 0 when it cannot be read. Values outside `u8` also read as 0.
#[must_use]
pub fn pressure_level() -> u8 {
    platform::pressure_level()
}

fn pressure_level_from(raw: Option<i32>) -> u8 {
    raw.and_then(|value| u8::try_from(value).ok()).unwrap_or(0)
}

/// Python's `starved_free_bytes`: the kernel's free-page target in bytes,
/// `vm.vm_page_free_target` pages of `hw.pagesize`, read once and cached.
///
/// Free pages under it mean the pageout daemon is not keeping up, which is
/// when compressor growth is the death signature even with a large file
/// cache. Falls back to 4,000 pages of 16 KiB when unreadable.
#[must_use]
pub fn starved_free_bytes() -> u64 {
    static CACHED: OnceLock<u64> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let (pages, page_size) = platform::free_target_and_page_size();
        starved_bytes_from(pages, page_size)
    })
}

// The starved-free detectors and admission helpers below take the free-page
// target as `starved_bytes` in their `*_with_starved` forms. Production passes
// [`starved_free_bytes`] through the `*_with` wrappers; the Python vector
// replay pins the recorded 65,536,000 bytes so it does not depend on the
// host's `vm.vm_page_free_target`.

/// Python's fallback rule for `starved_free_bytes`, separated so every
/// missing, zero and negative case is testable off the live kernel.
fn starved_bytes_from(pages: Option<i64>, page_size: Option<u64>) -> u64 {
    let pages = match pages {
        Some(pages) if pages > 0 => u64::try_from(pages).unwrap_or(0),
        _ => KERNEL_FREE_TARGET_FALLBACK_PAGES,
    };
    let page_size = match page_size {
        Some(page_size) if page_size > 0 => page_size,
        _ => KERNEL_PAGE_SIZE_FALLBACK_BYTES,
    };
    pages.saturating_mul(page_size)
}

/// Python's `int(total * 0.025)`: float multiply, then truncate toward zero.
fn abort_fraction(total: u64) -> u64 {
    let scaled = wide_f64(i128::from(total)) * ABORT_FLOOR_FRACTION;
    u64::try_from(f64_to_i64(scaled)).unwrap_or(0)
}

fn system_memory_floors_with(
    total_bytes: u64,
    wired_bytes: Option<u64>,
    env: &Env<'_>,
) -> (u64, u64) {
    let wired = wired_bytes.unwrap_or(0);
    let abort_override = env
        .get(ABORT_FLOOR_ENV)
        .and_then(|raw| parse_bytes(&raw))
        .filter(|&value| value > 0);
    let abort = if let Some(value) = abort_override {
        u64::try_from(value).unwrap_or(u64::MAX)
    } else {
        let total = total_bytes;
        let large_abort = ABORT_FLOOR_MIN_BYTES
            .max(abort_fraction(total))
            .max(wired / ABORT_FLOOR_WIRED_DIVISOR);
        if total >= SMALL_MAC_RAM_CUTOFF_BYTES {
            large_abort
        } else {
            let small_abort = SMALL_MAC_ABORT_FLOOR_MIN_BYTES + wired / SMALL_MAC_WIRED_DIVISOR;
            if total <= SMALL_MAC_RAM_FLOOR_BYTES {
                small_abort
            } else {
                // `large_abort` is at least `small_abort` on every tier above
                // 16 GiB; the quadratic ease-in uses 128-bit products because
                // the 32 GiB span squared exceeds `u64`.
                let span = u128::from(SMALL_MAC_RAM_CUTOFF_BYTES - SMALL_MAC_RAM_FLOOR_BYTES);
                let offset = u128::from(total - SMALL_MAC_RAM_FLOOR_BYTES);
                let delta = u128::from(large_abort - small_abort) * offset * offset / (span * span);
                small_abort + u64::try_from(delta).unwrap_or(u64::MAX)
            }
        }
    };
    let shed_override = env
        .get(SHED_FLOOR_ENV)
        .and_then(|raw| parse_bytes(&raw))
        .filter(|&value| value > 0);
    let shed = if let Some(value) = shed_override {
        u64::try_from(value).unwrap_or(u64::MAX)
    } else {
        // Sub-48 GiB Macs ease abort below wired // 16 so valid fits are not
        // refused, while shedding still engages at wired // 8 so the pool and
        // idle session bank yield before macOS compresses and swaps.
        abort
            .saturating_mul(SHED_FLOOR_MULTIPLE)
            .max(wired / SHED_FLOOR_WIRED_DIVISOR)
    };
    (shed.max(abort), abort)
}

/// Python's `system_memory_floors`: `(shed_floor_bytes, abort_floor_bytes)`
/// for a machine of this size and wiring.
///
/// Macs at or above 48 GiB use `max(1 GiB, 2.5% RAM, wired // 16)`; smaller
/// Macs ease quadratically from `512 MiB + wired // 64` at 16 GiB up to the
/// 48 GiB curve, keeping wired growth reflected on every 8 to 36 GiB tier.
/// `MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES` and
/// `MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES` override the two floors when they
/// parse as positive byte counts.
#[must_use]
pub fn system_memory_floors(total_bytes: u64, wired_bytes: Option<u64>) -> (u64, u64) {
    system_memory_floors_with(total_bytes, wired_bytes, &Env::process())
}

/// Python's `crash_guard_floors`: `(shed_ceiling, free_ceiling)` for the
/// in-flight crash detectors (`thrashing_base` and `compressor_full`).
///
/// Decoupled from the lowered sub-48 GiB admission floor so smaller Macs
/// never blind swap-out thrashing or full-compressor aborts in the
/// `512 MiB .. wired // 16` danger zone; always at least as high as both
/// `system_memory_floors` and `max(1 GiB, 2.5% RAM, wired // 16)`.
#[must_use]
pub fn crash_guard_floors(total_bytes: u64, wired_bytes: Option<u64>) -> (u64, u64) {
    crash_guard_floors_with(total_bytes, wired_bytes, &Env::process())
}

fn crash_guard_floors_with(
    total_bytes: u64,
    wired_bytes: Option<u64>,
    env: &Env<'_>,
) -> (u64, u64) {
    let (shed_floor, abort_floor) = system_memory_floors_with(total_bytes, wired_bytes, env);
    let wired = wired_bytes.unwrap_or(0);
    let guard_abort = abort_floor
        .max(ABORT_FLOOR_MIN_BYTES)
        .max(abort_fraction(total_bytes))
        .max(wired / ABORT_FLOOR_WIRED_DIVISOR);
    let guard_shed = shed_floor.max(guard_abort.saturating_mul(SHED_FLOOR_MULTIPLE));
    (guard_shed, guard_abort)
}

/// Python's `reading_floors`: the floors that apply to one reading (its RAM
/// and its wired memory).
#[must_use]
pub fn reading_floors(reading: &SystemMemory) -> (u64, u64) {
    reading_floors_with(reading, &Env::process())
}

fn reading_floors_with(reading: &SystemMemory, env: &Env<'_>) -> (u64, u64) {
    system_memory_floors_with(reading.total_bytes, reading.wired_bytes, env)
}

/// Python's `admission_floors`: the floors a request is admitted against,
/// with the request's own `growth_bytes` counted as wired.
///
/// The engine's allocations become wired memory in the kernel's accounting,
/// so a request admitted within `growth_bytes` of the abort floor would trip
/// late in its own prefill. Even when the reading omits a wired baseline, the
/// request's growth is still counted.
#[must_use]
pub fn admission_floors(reading: &SystemMemory, growth_bytes: u64) -> (u64, u64) {
    admission_floors_with(reading, growth_bytes, &Env::process())
}

fn admission_floors_with(reading: &SystemMemory, growth_bytes: u64, env: &Env<'_>) -> (u64, u64) {
    let wired = reading
        .wired_bytes
        .unwrap_or(0)
        .saturating_add(growth_bytes);
    system_memory_floors_with(reading.total_bytes, Some(wired), env)
}

/// Python's `_grew_fast`: growth reached `THRASH_MIN_GROWTH_BYTES` and the
/// rate over `elapsed` seconds reached `rate` bytes per second.
fn grew_fast(now: Option<u64>, then: Option<u64>, elapsed: f64, rate: u64) -> bool {
    let (Some(now), Some(then)) = (now, then) else {
        return false;
    };
    if elapsed <= 0.0 {
        return false;
    }
    let growth = i128::from(now) - i128::from(then);
    if growth < i128::from(THRASH_MIN_GROWTH_BYTES) {
        return false;
    }
    wide_f64(growth) / elapsed >= wide_f64(i128::from(rate))
}

/// Python's `thrashing_base`: the earlier reading the death signature is
/// measured from, or `None`.
///
/// The signature: free pages under the crash-guard free ceiling while swap
/// grew fast since one of the `previous` readings, or while the compressor
/// grew fast and either the supply is under the crash-guard shed ceiling or
/// free pages are starved; and free pages under the kernel's target while
/// swap grew 64 MiB at any rate. The first qualifying reading in `previous`
/// order is returned. Missing counters read as not thrashing.
#[must_use]
pub fn thrashing_base(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
) -> Option<SystemMemory> {
    thrashing_base_with(reading, previous, &Env::process())
}

fn thrashing_base_with(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
) -> Option<SystemMemory> {
    thrashing_base_with_starved(reading, previous, env, starved_free_bytes())
}

fn thrashing_base_with_starved(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
    starved_bytes: u64,
) -> Option<SystemMemory> {
    let reading = reading?;
    let free = reading.free_bytes?;
    let (guard_shed, guard_abort) =
        crash_guard_floors_with(reading.total_bytes, reading.wired_bytes, env);
    if free >= guard_abort {
        return None;
    }
    let starved = free < starved_bytes;
    // Compression counts when the kernel has little else to reclaim or its
    // free pages are under its own target; with a large clean file cache and
    // free pages above the target it is the kernel's own choice, bounded by
    // the runaway line. Swap always does.
    let compression_counts = reading.available_bytes < guard_shed || starved;
    for base in previous {
        if ptr::eq(base, reading) {
            continue;
        }
        let elapsed = reading.monotonic_s - base.monotonic_s;
        let compressor_fast = compression_counts
            && grew_fast(
                reading.compressor_bytes,
                base.compressor_bytes,
                elapsed,
                THRASH_COMPRESSOR_BYTES_PER_S,
            );
        let swap_fast = grew_fast(
            reading.swap_used_bytes,
            base.swap_used_bytes,
            elapsed,
            THRASH_SWAP_BYTES_PER_S,
        );
        if compressor_fast || swap_fast {
            return Some(base.clone());
        }
        if starved
            && elapsed > 0.0
            && let (Some(now), Some(then)) = (reading.swap_used_bytes, base.swap_used_bytes)
            && i128::from(now) - i128::from(then) >= i128::from(STARVED_SWAP_MIN_GROWTH_BYTES)
        {
            return Some(base.clone());
        }
    }
    None
}

/// Python's `memory_thrashing`: whether `reading` shows the death signature.
#[must_use]
pub fn memory_thrashing(reading: Option<&SystemMemory>, previous: &[SystemMemory]) -> bool {
    memory_thrashing_with(reading, previous, &Env::process())
}

fn memory_thrashing_with(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
) -> bool {
    memory_thrashing_with_starved(reading, previous, env, starved_free_bytes())
}

fn memory_thrashing_with_starved(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
    starved_bytes: u64,
) -> bool {
    thrashing_base_with_starved(reading, previous, env, starved_bytes).is_some()
}

/// Python's `compressor_runaway_bytes`: compressor growth within one run of
/// prefills that stops it, an eighth of RAM and at least 4 GiB.
#[must_use]
pub fn compressor_runaway_bytes(total_bytes: u64) -> u64 {
    RUNAWAY_COMPRESSOR_MIN_BYTES.max(total_bytes / RUNAWAY_COMPRESSOR_RAM_DIVISOR)
}

/// Python's `compressor_runaway`: whether the compressor grew past the
/// runaway line since `baseline` (the run of prefills' lowest reading). The
/// line is sized from the current reading's RAM; missing counters read as no
/// runaway.
#[must_use]
pub fn compressor_runaway(reading: Option<&SystemMemory>, baseline: Option<&SystemMemory>) -> bool {
    let (Some(reading), Some(baseline)) = (reading, baseline) else {
        return false;
    };
    if ptr::eq(reading, baseline) {
        return false;
    }
    let (Some(current), Some(base)) = (reading.compressor_bytes, baseline.compressor_bytes) else {
        return false;
    };
    let growth = i128::from(current) - i128::from(base);
    growth >= i128::from(compressor_runaway_bytes(reading.total_bytes))
}

/// Python's `CompressorEpisode`: the lowest compressor reading of the current
/// run of prefills.
///
/// Every prefill's per-chunk check adds its readings with [`note`]; the one
/// returned is what the runaway line measures from. A reading more than
/// `quiet_s` after the previous one starts a new run, so what the desktop
/// compresses between bursts of work (or while a model loads) is never
/// charged to a request, and compression the kernel gives back lowers the
/// mark. One per server; thread-safe.
///
/// [`note`]: CompressorEpisode::note
#[derive(Debug)]
pub struct CompressorEpisode {
    /// Seconds without a reading that end the run.
    pub quiet_s: f64,
    state: Mutex<EpisodeState>,
}

#[derive(Debug)]
struct EpisodeState {
    base: Option<SystemMemory>,
    last_s: Option<f64>,
}

/// The production episode with Python's default `_RUNAWAY_EPISODE_QUIET_S`.
impl Default for CompressorEpisode {
    fn default() -> Self {
        Self::new(RUNAWAY_EPISODE_QUIET_S)
    }
}

impl CompressorEpisode {
    /// The production run ends after `quiet_s` seconds without a reading
    /// (Python's default is 300 s).
    #[must_use]
    pub fn new(quiet_s: f64) -> Self {
        Self {
            quiet_s,
            state: Mutex::new(EpisodeState {
                base: None,
                last_s: None,
            }),
        }
    }

    /// Add one prefill reading and return the run's baseline, the lowest
    /// compressor reading of the current run, or `None` before the first
    /// compressor reading. A missing reading or compressor counter returns
    /// the current baseline without moving the run's clock.
    #[must_use]
    pub fn note(&self, reading: Option<&SystemMemory>) -> Option<SystemMemory> {
        let Some(reading) = reading else {
            return self
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .base
                .clone();
        };
        let Some(compressor) = reading.compressor_bytes else {
            return self
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .base
                .clone();
        };
        let now_s = reading.monotonic_s;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let replace = match state.base.as_ref() {
            None => true,
            Some(base) => {
                base.compressor_bytes.is_none()
                    || state.last_s.is_none_or(|last| now_s - last > self.quiet_s)
                    || base
                        .compressor_bytes
                        .is_some_and(|base_compressor| compressor < base_compressor)
            }
        };
        if replace {
            state.base = Some(reading.clone());
        }
        // Two prefills can note out of order by a few milliseconds; the run's
        // clock only moves forward. Python's `max(last, now)` keeps `last`
        // unless `now` is strictly greater.
        state.last_s = Some(state.last_s.map_or(
            now_s,
            |last| {
                if now_s > last { now_s } else { last }
            },
        ));
        state.base.clone()
    }

    /// Start a new run at `reading`: a request the runaway line refused ends
    /// the run it measured, so its retries are measured from here rather than
    /// from the compressed pages that are still held. Missing readings and
    /// compressor counters are ignored. The run's clock never moves backward.
    pub fn restart(&self, reading: Option<&SystemMemory>) {
        let Some(reading) = reading else {
            return;
        };
        if reading.compressor_bytes.is_none() {
            return;
        }
        let now_s = reading.monotonic_s;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.base = Some(reading.clone());
        state.last_s = Some(state.last_s.map_or(
            now_s,
            |last| {
                if now_s > last { now_s } else { last }
            },
        ));
    }

    /// Test-only view of the run clock so the Python vectors can pin `last_s`
    /// after `restart`; production never calls it.
    #[cfg(test)]
    fn last_s(&self) -> Option<f64> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_s
    }
}

/// Python's `compressor_full_bytes`: compressed memory that, with free pages
/// under the abort floor, is already too much for another prefill (a quarter
/// of RAM, at least 8 GiB).
#[must_use]
pub fn compressor_full_bytes(total_bytes: u64) -> u64 {
    FULL_COMPRESSOR_MIN_BYTES.max(total_bytes / FULL_COMPRESSOR_RAM_DIVISOR)
}

/// Python's `compressor_full`: whether the Mac already holds
/// `compressor_full_bytes` compressed, with free pages under the crash-guard
/// free ceiling, and is still losing ground.
///
/// Losing ground means free pages under the kernel's target, or the
/// compressor (256 MiB) or swap (64 MiB) grew since one of the `previous`
/// readings, at any rate. A desktop that holds that much compressed and is
/// steady is not refused.
#[must_use]
pub fn compressor_full(reading: Option<&SystemMemory>, previous: &[SystemMemory]) -> bool {
    compressor_full_with(reading, previous, &Env::process())
}

fn compressor_full_with(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
) -> bool {
    compressor_full_with_starved(reading, previous, env, starved_free_bytes())
}

fn compressor_full_with_starved(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
    starved_bytes: u64,
) -> bool {
    let Some(reading) = reading else {
        return false;
    };
    let Some(free) = reading.free_bytes else {
        return false;
    };
    let Some(compressor) = reading.compressor_bytes else {
        return false;
    };
    let (_guard_shed, guard_abort) =
        crash_guard_floors_with(reading.total_bytes, reading.wired_bytes, env);
    if free >= guard_abort || compressor < compressor_full_bytes(reading.total_bytes) {
        return false;
    }
    if free < starved_bytes {
        return true;
    }
    for base in previous {
        if ptr::eq(base, reading) {
            continue;
        }
        if reading.monotonic_s <= base.monotonic_s {
            continue;
        }
        if base.compressor_bytes.is_some_and(|base_compressor| {
            i128::from(compressor) - i128::from(base_compressor)
                >= i128::from(THRASH_MIN_GROWTH_BYTES)
        }) {
            return true;
        }
        if let (Some(now), Some(then)) = (reading.swap_used_bytes, base.swap_used_bytes)
            && i128::from(now) - i128::from(then) >= i128::from(STARVED_SWAP_MIN_GROWTH_BYTES)
        {
            return true;
        }
    }
    false
}

/// Python's `ReadingWindow`: the readings of the last `window_s` seconds plus
/// the newest one before them, for `memory_thrashing`. One per reader: the
/// guard loop keeps one, and each prefill's per-chunk check keeps its own.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadingWindow {
    /// Window length in monotonic seconds.
    pub window_s: f64,
    readings: Vec<SystemMemory>,
}

/// The production window with Python's default `_THRASH_WINDOW_S` (10 s).
impl Default for ReadingWindow {
    fn default() -> Self {
        Self::new(THRASH_WINDOW_S)
    }
}

impl ReadingWindow {
    /// A window of `window_s` monotonic seconds (Python's default is 10 s).
    #[must_use]
    pub fn new(window_s: f64) -> Self {
        Self {
            window_s,
            readings: Vec::new(),
        }
    }

    /// A copy of the retained readings, oldest first (Python's `readings()`).
    #[must_use]
    pub fn readings(&self) -> Vec<SystemMemory> {
        self.readings.clone()
    }

    /// Record one reading; `None` is ignored.
    pub fn add(&mut self, reading: Option<&SystemMemory>) {
        let Some(reading) = reading else {
            return;
        };
        let reading = reading.clone();
        let now_s = reading.monotonic_s;
        self.readings.push(reading);
        // Keep the newest reading older than the window: at the loop's 10 s
        // tick it is the only earlier one. Python tests `readings[1]`, not
        // the just-added tail, and keeps the oldest entry until that second
        // entry is a full window old.
        while self.readings.len() > 2 && now_s - self.readings[1].monotonic_s >= self.window_s {
            self.readings.remove(0);
        }
    }
}

/// Python's `system_pressure_level`: map a reading onto the guard's scale,
/// 1 normal, 2 warning, 4 critical.
///
/// A `None` reading or an unreadable machine is normal (1). The death
/// signature and full compressor come first (4), then the abort floor (4),
/// then the shed floor (2). The inactive credit is never applied here.
#[must_use]
pub fn system_pressure_level(reading: Option<&SystemMemory>, previous: &[SystemMemory]) -> u8 {
    system_pressure_level_with(reading, previous, &Env::process())
}

fn system_pressure_level_with(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
) -> u8 {
    system_pressure_level_with_starved(reading, previous, env, starved_free_bytes())
}

fn system_pressure_level_with_starved(
    reading: Option<&SystemMemory>,
    previous: &[SystemMemory],
    env: &Env<'_>,
    starved_bytes: u64,
) -> u8 {
    let Some(reading) = reading else {
        return 1;
    };
    let (shed_floor, abort_floor) = reading_floors_with(reading, env);
    if thrashing_base_with_starved(Some(reading), previous, env, starved_bytes).is_some()
        || compressor_full_with_starved(Some(reading), previous, env, starved_bytes)
    {
        return 4;
    }
    if reading.available_bytes < abort_floor {
        return 4;
    }
    if reading.available_bytes < shed_floor {
        return 2;
    }
    1
}

/// Python's `reclaimable_inactive_credit_bytes`: Law-5-bounded admission
/// credit for strictly disjoint idle inactive pages.
///
/// Credited only for pre-turn admission (never for the in-flight crash
/// detectors or `system_pressure_level`). Returns 0 if any invariant fails:
/// `MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT` is enabled (default on); RAM is at
/// least 96 GiB; `inactive_bytes`, `free_bytes` and `compressor_bytes` are
/// present; free pages are at least `starved_free_bytes()`; the compressor
/// is below half of `compressor_full_bytes`; swap, if present, is under
/// 8 GiB; and only strictly disjoint inactive anonymous bytes (inactive
/// minus file-backed minus purgeable) are eligible. Credited at 25 percent,
/// capped at 4 GiB and half the remaining compressor headroom.
#[must_use]
pub fn reclaimable_inactive_credit_bytes(reading: Option<&SystemMemory>) -> u64 {
    reclaimable_credit_with(reading, &Env::process())
}

fn reclaimable_credit_with(reading: Option<&SystemMemory>, env: &Env<'_>) -> u64 {
    reclaimable_credit_with_starved(reading, env, starved_free_bytes())
}

fn reclaimable_credit_with_starved(
    reading: Option<&SystemMemory>,
    env: &Env<'_>,
    starved_bytes: u64,
) -> u64 {
    let Some(reading) = reading else {
        return 0;
    };
    if !guard_enabled_from(env.get(INACTIVE_CREDIT_ENV).as_deref()) {
        return 0;
    }
    if reading.total_bytes < INACTIVE_CREDIT_MIN_RAM_BYTES {
        return 0;
    }
    let (Some(inactive), Some(free), Some(compressor)) = (
        reading.inactive_bytes,
        reading.free_bytes,
        reading.compressor_bytes,
    ) else {
        return 0;
    };
    if inactive == 0 {
        return 0;
    }
    if free < starved_bytes {
        return 0;
    }
    if reading
        .swap_used_bytes
        .is_some_and(|swap| swap >= INACTIVE_CREDIT_MAX_SWAP_BYTES)
    {
        return 0;
    }
    let safe_comp_ceiling = compressor_full_bytes(reading.total_bytes) / 2;
    if compressor >= safe_comp_ceiling {
        return 0;
    }
    let file_backed = reading.file_backed_bytes.unwrap_or(0);
    let purgeable = reading.purgeable_bytes.unwrap_or(0);
    let inactive_anon_min = inactive
        .saturating_sub(file_backed)
        .saturating_sub(purgeable);
    if inactive_anon_min == 0 {
        return 0;
    }
    let comp_headroom = safe_comp_ceiling - compressor;
    (inactive_anon_min / INACTIVE_CREDIT_DIVISOR)
        .min(INACTIVE_CREDIT_MAX_BYTES)
        .min(comp_headroom / 2)
}

/// Python's `effective_admission_available_bytes`: the supply pre-turn
/// admission uses, `available_bytes` plus the bounded inactive credit,
/// capped at total RAM.
#[must_use]
pub fn effective_admission_available_bytes(reading: Option<&SystemMemory>) -> u64 {
    effective_admission_available_with(reading, &Env::process())
}

fn effective_admission_available_with(reading: Option<&SystemMemory>, env: &Env<'_>) -> u64 {
    effective_admission_available_with_starved(reading, env, starved_free_bytes())
}

fn effective_admission_available_with_starved(
    reading: Option<&SystemMemory>,
    env: &Env<'_>,
    starved_bytes: u64,
) -> u64 {
    let Some(reading) = reading else {
        return 0;
    };
    reading
        .total_bytes
        .min(
            reading
                .available_bytes
                .saturating_add(reclaimable_credit_with_starved(
                    Some(reading),
                    env,
                    starved_bytes,
                )),
        )
}

/// The admission floor a shortfall is measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Floor {
    /// The floor below which the engine first gives back its own reusable
    /// memory (allocator pool, idle session state) and reads the Mac again.
    Shed,
    /// The floor below which a request is refused.
    Abort,
}

/// Python's `admission_shortfall_bytes`: how far a request's growth would
/// take the Mac's supply under `floor`, zero when it fits or the machine is
/// unreadable.
///
/// The request is charged once, for its own `growth_bytes`, against
/// [`admission_floors`] (the floors the Mac will have once the growth is
/// wired) and the effective admission supply, which includes the bounded
/// inactive credit on calm large Macs. The result saturates at `u64::MAX`
/// only for absurd floor overrides beyond that range.
#[must_use]
pub fn admission_shortfall_bytes(
    reading: Option<&SystemMemory>,
    growth_bytes: u64,
    floor: Floor,
) -> u64 {
    admission_shortfall_with(reading, growth_bytes, floor, &Env::process())
}

fn admission_shortfall_with(
    reading: Option<&SystemMemory>,
    growth_bytes: u64,
    floor: Floor,
    env: &Env<'_>,
) -> u64 {
    admission_shortfall_with_starved(reading, growth_bytes, floor, env, starved_free_bytes())
}

fn admission_shortfall_with_starved(
    reading: Option<&SystemMemory>,
    growth_bytes: u64,
    floor: Floor,
    env: &Env<'_>,
    starved_bytes: u64,
) -> u64 {
    let Some(reading) = reading else {
        return 0;
    };
    let (shed_floor, abort_floor) = admission_floors_with(reading, growth_bytes, env);
    let line = match floor {
        Floor::Shed => shed_floor,
        Floor::Abort => abort_floor,
    };
    let required = u128::from(growth_bytes) + u128::from(line);
    let effective = u128::from(effective_admission_available_with_starved(
        Some(reading),
        env,
        starved_bytes,
    ));
    u64::try_from(required.saturating_sub(effective)).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use serde_json::Value;

    use super::{
        ABORT_FLOOR_ENV, CompressorEpisode, Env, Floor, GIB, INACTIVE_CREDIT_ENV, MIB,
        REHEARSAL_ENV, ReadingWindow, SHED_FLOOR_ENV, SYSTEM_MEMORY_GUARD_ENV, SystemMemory,
        admission_floors, admission_floors_with, admission_shortfall_bytes,
        admission_shortfall_with, compressor_full, compressor_full_bytes, compressor_full_with,
        compressor_runaway, compressor_runaway_bytes, crash_guard_floors, crash_guard_floors_with,
        effective_admission_available_bytes, effective_admission_available_with,
        guard_enabled_from, memory_thrashing, memory_thrashing_with, parse_bytes, pressure_level,
        pressure_level_from, read_system_memory, read_system_memory_with, reading_floors,
        reading_floors_with, reclaimable_credit_with, reclaimable_inactive_credit_bytes,
        starved_bytes_from, starved_free_bytes, system_memory_floors, system_memory_floors_with,
        system_memory_guard_enabled, system_pressure_level, system_pressure_level_with,
        thrashing_base, thrashing_base_with,
    };

    fn env() -> Env<'static> {
        Env::pairs(&[])
    }

    fn ambient_overrides_absent() -> bool {
        [
            SYSTEM_MEMORY_GUARD_ENV,
            REHEARSAL_ENV,
            ABORT_FLOOR_ENV,
            SHED_FLOOR_ENV,
            INACTIVE_CREDIT_ENV,
        ]
        .iter()
        .all(|name| std::env::var_os(name).is_none())
    }

    /// A reading with the probe's normal datapoint shape for a machine.
    fn mem(total: u64, wired: u64) -> SystemMemory {
        SystemMemory {
            available_bytes: 10 * GIB,
            total_bytes: total,
            level_percent: 90,
            free_bytes: Some(GIB),
            file_backed_bytes: Some(0),
            wired_bytes: Some(wired),
            compressor_bytes: Some(0),
            swap_used_bytes: Some(0),
            monotonic_s: 0.0,
            ..SystemMemory::default()
        }
    }

    fn timed(monotonic_s: f64) -> SystemMemory {
        SystemMemory {
            monotonic_s,
            ..SystemMemory::default()
        }
    }

    /// The Python oracle's full 128 GiB credit and `to_dict` fixture:
    /// `inactive=30 GiB`, `file_backed=20 GiB`, `purgeable=1 GiB`,
    /// `compressor=2 GiB`, `free=8 GiB`, `available=40 GiB`, wired 80 GiB.
    fn credit_fixture() -> SystemMemory {
        SystemMemory {
            available_bytes: 40 * GIB,
            total_bytes: 128 * GIB,
            level_percent: 90,
            free_bytes: Some(8 * GIB),
            file_backed_bytes: Some(20 * GIB),
            wired_bytes: Some(80 * GIB),
            compressor_bytes: Some(2 * GIB),
            swap_used_bytes: Some(0),
            monotonic_s: 1.0,
            inactive_bytes: Some(30 * GIB),
            purgeable_bytes: Some(GIB),
            speculative_bytes: Some(0),
            internal_bytes: Some(0),
        }
    }

    /// The Python oracle's 128 GiB / 83 GiB-wired admission fixture.
    fn r83() -> SystemMemory {
        SystemMemory {
            available_bytes: 8 * GIB,
            total_bytes: 128 * GIB,
            level_percent: 90,
            free_bytes: Some(8 * GIB),
            file_backed_bytes: Some(10 * GIB),
            wired_bytes: Some(83 * GIB),
            compressor_bytes: Some(2 * GIB),
            swap_used_bytes: Some(0),
            monotonic_s: 1.0,
            inactive_bytes: Some(40 * GIB),
            purgeable_bytes: Some(GIB),
            speculative_bytes: Some(0),
            internal_bytes: Some(0),
        }
    }

    fn rehearsal_reading() -> SystemMemory {
        SystemMemory {
            available_bytes: 12 * GIB,
            total_bytes: 16 * GIB,
            level_percent: 78,
            free_bytes: Some(8 * GIB),
            file_backed_bytes: Some(4 * GIB),
            wired_bytes: Some(4 * GIB),
            compressor_bytes: Some(GIB),
            swap_used_bytes: Some(123),
            monotonic_s: 42.0,
            inactive_bytes: Some(5 * GIB),
            purgeable_bytes: Some(GIB),
            speculative_bytes: Some(2 * GIB),
            internal_bytes: Some(3 * GIB),
        }
    }

    fn comp_reading(total: u64, compressor: Option<u64>) -> SystemMemory {
        SystemMemory {
            total_bytes: total,
            compressor_bytes: compressor,
            ..SystemMemory::default()
        }
    }

    type FloorEnvCase<'a> = (&'a [(&'a str, &'a str)], (u64, u64), (u64, u64));

    fn episode_reading(compressor: u64, monotonic_s: f64) -> SystemMemory {
        SystemMemory {
            compressor_bytes: Some(compressor),
            monotonic_s,
            ..mem(128 * GIB, 0)
        }
    }

    fn pressure_reading(total: u64, wired: u64, available_bytes: u64) -> SystemMemory {
        SystemMemory {
            available_bytes,
            free_bytes: Some(8 * GIB),
            ..mem(total, wired)
        }
    }

    fn thrash_case(monotonic_s: f64, compressor: u64, swap: u64) -> SystemMemory {
        SystemMemory {
            compressor_bytes: Some(compressor),
            swap_used_bytes: Some(swap),
            monotonic_s,
            ..mem(128 * GIB, 0)
        }
    }

    fn assert_thrash(current: &SystemMemory, base: &SystemMemory, want: bool, label: &str) {
        let env = env();
        let previous = std::slice::from_ref(base);
        assert_eq!(
            thrashing_base_with(Some(current), previous, &env).is_some(),
            want,
            "thrashing_base: {label}"
        );
        assert_eq!(
            memory_thrashing_with(Some(current), previous, &env),
            want,
            "memory_thrashing: {label}"
        );
    }

    #[test]
    fn parse_bytes_matches_python() {
        for (raw, want) in [
            ("", None),
            ("  ", None),
            ("512M", Some(536_870_912)),
            ("1GiB", Some(1_073_741_824)),
            ("1.5G", Some(1_610_612_736)),
            ("2.5GB", Some(2_684_354_560)),
            ("1g", Some(1_073_741_824)),
            ("1024", Some(1024)),
            ("1.5 GB", Some(1_610_612_736)),
            ("-1G", Some(-1_073_741_824)),
            ("0", Some(0)),
            ("abc", None),
            ("1_000", Some(1000)),
            ("1e3", Some(1000)),
            ("inf", None),
            ("nan", None),
            ("1KIB", Some(1024)),
            ("1KB", Some(1024)),
            ("1K", Some(1024)),
            ("1.25GK", None),
            ("10MiB", Some(10_485_760)),
            ("0.5M", Some(524_288)),
            (" 1.5G ", Some(1_610_612_736)),
            ("1.g", Some(1_073_741_824)),
            (" .5G", Some(536_870_912)),
            ("1_000G", Some(1_073_741_824_000)),
            ("1__0G", None),
            ("0x10", None),
            ("1.5e1M", Some(15_728_640)),
            ("-1.9", Some(-1)),
            ("1.9", Some(1)),
            ("-0.5K", Some(-512)),
        ] {
            assert_eq!(parse_bytes(raw), want, "{raw:?}");
        }
    }

    #[test]
    fn guard_switch_matches_python() {
        for (raw, want) in [
            (None, true),
            (Some(""), true),
            (Some("1"), true),
            (Some("on"), true),
            (Some(" yes "), true),
            (Some("0"), false),
            (Some("off"), false),
            (Some(" OFF "), false),
            (Some("False"), false),
            (Some("NO"), false),
            (Some("2"), true),
            (Some("offf"), true),
        ] {
            assert_eq!(guard_enabled_from(raw), want, "{raw:?}");
        }
        if ambient_overrides_absent() {
            assert!(system_memory_guard_enabled());
        }
    }

    #[test]
    fn floors_match_python_across_ram_tiers() {
        let env = env();
        for (gib, shed, abort) in [
            (0_u64, 1_073_741_824_u64, 536_870_912_u64),
            (8, 1_073_741_824, 536_870_912),
            (16, 1_073_741_824, 536_870_912),
            (24, 1_140_850_688, 570_425_344),
            (32, 1_342_177_280, 671_088_640),
            (40, 1_677_721_600, 838_860_800),
            (47, 2_434_111_896, 1_217_055_948),
            (48, 2_576_980_376, 1_288_490_188),
            (64, 3_435_973_836, 1_717_986_918),
            (128, 6_871_947_672, 3_435_973_836),
            (192, 10_307_921_510, 5_153_960_755),
        ] {
            let total = gib * GIB;
            assert_eq!(
                system_memory_floors_with(total, None, &env),
                (shed, abort),
                "{gib} GiB"
            );
            assert_eq!(
                system_memory_floors_with(total, Some(0), &env),
                (shed, abort),
                "{gib} GiB wired 0"
            );
            assert!(shed >= abort);
        }
        // One byte above 16 GiB is still on the small-Mac ease-in curve.
        assert_eq!(
            system_memory_floors_with(16 * GIB + 1, None, &env),
            (1_073_741_824, 536_870_912)
        );
    }

    #[test]
    fn floors_are_wired_sensitive_and_count_request_growth() {
        let env = env();
        for (gib, wired_gib, shed, abort) in [
            (8_u64, 4_u64, 1_207_959_552_u64, 603_979_776_u64),
            (8, 16, 2_147_483_648, 805_306_368),
            (16, 16, 2_147_483_648, 805_306_368),
            (24, 4, 1_266_679_808, 633_339_904),
            (32, 4, 1_442_840_576, 721_420_288),
            (24, 83, 11_140_071_424, 2_156_920_832),
            (32, 83, 11_140_071_424, 2_839_543_808),
            (47, 4, 2_442_369_432, 1_221_184_716),
            (48, 83, 11_140_071_424, 5_570_035_712),
            (128, 83, 11_140_071_424, 5_570_035_712),
        ] {
            let total = gib * GIB;
            let wired = wired_gib * GIB;
            assert_eq!(
                system_memory_floors_with(total, Some(wired), &env),
                (shed, abort),
                "{gib} GiB / {wired_gib} GiB wired"
            );
        }
        // Growth is counted as wired even when the reading has wired `None`.
        let reading = SystemMemory {
            total_bytes: 20 * GIB,
            wired_bytes: None,
            ..SystemMemory::default()
        };
        assert_eq!(
            reading_floors_with(&reading, &env),
            (1_090_519_040, 545_259_520)
        );
        assert_eq!(
            admission_floors_with(&reading, 0, &env),
            (1_090_519_040, 545_259_520)
        );
        assert_eq!(
            admission_floors_with(&reading, 4 * GIB, &env),
            (1_222_639_616, 611_319_808)
        );
        // 128 GiB / 83 GiB wired, growth charged to the floors.
        let r83 = r83();
        for (growth, want) in [
            (0_u64, (11_140_071_424_u64, 5_570_035_712_u64)),
            (GIB, (11_274_289_152, 5_637_144_576)),
            (4 * GIB, (11_676_942_336, 5_838_471_168)),
            (16 * GIB, (13_287_555_072, 6_643_777_536)),
            (20 * GIB, (13_824_425_984, 6_912_212_992)),
        ] {
            assert_eq!(
                admission_floors_with(&r83, growth, &env),
                want,
                "growth {growth}"
            );
        }
    }

    #[test]
    fn crash_guard_floors_keep_the_full_ceiling() {
        let env = env();
        for (gib, shed, abort) in [
            (0_u64, 2_147_483_648_u64, 1_073_741_824_u64),
            (8, 2_147_483_648, 1_073_741_824),
            (16, 2_147_483_648, 1_073_741_824),
            (24, 2_147_483_648, 1_073_741_824),
            (32, 2_147_483_648, 1_073_741_824),
            (40, 2_147_483_648, 1_073_741_824),
            (47, 2_523_293_286, 1_261_646_643),
            (48, 2_576_980_376, 1_288_490_188),
            (64, 3_435_973_836, 1_717_986_918),
            (128, 6_871_947_672, 3_435_973_836),
            (192, 10_307_921_510, 5_153_960_755),
        ] {
            assert_eq!(
                crash_guard_floors_with(gib * GIB, None, &env),
                (shed, abort),
                "{gib} GiB"
            );
        }
        for (gib, wired_gib, shed, abort) in [
            (8_u64, 4_u64, 2_147_483_648_u64, 1_073_741_824_u64),
            (8, 16, 2_147_483_648, 1_073_741_824),
            (24, 83, 11_140_071_424, 5_570_035_712),
            (47, 4, 2_523_293_286, 1_261_646_643),
            (128, 83, 11_140_071_424, 5_570_035_712),
        ] {
            let total = gib * GIB;
            let wired = wired_gib * GIB;
            let guard = crash_guard_floors_with(total, Some(wired), &env);
            assert_eq!(guard, (shed, abort), "{gib} GiB / {wired_gib} GiB wired");
            let admission = system_memory_floors_with(total, Some(wired), &env);
            assert!(guard.0 >= admission.0 && guard.1 >= admission.1);
        }
    }

    #[test]
    fn floor_env_overrides_match_python() {
        let total = 128 * GIB;
        let cases: [FloorEnvCase<'_>; 7] = [
            (
                &[(ABORT_FLOOR_ENV, "2GiB")],
                (4_294_967_296, 2_147_483_648),
                (6_871_947_672, 3_435_973_836),
            ),
            (
                &[(ABORT_FLOOR_ENV, "10GiB")],
                (21_474_836_480, 10_737_418_240),
                (21_474_836_480, 10_737_418_240),
            ),
            (
                &[(ABORT_FLOOR_ENV, "2GiB"), (SHED_FLOOR_ENV, "1GiB")],
                (2_147_483_648, 2_147_483_648),
                (6_871_947_672, 3_435_973_836),
            ),
            (
                &[(SHED_FLOOR_ENV, "10GiB")],
                (10_737_418_240, 3_435_973_836),
                (10_737_418_240, 3_435_973_836),
            ),
            (
                &[(ABORT_FLOOR_ENV, "0"), (SHED_FLOOR_ENV, "abc")],
                (6_871_947_672, 3_435_973_836),
                (6_871_947_672, 3_435_973_836),
            ),
            (
                &[(ABORT_FLOOR_ENV, "2.5G")],
                (5_368_709_120, 2_684_354_560),
                (6_871_947_672, 3_435_973_836),
            ),
            (
                &[(ABORT_FLOOR_ENV, "-1G")],
                (6_871_947_672, 3_435_973_836),
                (6_871_947_672, 3_435_973_836),
            ),
        ];
        for (pairs, want_floors, want_crash) in cases {
            let env = Env::pairs(pairs);
            assert_eq!(
                system_memory_floors_with(total, None, &env),
                want_floors,
                "{pairs:?}"
            );
            assert_eq!(
                crash_guard_floors_with(total, None, &env),
                want_crash,
                "{pairs:?}"
            );
        }
    }

    #[test]
    fn public_wrappers_follow_the_default_environment() {
        if !ambient_overrides_absent() {
            return;
        }
        let r83 = r83();
        assert_eq!(
            system_memory_floors(128 * GIB, None),
            (6_871_947_672, 3_435_973_836)
        );
        assert_eq!(
            crash_guard_floors(128 * GIB, Some(83 * GIB)),
            (11_140_071_424, 5_570_035_712)
        );
        assert_eq!(reading_floors(&r83), (11_140_071_424, 5_570_035_712));
        assert_eq!(
            admission_floors(&r83, 16 * GIB),
            (13_287_555_072, 6_643_777_536)
        );
        assert_eq!(reclaimable_inactive_credit_bytes(Some(&r83)), 4 * GIB);
        assert_eq!(effective_admission_available_bytes(Some(&r83)), 12 * GIB);
        assert_eq!(admission_shortfall_bytes(Some(&r83), 0, Floor::Shed), 0);
        assert_eq!(
            admission_shortfall_bytes(Some(&r83), 16 * GIB, Floor::Abort),
            10_938_744_832
        );
        assert_eq!(system_pressure_level(Some(&r83), &[]), 2);
        assert_eq!(system_pressure_level(None, &[]), 1);

        let base = mem(128 * GIB, 0);
        let swap_cur = SystemMemory {
            swap_used_bytes: Some(GIB),
            monotonic_s: 2.0,
            ..mem(128 * GIB, 0)
        };
        assert_eq!(
            thrashing_base(Some(&swap_cur), std::slice::from_ref(&base)),
            Some(base)
        );
        assert!(memory_thrashing(Some(&swap_cur), &[mem(128 * GIB, 0)]));
        let full_cur = SystemMemory {
            compressor_bytes: Some(33 * GIB),
            monotonic_s: 10.0,
            ..mem(128 * GIB, 0)
        };
        let full_base = SystemMemory {
            compressor_bytes: Some(31 * GIB),
            ..mem(128 * GIB, 0)
        };
        assert!(compressor_full(
            Some(&full_cur),
            std::slice::from_ref(&full_base)
        ));
    }

    #[test]
    fn thrash_swap_and_supply_rules_match_python() {
        let base = mem(128 * GIB, 0);
        // Swap growth is always counted: at least 256 MiB at 64 MiB/s.
        assert_thrash(&thrash_case(2.0, 0, GIB), &base, true, "swap fast");
        assert_thrash(
            &thrash_case(4.0, 0, 256 * MIB),
            &base,
            true,
            "swap exact minimum rate",
        );
        assert_thrash(
            &thrash_case(4.000_001, 0, 256 * MIB),
            &base,
            false,
            "swap just under rate",
        );
        assert_thrash(
            &thrash_case(0.5, 0, 255 * MIB),
            &base,
            false,
            "swap growth under 256 MiB",
        );
        // Compressor growth counts only under the crash shed ceiling or when
        // free pages are starved.
        assert_thrash(
            &thrash_case(2.0, 2 * GIB, 0),
            &base,
            false,
            "compressor with healthy file cache",
        );
        let under_shed = SystemMemory {
            available_bytes: 4 * GIB,
            ..thrash_case(2.0, 2 * GIB, 0)
        };
        assert_thrash(&under_shed, &base, true, "compressor under shed ceiling");
        let low_free = starved_free_bytes() / 2;
        let starved = SystemMemory {
            free_bytes: Some(low_free),
            ..thrash_case(2.0, 512 * MIB, 0)
        };
        assert_thrash(&starved, &base, true, "compressor under kernel free target");
        let starved_under_rate = SystemMemory {
            free_bytes: Some(low_free),
            ..thrash_case(2.000_001, 512 * MIB, 0)
        };
        assert_thrash(
            &starved_under_rate,
            &base,
            false,
            "compressor starved under rate",
        );
        let under_shed_small = SystemMemory {
            available_bytes: 4 * GIB,
            ..thrash_case(0.5, 255 * MIB, 0)
        };
        assert_thrash(
            &under_shed_small,
            &base,
            false,
            "compressor growth under 256 MiB",
        );
        let under_shed_slow = SystemMemory {
            available_bytes: 4 * GIB,
            ..thrash_case(3.0, 512 * MIB, 0)
        };
        assert_thrash(&under_shed_slow, &base, false, "compressor under rate");
        // Free pages at or above the crash-guard abort ceiling never thrash.
        let free_at_abort = SystemMemory {
            free_bytes: Some(3_435_973_836),
            ..thrash_case(2.0, 0, GIB)
        };
        assert_thrash(&free_at_abort, &base, false, "free at crash abort");
        let free_below_abort = SystemMemory {
            free_bytes: Some(3_435_973_835),
            ..thrash_case(2.0, 0, GIB)
        };
        assert_thrash(&free_below_abort, &base, true, "free below crash abort");
        // Missing counters read as not thrashing where they are needed.
        let free_none = SystemMemory {
            free_bytes: None,
            ..thrash_case(2.0, 0, GIB)
        };
        assert_thrash(&free_none, &base, false, "free missing");
        let swap_none_comp_fast = SystemMemory {
            swap_used_bytes: None,
            available_bytes: 4 * GIB,
            ..thrash_case(2.0, 2 * GIB, 0)
        };
        assert_thrash(
            &swap_none_comp_fast,
            &base,
            true,
            "swap missing, compressor fast",
        );
        let both_none = SystemMemory {
            swap_used_bytes: None,
            compressor_bytes: None,
            ..thrash_case(2.0, 0, 0)
        };
        assert_thrash(&both_none, &base, false, "both counters missing");
    }

    #[test]
    fn thrash_starved_swap_and_boundaries_match_python() {
        let base = mem(128 * GIB, 0);
        let starved_free = starved_free_bytes();
        let low_free = starved_free / 2;
        // Starved swap counts at any rate once it grows 64 MiB.
        let slow_starved = SystemMemory {
            free_bytes: Some(low_free),
            ..thrash_case(100.0, 0, 64 * MIB)
        };
        assert_thrash(&slow_starved, &base, true, "starved swap slow");
        let slow_starved_under = SystemMemory {
            free_bytes: Some(low_free),
            ..thrash_case(100.0, 0, 64 * MIB - 1)
        };
        assert_thrash(
            &slow_starved_under,
            &base,
            false,
            "starved swap one byte under",
        );
        let starved_equal_time = SystemMemory {
            free_bytes: Some(low_free),
            ..thrash_case(0.0, 0, 64 * MIB)
        };
        assert_thrash(
            &starved_equal_time,
            &base,
            false,
            "starved swap zero elapsed",
        );
        // Available exactly at the crash shed ceiling does not count
        // compressor growth; one byte under does.
        let at_shed = SystemMemory {
            available_bytes: 6_871_947_672,
            ..thrash_case(2.0, 2 * GIB, 0)
        };
        assert_thrash(&at_shed, &base, false, "available at crash shed");
        let below_shed = SystemMemory {
            available_bytes: 6_871_947_671,
            ..thrash_case(2.0, 2 * GIB, 0)
        };
        assert_thrash(
            &below_shed,
            &base,
            true,
            "available one byte under crash shed",
        );
        let free_at_target = SystemMemory {
            free_bytes: Some(starved_free),
            ..thrash_case(2.0, 2 * GIB, 0)
        };
        assert_thrash(&free_at_target, &base, false, "free at kernel target");
        let free_under_target = SystemMemory {
            free_bytes: Some(starved_free - 1),
            ..thrash_case(2.0, 2 * GIB, 0)
        };
        assert_thrash(
            &free_under_target,
            &base,
            true,
            "free one byte under kernel target",
        );
        // Elapsed must be positive, and a newer base than the reading is
        // ignored.
        assert_thrash(&thrash_case(0.0, 0, GIB), &base, false, "zero elapsed swap");
        let newer_base = SystemMemory {
            monotonic_s: 10.0,
            ..base.clone()
        };
        assert_thrash(
            &thrash_case(2.0, 0, GIB),
            &newer_base,
            false,
            "base newer than reading",
        );
    }

    #[test]
    fn thrashing_returns_the_first_qualifying_base() {
        let env = env();
        let oldest = mem(128 * GIB, 0);
        let newer = SystemMemory {
            monotonic_s: 2.0,
            ..mem(128 * GIB, 0)
        };
        // 300 MiB since each base: 100 MiB/s from the oldest, 300 MiB/s from
        // the newer one; both qualify, so order decides.
        let current = SystemMemory {
            swap_used_bytes: Some(300 * MIB),
            monotonic_s: 3.0,
            ..mem(128 * GIB, 0)
        };
        let got = thrashing_base_with(Some(&current), &[newer.clone(), oldest.clone()], &env);
        assert_eq!(got, Some(newer.clone()));
        assert!(memory_thrashing_with(Some(&current), &[oldest], &env));
        assert_eq!(thrashing_base_with(Some(&current), &[], &env), None);
        assert_eq!(
            thrashing_base_with(None, std::slice::from_ref(&newer), &env),
            None
        );
        let free_none = SystemMemory {
            free_bytes: None,
            ..thrash_case(2.0, 0, GIB)
        };
        assert_eq!(
            thrashing_base_with(Some(&free_none), std::slice::from_ref(&newer), &env),
            None
        );
        // A slice holding the reading itself skips it (Python's
        // `base is reading`).
        let current = thrash_case(2.0, 0, GIB);
        assert_eq!(
            thrashing_base_with(Some(&current), std::slice::from_ref(&current), &env),
            None
        );
        // A base missing both counters cannot contribute growth for either.
        let base_missing = SystemMemory {
            compressor_bytes: None,
            swap_used_bytes: None,
            ..mem(128 * GIB, 0)
        };
        assert_eq!(
            thrashing_base_with(Some(&current), &[base_missing], &env),
            None
        );
    }

    #[test]
    fn reading_window_captures_stepwise_growth() {
        let env = env();
        let mut window = ReadingWindow::new(10.0);
        for (step, time) in (1..=5_u64).zip([0.0, 0.2, 0.4, 0.6, 0.8]) {
            let reading = SystemMemory {
                swap_used_bytes: Some(step * 80 * MIB),
                compressor_bytes: Some(step * 80 * MIB),
                available_bytes: 4 * GIB,
                monotonic_s: time,
                ..mem(128 * GIB, 0)
            };
            window.add(Some(&reading));
        }
        let current = SystemMemory {
            swap_used_bytes: Some(400 * MIB),
            compressor_bytes: Some(400 * MIB),
            available_bytes: 4 * GIB,
            monotonic_s: 1.0,
            ..mem(128 * GIB, 0)
        };
        let previous = window.readings();
        assert_eq!(previous.len(), 5);
        // Only the newest previous reading is 80 MiB back, under the 256 MiB
        // minimum; the oldest is 400 MiB back in one second and qualifies.
        assert_eq!(
            thrashing_base_with(Some(&current), &previous[4..], &env),
            None
        );
        assert_eq!(
            thrashing_base_with(Some(&current), &previous, &env),
            Some(previous[0].clone())
        );

        // Compressor-only growth is seen through the same window.
        let mut compressor_window = ReadingWindow::new(10.0);
        for (step, time) in (1..=5_u64).zip([0.0, 0.2, 0.4, 0.6, 0.8]) {
            let reading = SystemMemory {
                swap_used_bytes: None,
                compressor_bytes: Some(step * 80 * MIB),
                available_bytes: 4 * GIB,
                monotonic_s: time,
                ..mem(128 * GIB, 0)
            };
            compressor_window.add(Some(&reading));
        }
        let current_comp = SystemMemory {
            swap_used_bytes: None,
            compressor_bytes: Some(400 * MIB),
            available_bytes: 4 * GIB,
            monotonic_s: 1.0,
            ..mem(128 * GIB, 0)
        };
        let previous_comp = compressor_window.readings();
        assert_eq!(
            thrashing_base_with(Some(&current_comp), &previous_comp[4..], &env),
            None
        );
        assert_eq!(
            thrashing_base_with(Some(&current_comp), &previous_comp, &env),
            Some(previous_comp[0].clone())
        );
    }

    #[test]
    fn compressor_runaway_thresholds_and_growth() {
        for (gib, want) in [
            (0_u64, 4_294_967_296_u64),
            (8, 4_294_967_296),
            (16, 4_294_967_296),
            (24, 4_294_967_296),
            (32, 4_294_967_296),
            (33, 4_429_185_024),
            (48, 6_442_450_944),
            (64, 8_589_934_592),
            (96, 12_884_901_888),
            (128, 17_179_869_184),
        ] {
            assert_eq!(compressor_runaway_bytes(gib * GIB), want, "{gib} GiB");
        }
        let total = 128 * GIB;
        let baseline = comp_reading(total, Some(4 * GIB));
        assert!(compressor_runaway(
            Some(&comp_reading(total, Some(20 * GIB))),
            Some(&baseline)
        ));
        assert!(!compressor_runaway(
            Some(&comp_reading(total, Some(20 * GIB - 1))),
            Some(&baseline)
        ));
        assert!(!compressor_runaway(
            Some(&comp_reading(total, Some(2 * GIB))),
            Some(&baseline)
        ));
        assert!(!compressor_runaway(Some(&baseline), Some(&baseline)));
        assert!(!compressor_runaway(
            Some(&baseline.clone()),
            Some(&baseline)
        ));
        assert!(!compressor_runaway(None, Some(&baseline)));
        assert!(!compressor_runaway(
            Some(&comp_reading(total, Some(20 * GIB))),
            None
        ));
        assert!(!compressor_runaway(
            Some(&comp_reading(total, None)),
            Some(&baseline)
        ));
        assert!(!compressor_runaway(
            Some(&comp_reading(total, Some(20 * GIB))),
            Some(&comp_reading(total, None))
        ));
        // The line is sized from the current reading's RAM, not the baseline's.
        let small_baseline = comp_reading(48 * GIB, Some(4 * GIB));
        assert!(!compressor_runaway(
            Some(&comp_reading(total, Some(10 * GIB))),
            Some(&small_baseline)
        ));
        let large_baseline = comp_reading(total, Some(4 * GIB));
        assert!(compressor_runaway(
            Some(&comp_reading(48 * GIB, Some(10 * GIB))),
            Some(&large_baseline)
        ));
        // No other field is needed: free pages may be missing.
        let bare = SystemMemory {
            total_bytes: 48 * GIB,
            compressor_bytes: Some(10 * GIB),
            ..SystemMemory::default()
        };
        assert!(compressor_runaway(
            Some(&bare),
            Some(&comp_reading(48 * GIB, Some(4 * GIB)))
        ));
    }

    #[test]
    fn compressor_full_follows_python_rules() {
        let env = env();
        let no_previous: &[SystemMemory] = &[];
        let base_zero = SystemMemory {
            compressor_bytes: Some(0),
            ..mem(128 * GIB, 0)
        };
        let full_reading = SystemMemory {
            compressor_bytes: Some(33 * GIB),
            monotonic_s: 10.0,
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(
            Some(&full_reading),
            no_previous,
            &env
        ));
        let low_free = starved_free_bytes() / 2;
        let starved = SystemMemory {
            free_bytes: Some(low_free),
            compressor_bytes: Some(33 * GIB),
            ..mem(128 * GIB, 0)
        };
        assert!(compressor_full_with(Some(&starved), no_previous, &env));
        let starved_low = SystemMemory {
            free_bytes: Some(low_free),
            compressor_bytes: Some(32 * GIB - 1),
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(Some(&starved_low), no_previous, &env));
        // Free pages at the crash abort ceiling are not refused, even with
        // the compressor past its line and growing.
        let free_at_abort = SystemMemory {
            free_bytes: Some(3_435_973_836),
            compressor_bytes: Some(100 * GIB),
            monotonic_s: 10.0,
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(
            Some(&free_at_abort),
            std::slice::from_ref(&base_zero),
            &env
        ));
        let free_below_abort = SystemMemory {
            free_bytes: Some(3_435_973_835),
            compressor_bytes: Some(32 * GIB),
            monotonic_s: 10.0,
            ..mem(128 * GIB, 0)
        };
        let base_31 = SystemMemory {
            compressor_bytes: Some(31 * GIB),
            ..mem(128 * GIB, 0)
        };
        assert!(compressor_full_with(
            Some(&free_below_abort),
            std::slice::from_ref(&base_31),
            &env
        ));
        let base_255 = SystemMemory {
            compressor_bytes: Some(32 * GIB - 255 * MIB),
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(
            Some(&free_below_abort),
            std::slice::from_ref(&base_255),
            &env
        ));
    }

    #[test]
    fn compressor_full_counts_swap_growth_and_handles_missing_counters() {
        let env = env();
        let no_previous: &[SystemMemory] = &[];
        let free_below_abort = SystemMemory {
            free_bytes: Some(3_435_973_835),
            compressor_bytes: Some(32 * GIB),
            monotonic_s: 10.0,
            ..mem(128 * GIB, 0)
        };
        let swap_reading = SystemMemory {
            swap_used_bytes: Some(64 * MIB),
            ..free_below_abort.clone()
        };
        let swap_base = SystemMemory {
            swap_used_bytes: Some(0),
            compressor_bytes: Some(32 * GIB),
            ..mem(128 * GIB, 0)
        };
        assert!(compressor_full_with(
            Some(&swap_reading),
            std::slice::from_ref(&swap_base),
            &env
        ));
        let swap_under = SystemMemory {
            swap_used_bytes: Some(64 * MIB - 1),
            ..swap_reading.clone()
        };
        assert!(!compressor_full_with(
            Some(&swap_under),
            std::slice::from_ref(&swap_base),
            &env
        ));
        let same_time = SystemMemory {
            swap_used_bytes: Some(0),
            compressor_bytes: Some(31 * GIB),
            monotonic_s: 10.0,
            ..mem(128 * GIB, 0)
        };
        let time_equal = SystemMemory {
            monotonic_s: 10.0,
            ..swap_reading.clone()
        };
        assert!(!compressor_full_with(
            Some(&time_equal),
            std::slice::from_ref(&same_time),
            &env
        ));
        let base_missing = SystemMemory {
            compressor_bytes: None,
            swap_used_bytes: None,
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(
            Some(&swap_reading),
            std::slice::from_ref(&base_missing),
            &env
        ));
        let base_comp_missing = SystemMemory {
            compressor_bytes: None,
            swap_used_bytes: Some(0),
            ..mem(128 * GIB, 0)
        };
        assert!(compressor_full_with(
            Some(&swap_reading),
            std::slice::from_ref(&base_comp_missing),
            &env
        ));
        let free_missing = SystemMemory {
            free_bytes: None,
            compressor_bytes: Some(33 * GIB),
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(
            Some(&free_missing),
            no_previous,
            &env
        ));
        let compressor_missing = SystemMemory {
            compressor_bytes: None,
            ..mem(128 * GIB, 0)
        };
        assert!(!compressor_full_with(
            Some(&compressor_missing),
            no_previous,
            &env
        ));
        assert!(!compressor_full_with(None, no_previous, &env));
    }

    #[test]
    fn compressor_full_uses_crash_guard_floors() {
        let env = env();
        // 8 GiB Mac with 4 GiB wired: the admission abort floor is 576 MiB
        // but the crash detectors keep the 1 GiB ceiling.
        let mac_prev = SystemMemory {
            total_bytes: 8 * GIB,
            wired_bytes: Some(4 * GIB),
            free_bytes: Some(GIB),
            compressor_bytes: Some(7 * GIB),
            ..SystemMemory::default()
        };
        let mac_at = SystemMemory {
            total_bytes: 8 * GIB,
            wired_bytes: Some(4 * GIB),
            free_bytes: Some(GIB),
            compressor_bytes: Some(8 * GIB),
            monotonic_s: 1.0,
            ..SystemMemory::default()
        };
        let mac_under = SystemMemory {
            free_bytes: Some(GIB - 1),
            ..mac_at.clone()
        };
        assert!(!compressor_full_with(
            Some(&mac_at),
            std::slice::from_ref(&mac_prev),
            &env
        ));
        assert!(compressor_full_with(
            Some(&mac_under),
            std::slice::from_ref(&mac_prev),
            &env
        ));
        // 128 GiB with 83 GiB wired raises the crash ceiling to 5.1875 GiB.
        let wired_prev = SystemMemory {
            total_bytes: 128 * GIB,
            wired_bytes: Some(83 * GIB),
            free_bytes: Some(5 * GIB),
            compressor_bytes: Some(31 * GIB),
            ..SystemMemory::default()
        };
        let wired_cur = SystemMemory {
            total_bytes: 128 * GIB,
            wired_bytes: Some(83 * GIB),
            free_bytes: Some(5 * GIB),
            compressor_bytes: Some(32 * GIB),
            monotonic_s: 1.0,
            ..SystemMemory::default()
        };
        assert!(compressor_full_with(
            Some(&wired_cur),
            std::slice::from_ref(&wired_prev),
            &env
        ));
    }

    #[test]
    fn compressor_full_bytes_match_python() {
        for (gib, want) in [
            (0_u64, 8_589_934_592_u64),
            (8, 8_589_934_592),
            (16, 8_589_934_592),
            (24, 8_589_934_592),
            (32, 8_589_934_592),
            (33, 8_858_370_048),
            (48, 12_884_901_888),
            (64, 17_179_869_184),
            (96, 25_769_803_776),
            (128, 34_359_738_368),
        ] {
            assert_eq!(compressor_full_bytes(gib * GIB), want, "{gib} GiB");
        }
    }

    #[test]
    fn compressor_episode_note_tracks_lowest_within_quiet_window() {
        let episode = CompressorEpisode::new(300.0);
        assert_eq!(episode.quiet_s.to_bits(), 300.0_f64.to_bits());
        assert_eq!(episode.note(None), None);
        let no_counter = SystemMemory {
            compressor_bytes: None,
            ..episode_reading(0, 0.0)
        };
        assert_eq!(episode.note(Some(&no_counter)), None);

        let first = episode_reading(4 * GIB, 0.0);
        assert_eq!(episode.note(Some(&first)), Some(first.clone()));
        // A lower reading inside the run lowers the mark.
        let low = episode_reading(3 * GIB, 1.0);
        assert_eq!(episode.note(Some(&low)), Some(low.clone()));
        // A higher reading inside the run keeps the mark.
        let high = episode_reading(6 * GIB, 2.0);
        assert_eq!(episode.note(Some(&high)), Some(low.clone()));
        // Missing readings return the mark and do not move the run clock.
        assert_eq!(episode.note(None), Some(low.clone()));
        assert_eq!(episode.note(Some(&no_counter)), Some(low.clone()));
        // Quiet is strict: exactly 300 s after the last note keeps the run.
        let at_boundary = episode_reading(7 * GIB, 302.0);
        assert_eq!(episode.note(Some(&at_boundary)), Some(low.clone()));
        // 300.001 s after the last note starts a new run.
        let after_quiet = episode_reading(8 * GIB, 602.001);
        assert_eq!(episode.note(Some(&after_quiet)), Some(after_quiet.clone()));
        // Within the new run a lower reading replaces the mark.
        let lower_again = episode_reading(7 * GIB, 603.0);
        assert_eq!(episode.note(Some(&lower_again)), Some(lower_again.clone()));
        // An out-of-order earlier reading can lower the mark, but the run's
        // clock only moves forward.
        let earlier = episode_reading(5 * GIB, 500.0);
        assert_eq!(episode.note(Some(&earlier)), Some(earlier.clone()));
        // A no-counter reading far in the future neither changes the mark
        // nor moves the clock.
        let late_no_counter = SystemMemory {
            compressor_bytes: None,
            monotonic_s: 5000.0,
            ..episode_reading(0, 0.0)
        };
        assert_eq!(episode.note(Some(&late_no_counter)), Some(earlier.clone()));
        // 300 s after the 603 s clock is still inside the run (not 300 s
        // after the restarted 500 s reading), so the higher reading keeps the
        // earlier mark; a small clock reset would have started a new run.
        let at_clock_boundary = episode_reading(9 * GIB, 903.0);
        assert_eq!(
            episode.note(Some(&at_clock_boundary)),
            Some(earlier.clone())
        );
        // 300.001 s after the 903 s note starts another run.
        let next_run = episode_reading(10 * GIB, 1203.001);
        assert_eq!(episode.note(Some(&next_run)), Some(next_run.clone()));
    }

    #[test]
    fn compressor_episode_restart_rules_match_python() {
        let episode = CompressorEpisode::new(300.0);
        assert_eq!(episode.note(None), None);
        let low = episode_reading(4 * GIB, 0.0);
        episode.restart(Some(&low));
        assert_eq!(episode.note(None), Some(low.clone()));
        let high = episode_reading(8 * GIB, 100.0);
        assert_eq!(episode.note(Some(&high)), Some(low.clone()));
        let clock = episode_reading(5 * GIB, 1000.0);
        assert_eq!(episode.note(Some(&clock)), Some(clock.clone()));
        // Restart adopts a reading unconditionally, even when higher and even
        // from an earlier timestamp than the last note.
        let early = episode_reading(8 * GIB, 100.0);
        episode.restart(Some(&early));
        assert_eq!(episode.note(None), Some(early.clone()));
        // The run clock stayed at 1000 s, so 1100 s is inside the run and the
        // higher reading does not restart it.
        let after = episode_reading(9 * GIB, 1100.0);
        assert_eq!(episode.note(Some(&after)), Some(early.clone()));
        // 300.001 s after the 1100 s note starts a new run.
        let later = episode_reading(10 * GIB, 1400.001);
        assert_eq!(episode.note(Some(&later)), Some(later.clone()));
        // Restart ignores missing readings and missing compressor counters.
        let no_counter = SystemMemory {
            compressor_bytes: None,
            monotonic_s: 5000.0,
            ..episode_reading(0, 0.0)
        };
        episode.restart(None);
        episode.restart(Some(&no_counter));
        assert_eq!(episode.note(None), Some(later.clone()));
    }

    #[test]
    fn compressor_episode_is_thread_safe() {
        let episode = Arc::new(CompressorEpisode::new(300.0));
        let mut handles = Vec::new();
        for thread_index in 0..4_u64 {
            let episode = Arc::clone(&episode);
            handles.push(thread::spawn(move || {
                for step in 1..=50_u64 {
                    let reading = SystemMemory {
                        compressor_bytes: Some((thread_index * 100 + step) * MIB),
                        monotonic_s: 1.0,
                        ..mem(128 * GIB, 0)
                    };
                    let base = episode.note(Some(&reading));
                    assert!(base.is_some_and(|base| {
                        base.compressor_bytes
                            .is_some_and(|compressor| compressor >= MIB)
                    }));
                }
            }));
        }
        for handle in handles {
            handle.join().expect("episode thread");
        }
        // Thread 0's first reading is the lowest 1 MiB reading overall.
        let base = episode.note(None).expect("episode baseline");
        assert_eq!(base.compressor_bytes, Some(MIB));
    }

    #[test]
    fn reading_window_retention_matches_python() {
        let cases: [(&[f64], f64, &[f64]); 7] = [
            (&[0.0, 5.0, 10.0, 20.0], 10.0, &[10.0, 20.0]),
            (&[0.0, 1.0, 2.0, 3.0, 20.0], 10.0, &[3.0, 20.0]),
            (&[0.0, 8.0, 10.0, 14.0, 20.0], 10.0, &[10.0, 14.0, 20.0]),
            (&[0.0, 10.0, 11.0], 10.0, &[0.0, 10.0, 11.0]),
            (&[0.0, 5.0, 10.0], 10.0, &[0.0, 5.0, 10.0]),
            (&[0.0, 5.0, 10.0, 15.0], 10.0, &[5.0, 10.0, 15.0]),
            (&[0.0, 1.0, 2.0], 0.0, &[1.0, 2.0]),
        ];
        for (added, window_s, kept) in cases {
            let mut window = ReadingWindow::new(window_s);
            for &time in added {
                window.add(Some(&timed(time)));
            }
            let expected: Vec<SystemMemory> = kept.iter().copied().map(timed).collect();
            assert_eq!(
                window.readings(),
                expected,
                "window {window_s} of {added:?}"
            );
            assert_eq!(window.window_s.to_bits(), window_s.to_bits());
        }
        let mut window = ReadingWindow::new(10.0);
        window.add(None);
        assert!(window.readings().is_empty());
        window.add(Some(&timed(1.0)));
        let mut copy = window.readings();
        copy.push(timed(2.0));
        assert_eq!(window.readings(), vec![timed(1.0)]);
        let default_window = ReadingWindow::default();
        assert_eq!(default_window.window_s.to_bits(), 10.0_f64.to_bits());
        assert!(default_window.readings().is_empty());
    }

    #[test]
    fn system_pressure_level_classification() {
        let env = env();
        assert_eq!(system_pressure_level_with(None, &[], &env), 1);
        let total = 128 * GIB;
        for (available, want) in [
            (8 * GIB, 1_u8),
            (4 * GIB, 2),
            (3 * GIB, 4),
            (3_435_973_836, 2),
            (6_871_947_672, 1),
            (6_871_947_671, 2),
            (3_435_973_835, 4),
        ] {
            let reading = pressure_reading(total, 0, available);
            assert_eq!(
                system_pressure_level_with(Some(&reading), &[], &env),
                want,
                "available {available}"
            );
        }
        // The death signature and full compressor override healthy supply.
        let thrash_base = SystemMemory {
            available_bytes: 40 * GIB,
            ..mem(total, 0)
        };
        let thrash_cur = SystemMemory {
            available_bytes: 40 * GIB,
            swap_used_bytes: Some(GIB),
            monotonic_s: 2.0,
            ..mem(total, 0)
        };
        assert_eq!(
            system_pressure_level_with(Some(&thrash_cur), std::slice::from_ref(&thrash_base), &env),
            4,
            "death signature"
        );
        let full_base = SystemMemory {
            available_bytes: 40 * GIB,
            compressor_bytes: Some(31 * GIB),
            ..mem(total, 0)
        };
        let full_cur = SystemMemory {
            available_bytes: 40 * GIB,
            compressor_bytes: Some(33 * GIB),
            monotonic_s: 10.0,
            ..mem(total, 0)
        };
        assert_eq!(
            system_pressure_level_with(Some(&full_cur), std::slice::from_ref(&full_base), &env),
            4,
            "compressor full"
        );
        // Wired memory moves the floors: 83 GiB wired on 128 GiB.
        for (available, want) in [(6 * GIB, 2_u8), (5 * GIB, 4), (12 * GIB, 1)] {
            let reading = pressure_reading(total, 83 * GIB, available);
            assert_eq!(
                system_pressure_level_with(Some(&reading), &[], &env),
                want,
                "wired 83 GiB available {available}"
            );
        }
        // 8 GiB Mac with 4 GiB wired: floors are (1.125 GiB, 576 MiB).
        for (available, want) in [(800 * MIB, 2_u8), (500 * MIB, 4), (3 * GIB / 2, 1)] {
            let reading = pressure_reading(8 * GIB, 4 * GIB, available);
            assert_eq!(
                system_pressure_level_with(Some(&reading), &[], &env),
                want,
                "8 GiB available {available}"
            );
        }
        // Credit is never applied here: available 8 GiB is under the shed
        // floor even though effective admission supply is above it.
        let r83 = r83();
        assert_eq!(system_pressure_level_with(Some(&r83), &[], &env), 2);
        assert_eq!(
            effective_admission_available_with(Some(&r83), &env),
            12 * GIB
        );
    }

    #[test]
    fn inactive_credit_environment_ram_and_counter_invariants() {
        let env = env();
        let base = credit_fixture();
        let default_credit = 2_415_919_104_u64;
        assert_eq!(reclaimable_credit_with(Some(&base), &env), default_credit);
        assert_eq!(
            effective_admission_available_with(Some(&base), &env),
            45_365_592_064
        );
        assert_eq!(reclaimable_credit_with(None, &env), 0);
        assert_eq!(effective_admission_available_with(None, &env), 0);

        let allowed_pairs = [(INACTIVE_CREDIT_ENV, " true ")];
        let allowed = Env::pairs(&allowed_pairs);
        assert_eq!(
            reclaimable_credit_with(Some(&base), &allowed),
            default_credit
        );
        for raw in ["0", "off", " OFF ", "False", "NO"] {
            let pairs = [(INACTIVE_CREDIT_ENV, raw)];
            let denied = Env::pairs(&pairs);
            assert_eq!(reclaimable_credit_with(Some(&base), &denied), 0, "{raw:?}");
        }
        // Only Macs at or above 96 GiB are eligible.
        let small = SystemMemory {
            total_bytes: 96 * GIB - 1,
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&small), &env), 0);
        let at_96 = SystemMemory {
            total_bytes: 96 * GIB,
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&at_96), &env), default_credit);
        // Inactive, free and compressor counters must be present and inactive
        // must be positive.
        for missing in [
            SystemMemory {
                inactive_bytes: None,
                ..base.clone()
            },
            SystemMemory {
                free_bytes: None,
                ..base.clone()
            },
            SystemMemory {
                compressor_bytes: None,
                ..base.clone()
            },
            SystemMemory {
                inactive_bytes: Some(0),
                ..base.clone()
            },
        ] {
            assert_eq!(reclaimable_credit_with(Some(&missing), &env), 0);
        }
        // Free pages at or above the kernel target are required.
        let starved = starved_free_bytes();
        let at_target = SystemMemory {
            free_bytes: Some(starved),
            ..base.clone()
        };
        assert_eq!(
            reclaimable_credit_with(Some(&at_target), &env),
            default_credit
        );
        let under_target = SystemMemory {
            free_bytes: Some(starved - 1),
            ..base
        };
        assert_eq!(reclaimable_credit_with(Some(&under_target), &env), 0);
    }

    #[test]
    fn inactive_credit_compressor_swap_and_disjoint_invariants() {
        let env = env();
        let base = credit_fixture();
        let default_credit = 2_415_919_104_u64;
        // Compressor must stay below half of compressor_full_bytes (16 GiB).
        let at_half = SystemMemory {
            compressor_bytes: Some(16 * GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&at_half), &env), 0);
        let under_half = SystemMemory {
            compressor_bytes: Some(15 * GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&under_half), &env), 512 * MIB);
        let under_half_by_one = SystemMemory {
            compressor_bytes: Some(15 * GIB + 1),
            ..base.clone()
        };
        assert_eq!(
            reclaimable_credit_with(Some(&under_half_by_one), &env),
            512 * MIB - 1
        );
        let at_16 = SystemMemory {
            compressor_bytes: Some(16 * GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&at_16), &env), 0);
        // Swap, when present, must be under 8 GiB; absent swap is allowed.
        let heavy_swap = SystemMemory {
            swap_used_bytes: Some(8 * GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&heavy_swap), &env), 0);
        let light_swap = SystemMemory {
            swap_used_bytes: Some(8 * GIB - 1),
            ..base.clone()
        };
        assert_eq!(
            reclaimable_credit_with(Some(&light_swap), &env),
            default_credit
        );
        let no_swap = SystemMemory {
            swap_used_bytes: None,
            ..base.clone()
        };
        assert_eq!(
            reclaimable_credit_with(Some(&no_swap), &env),
            default_credit
        );
        // Only strictly disjoint inactive anonymous pages are eligible.
        let fully_overlapped = SystemMemory {
            inactive_bytes: Some(21 * GIB),
            file_backed_bytes: Some(20 * GIB),
            purgeable_bytes: Some(GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&fully_overlapped), &env), 0);
        let four_disjoint_bytes = SystemMemory {
            inactive_bytes: Some(21 * GIB + 4),
            file_backed_bytes: Some(20 * GIB),
            purgeable_bytes: Some(GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&four_disjoint_bytes), &env), 1);
        let odd_floor_division = SystemMemory {
            inactive_bytes: Some(4 * GIB + 7),
            file_backed_bytes: Some(0),
            purgeable_bytes: Some(0),
            ..base.clone()
        };
        assert_eq!(
            reclaimable_credit_with(Some(&odd_floor_division), &env),
            1_073_741_825
        );
        let no_file_backed = SystemMemory {
            file_backed_bytes: None,
            ..base.clone()
        };
        assert_eq!(
            reclaimable_credit_with(Some(&no_file_backed), &env),
            4 * GIB
        );
        let no_purgeable = SystemMemory {
            purgeable_bytes: None,
            ..base
        };
        assert_eq!(
            reclaimable_credit_with(Some(&no_purgeable), &env),
            2_684_354_560
        );
    }

    #[test]
    fn inactive_credit_caps_and_effective_supply() {
        let env = env();
        let base = credit_fixture();
        let default_credit = 2_415_919_104_u64;
        // 25 percent, capped at 4 GiB and half the remaining compressor
        // headroom.
        let capped_at_max = SystemMemory {
            inactive_bytes: Some(50 * GIB),
            file_backed_bytes: Some(10 * GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&capped_at_max), &env), 4 * GIB);
        let headroom_one = SystemMemory {
            total_bytes: 96 * GIB,
            compressor_bytes: Some(12 * GIB - 2),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&headroom_one), &env), 1);
        let headroom_zero = SystemMemory {
            total_bytes: 96 * GIB,
            compressor_bytes: Some(12 * GIB - 1),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&headroom_zero), &env), 0);
        let at_ceiling = SystemMemory {
            total_bytes: 96 * GIB,
            compressor_bytes: Some(12 * GIB),
            ..base.clone()
        };
        assert_eq!(reclaimable_credit_with(Some(&at_ceiling), &env), 0);
        // Effective admission supply adds the credit and caps at total RAM.
        let no_inactive = SystemMemory {
            inactive_bytes: None,
            ..base.clone()
        };
        assert_eq!(
            effective_admission_available_with(Some(&no_inactive), &env),
            40 * GIB
        );
        let near_full = SystemMemory {
            available_bytes: 127 * GIB,
            ..base
        };
        assert_eq!(
            reclaimable_credit_with(Some(&near_full), &env),
            default_credit
        );
        assert_eq!(
            effective_admission_available_with(Some(&near_full), &env),
            128 * GIB
        );
    }

    #[test]
    fn admission_shortfall_matches_python() {
        let env = env();
        let r83 = r83();
        assert_eq!(
            reading_floors_with(&r83, &env),
            (11_140_071_424, 5_570_035_712)
        );
        assert_eq!(
            effective_admission_available_with(Some(&r83), &env),
            12 * GIB
        );
        for (growth, shed, abort) in [
            (0_u64, 0_u64, 0_u64),
            (GIB, 0, 0),
            (4 * GIB, 3_087_007_744, 0),
            (16 * GIB, 17_582_522_368, 10_938_744_832),
            (20 * GIB, 22_414_360_576, 15_502_147_584),
        ] {
            assert_eq!(
                admission_shortfall_with(Some(&r83), growth, Floor::Shed, &env),
                shed,
                "shed growth {growth}"
            );
            assert_eq!(
                admission_shortfall_with(Some(&r83), growth, Floor::Abort, &env),
                abort,
                "abort growth {growth}"
            );
        }
        // 16 GiB Mac with 4 GiB wired and 1 GiB available.
        let small = SystemMemory {
            available_bytes: GIB,
            total_bytes: 16 * GIB,
            level_percent: 50,
            free_bytes: Some(GIB),
            file_backed_bytes: Some(0),
            wired_bytes: Some(4 * GIB),
            compressor_bytes: Some(0),
            swap_used_bytes: Some(0),
            ..SystemMemory::default()
        };
        assert_eq!(
            admission_floors_with(&small, 0, &env),
            (1_207_959_552, 603_979_776)
        );
        assert_eq!(
            admission_shortfall_with(Some(&small), 0, Floor::Shed, &env),
            134_217_728
        );
        assert_eq!(
            admission_shortfall_with(Some(&small), 0, Floor::Abort, &env),
            0
        );
        assert_eq!(
            admission_floors_with(&small, 4 * GIB, &env),
            (1_342_177_280, 671_088_640)
        );
        assert_eq!(
            admission_shortfall_with(Some(&small), 4 * GIB, Floor::Shed, &env),
            4_563_402_752
        );
        assert_eq!(
            admission_shortfall_with(Some(&small), 4 * GIB, Floor::Abort, &env),
            3_892_314_112
        );
        assert_eq!(
            admission_floors_with(&small, 16 * GIB, &env),
            (2_684_354_560, 872_415_232)
        );
        assert_eq!(
            admission_shortfall_with(Some(&small), 16 * GIB, Floor::Shed, &env),
            18_790_481_920
        );
        assert_eq!(
            admission_shortfall_with(Some(&small), 16 * GIB, Floor::Abort, &env),
            16_978_542_592
        );
        // Unreadable machines never report a shortfall.
        assert_eq!(
            admission_shortfall_with(None, 16 * GIB, Floor::Shed, &env),
            0
        );
        assert_eq!(
            admission_shortfall_with(None, 16 * GIB, Floor::Abort, &env),
            0
        );
        // A request that fits has zero shortfall at both floors.
        let roomy = SystemMemory {
            available_bytes: 100 * GIB,
            total_bytes: 128 * GIB,
            ..r83
        };
        assert_eq!(
            admission_shortfall_with(Some(&roomy), 4 * GIB, Floor::Shed, &env),
            0
        );
        assert_eq!(
            admission_shortfall_with(Some(&roomy), 4 * GIB, Floor::Abort, &env),
            0
        );
    }

    #[test]
    fn system_memory_to_json_matches_python_shape() {
        let env = env();
        let full = credit_fixture();
        assert_eq!(
            serde_json::to_string(&full.to_json_with(&env)).expect("serialize full json"),
            r#"{"available_bytes":42949672960,"free_bytes":8589934592,"file_backed_bytes":21474836480,"wired_bytes":85899345920,"compressor_bytes":2147483648,"swap_used_bytes":0,"total_bytes":137438953472,"memorystatus_level":90,"inactive_bytes":32212254720,"purgeable_bytes":1073741824,"speculative_bytes":0,"internal_bytes":0,"reclaimable_inactive_credit_bytes":2415919104}"#
        );
        // The public wrapper reads the process environment; this reading is
        // below 96 GiB, so no credit can appear under any environment.
        let minimal = SystemMemory {
            available_bytes: 10,
            total_bytes: 20,
            level_percent: 1,
            ..SystemMemory::default()
        };
        assert_eq!(
            serde_json::to_string(&minimal.to_json()).expect("serialize minimal json"),
            r#"{"available_bytes":10,"free_bytes":null,"file_backed_bytes":null,"wired_bytes":0,"compressor_bytes":null,"swap_used_bytes":null,"total_bytes":20,"memorystatus_level":1}"#
        );
        let no_wired = SystemMemory {
            wired_bytes: None,
            ..minimal
        };
        let value = no_wired.to_json();
        assert_eq!(value["wired_bytes"], Value::Null);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(8));
        // Zeros in the optional vm_statistics64 breakdown are emitted; `None`
        // datapoints are omitted rather than null.
        let partial = SystemMemory {
            available_bytes: 1,
            total_bytes: 2,
            level_percent: -1,
            free_bytes: None,
            file_backed_bytes: None,
            wired_bytes: Some(0),
            compressor_bytes: None,
            swap_used_bytes: None,
            monotonic_s: 0.0,
            inactive_bytes: Some(0),
            purgeable_bytes: None,
            speculative_bytes: Some(5),
            internal_bytes: None,
        };
        assert_eq!(
            serde_json::to_string(&partial.to_json_with(&env)).expect("serialize partial json"),
            r#"{"available_bytes":1,"free_bytes":null,"file_backed_bytes":null,"wired_bytes":0,"compressor_bytes":null,"swap_used_bytes":null,"total_bytes":2,"memorystatus_level":-1,"inactive_bytes":0,"speculative_bytes":5}"#
        );
        // Credit is conditional on its switch and on the Law-5 invariants.
        let off_pairs = [(INACTIVE_CREDIT_ENV, "off")];
        let off_env = Env::pairs(&off_pairs);
        let without_credit = full.to_json_with(&off_env);
        assert_eq!(
            without_credit.get("reclaimable_inactive_credit_bytes"),
            None
        );
        assert_eq!(
            without_credit.as_object().map(serde_json::Map::len),
            Some(12)
        );
        let with_credit = full.to_json_with(&env);
        assert_eq!(
            with_credit["reclaimable_inactive_credit_bytes"],
            Value::from(2_415_919_104_u64)
        );
        let small = SystemMemory {
            total_bytes: 64 * GIB,
            ..full
        };
        assert_eq!(
            small
                .to_json_with(&env)
                .get("reclaimable_inactive_credit_bytes"),
            None
        );
    }

    #[test]
    fn read_system_memory_applies_guard_and_rehearsal() {
        let fixture = rehearsal_reading();
        let env = env();
        let reader = || Some(fixture.clone());
        assert_eq!(
            read_system_memory_with(&env, &reader),
            Some(fixture.clone())
        );
        assert_eq!(read_system_memory_with(&env, &|| None), None);
        for raw in ["0", "off", " OFF ", "False", "NO"] {
            let pairs = [(SYSTEM_MEMORY_GUARD_ENV, raw)];
            let env = Env::pairs(&pairs);
            assert_eq!(
                read_system_memory_with(&env, &reader),
                None,
                "guard {raw:?}"
            );
        }
        for raw in ["1", "on", " yes ", "2"] {
            let pairs = [(SYSTEM_MEMORY_GUARD_ENV, raw)];
            let env = Env::pairs(&pairs);
            assert_eq!(
                read_system_memory_with(&env, &reader),
                Some(fixture.clone()),
                "guard {raw:?}"
            );
        }
        // A rehearsal replaces the supply, caps free pages at it, derives the
        // level from it, and drops the optional breakdown.
        let cases: [(&str, u64, u64, i32); 5] = [
            ("4GiB", 4 * GIB, 4 * GIB, 25),
            ("64GiB", 16 * GIB, 8 * GIB, 100),
            ("0", 0, 0, 0),
            ("-1G", 0, 0, 0),
            ("2.5G", 2_684_354_560, 2_684_354_560, 15),
        ];
        for (raw, available, free, level_percent) in cases {
            let pairs = [(REHEARSAL_ENV, raw)];
            let env = Env::pairs(&pairs);
            let reading = read_system_memory_with(&env, &reader).expect("rehearsal reading");
            assert_eq!(
                reading,
                SystemMemory {
                    available_bytes: available,
                    total_bytes: 16 * GIB,
                    level_percent,
                    free_bytes: Some(free),
                    file_backed_bytes: Some(4 * GIB),
                    wired_bytes: Some(4 * GIB),
                    compressor_bytes: Some(GIB),
                    swap_used_bytes: Some(123),
                    monotonic_s: 42.0,
                    ..SystemMemory::default()
                },
                "rehearsal {raw:?}"
            );
        }
        for raw in ["abc", "", "1.5.5G", "inf", "nan"] {
            let pairs = [(REHEARSAL_ENV, raw)];
            let env = Env::pairs(&pairs);
            assert_eq!(
                read_system_memory_with(&env, &reader),
                Some(fixture.clone()),
                "invalid rehearsal {raw:?}"
            );
        }
        let pairs = [(SYSTEM_MEMORY_GUARD_ENV, "off"), (REHEARSAL_ENV, "4GiB")];
        let env = Env::pairs(&pairs);
        assert_eq!(read_system_memory_with(&env, &reader), None);
        let pairs = [(REHEARSAL_ENV, "4GiB")];
        let env = Env::pairs(&pairs);
        assert_eq!(read_system_memory_with(&env, &|| None), None);
    }

    #[test]
    fn read_system_memory_rehearsal_edge_cases() {
        let fixture = rehearsal_reading();
        let pairs = [(REHEARSAL_ENV, "4GiB")];
        let env = Env::pairs(&pairs);
        // A missing free count stays missing.
        let no_free = SystemMemory {
            free_bytes: None,
            ..fixture.clone()
        };
        let reading = read_system_memory_with(&env, &|| Some(no_free.clone())).expect("rehearsal");
        assert_eq!(reading.free_bytes, None);
        assert_eq!(reading.available_bytes, 4 * GIB);
        assert_eq!(reading.level_percent, 25);
        // A zero-total reading cannot happen from the kernel; Python's
        // rehearsal divides by zero, where this degrades to unknown.
        let zero_total = SystemMemory {
            total_bytes: 0,
            ..fixture
        };
        assert_eq!(
            read_system_memory_with(&env, &|| Some(zero_total.clone())),
            None
        );
    }

    #[test]
    fn starved_fallback_and_pressure_parsing() {
        assert_eq!(starved_bytes_from(None, None), 65_536_000);
        assert_eq!(starved_bytes_from(Some(1000), Some(4096)), 4_096_000);
        assert_eq!(starved_bytes_from(None, Some(4096)), 16_384_000);
        assert_eq!(starved_bytes_from(Some(1000), None), 16_384_000);
        assert_eq!(starved_bytes_from(Some(0), Some(0)), 65_536_000);
        assert_eq!(starved_bytes_from(Some(-5), Some(4096)), 16_384_000);
        assert_eq!(starved_bytes_from(Some(1000), Some(0)), 16_384_000);
        assert_eq!(starved_bytes_from(Some(4000), Some(16 * 1024)), 65_536_000);
        for (raw, want) in [
            (Some(1), 1_u8),
            (Some(2), 2),
            (Some(4), 4),
            (None, 0),
            (Some(-1), 0),
            (Some(256), 0),
            (Some(0), 0),
        ] {
            assert_eq!(pressure_level_from(raw), want, "{raw:?}");
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn probes_degrade_off_macos() {
        let env = env();
        assert_eq!(pressure_level(), 0);
        assert_eq!(
            read_system_memory_with(&env, &super::platform::read_kernel),
            None
        );
        assert_eq!(starved_free_bytes(), 65_536_000);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_kernel_probe_is_self_consistent() {
        use std::mem::{offset_of, size_of};

        use super::platform;
        // libc's full vm_statistics64 starts with Python's 160-byte struct:
        // reading only the first 40 words fills exactly these fields.
        assert!(size_of::<libc::vm_statistics64>() >= 160);
        assert_eq!(offset_of!(libc::vm_statistics64, free_count), 0);
        assert_eq!(offset_of!(libc::vm_statistics64, inactive_count), 8);
        assert_eq!(offset_of!(libc::vm_statistics64, wire_count), 12);
        assert_eq!(offset_of!(libc::vm_statistics64, purgeable_count), 88);
        assert_eq!(offset_of!(libc::vm_statistics64, speculative_count), 92);
        assert_eq!(
            offset_of!(libc::vm_statistics64, compressor_page_count),
            128
        );
        assert_eq!(offset_of!(libc::vm_statistics64, external_page_count), 136);
        assert_eq!(offset_of!(libc::vm_statistics64, internal_page_count), 140);
        assert_eq!(offset_of!(libc::vm_statistics64, swapped_count), 152);

        let (_stats, page) = platform::read_vm_statistics().expect("host_statistics64");
        assert!((4096..=65_536).contains(&page), "page size {page}");
        assert!(page.is_power_of_two(), "page size {page}");
        assert_eq!(
            platform::sysctl_u64(c"hw.pagesize"),
            Some(page),
            "hw.pagesize matches host_page_size"
        );
        let total = platform::sysctl_u64(c"hw.memsize").expect("hw.memsize");
        let reading = platform::read_kernel().expect("live kernel reading");
        assert_eq!(reading.total_bytes, total);
        assert!(reading.available_bytes <= reading.total_bytes);
        let free = reading.free_bytes.expect("free bytes");
        let file_backed = reading.file_backed_bytes.expect("file-backed bytes");
        assert_eq!(free % page, 0);
        assert_eq!(file_backed % page, 0);
        assert_eq!(
            reading.available_bytes,
            reading.total_bytes.min(free + file_backed)
        );
        for (label, value) in [
            ("wired", reading.wired_bytes),
            ("compressor", reading.compressor_bytes),
            ("inactive", reading.inactive_bytes),
            ("purgeable", reading.purgeable_bytes),
            ("speculative", reading.speculative_bytes),
            ("internal", reading.internal_bytes),
        ] {
            let value = value.unwrap_or_else(|| panic!("{label} missing"));
            assert_eq!(value % page, 0, "{label} is page aligned");
        }
        assert!(reading.swap_used_bytes.is_some(), "vm.swapusage readable");
        assert!(reading.monotonic_s > 0.0);
        assert!((-1..=100).contains(&reading.level_percent));

        let live = read_system_memory_with(&env(), &platform::read_kernel)
            .expect("live reading through guard");
        assert!(live.available_bytes <= live.total_bytes);
        assert_eq!(live.total_bytes, total);
        if system_memory_guard_enabled() && std::env::var_os(REHEARSAL_ENV).is_none() {
            let public = read_system_memory().expect("public live reading");
            assert!(public.available_bytes <= public.total_bytes);
            assert_eq!(public.total_bytes, total);
        }
        let first = platform::monotonic_s();
        let second = platform::monotonic_s();
        assert!(first > 0.0);
        assert!(second >= first);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_starved_free_bytes_and_pressure_level() {
        use super::platform;
        let (target_pages, page_size) = platform::free_target_and_page_size();
        assert!(target_pages.is_some_and(|pages| pages > 0));
        let (_, stats_page) = platform::read_vm_statistics().expect("host_statistics64");
        assert_eq!(page_size, Some(stats_page));
        let starved = starved_free_bytes();
        assert_eq!(starved, starved_bytes_from(target_pages, page_size));
        assert_eq!(starved_free_bytes(), starved, "cached");
        let level = pressure_level();
        assert!(matches!(level, 1 | 2 | 4), "kernel pressure level {level}");
        if let Some(raw) = platform::sysctl_i32(c"kern.memorystatus_vm_pressure_level") {
            assert!(matches!(raw, 1 | 2 | 4), "raw pressure level {raw}");
        }
    }

    mod vectors {
        use std::path::Path;

        use serde_json::Value;

        use crate::system_memory::{
            CompressorEpisode, Env, Floor, ReadingWindow, SYSTEM_MEMORY_GUARD_ENV, SystemMemory,
            admission_floors_with, admission_shortfall_with_starved, compressor_full_bytes,
            compressor_full_with_starved, compressor_runaway, compressor_runaway_bytes,
            crash_guard_floors_with, effective_admission_available_with_starved,
            guard_enabled_from, memory_thrashing_with_starved, parse_bytes,
            read_system_memory_with, reading_floors_with, reclaimable_credit_with_starved,
            system_memory_floors_with, system_pressure_level_with_starved,
            thrashing_base_with_starved,
        };

        /// The kernel free-page target recorded by the Python generator:
        /// 4,000 pages of 16 KiB, also `starved_free_bytes`'s fallback.
        const VECTOR_STARVED_FREE_BYTES: u64 = 65_536_000;

        /// The system-memory groups in the committed vector file that this
        /// crate owns. The server-side groups in the same file are replayed by
        /// `mtplx-server`.
        const THERMAL_GROUPS: [&str; 18] = [
            "system_memory_floors",
            "crash_guard_floors",
            "reading_floors",
            "admission_floors",
            "system_pressure_level",
            "thrashing_base",
            "compressor_full",
            "compressor_byte_thresholds",
            "compressor_runaway",
            "compressor_episode",
            "reading_window",
            "reclaimable_inactive_credit_bytes",
            "effective_admission_available_bytes",
            "admission_shortfall_bytes",
            "parse_bytes",
            "system_memory_guard_enabled",
            "read_system_memory_rehearsal",
            "to_dict",
        ];

        fn vectors_document() -> Value {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/parity/memory-guard-vectors.json");
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            serde_json::from_str(&text).expect("memory guard vectors parse")
        }

        fn group_vectors<'a>(document: &'a Value, group: &str) -> &'a [Value] {
            let vectors = document["system_memory"][group]["vectors"]
                .as_array()
                .unwrap_or_else(|| panic!("memory guard vectors are missing {group}.vectors"));
            assert!(!vectors.is_empty(), "{group} has vectors");
            vectors
        }

        fn label(group: &str, index: usize, vector: &Value) -> String {
            match vector.get("name").and_then(Value::as_str) {
                Some(name) => format!("{group}[{index}] {name}"),
                None => format!("{group}[{index}]"),
            }
        }

        fn required_u64(value: &Value, field: &str, context: &str) -> u64 {
            value
                .get(field)
                .and_then(Value::as_u64)
                .unwrap_or_else(|| panic!("{context}: {field} must be an unsigned integer"))
        }

        fn required_i64(value: &Value, field: &str, context: &str) -> i64 {
            value
                .get(field)
                .and_then(Value::as_i64)
                .unwrap_or_else(|| panic!("{context}: {field} must be an integer"))
        }

        fn required_f64(value: &Value, field: &str, context: &str) -> f64 {
            value
                .get(field)
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{context}: {field} must be a number"))
        }

        fn required_bool(value: &Value, field: &str, context: &str) -> bool {
            value
                .get(field)
                .and_then(Value::as_bool)
                .unwrap_or_else(|| panic!("{context}: {field} must be a boolean"))
        }

        fn optional_unsigned(value: &Value, field: &str, context: &str) -> Option<u64> {
            match value
                .get(field)
                .unwrap_or_else(|| panic!("{context}: {field} is present"))
            {
                Value::Null => None,
                raw => Some(
                    raw.as_u64()
                        .unwrap_or_else(|| panic!("{context}: {field} must be an integer or null")),
                ),
            }
        }

        fn env_pairs<'a>(vector: &'a Value, context: &str) -> Vec<(&'a str, &'a str)> {
            match vector.get("env") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Object(map)) => map
                    .iter()
                    .map(|(name, raw)| {
                        let value = raw.as_str().unwrap_or_else(|| {
                            panic!("{context}: env value for {name} must be a string")
                        });
                        (name.as_str(), value)
                    })
                    .collect(),
                Some(other) => panic!("{context}: env must be an object, got {other}"),
            }
        }

        fn parse_reading(value: &Value, context: &str) -> SystemMemory {
            assert!(value.is_object(), "{context}: reading must be an object");
            SystemMemory {
                available_bytes: required_u64(value, "available_bytes", context),
                total_bytes: required_u64(value, "total_bytes", context),
                level_percent: i32::try_from(required_i64(value, "level_percent", context))
                    .expect("level_percent fits in i32"),
                free_bytes: optional_unsigned(value, "free_bytes", context),
                file_backed_bytes: optional_unsigned(value, "file_backed_bytes", context),
                wired_bytes: optional_unsigned(value, "wired_bytes", context),
                compressor_bytes: optional_unsigned(value, "compressor_bytes", context),
                swap_used_bytes: optional_unsigned(value, "swap_used_bytes", context),
                monotonic_s: required_f64(value, "monotonic_s", context),
                inactive_bytes: optional_unsigned(value, "inactive_bytes", context),
                purgeable_bytes: optional_unsigned(value, "purgeable_bytes", context),
                speculative_bytes: optional_unsigned(value, "speculative_bytes", context),
                internal_bytes: optional_unsigned(value, "internal_bytes", context),
            }
        }

        fn parse_optional_reading(value: &Value, context: &str) -> Option<SystemMemory> {
            match value {
                Value::Null => None,
                other => Some(parse_reading(other, context)),
            }
        }

        fn reading_field(value: &Value, field: &str, context: &str) -> Option<SystemMemory> {
            let raw = value
                .get(field)
                .unwrap_or_else(|| panic!("{context}: {field} is present"));
            match raw {
                Value::Null => None,
                other => Some(parse_reading(other, &format!("{context}: {field}"))),
            }
        }

        fn previous_list(value: &Value, field: &str, context: &str) -> Vec<SystemMemory> {
            let raw = value
                .get(field)
                .unwrap_or_else(|| panic!("{context}: {field} is present"));
            match raw {
                Value::Null => Vec::new(),
                Value::Array(items) => items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| {
                        parse_reading(item, &format!("{context}: {field}[{index}]"))
                    })
                    .collect(),
                Value::Object(_) => vec![parse_reading(raw, &format!("{context}: {field}"))],
                other => {
                    panic!("{context}: {field} must be null, an object, or a list, got {other}")
                }
            }
        }

        fn expected_floors(value: &Value, context: &str) -> (u64, u64) {
            (
                required_u64(value, "shed_floor_bytes", context),
                required_u64(value, "abort_floor_bytes", context),
            )
        }

        #[test]
        fn memory_guard_vectors_pin_the_recorded_starved_free_bytes() {
            let document = vectors_document();
            assert_eq!(
                document.get("schema").and_then(Value::as_str),
                Some("mtplx.memory-guard-vectors/v1"),
                "vector schema",
            );
            let recorded = document
                .get("generated_from")
                .and_then(|generated| generated.get("starved_free_bytes"))
                .and_then(|starved| starved.get("value_used"))
                .and_then(Value::as_u64)
                .unwrap_or_else(|| panic!("generated_from.starved_free_bytes.value_used"));
            assert_eq!(
                recorded, VECTOR_STARVED_FREE_BYTES,
                "the vector file was generated with the pinned starved_free_bytes",
            );
            for group in THERMAL_GROUPS {
                group_vectors(&document, group);
            }
        }

        #[test]
        fn system_memory_floors_vectors_match_python() {
            let document = vectors_document();
            let group = "system_memory_floors";
            let mut skipped = Vec::new();
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let total_raw = vector
                    .get("total_bytes")
                    .unwrap_or_else(|| panic!("{context}: total_bytes is present"));
                let wired_raw = vector
                    .get("wired_bytes")
                    .unwrap_or_else(|| panic!("{context}: wired_bytes is present"));
                let wired = match wired_raw {
                    Value::Null => Some(None),
                    raw => raw.as_u64().map(Some),
                };
                let (Some(total), Some(wired)) = (total_raw.as_u64(), wired) else {
                    // Python accepts signed counts and uses floor division on
                    // negative wired bytes. The Rust API takes `u64` and
                    // `Option<u64>`, so the two negative-input vectors cannot
                    // be represented; they are reported below instead of
                    // being silently clamped.
                    skipped.push(format!(
                        "{context}: total_bytes={total_raw}, wired_bytes={wired_raw}"
                    ));
                    continue;
                };
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let expected = vector
                    .get("expected")
                    .unwrap_or_else(|| panic!("{context}: expected is present"));
                assert_eq!(
                    system_memory_floors_with(total, wired, &env),
                    expected_floors(expected, &context),
                    "{context}: system_memory_floors",
                );
            }
            assert_eq!(
                skipped.len(),
                2,
                "exactly the two negative-input floor vectors are unrepresentable: {skipped:?}",
            );
        }

        #[test]
        fn crash_guard_floors_vectors_match_python() {
            let document = vectors_document();
            let group = "crash_guard_floors";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let total = required_u64(vector, "total_bytes", &context);
                let wired = optional_unsigned(vector, "wired_bytes", &context);
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                if let Some(system_floors) =
                    vector.get("system_floors").filter(|value| !value.is_null())
                {
                    assert_eq!(
                        system_memory_floors_with(total, wired, &env),
                        expected_floors(system_floors, &format!("{context}: system_floors")),
                        "{context}: system_memory_floors",
                    );
                }
                let expected = vector
                    .get("expected")
                    .unwrap_or_else(|| panic!("{context}: expected is present"));
                assert_eq!(
                    crash_guard_floors_with(total, wired, &env),
                    expected_floors(expected, &context),
                    "{context}: crash_guard_floors",
                );
            }
        }

        #[test]
        fn reading_floors_vectors_match_python() {
            let document = vectors_document();
            let group = "reading_floors";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = parse_reading(
                    vector
                        .get("reading")
                        .unwrap_or_else(|| panic!("{context}: reading is present")),
                    &context,
                );
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let expected = vector
                    .get("expected")
                    .unwrap_or_else(|| panic!("{context}: expected is present"));
                assert_eq!(
                    reading_floors_with(&reading, &env),
                    expected_floors(expected, &context),
                    "{context}: reading_floors",
                );
            }
        }

        #[test]
        fn admission_floors_vectors_match_python() {
            let document = vectors_document();
            let group = "admission_floors";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = parse_reading(
                    vector
                        .get("reading")
                        .unwrap_or_else(|| panic!("{context}: reading is present")),
                    &context,
                );
                let raw_growth = required_i64(vector, "growth_bytes", &context);
                // Python clamps negative growth to zero in `admission_floors`;
                // the Rust API takes `u64`, so apply that documented clamp.
                let growth =
                    u64::try_from(raw_growth.max(0)).expect("clamped growth is non-negative");
                let effective_wired = reading.wired_bytes.unwrap_or(0).saturating_add(growth);
                assert_eq!(
                    effective_wired,
                    required_u64(vector, "expected_effective_wired_bytes", &context),
                    "{context}: effective wired bytes",
                );
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let expected = vector
                    .get("expected")
                    .unwrap_or_else(|| panic!("{context}: expected is present"));
                assert_eq!(
                    admission_floors_with(&reading, growth, &env),
                    expected_floors(expected, &context),
                    "{context}: admission_floors",
                );
            }
        }

        #[test]
        fn system_pressure_level_vectors_match_python() {
            let document = vectors_document();
            let group = "system_pressure_level";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = reading_field(vector, "reading", &context);
                let previous = previous_list(vector, "previous", &context);
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let expected_level = u8::try_from(required_u64(vector, "expected_level", &context))
                    .expect("pressure level fits in u8");
                let expected_thrashing =
                    required_bool(vector, "expected_memory_thrashing", &context);
                let expected_full = required_bool(vector, "expected_compressor_full", &context);
                assert_eq!(
                    memory_thrashing_with_starved(
                        reading.as_ref(),
                        &previous,
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    expected_thrashing,
                    "{context}: memory_thrashing",
                );
                assert_eq!(
                    compressor_full_with_starved(
                        reading.as_ref(),
                        &previous,
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    expected_full,
                    "{context}: compressor_full",
                );
                assert_eq!(
                    system_pressure_level_with_starved(
                        reading.as_ref(),
                        &previous,
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    expected_level,
                    "{context}: system_pressure_level",
                );
            }
        }

        fn thrashing_bases(
            vector: &Value,
            context: &str,
            reading: Option<&SystemMemory>,
            previous: &[SystemMemory],
            env: &Env<'_>,
        ) -> (Option<SystemMemory>, bool) {
            let self_skipped = vector.get("name").and_then(Value::as_str)
                == Some("previous_list_includes_self_skipped");
            if self_skipped {
                // Python's `previous` list holds the same reading object as the
                // current argument and the detector skips it with `is`. Borrow
                // the current reading into the slice to reproduce that identity
                // check.
                let current = reading.unwrap_or_else(|| panic!("{context}: reading is present"));
                assert_eq!(
                    previous.len(),
                    1,
                    "{context}: python previous list holds the reading itself",
                );
                assert_eq!(
                    previous[0], *current,
                    "{context}: previous[0] equals the reading",
                );
                let previous_slice = std::slice::from_ref(current);
                (
                    thrashing_base_with_starved(
                        Some(current),
                        previous_slice,
                        env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    memory_thrashing_with_starved(
                        Some(current),
                        previous_slice,
                        env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                )
            } else {
                (
                    thrashing_base_with_starved(reading, previous, env, VECTOR_STARVED_FREE_BYTES),
                    memory_thrashing_with_starved(
                        reading,
                        previous,
                        env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                )
            }
        }

        fn assert_thrashing_base(
            vector: &Value,
            context: &str,
            previous: &[SystemMemory],
            actual_base: Option<&SystemMemory>,
        ) {
            let expected_index = match vector
                .get("expected_base_index")
                .unwrap_or_else(|| panic!("{context}: expected_base_index is present"))
            {
                Value::Null => None,
                raw => Some(
                    usize::try_from(raw.as_u64().unwrap_or_else(|| {
                        panic!("{context}: expected_base_index must be an integer or null")
                    }))
                    .expect("base index fits in usize"),
                ),
            };
            let expected_monotonic = vector
                .get("expected_base_monotonic_s")
                .unwrap_or_else(|| panic!("{context}: expected_base_monotonic_s is present"))
                .as_f64();
            match (actual_base, expected_index) {
                (Some(base), Some(expected_index)) => {
                    let expected_base = previous.get(expected_index).unwrap_or_else(|| {
                        panic!("{context}: previous[{expected_index}] is present")
                    });
                    assert_eq!(
                        base, expected_base,
                        "{context}: base equals previous[{expected_index}]",
                    );
                    let expected_monotonic = expected_monotonic
                        .unwrap_or_else(|| panic!("{context}: base monotonic_s is present"));
                    assert_eq!(
                        base.monotonic_s.to_bits(),
                        expected_monotonic.to_bits(),
                        "{context}: base monotonic_s",
                    );
                    let first_index = previous
                        .iter()
                        .position(|candidate| candidate == base)
                        .unwrap_or_else(|| panic!("{context}: returned base is in previous"));
                    assert_eq!(
                        first_index, expected_index,
                        "{context}: first matching base index",
                    );
                }
                (None, None) => assert!(
                    expected_monotonic.is_none(),
                    "{context}: no base has a monotonic_s",
                ),
                (base, expected) => panic!(
                    "{context}: returned base {base:?} does not match expected index {expected:?}"
                ),
            }
        }

        #[test]
        fn thrashing_base_vectors_match_python() {
            let document = vectors_document();
            let group = "thrashing_base";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = reading_field(vector, "reading", &context);
                let previous = previous_list(vector, "previous", &context);
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let (actual_base, actual_thrashing) =
                    thrashing_bases(vector, &context, reading.as_ref(), &previous, &env);
                assert_thrashing_base(vector, &context, &previous, actual_base.as_ref());
                assert_eq!(
                    actual_thrashing,
                    required_bool(vector, "expected_memory_thrashing", &context),
                    "{context}: memory_thrashing",
                );
                assert_eq!(
                    actual_thrashing,
                    actual_base.is_some(),
                    "{context}: thrashing iff a base matched",
                );
            }
        }

        #[test]
        fn compressor_full_vectors_match_python() {
            let document = vectors_document();
            let group = "compressor_full";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = reading_field(vector, "reading", &context);
                let previous = previous_list(vector, "previous", &context);
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                assert_eq!(
                    compressor_full_with_starved(
                        reading.as_ref(),
                        &previous,
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    required_bool(vector, "expected", &context),
                    "{context}: compressor_full",
                );
            }
        }

        #[test]
        fn compressor_byte_thresholds_vectors_match_python() {
            let document = vectors_document();
            let group = "compressor_byte_thresholds";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let total = required_u64(vector, "total_bytes", &context);
                assert_eq!(
                    compressor_full_bytes(total),
                    required_u64(vector, "compressor_full_bytes", &context),
                    "{context}: compressor_full_bytes",
                );
                assert_eq!(
                    compressor_runaway_bytes(total),
                    required_u64(vector, "compressor_runaway_bytes", &context),
                    "{context}: compressor_runaway_bytes",
                );
            }
        }

        #[test]
        fn compressor_runaway_vectors_match_python() {
            let document = vectors_document();
            let group = "compressor_runaway";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let name = vector
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: name is present"));
                let reading = reading_field(vector, "reading", &context);
                let baseline = reading_field(vector, "baseline", &context);
                let actual = if name == "same_object_false" {
                    let current = reading
                        .as_ref()
                        .unwrap_or_else(|| panic!("{context}: reading is present"));
                    let base = baseline
                        .as_ref()
                        .unwrap_or_else(|| panic!("{context}: baseline is present"));
                    assert_eq!(
                        current, base,
                        "{context}: same-object vector carries equal reading and baseline",
                    );
                    compressor_runaway(Some(current), Some(current))
                } else {
                    compressor_runaway(reading.as_ref(), baseline.as_ref())
                };
                assert_eq!(
                    actual,
                    required_bool(vector, "expected", &context),
                    "{context}: compressor_runaway",
                );
            }
        }

        #[test]
        fn compressor_episode_vectors_match_python() {
            let document = vectors_document();
            let group = "compressor_episode";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let quiet_s = required_f64(vector, "quiet_s", &context);
                let episode = CompressorEpisode::new(quiet_s);
                let steps = vector
                    .get("steps")
                    .and_then(Value::as_array)
                    .unwrap_or_else(|| panic!("{context}: steps is a list"));
                for (step_index, step) in steps.iter().enumerate() {
                    let step_context = format!("{context} step {step_index}");
                    let op = step
                        .get("op")
                        .and_then(Value::as_str)
                        .unwrap_or_else(|| panic!("{step_context}: op is a string"));
                    let reading = reading_field(step, "reading", &step_context);
                    let expected_base = reading_field(step, "base", &step_context);
                    match op {
                        "note" => {
                            assert_eq!(
                                episode.note(reading.as_ref()),
                                expected_base,
                                "{step_context}: note baseline",
                            );
                        }
                        "restart" => {
                            episode.restart(reading.as_ref());
                            let expected_last_s = step
                                .get("last_s")
                                .and_then(Value::as_f64)
                                .unwrap_or_else(|| panic!("{step_context}: last_s is a number"));
                            assert_eq!(
                                episode.last_s(),
                                Some(expected_last_s),
                                "{step_context}: restart last_s",
                            );
                            assert_eq!(
                                episode.note(None),
                                expected_base,
                                "{step_context}: baseline after restart",
                            );
                        }
                        other => panic!("{step_context}: unknown op {other:?}"),
                    }
                }
            }
        }

        #[test]
        fn reading_window_vectors_match_python() {
            let document = vectors_document();
            let group = "reading_window";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let window_s = required_f64(vector, "window_s", &context);
                let mut window = ReadingWindow::new(window_s);
                assert_eq!(
                    window.window_s.to_bits(),
                    window_s.to_bits(),
                    "{context}: window_s",
                );
                let steps = vector
                    .get("steps")
                    .and_then(Value::as_array)
                    .unwrap_or_else(|| panic!("{context}: steps is a list"));
                for (step_index, step) in steps.iter().enumerate() {
                    let step_context = format!("{context} step {step_index}");
                    let added = reading_field(step, "added", &step_context);
                    window.add(added.as_ref());
                    let retained: Vec<f64> = window
                        .readings()
                        .iter()
                        .map(|reading| reading.monotonic_s)
                        .collect();
                    let expected: Vec<f64> = step
                        .get("readings_monotonic_s")
                        .and_then(Value::as_array)
                        .unwrap_or_else(|| panic!("{step_context}: readings_monotonic_s is a list"))
                        .iter()
                        .map(|value| {
                            value.as_f64().unwrap_or_else(|| {
                                panic!("{step_context}: readings_monotonic_s holds numbers")
                            })
                        })
                        .collect();
                    assert_eq!(
                        retained, expected,
                        "{step_context}: retained readings monotonic_s",
                    );
                }
            }
        }

        #[test]
        fn reclaimable_inactive_credit_vectors_match_python() {
            let document = vectors_document();
            let group = "reclaimable_inactive_credit_bytes";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = reading_field(vector, "reading", &context);
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                assert_eq!(
                    reclaimable_credit_with_starved(
                        reading.as_ref(),
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    required_u64(vector, "expected_credit_bytes", &context),
                    "{context}: reclaimable_inactive_credit_bytes",
                );
            }
        }

        #[test]
        fn effective_admission_available_vectors_match_python() {
            let document = vectors_document();
            let group = "effective_admission_available_bytes";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let raw_reading = vector
                    .get("reading")
                    .unwrap_or_else(|| panic!("{context}: reading is present"));
                let name = vector
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: name is present"));
                let reading = if name == "negative_available_clamped" {
                    let available = raw_reading
                        .get("available_bytes")
                        .and_then(Value::as_i64)
                        .unwrap_or_else(|| panic!("{context}: available_bytes is an integer"));
                    assert!(
                        available < 0,
                        "{context}: negative-available vector carries a signed count",
                    );
                    // Python's `effective_admission_available_bytes` clamps a
                    // negative `available_bytes` to zero; `SystemMemory` stores
                    // it as `u64`, so the fixture is mapped by applying that
                    // documented clamp before the call.
                    let mut object = raw_reading
                        .as_object()
                        .unwrap_or_else(|| panic!("{context}: reading is an object"))
                        .clone();
                    object.insert("available_bytes".to_owned(), Value::from(0_u64));
                    Some(parse_reading(&Value::Object(object), &context))
                } else {
                    parse_optional_reading(raw_reading, &context)
                };
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                assert_eq!(
                    reclaimable_credit_with_starved(
                        reading.as_ref(),
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    required_u64(vector, "expected_credit_bytes", &context),
                    "{context}: credit",
                );
                assert_eq!(
                    effective_admission_available_with_starved(
                        reading.as_ref(),
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    required_u64(vector, "expected_effective_available_bytes", &context),
                    "{context}: effective_admission_available_bytes",
                );
            }
        }

        #[test]
        fn admission_shortfall_vectors_match_python() {
            let document = vectors_document();
            let group = "admission_shortfall_bytes";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = reading_field(vector, "reading", &context);
                let raw_growth = required_i64(vector, "growth_bytes", &context);
                // Python clamps negative growth to zero; the Rust API takes
                // `u64`, so apply that documented clamp.
                let growth =
                    u64::try_from(raw_growth.max(0)).expect("clamped growth is non-negative");
                let floor = match vector
                    .get("floor")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: floor is a string"))
                {
                    "shed" => Floor::Shed,
                    "abort" => Floor::Abort,
                    other => panic!("{context}: unknown floor {other:?}"),
                };
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                assert_eq!(
                    admission_shortfall_with_starved(
                        reading.as_ref(),
                        growth,
                        floor,
                        &env,
                        VECTOR_STARVED_FREE_BYTES,
                    ),
                    required_u64(vector, "expected_shortfall_bytes", &context),
                    "{context}: admission_shortfall_bytes",
                );
            }
        }

        #[test]
        fn parse_bytes_vectors_match_python() {
            let document = vectors_document();
            let group = "parse_bytes";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let raw = vector
                    .get("raw")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: raw is a string"));
                let expected = match vector
                    .get("expected_bytes")
                    .unwrap_or_else(|| panic!("{context}: expected_bytes is present"))
                {
                    Value::Null => None,
                    value => Some(value.as_i64().unwrap_or_else(|| {
                        panic!("{context}: expected_bytes must be an integer or null")
                    })),
                };
                assert_eq!(
                    parse_bytes(raw),
                    expected,
                    "{context}: parse_bytes({raw:?})",
                );
            }
        }

        #[test]
        fn system_memory_guard_enabled_vectors_match_python() {
            let document = vectors_document();
            let group = "system_memory_guard_enabled";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let raw = vector
                    .get("env_value")
                    .unwrap_or_else(|| panic!("{context}: env_value is present"));
                let pairs: Vec<(&str, &str)> = match raw {
                    Value::Null => Vec::new(),
                    Value::String(value) => vec![(SYSTEM_MEMORY_GUARD_ENV, value.as_str())],
                    other => panic!("{context}: env_value must be a string or null, got {other}"),
                };
                let env = Env::pairs(&pairs);
                assert_eq!(
                    guard_enabled_from(env.get(SYSTEM_MEMORY_GUARD_ENV).as_deref()),
                    required_bool(vector, "expected", &context),
                    "{context}: system_memory_guard_enabled",
                );
            }
        }

        #[test]
        fn read_system_memory_rehearsal_vectors_match_python() {
            let document = vectors_document();
            let group = "read_system_memory_rehearsal";
            let vectors = group_vectors(&document, group);
            let passthrough = vectors
                .iter()
                .find(|vector| {
                    vector.get("name").and_then(Value::as_str) == Some("no_rehearsal_passthrough")
                })
                .unwrap_or_else(|| panic!("{group}: no_rehearsal_passthrough vector is present"));
            let synthetic = parse_reading(
                passthrough
                    .get("expected")
                    .unwrap_or_else(|| panic!("{group}: synthetic reader reading is present")),
                "read_system_memory_rehearsal synthetic reader",
            );
            // The JSON records the injected reader only through the
            // passthrough expected reading. Rehearsal keeps the reader's
            // total, file-backed, wired, compressor, swap and clock fields
            // (only the supply, free floor and optional breakdown change), so
            // every non-null expected reading must agree with that synthetic
            // reader on those counters.
            for (index, vector) in vectors.iter().enumerate() {
                let context = label(group, index, vector);
                let name = vector
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: name is present"));
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let expected = reading_field(vector, "expected", &context);
                if let Some(expected) = expected.as_ref() {
                    assert_eq!(
                        expected.total_bytes, synthetic.total_bytes,
                        "{context}: synthetic total_bytes",
                    );
                    assert_eq!(
                        expected.file_backed_bytes, synthetic.file_backed_bytes,
                        "{context}: synthetic file_backed_bytes",
                    );
                    assert_eq!(
                        expected.wired_bytes, synthetic.wired_bytes,
                        "{context}: synthetic wired_bytes",
                    );
                    assert_eq!(
                        expected.compressor_bytes, synthetic.compressor_bytes,
                        "{context}: synthetic compressor_bytes",
                    );
                    assert_eq!(
                        expected.swap_used_bytes, synthetic.swap_used_bytes,
                        "{context}: synthetic swap_used_bytes",
                    );
                    assert_eq!(
                        expected.monotonic_s.to_bits(),
                        synthetic.monotonic_s.to_bits(),
                        "{context}: synthetic monotonic_s",
                    );
                }
                let actual = match name {
                    "reader_none_returns_none" | "reader_raises_returns_none" => {
                        // Python's `reader=None` and reader-raises vectors both
                        // map to the Rust probe contract: the platform reader
                        // returns None when the kernel read fails and
                        // `read_system_memory_with` propagates None.
                        let reader = || None::<SystemMemory>;
                        read_system_memory_with(&env, &reader)
                    }
                    "no_rehearsal_passthrough"
                    | "rehearsal_8g"
                    | "rehearsal_above_total"
                    | "rehearsal_zero"
                    | "disabled_returns_none" => {
                        let reader = || Some(synthetic.clone());
                        read_system_memory_with(&env, &reader)
                    }
                    other => panic!("{context}: unhandled read_system_memory vector {other:?}"),
                };
                assert_eq!(actual, expected, "{context}: read_system_memory");
            }
        }

        #[test]
        fn to_dict_vectors_match_python() {
            let document = vectors_document();
            let group = "to_dict";
            for (index, vector) in group_vectors(&document, group).iter().enumerate() {
                let context = label(group, index, vector);
                let reading = parse_reading(
                    vector
                        .get("reading")
                        .unwrap_or_else(|| panic!("{context}: reading is present")),
                    &context,
                );
                let pairs = env_pairs(vector, &context);
                let env = Env::pairs(&pairs);
                let actual = reading.to_json_with_starved(&env, VECTOR_STARVED_FREE_BYTES);
                let expected = vector
                    .get("expected")
                    .unwrap_or_else(|| panic!("{context}: expected is present"));
                let actual_keys: Vec<&str> = actual
                    .as_object()
                    .unwrap_or_else(|| panic!("{context}: to_dict is an object"))
                    .keys()
                    .map(String::as_str)
                    .collect();
                let expected_keys: Vec<&str> = expected
                    .as_object()
                    .unwrap_or_else(|| panic!("{context}: expected is an object"))
                    .keys()
                    .map(String::as_str)
                    .collect();
                assert_eq!(actual_keys, expected_keys, "{context}: to_dict key order");
                assert_eq!(&actual, expected, "{context}: to_dict payload");
            }
        }
    }
}
