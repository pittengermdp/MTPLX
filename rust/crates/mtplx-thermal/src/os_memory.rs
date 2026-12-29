//! Real OS-reported process memory, independent of MLX's own bookkeeping
//! (the port of Python's `mtplx/os_memory.py`).
//!
//! Every existing memory guard compares against
//! `mx.get_active_memory() + mx.get_cache_memory()` -- MLX's own account of
//! what it allocated through Metal. That account can drift below what the
//! kernel actually holds resident for this process: touched-then-kept weight
//! pages, non-Metal Python/NumPy heap, thread stacks, the session bank's
//! host-side buffers. Two independently reported machines were judged safe by
//! the allocator's numbers while the OS was already out of free pages, and
//! both ended in a kernel panic rather than the intended structured 507 or
//! sustained-pressure abort.
//!
//! [`phys_footprint_bytes`] reads the same counter macOS's jetsam /
//! memory-pressure subsystem uses to make that call: `RUSAGE_INFO_V4`'s
//! `ri_phys_footprint` via `proc_pid_rusage` (stable since macOS 10.9, no
//! version gating needed for MTPLX's Apple-Silicon-only, macOS 14+ target).
//! It is meant to be combined with the allocator's own numbers as a floor,
//! `max(allocator_bytes, phys_footprint_bytes())`, never as a replacement --
//! the allocator numbers still drive every token-count projection this module
//! cannot make on its own.

/// Python's `_RUSAGE_INFO_V4`.
#[cfg(target_os = "macos")]
const RUSAGE_INFO_V4: libc::c_int = 4;

/// Python's `_RUSAGE_INFO_V4_SIZE`: the frozen size of `rusage_info_v4`.
#[cfg(target_os = "macos")]
const RUSAGE_INFO_V4_SIZE: usize = 296;

/// This process's (or `pid`'s) real physical footprint in bytes.
///
/// Returns `None` on any failure -- non-Darwin platform, a layout mismatch, a
/// pid that does not fit the syscall, or a non-zero `proc_pid_rusage` return
/// -- so every caller can fall back to allocator-only accounting. Never
/// panics: a memory guard must not cost a request over its own probe.
#[must_use]
pub fn phys_footprint_bytes(pid: Option<u32>) -> Option<u64> {
    platform::phys_footprint_bytes(pid)
}

#[cfg(target_os = "macos")]
mod platform {
    use std::mem::{MaybeUninit, size_of};

    /// Python's `_RUsageInfoV4` and `_load_libproc`.
    ///
    /// `RUSAGE_INFO_V4` is a frozen ABI -- Apple adds new `rusage_info_vN`
    /// structs rather than changing an existing one, so old callers of a
    /// given flavor keep working forever -- but the struct does need to be
    /// complete. An earlier draft was missing the eight trailing fields
    /// (232 bytes instead of the real 296), and `proc_pid_rusage` writes a
    /// full 296-byte reply regardless of the caller's buffer size. That
    /// silently overran the buffer by 64 bytes on every call: no error, just
    /// corrupted heap metadata that crashed minutes later at an unrelated
    /// allocation. The size is checked before the probe is used, so any
    /// layout slip disables it instead of repeating that failure mode.
    pub(super) fn phys_footprint_bytes(pid: Option<u32>) -> Option<u64> {
        if size_of::<libc::rusage_info_v4>() != super::RUSAGE_INFO_V4_SIZE {
            return None;
        }
        let raw_pid = pid.unwrap_or_else(std::process::id);
        let pid = libc::pid_t::try_from(raw_pid).ok()?;
        let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: `info` is a writable 296-byte `rusage_info_v4` buffer
        // (checked above against the frozen reply size); `proc_pid_rusage`
        // fills at most that reply into it. The pointer is cast to the
        // `rusage_info_t *` parameter (whose pointee type is `c_void`), as
        // Python casts its struct pointer to `POINTER(c_void_p)`.
        let rc = unsafe {
            libc::proc_pid_rusage(
                pid,
                super::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast::<*mut libc::c_void>(),
            )
        };
        if rc != 0 {
            return None;
        }
        // SAFETY: `proc_pid_rusage` returned 0, so the kernel wrote the full
        // `rusage_info_v4` reply into `info`.
        let info = unsafe { info.assume_init() };
        Some(info.ri_phys_footprint)
    }
}

/// Safe degradation on non-macOS hosts: the probe reads nothing.
#[cfg(not(target_os = "macos"))]
mod platform {
    pub(super) fn phys_footprint_bytes(pid: Option<u32>) -> Option<u64> {
        let _ = pid;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::phys_footprint_bytes;

    #[cfg(target_os = "macos")]
    #[test]
    fn rusage_info_v4_layout_matches_the_frozen_abi() {
        use std::mem::{offset_of, size_of};

        // Python's `_RUsageInfoV4`: the full 296-byte frozen reply. An
        // incomplete 232-byte struct overran the buffer by 64 bytes.
        assert_eq!(size_of::<libc::rusage_info_v4>(), 296);
        assert_eq!(offset_of!(libc::rusage_info_v4, ri_uuid), 0);
        assert_eq!(offset_of!(libc::rusage_info_v4, ri_phys_footprint), 72);
        assert_eq!(offset_of!(libc::rusage_info_v4, ri_runnable_time), 288);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_phys_footprint_is_sane_and_failures_degrade() {
        let own_pid = std::process::id();
        let default = phys_footprint_bytes(None).expect("current process footprint");
        let explicit = phys_footprint_bytes(Some(own_pid)).expect("explicit pid footprint");
        assert!(default > 0);
        assert!(explicit > 0);
        assert!(
            default.abs_diff(explicit) < 1_073_741_824,
            "footprint moved by more than 1 GiB between calls"
        );
        // A pid that cannot exist and a u32 that does not fit pid_t both fail
        // safely instead of raising.
        assert_eq!(phys_footprint_bytes(Some(0x7fff_fffe)), None);
        assert_eq!(phys_footprint_bytes(Some(u32::MAX)), None);
        // Repeated calls stay stable and never crash.
        for _ in 0..8 {
            assert!(phys_footprint_bytes(None).is_some());
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn phys_footprint_degrades_off_macos() {
        assert_eq!(phys_footprint_bytes(None), None);
        assert_eq!(phys_footprint_bytes(Some(std::process::id())), None);
    }
}
