//! The one tensor-unit (NAX) detector, as Python's `nax_detect` has it.
//!
//! Two questions, two functions:
//!
//! * [`tensor_unit_hardware`] is MLX's own answer (`is_nax_available`, through
//!   the mlx-rs fork's `metal::is_nax_available`: NAX kernels in the linked
//!   MLX, macOS 26.2 or later, and the GPU generation), read once. Code that
//!   mirrors what MLX itself does on this Mac, such as which kernels produced
//!   the bits an identity test measured, reads this one: MLX does not know
//!   about the rehearsal switch.
//! * [`tensor_units`] is the route gate every lane reads: the hardware answer
//!   unless `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` asks this Mac to take the path
//!   an M1 to M4 takes. The switch is read on every call.

use std::sync::OnceLock;

/// The environment switch that makes [`tensor_units`] answer no on any Mac.
pub const FORCE_FALLBACK: &str = "MTPLX_FORCE_GPU_FAMILY_FALLBACK";

/// The route gate: whether this Mac's GPU has tensor units
/// ([`tensor_unit_hardware`]) and [`FORCE_FALLBACK`] does not ask for the path
/// a GPU without them takes. The switch is read on every call.
#[must_use]
pub fn tensor_units() -> bool {
    !forced_fallback(std::env::var(FORCE_FALLBACK).ok().as_deref()) && tensor_unit_hardware()
}

/// Whether [`FORCE_FALLBACK`]'s value turns the fallback on: `1`, `true`,
/// `on` or `yes`, in any case.
fn forced_fallback(value: Option<&str>) -> bool {
    value
        .is_some_and(|raw| ["1", "true", "on", "yes"].contains(&raw.trim().to_lowercase().as_str()))
}

/// Whether MLX runs its NAX kernels on this Mac: MLX's `is_nax_available`, as
/// the mlx-rs fork reproduces it (`mlx_rs::metal::is_nax_available`), read
/// once, since MLX picks its kernels by it. A failed read (no GPU architecture
/// or macOS version) is no, the path a GPU without tensor units takes.
#[must_use]
pub fn tensor_unit_hardware() -> bool {
    static TENSOR_UNITS: OnceLock<bool> = OnceLock::new();
    *TENSOR_UNITS.get_or_init(|| mlx_rs::metal::is_nax_available().unwrap_or(false))
}

/// The GPU's architecture name as MLX reports it (`architecture` in the
/// device info, such as `applegpu_g14s`), read once; `None` when the GPU
/// reports none. Tables measured on one GPU key on it.
#[must_use]
pub fn gpu_architecture() -> Option<&'static str> {
    static ARCHITECTURE: OnceLock<Option<String>> = OnceLock::new();
    ARCHITECTURE
        .get_or_init(|| {
            let info = mlx_rs::Device::gpu().info().ok()?;
            match info.get("architecture") {
                Some(mlx_rs::DeviceInfoValue::String(name)) => Some(name.clone()),
                _ => None,
            }
        })
        .as_deref()
}

#[cfg(test)]
mod tests {
    use super::{forced_fallback, gpu_architecture};

    /// The read the glue's per-GPU table keys on: MLX names this Mac's GPU.
    #[test]
    fn the_gpu_reports_its_architecture() {
        let name = gpu_architecture();
        assert!(
            name.is_some_and(|name| name.starts_with("applegpu_")),
            "{name:?}"
        );
    }

    #[test]
    fn the_fallback_switch_reads_like_python() {
        for on in ["1", "true", "ON", " yes "] {
            assert!(forced_fallback(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert!(!forced_fallback(off), "{off:?}");
        }
    }
}
