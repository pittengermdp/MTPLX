//! Helpers over mlx-rs shared by the MTPLX Rust crates.
//!
//! The port is checked token for token against the Python runtime, which runs
//! on the same MLX release. Two habits of MLX's Python front end change results
//! and are reproduced here instead of being left to each call site:
//!
//! * A Python scalar in an arithmetic expression takes the dtype of the array
//!   it meets (`x / 4` on a bf16 `x` divides by a bf16 4). [`scalar_like`] makes
//!   that operand; a plain `Array::from_f32` would promote the result to f32.
//! * `mlx.nn` activations are `mx.compile(shapeless=True)` functions, and on
//!   this MLX build a compiled `silu` is not bit-identical to `x * sigmoid(x)`
//!   run as two kernels. [`silu`] and [`swiglu`] compile the same graphs.

pub use mlx_rs;

mod linear;
mod safetensors;

pub use linear::{DenseLinear, QuantizedLinear, QuantizedSwitch, RowStable};
pub use safetensors::{SafetensorsHeader, TensorEntry};

use std::cell::RefCell;

use mlx_rs::error::Exception;
use mlx_rs::transforms::compile::compile;
use mlx_rs::{Array, Dtype, Stream};

/// Errors from the helpers in this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An MLX operation failed.
    #[error(transparent)]
    Mlx(#[from] Exception),
    /// A quantized operation was given options MLX rejects.
    #[error(transparent)]
    Quantization(#[from] mlx_rs::ops::QuantizationError),
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// What went wrong.
        source: std::io::Error,
    },
    /// A file was read but its contents are not what was expected.
    #[error("{0}")]
    Format(String),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// A Python float as MLX's C++ side receives it: the double rounded to the
/// nearest float32 (`nb::cast<float>`).
///
/// The rounding is done by parsing the double's shortest round-trip decimal,
/// which lands on the same float32 as rounding the double itself unless the
/// double is exactly halfway between two float32 values; no constant of the
/// model is.
#[must_use]
pub fn narrow(value: f64) -> f32 {
    value.to_string().parse().unwrap_or(f32::NAN)
}

/// A 0-d array holding the Python float `value` in `like`'s dtype, as MLX's
/// Python front end builds the operand for a Python scalar: narrowed to a
/// float32 first, then cast.
///
/// # Errors
///
/// Fails when MLX cannot cast to `like`'s dtype.
pub fn scalar_like(value: f64, like: &Array) -> std::result::Result<Array, Exception> {
    scalar_of(value, like.dtype())
}

/// A 0-d array holding the Python float `value` cast to `dtype`.
///
/// # Errors
///
/// Fails when MLX cannot cast to `dtype`.
pub fn scalar_of(value: f64, dtype: Dtype) -> std::result::Result<Array, Exception> {
    let scalar = Array::from_f32(narrow(value));
    if dtype == Dtype::Float32 {
        Ok(scalar)
    } else {
        scalar.as_dtype(dtype)
    }
}

type Unary = dyn FnMut(&Array) -> std::result::Result<Array, Exception>;
type Binary = dyn for<'a> FnMut((&'a Array, &'a Array)) -> std::result::Result<Array, Exception>;
type Ternary =
    dyn for<'a> FnMut((&'a Array, &'a Array, &'a Array)) -> std::result::Result<Array, Exception>;

/// Call `$f` compiled shapeless, reusing one compiled closure per thread and
/// stream. A new `compile` per call would retrace the graph on every call,
/// because dropping a compiled closure erases its trace.
macro_rules! cached_compile {
    ($signature:ty, $f:expr, $args:expr) => {{
        thread_local! {
            static CACHE: RefCell<Option<(Stream, Box<$signature>)>> = const { RefCell::new(None) };
        }
        let stream = Stream::thread_local_or_default();
        CACHE.with_borrow_mut(|cached| {
            if cached
                .as_ref()
                .is_some_and(|(previous, _)| *previous != stream)
            {
                *cached = None;
            }
            let (_, compiled) = cached.get_or_insert_with(|| (stream, Box::new(compile($f, true))));
            compiled($args)
        })
    }};
}

/// `mlx.nn.silu`: `x * sigmoid(x)`, compiled shapeless as `mlx.nn` compiles it.
///
/// # Errors
///
/// Fails when MLX fails to build or run the compiled graph.
pub fn silu(x: &Array) -> std::result::Result<Array, Exception> {
    let f = |x: &Array| x.multiply(mlx_rs::ops::sigmoid(x)?);
    cached_compile!(Unary, f, x)
}

/// `mlx_lm.models.activations.swiglu(gate, x)`: `silu(gate) * x`, compiled
/// shapeless with the inner `silu` inlined, as Python traces it.
///
/// # Errors
///
/// Fails when MLX fails to build or run the compiled graph.
pub fn swiglu(gate: &Array, x: &Array) -> std::result::Result<Array, Exception> {
    let f = |(gate, x): (&Array, &Array)| gate.multiply(mlx_rs::ops::sigmoid(gate)?)?.multiply(x);
    cached_compile!(Binary, f, (gate, x))
}

/// `mlx.nn.softplus`: `logaddexp(x, 0)`, compiled shapeless.
///
/// # Errors
///
/// Fails when MLX fails to build or run the compiled graph.
pub fn softplus(x: &Array) -> std::result::Result<Array, Exception> {
    let f = |x: &Array| mlx_rs::ops::logaddexp(x, scalar_like(0.0, x)?);
    cached_compile!(Unary, f, x)
}

/// `mlx_lm.models.gated_delta.compute_g`:
/// `exp(-exp(A_log.f32) * softplus(a + dt_bias))`, compiled shapeless with the
/// inner `softplus` inlined.
///
/// # Errors
///
/// Fails when MLX fails to build or run the compiled graph.
pub fn gated_delta_g(
    a_log: &Array,
    a: &Array,
    dt_bias: &Array,
) -> std::result::Result<Array, Exception> {
    let f = |(a_log, a, dt_bias): (&Array, &Array, &Array)| {
        let decay = a_log.as_dtype(Dtype::Float32)?.exp()?.negative()?;
        let shifted = a.add(dt_bias)?;
        let soft = mlx_rs::ops::logaddexp(&shifted, scalar_like(0.0, &shifted)?)?;
        decay.multiply(soft)?.exp()
    };
    cached_compile!(Ternary, f, (a_log, a, dt_bias))
}

/// `mtplx.kernels.gdn_recurrence_wide._compute_log_g`: the log-space decay
/// gate the chunked-WY recurrence takes.
///
/// It is `-exp(A_log.f32) * softplus(a + dt_bias)`, compiled shapeless with
/// the inner `softplus` inlined: [`gated_delta_g`] without the final `exp`.
///
/// # Errors
///
/// Fails when MLX fails to build or run the compiled graph.
pub fn gated_delta_log_g(
    a_log: &Array,
    a: &Array,
    dt_bias: &Array,
) -> std::result::Result<Array, Exception> {
    let f = |(a_log, a, dt_bias): (&Array, &Array, &Array)| {
        let decay = a_log.as_dtype(Dtype::Float32)?.exp()?.negative()?;
        let shifted = a.add(dt_bias)?;
        let soft = mlx_rs::ops::logaddexp(&shifted, scalar_like(0.0, &shifted)?)?;
        decay.multiply(soft)
    };
    cached_compile!(Ternary, f, (a_log, a, dt_bias))
}

/// `mtplx.nax_detect.nax_available`: whether this Mac's GPU has Metal 4
/// tensor units (NAX), the gate of every tensor-unit lane.
///
/// The hardware answer is read once, as MLX 0.32.2's `is_nax_available` decides it: macOS 26.2 or
/// later, and a GPU architecture (`applegpu_g17s` on an M5 Max) of generation
/// 17 or later, 18 for the phone class `p`. `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`
/// (read on every call, as Python reads it) makes a NAX Mac take the path an
/// M1 to M4 takes.
#[must_use]
pub fn tensor_units() -> bool {
    static HARDWARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced_off = std::env::var("MTPLX_FORCE_GPU_FAMILY_FALLBACK").is_ok_and(|raw| {
        matches!(
            raw.trim().to_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    });
    !forced_off
        && *HARDWARE.get_or_init(|| {
            let architecture =
                mlx_rs::Device::gpu()
                    .info()
                    .ok()
                    .and_then(|info| match info.get("architecture") {
                        Some(mlx_rs::DeviceInfoValue::String(arch)) => Some(arch.clone()),
                        _ => None,
                    });
            let macos = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "kern.osproductversion"])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
            nax_platform(macos.as_deref(), architecture.as_deref())
        })
}

/// `nax_available_for_platform`: the pure parser behind [`tensor_units`].
/// Unknown formats fail closed.
fn nax_platform(macos: Option<&str>, architecture: Option<&str>) -> bool {
    let version = macos.and_then(|text| {
        let mut parts = text.trim().split('.');
        let major: u32 = parts.next()?.parse().ok()?;
        let digits: String = parts
            .next()?
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        Some((major, digits.parse::<u32>().ok()?))
    });
    if version.is_none_or(|version| version < (26, 2)) {
        return false;
    }
    let Some(arch) = architecture.map(str::to_lowercase) else {
        return false;
    };
    let bytes = arch.as_bytes();
    let [.., tens, ones, class] = bytes else {
        return false;
    };
    if !(tens.is_ascii_digit() && ones.is_ascii_digit() && b"pgsd".contains(class)) {
        return false;
    }
    let generation = u32::from(tens - b'0') * 10 + u32::from(ones - b'0');
    generation >= if *class == b'p' { 18 } else { 17 }
}

#[cfg(test)]
mod tests {
    use super::narrow;

    /// The cases of Python's `nax_available_for_platform` tests: the macOS
    /// floor, the generation per device class, and unknown formats.
    #[test]
    fn the_nax_parser_follows_mlx() {
        use super::nax_platform;
        assert!(nax_platform(Some("26.2"), Some("applegpu_g17s")));
        assert!(nax_platform(Some("27.2.1"), Some("applegpu_g17s")));
        assert!(nax_platform(Some("26.3"), Some("applegpu_g18d")));
        assert!(nax_platform(Some("26.2"), Some("applegpu_g18p")));
        assert!(!nax_platform(Some("26.1"), Some("applegpu_g17s")));
        assert!(!nax_platform(Some("15.6"), Some("applegpu_g17s")));
        assert!(!nax_platform(Some("26.2"), Some("applegpu_g16s")));
        assert!(!nax_platform(Some("26.2"), Some("applegpu_g17p")));
        assert!(!nax_platform(Some("26.2"), Some("applegpu_g15x")));
        assert!(!nax_platform(Some("27"), Some("applegpu_g17s")));
        assert!(!nax_platform(None, Some("applegpu_g17s")));
        assert!(!nax_platform(Some("26.2"), None));
        assert!(!nax_platform(Some("26.2"), Some("g7")));
    }

    #[test]
    fn narrow_matches_numpy_float32() {
        // numpy.float32(x).view(uint32) for the constants the model uses.
        let cases: [(f64, u32); 6] = [
            (1e-6, 0x3586_37bd),
            (128_f64.powf(-0.5), 0x3db5_04f3),
            (0.0625, 0x3d80_0000),
            (2048_f64.sqrt(), 0x4235_04f3),
            (0.1, 0x3dcc_cccd),
            (1e7, 0x4b18_9680),
        ];
        for (value, bits) in cases {
            assert_eq!(narrow(value).to_bits(), bits, "{value}");
        }
    }
}
