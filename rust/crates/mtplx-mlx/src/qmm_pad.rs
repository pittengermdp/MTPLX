//! Phase 5 item 11 (study row 14): a stock `quantized_matmul` of 6 to 12
//! rows padded with zero rows to 16, where MLX would run `qmv_wide` and 16
//! rows reach its `qmm`.
//!
//! MLX 0.32.2 (and 0.32.4) picks the kernel of a transposed
//! `quantized_matmul` by its row count M against `get_qmv_batch_limit(K, N)`:
//! below the limit `qmv_wide` (affine, Apple GPU generation 15 and later),
//! from it `qmm`. On a tensor-unit GPU (M5 class, generation 17, not the
//! two-die `d` class) the limit is 33 where K and N are both at most 2,048,
//! 25 where both are at most 4,096, and 13 otherwise. The study measured
//! `qmv_wide` slower than a 16-row `qmm` at 6 to 12 rows of a wide
//! projection: the 248,320-row vocabulary head at 8 rows 1.95 → 1.47 ms
//! padded, and at 11–12 rows 3.5 → 1.6 ms. Below 6 rows `qmv_wide` is
//! faster, and where the limit is above 16 padding keeps `qmv_wide` and only
//! costs (the study's `o_proj`), so the lane pads only rows in `6..limit`
//! with a limit of 16 or less. On M5 with this MLX the pad pays only on the
//! vocabulary head at 9 to 12 rows (p25 1.71–2.21 → 1.49–1.50 ms); the
//! 8,192-wide trunk projections and the block drafter's MLP and `fc` get
//! 18–46% slower padded, and block-8 decoding slower end to end, so the lane
//! is off by default (port plan, phase 5 item 11).
//!
//! Every output row is still computed from its own input row alone, so the
//! zero rows change nothing but the kernel; `qmm` accumulates in another
//! order than `qmv_wide`, so a padded call can round a few outputs to the
//! neighbouring value (class C). Row-stable forwards never reach it: they
//! run one-row arithmetic (`row_stable`), so greedy verify keeps its bits.
//!
//! `MTPLX_QMM_PAD16` turns the lane on (`1`, `true`, `yes`, `on`) or off
//! (`0`, `false`, `no`, `off`), read once; unset, it is off. [`QmmPad16`]
//! overrides it on one thread, for tools that run both arms in one process.

use std::cell::Cell;
use std::sync::LazyLock;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_rs::Array;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::pad;
use mlx_rs::{Device, DeviceInfoValue};

use crate::Result;

/// The environment switch of the lane.
pub const SWITCH: &str = "MTPLX_QMM_PAD16";

/// The row count a call is padded to.
pub const PAD_ROWS: i32 = 16;

/// The fewest rows the lane pads: at 5 rows `qmv_wide` beat the padded call
/// on M5 (the vocabulary head 1.27 against 1.44 ms).
pub const MIN_ROWS: i32 = 6;

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// [`SWITCH`], read once: `Some(on)` when set and not empty.
static SWITCH_VALUE: LazyLock<Option<bool>> =
    LazyLock::new(|| parse_switch(std::env::var(SWITCH).ok().as_deref()));

/// Calls the lane padded in this process.
static PADDED_CALLS: AtomicU64 = AtomicU64::new(0);

/// A switch value: `None` when unset or empty, else off for `0`, `false`,
/// `no` or `off` (any case) and on for anything else.
fn parse_switch(raw: Option<&str>) -> Option<bool> {
    let raw = raw?.trim().to_ascii_lowercase();
    (!raw.is_empty()).then(|| !["0", "false", "no", "off"].contains(&raw.as_str()))
}

/// A thread's choice of the lane, in place of [`SWITCH`].
///
/// While the guard is alive on this thread, it decides whether a stock
/// `quantized_matmul` may be padded. Only graph building reads it, so a
/// guard must cover the forward call.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct QmmPad16 {
    previous: Option<bool>,
}

impl QmmPad16 {
    /// Pad where this GPU's rule allows it (`true`) or never (`false`) until
    /// the guard drops.
    pub fn force(on: bool) -> Self {
        Self {
            previous: FORCED.replace(Some(on)),
        }
    }

    /// Whether the lane is on for this thread: the guard's choice, else the
    /// switch, else off.
    #[must_use]
    pub fn enabled() -> bool {
        FORCED.get().or(*SWITCH_VALUE).unwrap_or(false)
    }

    /// How many calls the lane has padded in this process.
    #[must_use]
    pub fn padded_calls() -> u64 {
        PADDED_CALLS.load(Ordering::Relaxed)
    }
}

impl Drop for QmmPad16 {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// An Apple GPU as MLX names it (`applegpu_g17s`): its generation and its
/// class letter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuArchitecture {
    /// The generation: the two digits before the class.
    pub generation: u32,
    /// The class letter (`s`, `c`, `d`, `p`, ...).
    pub class: u8,
}

impl GpuArchitecture {
    /// Parse MLX's architecture name; `None` for an unknown format.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        let [.., tens, ones, class] = name.as_bytes() else {
            return None;
        };
        if !(tens.is_ascii_digit() && ones.is_ascii_digit() && class.is_ascii_lowercase()) {
            return None;
        }
        Some(Self {
            generation: u32::from(tens - b'0') * 10 + u32::from(ones - b'0'),
            class: *class,
        })
    }

    /// This Mac's GPU, read once.
    #[must_use]
    pub fn current() -> Option<Self> {
        static CURRENT: OnceLock<Option<GpuArchitecture>> = OnceLock::new();
        *CURRENT.get_or_init(|| {
            let info = Device::gpu().info().ok()?;
            match info.get("architecture") {
                Some(DeviceInfoValue::String(name)) => Self::parse(name),
                _ => None,
            }
        })
    }

    /// MLX's `get_qmv_batch_limit(K, N)` on a tensor-unit GPU (generation
    /// 17 or later): the first row count of a transposed `quantized_matmul`
    /// that runs `qmm`. `None` on an older generation, where the lane does
    /// not act: generations 15 and 16 (M3, M4) also switch wide shapes at 13
    /// rows, but nobody has timed the pad there, and generations 13 and 14
    /// (M1, M2) already run `qmm` from 6 rows on wide shapes (12 on a
    /// two-die Ultra).
    #[must_use]
    pub fn qmm_from_rows(self, k: i32, n: i32) -> Option<i32> {
        if self.generation < 17 {
            return None;
        }
        let small = k <= 2048 && n <= 2048;
        let middle = k <= 4096 && n <= 4096;
        // A two-die GPU falls through to MLX's generation-13 table.
        Some(match (self.class == b'd', small, middle) {
            (false, true, _) => 33,
            (false, false, true) => 25,
            (false, false, false) => 13,
            (true, true, _) => 32,
            (true, false, true) => 18,
            (true, false, false) => 12,
        })
    }
}

/// The rows a stock call of `rows` rows of a `[n, k]` projection is padded
/// to on `gpu`, or `None` to leave it: from [`MIN_ROWS`] up to MLX's `qmm`
/// limit, when 16 rows reach `qmm`, and past `qmv_quad`'s inner widths of
/// 64 and 128.
#[must_use]
pub fn padded_rows(rows: i32, k: i32, n: i32, gpu: GpuArchitecture) -> Option<i32> {
    if rows < MIN_ROWS || k <= 128 {
        return None;
    }
    let limit = gpu.qmm_from_rows(k, n)?;
    (rows < limit && limit <= PAD_ROWS).then_some(PAD_ROWS)
}

/// The rows this thread pads a stock call of `rows` rows of a `[n, k]`
/// projection to: [`padded_rows`] on this Mac's GPU while the lane is on and
/// the route gate ([`crate::tensor_units`]) says the GPU has tensor units.
fn wanted(rows: i32, k: i32, n: i32) -> Option<i32> {
    if !(MIN_ROWS..PAD_ROWS).contains(&rows) || !QmmPad16::enabled() || !crate::tensor_units() {
        return None;
    }
    padded_rows(rows, k, n, GpuArchitecture::current()?)
}

/// `call` of `x` (`[.., k]`, the stock call of a projection with `n` outputs)
/// on its rows padded with zero rows where [`padded_rows`] asks for it, the
/// padded rows dropped after; `None` where the lane leaves the call alone.
pub(crate) fn padded(
    x: &Array,
    n: i32,
    call: impl Fn(&Array) -> Result<Array>,
) -> Result<Option<Array>> {
    let shape = x.shape();
    let Some((&k, lead)) = shape.split_last() else {
        return Ok(None);
    };
    let rows: i32 = lead.iter().product();
    let Some(to) = wanted(rows, k, n) else {
        return Ok(None);
    };
    Ok(Some(pad_call(x, to, n, call)?))
}

/// `call` of `x`'s rows padded to `to`, the first rows kept, in `x`'s
/// leading shape with `n` last.
fn pad_call(x: &Array, to: i32, n: i32, call: impl Fn(&Array) -> Result<Array>) -> Result<Array> {
    let shape = x.shape();
    let (&k, lead) = shape
        .split_last()
        .ok_or_else(|| crate::Error::Format("a projection input needs a feature axis".into()))?;
    let rows: i32 = lead.iter().product();
    let flat = x.reshape(&[rows, k])?;
    let widths = [(0, to - rows), (0, 0)];
    let out = call(&pad(&flat, &widths[..], None, None)?)?.index(..rows);
    PADDED_CALLS.fetch_add(1, Ordering::Relaxed);
    let mut out_shape = lead.to_vec();
    out_shape.push(n);
    Ok(out.reshape(&out_shape)?)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use mlx_rs::ops::indexing::IndexOp;
    use mlx_rs::ops::{
        QuantizationMode, QuantizeOptions, abs, concatenate, max, pad, quantize, subtract,
    };
    use mlx_rs::transforms::eval;
    use mlx_rs::{Array, Dtype, random};

    use super::{
        GpuArchitecture, MIN_ROWS, PAD_ROWS, QmmPad16, pad_call, padded_rows, parse_switch,
    };
    use crate::{Error, QuantizedLinear, Result, RowStable, tensor_unit_hardware};

    /// Held by the tests that pad or count padded calls: the count is one
    /// for the process, and tests run on threads of their own.
    static COUNTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const M5: GpuArchitecture = GpuArchitecture {
        generation: 17,
        class: b's',
    };

    fn bf16_normal(shape: &[i32], seed: u64, scale: f32) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?
            .multiply(Array::from_f32(scale))?
            .as_dtype(Dtype::Bfloat16)?)
    }

    /// An affine projection `[out, inputs]` with bf16 scales, as the packs
    /// store them.
    fn projection(out: i32, inputs: i32, bits: i32, seed: u64) -> Result<QuantizedLinear> {
        let (weight, scales, biases) = quantize(
            bf16_normal(&[out, inputs], seed, 0.02)?,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(bits),
            },
        )?;
        let linear = QuantizedLinear {
            weight,
            scales,
            biases: biases.ok_or_else(|| Error::Format("affine biases".into()))?,
            group_size: 64,
            bits,
        };
        eval([&linear.weight, &linear.scales, &linear.biases])?;
        Ok(linear)
    }

    /// The bits of a bf16 array as `u16`, for exact comparison.
    fn bits(a: &Array) -> Result<Array> {
        Ok(a.view_dtype(Dtype::Uint16)?)
    }

    #[test]
    fn parses_mlx_architecture_names() {
        assert_eq!(GpuArchitecture::parse("applegpu_g17s"), Some(M5));
        assert_eq!(
            GpuArchitecture::parse("applegpu_g14d"),
            Some(GpuArchitecture {
                generation: 14,
                class: b'd'
            })
        );
        assert_eq!(GpuArchitecture::parse("g17"), None);
        assert_eq!(GpuArchitecture::parse(""), None);
    }

    /// The rule on the port's projections: the wide ones (K or N past 4,096)
    /// pad 6 to 12 rows on M5; the rest never pad.
    #[test]
    fn pads_only_wide_projections_at_six_to_twelve_rows_on_m5() {
        let wide = [
            (2048, 248_320), // the vocabulary head
            (2048, 8192),    // attention q_proj with its gate; GDN in_proj_qkv
            (2048, 6144),    // the block drafter's gate and up projections
            (6144, 2048),    // its down projection
            (10_240, 2048),  // its tap projection fc
        ];
        for (k, n) in wide {
            for rows in 1..=32 {
                let expected = (MIN_ROWS..=12).contains(&rows).then_some(PAD_ROWS);
                assert_eq!(padded_rows(rows, k, n, M5), expected, "{k}x{n} at {rows}");
            }
        }
        let narrow = [
            (2048, 4096), // GDN in_proj_z: limit 25
            (4096, 2048), // o_proj and GDN out_proj
            (2048, 2048), // the drafter's q_proj and o_proj: limit 33
            (2048, 512),  // k/v, the shared expert
            (128, 8192),  // qmv_quad's width
        ];
        for (k, n) in narrow {
            for rows in 1..=32 {
                assert_eq!(padded_rows(rows, k, n, M5), None, "{k}x{n} at {rows}");
            }
        }
    }

    /// A two-die tensor-unit GPU takes MLX's other table: wide projections
    /// reach `qmm` at 12 rows, middle ones at 18, which 16 rows do not.
    #[test]
    fn follows_the_two_die_table_and_skips_older_gpus() {
        let ultra = GpuArchitecture {
            generation: 17,
            class: b'd',
        };
        assert_eq!(padded_rows(11, 2048, 8192, ultra), Some(PAD_ROWS));
        assert_eq!(padded_rows(12, 2048, 8192, ultra), None);
        assert_eq!(padded_rows(8, 2048, 4096, ultra), None);
        for generation in [13, 14, 15, 16] {
            for class in *b"scdg" {
                let gpu = GpuArchitecture { generation, class };
                assert_eq!(padded_rows(8, 2048, 248_320, gpu), None, "{gpu:?}");
            }
        }
    }

    #[test]
    fn switch_values_and_guards() {
        assert_eq!(parse_switch(None), None);
        assert_eq!(parse_switch(Some(" ")), None);
        for on in ["1", "true", "YES", "on"] {
            assert_eq!(parse_switch(Some(on)), Some(true), "{on}");
        }
        for off in ["0", "false", "No", "OFF"] {
            assert_eq!(parse_switch(Some(off)), Some(false), "{off}");
        }
        let unset = QmmPad16::enabled();
        {
            let _on = QmmPad16::force(true);
            assert!(QmmPad16::enabled());
            {
                let _off = QmmPad16::force(false);
                assert!(!QmmPad16::enabled());
            }
            assert!(QmmPad16::enabled());
        }
        assert_eq!(QmmPad16::enabled(), unset);
    }

    /// Padding changes the kernel and nothing else: each kept row has the
    /// bits of the same row of a 16-row call over the rows padded by hand,
    /// in `[1, rows, K]` and `[rows, 1, K]` layouts.
    #[test]
    fn padded_rows_equal_a_sixteen_row_call() -> Result<()> {
        let _counting = COUNTING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let linear = projection(8192, 2048, 8, 31)?;
        for rows in [6, 8, 12] {
            let x = bf16_normal(&[1, rows, 2048], 32 + u64::try_from(rows).unwrap_or(0), 1.0)?;
            let padded = pad_call(&x, PAD_ROWS, 8192, |rows| linear.forward(rows))?;
            assert_eq!(padded.shape(), &[1, rows, 8192]);
            let by_hand = pad(
                &x.reshape(&[rows, 2048])?,
                &[(0, PAD_ROWS - rows), (0, 0)][..],
                None,
                None,
            )?;
            let sixteen = linear.forward(&by_hand)?.index(..rows);
            assert!(bits(&padded.reshape(&[rows, 8192])?)?.eq_exact(&bits(&sixteen)?)?);
            let lanes = pad_call(&x.reshape(&[rows, 1, 2048])?, PAD_ROWS, 8192, |rows| {
                linear.forward(rows)
            })?;
            assert_eq!(lanes.shape(), &[rows, 1, 8192]);
            assert!(bits(&lanes.reshape(&[rows, 8192])?)?.eq_exact(&bits(&sixteen)?)?);
        }
        Ok(())
    }

    /// Through `QuantizedLinear::forward`: on a tensor-unit GPU with the lane
    /// forced on, an 8-row call of a wide projection is padded and lands
    /// within a rounding step of the plain call; a 5-row call, a narrow
    /// projection and every call with the lane off give the plain bits.
    #[test]
    fn forward_pads_where_the_rule_says() -> Result<()> {
        let _counting = COUNTING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let wide = projection(8192, 2048, 8, 41)?;
        let narrow = projection(2048, 4096, 8, 42)?;
        let x8 = bf16_normal(&[1, 8, 2048], 43, 1.0)?;
        let x5 = bf16_normal(&[1, 5, 2048], 44, 1.0)?;
        let x8_narrow = bf16_normal(&[1, 8, 4096], 45, 1.0)?;
        let plain = {
            let _off = QmmPad16::force(false);
            [
                wide.forward(&x8)?,
                wide.forward(&x5)?,
                narrow.forward(&x8_narrow)?,
            ]
        };
        let before = QmmPad16::padded_calls();
        let on = {
            let _on = QmmPad16::force(true);
            [
                wide.forward(&x8)?,
                wide.forward(&x5)?,
                narrow.forward(&x8_narrow)?,
            ]
        };
        eval(plain.iter().chain(on.iter()))?;
        let padded = QmmPad16::padded_calls() - before;
        assert!(
            bits(&on[1])?.eq_exact(&bits(&plain[1])?)?,
            "5 rows are left alone"
        );
        assert!(
            bits(&on[2])?.eq_exact(&bits(&plain[2])?)?,
            "a narrow projection is left alone"
        );
        if crate::tensor_units() {
            assert_eq!(padded, 1);
            // Class C: other kernel, other rounding, but only by a rounding step.
            let worst = max(
                &abs(&subtract(
                    &on[0].as_dtype(Dtype::Float32)?,
                    &plain[0].as_dtype(Dtype::Float32)?,
                )?)?,
                None,
            )?;
            let scale = max(&abs(&plain[0].as_dtype(Dtype::Float32)?)?, None)?;
            eval([&worst, &scale])?;
            let (worst, scale) = (worst.as_slice::<f32>()[0], scale.as_slice::<f32>()[0]);
            assert!(
                worst <= scale / 64.0,
                "max |d| {worst} against max |y| {scale}"
            );
        } else {
            assert_eq!(padded, 0);
            assert!(bits(&on[0])?.eq_exact(&bits(&plain[0])?)?);
        }
        Ok(())
    }

    /// Row-stable forwards keep their one-row bits with the lane on: their
    /// rows never reach a multi-row `quantized_matmul`.
    #[test]
    fn row_stable_rows_are_never_padded() -> Result<()> {
        let _counting = COUNTING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let linear = projection(8192, 2048, 8, 51)?;
        let x = bf16_normal(&[1, 8, 2048], 52, 1.0)?;
        let one_row = (0..8)
            .map(|row| linear.forward(&x.index((.., row..row + 1))))
            .collect::<Result<Vec<_>>>()?;
        let expected = concatenate(&one_row.iter().collect::<Vec<_>>(), 1)?;
        let before = QmmPad16::padded_calls();
        let stable = {
            let _on = QmmPad16::force(true);
            let _row_stable = RowStable::enter();
            linear.forward(&x)?
        };
        eval([&stable, &expected])?;
        assert_eq!(QmmPad16::padded_calls(), before);
        assert!(bits(&stable)?.eq_exact(&bits(&expected)?)?);
        Ok(())
    }

    /// Minimum and 25th-percentile milliseconds of `f`, evaluated, over
    /// `iterations` after a warm-up.
    fn time(iterations: usize, f: &dyn Fn() -> Result<Array>) -> Result<(f64, f64)> {
        for _ in 0..5 {
            f()?.eval()?;
        }
        let mut ms = (0..iterations)
            .map(|_| {
                let t = Instant::now();
                f()?.eval()?;
                Ok(t.elapsed().as_secs_f64() * 1e3)
            })
            .collect::<Result<Vec<f64>>>()?;
        ms.sort_by(f64::total_cmp);
        Ok((ms[0], ms[ms.len() / 4]))
    }

    /// Per-op timing on this Mac: each of the port's projection shapes at 5
    /// to 13 rows, in bf16 (the M5 packs) and fp16 (MP-M2's pack), plain and
    /// padded to 16 (forced, whatever the rule says).
    /// `cargo test --release -p mtplx-mlx qmm_pad::tests::timing --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "timing; run on a quiet Mac"]
    fn timing() -> Result<()> {
        let shapes = [
            ("lm_head q8", 248_320, 2048, 8),
            ("q_proj/in_proj_qkv q8", 8192, 2048, 8),
            ("in_proj_z q8", 4096, 2048, 8),
            ("o_proj q8", 2048, 4096, 8),
            ("drafter gate/up q4", 6144, 2048, 4),
            ("drafter down q4", 2048, 6144, 4),
            ("drafter fc q4", 2048, 10_240, 4),
        ];
        println!(
            "gpu {:?}, tensor units {}",
            GpuArchitecture::current(),
            tensor_unit_hardware()
        );
        println!("| shape | dtype | rows | plain min / p25 ms | padded min / p25 ms | rule pads |");
        println!("|---|---|---:|---|---|---|");
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (seed, (name, n, k, bits)) in (60u64..).zip(shapes) {
                time_shape(dtype, name, (n, k, bits), seed)?;
            }
        }
        Ok(())
    }

    /// One row of [`timing`] per row count from 5 to 13 for one shape.
    fn time_shape(
        dtype: Dtype,
        name: &str,
        (n, k, bits): (i32, i32, i32),
        seed: u64,
    ) -> Result<()> {
        let linear = projection(n, k, bits, seed)?;
        let linear = QuantizedLinear {
            scales: linear.scales.as_dtype(dtype)?,
            biases: linear.biases.as_dtype(dtype)?,
            ..linear
        };
        eval([&linear.scales, &linear.biases])?;
        let iterations = if n > 100_000 { 60 } else { 200 };
        for rows in 5..=13 {
            let x = bf16_normal(
                &[1, rows, k],
                seed * 100 + u64::try_from(rows).unwrap_or(0),
                1.0,
            )?
            .as_dtype(dtype)?;
            x.eval()?;
            let (plain_min, plain_p25) = time(iterations, &|| {
                let _off = QmmPad16::force(false);
                linear.forward(&x)
            })?;
            let (pad_min, pad_p25) = time(iterations, &|| {
                pad_call(&x, PAD_ROWS, n, |rows| {
                    let _off = QmmPad16::force(false);
                    linear.forward(rows)
                })
            })?;
            let pads = GpuArchitecture::current()
                .and_then(|gpu| padded_rows(rows, k, n, gpu))
                .is_some();
            println!(
                "| {name} | {dtype:?} | {rows} | {plain_min:.3} / {plain_p25:.3} | {pad_min:.3} / {pad_p25:.3} | {} |",
                if pads { "yes" } else { "" }
            );
        }
        Ok(())
    }
}
