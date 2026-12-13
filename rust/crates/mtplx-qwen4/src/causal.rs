//! MLX's `mask="causal"` for the dense attention of several query rows, in
//! place of the boolean `tpos <= qpos` array (phase 5 item 9 of the port plan;
//! the optimization study, section 4.2).
//!
//! Python's Qwen4 dense exit spells a causal mask as that array, and so does
//! the port. MLX's `causal` is the same mask, aligned lower-right: row `r` of
//! `q_len` rows sees the keys up to `kv_len - q_len + r`. Where the two differ
//! is the kernel MLX picks:
//! - On a GPU with tensor units (M5), MLX 0.32.2 serves `causal` at head dim
//!   256 with its NAX attention kernel from 1,024 rows: 1.5–2.6× faster at
//!   prefill widths, but `rms_rel` 4e-3 from the array's result. Below that
//!   both spellings take the same kernels. Between 5 and 15 rows Python's
//!   pad16 rule (`_sdpa_causal_maybe_pad16`) left-pads the queries to 16
//!   rows, which the study measured faster at 8 rows (−0.3 to −0.9 ms a
//!   verify step). At 2 to 4 rows `causal` gives the array's bits and is
//!   slower.
//! - Elsewhere (M2) `causal` gives the array's bits at every shape. It is
//!   faster at 2 to 4 rows only (3 rows: 187 to 130 µs a layer).
//!
//! `MTPLX_QWEN4_CAUSAL_SDPA` turns it on (`1`, `true`, `yes` or `on`; off
//! otherwise, and when unset) where it was measured faster: from 5 rows on a
//! tensor-unit GPU and at 2 to 4 rows on others. Every other call keeps the
//! array. Whether the GPU has tensor units is [`mtplx_mlx::tensor_units`]'s
//! answer, so `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` takes the other GPUs' rule.
//! `MTPLX_QWEN4_SDPA_PAD16` (Python's switch, on unless `0`, `false`, `no` or
//! `off`) keeps or drops the padding.
//!
//! Python's production never reaches either spelling for Qwen4: its dense exit
//! passes the array, and the pad16 helper acts only on the string
//! `"causal"`. Turning this on therefore moves the port off Python's tokens
//! on M5, within the KL and greedy gate the plan records. Callers ask only
//! for plain causal masks: a QSA selection or a row-stable verify row keeps
//! its own mask.

use std::cell::Cell;
use std::sync::LazyLock;

use mtplx_mlx::mlx_rs::fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::pad;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::tensor_units;

use crate::Result;

/// The query rows Python's pad16 rule pads to.
const PAD_ROWS: i32 = 16;

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `MTPLX_QWEN4_CAUSAL_SDPA`, read once: on only when set to `1`, `true`,
/// `yes` or `on`.
static SWITCH: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("MTPLX_QWEN4_CAUSAL_SDPA").is_ok_and(|raw| {
        ["1", "true", "yes", "on"].contains(&raw.trim().to_ascii_lowercase().as_str())
    })
});

/// `MTPLX_QWEN4_SDPA_PAD16`, read once as Python reads it: on unless `0`,
/// `false`, `no` or `off`.
static PAD16: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("MTPLX_QWEN4_SDPA_PAD16").map_or(true, |raw| {
        !["0", "false", "no", "off"].contains(&raw.trim().to_ascii_lowercase().as_str())
    })
});

/// A thread's choice of `causal`, in place of `MTPLX_QWEN4_CAUSAL_SDPA`.
///
/// While the guard is alive on this thread, it decides whether dense
/// attention may take `causal`: for tools that run both spellings in one
/// process (`mtplx-rs kl`). Only graph building reads it, so a guard must
/// cover the forward call.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct CausalSdpa {
    previous: Option<bool>,
}

impl CausalSdpa {
    /// Take `causal` where this GPU's rule allows it (`true`) or never
    /// (`false`) until the guard drops.
    pub fn force(on: bool) -> Self {
        Self {
            previous: FORCED.replace(Some(on)),
        }
    }

    /// Whether dense attention on this thread may take `causal`: the guard's
    /// choice, else the switch.
    #[must_use]
    pub fn enabled() -> bool {
        FORCED.get().unwrap_or(*SWITCH)
    }
}

impl Drop for CausalSdpa {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// The `causal` spelling of one dense attention call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Causal {
    /// `mask="causal"` as it stands.
    Plain,
    /// Python's pad16: the queries left-padded with zero rows to 16, the
    /// padded call's last rows kept. Row `r` of the padded call sees keys up
    /// to `kv_len - 16 + r`, so live row `i` (at `16 - rows + i`) keeps its
    /// own `kv_len - rows + i`; no key or value moves.
    Pad16,
}

impl Causal {
    /// The spelling for `rows` query rows over `kv_len` keys of `head_dim`
    /// in `dtype`, on a tensor-unit GPU (`tensor_units`) or not, with
    /// Python's pad16 switch `pad16`; `None` keeps the boolean array.
    ///
    /// The pad16 conditions are Python's: 5 to 15 rows, at least 16 keys,
    /// heads of 256 in bf16 or fp16, a tensor-unit GPU. Python also pads 2
    /// to 4 rows up to 4,096 keys, but on a tensor-unit GPU those rows keep
    /// the array here, which the study measured faster than either `causal`
    /// spelling (3 rows after 1,021 cached keys: 42 µs, against 51 unpadded
    /// and 60 padded).
    pub(crate) fn rule(
        rows: i32,
        kv_len: i32,
        dtype: Dtype,
        head_dim: i32,
        tensor_units: bool,
        pad16: bool,
    ) -> Option<Self> {
        if rows < 2 {
            return None;
        }
        if !tensor_units {
            return (rows <= 4).then_some(Self::Plain);
        }
        if rows < 5 {
            return None;
        }
        let padded = pad16
            && rows < PAD_ROWS
            && kv_len >= PAD_ROWS
            && head_dim == 256
            && matches!(dtype, Dtype::Bfloat16 | Dtype::Float16);
        Some(if padded { Self::Pad16 } else { Self::Plain })
    }

    /// The spelling the dense attention of `q` (`[B, heads, rows,
    /// head_dim]`, the positions `start..start + rows`) over `kv_len` keys
    /// takes on this thread and GPU, or `None` for the boolean array: always
    /// `None` while [`CausalSdpa::enabled`] is off, for one row (a decode
    /// step needs no mask), and when the keys are not exactly the rows'
    /// history (`causal`'s lower-right alignment would then shift the mask).
    pub(crate) fn wanted(q: &Array, start: i32, kv_len: i32) -> Option<Self> {
        let shape = q.shape();
        let (rows, head_dim) = (shape[2], shape[3]);
        if !CausalSdpa::enabled() || rows < 2 || kv_len != start + rows {
            return None;
        }
        Self::rule(rows, kv_len, q.dtype(), head_dim, tensor_units(), *PAD16)
    }

    /// The attention of `q` over `keys` and `values` under `causal`, in
    /// this spelling.
    pub(crate) fn attend(
        self,
        q: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
    ) -> Result<Array> {
        let causal = |queries: &Array| {
            scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale,
                ScaledDotProductAttentionMask::Causal,
                None,
            )
        };
        Ok(match self {
            Self::Plain => causal(q)?,
            Self::Pad16 => {
                let pad_rows = PAD_ROWS - q.shape()[2];
                let widths = [(0, 0), (0, 0), (pad_rows, 0), (0, 0)];
                causal(&pad(q, &widths[..], None, None)?)?.index((.., .., pad_rows..))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Causal, CausalSdpa, PAD_ROWS};
    use crate::Result;
    use mtplx_mlx::mlx_rs::fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention};
    use mtplx_mlx::mlx_rs::ops::{arange, le, sqrt, square, sum};
    use mtplx_mlx::mlx_rs::{Array, Dtype, random};
    use mtplx_mlx::{tensor_unit_hardware, tensor_units};

    /// The pack's attention geometry: 16 query heads over 2 key heads of 256.
    const HEADS: i32 = 16;
    const KV_HEADS: i32 = 2;
    const HEAD_DIM: i32 = 256;
    /// The study's bound on `causal`'s difference from the array on M5.
    const RMS_REL: f32 = 4e-3;

    fn normal(shape: &[i32], dtype: Dtype, seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(dtype)?)
    }

    /// Queries for `rows` rows at `start` and keys and values for the
    /// `start + rows` positions they see.
    fn inputs(rows: i32, start: i32, dtype: Dtype, seed: u64) -> Result<(Array, Array, Array)> {
        let total = start + rows;
        Ok((
            normal(&[1, HEADS, rows, HEAD_DIM], dtype, seed)?,
            normal(&[1, KV_HEADS, total, HEAD_DIM], dtype, seed + 1)?,
            normal(&[1, KV_HEADS, total, HEAD_DIM], dtype, seed + 2)?,
        ))
    }

    /// The port's array spelling (`attention::Attention::attend`'s dense
    /// arm): `tpos <= qpos`.
    fn masked(q: &Array, keys: &Array, values: &Array, start: i32) -> Result<Array> {
        let rows = q.shape()[2];
        let total = keys.shape()[2];
        let qpos = arange::<_, i32>(start, start + rows, 1)?.expand_dims(-1)?;
        let tpos = arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
        let mask = le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?;
        Ok(scaled_dot_product_attention(
            q,
            keys,
            values,
            scale(),
            ScaledDotProductAttentionMask::Array(&mask),
            None,
        )?)
    }

    fn scale() -> f32 {
        1.0 / 16.0
    }

    /// `||got - want|| / ||want||` in float32.
    fn rms_rel(got: &Array, want: &Array) -> Result<f32> {
        let got = got.as_dtype(Dtype::Float32)?;
        let want = want.as_dtype(Dtype::Float32)?;
        let diff = sqrt(sum(square(got.subtract(&want)?)?, None)?)?;
        let norm = sqrt(sum(square(&want)?, None)?)?;
        Ok(diff.divide(&norm)?.item_exact::<f32>())
    }

    /// Off unless forced on; the guard restores the previous choice.
    #[test]
    fn the_guard_overrides_the_switch_and_restores_it() {
        let before = CausalSdpa::enabled();
        {
            let _on = CausalSdpa::force(true);
            assert!(CausalSdpa::enabled());
            {
                let _off = CausalSdpa::force(false);
                assert!(!CausalSdpa::enabled());
            }
            assert!(
                CausalSdpa::enabled(),
                "an inner guard restores the outer one"
            );
        }
        assert_eq!(CausalSdpa::enabled(), before);
    }

    /// The per-GPU rule: tensor-unit GPUs from 5 rows (padded from 5 to 15
    /// when Python would pad), other GPUs at 2 to 4 rows, the array
    /// everywhere else.
    #[test]
    fn the_rule_takes_causal_only_where_it_was_measured_faster() {
        let bf16 = Dtype::Bfloat16;
        let nax = |rows, kv| Causal::rule(rows, kv, bf16, 256, true, true);
        let other = |rows, kv| Causal::rule(rows, kv, bf16, 256, false, true);
        for (counts, with_units, without) in [
            (0..=1, None, None),
            (2..=4, None, Some(Causal::Plain)),
            (5..=PAD_ROWS - 1, Some(Causal::Pad16), None),
            (PAD_ROWS..=4096, Some(Causal::Plain), None),
        ] {
            for rows in counts {
                assert_eq!(nax(rows, 2048), with_units, "{rows} rows, tensor units");
                assert_eq!(other(rows, 2048), without, "{rows} rows");
            }
        }
        // Python's pad16 guards: at least 16 keys, heads of 256, bf16 or
        // fp16, and its switch.
        assert_eq!(nax(8, 15), Some(Causal::Plain));
        assert_eq!(nax(8, 16), Some(Causal::Pad16));
        assert_eq!(
            Causal::rule(8, 2048, bf16, 128, true, true),
            Some(Causal::Plain)
        );
        assert_eq!(
            Causal::rule(8, 2048, Dtype::Float16, 256, true, true),
            Some(Causal::Pad16)
        );
        assert_eq!(
            Causal::rule(8, 2048, Dtype::Float32, 256, true, true),
            Some(Causal::Plain)
        );
        assert_eq!(
            Causal::rule(8, 2048, bf16, 256, true, false),
            Some(Causal::Plain)
        );
    }

    /// Off, or with keys that are not the rows' history, the array stays.
    #[test]
    fn wanted_keeps_the_array_when_off_or_misaligned() -> Result<()> {
        let q = normal(&[1, HEADS, 64, HEAD_DIM], Dtype::Bfloat16, 1)?;
        {
            let _off = CausalSdpa::force(false);
            assert_eq!(Causal::wanted(&q, 0, 64), None);
        }
        let _on = CausalSdpa::force(true);
        assert_eq!(
            Causal::wanted(&q, 0, 65),
            None,
            "keys past the rows' history"
        );
        assert_eq!(Causal::wanted(&q, 1, 64), None, "keys short of it");
        let expected = tensor_units().then_some(Causal::Plain);
        assert_eq!(Causal::wanted(&q, 0, 64), expected);
        Ok(())
    }

    /// `causal` against the array at prefill widths (offset 0 and past it)
    /// and at verify widths, padded and not, in bf16 (M5's pack) and fp16
    /// (M2's). Bit for bit where both spellings take the same kernel: every
    /// unpadded shape on a GPU without tensor units, and up to 8 unpadded
    /// rows on one with them (MLX's vector kernel up to 32 rows times the
    /// GQA factor, its unfused fallback past that). Elsewhere within the
    /// study's `rms_rel` 4e-3: from 1,024 rows MLX 0.32.2 serves `causal` at
    /// head dim 256 with its NAX kernel. Padding is never chosen without
    /// tensor units, so there only its error is checked.
    #[test]
    fn causal_matches_the_mask_array() -> Result<()> {
        let nax = tensor_unit_hardware();
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (rows, start, spelling, seed) in [
                (3, 1021, Causal::Plain, 10),
                (4, 61, Causal::Plain, 13),
                (8, 2040, Causal::Plain, 16),
                (8, 2040, Causal::Pad16, 19),
                (5, 300, Causal::Pad16, 22),
                (15, 1000, Causal::Pad16, 25),
                (8, 8, Causal::Plain, 28),
                (64, 0, Causal::Plain, 31),
                (512, 1536, Causal::Plain, 34),
                (2048, 0, Causal::Plain, 37),
            ] {
                let (q, keys, values) = inputs(rows, start, dtype, seed)?;
                let want = masked(&q, &keys, &values, start)?;
                let got = spelling.attend(&q, &keys, &values, scale())?;
                assert_eq!(got.shape(), want.shape());
                let exact = got.eq_exact(&want)?;
                let rms = rms_rel(&got, &want)?;
                let label = format!("{dtype:?} {rows} rows at {start}, {spelling:?}: rms {rms:e}");
                eprintln!("{label}, identical {exact}");
                let unpadded = spelling == Causal::Plain;
                if unpadded && (!nax || rows <= 8) {
                    assert!(exact, "{label}");
                } else {
                    assert!(rms <= RMS_REL, "{label}");
                }
            }
        }
        Ok(())
    }

    /// One attention layer's SDPA at the pack's geometry, bf16, per
    /// spelling: min and p25 µs over 40 evaluated calls, the spellings
    /// interleaved. A measuring instrument, not a check (`--ignored`, in
    /// release, on an idle GPU):
    /// `cargo test --release -p mtplx-qwen4 causal::tests::sdpa_timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing; run by hand on an idle GPU"]
    fn sdpa_timing() -> Result<()> {
        use mtplx_mlx::mlx_rs::transforms::eval;
        use std::time::Instant;
        let dtype = Dtype::Bfloat16;
        eprintln!("tensor units: {}", tensor_unit_hardware());
        for (rows, start) in [
            (3, 1021),
            (8, 2040),
            (8, 8184),
            (34, 0),
            (512, 0),
            (1024, 0),
            (1536, 0),
            (2048, 0),
            (2048, 8192),
            (4096, 0),
        ] {
            let (q, keys, values) = inputs(rows, start, dtype, 90)?;
            let mut spellings = vec![("array", None), ("causal", Some(Causal::Plain))];
            if (5..PAD_ROWS).contains(&rows) {
                spellings.push(("pad16", Some(Causal::Pad16)));
            }
            let mut micros = vec![Vec::new(); spellings.len()];
            for round in 0..45 {
                for (index, (_, spelling)) in spellings.iter().enumerate() {
                    let started = Instant::now();
                    let out = match spelling {
                        None => masked(&q, &keys, &values, start)?,
                        Some(causal) => causal.attend(&q, &keys, &values, scale())?,
                    };
                    eval([&out])?;
                    if round >= 5 {
                        micros[index].push(started.elapsed().as_secs_f64() * 1e6);
                    }
                }
            }
            let line: Vec<String> = spellings
                .iter()
                .zip(&mut micros)
                .map(|((name, _), times)| {
                    times.sort_by(f64::total_cmp);
                    format!("{name} {:.0} / {:.0} µs", times[0], times[times.len() / 4])
                })
                .collect();
            eprintln!("{rows} rows at {start}: {}", line.join(", "));
        }
        Ok(())
    }
}
