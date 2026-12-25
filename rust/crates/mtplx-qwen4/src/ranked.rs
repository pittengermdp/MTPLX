//! The best entries of a logits row, the row's whole mass and one draw, in one launch.
//!
//! A sampled round reads the same few numbers of every row it drafts or verifies: the request's top-k, best first,
//! and the log of the row's whole mass, which the nucleus is measured against. MLX gives them in a sort of the
//! whole row, a gather and a reduction.
//!
//! The launch also makes the draw, in float32. That one is a **prediction**: it lets the next draft's forward be
//! built, and launched, before the host has read this one. The host repeats the draw in float64 from the numbers
//! above, and its token is the one drafted (Python's `mtplx/qwen4_draft_device_chain.py`).

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::launches;
use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

/// The most entries a launch ranks: each one is a pass of its threadgroup.
pub const MAX_RANKS: i32 = 64;

const THREADS: i32 = 256;
const SOURCE: &str = include_str!("ranked/rank.metal");

/// How a row is read: divided by `temperature`, its best `top_k` entries, a nucleus of `top_p` for the draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Law {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
}

/// What a launch reads of `rows` rows.
#[derive(Debug, Clone)]
pub struct Ranked {
    /// The tokens of the best entries `[rows, top_k]`, best first, equal ones by the lower entry.
    pub ids: Array,
    /// Their logits over the temperature `[rows, top_k]`, float32.
    pub scaled: Array,
    /// The log of the sum of the exponentials of the row's logits over the temperature `[rows]`, float32.
    pub totals: Array,
    /// The predicted draws `[rows, 1]`.
    pub picks: Array,
}

impl Ranked {
    /// Every array, for one evaluation.
    #[must_use]
    pub fn arrays(&self) -> [&Array; 4] {
        [&self.ids, &self.scaled, &self.totals, &self.picks]
    }
}

thread_local! {
    /// The kernels by name, which spells every value their headers bake in.
    static KERNELS: RefCell<HashMap<String, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
}

/// Read each row of `logits` (`[.., width]`) by `law`, drawing with the row's entry of `uniforms`. An entry's token
/// is `tokens`' (`[width]`, uint32), or its own place without one.
///
/// # Errors
///
/// Fails for a `top_k` outside 1 to [`MAX_RANKS`] or the row, for other than one uniform a row, or when MLX does.
pub fn rank(logits: &Array, tokens: Option<&Array>, law: Law, uniforms: &[f32]) -> Result<Ranked> {
    let width = logits.shape().last().copied().unwrap_or(0);
    let rows = i32::try_from(uniforms.len())
        .map_err(|_| Error::Config(format!("{} rows", uniforms.len())))?;
    if !(1..=MAX_RANKS.min(width)).contains(&law.top_k) {
        return Err(Error::Config(format!("top {} of {width}", law.top_k)));
    }
    if rows == 0 || tokens.is_some_and(|tokens| tokens.shape() != [width]) {
        return Err(Error::Config(format!("{rows} rows of {width} to rank")));
    }
    let named = tokens.is_some();
    let logits = logits.reshape(&[rows, width])?;
    let unnamed = Array::from_slice(&[0_u32], &[1]);
    let inputs = [
        logits.clone(),
        tokens.unwrap_or(&unnamed).as_dtype(Dtype::Uint32)?,
        Array::from_slice(&[law.temperature, law.top_p], &[2]),
        Array::from_slice(uniforms, &[rows]),
    ];
    let output = |shape: &[i32], dtype| MetalKernelOutput {
        shape: shape.to_vec(),
        dtype,
    };
    let outputs = [
        output(&[rows, law.top_k], Dtype::Uint32),
        output(&[rows, law.top_k], Dtype::Float32),
        output(&[rows], Dtype::Float32),
        output(&[rows, 1], Dtype::Uint32),
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(logits.dtype())),
            ("WIDTH".to_owned(), TemplateArg::Int(width)),
            ("RANKS".to_owned(), TemplateArg::Int(law.top_k)),
            ("NAMED".to_owned(), TemplateArg::Bool(named)),
        ],
        ..Default::default()
    };
    launches::note("ranked");
    let made = KERNELS.with_borrow_mut(|kernels| {
        let kernel = kernels
            .entry("mtplx_ranked_draw".to_owned())
            .or_insert_with_key(|name| build(name))
            .as_ref()
            .map_err(|e| Error::Config(format!("the ranked draw's kernel: {e}")))?;
        // SAFETY: `logits` was just reshaped to `[rows, WIDTH]`, `tokens` holds WIDTH entries whenever NAMED reads
        // it, and there is one uniform a row (checked above). A thread reads its own run of a row, cut at WIDTH; a
        // place is one of those, since RANKS is at most WIDTH. Thread 0 of a row's threadgroup alone writes its
        // RANKS entries, its total and its draw.
        unsafe {
            kernel.apply(
                &inputs,
                &outputs,
                (THREADS, rows, 1),
                (THREADS, 1, 1),
                options,
            )
        }
        .map_err(Error::from)
    })?;
    let [ids, scaled, totals, picks] = <[Array; 4]>::try_from(made)
        .map_err(|made| Error::Config(format!("{} outputs of a ranked draw", made.len())))?;
    Ok(Ranked {
        ids,
        scaled,
        totals,
        picks,
    })
}

fn build(name: &str) -> std::result::Result<MetalKernel, String> {
    MetalKernel::new(
        name,
        &["logits", "tokens", "law", "uniforms"],
        &["ids", "scaled", "totals", "picks"],
        SOURCE,
        MetalKernelOptions {
            header: format!(
                "constant constexpr uint THREADS = {THREADS}u;\nconstant constexpr uint GROUPS = {}u;\n",
                THREADS / 32
            ),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::random;
    use mtplx_mlx::mlx_rs::transforms::eval;

    use super::*;

    /// The entries come in the order of a stable sort by descending value, equal values by the lower place, whatever
    /// the row's width, type and token table; the total is the row's log mass.
    #[test]
    fn the_ranks_are_a_stable_sorts_and_the_total_the_rows_mass() -> Result<()> {
        for (width, dtype) in [
            (20, Dtype::Float32),
            (1_000, Dtype::Bfloat16),
            (65_536, Dtype::Bfloat16),
            (248_320, Dtype::Bfloat16),
        ] {
            // Halves of a bf16 normal repeat many times over in a row this wide, so ties are common.
            let logits = random::normal::<f32>(&[3, width], None, Some(3.0), &random::key(11)?)?
                .as_dtype(dtype)?;
            let law = Law {
                temperature: 0.8,
                top_p: 0.95,
                top_k: 20,
            };
            let tokens: Vec<u32> = (0..u32::try_from(width).unwrap_or(0))
                .map(|place| 7 * place + 3)
                .collect();
            let named = Array::from_slice(&tokens, &[width]);
            let plain = rank(&logits, None, law, &[0.1, 0.5, 0.9])?;
            let mapped = rank(&logits, Some(&named), law, &[0.1, 0.5, 0.9])?;
            let host = logits.as_dtype(Dtype::Float32)?;
            eval(
                plain
                    .arrays()
                    .into_iter()
                    .chain(mapped.arrays())
                    .chain([&host]),
            )?;
            let columns = usize::try_from(width).unwrap_or(0);
            for (row, values) in host.as_slice::<f32>().chunks_exact(columns).enumerate() {
                let scaled: Vec<f32> = values.iter().map(|value| value / 0.8).collect();
                let mut places: Vec<u32> = (0..u32::try_from(width).unwrap_or(0)).collect();
                let at = |place: u32| scaled[usize::try_from(place).unwrap_or(0)];
                places.sort_by(|&a, &b| at(b).total_cmp(&at(a)));
                let slots = 20 * row..20 * (row + 1);
                assert_eq!(&plain.ids.as_slice::<u32>()[slots.clone()], &places[..20]);
                for (slot, &place) in slots.zip(&places[..20]) {
                    assert_eq!(mapped.ids.as_slice::<u32>()[slot], 7 * place + 3);
                    let got = plain.scaled.as_slice::<f32>()[slot];
                    assert!((got - at(place)).abs() <= 1e-6 * at(place).abs().max(1.0));
                }
                let total = scaled
                    .iter()
                    .map(|&value| f64::from(value).exp())
                    .sum::<f64>()
                    .ln();
                let got = f64::from(plain.totals.as_slice::<f32>()[row]);
                assert!((got - total).abs() < 1e-4, "{width}: {got} for {total}");
            }
        }
        Ok(())
    }

    /// The draw walks the nucleus best first: uniforms on either side of a cut give the entries beside it, and an
    /// entry past the nucleus is never drawn.
    #[test]
    fn the_draw_walks_the_nucleus() -> Result<()> {
        // Masses 0.5, 0.3, 0.15, 0.05 at places 2, 0, 3, 1: a nucleus of 0.9 keeps the first three.
        let masses = [0.3_f32, 0.05, 0.5, 0.15];
        let row: Vec<f32> = masses.iter().map(|mass| mass.ln()).collect();
        let logits = Array::from_slice(&row, &[1, 4]);
        let law = Law {
            temperature: 1.0,
            top_p: 0.9,
            top_k: 4,
        };
        for (uniform, want) in [
            (0.0, 2_u32),
            (0.52, 2),
            (0.53, 0),
            (0.84, 0),
            (0.85, 3),
            (0.999_9, 3),
        ] {
            let drawn = rank(&logits, None, law, &[uniform])?;
            assert_eq!(drawn.picks.item_exact::<u32>(), want, "at {uniform}");
        }
        Ok(())
    }

    #[test]
    fn rows_it_cannot_rank_are_refused() {
        let logits = Array::from_slice(&[0.0_f32; 8], &[1, 8]);
        let law = |top_k| Law {
            temperature: 1.0,
            top_p: 1.0,
            top_k,
        };
        assert!(rank(&logits, None, law(0), &[0.5]).is_err());
        assert!(rank(&logits, None, law(9), &[0.5]).is_err());
        assert!(rank(&logits, None, law(4), &[]).is_err());
        let short = Array::from_slice(&[1_u32, 2], &[2]);
        assert!(rank(&logits, Some(&short), law(4), &[0.5]).is_err());
    }
}
