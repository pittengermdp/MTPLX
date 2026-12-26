//! The best entries of a logits row, the row's whole mass and one draw, in two launches.
//!
//! A sampled round reads the same few numbers of every row it drafts or verifies: the request's top-k, best first,
//! and the log of the row's whole mass, which the nucleus is measured against. MLX gives them in a sort of the
//! whole row, a gather and a reduction. These are Python's launches (`mtplx/kernels/metal_topk_logprobs.py`): the
//! first reads the row once, in runs of 128 entries over as many threadgroups, and keeps each run's best entry and
//! mass; the second reads again only the runs whose best is among the row's top-k, which hold all of it. One launch
//! of one threadgroup a row reads the row once for every rank, and took four to nine times as long.
//!
//! The second launch also makes the draw, in float32. That one is a **prediction**: it lets the next draft's forward be
//! built, and launched, before the host has read this one. The host repeats the draw in float64 from the numbers
//! above, and its token is the one drafted (Python's `mtplx/qwen4_draft_device_chain.py`).

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::launches;
use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::stream_read::line_uint;
use crate::{Error, Result};

/// The most entries the launches rank.
pub const MAX_RANKS: i32 = 64;
/// The widest row they read.
const MAX_WIDTH: i32 = 262_144;
/// Entries a threadgroup of the first launch reads.
const RUN: i32 = 128;
/// Its threads, and the second launch's.
const SCAN_THREADS: i32 = 64;
const MERGE_THREADS: i32 = 256;

/// Whether the launches rank the best `top_k` of `width` entries.
#[must_use]
pub const fn serves(width: i32, top_k: i32) -> bool {
    1 <= top_k && top_k <= MAX_RANKS && top_k <= width && width <= MAX_WIDTH
}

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

type Built = std::result::Result<MetalKernel, String>;

thread_local! {
    /// The kernels by name, which spells every value their headers bake in.
    static KERNELS: RefCell<HashMap<String, Built>> = RefCell::new(HashMap::new());
}

/// Read each row of `logits` (`[.., width]`) by `law`, drawing with the row's entry of `uniforms`. An entry's token
/// is `tokens`' (`[width]`, uint32), or its own place without one.
///
/// # Errors
///
/// Fails for a row or `top_k` the launches do not serve ([`serves`]), for other than one uniform a row, or when MLX
/// does.
pub fn rank(logits: &Array, tokens: Option<&Array>, law: Law, uniforms: &[f32]) -> Result<Ranked> {
    let width = logits.shape().last().copied().unwrap_or(0);
    let rows = i32::try_from(uniforms.len())
        .map_err(|_| Error::Config(format!("{} rows", uniforms.len())))?;
    if !serves(width, law.top_k) {
        return Err(Error::Config(format!("top {} of {width}", law.top_k)));
    }
    if rows == 0 || tokens.is_some_and(|tokens| tokens.shape() != [width]) {
        return Err(Error::Config(format!("{rows} rows of {width} to rank")));
    }
    let logits = logits.reshape(&[rows, width])?;
    let runs = (width + RUN - 1) / RUN;
    let meta = Array::from_slice(&[width, runs, law.top_k], &[3]).as_dtype(Dtype::Uint32)?;
    let params = Array::from_slice(&[law.temperature.recip(), law.top_p], &[2]);
    launches::note("ranked");
    let kind = TemplateArg::Dtype(logits.dtype());
    let output = |shape: &[i32], dtype| MetalKernelOutput {
        shape: shape.to_vec(),
        dtype,
    };
    // SAFETY: `logits` was just reshaped to `[rows, width]` and `runs` covers a row. A threadgroup reads its own run,
    // cut at the row's end, and its thread 0 writes that run's key and mass.
    let scanned = unsafe {
        launch(
            "mtplx_ranked_scan",
            scan,
            &[logits.clone(), meta.clone(), params.clone()],
            &[
                output(&[rows, runs], Dtype::Uint32),
                output(&[rows, runs], Dtype::Float32),
            ],
            ((runs * SCAN_THREADS, rows, 1), SCAN_THREADS),
            vec![("T".to_owned(), kind)],
        )
    }?;
    let [keys, masses] = <[Array; 2]>::try_from(scanned)
        .map_err(|made| Error::Config(format!("{} outputs of a scan", made.len())))?;
    let unnamed = Array::from_slice(&[0_u32], &[1]);
    let inputs = [
        logits,
        keys,
        masses,
        meta,
        params,
        tokens.unwrap_or(&unnamed).as_dtype(Dtype::Uint32)?,
        Array::from_slice(uniforms, &[rows]),
    ];
    let caps = Caps::of(runs, law.top_k);
    // SAFETY: the scan's outputs hold one key and mass a run. The launch reads the entries of at most `top_k` of those
    // runs, cut at the row's end, and `tokens`, which has `width` entries whenever NAMED reads it, at one of them.
    // Thread 0 of a row's threadgroup alone writes its `top_k` entries, its total and its draw.
    let made = unsafe {
        launch(
            &caps.name(),
            || merge(caps),
            &inputs,
            &[
                output(&[rows, law.top_k], Dtype::Uint32),
                output(&[rows, law.top_k], Dtype::Float32),
                output(&[rows], Dtype::Float32),
                output(&[rows, 1], Dtype::Uint32),
            ],
            ((rows * MERGE_THREADS, 1, 1), MERGE_THREADS),
            vec![
                ("T".to_owned(), kind),
                ("NAMED".to_owned(), TemplateArg::Bool(tokens.is_some())),
            ],
        )
    }?;
    let [ids, scaled, totals, picks] = <[Array; 4]>::try_from(made)
        .map_err(|made| Error::Config(format!("{} outputs of a ranked draw", made.len())))?;
    Ok(Ranked {
        ids,
        scaled,
        totals,
        picks,
    })
}

/// How many runs, and how many entries of the chosen runs, a thread of the second launch holds
/// (`_chunk_cap_for`, `_elem_cap_for`).
#[derive(Clone, Copy)]
struct Caps {
    runs: i32,
    entries: i32,
}

impl Caps {
    const fn of(runs: i32, top_k: i32) -> Self {
        Self {
            runs: match (runs + MERGE_THREADS - 1) / MERGE_THREADS {
                ..=2 => 2,
                3..=4 => 4,
                _ => 8,
            },
            entries: match top_k {
                ..=2 => 1,
                3..=8 => 4,
                9..=20 => 10,
                21..=40 => 20,
                _ => 32,
            },
        }
    }

    fn name(self) -> String {
        format!("mtplx_ranked_merge_{}_{}", self.runs, self.entries)
    }
}

/// Launch the kernel `name`, which `build` makes the first time, over `grid` in threadgroups of its second part.
///
/// # Safety
///
/// The launch must keep every read inside `inputs` and write every value of `outputs`.
unsafe fn launch(
    name: &str,
    build: impl FnOnce() -> Built,
    inputs: &[Array],
    outputs: &[MetalKernelOutput],
    (grid, threads): ((i32, i32, i32), i32),
    template_args: Vec<(String, TemplateArg)>,
) -> Result<Vec<Array>> {
    KERNELS.with_borrow_mut(|kernels| {
        let kernel = kernels
            .entry(name.to_owned())
            .or_insert_with(build)
            .as_ref()
            .map_err(|e| Error::Config(format!("the kernel {name}: {e}")))?;
        let options = MetalKernelApplyOptions {
            template_args,
            ..Default::default()
        };
        // SAFETY: the caller's.
        Ok(unsafe { kernel.apply(inputs, outputs, grid, (threads, 1, 1), options) }?)
    })
}

fn build(name: &str, arrays: [&[&str]; 2], sizes: &[(&str, i32)], source: &str) -> Built {
    let mut header = include_str!("ranked/keys.h.metal").to_owned();
    for &(name, value) in sizes {
        header.push_str(&line_uint(name, value));
    }
    MetalKernel::new(
        name,
        arrays[0],
        arrays[1],
        source,
        MetalKernelOptions {
            header,
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )
    .map_err(|e| e.to_string())
}

fn scan() -> Built {
    build(
        "mtplx_ranked_scan",
        [&["logits", "meta", "params"], &["chunk_key", "chunk_sum"]],
        &[
            ("CHUNK_SIZE", RUN),
            ("S1_TG", SCAN_THREADS),
            ("S1_ELEMS", RUN / SCAN_THREADS),
            ("S1_SGS", SCAN_THREADS / 32),
        ],
        include_str!("ranked/scan.metal"),
    )
}

fn merge(caps: Caps) -> Built {
    build(
        &caps.name(),
        [
            &[
                "logits",
                "chunk_key",
                "chunk_sum",
                "meta",
                "params",
                "tokens",
                "uniforms",
            ],
            &["ids", "scaled", "totals", "picks"],
        ],
        &[
            ("CHUNK_SIZE", RUN),
            ("CHUNK_SHIFT", RUN.ilog2().cast_signed()),
            ("CHUNK_MASK", RUN - 1),
            ("CHUNK_CAP", caps.runs),
            ("ELEM_CAP", caps.entries),
        ],
        include_str!("ranked/merge.metal"),
    )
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
        assert!(!serves(MAX_WIDTH + 1, 4) && serves(248_320, 20));
        let short = Array::from_slice(&[1_u32, 2], &[2]);
        assert!(rank(&logits, Some(&short), law(4), &[0.5]).is_err());
    }
}
