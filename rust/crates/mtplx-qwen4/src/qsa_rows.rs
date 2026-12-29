//! Rows-gather attention of the verify rows straight from the K/V bank.
//!
//! `mtplx/kernels/qsa_rows_attend.py`'s scores and values launches: the
//! library's GEMV templates with the matrix rows read through the selector's
//! token list, so the gathered K/V copies are never made. The scores and
//! values keep the library's accumulation order; the softmax stays MLX's.
//!
//! The port uses the lane for a verify whose rows are free to use MLX's
//! multi-row kernels ([`mtplx_mlx::FreeRows`]). Greedy verify rows are the
//! one-row steps' bits ([`mtplx_mlx::RowStable`]), which this gathered SDPA
//! does not preserve. The lane is off unless `MTPLX_RS_QSA_ROWS_ATTEND` asks
//! for it: its two launches are not faster than the port's dense mask path at
//! block width 4, and it helps wider verifies only by a few percent.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt::Write as _;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::error::Exception;
use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::{select, softmax_axis};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{Ternary, cached_compile};

use crate::kv_int8::TokenLists;
use crate::{Error, Result};

const GEMV: &str = include_str!("qsa_rows/gemv.metal");
const SCORES_SOURCE: &str = include_str!("qsa_rows/scores.metal");
const VALUES_SOURCE: &str = include_str!("qsa_rows/values.metal");

/// The four listed tokens of one selected block are four consecutive bank
/// rows; the QSA indexer's ratio is what makes that true.
const RATIO: i32 = 4;
const VALUE_COLUMNS: i32 = 16;
const VALUE_SIMDGROUPS: i32 = 1;
const MAX_GRID_TGS: i32 = 65535;

/// The first context length at which a verify may take the lane: Python's
/// production rows-gather floor (`MTPLX_QSA_GATHER_MIN_CONTEXT=2048` on this
/// GPU). Shorter contexts read few enough rows that the dense mask path is
/// cheaper. Only verify forwards take the lane: a prefill's short final chunk
/// must stay on the dense path.
pub(crate) const MIN_CONTEXT: i32 = 2048;

/// The widest verify this lane serves.
pub(crate) const MAX_ROWS: i32 = 32;

/// The lane's switch, for A/B measurement. Off unless it is set to an on value.
const SWITCH: &str = "MTPLX_RS_QSA_ROWS_ATTEND";
static SWITCHED: OnceLock<bool> = OnceLock::new();

fn enabled() -> bool {
    *SWITCHED
        .get_or_init(|| crate::recurrence::switch_on(std::env::var(SWITCH).ok().as_deref(), false))
}

/// The heads of one K/V group a scores thread serves from the rows it loaded:
/// the largest divisor of the group in (4, 3, 2, 1), as the Python launcher
/// chooses it.
fn score_heads(rep: i32) -> Option<i32> {
    [4, 3, 2, 1]
        .into_iter()
        .find(|&heads| rep > 0 && rep % heads == 0)
}

/// Whether the static serving geometry fits the kernel, before an array is
/// read. The selection asks this before it chooses token lists over masks.
pub(crate) fn shape_serves(
    heads: i32,
    kv_heads: i32,
    rows: i32,
    selected: i32,
    dim: i32,
    dtype: Dtype,
    ratio: i32,
) -> bool {
    enabled() && geometry_serves(heads, kv_heads, rows, selected, dim, dtype, ratio)
}

fn geometry_serves(
    heads: i32,
    kv_heads: i32,
    rows: i32,
    selected: i32,
    dim: i32,
    dtype: Dtype,
    ratio: i32,
) -> bool {
    if ratio != RATIO
        || dtype != Dtype::Bfloat16
        || !(2..=MAX_ROWS).contains(&rows)
        || heads <= kv_heads
        || heads % kv_heads != 0
        || selected % RATIO != 0
        || selected < 2 * RATIO
        || dim % 128 != 0
        || dim % (4 * VALUE_COLUMNS * VALUE_SIMDGROUPS) != 0
    {
        return false;
    }
    let rep = heads / kv_heads;
    let Some(hpt) = score_heads(rep) else {
        return false;
    };
    let tiles = (
        (selected + 15) / 16,
        kv_heads * rows,
        rep / hpt,
        dim / (4 * VALUE_COLUMNS * VALUE_SIMDGROUPS),
        heads * rows,
    );
    rep % hpt == 0
        && [tiles.0, tiles.1, tiles.2, tiles.3, tiles.4]
            .into_iter()
            .all(|n| n <= MAX_GRID_TGS)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Geometry {
    heads: i32,
    kv_heads: i32,
    rows: i32,
    selected: i32,
    dim: i32,
    score_heads: i32,
}

struct Kernels {
    scores: MetalKernel,
    values: MetalKernel,
}

thread_local! {
    static KERNELS: RefCell<HashMap<Geometry, Kernels>> = RefCell::new(HashMap::new());
}

fn header(g: Geometry, values: bool) -> String {
    let mut text = format!(
        "{GEMV}\nconstant constexpr uint HEADS = {}u;\n\
         constant constexpr uint KV_HEADS = {}u;\n\
         constant constexpr uint REP = {}u;\n\
         constant constexpr uint ROWS = {}u;\n\
         constant constexpr int SELECTED = {};\n\
         constant constexpr int DIM = {};\n\
         constant constexpr uint SCORE_HEADS = {}u;\n",
        g.heads,
        g.kv_heads,
        g.heads / g.kv_heads,
        g.rows,
        g.selected,
        g.dim,
        g.score_heads,
    );
    if values {
        let _ = write!(
            &mut text,
            "constant constexpr int VALUE_TN = {VALUE_COLUMNS};\n\
             constant constexpr int VALUE_BN = {VALUE_SIMDGROUPS};\n"
        );
    }
    text
}

fn build(g: Geometry) -> Result<Kernels> {
    eprintln!(
        "[mtplx-rs] QSA rows-gather attention: {} rows, {} tokens per row ({} heads, {} K/V heads)",
        g.rows, g.selected, g.heads, g.kv_heads
    );
    let scores = MetalKernel::new(
        &format!(
            "mtplx_qsa_rows_scores_h{}_k{}_r{}_s{}_d{}_p{}",
            g.heads, g.kv_heads, g.rows, g.selected, g.dim, g.score_heads
        ),
        &["q", "keys", "token_idx"],
        &["scores"],
        SCORES_SOURCE,
        MetalKernelOptions {
            header: header(g, false),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?;
    let values = MetalKernel::new(
        &format!(
            "mtplx_qsa_rows_values_h{}_k{}_r{}_s{}_d{}_t{}_b{}",
            g.heads, g.kv_heads, g.rows, g.selected, g.dim, VALUE_COLUMNS, VALUE_SIMDGROUPS
        ),
        &["probs", "values", "token_idx"],
        &["out"],
        VALUES_SOURCE,
        MetalKernelOptions {
            header: header(g, true),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?;
    Ok(Kernels { scores, values })
}

/// `_qsa_rows_gather_attention`'s scores and values launches for one verify.
///
/// `q` is `[1, heads, rows, dim]`, `keys` and `values` are
/// `[1, kv_heads, capacity, dim]` bfloat16 banks, and `lists` is the
/// selector's `[rows, selected]` token index and validity list: whole
/// blocks (each block's ratio tokens consecutive), then the open tail. The
/// block order is the selector's; the QSA rows-gather lane does not sort it.
/// The result is `[1, heads, rows, dim]`.
///
/// # Errors
///
/// Fails for a geometry the kernels do not serve or when MLX rejects a
/// launch.
pub(crate) fn attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    lists: &TokenLists,
    ratio: i32,
    scale: f32,
) -> Result<Array> {
    let geometry = checked_geometry(q, keys, values, lists, ratio)?;
    let Geometry {
        heads,
        kv_heads,
        rows,
        selected,
        dim,
        score_heads,
    } = geometry;
    let token_ok = lists.ok.reshape(&[1, 1, 1, rows, selected])?;
    let dtype = q.dtype();
    let result = KERNELS.with(|cell| -> Result<Array> {
        let mut map = cell.borrow_mut();
        let kernels = match map.entry(geometry) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(geometry)?),
        };
        let scores = [MetalKernelOutput {
            shape: vec![1, kv_heads, heads / kv_heads, rows, selected],
            dtype,
        }];
        let mut raw = {
            // SAFETY: Python's launch of the same source: each threadgroup
            // reads its rows of `keys` and `q`, and writes the `[4, selected]`
            // scores of its heads and row.
            unsafe {
                kernels.scores.apply(
                    &[q, keys, &lists.idx],
                    &scores,
                    (
                        ((selected + 15) / 16) * 128,
                        kv_heads * rows,
                        (heads / kv_heads) / score_heads,
                    ),
                    (128, 1, 1),
                    MetalKernelApplyOptions {
                        template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
                        ..Default::default()
                    },
                )?
            }
        };
        let raw = raw.pop().ok_or_else(|| {
            Error::Config("the rows-gather scores launch returned nothing".into())
        })?;
        let scale = Array::from_f32(scale);
        let probs = cached_compile!(
            Ternary,
            |(raw, token_ok, scale): (&Array, &Array, &Array)| -> std::result::Result<
                Array,
                Exception,
            > {
                let (heads, rows, selected) = {
                    let shape = raw.shape();
                    (shape[1] * shape[2], shape[3], shape[4])
                };
                let scores = raw
                    .reshape(&[1, heads, rows, selected])?
                    .as_dtype(Dtype::Float32)?
                    .multiply(scale)?;
                let masked = select(token_ok, &scores, Array::from_f32(f32::NEG_INFINITY))?;
                softmax_axis(&masked, -1, true)
            },
            (&raw, &token_ok, &scale),
            false
        )
        .map_err(|error| Error::Config(format!("the QSA rows-gather preprocess: {error}")))?;
        let out = [MetalKernelOutput {
            shape: vec![1, heads, rows, dim],
            dtype,
        }];
        let mut out = {
            // SAFETY: Python's launch of the same source: each threadgroup
            // reads its selected rows of `values` through the token list and
            // the floats of its head and row, and writes those `dim` outputs.
            unsafe {
                kernels.values.apply(
                    &[&probs, values, &lists.idx],
                    &out,
                    (
                        (dim / (4 * VALUE_COLUMNS * VALUE_SIMDGROUPS)) * 32 * VALUE_SIMDGROUPS,
                        heads * rows,
                        1,
                    ),
                    (32 * VALUE_SIMDGROUPS, 1, 1),
                    MetalKernelApplyOptions {
                        template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
                        ..Default::default()
                    },
                )?
            }
        };
        out.pop()
            .ok_or_else(|| Error::Config("the rows-gather values launch returned nothing".into()))
    })?;
    Ok(result)
}

/// The arrays' geometry, checked before a launch reads them.
fn checked_geometry(
    q: &Array,
    keys: &Array,
    values: &Array,
    lists: &TokenLists,
    ratio: i32,
) -> Result<Geometry> {
    let [batch, heads, rows, dim] = dims4(q)?;
    let [key_batch, kv_heads, capacity, key_dim] = dims4(keys)?;
    let [value_batch, value_heads, value_capacity, value_dim] = dims4(values)?;
    let [list_rows, selected] = <[i32; 2]>::try_from(lists.idx.shape())
        .map_err(|_| Error::Config("a token list with one row per query".into()))?;
    if batch != 1
        || key_batch != 1
        || value_batch != 1
        || key_dim != dim
        || value_dim != dim
        || value_heads != kv_heads
        || value_capacity != capacity
        || list_rows != rows
        || lists.ok.shape() != [list_rows, selected]
        || keys.dtype() != q.dtype()
        || values.dtype() != q.dtype()
        || capacity < RATIO
        || !geometry_serves(heads, kv_heads, rows, selected, dim, q.dtype(), ratio)
    {
        return Err(Error::Config(
            "the rows-gather attention kernels do not serve this geometry".into(),
        ));
    }
    let Some(score_heads) = score_heads(heads / kv_heads) else {
        return Err(Error::Config("no score head group".into()));
    };
    let geometry = Geometry {
        heads,
        kv_heads,
        rows,
        selected,
        dim,
        score_heads,
    };
    Ok(geometry)
}

fn dims4(array: &Array) -> Result<[i32; 4]> {
    <[i32; 4]>::try_from(array.shape())
        .map_err(|_| Error::Config("a four-dimensional attention array".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mtplx_mlx::mlx_rs::ops::indexing::take_axis;
    use mtplx_mlx::mlx_rs::ops::{matmul, softmax_axis};

    fn noise(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (f32::from((state >> 8) as u16) / 65_536.0) - 0.5
            })
            .collect()
    }

    fn bf16(values: Vec<f32>, shape: &[i32]) -> Result<Array> {
        Array::from_slice(&values, shape)
            .as_dtype(Dtype::Bfloat16)
            .map_err(Into::into)
    }

    /// The stock rows-gather chain: gather the listed K/V rows, the per-row
    /// scores product, float32 softmax and the element-type values product.
    fn gathered(
        q: &Array,
        keys: &Array,
        values: &Array,
        lists: &TokenLists,
        scale: f32,
    ) -> Result<Array> {
        let [_, heads, rows, dim] = dims4(q)?;
        let [_, kv_heads, _, _] = dims4(keys)?;
        let selected = lists.idx.shape()[1];
        let flat = lists.idx.reshape(&[rows * selected])?;
        let gathered = |bank: &Array| -> Result<Array> {
            Ok(take_axis(bank, &flat, 2)?.reshape(&[1, kv_heads, rows, selected, dim])?)
        };
        let k_sel = gathered(keys)?;
        let v_sel = gathered(values)?;
        let rep = heads / kv_heads;
        let q_view = q.reshape(&[1, kv_heads, rep, rows, 1, dim])?;
        let k_view = k_sel
            .swap_axes(-1, -2)?
            .reshape(&[1, kv_heads, 1, rows, dim, selected])?;
        let scores = matmul(&q_view, &k_view)?
            .squeeze_axes(&[4])?
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(scale))?;
        let scores = select(
            &lists.ok.reshape(&[1, 1, 1, rows, selected])?,
            &scores,
            Array::from_f32(f32::NEG_INFINITY),
        )?;
        let probs = softmax_axis(&scores, -1, true)?.as_dtype(q.dtype())?;
        let v_view = v_sel.reshape(&[1, kv_heads, 1, rows, selected, dim])?;
        let out = matmul(&probs.expand_dims(4)?, &v_view)?
            .squeeze_axes(&[4])?
            .reshape(&[1, heads, rows, dim])?;
        Ok(out)
    }

    fn case(rows: i32, selected: i32, capacity: i32) -> Result<()> {
        let (heads, kv_heads, dim) = (16, 2, 256);
        let q = bf16(
            noise((heads * rows * dim) as usize, 7),
            &[1, heads, rows, dim],
        )?;
        let keys = bf16(
            noise((kv_heads * capacity * dim) as usize, 11),
            &[1, kv_heads, capacity, dim],
        )?;
        let values = bf16(
            noise((kv_heads * capacity * dim) as usize, 13),
            &[1, kv_heads, capacity, dim],
        )?;
        let mut idx = vec![0_i32; (rows * selected) as usize];
        let mut ok = vec![false; (rows * selected) as usize];
        let groups = selected / RATIO;
        for row in 0..rows {
            for group in 0..groups {
                let slot = (row * selected + group * RATIO) as usize;
                let valid = group < 3 || (group % 5 == 0);
                if valid {
                    let base = if group == groups - 1 {
                        ((capacity / RATIO) - 1) * RATIO
                    } else {
                        ((row * 3 + group * 2) % (capacity / RATIO)) * RATIO
                    };
                    for j in 0..RATIO {
                        idx[slot + j as usize] = base + j;
                        ok[slot + j as usize] = true;
                    }
                }
            }
        }
        let lists = TokenLists {
            idx: Array::from_slice(&idx, &[rows, selected]),
            ok: Array::from_slice(&ok, &[rows, selected]),
        };
        let scale = 0.0625_f32;
        let want = gathered(&q, &keys, &values, &lists, scale)?;
        let got = attention(&q, &keys, &values, &lists, RATIO, scale)?;
        want.eval()?;
        got.eval()?;
        assert!(
            got.eq_exact(&want)?,
            "rows {rows}, selected {selected}, capacity {capacity}"
        );
        Ok(())
    }

    #[test]
    fn rows_attend_matches_the_gathered_chain() -> Result<()> {
        for rows in [2, 4, 8] {
            case(rows, 12, 64)?;
        }
        case(4, 2052, 4096)?;
        Ok(())
    }

    /// The gathered attention kernels against MLX's dense masked SDPA at the
    /// 8K verify shape: the lane's cost, without the selector or projections.
    #[test]
    #[ignore]
    fn rows_launches_bench() -> Result<()> {
        use std::time::Instant;

        use mtplx_mlx::mlx_rs::fast::{
            ScaledDotProductAttentionMask, scaled_dot_product_attention,
        };

        let (heads, kv_heads, rows, dim, capacity, selected) = (16, 2, 4, 256, 8192, 2052);
        let q = bf16(
            noise((heads * rows * dim) as usize, 1),
            &[1, heads, rows, dim],
        )?;
        let keys = bf16(
            noise((kv_heads * capacity * dim) as usize, 2),
            &[1, kv_heads, capacity, dim],
        )?;
        let values = keys.clone();
        let mut tokens = Vec::with_capacity(rows as usize * selected as usize);
        for _ in 0..rows {
            tokens.extend(0..selected);
        }
        let idx = Array::from_slice(&tokens, &[rows, selected]);
        let ok = Array::from_slice(&vec![true; tokens.len()], &[rows, selected]);
        let lists = TokenLists { idx, ok };
        let mut mask_values = vec![false; rows as usize * capacity as usize];
        for row in 0..rows as usize {
            let base = row * capacity as usize;
            mask_values[base..base + selected as usize].fill(true);
        }
        let mask = Array::from_slice(&mask_values, &[1, 1, rows, capacity]);
        let scale = 1.0f32 / 16.0;
        let bench = |name: &str, mut f: Box<dyn FnMut() -> Result<Array>>| -> Result<()> {
            for _ in 0..4 {
                f()?.eval()?;
            }
            let t = Instant::now();
            let n = 20;
            for _ in 0..n {
                f()?.eval()?;
            }
            println!(
                "{name:20} {:8.3} ms/call",
                t.elapsed().as_secs_f64() * 1e3 / n as f64
            );
            Ok(())
        };
        bench(
            "qsa_rows x10",
            Box::new(|| {
                let mut outs = Vec::with_capacity(10);
                for _ in 0..10 {
                    outs.push(attention(&q, &keys, &values, &lists, RATIO, scale)?);
                }
                mtplx_mlx::mlx_rs::transforms::eval(outs.iter())?;
                Ok(outs.pop().expect("ten outputs"))
            }),
        )?;
        bench(
            "dense SDPA x10",
            Box::new(|| {
                let mut outs = Vec::with_capacity(10);
                for _ in 0..10 {
                    outs.push(
                        scaled_dot_product_attention(
                            &q,
                            &keys,
                            &values,
                            scale,
                            ScaledDotProductAttentionMask::Array(&mask),
                            None,
                        )
                        .map_err(Error::from)?,
                    );
                }
                mtplx_mlx::mlx_rs::transforms::eval(outs.iter())?;
                Ok(outs.pop().expect("ten outputs"))
            }),
        )?;
        Ok(())
    }
}
