//! Python's prefill chunk planning (`mtplx/generation.py`): how the width
//! knobs resolve (`_prefill_chunk_size`, `_prefill_chunk_env_is_pinned`,
//! `_explicit_prefill_chunk_cap`, `_prefill_tail_coalesce_enabled`), the span
//! loop (`_build_prefill_chunk_spans`) and the headroom test
//! (`_tail_coalesce_headroom_ok`).
//!
//! One deliberate difference: an unset `MTPLX_PREFILL_CHUNK_SIZE` resolves
//! like the production profile's `auto` (2,048 and the merge), where Python's
//! bare environment takes a RAM-aware width.
//!
//! Nothing here reads the environment: the knobs come in as `Option<&str>`
//! values ([`PrefillWidth::from_vars`]) and memory is not read either — the
//! span functions take the headroom decision as a closure, called with the
//! extra rows a merge would add, which callers build from
//! [`tail_headroom_ok`].

use serde::{Deserialize, Serialize};

/// Rows per prefill forward when no knob pins one (Python's
/// `_DEFAULT_PREFILL_CHUNK_ROWS`).
pub const DEFAULT_CHUNK_ROWS: usize = 2048;

/// A tail merge needs a chunk at least this wide (Python's
/// `_TAIL_COALESCE_MIN_CHUNK_ROWS`).
pub const COALESCE_MIN_CHUNK_ROWS: usize = 2048;

/// A merged tail never makes the final span wider than this, before an
/// explicit cap lowers it (Python's `_TAIL_COALESCE_MAX_ROWS`).
pub const COALESCE_MAX_ROWS: usize = 4096;

/// The headroom a merge needs before a row beyond it costs a mebibyte
/// (Python's `_TAIL_COALESCE_MIN_HEADROOM_BYTES`).
pub const COALESCE_MIN_HEADROOM_BYTES: u64 = 1 << 30;

/// The single chunk-width knob (Python's `MTPLX_PREFILL_CHUNK_SIZE`).
pub const CHUNK_SIZE_ENV: &str = "MTPLX_PREFILL_CHUNK_SIZE";

/// The dense layout's width (Python's `MTPLX_PREFILL_CHUNK_SIZE_DENSE`).
pub const DENSE_ENV: &str = "MTPLX_PREFILL_CHUNK_SIZE_DENSE";

/// The repage layout's width (Python's `MTPLX_PREFILL_CHUNK_SIZE_REPAGE`).
pub const REPAGE_ENV: &str = "MTPLX_PREFILL_CHUNK_SIZE_REPAGE";

/// Whether tiny tails coalesce into the chunk before them (Python's
/// `MTPLX_PREFILL_TAIL_COALESCE`).
pub const TAIL_COALESCE_ENV: &str = "MTPLX_PREFILL_TAIL_COALESCE";

/// Production's wide prefill width when `MTPLX_QWEN4_PREFILL_WIDE_CHUNK` is
/// unset on the Rust side. Python's production profile stamps 4,096 on
/// tensor-unit GPUs; an unset Rust environment resolves like that profile so
/// a cold 2,049 to 4,096-token prompt runs one wide forward instead of the
/// 2,048-row base plan. Set the variable to `0` to turn the grant off.
pub const DEFAULT_WIDE_CHUNK_ROWS: usize = 4096;

/// The wide prefill chunk knob (Python's `MTPLX_QWEN4_PREFILL_WIDE_CHUNK`).
pub const WIDE_CHUNK_ENV: &str = "MTPLX_QWEN4_PREFILL_WIDE_CHUNK";

/// Whether the 3,072-row rung below 4,096 is offered (Python's
/// `MTPLX_QWEN4_PREFILL_MID_RUNG`).
pub const WIDE_MID_RUNG_ENV: &str = "MTPLX_QWEN4_PREFILL_MID_RUNG";

/// The memory-pressure line for a wide grant (Python's
/// `MTPLX_QWEN4_PREFILL_WIDE_PRESSURE`, 0.97 by default).
pub const WIDE_PRESSURE_ENV: &str = "MTPLX_QWEN4_PREFILL_WIDE_PRESSURE";

/// The rollback to the flat 8 GiB-per-4,096-row bill (Python's
/// `MTPLX_QWEN4_PREFILL_WIDE_BILL=flat`).
pub const WIDE_BILL_ENV: &str = "MTPLX_QWEN4_PREFILL_WIDE_BILL";

/// The rung between 4,096 rows and the 2,048-row plan (Python's
/// `_WIDE_PREFILL_MID_RUNG`).
pub const WIDE_MID_RUNG_ROWS: usize = 3072;

/// The default pressure fraction in permille (0.97).
pub const WIDE_PRESSURE_PERMILLE: u32 = 970;

/// `DEFAULT_CHUNK_ROWS` in the `i64` the knob parsing works in. The fit is
/// exact: `usize` is never wider than `i64`.
const DEFAULT_CHUNK_ROWS_I64: i64 = 2048;

/// The width knobs resolved: the rows per forward, whether an operator moved
/// a knob off its default, and whether tiny tails coalesce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillWidth {
    /// Rows per prefill forward, at least 1.
    pub chunk: usize,
    /// Whether the single knob holds a number, or a layout width other than
    /// 2,048 (Python's `_prefill_chunk_env_is_pinned`).
    pub pinned: bool,
    /// Whether tiny tails coalesce into the chunk before them.
    pub coalesce: bool,
}

/// Trims `value` and parses it as a decimal `i64` (an optional leading sign
/// is fine), falling back to `DEFAULT_CHUNK_ROWS` when it is `None`, empty or
/// does not parse, then clamps to at least 1 — Python's `int(...)` with its
/// `ValueError` fallback and `max(1, ...)`.
fn resolved_rows(value: Option<&str>) -> usize {
    let parsed = value
        .unwrap_or("")
        .trim()
        .parse::<i64>()
        .unwrap_or(DEFAULT_CHUNK_ROWS_I64);
    usize::try_from(parsed).unwrap_or(1).max(1)
}

impl PrefillWidth {
    /// Resolves the four knobs the way the engine will hand them over: each
    /// `None` and an empty string mean the same (Python's
    /// `os.environ.get(name) or default`). An unset or `auto` single knob
    /// takes the dense layout's width; see the module docs for the one
    /// deliberate difference from Python's bare environment.
    #[must_use]
    pub fn from_vars(
        chunk_size: Option<&str>,
        dense: Option<&str>,
        repage: Option<&str>,
        tail_coalesce: Option<&str>,
    ) -> Self {
        let raw = chunk_size.unwrap_or("").trim().to_lowercase();
        let chunk = if raw.is_empty() || raw == "auto" {
            resolved_rows(dense)
        } else {
            resolved_rows(chunk_size)
        };
        // Python's `_prefill_chunk_env_is_pinned`: a number in the single
        // knob, or a layout width other than 2,048, is somebody's decision.
        // `None` and `""` read as `"auto"` there; anything else compares
        // trimmed and lowercased.
        let single_pinned = match chunk_size {
            None | Some("") => false,
            Some(text) => text.trim().to_lowercase() != "auto",
        };
        let layout_pinned = [dense.unwrap_or(""), repage.unwrap_or("")]
            .iter()
            .any(|value| {
                let value = if value.is_empty() { "2048" } else { value };
                value.trim() != "2048"
            });
        // Python's `_prefill_tail_coalesce_enabled`: on unless the knob is
        // falsey.
        let coalesce = !matches!(
            tail_coalesce.unwrap_or("").trim().to_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        );
        Self {
            chunk,
            pinned: single_pinned || layout_pinned,
            coalesce,
        }
    }

    /// The explicit chunk-width cap Python's `_explicit_prefill_chunk_cap`
    /// reads off pinned knobs: `Some(self.chunk)` when `pinned`, else `None`.
    #[must_use]
    pub fn explicit_cap(self) -> Option<usize> {
        if self.pinned { Some(self.chunk) } else { None }
    }
}

impl Default for PrefillWidth {
    fn default() -> Self {
        Self::from_vars(None, None, None, None)
    }
}

/// The wide-prefill knobs: the stamped width, whether the 3,072-row rung is
/// offered, and the memory-pressure line. Unset on the Rust side resolves to
/// the production profile's 4,096, where Python's bare environment reads 0;
/// the production profile stamps the variable there. Set `0` to opt out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidePrefill {
    /// The stamped wide width (0 or <= 2,048: wide chunking off).
    pub wide: usize,
    /// Whether the 3,072-row rung is offered below 4,096.
    pub mid_rung: bool,
    /// The pressure line as permille of the Metal limit (970 = 0.97).
    pub pressure_permille: u32,
}

impl WidePrefill {
    /// Resolves the wide knobs the way the Rust server's environment does:
    /// Python's production profile stamps `MTPLX_QWEN4_PREFILL_WIDE_CHUNK=4096`
    /// while its bare environment reads 0. The Rust CLI publishes
    /// `MTPLX_RS_PROFILE=turbo` for `--profile turbo`, so an unset wide knob
    /// takes the production 4,096 only under that profile; an explicit value
    /// (including `0`) always wins.
    #[must_use]
    pub fn from_env_vars(
        wide: Option<&str>,
        profile: Option<&str>,
        mid_rung: Option<&str>,
        pressure: Option<&str>,
    ) -> Self {
        let turbo = profile.is_some_and(|value| value.trim().eq_ignore_ascii_case("turbo"));
        let wide = match wide {
            Some(value) => Some(value),
            None if turbo => None,
            None => Some("0"),
        };
        Self::from_vars(wide, mid_rung, pressure)
    }

    /// Resolves the three wide-prefill knobs. A missing or empty wide knob
    /// resolves to [`DEFAULT_WIDE_CHUNK_ROWS`]; an explicit non-number, zero
    /// or negative value turns the lane off, as Python's `_env_int(..., 0)`
    /// does for a bad value. The pressure is clamped to Python's 0.5..=1.0.
    #[must_use]
    pub fn from_vars(wide: Option<&str>, mid_rung: Option<&str>, pressure: Option<&str>) -> Self {
        let wide = match wide.map(str::trim) {
            None | Some("") => DEFAULT_WIDE_CHUNK_ROWS,
            Some(text) => text
                .parse::<i64>()
                .ok()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&value| value > 0)
                .unwrap_or(0),
        };
        let mid_rung = mid_rung.is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        let pressure_permille = pressure
            .and_then(|value| value.trim().parse::<f64>().ok())
            .filter(|value| value.is_finite())
            .map_or(WIDE_PRESSURE_PERMILLE, |value| {
                (value.clamp(0.5, 1.0) * 1000.0).round() as u32
            });
        Self {
            wide,
            mid_rung,
            pressure_permille,
        }
    }

    /// The widths to try, widest first: the stamped width, the powers of two
    /// below it down to 4,096, then 3,072 when offered. Mirrors Python's
    /// `_wide_prefill_rungs`.
    #[must_use]
    pub fn rungs(&self) -> Vec<usize> {
        if self.wide <= COALESCE_MIN_CHUNK_ROWS {
            return Vec::new();
        }
        let mut rungs = vec![self.wide];
        let mut step = self.wide.next_power_of_two();
        while step > COALESCE_MAX_ROWS {
            step /= 2;
            if step < self.wide {
                rungs.push(step);
            }
        }
        if self.wide > WIDE_MID_RUNG_ROWS && self.mid_rung {
            rungs.push(WIDE_MID_RUNG_ROWS);
        }
        rungs
    }

    /// The rungs this prompt may try: empty when the lane is off, an operator
    /// pinned the width knobs, or the prompt fits one base chunk; otherwise
    /// the rungs a prompt can fill (Python's `qwen4_wide_prefill_rungs`).
    #[must_use]
    pub fn prompt_rungs(&self, prompt_tokens: usize, pinned: bool) -> Vec<usize> {
        if pinned || prompt_tokens <= COALESCE_MIN_CHUNK_ROWS {
            return Vec::new();
        }
        let all = self.rungs();
        if all.is_empty() {
            return all;
        }
        let limit = prompt_tokens.saturating_mul(2);
        let fits: Vec<usize> = all.iter().copied().filter(|&rung| rung < limit).collect();
        if fits.is_empty() { vec![all[0]] } else { fits }
    }
}

impl Default for WidePrefill {
    fn default() -> Self {
        Self::from_vars(None, None, None)
    }
}

/// The model-dependent terms of Python's itemized wide-prefill memory bill
/// (`_qwen4_wide_prefill_need`). Engine builds it from the loaded Qwen4 text
/// config; the pure policy below never reads the model or the allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideBillGeometry {
    /// KV bytes one prompt token's growth costs (the fixed-M4 promotion's
    /// per-token geometry, including the indexer keys).
    pub kv_bytes_per_token: u64,
    /// Dense-attention bytes per query row and key: Python's
    /// `2 * heads + 7` (bf16 score plane plus the indexer's per-row-key
    /// transient).
    pub dense_bytes_per_row_key: u64,
    /// One forward's own intermediates per row (512 KiB).
    pub forward_bytes_per_row: u64,
    /// Fixed bytes every wide forward bills (1 GiB).
    pub fixed_bytes: u64,
    /// Pre-conv stream bytes one row keeps alive when the mid-loop eval is
    /// off; not billed when [`Self::midloop_armed`] holds.
    pub pinned_bytes_per_row: u64,
    /// Whether the sparse prefill lane serves a wide forward, so the dense
    /// score plane is bounded by the 4,096-token wide crossover + rows.
    pub sparse_prefill: bool,
    /// Whether the mid-loop eval (`MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL`) is
    /// armed and frees the pre-conv streams between layers.
    pub midloop_armed: bool,
    /// Python's `MTPLX_QWEN4_PREFILL_WIDE_BILL=flat`: bill a flat 8 GiB per
    /// 4,096 rows plus the KV growth.
    pub flat_bill: bool,
}

impl WideBillGeometry {
    /// The served Qwen4-35B-A3B geometry (hidden 2048, 40 layers: 30 GDN and
    /// 10 full attention, 4 streams, head width 256, 2 KV heads, indexer
    /// width 128 and ratio 4, one PLE layer). Used by the pure tests and as
    /// the fallback when a pack does not expose the fields.
    #[must_use]
    pub const fn qwen4_35b(sparse_prefill: bool, midloop_armed: bool, flat_bill: bool) -> Self {
        // 10 * (2*2*256*2 + 128*2 + 128*2/4) = 23,680 B/token.
        const KV: u64 = 23_680;
        // 2 * 16 query heads + 7 indexer bytes per row-key.
        const DENSE: u64 = 39;
        const FORWARD: u64 = 512 * 1024;
        const FIXED: u64 = 1 << 30;
        // 2 * (30 GDN * (2*16*128 + 32*128) + 1 PLE * (2048*4)).
        const PINNED: u64 = 507_904;
        Self {
            kv_bytes_per_token: KV,
            dense_bytes_per_row_key: DENSE,
            forward_bytes_per_row: FORWARD,
            fixed_bytes: FIXED,
            pinned_bytes_per_row: PINNED,
            sparse_prefill,
            midloop_armed,
            flat_bill,
        }
    }

    /// Python's `_qwen4_wide_prefill_need` MTP adjustment: when the draft
    /// head is loaded, its own cache (one more QSA layer of the same
    /// geometry) and the committed history's hidden row are added to the
    /// per-token KV term. The flat rollback does not charge them.
    #[must_use]
    pub fn with_mtp(mut self, n_qsa: u64, hidden: u64) -> Self {
        if !self.flat_bill {
            self.kv_bytes_per_token = self
                .kv_bytes_per_token
                .saturating_add(self.kv_bytes_per_token / n_qsa.max(1))
                .saturating_add(hidden.saturating_mul(2));
        }
        self
    }
}

/// Python's `_qwen4_wide_prefill_need`: the memory bill for prefilling
/// `prompt_tokens` in `rows`-row wide forwards.
#[must_use]
pub fn wide_prefill_need(geometry: &WideBillGeometry, rows: usize, prompt_tokens: usize) -> u64 {
    let rows = u64::try_from(rows.max(1)).unwrap_or(u64::MAX);
    let prompt = u64::try_from(prompt_tokens).unwrap_or(u64::MAX);
    let kv = prompt.saturating_mul(geometry.kv_bytes_per_token);
    if geometry.flat_bill {
        let transient = (8_u64 << 30).saturating_mul(rows) / 4096;
        return kv.saturating_add(transient);
    }
    let forward = geometry.forward_bytes_per_row.saturating_mul(rows);
    let keys = if geometry.sparse_prefill {
        // `_qwen4_dense_attention_keys`: production's wide crossover is
        // 4,096; narrow forwards keep the general 32,768 floor.
        let floor = if rows >= COALESCE_MIN_CHUNK_ROWS as u64 {
            4096_u64
        } else {
            32768_u64
        };
        prompt.min(floor.saturating_add(rows))
    } else {
        prompt
    };
    let dense = keys
        .saturating_mul(rows)
        .saturating_mul(geometry.dense_bytes_per_row_key);
    let at_last_dense = keys
        .saturating_mul(geometry.kv_bytes_per_token)
        .saturating_add(dense)
        .saturating_add(forward / 2);
    let at_last_forward = kv.saturating_add(forward);
    let pinned = if geometry.midloop_armed {
        0
    } else {
        geometry.pinned_bytes_per_row.saturating_mul(rows)
    };
    at_last_dense
        .max(at_last_forward)
        .saturating_add(pinned)
        .saturating_add(geometry.fixed_bytes)
}

/// The pressure line in bytes: `limit * pressure` (`0.97` default), capped at
/// the limit.
fn pressure_line(limit_bytes: u64, pressure_permille: u32) -> u64 {
    let line = u128::from(limit_bytes) * u128::from(pressure_permille) / 1000;
    u64::try_from(line).unwrap_or(u64::MAX).min(limit_bytes)
}

/// Python's wide grant (`qwen4_wide_prefill_chunk_tokens`): the widest rung
/// no wider than `max_rung` whose live bytes plus the itemized bill stay
/// under the pressure line, or `None` to keep the base 2,048-row plan. A
/// zero/unknown memory limit grants the widest available rung, as Python does
/// when it cannot read the Metal limit.
#[must_use]
pub fn grant_wide_prefill(
    width: PrefillWidth,
    prompt_tokens: usize,
    wide: WidePrefill,
    geometry: &WideBillGeometry,
    live_bytes: u64,
    limit_bytes: u64,
    max_rung: Option<usize>,
) -> Option<usize> {
    let mut rungs = wide.prompt_rungs(prompt_tokens, width.pinned);
    if let Some(cap) = max_rung {
        rungs.retain(|&rung| rung <= cap);
    }
    if rungs.is_empty() {
        return None;
    }
    if limit_bytes == 0 {
        return Some(rungs[0]);
    }
    let line = pressure_line(limit_bytes, wide.pressure_permille);
    for rung in rungs {
        let need = wide_prefill_need(geometry, rung, prompt_tokens);
        if u128::from(live_bytes) + u128::from(need) <= u128::from(line) {
            return Some(rung);
        }
    }
    None
}

/// The effective width of a granted rung: the chunk is the rung and an
/// explicit cap keeps the span rule from growing past it (Python's
/// per-request `prefill_chunk_size_override(..., explicit=True)`).
#[must_use]
pub fn granted_width(base: PrefillWidth, chunk: usize) -> PrefillWidth {
    PrefillWidth {
        chunk: chunk.max(1),
        pinned: true,
        coalesce: base.coalesce,
    }
}

/// The width one request runs at: the base plan, or the granted wide rung
/// (Python's per-request `qwen4_wide_prefill_chunk_tokens` /
/// `settle_wide_prefill_chunk`). The caller may retry after releasing the
/// allocator cache, as Python does.
#[must_use]
pub fn resolve_prefill_width(
    base: PrefillWidth,
    prompt_tokens: usize,
    wide: WidePrefill,
    geometry: &WideBillGeometry,
    live_bytes: u64,
    limit_bytes: u64,
) -> PrefillWidth {
    grant_wide_prefill(
        base,
        prompt_tokens,
        wide,
        geometry,
        live_bytes,
        limit_bytes,
        None,
    )
    .map_or(base, |chunk| granted_width(base, chunk))
}

/// Python's `PrefillWidthSteps`: a granted wide chunk re-prices at each
/// boundary and steps down to a narrower rung (or the pinned base) that fits,
/// never back up. A non-wide width is returned unchanged.
#[must_use]
pub fn step_prefill_width(
    current: PrefillWidth,
    base: PrefillWidth,
    prompt_tokens: usize,
    wide: WidePrefill,
    geometry: &WideBillGeometry,
    live_bytes: u64,
    limit_bytes: u64,
) -> PrefillWidth {
    if current.chunk <= base.chunk {
        return current;
    }
    if let Some(chunk) = grant_wide_prefill(
        base,
        prompt_tokens,
        wide,
        geometry,
        live_bytes,
        limit_bytes,
        Some(current.chunk),
    ) {
        return granted_width(base, chunk);
    }
    granted_width(base, base.chunk)
}

/// Whether merging `extra_rows` into the final chunk fits comfortably in
/// available memory (Python's `_tail_coalesce_headroom_ok`, with the RAM
/// lookup the caller has already done): true when `extra_rows` is 0, else
/// when `headroom_bytes` reaches the greater of
/// `COALESCE_MIN_HEADROOM_BYTES` and a mebibyte per row.
#[must_use]
pub fn tail_headroom_ok(extra_rows: usize, headroom_bytes: u64) -> bool {
    if extra_rows == 0 {
        return true;
    }
    let per_row = u64::try_from(extra_rows)
        .unwrap_or(u64::MAX)
        .saturating_mul(1 << 20);
    headroom_bytes >= COALESCE_MIN_HEADROOM_BYTES.max(per_row)
}

/// The merge geometry `plan` and `next_end` read off a width: the effective
/// chunk, whether tails coalesce at all, and the widest remainder a merge may
/// swallow.
struct Merge {
    chunk: usize,
    coalesce: bool,
    max_coalesced: usize,
}

impl Merge {
    fn new(width: PrefillWidth) -> Self {
        let chunk = width.chunk.max(1);
        let cap = if let Some(explicit) = width.explicit_cap() {
            COALESCE_MAX_ROWS.min(explicit)
        } else {
            COALESCE_MAX_ROWS
        };
        Self {
            chunk,
            coalesce: width.coalesce && chunk >= COALESCE_MIN_CHUNK_ROWS,
            // Python's `int(chunk * 1.25)`, in saturating integers.
            max_coalesced: cap.min(chunk.saturating_mul(5) / 4),
        }
    }

    /// Whether a remainder of `rem` rows is a tail the chunk before may
    /// swallow.
    fn merge_due(&self, rem: usize) -> bool {
        self.coalesce && self.chunk < rem && rem <= self.max_coalesced
    }
}

/// What a prefill's chunking planned: the spans it would run, whether its
/// last span was a merge, and whether a merge was due but the headroom
/// closure said no.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// The spans, contiguous from 0, each `(start, end)`.
    pub spans: Vec<(usize, usize)>,
    /// The last span is a merge of the tail into the chunk before it.
    pub merged: bool,
    /// A merge was due and the headroom closure said no, so the tail ran as
    /// its own chunk.
    pub merge_refused: bool,
}

impl Plan {
    /// How a prefill that planned this actually chunked: the width it ran
    /// at and whether its last span was a merge.
    #[must_use]
    pub fn ran(&self, width: PrefillWidth) -> RanPlan {
        RanPlan {
            chunk: width.chunk.max(1),
            merged: self.merged,
        }
    }
}

/// Cuts `token_count` tokens into contiguous `(start, end)` spans, folding a
/// small trailing remainder into the chunk before it when the width allows a
/// merge and `headroom_ok` grants it (Python's `_build_prefill_chunk_spans`;
/// the closure is called with the extra rows a merge would add).
#[must_use]
pub fn plan(
    token_count: usize,
    width: PrefillWidth,
    mut headroom_ok: impl FnMut(usize) -> bool,
) -> Plan {
    if token_count == 0 {
        return Plan::default();
    }
    let merge = Merge::new(width);
    let mut spans = Vec::new();
    let mut merged = false;
    let mut merge_refused = false;
    let mut start = 0;
    while start < token_count {
        let rem = token_count - start;
        if merge.merge_due(rem) {
            if headroom_ok(rem - merge.chunk) {
                spans.push((start, token_count));
                merged = true;
                break;
            }
            merge_refused = true;
        }
        let end = start.saturating_add(merge.chunk).min(token_count);
        spans.push((start, end));
        start = end;
    }
    Plan {
        spans,
        merged,
        merge_refused,
    }
}

/// The cold plan for `token_count` tokens with memory to spare: `plan` with a
/// headroom closure that always grants (Python's `check_headroom=False`).
#[must_use]
pub fn spans(token_count: usize, width: PrefillWidth) -> Vec<(usize, usize)> {
    plan(token_count, width, |_| true).spans
}

/// The first span of a body starting at `start`: where `plan`'s first span
/// would end, computed directly without building the whole plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Next {
    /// Where the first span ends.
    pub end: usize,
    /// The first span is a merge of the body's tail into the chunk before it.
    pub merged: bool,
    /// A merge was due and the headroom closure said no.
    pub merge_refused: bool,
}

/// The first span of `plan(body - start, ...)` shifted by `start`, with the
/// merge test applied once to the remainder: the closure is called at most
/// once, only when a merge is due.
#[must_use]
pub fn next_end(
    start: usize,
    body: usize,
    width: PrefillWidth,
    mut headroom_ok: impl FnMut(usize) -> bool,
) -> Next {
    if start >= body {
        return Next {
            end: body,
            merged: false,
            merge_refused: false,
        };
    }
    let merge = Merge::new(width);
    let rem = body - start;
    if merge.merge_due(rem) {
        if headroom_ok(rem - merge.chunk) {
            Next {
                end: body,
                merged: true,
                merge_refused: false,
            }
        } else {
            Next {
                end: start.saturating_add(merge.chunk),
                merged: false,
                merge_refused: true,
            }
        }
    } else {
        Next {
            end: start.saturating_add(rem.min(merge.chunk)),
            merged: false,
            merge_refused: false,
        }
    }
}

/// How a prefill actually chunked: the width it ran at and whether its last
/// span was a merge. The [`Default`] is the plan every prefill ran before
/// this module existed, so a stored entry without one reads as that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RanPlan {
    /// Rows per forward the prefill ran at.
    pub chunk: usize,
    /// Whether the prefill's last span was a merge.
    pub merged: bool,
}

impl Default for RanPlan {
    fn default() -> Self {
        Self {
            chunk: DEFAULT_CHUNK_ROWS,
            merged: false,
        }
    }
}

/// The spans a prefill recorded as `ran` actually ran: plain chunks of its
/// width from 0, the last one short, and when it merged, its last two spans
/// joined into one.
#[must_use]
pub fn ran_spans(token_count: usize, ran: RanPlan) -> Vec<(usize, usize)> {
    let chunk = ran.chunk.max(1);
    let mut spans = Vec::new();
    let mut start = 0;
    while start < token_count {
        let end = start.saturating_add(chunk).min(token_count);
        spans.push((start, end));
        start = end;
    }
    if ran.merged && spans.len() >= 2 {
        let count = spans.len();
        let tail_start = spans[count - 2].0;
        let tail_end = spans[count - 1].1;
        spans.truncate(count - 2);
        spans.push((tail_start, tail_end));
    }
    spans
}

/// The plan listed for `position` in `plans`, else [`RanPlan::default`]: the
/// plan a checkpoint recorded, or the one every prefill ran before plans were
/// recorded.
#[must_use]
pub fn ran_at(plans: &[(usize, RanPlan)], position: usize) -> RanPlan {
    plans
        .iter()
        .find(|&&(listed, _)| listed == position)
        .map_or(RanPlan::default(), |&(_, ran)| ran)
}

/// Whether `position` is the end of a span in both `a` and `b`, and the spans
/// ending at or below `position` are the same list in both — what the restore
/// grid needs to know before it may call a checkpoint's state what the
/// restoring request's own cold prefill would hold.
#[must_use]
pub fn ends_agree_through(a: &[(usize, usize)], b: &[(usize, usize)], position: usize) -> bool {
    let ends_at_or_below =
        |list: &[(usize, usize)]| list.partition_point(|(_, end)| *end <= position);
    let cut_a = ends_at_or_below(a);
    let cut_b = ends_at_or_below(b);
    cut_a > 0 && cut_a == cut_b && a[cut_a - 1].1 == position && a[..cut_a] == b[..cut_b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        env: BTreeMap<String, String>,
        chunk: usize,
        pinned: bool,
        explicit_cap: Option<usize>,
        coalesce: bool,
        spans: BTreeMap<String, Vec<usize>>,
    }

    fn fixture() -> Fixture {
        serde_json::from_str(include_str!("spans_cases.json")).expect("the fixture parses")
    }

    fn width_of(case: &Case) -> PrefillWidth {
        PrefillWidth::from_vars(
            case.env.get(CHUNK_SIZE_ENV).map(String::as_str),
            case.env.get(DENSE_ENV).map(String::as_str),
            case.env.get(REPAGE_ENV).map(String::as_str),
            case.env.get(TAIL_COALESCE_ENV).map(String::as_str),
        )
    }

    #[test]
    fn matches_pythons_spans() {
        let fixture = fixture();
        for case in &fixture.cases {
            let width = width_of(case);
            assert_eq!(width.chunk, case.chunk, "case {}", case.name);
            assert_eq!(width.pinned, case.pinned, "case {}", case.name);
            assert_eq!(
                width.explicit_cap(),
                case.explicit_cap,
                "case {}",
                case.name
            );
            assert_eq!(width.coalesce, case.coalesce, "case {}", case.name);
            for (key, expected) in &case.spans {
                let count: usize = key.parse().expect("decimal keys");
                let got = spans(count, width);
                let lengths: Vec<usize> = got.iter().map(|(start, end)| end - start).collect();
                assert_eq!(
                    lengths, *expected,
                    "case {} count {}: span lengths",
                    case.name, count
                );
                let mut walked = Vec::new();
                let mut start = 0;
                while start < count {
                    let next = next_end(start, count, width, |_| true);
                    walked.push(next.end);
                    start = next.end;
                }
                let ends: Vec<usize> = got.iter().map(|(_, end)| *end).collect();
                assert_eq!(
                    walked, ends,
                    "case {} count {}: next_end walk",
                    case.name, count
                );
                let recorded = plan(count, width, |_| true).ran(width);
                assert_eq!(
                    ran_spans(count, recorded),
                    got,
                    "case {} count {}: ran_spans round trip",
                    case.name,
                    count
                );
            }
        }
    }

    #[test]
    fn a_refused_merge_cuts_at_the_chunk() {
        let width = PrefillWidth::default();
        let planned = plan(2105, width, |_| false);
        assert_eq!(planned.spans, vec![(0, 2048), (2048, 2105)]);
        assert!(!planned.merged);
        assert!(planned.merge_refused);
        assert_eq!(
            next_end(0, 2105, width, |_| false),
            Next {
                end: 2048,
                merged: false,
                merge_refused: true
            }
        );
        assert_eq!(
            next_end(2048, 2105, width, |_| false),
            Next {
                end: 2105,
                merged: false,
                merge_refused: false
            }
        );
        assert_eq!(
            next_end(0, 2105, width, |_| true),
            Next {
                end: 2105,
                merged: true,
                merge_refused: false
            }
        );
        let mut seen = Vec::new();
        let refused = next_end(0, 2105, width, |extra| {
            seen.push(extra);
            false
        });
        assert_eq!(
            refused,
            Next {
                end: 2048,
                merged: false,
                merge_refused: true
            }
        );
        assert_eq!(seen, vec![57]);
    }

    #[test]
    fn headroom_needs_a_gibibyte_or_a_mebibyte_a_row() {
        assert!(tail_headroom_ok(0, 0));
        assert!(!tail_headroom_ok(57, (1 << 30) - 1));
        assert!(tail_headroom_ok(57, 1 << 30));
        assert!(!tail_headroom_ok(2048, (2 << 30) - 1));
        assert!(tail_headroom_ok(2048, 2 << 30));
    }

    #[test]
    fn a_width_under_one_cuts_every_token() {
        for value in ["0", "-5"] {
            let width = PrefillWidth::from_vars(Some(value), None, None, None);
            assert_eq!(width.chunk, 1);
            assert!(width.pinned);
            assert_eq!(spans(3, width), vec![(0, 1), (1, 2), (2, 3)]);
        }
    }

    #[test]
    fn unset_resolves_like_the_profile() {
        let default = PrefillWidth::default();
        assert_eq!(
            default,
            PrefillWidth::from_vars(Some("auto"), Some("2048"), Some("2048"), None)
        );
        assert_eq!(
            default,
            PrefillWidth {
                chunk: 2048,
                pinned: false,
                coalesce: true
            }
        );
        assert_eq!(
            PrefillWidth::from_vars(Some(""), Some(""), Some(""), Some("")),
            default
        );
    }

    #[test]
    fn wide_prefill_unset_follows_the_turbo_profile() {
        // Python's production profile stamps 4,096; its bare environment
        // reads 0. The Rust `--profile turbo` publishes `MTPLX_RS_PROFILE`, so
        // only that profile gets the stamped default when the knob is unset.
        let turbo = WidePrefill::from_env_vars(None, Some("turbo"), None, None);
        assert_eq!(turbo.wide, 4096);
        assert_eq!(turbo.rungs(), vec![4096]);
        let bare = WidePrefill::from_env_vars(None, None, None, None);
        assert_eq!(bare.wide, 0);
        assert!(bare.rungs().is_empty());
        let other = WidePrefill::from_env_vars(None, Some("sustained"), None, None);
        assert_eq!(other.wide, 0);
        // An explicit stamp always wins, including an explicit off under turbo.
        let stamped = WidePrefill::from_env_vars(Some("8192"), None, None, None);
        assert_eq!(stamped.wide, 8192);
        let off = WidePrefill::from_env_vars(Some("0"), Some("turbo"), None, None);
        assert_eq!(off.wide, 0);
        assert_eq!(
            WidePrefill::from_env_vars(Some("4096"), Some("turbo"), None, None).wide,
            4096
        );
    }

    #[test]
    fn no_tokens_no_spans() {
        assert_eq!(plan(0, PrefillWidth::default(), |_| true), Plan::default());
        assert!(ran_spans(0, RanPlan::default()).is_empty());
    }

    #[test]
    fn an_unmerged_body_is_not_a_merged_one() {
        let old = ran_spans(4396, RanPlan::default());
        let new = spans(4396, PrefillWidth::default());
        assert_eq!(
            old.iter().map(|(_, end)| *end).collect::<Vec<_>>(),
            vec![2048, 4096, 4396]
        );
        assert_eq!(
            new.iter().map(|(_, end)| *end).collect::<Vec<_>>(),
            vec![2048, 4396]
        );
        assert!(ends_agree_through(&old, &new, 2048));
        assert!(!ends_agree_through(&old, &new, 4396));
        assert!(!ends_agree_through(&old, &new, 4096));
    }

    #[test]
    fn ran_at_reads_the_listed_plan_or_the_default() {
        let plans = [
            (
                4,
                RanPlan {
                    chunk: 8,
                    merged: true,
                },
            ),
            (8, RanPlan::default()),
        ];
        assert_eq!(
            ran_at(&plans, 4),
            RanPlan {
                chunk: 8,
                merged: true
            }
        );
        assert_eq!(ran_at(&plans, 8), RanPlan::default());
        assert_eq!(ran_at(&plans, 12), RanPlan::default());
        assert_eq!(ran_at(&[], 4), RanPlan::default());
    }

    #[test]
    fn widths_agree_only_where_their_ends_do() {
        let wide = ran_spans(
            8192,
            RanPlan {
                chunk: 4096,
                merged: false,
            },
        );
        let narrow = spans(8192, PrefillWidth::default());
        assert!(!ends_agree_through(&wide, &narrow, 4096));
        assert!(!ends_agree_through(&wide, &narrow, 8192));
        assert!(ends_agree_through(&narrow, &narrow, 6144));
        assert_eq!(
            serde_json::to_string(&RanPlan::default()).expect("serializes"),
            "{\"chunk\":2048,\"merged\":false}"
        );
    }

    /// The production Qwen4-35B wide policy: base auto 2,048, a 4,096-token
    /// per-request grant above 2,048 tokens, and memory to spare on a 128 GB
    /// M5 Max (live allocator bytes ~26 GB, limit 96.6 GB).
    fn production_wide() -> (PrefillWidth, WidePrefill, WideBillGeometry, u64, u64) {
        let base = PrefillWidth::from_vars(Some("auto"), Some("2048"), Some("2048"), None);
        let wide = WidePrefill::from_vars(None, None, None);
        let geometry = WideBillGeometry::qwen4_35b(true, true, false);
        (base, wide, geometry, 26 * (1 << 30), 96_636_764_160)
    }

    fn span_lengths(count: usize, width: PrefillWidth) -> Vec<usize> {
        spans(count, width)
            .into_iter()
            .map(|(start, end)| end - start)
            .collect()
    }

    #[test]
    fn wide_prefill_matches_production_geometry() {
        let (base, wide, geometry, live, limit) = production_wide();
        // (prompt tokens, width chunk, span lengths)
        for (prompt, chunk, expected) in [
            (2048, 2048, vec![2048]),
            (2049, 4096, vec![2049]),
            (3523, 4096, vec![3523]),
            (4096, 4096, vec![4096]),
            (4097, 4096, vec![4096, 1]),
            (8192, 4096, vec![4096, 4096]),
        ] {
            let resolved = resolve_prefill_width(base, prompt, wide, &geometry, live, limit);
            assert_eq!(resolved.chunk, chunk, "prompt {prompt}: chunk");
            assert_eq!(resolved.pinned, prompt > 2048, "prompt {prompt}: pinned");
            assert_eq!(resolved.coalesce, base.coalesce, "prompt {prompt}");
            assert_eq!(
                span_lengths(prompt, resolved),
                expected,
                "prompt {prompt}: spans"
            );
            // The lane's next_end walk and span rule agree at each boundary.
            let mut walked = Vec::new();
            let mut start = 0;
            while start < prompt {
                let next = next_end(start, prompt, resolved, |_| true);
                walked.push(next.end - start);
                start = next.end;
            }
            assert_eq!(walked, expected, "prompt {prompt}: next_end walk");
        }
    }

    #[test]
    fn wide_prefill_is_off_below_the_prompt_and_when_the_knob_is_pinned() {
        let (base, wide, geometry, live, limit) = production_wide();
        // 2,048 tokens or fewer never grant a wide rung (Python's
        // `prompt_tokens <= 2048` guard); the prompt is one base chunk either
        // way.
        let at_2048 = resolve_prefill_width(base, 2048, wide, &geometry, live, limit);
        assert_eq!(at_2048, base);
        assert_eq!(span_lengths(2048, at_2048), vec![2048]);
        // The explicit single-width knob disables wide chunking, even when
        // the wide knob is unset.
        let pinned = PrefillWidth::from_vars(Some("2048"), None, None, None);
        let resolved = resolve_prefill_width(pinned, 3523, wide, &geometry, live, limit);
        assert_eq!(resolved, pinned);
        assert_eq!(span_lengths(3523, resolved), vec![2048, 1475]);
        // MTPLX_QWEN4_PREFILL_WIDE_CHUNK=0 turns the grant off against the
        // unpinned base.
        let off = WidePrefill::from_vars(Some("0"), None, None);
        let resolved = resolve_prefill_width(base, 3523, off, &geometry, live, limit);
        assert_eq!(resolved, base);
        assert_eq!(span_lengths(3523, resolved), vec![2048, 1475]);
    }

    #[test]
    fn wide_prefill_grant_is_memory_aware_and_steps_down() {
        let (base, wide, geometry, live, _) = production_wide();
        let need_4096 = wide_prefill_need(&geometry, 4096, 3523);
        let need_2048 = wide_prefill_need(&geometry, 2048, 3523);
        assert!(need_4096 > need_2048);
        // A limit that fits the 4,096-row bill at the pressure line grants it.
        let fits = (live.saturating_add(need_4096)) * 1000 / 970 + 1;
        assert_eq!(
            grant_wide_prefill(base, 3523, wide, &geometry, live, fits, None),
            Some(4096)
        );
        // A limit whose 0.97 line falls just short of the 4,096-row bill
        // refuses it (the base plan runs).
        let tight = live + need_4096;
        assert_eq!(
            grant_wide_prefill(base, 3523, wide, &geometry, live, tight, None),
            None
        );
        assert_eq!(
            resolve_prefill_width(base, 3523, wide, &geometry, live, tight),
            base
        );
        // The 4,096-row rung no longer fits at the pressure line, but the
        // 2,048-row base does: the step-down picks the base, pinned so the
        // boundary cannot re-merge a tail.
        let stepped = step_prefill_width(
            granted_width(base, 4096),
            base,
            3523,
            wide,
            &geometry,
            live,
            tight,
        );
        assert_eq!(stepped.chunk, 2048);
        assert!(stepped.pinned);
        // With room to spare the step keeps the granted 4,096.
        let kept = step_prefill_width(
            granted_width(base, 4096),
            base,
            3523,
            wide,
            &geometry,
            live,
            fits,
        );
        assert_eq!(kept.chunk, 4096);
        assert!(kept.pinned);
    }

    #[test]
    fn wide_prefill_rungs_and_knob_parsing_match_python() {
        let default = WidePrefill::from_vars(None, None, None);
        assert_eq!(default.wide, 4096);
        assert_eq!(default.pressure_permille, 970);
        assert_eq!(default.rungs(), vec![4096]);
        assert_eq!(default.prompt_rungs(2048, false), Vec::<usize>::new());
        assert_eq!(default.prompt_rungs(2049, false), vec![4096]);
        assert_eq!(default.prompt_rungs(3523, false), vec![4096]);
        assert_eq!(default.prompt_rungs(3523, true), Vec::<usize>::new());

        let wide = WidePrefill::from_vars(Some("8192"), Some("1"), Some("0.9"));
        assert_eq!(wide.rungs(), vec![8192, 4096, 3072]);
        // A prompt can fill 4,096 and 3,072 but not 8,192 (which is >= 2*prompt).
        assert_eq!(wide.prompt_rungs(3523, false), vec![4096, 3072]);
        assert_eq!(wide.prompt_rungs(8192, false), vec![8192, 4096, 3072]);
        assert_eq!(wide.pressure_permille, 900);
        // Out-of-range pressure clamps to Python's 0.5..=1.0.
        assert_eq!(
            WidePrefill::from_vars(Some("4096"), None, Some("2.0")).pressure_permille,
            1000
        );
        assert_eq!(
            WidePrefill::from_vars(Some("4096"), None, Some("0.1")).pressure_permille,
            500
        );
        // A non-number or zero turns the lane off.
        assert!(
            WidePrefill::from_vars(Some("0"), None, None)
                .rungs()
                .is_empty()
        );
        assert!(
            WidePrefill::from_vars(Some("lots"), None, None)
                .rungs()
                .is_empty()
        );
    }

    #[test]
    fn wide_prefill_flat_bill_and_need_are_itemized() {
        let itemized = WideBillGeometry::qwen4_35b(true, true, false);
        let flat = WideBillGeometry {
            flat_bill: true,
            ..itemized
        };
        let need = wide_prefill_need(&itemized, 4096, 3523);
        // KV (3523 * 23,680) + forward (4096 * 512 KiB) + fixed 1 GiB are
        // all below the itemized bill; the dense plane is the smaller term
        // at this prompt.
        let kv = 3523_u64 * 23_680;
        let forward = 4096_u64 * 512 * 1024;
        assert!(need > kv + forward);
        let flat_need = wide_prefill_need(&flat, 4096, 3523);
        assert_eq!(flat_need, kv + (8_u64 << 30));
    }

    #[test]
    fn wide_prefill_bill_charges_the_mtp_head_when_loaded() {
        let base = WideBillGeometry::qwen4_35b(true, true, false);
        assert_eq!(base.kv_bytes_per_token, 23_680);
        // Python's `per_token += per_token // n_qsa + 2 * hidden`: 10 QSA
        // layers and a 2,048-wide hidden row on the served pack.
        let mtp = base.with_mtp(10, 2_048);
        assert_eq!(mtp.kv_bytes_per_token, 30_144);
        // The flat rollback (`_wide_prefill_flat_bill`) does not charge it.
        let flat = WideBillGeometry {
            flat_bill: true,
            ..base
        }
        .with_mtp(10, 2_048);
        assert_eq!(flat.kv_bytes_per_token, 23_680);
        assert_eq!(
            wide_prefill_need(&mtp, 4096, 3523) - wide_prefill_need(&base, 4096, 3523),
            3523 * (30_144 - 23_680)
        );
    }
}
