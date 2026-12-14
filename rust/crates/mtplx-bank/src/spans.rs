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
}
