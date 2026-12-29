//! Host-memory policy for `/health` and the memory guard: the allowance,
//! footprint floor and memory attribution Python's server computes in
//! `mtplx/server/openai.py`.
//!
//! These are pure calculations over readings the caller supplies: no MLX
//! access, no OS probe and no model load here. `/health` and the guard use the
//! same functions so their numbers, and the fields explaining them, match the
//! Python server.

use serde_json::{Map, Value};

/// Bytes in a GiB, as Python writes `1024**3`.
const GIB: u64 = 1 << 30;

/// Process memory outside MLX's account treated as normal at most.
const HOST_MEMORY_ALLOWANCE_CAP_BYTES: u64 = 8 * GIB;
/// The smallest host allowance, even on a tiny or unknown seat.
const HOST_MEMORY_ALLOWANCE_MIN_BYTES: u64 = 4 * GIB;
/// Below the cap, the allowance is a sixteenth of the machine.
const HOST_MEMORY_ALLOWANCE_RAM_DIVISOR: u64 = 16;
/// An explicit memory limit bounds the allowance at a twelfth of itself.
const ALLOWANCE_LIMIT_DIVISOR: u64 = 12;
/// The operator override of the host allowance.
const HOST_MEMORY_ALLOWANCE_ENV: &str = "MTPLX_HOST_MEMORY_ALLOWANCE_BYTES";

/// Byte-size suffixes from Python's `_parse_byte_limit`, longest first so
/// `kib` wins over `b` and `gb` wins over `b`, matching Python's
/// length-descending sort. Every multiplier is a binary power; `b` is bytes.
const BYTE_SUFFIXES: [(&str, f64); 13] = [
    ("tib", 1_099_511_627_776.0),
    ("gib", 1_073_741_824.0),
    ("mib", 1_048_576.0),
    ("kib", 1024.0),
    ("tb", 1_099_511_627_776.0),
    ("gb", 1_073_741_824.0),
    ("mb", 1_048_576.0),
    ("kb", 1024.0),
    ("t", 1_099_511_627_776.0),
    ("g", 1_073_741_824.0),
    ("m", 1_048_576.0),
    ("k", 1024.0),
    ("b", 1.0),
];

/// How much process memory outside MLX's account is normal for this seat, in
/// bytes: Python's `_host_memory_allowance_bytes`.
///
/// `ram_bytes` is Python's `_planning_ram_bytes`: the machine's total RAM,
/// capped by `--memory-budget` when one is set, and `None` when unknown (or
/// zero). The allowance is:
///
/// * `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` when set to a non-blank value that
///   parses to a non-negative byte count. `0` is the strict floor, and an
///   explicit value wins over the RAM formula and the limit clamp. A parsed
///   negative count falls through to the formula as in Python. Python raises
///   on an unparseable override (and returns an arbitrary-precision integer
///   for a finite value beyond `u64`); this infallible port treats any value
///   [`parse_memory_bytes`] cannot express as absent and falls through to the
///   formula.
/// * otherwise `8 GiB` when RAM is missing or zero, else `RAM / 16` clamped
///   to `[4 GiB, 8 GiB]`.
/// * finally, when `memory_limit_source == Some("env")` and
///   `memory_limit_bytes` is positive, the allowance is at most
///   `max(4 GiB, limit / 12)`.
///
/// The environment is read on every call, as Python reads it.
#[must_use]
pub(crate) fn host_memory_allowance_bytes(
    ram_bytes: Option<u64>,
    memory_limit_bytes: Option<u64>,
    memory_limit_source: Option<&str>,
) -> u64 {
    let raw = std::env::var(HOST_MEMORY_ALLOWANCE_ENV).ok();
    allowance_with_override(
        raw.as_deref(),
        ram_bytes,
        memory_limit_bytes,
        memory_limit_source,
    )
}

/// The allowance formula over an already-read override value, so tests can
/// check the seat arithmetic without touching the process environment.
fn allowance_with_override(
    raw_override: Option<&str>,
    ram_bytes: Option<u64>,
    memory_limit_bytes: Option<u64>,
    memory_limit_source: Option<&str>,
) -> u64 {
    if let Some(raw) = raw_override
        && !raw.trim().is_empty()
        && let Some(parsed) = parse_memory_bytes(raw)
    {
        return parsed;
    }

    let mut allowance = match ram_bytes {
        Some(ram) if ram > 0 => (ram / HOST_MEMORY_ALLOWANCE_RAM_DIVISOR).clamp(
            HOST_MEMORY_ALLOWANCE_MIN_BYTES,
            HOST_MEMORY_ALLOWANCE_CAP_BYTES,
        ),
        _ => HOST_MEMORY_ALLOWANCE_CAP_BYTES,
    };
    if memory_limit_source == Some("env")
        && let Some(limit) = memory_limit_bytes.filter(|limit| *limit > 0)
    {
        allowance =
            allowance.min((limit / ALLOWANCE_LIMIT_DIVISOR).max(HOST_MEMORY_ALLOWANCE_MIN_BYTES));
    }
    allowance
}

/// Parse a byte size with Python's `_parse_byte_limit`, the parser behind the
/// `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` override.
///
/// This mirrors `openai._parse_byte_limit`, not
/// `memory_plan.parse_memory_limit_bytes` (which the engine's `parse_size`
/// port reads for `MTPLX_MEMORY_LIMIT_BYTES`). It trims surrounding
/// whitespace, ignores case and underscores, accepts `b`, `k`/`kb`/`kib`,
/// `m`/`mb`/`mib`, `g`/`gb`/`gib` and `t`/`tb`/`tib` as binary powers
/// (`1024**n`), longest suffix first, and reads the number before the suffix
/// as Python's `float`, then truncates toward zero as Python's `int` does.
/// `0` and `0G` parse to `Some(0)`; a negative fraction such as `-0.4` also
/// truncates to `Some(0)`, as Python's parser returns `0` for it.
///
/// Returns `None` for an empty, unparseable, non-finite or negative result,
/// and for a value outside `u64`. Python's parser returns an
/// arbitrary-precision integer and raises `ValueError` on unparseable input
/// or `OverflowError` on infinity; this `Option<u64>` projection maps those
/// cases to `None` (the allowance then falls back to the seat formula).
#[must_use]
pub(crate) fn parse_memory_bytes(raw: &str) -> Option<u64> {
    let text = raw.trim().to_lowercase().replace('_', "");
    if text.is_empty() {
        return None;
    }
    let (number, multiplier) = BYTE_SUFFIXES
        .iter()
        .find_map(|(suffix, multiplier)| {
            text.strip_suffix(suffix)
                .map(|number| (number, *multiplier))
        })
        .unwrap_or((text.as_str(), 1.0));
    let scaled = number.trim().parse::<f64>().ok()? * multiplier;
    if !scaled.is_finite() {
        return None;
    }
    let truncated = scaled.trunc();
    if truncated < 0.0 {
        return None;
    }
    // `abs` turns the negative zero from truncating `-0.4` into 0, as
    // Python's `int(-0.4)` is 0. The fixed-point form is the exact integer
    // the finite double holds; parsing it rejects values a `u64` cannot hold.
    let magnitude = truncated.abs();
    format!("{magnitude:.0}").parse::<u64>().ok()
}

/// Python's `_footprint_floor` result: the reading every guard compares with
/// the allocator limit, plus the fields that explain it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FootprintFloor {
    /// `allocator_bytes` plus `host_overhang_charged_bytes`: what the guard
    /// compares with the Metal limit. Never below `allocator_bytes`.
    pub(crate) evaluated_bytes: u64,
    /// Python's `fields` dict, in Python's insertion order:
    /// `phys_footprint_bytes` is always present; `host_overhang_bytes`,
    /// `host_allowance_bytes` and `host_overhang_charged_bytes` are present
    /// only when the probe returned a positive footprint.
    pub(crate) fields: Map<String, Value>,
}

/// Raise `allocator_bytes` by the process footprint MLX cannot account for:
/// Python's `_footprint_floor`.
///
/// `footprint_bytes` is `phys_footprint_bytes()`: `None` when the probe
/// failed (Python's probe returns `None` and never raises), or the measured
/// bytes. A missing or zero footprint leaves `evaluated_bytes` at
/// `allocator_bytes` and returns only `phys_footprint_bytes` (`null` for
/// `None`, `0` for `Some(0)`). For a positive footprint, overhang is
/// `max(0, footprint - allocator_bytes)`, charged is
/// `max(0, overhang - allowance_bytes)`, `evaluated_bytes` is
/// `allocator_bytes + charged`, and all four fields are returned, including
/// when the overhang is zero or within the allowance.
///
/// Python passes `state` and computes the allowance itself; the caller does
/// that with [`host_memory_allowance_bytes`] and passes the result as
/// `allowance_bytes`.
#[must_use]
pub(crate) fn footprint_floor(
    allocator_bytes: u64,
    footprint_bytes: Option<u64>,
    allowance_bytes: u64,
) -> FootprintFloor {
    let mut fields = Map::new();
    fields.insert(
        "phys_footprint_bytes".to_owned(),
        footprint_bytes.map_or(Value::Null, Value::from),
    );
    let Some(footprint) = footprint_bytes.filter(|bytes| *bytes > 0) else {
        return FootprintFloor {
            evaluated_bytes: allocator_bytes,
            fields,
        };
    };
    let overhang = footprint.saturating_sub(allocator_bytes);
    let charged = overhang.saturating_sub(allowance_bytes);
    fields.insert("host_overhang_bytes".to_owned(), Value::from(overhang));
    fields.insert(
        "host_allowance_bytes".to_owned(),
        Value::from(allowance_bytes),
    );
    fields.insert(
        "host_overhang_charged_bytes".to_owned(),
        Value::from(charged),
    );
    FootprintFloor {
        evaluated_bytes: allocator_bytes.saturating_add(charged),
        fields,
    }
}

/// Break MLX's active memory into weights, session bank and the generation
/// working set, and report the host overhang: Python's `_memory_attribution`.
///
/// The first two fields are always present: `model_weights_bytes` and
/// `session_bank_bytes`. What follows mirrors Python's `try` block, where
/// `active_bytes` is `get_active_memory()`, `cache_bytes` is
/// `get_cache_memory()` and `footprint_bytes` is `phys_footprint_bytes()`:
///
/// * `active_bytes == None` — Python fails before reading the footprint (or
///   has no MLX): only `generation_working_bytes: null` is added, and neither
///   `phys_footprint_bytes` nor `host_overhang_bytes` appears.
/// * `active_bytes == Some(active)` — `generation_working_bytes` is
///   `max(0, active - model_weights_bytes - session_bank_bytes)`, and
///   `phys_footprint_bytes` is `footprint_bytes` (`null` for `None`).
///   * `footprint_bytes` is `None` or `Some(0)` — Python's probe returned
///     that value, so `host_overhang_bytes` is `null`; the cache is never
///     read, and `cache_bytes == None` has no effect.
///   * `footprint_bytes == Some(f)` with `f > 0` and `cache_bytes == None` —
///     Python's `get_cache_memory()` raised after recording the footprint:
///     `generation_working_bytes` becomes `null`, `phys_footprint_bytes`
///     stays, and `host_overhang_bytes` is absent.
///   * `footprint_bytes == Some(f)` with `f > 0` and `cache_bytes ==
///     Some(cache)` — all five fields, with
///     `host_overhang_bytes = max(0, f - active - cache)`.
///
/// Python's real footprint probe returns `None` on failure instead of
/// raising (its docstring promises it never raises), so a failed probe maps
/// to `footprint_bytes = None` here; a hypothetical probe exception would
/// have produced the three-key shape of the `active_bytes == None` case.
/// `active_bytes == Some(0)` is present, not missing. Missing weights or bank
/// are passed as `0` by the caller, as Python treats them.
#[must_use]
pub(crate) fn memory_attribution(
    active_bytes: Option<u64>,
    cache_bytes: Option<u64>,
    model_weights_bytes: u64,
    session_bank_bytes: u64,
    footprint_bytes: Option<u64>,
) -> Value {
    let mut attribution = Map::new();
    attribution.insert(
        "model_weights_bytes".to_owned(),
        Value::from(model_weights_bytes),
    );
    attribution.insert(
        "session_bank_bytes".to_owned(),
        Value::from(session_bank_bytes),
    );
    let Some(active) = active_bytes else {
        attribution.insert("generation_working_bytes".to_owned(), Value::Null);
        return Value::Object(attribution);
    };
    attribution.insert(
        "generation_working_bytes".to_owned(),
        Value::from(
            active
                .saturating_sub(model_weights_bytes)
                .saturating_sub(session_bank_bytes),
        ),
    );
    attribution.insert(
        "phys_footprint_bytes".to_owned(),
        footprint_bytes.map_or(Value::Null, Value::from),
    );
    if let Some(footprint) = footprint_bytes.filter(|bytes| *bytes > 0) {
        let Some(cache) = cache_bytes else {
            attribution.insert("generation_working_bytes".to_owned(), Value::Null);
            return Value::Object(attribution);
        };
        attribution.insert(
            "host_overhang_bytes".to_owned(),
            Value::from(footprint.saturating_sub(active).saturating_sub(cache)),
        );
    } else {
        attribution.insert("host_overhang_bytes".to_owned(), Value::Null);
    }
    Value::Object(attribution)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use serde_json::json;

    use super::*;

    const MIB: u64 = 1 << 20;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Sets or clears `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` while holding the
    /// process-environment lock, restoring the previous value on drop.
    struct AllowanceEnv {
        _lock: MutexGuard<'static, ()>,
        previous: Option<OsString>,
    }

    impl AllowanceEnv {
        fn set(value: Option<&str>) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
            let previous = std::env::var_os(HOST_MEMORY_ALLOWANCE_ENV);
            // SAFETY: tests in this module hold the process-environment lock
            // for the whole mutation, and this guard restores the previous
            // value before the lock is released.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(HOST_MEMORY_ALLOWANCE_ENV, value),
                    None => std::env::remove_var(HOST_MEMORY_ALLOWANCE_ENV),
                }
            }
            Self {
                _lock: lock,
                previous,
            }
        }
    }

    impl Drop for AllowanceEnv {
        fn drop(&mut self) {
            // SAFETY: this guard still holds the process-environment lock;
            // restore what the test observed before it ran.
            unsafe {
                match &self.previous {
                    Some(value) => std::env::set_var(HOST_MEMORY_ALLOWANCE_ENV, value),
                    None => std::env::remove_var(HOST_MEMORY_ALLOWANCE_ENV),
                }
            }
        }
    }

    /// Measure an allowance with `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` set to
    /// `raw` (or removed), restoring the previous environment afterwards.
    fn allowance_under(
        raw: Option<&str>,
        ram_bytes: Option<u64>,
        memory_limit_bytes: Option<u64>,
        memory_limit_source: Option<&str>,
    ) -> u64 {
        let _env = AllowanceEnv::set(raw);
        host_memory_allowance_bytes(ram_bytes, memory_limit_bytes, memory_limit_source)
    }

    #[test]
    fn allowance_is_a_sixteenth_of_ram_clamped_to_four_and_eight_gib() {
        let cases = [
            (8_u64, 4_u64),
            (16, 4),
            (24, 4),
            (32, 4),
            (48, 4),
            (64, 4),
            (96, 6),
            (128, 8),
            (192, 8),
            (512, 8),
        ];
        for (ram_gib, allowance_gib) in cases {
            assert_eq!(
                allowance_with_override(None, Some(ram_gib * GIB), None, None),
                allowance_gib * GIB,
                "RAM {ram_gib} GiB"
            );
        }
    }

    #[test]
    fn missing_or_zero_ram_gets_the_eight_gib_cap() {
        assert_eq!(allowance_with_override(None, None, None, None), 8 * GIB);
        assert_eq!(allowance_with_override(None, Some(0), None, None), 8 * GIB);
    }

    #[test]
    fn the_seat_formula_applies_when_no_override_is_set() {
        assert_eq!(
            allowance_under(None, Some(128 * GIB), Some(48 * GIB), Some("env")),
            4 * GIB
        );
    }

    #[test]
    fn an_explicit_memory_limit_clamps_the_allowance() {
        let ram = Some(128 * GIB);
        let cases = [
            (96 * GIB, 8 * GIB),
            (90 * GIB, 15 * GIB / 2),
            (48 * GIB, 4 * GIB),
            (30 * GIB, 4 * GIB),
            (6 * GIB, 4 * GIB),
        ];
        for (limit, expected) in cases {
            assert_eq!(
                allowance_with_override(None, ram, Some(limit), Some("env")),
                expected,
                "limit {limit} bytes"
            );
        }
        assert_eq!(
            allowance_with_override(None, Some(16 * GIB), Some(96 * GIB), Some("env")),
            4 * GIB
        );
    }

    #[test]
    fn a_default_or_unknown_limit_source_does_not_clamp() {
        let ram = Some(128 * GIB);
        assert_eq!(
            allowance_with_override(None, ram, Some(48 * GIB), Some("default")),
            8 * GIB
        );
        assert_eq!(
            allowance_with_override(None, ram, Some(48 * GIB), Some("ENV")),
            8 * GIB
        );
        assert_eq!(
            allowance_with_override(None, ram, Some(48 * GIB), None),
            8 * GIB
        );
        assert_eq!(
            allowance_with_override(None, ram, Some(0), Some("env")),
            8 * GIB
        );
        assert_eq!(
            allowance_with_override(None, ram, None, Some("env")),
            8 * GIB
        );
    }

    #[test]
    fn an_explicit_allowance_override_wins() {
        assert_eq!(
            allowance_under(Some("12G"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            12 * GIB
        );
        assert_eq!(allowance_under(Some("12G"), None, None, None), 12 * GIB);
        assert_eq!(
            allowance_under(Some("10G"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            10 * GIB
        );
    }

    #[test]
    fn zero_override_is_the_strict_floor() {
        assert_eq!(
            allowance_under(Some("0"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            0
        );
        assert_eq!(
            allowance_under(Some("0G"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            0
        );
        // Python's `int(float("0.4"))` and `int(float("-0.4"))` are 0.
        assert_eq!(
            allowance_under(Some("0.4"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            0
        );
        assert_eq!(
            allowance_under(Some("-0.4"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            0
        );
    }

    #[test]
    fn a_negative_override_falls_through_to_the_seat() {
        assert_eq!(
            allowance_under(Some("-1G"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            4 * GIB
        );
    }

    #[test]
    fn an_unparseable_or_blank_override_falls_back_to_the_seat() {
        // Python raises ValueError for "auto"; this infallible port treats an
        // override it cannot parse as absent and uses the seat formula.
        assert_eq!(
            allowance_under(Some("auto"), Some(128 * GIB), Some(48 * GIB), Some("env")),
            4 * GIB
        );
        assert_eq!(
            allowance_under(Some("  "), Some(128 * GIB), Some(48 * GIB), Some("env")),
            4 * GIB
        );
    }

    #[test]
    fn parses_plain_fractional_and_scientific_numbers() {
        let cases: [(&str, Option<u64>); 12] = [
            ("1024", Some(1024)),
            ("0", Some(0)),
            ("1_000", Some(1_000)),
            ("1e3", Some(1_000)),
            ("1.5", Some(1)),
            ("2.9", Some(2)),
            ("5.", Some(5)),
            ("+2G", Some(2 * GIB)),
            ("-0.4", Some(0)),
            ("-0.0", Some(0)),
            ("-1", None),
            ("-1G", None),
        ];
        for (raw, expected) in cases {
            assert_eq!(parse_memory_bytes(raw), expected, "input {raw:?}");
        }
    }

    #[test]
    fn parses_binary_suffixes_longest_first() {
        let cases: [(&str, Option<u64>); 27] = [
            ("48G", Some(48 * GIB)),
            ("48GB", Some(48 * GIB)),
            ("48GiB", Some(48 * GIB)),
            (" 48 gib ", Some(48 * GIB)),
            ("12 GB", Some(12 * GIB)),
            ("12 kib", Some(12 * 1024)),
            ("12 tb", Some(12 * 1024 * GIB)),
            ("1k", Some(1024)),
            ("1kb", Some(1024)),
            ("1kib", Some(1024)),
            ("1m", Some(MIB)),
            ("1mb", Some(MIB)),
            ("1mib", Some(MIB)),
            ("1t", Some(1024 * GIB)),
            ("1tb", Some(1024 * GIB)),
            ("1tib", Some(1024 * GIB)),
            ("1024b", Some(1024)),
            ("1024B", Some(1024)),
            ("1.5G", Some(3 * GIB / 2)),
            ("1.5GiB", Some(3 * GIB / 2)),
            ("1.5 G", Some(3 * GIB / 2)),
            ("1.1G", Some(11 * GIB / 10)),
            ("0.4G", Some(429_496_729)),
            ("512 mb", Some(GIB / 2)),
            ("2_048k", Some(2 * MIB)),
            (".5G", Some(GIB / 2)),
            ("5.G", Some(5 * GIB)),
        ];
        for (raw, expected) in cases {
            assert_eq!(parse_memory_bytes(raw), expected, "input {raw:?}");
        }
    }

    #[test]
    fn parses_scientific_numbers_with_a_suffix() {
        assert_eq!(parse_memory_bytes("1e3m"), Some(1_000 * MIB));
        assert_eq!(parse_memory_bytes("16E"), None);
    }

    #[test]
    fn rejects_empty_unparseable_non_finite_negative_and_oversized_inputs() {
        let cases: [(&str, Option<u64>); 15] = [
            ("", None),
            ("   ", None),
            ("auto", None),
            ("12x", None),
            ("1 0G", None),
            ("b", None),
            ("k", None),
            ("g", None),
            ("inf", None),
            ("nan", None),
            ("Infinity", None),
            ("1e400", None),
            // Python's float conversion rounds the first two to 2**64, which
            // is outside u64; the last two are also outside u64.
            ("18446744073709551615", None),
            ("18446744073709551616", None),
            ("1e30", None),
        ];
        for (raw, expected) in cases {
            assert_eq!(parse_memory_bytes(raw), expected, "input {raw:?}");
        }
        assert_eq!(
            parse_memory_bytes("18446744073709549568"),
            Some(18_446_744_073_709_549_568)
        );
        assert_eq!(parse_memory_bytes("0G"), Some(0));
        assert_eq!(parse_memory_bytes("0b"), Some(0));
        assert_eq!(parse_memory_bytes("0.4"), Some(0));
    }

    #[test]
    fn a_healthy_footprint_below_the_allocator_changes_nothing() {
        let floor = footprint_floor(94 * GIB, Some(60 * GIB), 8 * GIB);
        assert_eq!(floor.evaluated_bytes, 94 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({
                "phys_footprint_bytes": 60 * GIB,
                "host_overhang_bytes": 0,
                "host_allowance_bytes": 8 * GIB,
                "host_overhang_charged_bytes": 0,
            })
        );
    }

    #[test]
    fn overhang_beyond_the_allowance_is_charged() {
        // 128 GB seat at the 96 GiB limit: an 8 GiB host allowance.
        let floor = footprint_floor(70 * GIB, Some(110 * GIB), 8 * GIB);
        assert_eq!(floor.evaluated_bytes, 102 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({
                "phys_footprint_bytes": 110 * GIB,
                "host_overhang_bytes": 40 * GIB,
                "host_allowance_bytes": 8 * GIB,
                "host_overhang_charged_bytes": 32 * GIB,
            })
        );
    }

    #[test]
    fn a_48_gb_seat_charges_only_overhang_past_4_gib() {
        let floor = footprint_floor(28 * GIB, Some(39 * GIB), 4 * GIB);
        assert_eq!(floor.evaluated_bytes, 35 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({
                "phys_footprint_bytes": 39 * GIB,
                "host_overhang_bytes": 11 * GIB,
                "host_allowance_bytes": 4 * GIB,
                "host_overhang_charged_bytes": 7 * GIB,
            })
        );
    }

    #[test]
    fn a_footprint_inside_the_allowance_is_not_charged() {
        let floor = footprint_floor(34 * GIB, Some(37 * GIB), 4 * GIB);
        assert_eq!(floor.evaluated_bytes, 34 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({
                "phys_footprint_bytes": 37 * GIB,
                "host_overhang_bytes": 3 * GIB,
                "host_allowance_bytes": 4 * GIB,
                "host_overhang_charged_bytes": 0,
            })
        );
    }

    #[test]
    fn small_macs_charge_only_overhang_past_4_gib() {
        let healthy = footprint_floor(7_782 * MIB, Some(10_772 * MIB), 4 * GIB);
        assert_eq!(healthy.evaluated_bytes, 7_782 * MIB);
        assert_eq!(
            Value::Object(healthy.fields),
            json!({
                "phys_footprint_bytes": 10_772 * MIB,
                "host_overhang_bytes": 2_990 * MIB,
                "host_allowance_bytes": 4 * GIB,
                "host_overhang_charged_bytes": 0,
            })
        );

        let after_prefill = footprint_floor(21_064 * MIB, Some(25_175 * MIB), 4 * GIB);
        assert_eq!(after_prefill.evaluated_bytes, 21_079 * MIB);
        assert_eq!(
            Value::Object(after_prefill.fields),
            json!({
                "phys_footprint_bytes": 25_175 * MIB,
                "host_overhang_bytes": 4_111 * MIB,
                "host_allowance_bytes": 4 * GIB,
                "host_overhang_charged_bytes": 15 * MIB,
            })
        );
    }

    #[test]
    fn a_zero_allowance_charges_every_byte_of_overhang() {
        let floor = footprint_floor(34 * GIB, Some(37 * GIB), 0);
        assert_eq!(floor.evaluated_bytes, 37 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({
                "phys_footprint_bytes": 37 * GIB,
                "host_overhang_bytes": 3 * GIB,
                "host_allowance_bytes": 0,
                "host_overhang_charged_bytes": 3 * GIB,
            })
        );
    }

    #[test]
    fn a_failed_footprint_probe_returns_the_allocator_reading_unchanged() {
        let floor = footprint_floor(94 * GIB, None, 8 * GIB);
        assert_eq!(floor.evaluated_bytes, 94 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({"phys_footprint_bytes": null})
        );
    }

    #[test]
    fn a_zero_footprint_is_reported_without_host_fields() {
        let floor = footprint_floor(94 * GIB, Some(0), 8 * GIB);
        assert_eq!(floor.evaluated_bytes, 94 * GIB);
        assert_eq!(
            Value::Object(floor.fields),
            json!({"phys_footprint_bytes": 0})
        );
    }

    #[test]
    fn a_positive_footprint_always_carries_the_host_fields() {
        let below = footprint_floor(70 * GIB, Some(1), 8 * GIB);
        assert_eq!(below.evaluated_bytes, 70 * GIB);
        assert_eq!(
            Value::Object(below.fields),
            json!({
                "phys_footprint_bytes": 1,
                "host_overhang_bytes": 0,
                "host_allowance_bytes": 8 * GIB,
                "host_overhang_charged_bytes": 0,
            })
        );

        let equal = footprint_floor(70 * GIB, Some(70 * GIB), 8 * GIB);
        assert_eq!(equal.evaluated_bytes, 70 * GIB);
        assert_eq!(
            Value::Object(equal.fields),
            json!({
                "phys_footprint_bytes": 70 * GIB,
                "host_overhang_bytes": 0,
                "host_allowance_bytes": 8 * GIB,
                "host_overhang_charged_bytes": 0,
            })
        );
    }

    fn attribution_for(
        active_bytes: Option<u64>,
        cache_bytes: Option<u64>,
        footprint_bytes: Option<u64>,
    ) -> Value {
        memory_attribution(
            active_bytes,
            cache_bytes,
            20 * GIB,
            3 * GIB,
            footprint_bytes,
        )
    }

    #[test]
    fn attribution_splits_active_and_reports_the_host_overhang() {
        assert_eq!(
            attribution_for(Some(30 * GIB), Some(2 * GIB), Some(40 * GIB)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 7 * GIB,
                "phys_footprint_bytes": 40 * GIB,
                "host_overhang_bytes": 8 * GIB,
            })
        );
    }

    #[test]
    fn attribution_floors_the_generation_and_overhang_at_zero() {
        assert_eq!(
            attribution_for(Some(10 * GIB), Some(2 * GIB), Some(40 * GIB)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 0,
                "phys_footprint_bytes": 40 * GIB,
                "host_overhang_bytes": 28 * GIB,
            })
        );
        assert_eq!(
            attribution_for(Some(30 * GIB), Some(10 * GIB), Some(35 * GIB)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 7 * GIB,
                "phys_footprint_bytes": 35 * GIB,
                "host_overhang_bytes": 0,
            })
        );
    }

    #[test]
    fn attribution_treats_zero_active_as_present() {
        assert_eq!(
            attribution_for(Some(0), Some(2 * GIB), Some(40 * GIB)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 0,
                "phys_footprint_bytes": 40 * GIB,
                "host_overhang_bytes": 38 * GIB,
            })
        );
    }

    #[test]
    fn attribution_without_active_reports_only_the_three_keys() {
        assert_eq!(
            attribution_for(None, Some(2 * GIB), Some(40 * GIB)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": null,
            })
        );
    }

    #[test]
    fn attribution_without_a_footprint_reports_null_footprint_and_overhang() {
        assert_eq!(
            attribution_for(Some(30 * GIB), Some(2 * GIB), None),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 7 * GIB,
                "phys_footprint_bytes": null,
                "host_overhang_bytes": null,
            })
        );
        assert_eq!(
            attribution_for(Some(30 * GIB), Some(2 * GIB), Some(0)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 7 * GIB,
                "phys_footprint_bytes": 0,
                "host_overhang_bytes": null,
            })
        );
    }

    #[test]
    fn attribution_without_a_cache_clears_generation_when_footprint_is_positive() {
        assert_eq!(
            attribution_for(Some(30 * GIB), None, Some(40 * GIB)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": null,
                "phys_footprint_bytes": 40 * GIB,
            })
        );
    }

    #[test]
    fn attribution_without_a_cache_or_footprint_keeps_the_generation() {
        assert_eq!(
            attribution_for(Some(30 * GIB), None, None),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 7 * GIB,
                "phys_footprint_bytes": null,
                "host_overhang_bytes": null,
            })
        );
        assert_eq!(
            attribution_for(Some(30 * GIB), None, Some(0)),
            json!({
                "model_weights_bytes": 20 * GIB,
                "session_bank_bytes": 3 * GIB,
                "generation_working_bytes": 7 * GIB,
                "phys_footprint_bytes": 0,
                "host_overhang_bytes": null,
            })
        );
    }
}
