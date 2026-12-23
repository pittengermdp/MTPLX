//! G1: the activation lookup tables are byte contracts, checked against a dump of the running Python module.
//!
//! `cargo test -p mtplx-mlx --test moe_tables`
//!
//! Reads `rust/tools/parity/moe-table-ref.json`, written by `moe_table_ref.py` from
//! `mtplx.kernels.moe_grouped_verify` itself. The contract is the **Metal** table: the same expression on CPU
//! differs on 1,215 of the 65,536 patterns, so the tests below require a tensor-unit device and refuse to run
//! without one rather than silently comparing against the wrong backend.

use mtplx_mlx::mlx_rs::Dtype;
use mtplx_mlx::moe_tables::{PATTERNS, all_16bit_patterns, gate_table, silu_table, table_bits};
use sha2::{Digest, Sha256};

/// The dump's path, so a failure can tell the reader how to regenerate it.
const REF_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/parity/moe-table-ref.json"
);

/// The dump.
///
/// Absent is a hard failure, not a skip: a gate that quietly passes when its reference is missing is the failure
/// mode this session found nine times in the window guards, and unlike a timing gate this one costs nothing to
/// run, so there is no reason to let it no-op.
fn reference() -> serde_json::Value {
    let text = std::fs::read_to_string(REF_PATH).unwrap_or_else(|e| {
        panic!("{REF_PATH}: {e} — record it with `moe_table_ref.py` (see tests/moe_tables.rs)")
    });
    serde_json::from_str(&text).expect("moe-table-ref.json")
}

/// The table's digest, over its little-endian 16-bit patterns in index order.
fn digest(bits: &[u16]) -> String {
    let mut hasher = Sha256::new();
    for value in bits {
        hasher.update(value.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

/// The bucket of 256 consecutive patterns containing `index`.
fn bucket_of(index: usize) -> usize {
    index / 256
}

/// Skip message for a machine that is not the contract's backend.
///
/// Returns early from the caller rather than passing: an empty test that prints nothing is indistinguishable
/// from one that checked everything and found it fine.
macro_rules! require_gpu {
    ($name:expr) => {
        if !mtplx_mlx::tensor_units() {
            eprintln!(
                "{}: SKIPPED, no tensor units — G1's contract is the Metal table",
                $name
            );
            return;
        }
    };
}

/// The dump must describe the backend the port targets, or everything below compares against the wrong thing.
///
/// The guard is the recorded CPU digest rather than a device name, because a device string is a label and the
/// digest is the thing: if the recorded `silu` table equals the recorded CPU table, whoever ran the dump did it
/// off Metal and the reference cannot certify a Metal port.
#[test]
fn the_reference_was_taken_on_the_backend_the_port_targets() {
    let doc = reference();
    let cpu = doc["cpu_silu_sha256"].as_str().expect("cpu_silu_sha256");
    let recorded = doc["silu"]["sha256"].as_str().expect("silu.sha256");
    assert_ne!(
        cpu, recorded,
        "the recorded silu table IS the CPU table (both {cpu}): G1's contract is the Metal one, re-dump on GPU"
    );
    let differs = doc["cpu_pattern_differs"].as_i64().unwrap_or(-1);
    let last = i64::try_from(PATTERNS).unwrap_or(i64::MAX);
    assert!(
        (1..last).contains(&differs),
        "cpu_pattern_differs={differs} is not a plausible count of patterns between two different tables"
    );
    assert_eq!(
        doc["dtype"].as_str(),
        Some("bfloat16"),
        "the dump is not bfloat16"
    );
    assert_eq!(
        doc["silu"]["entries"].as_i64(),
        Some(i64::try_from(PATTERNS).unwrap_or(0)),
        "the dump does not cover all 65,536 patterns"
    );

    // Internal consistency, so a hand-edited or half-rewritten file cannot pass by agreeing with itself in the
    // one field the comparison below happens to read.
    let silu_agree = doc["silu"]["sha256"].as_str() == doc["silu_eager"]["sha256"].as_str();
    assert_eq!(
        doc["silu_variants_agree"].as_bool(),
        Some(silu_agree),
        "silu_variants_agree contradicts the two silu digests it describes"
    );
    let silu_diffs = doc["silu_eager_differs"]
        .as_array()
        .map_or(usize::MAX, Vec::len);
    assert_eq!(
        silu_diffs == 0,
        silu_agree,
        "silu_eager_differs has {silu_diffs} entries, which contradicts the two silu digests (agree: {silu_agree})"
    );
    let gate_agree = doc["gate_fused"]["sha256"].as_str() == doc["gate_plain"]["sha256"].as_str();
    let gate_diffs = doc["gate_variant_differs"]
        .as_array()
        .map_or(usize::MAX, Vec::len);
    assert_eq!(
        gate_diffs == 0,
        gate_agree,
        "gate_variant_differs ({gate_diffs} entries) contradicts the two gate digests (agree: {gate_agree})"
    );
}

/// Every entry of every table, against Python's.
#[test]
fn the_tables_are_byte_exact_against_python() {
    require_gpu!("the_tables_are_byte_exact_against_python");
    let doc = reference();
    let cases = [
        ("silu", silu_table(Dtype::Bfloat16).expect("silu table")),
        (
            "gate_fused",
            gate_table(Dtype::Bfloat16, true).expect("fused gate table"),
        ),
        (
            "gate_plain",
            gate_table(Dtype::Bfloat16, false).expect("plain gate table"),
        ),
    ];
    for (name, built) in cases {
        let bits = table_bits(&built).expect("table bits");
        assert_eq!(
            bits.len(),
            PATTERNS,
            "{name}: a table must cover every pattern"
        );
        let got = digest(&bits);
        let want = doc[name]["sha256"].as_str().unwrap_or_default();
        if got != want {
            // The locator is consulted before failing so the message distinguishes the two ways a digest check
            // can go wrong. A differing bucket points at a region of the table. A *matching* set of buckets under
            // a differing whole-table digest means the recorded file contradicts itself — a stale or hand-edited
            // dump, which corrupting the reference in development produced and read as "First differing bucket:
            // none", a message that sends a reader to hunt for an entry difference that is not there.
            let where_ = first_differing_bucket(&bits, &doc[name]["buckets"]);
            let where_ = if where_ == "none" {
                // A matching set of buckets under a differing whole-table digest means the recorded file
                // contradicts itself — a stale or hand-edited dump. Corrupting the reference during development
                // produced exactly this, and a bare "none" read as "no difference found", which is the opposite
                // of why the test fired.
                "no bucket of 256 patterns differs while the whole-table digest does, so the recorded file is \
                 internally inconsistent: re-run moe_table_ref.py rather than hunting for an entry difference"
                    .to_string()
            } else {
                format!("{where_} — compare entries near a bf16 rounding boundary")
            };
            panic!("{name}: the port's table ({got}) is not Python's ({want}). {where_}");
        }

        // Sampled entries too, so a whole-table collision is not the only thing standing between a wrong table
        // and a green test. These are the patterns a float reimplementation gets wrong.
        let samples = &doc[name]["samples"];
        for (label, pattern) in [
            ("plus_zero", 0x0000_usize),
            ("minus_zero", 0x8000),
            ("one", 0x3F80),
            ("neg_one", 0xBF80),
            ("smallest_normal", 0x0080),
            ("largest_finite", 0x7F7F),
            ("pos_inf", 0x7F80),
            ("neg_inf", 0xFF80),
            ("nan", 0x7FC0),
        ] {
            let want = u16::try_from(samples[label].as_i64().unwrap_or(-1)).unwrap_or(0xFFFF);
            assert_eq!(
                bits.get(pattern).copied().unwrap_or(0xFFFF),
                want,
                "{name} at pattern {pattern:#06x} ({label})"
            );
        }
    }
}

/// The first bucket of 256 patterns whose recorded digest the built table does not match, or `none`.
///
/// The recorded digests are truncated to 16 hex characters by the dump (`hexdigest()[:16]`), so the comparison
/// truncates the same way. The first version here compared a full 64-character digest against the 16-character
/// record, so every bucket "mismatched" and the locator blamed bucket 0 whatever was actually wrong. The negative
/// control below is what caught that: a failure message that names the wrong region is worse than none, because
/// it sends the reader somewhere plausible and wrong.
fn first_differing_bucket(bits: &[u16], buckets: &serde_json::Value) -> String {
    let Some(list) = buckets.as_array() else {
        return "recorded buckets missing".to_string();
    };
    for (i, want) in list.iter().enumerate() {
        let Some(want) = want.as_str() else { continue };
        let lo = i * 256;
        let Some(slice) = bits.get(lo..lo + 256) else {
            break;
        };
        let mine = digest(slice);
        if &mine[..16.min(mine.len())] != want {
            return format!("bucket {i} (patterns {lo}..{})", lo + 255);
        }
    }
    "none".to_string()
}

/// The signed-zero pair, which is the entry a float reimplementation loses and the reason the dump records it.
#[test]
fn silu_keeps_the_sign_of_zero() {
    require_gpu!("silu_keeps_the_sign_of_zero");
    let bits = table_bits(&silu_table(Dtype::Bfloat16).expect("silu table")).expect("bits");
    assert_eq!(bits[0x0000], 0x0000, "silu(+0.0) must be +0.0");
    assert_eq!(bits[0x8000], 0x8000, "silu(-0.0) must keep its sign");
    // -inf * sigmoid(-inf) is -inf * 0, which is NaN and not 0; the table records MLX's NaN.
    assert_eq!(
        bits[0xFF80] & 0x7FFF,
        0x7FC0 & 0x7FFF,
        "silu(-inf) must be NaN, not a number"
    );
}

/// The input builder must produce patterns, not values: index `i` is the bit pattern `i`.
///
/// This is the half of the contract that a table comparison cannot see. If the sweep rounded the integers
/// instead of reinterpreting them, every index would hold a *different* input and the table would still be
/// self-consistent — and wrong.
#[test]
fn the_pattern_sweep_is_index_aligned() {
    require_gpu!("the_pattern_sweep_is_index_aligned");
    let bits = table_bits(&all_16bit_patterns(Dtype::Bfloat16).expect("patterns")).expect("bits");
    assert_eq!(bits.len(), PATTERNS, "the sweep is not 65,536 wide");
    for (i, got) in bits.iter().enumerate() {
        let want = u16::try_from(i).unwrap_or(0);
        assert_eq!(
            *got, want,
            "index {i} holds pattern {got:#06x}, not {want:#06x}"
        );
    }
}

/// G1's negative control: perturbing a single entry must redden the gate.
///
/// Without this, a table differing from Python's on one pattern out of 65,536 — exactly the shape of bug G1
/// exists to catch, and exactly what the fused/plain gate difference turns out to be — could pass a digest check
/// nobody proved was sensitive to one entry.
#[test]
fn a_single_wrong_entry_fails_the_gate() {
    require_gpu!("a_single_wrong_entry_fails_the_gate");
    let doc = reference();
    let clean = table_bits(&silu_table(Dtype::Bfloat16).expect("silu table")).expect("bits");
    let want = doc["silu"]["sha256"].as_str().unwrap_or_default();
    assert_eq!(
        digest(&clean),
        want,
        "the clean table must pass before the control means anything"
    );
    // Both directions, because the first version of the locator reported a mismatch for *every* bucket: it
    // compared a full digest against the dump's 16-character truncation. A locator that always fires is as
    // useless as one that never does, so the clean table has to come back "none".
    assert_eq!(
        first_differing_bucket(&clean, &doc["silu"]["buckets"]),
        "none",
        "the bucket locator reported a mismatch for the table that digests correctly"
    );

    let index = PATTERNS / 3;
    let mut flipped = clean.clone();
    flipped[index] ^= 1;
    assert_eq!(
        flipped.len(),
        clean.len(),
        "the control changed the length, not an entry"
    );
    assert_ne!(
        digest(&flipped),
        want,
        "perturbing entry {index} by one bit did NOT change the digest: this gate cannot see a wrong entry"
    );
    assert_eq!(
        first_differing_bucket(&flipped, &doc["silu"]["buckets"]),
        format!(
            "bucket {} (patterns {}..{})",
            bucket_of(index),
            bucket_of(index) * 256,
            bucket_of(index) * 256 + 255
        ),
        "the bucket locator did not name the bucket that was perturbed"
    );

    // A truncated table must not digest like a complete one: the grouped kernel indexes by pattern, so a
    // missing tail is a wrong answer at large patterns rather than a smaller table.
    let mut short = clean.clone();
    short.truncate(PATTERNS - 1);
    assert_ne!(
        digest(&short),
        want,
        "a 65,535-entry table must not pass as the contract"
    );
}

/// The gate table's two spellings must stay apart, because Python's do.
///
/// The natural "cleanup" is to build one gate table and use it for both arms — they differ on a single pattern.
/// This test makes that edit fail, and names the pattern it got wrong.
#[test]
fn the_two_gate_spellings_stay_distinct() {
    require_gpu!("the_two_gate_spellings_stay_distinct");
    let doc = reference();
    let fused = table_bits(&gate_table(Dtype::Bfloat16, true).expect("fused")).expect("bits");
    let plain = table_bits(&gate_table(Dtype::Bfloat16, false).expect("plain")).expect("bits");

    let mine: Vec<usize> = (0..PATTERNS).filter(|&i| fused[i] != plain[i]).collect();
    let recorded: Vec<usize> = doc["gate_variant_differs"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|d| usize::try_from(d["pattern"].as_i64().unwrap_or(-1)).ok())
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        mine, recorded,
        "the port's own fused/plain difference {mine:?} does not match the recorded {recorded:?}"
    );
    for d in doc["gate_variant_differs"].as_array().into_iter().flatten() {
        let pat = usize::try_from(d["pattern"].as_i64().unwrap_or(-1)).unwrap_or(0);
        let wf = u16::try_from(d["fused"].as_i64().unwrap_or(-1)).unwrap_or(0xFFFF);
        let wp = u16::try_from(d["plain"].as_i64().unwrap_or(-1)).unwrap_or(0xFFFF);
        assert_eq!(fused[pat], wf, "fused gate at pattern {pat:#06x}");
        assert_eq!(plain[pat], wp, "plain gate at pattern {pat:#06x}");
    }
    // And the two tables are genuinely different tables, not the same array twice.
    assert_ne!(
        digest(&fused),
        digest(&plain),
        "the port collapsed the two gate arms into one table"
    );
}
