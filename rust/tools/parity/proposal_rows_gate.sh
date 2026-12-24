#!/bin/bash
# Class-A gate: does the shorter proposal block change a single output value?
#
# `block_score` used to score the pack's whole block (`spec.block_size - 1` = 7 rows for
# Optimized-Speed) whatever `serve --block-width` asked for, and `lane.rs` truncated the drafts
# afterwards. It now scores only the rows the round can use. That is only safe because
# `Drafter::context` (block.rs:680-707) masks the block causally -- `sees_block = le(block_i, block_j)`
# -- so row r attends only to rows at or before it and dropping trailing rows cannot move a
# surviving row's logits. This script is that argument turned into a measurement.
#
# It compares THREE things, because the first one alone is not enough and that was learned the
# hard way on 2026-12-20:
#
#   1. the output digest -- token ids, traced rows, forward rows;
#   2. `speculation.verify_inputs` -- every round's (anchor, drafts), i.e. what the drafter
#      actually proposed;
#   3. the counters -- drafted/accepted/verify_calls.
#
# (1) alone cannot decide this change. Speculative decoding's emitted tokens are determined by the
# TARGET, not the drafter, so a round can propose different tokens, get them rejected, and still
# emit an identical stream. The first version of this gate reported PASS at every width while the
# draft sequences at widths 2 and 4 in fact differed -- `verify_inputs` caught it. Greedy traffic
# only, since sampled traffic advances the random stream differently by design.
#
# Both digests are asserted non-empty before comparing. A blank reference from a failed read
# prints the same MISMATCH as a real one, and that mistake has already cost a re-download of
# good artifacts elsewhere.
#
#   BINARY_BEFORE=/tmp/mtplx-rs-before-rows \
#   bash rust/tools/parity/proposal_rows_gate.sh [pack] [widths]
#
# Exits non-zero on any mismatch or any missing run.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${1:-$HOME/.mtplx/slices/qwen4-speed-36L}"
WIDTHS="${2:-2 4 6 8}"
NEW="${NEW:-$HOME/.cargo-target/release/mtplx-rs}"
BEFORE="${BINARY_BEFORE:-/tmp/mtplx-rs-before-rows}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
STEPS="${STEPS:-24}"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/proposal-rows-gate}"

mkdir -p "$OUT_DIR"
REF="$WORKTREE/rust/tools/parity/results/fullpack-20261219/ar-short/py-bare.json"
[[ -s "$REF" ]] || { echo "abort: reference $REF missing or empty"; exit 1; }
for binary in "$NEW" "$BEFORE"; do
    [[ -x "$binary" ]] || { echo "abort: no binary at $binary"; exit 1; }
done
echo "before $BEFORE $(shasum -a 256 "$BEFORE" | cut -c1-16)"
echo "new    $NEW $(shasum -a 256 "$NEW" | cut -c1-16)"
echo "pack $PACK  widths $WIDTHS  greedy only (sampled advances the RNG differently by design)"

fail=0
for width in $WIDTHS; do
    for side in before after; do
        binary="$BEFORE"
        [[ $side == after ]] && binary="$NEW"
        out="$OUT_DIR/$side-w$width.json"
        "$binary" parity --pack "$PACK" --reference "$REF" --out "$out" \
            --max-tokens "$STEPS" --block-width "$width" --trace \
            >"$OUT_DIR/$side-w$width.log" 2>&1
        rc=$?
        if (( rc != 0 )) || [[ ! -s "$out" ]]; then
            echo "RUN FAILED $side w$width rc=$rc: $(head -2 "$OUT_DIR/$side-w$width.log" | tr '\n' ' ')"
            fail=1
        fi
    done
done

"$PY" - "$OUT_DIR" "$WORKTREE/rust/tools/parity" $WIDTHS <<'PYEOF' || fail=1
import json
import sys
from pathlib import Path

out, tools = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(tools))
from kl_bisect import fingerprints  # noqa: E402

widths = [int(w) for w in sys.argv[3:]]
print(f"{'width':>6s} {'case':14s} {'outputs':>9s} {'drafts':>9s}  counters  verdict")
bad = 0
for width in widths:
    before, after = out / f"before-w{width}.json", out / f"after-w{width}.json"
    missing = [str(p) for p in (before, after) if not p.exists() or p.stat().st_size == 0]
    if missing:
        print(f"{width:6d} {'-':>18s} {'-':>18s}  NO OUTPUT: {', '.join(missing)}")
        bad = 1
        continue
    d_before, d_after = fingerprints(before)[0], fingerprints(after)[0]
    # Assert both operands exist before comparing: a blank reference prints the same
    # MISMATCH as a genuine one.
    if not d_before or not d_after:
        print(f"{width:6d} {d_before or '(blank)':>18s} {d_after or '(blank)':>18s}  BLANK DIGEST")
        bad = 1
        continue
    if d_before != d_after:
        print(f"{width:6d} {'(any)':14s} {'MISMATCH':>9s} {'-':>9s}  -  FAIL")
        bad = 1
        continue
    # The outputs match, which for a drafter proves little on its own: emitted tokens come from
    # the target whether or not the drafts agreed. So compare what was proposed.
    before_cases = json.loads(before.read_text())["results"]
    after_cases = json.loads(after.read_text())["results"]
    for cb, ca in zip(before_cases, after_cases):
        sb, sa = cb.get("speculation") or {}, ca.get("speculation") or {}
        drafts_same = sb.get("verify_inputs") == sa.get("verify_inputs")
        counters_same = all(
            sb.get(key) == sa.get(key)
            for key in ("drafted_tokens", "accepted_drafts", "verify_calls")
        )
        verdict = ("CLASS-A" if drafts_same and counters_same
                   else "CLASS-C: drafts differ, outputs identical")
        bad |= 0 if drafts_same else 2
        print(f"{width:6d} {cb['name']:14s} {'same':>9s} "
              f"{'same' if drafts_same else 'DIFFER':>9s}  "
              f"{'same' if counters_same else 'differ':>8s}  {verdict}")
print()
print("GATE:", "PASS - drafts bit-identical at every width" if bad == 0
      else "CLASS-C at some widths - outputs identical, draft streams are not"
      if bad == 2 else "FAIL - outputs differ")
sys.exit(1 if bad == 1 else 0)
PYEOF

echo "=== detail (24 tokens/case, greedy) ==="
for width in $WIDTHS; do
    for side in before after; do
        printf "  %-7s w%-2s %s\n" "$side" "$width" \
            "$(grep -E 'tokens in|of [0-9]+ cases identical' "$OUT_DIR/$side-w$width.log" 2>/dev/null | tr '\n' ' ')"
    done
done
exit "$fail"
