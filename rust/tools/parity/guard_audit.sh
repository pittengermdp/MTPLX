#!/bin/bash
# Audit the windows' own guards: does each one actually refuse, or does it pass because it cannot fail?
#
# Why this exists. On 2026-12-20 four of the gates I wrote that day were silently inert:
#   - a BSD-sed `[0-9]\+` that matched nothing, so the adaptive-arm refusal passed every arm;
#   - a cell-file name parsed as `r1-ar` when the files are `1-ar`, so zero comparisons ran and the
#     digest gate printed "all identical";
#   - a hardcoded `"model": "qwen4"` plus a `content`-only reader, so both arms returned zero characters
#     and their digests matched on the empty string;
#   - an aggregator that collected the armed runs into the shipped median, then read its own
#     contamination (0.21 ms) as noise and answered "inside noise" for every row.
# Each one *reported success*. Reading a guard is not enough, because the failure mode is that the
# guard's own predicate never fires -- so every case below feeds the guard an input that must trip it
# and prints what the guard says. Every Python block is **extracted from the shipped script**, so a fix
# cannot pass the audit by drifting away from the code that runs overnight.
#
#   bash rust/tools/parity/guard_audit.sh
#
# Exit code is the number of inert guards, so a caller can see how many. Nothing here touches the GPU or
# a model: it runs on fixtures and on the committed results directories.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$HOME/development/MTPLX}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
WORK="$(mktemp -d /tmp/guard-audit.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

FAILS=0
PASSN=0
say() { printf '%s\n' "$*"; }
verdict() { # verdict <ok:0|1> <label> <detail>
    if [ "$1" = "0" ]; then PASSN=$((PASSN + 1)); printf '  ok    %s — %s\n' "$2" "$3";
    else FAILS=$((FAILS + 1)); printf '  INERT %s — %s\n' "$2" "$3"; fi
}

# Extract a quoted-heredoc python block from a script: the lines strictly between the line matching $2
# (which must also carry the heredoc opener) and the next line that is exactly EOF.
extract_block() { # file <marker-substring>
    awk -v m="$2" '
        index($0, m) && /<<'"'"'EOF'"'"'/ {inb = 1; next}
        inb && $0 == "EOF" {exit}
        inb {print}
    ' "$1"
}

say "=== guard audit $(date '+%F %T') ==="
say "targets: $HERE"

# ---------------------------------------------------------------- G1 adaptive-arm refusal
# The predicate that exists to refuse `--block-width 4 --adaptive-block-width` (a degenerate arm that
# runs the same code path as plain 4). It must fire on that arm, and it must not wave an arm past
# because it failed to read the width.
say ""
say "G1  port_flag_window.sh adaptive-arm refusal"
sed_line="$(grep -n 'want=\$(printf' "$HERE/port_flag_window.sh" | cut -d: -f1 | head -1)"
body="$(awk '/\*--adaptive-block-width\*\)/{f=1;next} f { if ($0 ~ /;;[[:space:]]*$/) { sub(/;;[[:space:]]*$/, ""); print; exit } print }' "$HERE/port_flag_window.sh")"
if [ -z "$sed_line" ] || [ -z "$body" ]; then
    verdict 1 "adaptive guard" "cannot extract the guard body from the shipped script"
else
    # `probe` runs the shipped statements verbatim -- the same `want=` line, the same two `if`s -- in a
    # subshell, so an `exit 1` in the guard ends the subshell and never reaches the sentinel echo.
    probe() {
        ( label=probe; flags="$1"
          say() { printf '       refuse: %s\n' "$*"; }
          eval "$body"
          printf 'GUARD_PASSED' )
    }
    shapes=(
        "--block-width 4 --adaptive-block-width|refuse"
        "--block-width=4 --adaptive-block-width|refuse"
        "--adaptive-block-width --block-width 3|refuse"
        "--adaptive-block-width|refuse"
        "--block-width=8 --adaptive-block-width|pass"
        "--block-width 8 --adaptive-block-width|pass"
    )
    inert=0
    for entry in "${shapes[@]}"; do
        flags="${entry%%|*}"; expect="${entry##*|}"
        got="$(probe "$flags")"
        if printf '%s' "$got" | grep -q GUARD_PASSED; then fired=pass; else fired=refuse; fi
        printf '     %-46s guard: %-7s (expected %s)\n' "$flags" "$fired" "$expect"
        [ "$fired" = "$expect" ] || inert=$((inert + 1))
    done
    if [ "$inert" = "0" ]; then
        verdict 0 "adaptive guard" "refuses a degenerate width AND an unreadable one; passes only a bindable width"
    else
        verdict 1 "adaptive guard" "$inert of ${#shapes[@]} shapes answered wrong"
    fi
fi

# ---------------------------------------------------------------- G2 swap gate
# MAX_SWAP_USED_GIB is the gate that survives `memory_pressure` being blind to swap, so a swap read
# that answers "clean" when it cannot read is a gate that cannot fail.
say ""
say "G2  port_flag_window.sh swap_used_gib + room()"
sp="$WORK/swap.py"
awk '/^swap_used_gib\(\)/{f=1;next} f{ if(!g){ if(index($0,"python3 -c \047")) g=1; next }
    if ($0 ~ /\047$/) { sub(/\047$/,""); print; exit } print }' "$HERE/port_flag_window.sh" >"$sp"
if [ ! -s "$sp" ]; then
    verdict 1 "swap read" "cannot extract the swap parser from the shipped script"
else
    # Every reading has an answer it must give. Only the empty one used to be held to its answer, so a
    # parser that could never read, or read in the wrong unit, printed its line here and passed.
    wrong=0
    for entry in "total = 2048M  used = 1900M  free = 148M|1.9" "total = 0M  used = 0M  free = 0M|0.0" "|-1.0" "garbage|-1.0"; do
        input="${entry%|*}"; expect="${entry##*|}"
        out="$(printf '%s' "$input" | python3 "$sp" 2>&1 | tail -1)"
        printf '     %-40s -> %-5s (expected %s)\n' "'${input:0:38}'" "$out" "$expect"
        [ "$out" = "$expect" ] || wrong=$((wrong + 1))
    done
    read_ok="$(printf 'total = 2048M  used = 1900M  free = 148M' | python3 "$sp" 2>&1 | tail -1)"
    missing="$(printf '' | python3 "$sp" 2>&1 | tail -1)"
    # And the gate itself, not a copy of it. This case put the sentinel through a line written here, which
    # had room()'s shape on the day it was copied. room() has since gained a load term, and could have
    # lost its floor on swap or the swap term altogether, and this case would still have said "refuse".
    room_fn="$(awk '/^room\(\) \{/{f=1} f{print} f && /^\}/{exit}' "$HERE/port_flag_window.sh")"
    gate() { # <free GiB> <swap GiB> <load1>: what the shipped room() answers to those readings
        bash -c "free_gib() { printf '%s' '$1'; }; swap_used_gib() { printf '%s' '$2'; }; load1() { printf '%s' '$3'; }
MIN_FREE_GIB=35; MAX_SWAP_USED_GIB=24; MAX_LOAD=8
$room_fn
if room; then printf admit; else printf refuse; fi"
    }
    if [ -z "$room_fn" ]; then
        verdict 1 "swap read" "cannot extract room() from the shipped script"
    else
        for entry in "100|$missing|1|refuse|swap unreadable" "100|$read_ok|1|admit|swap as read from 1900M" \
            "100|30|1|refuse|swap over its ceiling" "10|$read_ok|1|refuse|memory under its floor" \
            "100|$read_ok|35|refuse|load over its ceiling"; do
            IFS='|' read -r g_f g_s g_l expect what <<<"$entry"
            got="$(gate "$g_f" "$g_s" "$g_l")"
            printf '     room() free=%-3s swap=%-4s load=%-2s -> %-6s (expected %s: %s)\n' "$g_f" "$g_s" "$g_l" "$got" "$expect" "$what"
            [ "$got" = "$expect" ] || wrong=$((wrong + 1))
        done
        if [ "$wrong" = "0" ]; then
            verdict 0 "swap read" "unreadable reads -1.0 and the shipped room() refuses it, and admits a reading it should"
        else
            verdict 1 "swap read" "$wrong answers wrong: unreadable swap reads $missing, 1900M reads $read_ok"
        fi
    fi
fi

# ---------------------------------------------------------------- G3 sleep markers
# `void_timings` protects every rate in the sweep, because perf_counter stops across macOS sleep. The
# counter is consumed with int(), and `grep -c` prints "0" *and* exits 1, so `|| echo 0` appended a
# second line on the ordinary no-sleep machine.
say ""
say "G3  sleep_markers on a machine with no sleep events (forced)"
fn="$(grep '^sleep_markers() {' "$HERE/port_flag_window.sh" | head -1)"
if [ -z "$fn" ]; then
    verdict 1 "sleep markers" "cannot find the function in the shipped script"
else
    live="$(bash -c "$fn; sleep_markers")"
    # A stub `pmset` that logs nothing makes grep -c take its zero path, which is the case in question.
    forced="$(bash -c "pmset() { printf 'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nWindowEvent: ServerBecameActive\n'; }; $fn; sleep_markers")"
    # And a log that does hold sleep entries, two of them: a counter that answers 0 to everything gives a
    # single int-able value too, and would never void a sweep that slept.
    counted="$(bash -c "pmset() { printf '2026-12-22 23:10:11 -0600 Sleep  Entering Sleep state due to Maintenance\nWindowEvent: ServerBecameActive\n2026-12-23 01:02:03 -0600 Sleep  Entering Sleep state due to Idle\n'; }; $fn; sleep_markers")"
    printf '     live pmset log: %s\n     stubbed (no matches): %q\n     stubbed (two sleep entries): %q\n' "$live" "$forced" "$counted"
    ok=0
    case "$forced" in *$'\n'*) ok=1;; esac
    if [ "$ok" = "1" ]; then
        verdict 1 "sleep markers" "the zero-match path still yields a multi-line value: $(printf '%s' "$forced" | tr '\n' '/')"
    elif ! python3 -c "import sys;int(sys.argv[1])" "$forced" 2>/dev/null; then
        verdict 1 "sleep markers" "int('$forced') raises, so validity.json is never written"
    elif [ "$forced" != "0" ] || [ "$counted" != "2" ]; then
        verdict 1 "sleep markers" "a log with no sleep entry counts $forced and one with two counts $counted"
    else
        verdict 0 "sleep markers" "no sleep entry gives a single int-able 0, and two entries count as 2"
    fi
fi

# ---------------------------------------------------------------- G4 the two ledgers on real data
say ""
say "G4  sweep + lane ledgers, run against committed results"
# Both windows aggregate their cell files into a table of deltas. One of them has raised AttributeError on
# real results since the day it was written, which is only visible if the block is executed.
first_results() { # <results prefix>: the first committed results directory of that kind, with its slash
    local d
    for d in "$HERE/results/$1-"*/; do
        if [ -d "$d" ]; then printf '%s\n' "$d"; return; fi
    done
}
ledger_case() { # file <heredoc marker> <results prefix> <expected ERE> [a prepared copy to run on instead]
    local file="$1" marker="$2" prefix="$3" expect="$4" copy="${5:-}"
    local block="$WORK/ledger-$file.py"
    extract_block "$HERE/$file" "$marker" >"$block"
    local d jsonf out
    d="$(first_results "$prefix")"
    jsonf="$d$prefix.json"
    if [ ! -s "$block" ]; then verdict 1 "$file ledger" "could not extract the block"; return; fi
    if [ ! -f "$jsonf" ]; then verdict 1 "$file ledger" "no $jsonf to exercise it"; return; fi
    printf '     %s <- %s\n' "$file" "${d##*results/}"
    out="$("$PY" "$block" "${copy:-$d}" 2>&1)"
    printf '%s\n' "$out" | grep -E "vs default|floor|\+\-?[0-9]|Traceback|Error|NOTE|REFUSED" | head -4 | sed 's/^/       /'
    if printf '%s' "$out" | grep -q "Traceback\|AttributeError"; then
        verdict 1 "$file ledger" "raises on real results"
    elif ! printf '%s' "$out" | grep -qE "$expect"; then
        verdict 1 "$file ledger" "no delta against the reference arm in its output on real results"
    else
        verdict 0 "$file ledger" "printed deltas on real results"
    fi
}
# The one committed port-flag results file is from 2026-12-20, before the ledger split its columns on a
# recorded `mode`: its rows say `"sampling": "greedy"` or `"sampled"` instead. This case looked for
# "ms vs ar", which the ledger stopped printing in the same change, and so it reported the ledger inert
# on any input at all. Now the deltas are computed on those real numbers, in a copy whose rows get their
# mode the way the window's merge step sets it, from the name of the cell file each row came from, and a
# delta is recognised by what the ledger prints for one: a signed difference and the floor it was held
# against.
with_modes() { # <results dir>: prints the path of a copy whose rows carry `mode`, or nothing
    local to="$WORK/ledger-modes"
    [ -f "$1/port-flags.json" ] || return 0
    mkdir -p "$to"
    cp "$1/validity.json" "$to/" 2>/dev/null
    "$PY" -c '
import json, sys
from pathlib import Path
src, to = Path(sys.argv[1]), Path(sys.argv[2])
d = json.loads((src / "port-flags.json").read_text())
for r in d["runs"]:
    cell = r.get("cell_file", "")
    r.setdefault("mode", "sampled" if cell.endswith("-sampled.json") else (
        "greedy" if cell.endswith("-greedy.json") else "unknown"))
(to / "port-flags.json").write_text(json.dumps(d))' "$1" "$to" && printf '%s\n' "$to"
}
delta_note=': [+-][0-9]+\.[0-9]+ (inside the [0-9.]+ ms floor|resolved \(floor [0-9.]+\)|undetermined: [a-z])'
d="$(first_results port-flags)"
ledger_case port_flag_window.sh 'python3 - "$OUT_DIR" <<' port-flags "$delta_note" "$(with_modes "$d")"
# "vs default" is in the lane ledger's header and in its note that no reference rows landed, so searching
# for it called a table with no delta in it "printed deltas". A delta is the signed figure that ends a row.
ledger_case lane_speed_window.sh '"$PY" - "$OUT_DIR" <<' lane-speed ' [+-][0-9]+\.[0-9]+ ms$'
# The same file as it is committed, with no mode on any row. The ledger refuses such rows, by design; it
# used to do so without a word and then explain the empty table as "no 'ar' rows landed", which was false.
# It must say how many rows it left out, and must not say that.
if [ -s "$WORK/ledger-port_flag_window.sh.py" ] && [ -f "${d}port-flags.json" ]; then
    out="$("$PY" "$WORK/ledger-port_flag_window.sh.py" "$d" 2>&1)"
    left_out="$(printf '%s\n' "$out" | sed -n 's|^REFUSED \([0-9]*\)/\([0-9]*\) timed rows: no recorded mode.*|\1 of \2|p')"
    has="$("$PY" -c 'import json,sys;print(sum("decode_ms_per_token" in r and "mode" not in r for r in json.load(open(sys.argv[1]))["runs"]))' "${d}port-flags.json")"
    printf '     rows with no mode: the file has %s, the ledger says it left out [%s]\n' "$has" "$left_out"
    if [ "$has" != 0 ] && [ "$left_out" = "$has of $has" ] && ! printf '%s' "$out" | grep -q "rows landed"; then
        verdict 0 "port_flag_window.sh ledger, no mode" "rows it cannot place are counted and named, not passed off as missing"
    else
        verdict 1 "port_flag_window.sh ledger, no mode" "the file has $has such rows; the ledger said [$left_out]$(printf '%s' "$out" | grep -q "rows landed" && echo " and that no 'ar' rows landed")"
    fi
else
    verdict 1 "port_flag_window.sh ledger, no mode" "no ledger block or no committed results to run it on"
fi

# ---------------------------------------------------------------- G5 TTFT noise floor
# The ledger's own note claims a delta below the within-arm spread is unresolved. With one cell per arm
# the spread is 0 by construction, so any delta reads RESOLVED -- a fabricated floor. These fixtures are
# deliberately n=1 and n=0 so the answer comes from the shipped code.
say ""
say "G5  ttft_plan_window.sh noise-floor verdict and digest gate"
block="$WORK/ttft_ledger.py"
extract_block "$HERE/ttft_plan_window.sh" '"$PY" - "$OUT_DIR" "$SLEEPS_BEFORE"' >"$block"
if [ ! -s "$block" ]; then
    verdict 1 "ttft verdict" "could not extract the ledger block"
else
    mk_cell() { # dir name binary words ttft sha
        printf '{"binary":"%s","words":%s,"ttft_s":%s,"total_s":9,"chars":40,"sha":"%s","usable":true,"prompt_tokens":%s}\n' \
            "$3" "$4" "$5" "$6" "$4" >"$1/cell-$2.json"
    }
    d="$WORK/n1"; mkdir -p "$d"
    mk_cell "$d" r1-b1 before 2422 0.5000 aaaa
    mk_cell "$d" r1-a1 after 2422 0.5001 bbbb
    out="$("$PY" "$block" "$d" 0 0 sha1 sha2 2>&1)"
    printf '%s\n' "$out" | grep -E "noise floor|RESOLVED|n below|identical" | sed 's/^/     n=1: /'
    # Each answer below is looked for, not its opposite's absence. These verdicts used to be "no RESOLVED
    # in the output" and "no 'size: True' in the output", which a ledger that raised, or that took no cell
    # of the fixture, satisfied without deciding anything.
    heard="$(printf '%s\n' "$out" | grep -E "Error|Traceback|cells, " | tail -1)"
    if printf '%s' "$out" | grep -q "RESOLVED"; then
        verdict 1 "ttft verdict" "n=1 per arm still declares a 0.0001 s delta RESOLVED"
    elif printf '%s' "$out" | grep -q "n below .* per arm, no noise floor"; then
        verdict 0 "ttft verdict" "n=1 refuses to price the noise floor"
    else
        verdict 1 "ttft verdict" "the n=1 fixture never reached the verdict (it said: ${heard:-nothing})"
    fi
    # The n=1 fixture's two arms served different text, and the gate has to say so.
    if printf '%s' "$out" | grep -q "prompt size: False (1 size(s) compared)"; then
        verdict 0 "ttft digest gate" "two builds that served different text are not reported as identical"
    else
        verdict 1 "ttft digest gate" "different text in the two arms was not reported as different (it said: $(printf '%s\n' "$out" | grep "prompt size:" | sed 's/.*prompt size: //' | tail -1))"
    fi
    d="$WORK/n3"; mkdir -p "$d"
    mk_cell "$d" b1 before 2422 0.5000 aaaa; mk_cell "$d" b2 before 2422 0.5100 aaaa
    mk_cell "$d" b3 before 2422 0.5050 aaaa
    mk_cell "$d" a1 after 2422 0.5050 aaaa; mk_cell "$d" a2 after 2422 0.5150 aaaa
    mk_cell "$d" a3 after 2422 0.5100 aaaa
    out="$("$PY" "$block" "$d" 0 0 sha1 sha2 2>&1)"
    printf '%s\n' "$out" | grep -E "noise floor|RESOLVED" | sed 's/^/     n=3 noise: /'
    if printf '%s\n' "$out" | grep -q "inside the noise floor"; then
        verdict 0 "ttft verdict" "a 0.005 s delta against a 0.010 s spread is called noise"
    else
        verdict 1 "ttft verdict" "a 0.005 s delta against a 0.010 s spread was not called noise"
    fi
    # The same text in both arms of that fixture is the one case the gate may call identical.
    if printf '%s' "$out" | grep -q "prompt size: True (1 size(s) compared)"; then
        verdict 0 "ttft digest gate" "two builds that served the same text are reported as identical"
    else
        verdict 1 "ttft digest gate" "the same text in both arms was not reported as identical (it said: $(printf '%s\n' "$out" | grep "prompt size:" | sed 's/.*prompt size: //' | tail -1))"
    fi
    # And a delta the spread cannot explain, 0.055 s against 0.010 s: a ledger that calls everything noise
    # passes every case above.
    d="$WORK/n3r"; mkdir -p "$d"
    mk_cell "$d" b1 before 2422 0.5000 aaaa; mk_cell "$d" b2 before 2422 0.5100 aaaa
    mk_cell "$d" b3 before 2422 0.5050 aaaa
    mk_cell "$d" a1 after 2422 0.5550 aaaa; mk_cell "$d" a2 after 2422 0.5650 aaaa
    mk_cell "$d" a3 after 2422 0.5600 aaaa
    out="$("$PY" "$block" "$d" 0 0 sha1 sha2 2>&1)"
    printf '%s\n' "$out" | grep -E "noise floor|RESOLVED" | sed 's/^/     n=3 clear: /'
    if printf '%s\n' "$out" | grep -q -- "-> RESOLVED"; then
        verdict 0 "ttft verdict" "a 0.055 s delta against a 0.010 s spread is resolved"
    else
        verdict 1 "ttft verdict" "a 0.055 s delta against a 0.010 s spread was not resolved"
    fi
    d="$WORK/n0"; mkdir -p "$d"
    mk_cell "$d" b1 before 2422 0.5000 aaaa
    out="$("$PY" "$block" "$d" 0 0 sha1 sha2 2>&1)"
    printf '%s\n' "$out" | grep -E "identical|no comparison" | sed 's/^/     n=0 digest: /'
    if printf '%s' "$out" | grep -q "size: True"; then
        verdict 1 "ttft digest gate" "reports digests identical with no after-arm cell to compare"
    elif printf '%s' "$out" | grep -q "prompt size: no comparable prompt size"; then
        verdict 0 "ttft digest gate" "an empty comparison is not reported as identical"
    else
        verdict 1 "ttft digest gate" "the n=0 fixture never reached the digest gate (it said: $(printf '%s\n' "$out" | grep -E "Error|Traceback|cells, " | tail -1))"
    fi
fi

# ---------------------------------------------------------------- G6 nightly step-1 aggregator
say ""
say "G6  plan_gate_nightly.sh step-1 aggregator"
block="$WORK/nightly.py"
extract_block "$HERE/plan_gate_nightly.sh" '"$PY" - "$OUT_DIR" <<' >"$block"
[ -s "$block" ] || awk '/^import json, statistics as st, sys$/{f=1} f && $0=="EOF"{exit} f' \
    "$HERE/plan_gate_nightly.sh" >"$block"
if [ ! -s "$block" ]; then
    verdict 1 "nightly aggregator" "could not extract the step-1 block"
else
    d="$WORK/nogruby"; mkdir -p "$d"
    printf 'fail: 0 test run\n' >"$d/kernels-pass1-off.out"
    printf 'fail: 0 test run\n' >"$d/kernels-pass2-off.out"
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1; rc=$?
    printf '     dead passes: rc=%s  %s\n' "$rc" "$(tail -1 "$d/agg.out")"
    rows="$("$PY" -c "import json;d=json.load(open('$d/kernels.json'));print(len(d['rows']),d.get('step1_missing','NO MARKER'))" 2>/dev/null)"
    printf '     kernels.json: %s\n' "$rows"
    case "$rows" in
        "0 NO MARKER"*) verdict 1 "nightly aggregator" "writes 0 rows with no marker and rc=$rc";;
        0*) [ "$rc" != "0" ] || verdict 1 "nightly aggregator" "0 rows but rc=0: the chain cannot see the failure"
            verdict 0 "nightly aggregator" "empty table is marked and exits $rc";;
        *) verdict 1 "nightly aggregator" "unexpected: $rows";;
    esac
    # The fixture rows below predated two rules the aggregator has since gained: it refuses any row that
    # does not say `"mapped":false` (the served call shape), and it decides nothing where both arms report
    # the same tile plan. Rows with no `mapped` key and one plan string for both arms were all refused, so
    # the three checks that follow called the aggregator inert whatever it did. A row now says which call
    # shape it timed and the two arms carry different plans, as the bench's own rows do.
    row() { # tokens routes apart_ms paired_ms plan [mapped]
        printf '{"tokens":%s,"routes":%s,"skew":"even","mapped":%s,"apart_ms":%s,"paired_ms":%s,"paired_plan":"%s"}\n' \
            "$1" "$2" "${6:-false}" "$3" "$4" "$5"
    }
    shipped_plan="tm=2 tn=2 rg=2 tx=32"
    armed_plan="tm=4 tn=4 rg=2 tx=32"
    said() { # <fixture dir> <routes>: the aggregator's table line for that width, or what it said instead
        local line
        line="$(grep -E "^ *$2 " "$1/agg.out" | tail -1)"
        printf '%s\n' "${line:-no row; it said: $(head -1 "$1/agg.out")}"
    }
    # Single-sample columns must not buy a verdict: spread of one value is zero by construction.
    d="$WORK/n1"; mkdir -p "$d"
    row 2422 19376 2.272 2.078 "$shipped_plan" >"$d/kernels-pass1-off.out"
    row 2422 19376 9.900 9.950 "$armed_plan" >"$d/kernels-pass1-armed.out"
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1
    got="$(said "$d" 19376)"
    printf '     n=1 per column: %s\n' "$got"
    case "$got" in
        "no row;"*) verdict 1 "nightly aggregator" "the n=1 fixture never reached the classifier ($got)";;
        *"n below 2"*"no noise floor"*) verdict 0 "nightly aggregator" "one sample per column is named, not judged";;
        *) verdict 1 "nightly aggregator" "a single armed sample bought a verdict";;
    esac
    # The contamination fix: each column must come only from its own passes. Pooled, the shipped and
    # armed medians here would both read 6.014 and the apart one 6.086.
    d="$WORK/contam"; mkdir -p "$d"
    for pass in 1 2; do
        row 2422 19376 2.272 2.078 "$shipped_plan" >"$d/kernels-pass$pass-off.out"
        row 2422 19376 9.900 9.950 "$armed_plan" >"$d/kernels-pass$pass-armed.out"
    done
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1
    cols="$("$PY" -c 'import json,sys;r=json.load(open(sys.argv[1]))["rows"][0];print(r["apart_ms"],r["paired_shipped_ms"],r["paired_armed_ms"])' "$d/kernels.json" 2>/dev/null)"
    printf '     apart, shipped, armed medians from 2.272, 2.078, 9.95: %s\n' "${cols:-$(said "$d" 19376)}"
    case "$cols" in
        "2.272 2.078 9.95") verdict 0 "nightly aggregator" "each column comes only from its own passes";;
        "") verdict 1 "nightly aggregator" "the isolation fixture never reached the table ($(said "$d" 19376))";;
        *) verdict 1 "nightly aggregator" "a column is not isolated to its own passes (apart, shipped, armed: got $cols)";;
    esac
    # And the classifier must be able to answer both ways, or it is a constant.
    d="$WORK/flip"; mkdir -p "$d"
    for pass in 1 2; do
        { row 2422 19376 2.272 2.078 "$shipped_plan"; row 8022 64176 5.504 5.932 "$shipped_plan"; } >"$d/kernels-pass$pass-off.out"
        { row 2422 19376 1.900 1.850 "$armed_plan"; row 8022 64176 6.100 6.400 "$armed_plan"; } >"$d/kernels-pass$pass-armed.out"
    done
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1
    printf '     opposite-sign fixtures: %s\n' "$(grep -E '^ *(19376|64176) ' "$d/agg.out" | sed 's/.*  //' | tr '\n' '|')"
    if ! grep -qE '^ *(19376|64176) ' "$d/agg.out"; then
        verdict 1 "nightly aggregator" "the opposite-sign fixture never reached the classifier ($(said "$d" 19376))"
    elif [ "$(grep -c "wins" "$d/agg.out")" = "2" ] \
        && [ "$(grep -c "Python's plan wins" "$d/agg.out")" = "1" ] \
        && [ "$(grep -c "down-style plan wins" "$d/agg.out")" = "1" ]; then
        verdict 0 "nightly aggregator" "the classifier answers in both directions"
    else
        verdict 1 "nightly aggregator" "the classifier cannot answer both directions"
    fi
    # The three rules these fixtures have to get past are guards too, and each has to be able to say no.
    # A delta smaller than the spread between passes is noise: shipped 2.00 and 2.40, armed 2.05 and 2.25.
    d="$WORK/noise"; mkdir -p "$d"
    row 2422 19376 2.272 2.000 "$shipped_plan" >"$d/kernels-pass1-off.out"
    row 2422 19376 2.272 2.400 "$shipped_plan" >"$d/kernels-pass2-off.out"
    row 2422 19376 2.272 2.050 "$armed_plan" >"$d/kernels-pass1-armed.out"
    row 2422 19376 2.272 2.250 "$armed_plan" >"$d/kernels-pass2-armed.out"
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1
    got="$(said "$d" 19376)"
    printf '     delta -0.05 inside a 0.40 spread: %s\n' "${got##*  }"
    case "$got" in
        "no row;"*) verdict 1 "nightly aggregator" "the noise fixture never reached the classifier ($got)";;
        *"inside noise"*) verdict 0 "nightly aggregator" "a delta inside the spread is not given a direction";;
        *) verdict 1 "nightly aggregator" "a delta inside the spread was given a direction ($got)";;
    esac
    # Both arms on one plan is an arm against itself, however far apart the two medians land.
    d="$WORK/sameplan"; mkdir -p "$d"
    for pass in 1 2; do
        row 2422 19376 2.272 2.078 "$shipped_plan" >"$d/kernels-pass$pass-off.out"
        row 2422 19376 1.900 1.850 "$shipped_plan" >"$d/kernels-pass$pass-armed.out"
    done
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1
    got="$(said "$d" 19376)"
    printf '     one plan in both arms, armed 0.23 faster: %s\n' "${got##*  }"
    case "$got" in
        "no row;"*) verdict 1 "nightly aggregator" "the one-plan fixture never reached the classifier ($got)";;
        *"plans identical"*"nothing to decide"*) verdict 0 "nightly aggregator" "one plan in both arms decides nothing";;
        *) verdict 1 "nightly aggregator" "an arm compared against itself was given a verdict ($got)";;
    esac
    # A row timed through the mapped call, or one that does not say which call it timed, answers a
    # different question and must stay out of the table: here that is every 19376 row, mapped in pass 1
    # and unmarked in pass 2, beside 64176 rows that do report the served call.
    d="$WORK/mapped"; mkdir -p "$d"
    for pass in 1 2; do
        { row 2422 19376 2.272 2.078 "$shipped_plan" true; row 8022 64176 5.504 5.932 "$shipped_plan"; } >"$d/kernels-pass$pass-off.out"
        { row 2422 19376 1.900 1.850 "$armed_plan" true; row 8022 64176 6.100 6.400 "$armed_plan"; } >"$d/kernels-pass$pass-armed.out"
    done
    for f in "$d"/kernels-pass2-*.out; do
        sed 's/"mapped":true,//' "$f" >"$f.tmp" && mv "$f.tmp" "$f"
    done
    "$PY" "$block" "$d" >"$d/agg.out" 2>&1
    kept="$("$PY" -c 'import json,sys;d=json.load(open(sys.argv[1]));print(",".join(str(r["routes"]) for r in d["rows"]) or "none", d["rows_refused_wrong_call_shape"], d["rows_seen"])' "$d/kernels.json" 2>/dev/null)"
    printf '     widths kept, rows refused, rows seen: %s  (%s)\n' "${kept:-no kernels.json}" "$(grep -m1 '^REFUSED' "$d/agg.out" | cut -c1-60)"
    if [ "$kept" = "64176 4 8" ] && grep -q '^REFUSED 4/8 rows' "$d/agg.out"; then
        verdict 0 "nightly aggregator" "mapped and unmarked rows are refused, served rows are kept"
    elif [ "${kept%% *}" = "none" ]; then
        verdict 1 "nightly aggregator" "the rows that did time the served call were refused as well (kept, refused, seen: $kept)"
    else
        verdict 1 "nightly aggregator" "rows that did not time the served call reached the table (kept, refused, seen: ${kept:-nothing written})"
    fi
fi

# ---------------------------------------------------------------- G7 driver on a fully failed cell
# Reproduces the 2026-12-20 100625 failure: a cell whose port is already bound by a server a SIGKILLed
# neighbour left behind. The driver used to die with StopIteration from `next(iter(rows))`, which hid the
# cause, and the ledger could not tell a failed cell from a thin one.
say ""
say "G7  bench_port_fixes.py on a cell where every arm errors (port held)"
DRIVER="$HERE/../../../scripts/bench/qwen4_port/bench_port_fixes.py"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PORT="${AUDIT_PORT:-8099}"
if [ ! -f "$PACK/tokenizer-compat/tokenizer.json" ]; then
    # The prompt builder reads a real tokenizer, so a fake pack would abort before reaching the summary
    # path this case is about. Say so instead of reporting the guard inert.
    verdict 1 "driver rc" "skipped: $PACK has no tokenizer-compat/tokenizer.json"
else
"$PY" -c "
import socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(('127.0.0.1', $PORT)); s.listen(1)
sys.stderr.write('holder up\n'); sys.stderr.flush()
time.sleep(120)" >"$WORK/holder.log" 2>&1 &
holder=$!
sleep 1
if ! kill -0 "$holder" 2>/dev/null; then
    verdict 1 "driver rc" "could not bind the fixture port $PORT"
else
    out="$("$PY" "$DRIVER" --pack "$PACK" --bin "x=$DRIVER::--no-session-bank" \
        --rounds 1 --port "$PORT" --short-tokens 8 --long-tokens 8 --long-prompt-tokens 8 \
        --sampling greedy --quiet-load 9999 --quiet-gpu 100 --quiet-hold-s 0 \
        --quiet-deadline-s 20 --run-load 9999 --mem-min 0 --out "$WORK/g7.json" 2>&1)"
    rc=$?
    kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null
    printf '     rc=%s\n' "$rc"
    printf '%s\n' "$out" | grep -E "NO ROWS|CELL INCOMPLETE|StopIteration|Traceback" | head -3 | sed 's/^/       /'
    if printf '%s' "$out" | grep -q "StopIteration"; then
        verdict 1 "driver rc" "still raises StopIteration instead of naming the empty summary"
    elif [ "$rc" = "0" ]; then
        verdict 1 "driver rc" "exited 0 having landed zero runs"
    elif ! printf '%s' "$out" | grep -q "NO ROWS\|CELL INCOMPLETE"; then
        verdict 1 "driver rc" "failed with rc=$rc but printed no reason"
    elif ! printf '%s' "$out" | grep -q "NO ROWS .*first error: .*port $PORT is already in use"; then
        # Either line used to be enough here. The count alone then passed with the cause gone, and a cell
        # that fails without saying a server holds its port is the failure this case reproduces.
        verdict 1 "driver rc" "failed with rc=$rc without naming the cause, the port that is held"
    elif ! printf '%s' "$out" | grep -q "CELL INCOMPLETE: 0 runs landed"; then
        verdict 1 "driver rc" "named the cause but did not say the cell landed no runs"
    else
        verdict 0 "driver rc" "names the held port as the cause, says no run landed, and exits $rc"
    fi
fi
fi

# ---------------------------------------------------------------- G8 lane window: quiet is asked before the lock
# On 2026-12-22 lane_speed_window.sh took the model-load lock on memory alone and then waited inside it
# for the driver's quiet gate: ten hours at a load over 100, nothing measured, everything else locked out. The
# gate is now asked first. Three things would make that inert: a gate that admits a busy machine, a loop
# that takes the lock without asking, and a stopped window that leaves its queue marker behind. The
# first runs the shipped block against the real driver on forced readings. The other two run the shipped
# script whole against a stand-in HOME, driver and binary, so no real lock, server or model is involved.
say ""
say "G8  lane_speed_window.sh quiet gate, asked before the lock"
# A window's shipped block against the real driver, on forced readings: load, gpu, free percent, against
# that window's limits (load <= 5.0, gpu <= 12%, and its own floor for free memory). The admitted case
# matters as much as the refused ones: a block that cannot run refuses everything.
quiet_block_case() { # <verdict label> <window script> <its free percent floor>
    local label="$1" block="$WORK/quiet_outside-$2.py" inert=0 shape got readings
    extract_block "$HERE/$2" '"$PY" - "$WORKTREE/scripts/bench/qwen4_port"' >"$block"
    if [ ! -s "$block" ]; then
        verdict 1 "$label" "could not extract the block"
        return
    fi
    for shape in "35 0 90|refuse" "3 0 90|admit" "3 none 90|refuse" "3 60 90|refuse" "3 0 10|refuse"; do
        read -r -a readings <<<"${shape%%|*}"
        if "$PY" "$block" "$HERE/../../../scripts/bench/qwen4_port" 5.0 12 "$3" 0 "${readings[@]}" \
            >"$WORK/quiet-block.out" 2>&1; then got=admit; else got=refuse; fi
        printf '     load/gpu/free %-10s -> %s\n' "${readings[*]}" "$got"
        [ "$got" = "${shape#*|}" ] || inert=$((inert + 1))
    done
    if [ "$inert" = "0" ]; then
        verdict 0 "$label" "refuses high load, a busy or unreadable GPU and low memory; admits a quiet machine"
    else
        verdict 1 "$label" "$inert of 5 readings answered wrong: $(tail -1 "$WORK/quiet-block.out")"
    fi
}
quiet_block_case "quiet gate" lane_speed_window.sh 40

home="$WORK/g8-home"; tree="$WORK/g8-tree"
locks="$home/.mtplx/locks"
mkdir -p "$locks/m5-window-queued" "$tree/scripts/bench/qwen4_port" \
    "$tree/rust/tools/parity/results/fullpack-20261219"
: >"$tree/rust/tools/parity/results/fullpack-20261219/production.env"
: >"$tree/rust/tools/parity/stock.env"
# The stand-in driver writes down whether the lock was held each time it was asked, and with which
# limits, is busy while `$HOME/busy` exists, and with `$HOME/raise-priority` there puts a priority flag
# up while it is being asked. Run as a cell it writes down each start and the limits it was given, and
# leaves at once with the code in `$HOME/cell-rc` if that file is there. `$HOME/cell-rc-first` is the
# same for one cell only, the first to find it; with `busy-after` there the machine is busy from that
# cell on, and with `priority-after` the priority flag is up from then. With `sleep-in-cell` the machine
# sleeps during every cell. With `slow-first-ask` the gate takes five seconds over its first answer.
# With `cell-rows` a cell writes one timed row and leaves with 0: see G17, which names the cells that
# sleep, are refused once, fail with no row, or leave the machine busy behind them.
cat >"$tree/scripts/bench/qwen4_port/bench_port_fixes.py" <<'EOF'
import os
import time
from pathlib import Path


def wait_quiet(load_max, gpu_max, mem_min, hold_s, deadline_s):
    home = Path(os.environ["HOME"])
    slow = home / "slow-first-ask"
    if slow.exists():
        slow.unlink()
        time.sleep(5)
    with open(home / "asked", "a") as asked:
        asked.write("held\n" if (home / ".mtplx/locks/m5-model-load").is_dir() else "free\n")
    (home / "asked-limits").write_text(f"{float(load_max)} {int(gpu_max)} {int(mem_min)} {float(hold_s)}")
    if (home / "raise-priority").exists():
        (home / ".mtplx/locks/m5-window-priority").mkdir(exist_ok=True)
        (home / ".mtplx/locks/m5-window-priority/audit").touch()
    if (home / "busy").exists():
        raise TimeoutError("stand-in driver is busy")
    return {"stand_in": True}


if __name__ == "__main__":  # run as the driver: stay up until stopped, and say what a stop found
    import signal
    import sys
    import time

    home = Path(os.environ["HOME"])

    def stopped(signum, frame):
        time.sleep(1)  # still shutting down: the lock must not go back before this returns
        held = (home / ".mtplx/locks/m5-model-load").is_dir()
        (home / "driver-stopped").write_text("held" if held else "free")
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stopped)
    with open(home / "cells", "a") as cells:
        cells.write("cell\n")
    given = [str(kind(sys.argv[sys.argv.index(name) + 1]))
             for name, kind in (("--quiet-load", float), ("--quiet-gpu", int), ("--mem-min", int),
                                ("--quiet-hold-s", float)) if name in sys.argv]
    (home / "cell-limits").write_text(" ".join(given))
    if (home / "sleep-in-cell").exists():
        with open(home / "sleeps", "a") as sleeps:
            sleeps.write("Entering Sleep\n")
    if (home / "cell-rows").exists():
        import json

        out = Path(sys.argv[sys.argv.index("--out") + 1])

        def named(hook):  # this cell is the one the case named in that file
            return (home / hook).exists() and (home / hook).read_text().split() == [out.stem]

        quiet = (home / "cell-rows").read_text().strip()  # what the stand-in `sysctl` says on a quiet machine
        load = home / "load-now"
        if load.read_text().strip() != quiet:
            # The cell before this one left the machine busy, and the window has read that as this
            # cell started. Quiet again from here, a whole second on: the readings are in whole seconds.
            load.write_text(quiet)
            time.sleep(1.1)
        if named("sleep-cell"):
            with open(home / "sleeps", "a") as sleeps:
                sleeps.write("Entering Sleep\n")
        if named("refuse-cell"):
            (home / "refuse-cell").unlink()
            sys.exit(75)
        if named("fail-cell"):
            sys.exit(1)
        busy = named("busy-cell")
        label = sys.argv[sys.argv.index("--bin") + 1].split("=", 1)[0]
        out.write_text(json.dumps({"errors": [], "runs": [{
            "variant": label, "prompt": "short", "decode_ms_per_token": 99.0 if busy else 10.0,
            "text_sha": "same", "load1_after": float(quiet), "server_timings": {"draft_n": 5}}]}))
        if busy:
            time.sleep(1.1)
            load.write_text("9.5")
        sys.exit(0)
    first = home / "cell-rc-first"
    if first.exists():
        code = int(first.read_text())
        first.unlink()
        if (home / "busy-after").exists():
            (home / "busy").touch()
        if (home / "priority-after").exists():
            (home / ".mtplx/locks/m5-window-priority").mkdir(exist_ok=True)
            (home / ".mtplx/locks/m5-window-priority/audit").touch()
        sys.exit(code)
    if (home / "cell-rc").exists():
        sys.exit(int((home / "cell-rc").read_text()))
    (home / "driver.pid").write_text(str(os.getpid()))
    while True:
        time.sleep(1)
EOF
# `/usr/bin/true` as the binary unless one is given: the window's preflight then aborts before any server
# or driver starts. `exec`, so that in the background `$!` is the window itself and not a shell around it:
# the window names its queue marker after its own pid, and a stop sent to a wrapper would leave the window
# running.
LANE_PORT="${AUDIT_LANE_PORT:-18797}"
export AUDIT_PY="$PY" # the stand-in server below is a script, and it needs a Python to answer with
lane_window() { # <out dir> [binary]
    HOME="$home" WORKTREE="$tree" PY="$PY" RS="${2:-/usr/bin/true}" EVICT=0 PORT="$LANE_PORT" \
        POLL_S=1 MIN_FREE_GIB=0 MAX_SWAP_USED_GIB=100000 OUT_DIR="$1" exec bash "$HERE/lane_speed_window.sh"
}
ended() { # <pid> <seconds>: 0 once the process is gone
    local i
    for ((i = 0; i < $2; i++)); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done
    return 1
}

# Busy first: the window must keep asking, hold no lock, and take its marker with it when stopped.
: >"$home/busy"
lane_window "$WORK/g8-busy" &
pid=$!
for _ in $(seq 1 30); do
    grep -q "stand-in driver is busy" "$WORK/g8-busy/window.log" 2>/dev/null && break
    sleep 1
done
waited="$(grep -c "stand-in driver is busy" "$WORK/g8-busy/window.log" 2>/dev/null)"
lock_while_busy=free; [ -d "$locks/m5-model-load" ] && lock_while_busy=held
marker_while_busy=absent; [ -e "$locks/m5-window-queued/lane-speed-$pid" ] && marker_while_busy=present
kill "$pid" 2>/dev/null
if ended "$pid" 30; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
left="$(find "$locks/m5-window-queued" -type f | wc -l | tr -d ' ')"
printf '     busy: asked %s time(s), lock %s, marker %s; stopped rc=%s, markers left %s\n' \
    "${waited:-0}" "$lock_while_busy" "$marker_while_busy" "$rc" "$left"
if [ "${waited:-0}" -ge 1 ] && [ "$lock_while_busy" = free ] && [ "$marker_while_busy" = present ] \
    && [ "$rc" = 143 ] && [ "$left" = 0 ] && ! grep -q held "$home/asked"; then
    verdict 0 "lane wait" "a busy machine is waited out with no lock held, and a stop removes the queue marker"
else
    verdict 1 "lane wait" "busy run: asked=${waited:-0} lock=$lock_while_busy marker=$marker_while_busy rc=$rc left=$left"
fi

# Then quiet: the lock is taken, and only after the gate was asked with the lock still free.
rm -f "$home/busy" "$home/asked"
lane_window "$WORK/g8-quiet" &
pid=$!
if ended "$pid" 120; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
asked="$(tr '\n' ' ' <"$home/asked" 2>/dev/null)"
order="$(grep -n "quiet outside the lock\|lock taken\|lock released" "$WORK/g8-quiet/window.log" 2>/dev/null \
    | sed 's/^[0-9]*:[0-9:]* //; s/[;:].*//' | tr '\n' '>' )"
left="$(find "$locks" -mindepth 1 \( -type f -o -name m5-model-load \) | wc -l | tr -d ' ')"
printf '     quiet: gate asked with the lock [%s]; log order %s rc=%s, lock or markers left %s\n' \
    "${asked% }" "$order" "$rc" "$left"
if [ "${asked% }" = free ] && [ "$order" = "quiet outside the lock>lock taken>lock released>" ] \
    && [ "$rc" = 1 ] && [ "$left" = 0 ]; then
    verdict 0 "lane lock" "the lock is taken only after the gate admits, and is given back"
else
    verdict 1 "lane lock" "quiet run: asked=[${asked% }] order=$order rc=$rc left=$left"
fi

# ---------------------------------------------------------------- G9 a stop once the lock is held
# `trap release EXIT TERM INT` gave the lock back on a stop and then let the script carry on: a TERM
# during the preflight restored production and went on to start the driver with no lock held. A stop
# during the run did nothing until the run was over, because bash acts on a signal only when the command
# in hand returns. And a TERM sent to the driver itself left the server it had started running, because
# Python's default for TERM skips every `finally`. Three cases, each of which hangs or leaves a process
# behind on that code: the real driver stopped while its server holds a request, and the shipped window
# stopped during its preflight and during its run, against the stand-ins above.
say ""
say "G9  a stop once the lock is held: bench_port_fixes.py and lane_speed_window.sh"
# Stand-in for `mtplx-rs serve`: answers /health unless `$HOME/no-health` exists, and never answers a POST.
cat >"$WORK/g9-server" <<'EOF'
#!/bin/bash
case " $* " in
    *" --help "*) echo "      --adaptive-block-width"; exit 0 ;;
    *" --version "*) echo "stand-in 0"; exit 0 ;;
esac
port=""
while [ $# -gt 0 ]; do [ "$1" = "--port" ] && port="$2"; shift; done
echo $$ >"$HOME/server.pid"
[ -e "$HOME/no-health" ] && exec sleep 600
exec "$AUDIT_PY" - "$port" "$HOME/server.asked" <<'PY'
import http.server, sys, time
from pathlib import Path


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"status":"ok","ok":true,"model":"stand-in"}'  # the driver reads `status`, ttft_one.py `ok`
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        Path(sys.argv[2]).write_text("asked")
        time.sleep(600)

    def log_message(self, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
PY
EOF
chmod +x "$WORK/g9-server"
fresh() { # each case starts from an empty stand-in home, whatever the one before it left
    rm -f "$home"/asked "$home"/busy "$home"/no-health "$home"/server.pid "$home"/server.asked \
        "$home"/driver.pid "$home"/driver-stopped "$home"/builds "$home"/slow-build \
        "$home"/hold "$home"/steps "$home"/step.pid "$home"/grand.pid "$home"/step-stopped \
        "$home"/launchctl "$home"/curl "$home"/rival "$home"/asked-limits "$home"/cells \
        "$home"/cell-limits "$home"/cell-rc "$home"/raise-priority "$home"/cell-rc-first \
        "$home"/busy-after "$home"/sleep-in-cell "$home"/sleeps "$home"/no-restore \
        "$home"/rival-at-memory "$home"/chain-deadline "$home"/stop-at-mkdir "$home"/stop-at-rm \
        "$home"/stopped-at "$home"/lock-step-done "$home"/owner-unwritable "$home"/slow-first-ask \
        "$home"/priority-after "$home"/slow-restore "$home"/curl-fails-once "$home"/cell-rows \
        "$home"/load-now "$home"/sleep-cell "$home"/refuse-cell "$home"/fail-cell "$home"/busy-cell "$home"/gate-args \
        "$locks/m5-window-stop-port-flags"
    # The priority flag is a directory with something in it. Down, it is there and empty, as it is on
    # the machine: a window that took the directory itself for a raised flag would never start.
    rm -rf "$locks/m5-window-priority"
    mkdir -p "$locks/m5-window-priority"
    : >"$home/production-up" # G11's stand-in production serve is resident until a window evicts it
    rm -rf "$locks/m5-model-load"
    rm -f "$locks/m5-window-queued/"*
}
alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; } # <pid file>
reap() { local f; for f in "$@"; do [ -s "$f" ] && kill -9 "$(cat "$f")" 2>/dev/null; done; return 0; }
held_or_left() { find "$locks" -mindepth 1 \( -type f -o -name m5-model-load \) | wc -l | tr -d ' '; }

# The real driver, stopped while the server it started is holding its first request.
if [ ! -f "$PACK/tokenizer-compat/tokenizer.json" ]; then
    verdict 1 "driver stop" "skipped: $PACK has no tokenizer-compat/tokenizer.json"
else
    fresh
    HOME="$home" "$PY" "$DRIVER" --pack "$PACK" --bin "x=$WORK/g9-server::--no-session-bank" \
        --rounds 1 --port "$LANE_PORT" --short-tokens 8 --long-tokens 8 --long-prompt-tokens 8 \
        --sampling greedy --quiet-load 9999 --quiet-gpu 100 --quiet-hold-s 0 \
        --quiet-deadline-s 20 --run-load 9999 --mem-min 0 --out "$WORK/g9-driver.json" >"$WORK/g9-driver.out" 2>&1 &
    pid=$!
    for _ in $(seq 1 90); do
        [ -e "$home/server.asked" ] && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    if [ ! -e "$home/server.asked" ]; then
        kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        verdict 1 "driver stop" "the driver never reached a request: $(tail -1 "$WORK/g9-driver.out")"
    else
        kill "$pid"
        if ended "$pid" 40; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
        server=gone; alive "$home/server.pid" && server=running
        printf '     driver stopped while its server held a request: rc=%s, server %s\n' "$rc" "$server"
        if [ "$rc" = 143 ] && [ "$server" = gone ]; then
            verdict 0 "driver stop" "a TERM leaves through the driver's finally blocks, which stop its server"
        else
            verdict 1 "driver stop" "rc=$rc and the server it started is $server"
        fi
    fi
    reap "$home/server.pid"
fi

# The window, stopped during its preflight: the server has not answered /health yet.
fresh; : >"$home/no-health"
lane_window "$WORK/g9-preflight" "$WORK/g9-server" &
pid=$!
for _ in $(seq 1 60); do
    [ -s "$home/server.pid" ] && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
done
sleep 1
# The stop has to land in the preflight. A window that was still in its queue ends with nothing running
# and nothing left as well, and this case said "its server is stopped" of a server that never started.
preflight=never; alive "$home/server.pid" && preflight=up
kill "$pid" 2>/dev/null
if ended "$pid" 20; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
server=gone; alive "$home/server.pid" && server=running
driver=never; [ -e "$home/driver.pid" ] && driver=started
left="$(held_or_left)"
printf '     stopped in the preflight: preflight server %s when stopped; rc=%s, preflight server %s, driver %s, lock or markers left %s\n' \
    "$preflight" "$rc" "$server" "$driver" "$left"
if [ "$preflight" != up ]; then
    verdict 1 "lane stop, preflight" "the window never started its preflight server, so the stop met no preflight (rc=$rc left=$left)"
elif [ "$rc" = 143 ] && [ "$server" = gone ] && [ "$driver" = never ] && [ "$left" = 0 ]; then
    verdict 0 "lane stop, preflight" "the window ends: its server is stopped, the lock goes back, no driver starts"
else
    verdict 1 "lane stop, preflight" "rc=$rc server=$server driver=$driver left=$left"
fi
reap "$home/server.pid" "$home/driver.pid"

# The window, stopped during its run: the driver is up and has not finished.
fresh
lane_window "$WORK/g9-run" "$WORK/g9-server" &
pid=$!
for _ in $(seq 1 90); do
    [ -s "$home/driver.pid" ] && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
done
kill "$pid" 2>/dev/null
if ended "$pid" 20; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
found="$(cat "$home/driver-stopped" 2>/dev/null)"
driver=gone; alive "$home/driver.pid" && driver=running
[ -s "$home/driver.pid" ] || driver=never
left="$(held_or_left)"
printf '     stopped in the run: rc=%s, driver %s, lock when the driver finished stopping [%s], lock or markers left %s\n' \
    "$rc" "$driver" "$found" "$left"
if [ "$rc" = 143 ] && [ "$driver" = gone ] && [ "$found" = held ] && [ "$left" = 0 ]; then
    verdict 0 "lane stop, run" "the driver is stopped at once and the lock goes back only after it has gone"
else
    verdict 1 "lane stop, run" "rc=$rc driver=$driver lock-at-driver-stop=[$found] left=$left"
fi
reap "$home/server.pid" "$home/driver.pid"

# ---------------------------------------------------------------- G10 the same stop, in the other windows
# `port_flag_window.sh` and `ttft_plan_window.sh` carried the lane window's `trap release EXIT TERM INT`
# and ran their cells in the foreground, and `ttft_one.py` had the driver's default for TERM. Each added
# something of its own. The port-flag window set no trap until the lock was held, so one stopped in the
# queue left its marker behind. The TTFT window's release returns the shared checkout to `origin/main`,
# and it ran from the queue too, under whichever window held the lock and was building there. Its builds
# are the one thing a stop waits for: cargo does not pass a TERM on to its compilers, which would go on
# writing to the shared target directory after the lock had gone back.
say ""
say "G10 a stop: port_flag_window.sh, ttft_plan_window.sh and ttft_one.py"
stop_and_wait() { # <pid> <seconds>: sets rc to the exit code, or to `hung` if the stop did not end it
    kill "$1" 2>/dev/null
    if ended "$1" "$2"; then wait "$1"; rc=$?; else kill -9 "$1" 2>/dev/null; wait "$1" 2>/dev/null; rc=hung; fi
}
until_seen() { # <pid> <seconds> <test...>: wait until the test passes or the process is gone
    local pid="$1" i
    for ((i = 0; i < $2; i++)); do
        "${@:3}" 2>/dev/null && return 0
        kill -0 "$pid" 2>/dev/null || return 1
        sleep 1
    done
    return 1
}
# An unreachable memory floor keeps a window in the queue; a floor of 0 lets it take the lock.
flag_window() { # <out dir> <free GiB floor>
    HOME="$home" WORKTREE="$tree" PY="$PY" RS="$WORK/g9-server" EVICT=0 PORT="$LANE_PORT" POLL_S=1 \
        MIN_FREE_GIB="$2" MAX_SWAP_USED_GIB=100000 MAX_LOAD=100000 OUT_DIR="$1" \
        exec bash "$HERE/port_flag_window.sh"
}

# The port-flag window, stopped in the queue.
fresh
flag_window "$WORK/g10-flag-queued" 100000 &
pid=$!
# "Nothing left" is true of a window that never wrote a marker, and of one that was not in the queue when
# the stop came. So both are looked at first: it said it was waiting, and its marker was there.
queued=no; until_seen "$pid" 60 grep -q "waiting: free" "$WORK/g10-flag-queued/window.log" && queued=yes
marker=absent; [ -e "$locks/m5-window-queued/port-flags-$pid" ] && marker=present
stop_and_wait "$pid" 20
left="$(held_or_left)"
printf '     port-flag, stopped in the queue: waiting %s, marker %s; rc=%s, lock or markers left %s\n' \
    "$queued" "$marker" "$rc" "$left"
if [ "$queued" = yes ] && [ "$marker" = present ] && [ "$rc" = 143 ] && [ "$left" = 0 ]; then
    verdict 0 "flag stop, queued" "a window stopped in the queue takes its marker with it"
else
    verdict 1 "flag stop, queued" "waiting=$queued marker=$marker rc=$rc left=$left"
fi

# The port-flag window, stopped during a cell: the stand-in driver is up and has not finished.
fresh
flag_window "$WORK/g10-flag-cell" 0 &
pid=$!
until_seen "$pid" 90 test -s "$home/driver.pid"
sampler="$(sed -n 's/.*load sampler started (pid \([0-9][0-9]*\),.*/\1/p' "$WORK/g10-flag-cell/window.log" 2>/dev/null | head -1)"
# The sampler has to be found, and up, before the stop: with no pid to look for it read as "stopped".
sampled=unknown; [ -n "$sampler" ] && kill -0 "$sampler" 2>/dev/null && sampled=running
stop_and_wait "$pid" 20
found="$(cat "$home/driver-stopped" 2>/dev/null)"
driver=gone; alive "$home/driver.pid" && driver=running
[ -s "$home/driver.pid" ] || driver=never
sampling=stopped; [ -n "$sampler" ] && kill -0 "$sampler" 2>/dev/null && sampling=running
left="$(held_or_left)"
printf '     port-flag, stopped in a cell: rc=%s, driver %s, lock when the driver finished stopping [%s], sampler %s then %s, lock or markers left %s\n' \
    "$rc" "$driver" "$found" "$sampled" "$sampling" "$left"
if [ "$rc" = 143 ] && [ "$driver" = gone ] && [ "$found" = held ] && [ "$sampled" = running ] \
    && [ "$sampling" = stopped ] && [ "$left" = 0 ]; then
    verdict 0 "flag stop, cell" "the cell is stopped at once, no further cell starts, the lock goes back after it"
else
    verdict 1 "flag stop, cell" "rc=$rc driver=$driver lock-at-driver-stop=[$found] sampler before=$sampled after=$sampling left=$left"
fi
reap "$home/driver.pid"
[ -n "$sampler" ] && kill -9 "$sampler" 2>/dev/null

# Stand-ins for the TTFT window: a checkout with a `before` commit and an `origin/main`, whose
# `ttft_one.py` is the stand-in driver above, and a `cargo` that takes four seconds when asked to.
repo="$WORK/g10-repo"
mkdir -p "$repo/rust/tools/parity"
cp "$tree/scripts/bench/qwen4_port/bench_port_fixes.py" "$repo/rust/tools/parity/ttft_one.py"
in_repo() { HOME="$home" git -C "$repo" -c user.name=audit -c user.email=audit@example.invalid "$@"; }
HOME="$home" git init -q "$repo"
in_repo add -A && in_repo commit -q -m before
before="$(in_repo rev-parse HEAD)"
: >"$repo/rust/after"
in_repo add -A && in_repo commit -q -m after
after="$(in_repo rev-parse HEAD)"
in_repo update-ref refs/remotes/origin/main "$after"
cat >"$WORK/g10-cargo" <<'EOF'
#!/bin/bash
echo build >>"$HOME/builds"
[ -e "$HOME/slow-build" ] && sleep 4
mkdir -p "$HOME/.cargo-target/release"
printf 'build %s\n' "$(wc -l <"$HOME/builds")" >"$HOME/.cargo-target/release/mtplx-rs"
EOF
chmod +x "$WORK/g10-cargo"
ttft_window() { # <out dir> <free GiB floor>
    HOME="$home" WORKTREE="$repo" PY="$PY" CARGO="$WORK/g10-cargo" BEFORE="$before" EVICT=0 PORT="$LANE_PORT" \
        POLL_S=1 MIN_FREE_GIB="$2" MAX_SWAP_USED_GIB=100000 WORDS=10 REPS=1 OUT_DIR="$1" \
        exec bash "$HERE/ttft_plan_window.sh"
}
checkout_at() { # where the stand-in checkout is: on its branch, at origin/main, or elsewhere
    if in_repo symbolic-ref -q HEAD >/dev/null; then echo "its branch"
    elif [ "$(in_repo rev-parse HEAD)" = "$after" ]; then echo "origin/main"
    else echo "elsewhere"; fi
}

if [ -z "$before" ] || [ -z "$after" ] || [ "$before" = "$after" ]; then
    verdict 1 "ttft stop" "could not build the stand-in checkout"
else
    # Stopped in the queue. It holds no lock, so the checkout is not its to move.
    fresh
    ttft_window "$WORK/g10-ttft-queued" 100000 &
    pid=$!
    queued=no; until_seen "$pid" 60 grep -q "waiting: free" "$WORK/g10-ttft-queued/window.log" && queued=yes
    marker=absent; [ -e "$locks/m5-window-queued/ttft-plan-$pid" ] && marker=present
    stop_and_wait "$pid" 20
    at="$(checkout_at)"; left="$(held_or_left)"
    printf '     ttft, stopped in the queue: waiting %s, marker %s; rc=%s, checkout on %s, lock or markers left %s\n' \
        "$queued" "$marker" "$rc" "$at" "$left"
    if [ "$queued" = yes ] && [ "$marker" = present ] && [ "$rc" = 143 ] && [ "$at" = "its branch" ] && [ "$left" = 0 ]; then
        verdict 0 "ttft stop, queued" "the window ends and leaves the checkout it never held alone"
    else
        verdict 1 "ttft stop, queued" "waiting=$queued marker=$marker rc=$rc checkout=$at left=$left"
    fi

    # Stopped during the first build. The build is let finish; nothing may follow it.
    fresh; : >"$home/slow-build"
    ttft_window "$WORK/g10-ttft-build" 0 &
    pid=$!
    until_seen "$pid" 90 test -s "$home/builds"
    stop_and_wait "$pid" 30
    builds="$(wc -l <"$home/builds" 2>/dev/null | tr -d ' ')"
    at="$(checkout_at)"; left="$(held_or_left)"
    printf '     ttft, stopped in a build: rc=%s, builds started %s, checkout on %s, lock or markers left %s\n' \
        "$rc" "$builds" "$at" "$left"
    if [ "$rc" = 143 ] && [ "$builds" = 1 ] && [ "$at" = "origin/main" ] && [ "$left" = 0 ]; then
        verdict 0 "ttft stop, build" "the build in hand finishes, no second one starts, the checkout goes back"
    else
        verdict 1 "ttft stop, build" "rc=$rc builds=$builds checkout=$at left=$left"
    fi
    reap "$home/driver.pid"

    # Stopped during a cell.
    fresh
    ttft_window "$WORK/g10-ttft-cell" 0 &
    pid=$!
    until_seen "$pid" 90 test -s "$home/driver.pid"
    stop_and_wait "$pid" 20
    found="$(cat "$home/driver-stopped" 2>/dev/null)"
    cell=gone; alive "$home/driver.pid" && cell=running
    [ -s "$home/driver.pid" ] || cell=never
    at="$(checkout_at)"; left="$(held_or_left)"
    printf '     ttft, stopped in a cell: rc=%s, cell %s, lock when the cell finished stopping [%s], checkout on %s, lock or markers left %s\n' \
        "$rc" "$cell" "$found" "$at" "$left"
    if [ "$rc" = 143 ] && [ "$cell" = gone ] && [ "$found" = held ] && [ "$at" = "origin/main" ] && [ "$left" = 0 ]; then
        verdict 0 "ttft stop, cell" "the cell is stopped at once and the lock goes back only after it has gone"
    else
        verdict 1 "ttft stop, cell" "rc=$rc cell=$cell lock-at-cell-stop=[$found] checkout=$at left=$left"
    fi
    reap "$home/driver.pid"
fi

# The real `ttft_one.py`, stopped while the server it started is holding its first request.
fresh
HOME="$home" "$PY" "$HERE/ttft_one.py" --binary "$WORK/g9-server" --pack "$WORK/no-pack" --port "$LANE_PORT" \
    --words 10 --out "$WORK/g10-cell.json" >"$WORK/g10-cell.out" 2>&1 &
pid=$!
if ! until_seen "$pid" 60 test -e "$home/server.asked"; then
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    verdict 1 "cell stop" "ttft_one.py never reached a request: $(tail -1 "$WORK/g10-cell.out")"
else
    stop_and_wait "$pid" 70
    server=gone; alive "$home/server.pid" && server=running
    printf '     ttft_one.py stopped while its server held a request: rc=%s, server %s\n' "$rc" "$server"
    if [ "$rc" = 143 ] && [ "$server" = gone ]; then
        verdict 0 "cell stop" "a TERM leaves through the cell's finally block, which stops its server"
    else
        verdict 1 "cell stop" "rc=$rc and the server it started is $server"
    fi
fi
reap "$home/server.pid"

# ---------------------------------------------------------------- G11 the same stop, in the last seven windows
# block_census, class_timing, fullpack_attribution, fused_gate, quiet_gap, ref_arm and width_sweep set only
# an EXIT trap, and ran their steps in the foreground. On a TERM bash ran that trap at once and was gone:
# the lock went back and production was restored while the step was still up with its pack resident, and a
# census went on to load one pack per pin under no lock. Two of them wrote their queue marker before any
# trap, so a stop in the queue left it behind. And `sampled_spec_arm.py`, which takes the lock itself, kept
# it for good when stopped, with its server up.
#
# These windows have no switch that keeps production out of it: they call `launchctl` and ask port 8003
# directly. So the audit puts its own `launchctl`, `curl`, `pgrep` and `memory_pressure` first on their
# PATH. Production here is the file `$HOME/production-up`, and the order that matters, the step gone before
# production is back, is read off what the stand-ins saw.
say ""
say "G11 a stop: the seven windows that set only an EXIT trap, and sampled_spec_arm.py"
bin="$WORK/g11-bin"
mkdir -p "$bin" "$WORK/g11-pack" "$home/.cargo/bin" "$home/Library/LaunchAgents" \
    "$home/Library/Application Support/MTPLX/runtime-venv/bin" \
    "$tree/rust/tools/parity/results/fullpack-20261219/ar-short"
cat >"$bin/launchctl" <<'EOF'
#!/bin/bash
# `bootstrap` writes down whether the step was still up when production was asked back.
case "$1" in
    bootout) rm -f "$HOME/production-up"; echo bootout >>"$HOME/launchctl" ;;
    bootstrap)
        found=gone
        for f in "$HOME/step.pid" "$HOME/grand.pid"; do
            [ -s "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && found=running
        done
        echo "bootstrap with the step $found" >>"$HOME/launchctl"
        [ -e "$HOME/no-restore" ] || : >"$HOME/production-up" # with `no-restore` it does not come back
        # with `slow-restore`, once, it is back but does not answer the first time it is asked
        [ -e "$HOME/slow-restore" ] && mv "$HOME/slow-restore" "$HOME/curl-fails-once" ;;
    *) echo "$*" >>"$HOME/launchctl" ;;
esac
EOF
cat >"$bin/curl" <<'EOF'
#!/bin/bash
echo "$*" >>"$HOME/curl"
case "$*" in
    *127.0.0.1:8003/health*)
        [ -e "$HOME/production-up" ] || exit 7
        if [ -e "$HOME/curl-fails-once" ]; then rm -f "$HOME/curl-fails-once"; exit 7; fi
        printf '{"ok":true,"model":"stand-in"}' ;;
    *) exit 7 ;;
esac
EOF
# Production's process is the file above, so nothing matches. The fused gate asks this after it has seen
# the lock free and before it takes it: with `$HOME/rival` in place this does, once, what another window
# would have done in that gap, and takes the lock.
cat >"$bin/pgrep" <<'EOF'
#!/bin/bash
if [ -e "$HOME/rival" ]; then
    rm -f "$HOME/rival"
    mkdir "$HOME/.mtplx/locks/m5-model-load" \
        && echo "rival-window 20261222-000000 pid 1" >"$HOME/.mtplx/locks/m5-model-load/owner"
fi
exit 1
EOF
printf '#!/bin/bash\necho "System-wide memory free percentage: 90%%"\n' >"$bin/memory_pressure"
# Every long step a window starts: `cargo`, `mtplx-rs parity`, and the interpreter kl_bisect.py,
# reference.py, sampled_spec_arm.py and lut4_token_gate.py are run with. It finishes at once unless
# `$HOME/hold` names its kind. Held, it is what cargo is to its test binary: a TERM ends it and is not
# passed on, so the process under it stays up, pack and all, unless the window stops that one too. That
# process takes a second to go, and writes down what it found: the lock, and production.
cat >"$WORK/g11-step" <<'EOF'
#!/bin/bash
case " $* " in
    *" --version "*) echo "stand-in 0"; exit 0 ;;
    *" metadata "*) printf '{"target_directory": "%s"}\n' "$HOME/.cargo-target"; exit 0 ;;
esac
kind=other
case " $* " in
    *kl_bisect.py*) kind=bisect ;;
    *sampled_spec_arm.py*) kind=sweep ;;
    *lut4_token_gate.py*) kind=gate; printf '%s\n' "$*" >>"$HOME/gate-args" ;;
    *reference.py*) kind=reference ;;
    *" parity "*) kind=parity ;;
    *" test "*) kind=cargo ;;
    *" build "*) kind=build ;;
esac
echo "$kind" >>"$HOME/steps"
grep -qx "$kind" "$HOME/hold" 2>/dev/null || exit 0
echo $$ >"$HOME/step.pid"
"$AUDIT_PY" -c '
import os, signal, sys, time
from pathlib import Path

home = Path(os.environ["HOME"])


def stopped(signum, frame):
    time.sleep(1)  # still shutting down: nothing may be given back before this returns
    lock = "held" if (home / ".mtplx/locks/m5-model-load").is_dir() else "free"
    production = "resident" if (home / "production-up").exists() else "evicted"
    (home / "step-stopped").write_text(f"lock {lock}, production {production}")
    sys.exit(128 + signum)


signal.signal(signal.SIGTERM, stopped)
(home / "grand.pid").write_text(str(os.getpid()))
while True:
    time.sleep(1)
' &
wait
EOF
chmod +x "$bin"/* "$WORK/g11-step"
cp "$WORK/g11-step" "$home/.cargo/bin/cargo"
cp "$WORK/g11-step" "$home/Library/Application Support/MTPLX/runtime-venv/bin/python3"
# The artifact the fused window is about to serve. The stand-in `cargo metadata` answers with
# `$HOME/.cargo-target`, so that is where a binary has to be for the window to reach the lock at
# all. G18 removes it again to prove the window refuses instead of serving whatever the tree that
# built last left there.
mkdir -p "$home/.cargo-target/release"
printf '#!/bin/bash\necho "stand-in mtplx-rs 0.1.0"\n' >"$home/.cargo-target/release/mtplx-rs"
chmod +x "$home/.cargo-target/release/mtplx-rs"
# The same artifact at the tree-local path, which is where `quiet_gap_window.sh` now looks for the
# binary it serves. Both exist because the fused window tests the machine-wide path and the quiet
# gap window tests the tree-local one.
mkdir -p "$tree/rust/target/release"
cp "$home/.cargo-target/release/mtplx-rs" "$tree/rust/target/release/mtplx-rs"
: >"$home/Library/LaunchAgents/com.pittengermdp.mtplx-qwen4-serve.plist"
: >"$tree/rust/tools/parity/results/fullpack-20261219/ar-short/py-bare.json"
: >"$tree/rust/tools/parity/results/fullpack-20261219/cases-short.json"
cp "$HERE/width_sweep_window.sh" "$tree/rust/tools/parity/" # quiet_gap runs the sweep from its worktree
echo '{"cases": []}' >"$WORK/g11-cases.json"
echo '{"label": "bare:MTPLX_STAND_IN", "variable": "MTPLX_STAND_IN", "moved": true}' >"$WORK/g11-census.jsonl"

# The shipped window on the stand-ins. An unreachable memory floor keeps it waiting; a floor of 0 lets it in.
g11_window() { # <script> <out dir> <free GiB floor> [arguments...]
    local script="$1" out="$2" floor="$3"
    shift 3
    HOME="$home" PATH="$bin:$PATH" REPO="$tree" WORKTREE="$tree" PY="$WORK/g11-step" RS="$WORK/g11-step" \
        PACK="$WORK/g11-pack" CASES="$WORK/g11-cases.json" PORT="$LANE_PORT" POLL_S=1 POLL=1 \
        MIN_FREE_GIB="$floor" MAX_LOAD=100000 MAX_GPU=100000 MTPLX_WINDOW_SERVE_EVICTED=1 OUT_DIR="$out" \
        exec bash "$HERE/$script" "$@"
}
logged() { cat "$1"/*.log 2>/dev/null | grep -q "$2"; } # <out dir> <text>: block_census stamps its log's name
# Stop a window that is waiting for memory. Sets rc, left, `touched`: what it asked of production, and
# `reached`: whether it had got to its wait when the stop came, without which the rest says nothing.
# quiet_gap says nothing while it waits for memory, so its queue marker is the sign that it has got there.
stop_waiting() { # <pid> <out dir>
    local i
    reached=no
    for ((i = 0; i < 90; i++)); do
        if logged "$2" "waiting: free" || [ -n "$(ls "$locks/m5-window-queued" 2>/dev/null)" ]; then reached=yes; break; fi
        kill -0 "$1" 2>/dev/null || break
        sleep 1
    done
    sleep 2
    stop_and_wait "$1" 30
    left="$(held_or_left)"
    touched="$(cat "$home/launchctl" "$home/curl" 2>/dev/null | wc -l | tr -d ' ')"
}
# Stop a window whose step is up. Sets rc, left, `step`, what the step `found` as it went, what
# `launchctl bootstrap` found (`restored`, empty if production was never asked back), and whether the
# window's own log says it was stopped (`told`): a step's output often goes to a file of its own, and a
# stop that lands inside one must not be written there.
stop_in_step() { # <pid> <out dir>
    local log="$2/window.log"
    until_seen "$1" 120 test -s "$home/grand.pid"
    stop_and_wait "$1" 60
    if [ ! -f "$log" ]; then for log in "$2"/*-2[0-9]*.log; do break; done; fi # two windows stamp their log's name
    told=no; grep -q "stopped by TERM" "$log" 2>/dev/null && told=yes
    step=gone
    if alive "$home/step.pid" || alive "$home/grand.pid"; then step=running; fi
    [ -s "$home/grand.pid" ] || step=never
    found="$(cat "$home/step-stopped" 2>/dev/null)"
    restored="$(grep bootstrap "$home/launchctl" 2>/dev/null | tr '\n' ';')"
    left="$(held_or_left)"
    reap "$home/step.pid" "$home/grand.pid"
}
g11_case() { # <label> <script> <step kind> <what the step must find> <what bootstrap must find> [arguments...]
    local label="$1" script="$2" kind="$3" want_found="$4" want_restored="$5" waiting="n/a" bad=""
    shift 5
    if [ "$script" != width_sweep_window.sh ]; then # which has no wait of its own: its driver does the waiting
        fresh
        g11_window "$script" "$WORK/g11-$label-waiting" 100000 "$@" &
        stop_waiting $! "$WORK/g11-$label-waiting"
        waiting="reached its wait: $reached, rc=$rc, left $left, production touched $touched time(s)"
        if [ "$reached" != yes ] || [ "$rc" != 143 ] || [ "$left" != 0 ] || [ "$touched" != 0 ]; then
            bad="waiting: $waiting"
        fi
    fi
    fresh; echo "$kind" >"$home/hold"
    g11_window "$script" "$WORK/g11-$label-step" 0 "$@" &
    stop_in_step $! "$WORK/g11-$label-step"
    printf '     %s: stopped waiting: %s\n' "$script" "$waiting"
    printf '     %s: stopped in its %s step: rc=%s, step %s, which found [%s]; production asked back [%s]; left %s; its log says so: %s\n' \
        "$script" "$kind" "$rc" "$step" "$found" "$restored" "$left" "$told"
    if [ "$rc" != 143 ] || [ "$step" != gone ] || [ "$found" != "$want_found" ] \
        || [ "$restored" != "$want_restored" ] || [ "$left" != 0 ] || [ "$told" != yes ]; then
        bad="${bad:+$bad; }step: rc=$rc step=$step found=[$found] restored=[$restored] left=$left logged=$told"
    fi
    if [ -z "$bad" ]; then
        verdict 0 "$label stop" "a stop ends it; the step and what it started go before anything is given back"
    else
        verdict 1 "$label stop" "$bad"
    fi
}

if [ "$(PATH="$bin:$PATH" command -v launchctl)" != "$bin/launchctl" ] \
    || [ "$(PATH="$bin:$PATH" command -v curl)" != "$bin/curl" ]; then
    verdict 1 "G11" "the stand-in launchctl and curl are not first on PATH, so no window was run"
else
    under="lock held, production evicted"
    back="bootstrap with the step gone;"
    g11_case census block_census_window.sh bisect "$under" "$back"
    g11_case class-timing class_timing_window.sh cargo "$under" "$back"
    g11_case fullpack fullpack_attribution_window.sh cargo "$under" "$back" \
        "$WORK/g11-census.jsonl" "$WORK/g11-cases.json" "$WORK/g11-cases.json"
    g11_case fused-gate fused_gate_window.sh gate "lock held, production resident" "" 1
    g11_case quiet-gap quiet_gap_window.sh parity "$under" "$back"
    g11_case ref-arm ref_arm_window.sh bisect "$under" "$back"
    g11_case width-sweep width_sweep_window.sh sweep "lock free, production resident" ""

    # quiet_gap's last step is a window of its own: the stop has to reach the driver under that one. By
    # then quiet_gap has given the lock to the sweep, whose stand-in driver takes none.
    fresh; echo sweep >"$home/hold"
    g11_window quiet_gap_window.sh "$WORK/g11-nested" 0 &
    stop_in_step $! "$WORK/g11-nested"
    printf '     quiet_gap_window.sh: stopped in its sweep: rc=%s, driver %s, which found [%s]; production asked back [%s]; left %s; its log says so: %s\n' \
        "$rc" "$step" "$found" "$restored" "$left" "$told"
    if [ "$rc" = 143 ] && [ "$step" = gone ] && [ "$found" = "lock free, production evicted" ] \
        && [ "$restored" = "$back" ] && [ "$left" = 0 ] && [ "$told" = yes ]; then
        verdict 0 "nested sweep stop" "a stop reaches the driver under the sweep window quiet_gap started"
    else
        verdict 1 "nested sweep stop" "rc=$rc driver=$step found=[$found] restored=[$restored] left=$left logged=$told"
    fi
fi

# The real `sampled_spec_arm.py`, stopped while it holds the lock and its server holds a request.
fresh
HOME="$home" PATH="$bin:$PATH" "$PY" "$HERE/../../../scripts/bench/qwen4_port/sampled_spec_arm.py" \
    --pack "$WORK/g11-pack" --bin "$WORK/g9-server" --port "$LANE_PORT" --rounds 1 --tokens 8 --max-load 9999 \
    --arm "a=$WORK/g9-server::--block-width 0" --arm "b=$WORK/g9-server::--block-width 0" \
    --out "$WORK/g11-sweep.json" >"$WORK/g11-sweep.out" 2>&1 &
pid=$!
if ! until_seen "$pid" 60 test -e "$home/server.asked"; then
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    verdict 1 "sweep driver stop" "sampled_spec_arm.py never reached a request: $(tail -1 "$WORK/g11-sweep.out")"
else
    lock_before=free; [ -d "$locks/m5-model-load" ] && lock_before=held
    stop_and_wait "$pid" 40
    server=gone; alive "$home/server.pid" && server=running
    lock_after=released; [ -d "$locks/m5-model-load" ] && lock_after="still held"
    printf '     sampled_spec_arm.py stopped while its server held a request: rc=%s, server %s, lock %s then %s\n' \
        "$rc" "$server" "$lock_before" "$lock_after"
    if [ "$rc" = 143 ] && [ "$server" = gone ] && [ "$lock_before" = held ] && [ "$lock_after" = released ]; then
        verdict 0 "sweep driver stop" "a TERM leaves through the driver's finally blocks: server stopped, lock released"
    else
        verdict 1 "sweep driver stop" "rc=$rc, the server is $server, the lock was $lock_before and is $lock_after"
    fi
fi
reap "$home/server.pid"

# ---------------------------------------------------------------- G12 the fused gate takes the lock in one step
# fused_gate_window.sh looked for the lock at the top of its loop, read memory, load and production's
# state, and then took it with `mkdir -p`, which succeeds on a directory that is already there. A window
# that took the lock in between had its owner line overwritten, and two windows ran under one lock. Here
# a rival takes it in exactly that gap. The gate must wait, leave the rival's owner line alone, start no
# gate beside it, and take the lock itself once the rival has given it back.
say ""
say "G12 fused_gate_window.sh takes the lock in one step"
if [ "$(PATH="$bin:$PATH" command -v pgrep)" != "$bin/pgrep" ]; then
    verdict 1 "fused-gate lock" "the stand-in pgrep is not first on PATH, so the window was not run"
else
    rival="rival-window 20261222-000000 pid 1"
    fresh; : >"$home/rival"
    g11_window fused_gate_window.sh "$WORK/g12" 0 1 &
    pid=$!
    # Either it says the lock went under it, or (the defect) it runs to its end beside the rival.
    until_seen "$pid" 90 logged "$WORK/g12" "lock taken under us"
    sleep 3 # a few more polls, so that taking it over on a later pass would show
    waited=no; kill -0 "$pid" 2>/dev/null && waited=yes
    owner="$(cat "$locks/m5-model-load/owner" 2>/dev/null)"
    beside="$(grep -c '^gate$' "$home/steps" 2>/dev/null)"
    rm -rf "$locks/m5-model-load" # the rival gives it back
    if ended "$pid" 90; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
    after="$(grep -c '^gate$' "$home/steps" 2>/dev/null)"
    left="$(held_or_left)"
    printf '     a rival takes the lock in the gap: the gate waited: %s, owner line [%s], gate runs beside the rival: %s; once the rival left: rc=%s, gate runs %s, left %s\n' \
        "$waited" "$owner" "${beside:-0}" "$rc" "${after:-0}" "$left"
    if [ "$waited" = yes ] && [ "$owner" = "$rival" ] && [ "${beside:-0}" = 0 ] \
        && [ "$rc" = 0 ] && [ "${after:-0}" = 1 ] && [ "$left" = 0 ]; then
        verdict 0 "fused-gate lock" "a lock another window takes in the gap is left alone; the gate runs once it is free"
    else
        verdict 1 "fused-gate lock" "waited=$waited owner=[$owner] gate runs beside the rival=${beside:-0} rc=$rc gate runs after=${after:-0} left=$left"
    fi
fi

# ---------------------------------------------------------------- G13 the driver's gate, beside its own window's helper
# bench_port_fixes.py will not start a cell while another benchmark tool is running, and it tells one by
# its command line. port_flag_window.sh samples the load from a background loop of its own, which ps
# lists under the window's command line. The driver counted that loop as a rival for as long as the
# window lived, so the gate could not pass at any load. On 2026-12-23 the nightly sweep's gate named that
# sampler in 291 of its 295 minute reports, over five hours with production shut down for the window.
# (The load was over its ceiling all that night as well: the sampler did not cost that night, it would
# have cost every quiet one.) Nothing here had ever run the driver's gate under a window, so nothing here
# saw it. A window's own helper must not hold its driver, and another window still must.
say ""
say "G13 bench_port_fixes.py gate: a window's own helper is not a rival, another window is"
g13="$WORK/g13/rust/tools/parity"; mkdir -p "$g13"
cat >"$g13/helper_window.sh" <<'EOF'
#!/bin/bash
# Stands in for a window: a background loop of its own, as the load sampler is, then the driver's gate.
( while :; do sleep 1; done ) >/dev/null 2>&1 &
helper=$!
printf 'helper %s\n' "$helper"
"$PY" -c '
import sys
sys.path.insert(0, sys.argv[1])
import bench_port_fixes as driver
busy = driver.foreign_busy()
pid, command = driver.FOREIGN_HIT[0] or (0, "")
print("gate", "busy" if busy else "quiet", pid, command)' "$1"
kill "$helper" 2>/dev/null
wait "$helper" 2>/dev/null
EOF
cat >"$g13/rival_window.sh" <<'EOF'
#!/bin/bash
# Stands in for another window that is up at the same time. Its sleep goes when it does.
sleep 60 &
trap 'kill $! 2>/dev/null' EXIT
wait $!
EOF
g13_gate() { PY="$PY" bash "$g13/helper_window.sh" "$HERE/../../../scripts/bench/qwen4_port" 2>&1; }
out="$(g13_gate)"
helper="$(printf '%s\n' "$out" | sed -n 's/^helper //p')"
alone="$(printf '%s\n' "$out" | sed -n 's/^gate //p')"
printf '     with only its own helper up (pid %s): %s\n' "${helper:-?}" "${alone:-no answer: $(printf '%s' "$out" | tail -1)}"
bash "$g13/rival_window.sh" >/dev/null 2>&1 &
rival=$!
sleep 1
beside="$(g13_gate | sed -n 's/^gate //p')"
kill "$rival" 2>/dev/null; wait "$rival" 2>/dev/null
printf '     with another window up (pid %s): %s\n' "$rival" "${beside:-no answer}"
case "$alone" in
    "quiet "*)
        case "$beside" in
            "busy $rival "*) verdict 0 "driver gate" "its own window's helper does not hold it, and another window does";;
            *) verdict 1 "driver gate" "another window beside it was not counted as a rival (it said: ${beside:-nothing})";;
        esac;;
    "busy $helper "*) verdict 1 "driver gate" "the window's own helper counts as a rival, so the gate cannot pass under that window";;
    "busy "*) verdict 1 "driver gate" "not run alone: another benchmark tool is up (${alone#busy })";;
    *) verdict 1 "driver gate" "the gate gave no answer: $(printf '%s' "$out" | tail -1)";;
esac

# ---------------------------------------------------------------- G14 the sweep asks for quiet before the lock
# port_flag_window.sh admitted itself at a load of 8, took the lock, evicted production, and then ran a
# driver that starts no cell above 5.0. On 2026-12-23 it took the lock at 02:29 at a load of 7.9 and the
# driver never saw 5.0 in the five hours that followed: five cells tried, no row, production down
# throughout. Nothing ended it either: the driver's gate left as a traceback and exit 1, the same as a
# cell whose arm errored, and the window went on to the next of its 72 cells to wait the deadline out
# again. So: the gate is asked first, with the limits a cell is given; the driver has an exit code of its
# own for a gate that ran out; and the window ends its sweep on that code, and on no other.
say ""
say "G14 port_flag_window.sh: quiet is asked before the lock, and a cell the gate refuses is waited out outside it"
quiet_block_case "flag quiet gate" port_flag_window.sh 35

# The real driver, given a gate that cannot admit and no time to wait: at its entry, then before its
# variant. It must say so in a line, exit 75, and start no server.
if [ ! -f "$PACK/tokenizer-compat/tokenizer.json" ]; then
    verdict 1 "driver not quiet" "skipped: $PACK has no tokenizer-compat/tokenizer.json"
else
    refused() { # <label> <entry ceiling> <variant ceiling>: sets `bad` if the driver did not leave as it should
        local out rc server=none
        fresh
        out="$(HOME="$home" "$PY" "$DRIVER" --pack "$PACK" --bin "x=$WORK/g9-server::--no-session-bank" \
            --rounds 1 --port "$LANE_PORT" --short-tokens 8 --long-tokens 8 --long-prompt-tokens 8 \
            --sampling greedy --quiet-load="$2" --quiet-gpu 100 --quiet-hold-s 0 \
            --quiet-deadline-s 0 --run-load="$3" --mem-min 0 --out "$WORK/g14-driver-$1.json" 2>&1)"
        rc=$?
        [ -e "$home/server.pid" ] && server=started
        reap "$home/server.pid"
        printf '     the driver, refused %s: rc=%s, server %s, said: %s\n' "$1" "$rc" "$server" \
            "$(printf '%s\n' "$out" | grep -E "^NOT QUIET|Traceback|TimeoutError" | head -1 | cut -c1-90)"
        if [ "$rc" != 75 ] || [ "$server" != none ] || printf '%s' "$out" | grep -q "Traceback" \
            || ! printf '%s\n' "$out" | grep -q "^NOT QUIET: not quiet after 0 s"; then
            bad="${bad:+$bad; }$1: rc=$rc server=$server"
        elif [ "$1" = "before its variant" ] && ! printf '%s\n' "$out" | grep -q "^quiet: {"; then
            bad="${bad:+$bad; }$1: its entry gate did not admit, so the variant's gate was never asked"
        fi
    }
    bad=""
    refused "at its entry" -1 9999
    refused "before its variant" 9999 -1
    if [ -z "$bad" ]; then
        verdict 0 "driver not quiet" "a gate that runs out its deadline is one line and exit 75, with no server started"
    else
        verdict 1 "driver not quiet" "$bad"
    fi
fi

# The shipped window on the stand-ins, with production there to evict. One round, one pass over the arms,
# unless a case plans more with SWEEP_ROUNDS.
flag_sweep() { # <out dir> [a worktree other than the stand-in one] [a binary other than the stand-in one]
    HOME="$home" PATH="$bin:$PATH" WORKTREE="${2:-$tree}" PY="$PY" RS="${3:-$WORK/g9-server}" EVICT=1 PORT="$LANE_PORT" \
        POLL_S=1 MIN_FREE_GIB=0 MAX_SWAP_USED_GIB=100000 MAX_LOAD="${SWEEP_MAX_LOAD:-100000}" \
        ROUNDS="${SWEEP_ROUNDS:-1}" OUT_DIR="$1" \
        exec bash "$HERE/port_flag_window.sh"
}
production_asked() { cat "$home/launchctl" "$home/curl" 2>/dev/null | wc -l | tr -d ' '; }
cells_started() { local n=0; [ -f "$home/cells" ] && n="$(wc -l <"$home/cells" | tr -d ' ')"; printf '%s' "$n"; }
# A window that had to be killed ran no trap: the cell in hand is still up, and so is its load sampler,
# of which there is one for each hold.
clear_hung() { # <out dir>, after a wait that set rc
    local sampler
    [ "$rc" = hung ] || return 0
    while read -r sampler; do
        kill -9 "$sampler" 2>/dev/null
    done < <(sed -n 's/.*load sampler started (pid \([0-9][0-9]*\),.*/\1/p' "$1/window.log" 2>/dev/null)
    reap "$home/driver.pid"
}
sweep_ended() { # <pid> <seconds> <out dir>: wait for a sweep to end by itself; sets rc
    if ended "$1" "$2"; then wait "$1"; rc=$?; else kill -9 "$1" 2>/dev/null; wait "$1" 2>/dev/null; rc=hung; fi
    clear_hung "$3"
}
if [ "$(PATH="$bin:$PATH" command -v launchctl)" != "$bin/launchctl" ] \
    || [ "$(PATH="$bin:$PATH" command -v curl)" != "$bin/curl" ] \
    || [ "$(PATH="$bin:$PATH" command -v pgrep)" != "$bin/pgrep" ]; then
    verdict 1 "G14" "the stand-in launchctl, curl and pgrep are not first on PATH, so no window was run"
else
    # A window that cannot ask the gate at all: a worktree with no driver in it. A failed ask reads as a
    # busy machine, so it has to say so and leave before it queues, not poll that for six hours.
    fresh; mkdir -p "$WORK/g14-no-driver"
    flag_sweep "$WORK/g14-unaskable" "$WORK/g14-no-driver" &
    pid=$!
    sweep_ended "$pid" 30 "$WORK/g14-unaskable"
    said=no; grep -q "abort: .*cannot import the driver" "$WORK/g14-unaskable/window.log" 2>/dev/null && said=yes
    left="$(held_or_left)"
    printf '     no driver to ask: rc=%s, says so: %s, lock or markers left %s, production asked %s time(s)\n' \
        "$rc" "$said" "$left" "$(production_asked)"
    if [ "$rc" = 1 ] && [ "$said" = yes ] && [ "$left" = 0 ] && [ "$(production_asked)" = 0 ]; then
        verdict 0 "flag gate askable" "a window that cannot ask the gate says so and leaves, before it queues"
    else
        verdict 1 "flag gate askable" "rc=$rc said=$said left=$left production asked=$(production_asked)"
    fi

    # Busy: the window keeps asking, takes no lock, asks nothing of production, starts no cell.
    fresh; : >"$home/busy"
    flag_sweep "$WORK/g14-busy" &
    pid=$!
    # Two refusals, however long the machine takes over them: one could be the only time it asked.
    until_seen "$pid" 120 awk '/stand-in driver is busy/ {n++} END {exit !(n >= 2)}' "$WORK/g14-busy/window.log"
    waited="$(grep -c "stand-in driver is busy" "$WORK/g14-busy/window.log" 2>/dev/null)"
    lock_while_busy=free; [ -d "$locks/m5-model-load" ] && lock_while_busy=held
    marker_while_busy=absent; [ -e "$locks/m5-window-queued/port-flags-$pid" ] && marker_while_busy=present
    stop_and_wait "$pid" 30
    clear_hung "$WORK/g14-busy"
    left="$(held_or_left)"
    cells="$(cells_started)"
    printf '     busy: asked %s time(s) with the lock [%s], lock %s, marker %s; stopped rc=%s, left %s, production asked %s time(s), cells started %s\n' \
        "${waited:-0}" "$(sort -u "$home/asked" 2>/dev/null | tr '\n' ' ' | sed 's/ $//')" "$lock_while_busy" \
        "$marker_while_busy" "$rc" "$left" "$(production_asked)" "${cells:-0}"
    if [ "${waited:-0}" -ge 2 ] && [ "$lock_while_busy" = free ] && [ "$marker_while_busy" = present ] \
        && [ "$rc" = 143 ] && [ "$left" = 0 ] && ! grep -q held "$home/asked" \
        && [ "$(production_asked)" = 0 ] && [ "${cells:-0}" = 0 ]; then
        verdict 0 "flag wait" "a busy machine is waited out with no lock held and production left alone"
    else
        verdict 1 "flag wait" "busy run: asked=${waited:-0} lock=$lock_while_busy marker=$marker_while_busy rc=$rc left=$left production asked=$(production_asked) cells=${cells:-0}"
    fi

    # Quiet, but a priority flag goes up while the gate is being asked, which takes ten seconds and more on
    # the real driver. The window read the flag before it asked; it must not take the lock over it after.
    # (A window that does take it runs one cell, which leaves at once, and ends.)
    fresh; : >"$home/raise-priority"; echo 75 >"$home/cell-rc"
    flag_sweep "$WORK/g14-priority" &
    pid=$!
    until_seen "$pid" 60 grep -q "waiting: priority flag present" "$WORK/g14-priority/window.log"
    seen="$(grep -c "priority flag raised while the gate was asked" "$WORK/g14-priority/window.log" 2>/dev/null)"
    lock=free; [ -d "$locks/m5-model-load" ] && lock=held
    waiting=no; kill -0 "$pid" 2>/dev/null && waiting=yes
    cells="$(cells_started)"
    stop_and_wait "$pid" 30
    clear_hung "$WORK/g14-priority"
    rm -rf "$locks/m5-window-priority"
    left="$(held_or_left)"
    printf '     a priority flag raised while the gate is asked: seen %s time(s), lock %s, still waiting: %s, cells started %s; stopped rc=%s, left %s\n' \
        "${seen:-0}" "$lock" "$waiting" "$cells" "$rc" "$left"
    if [ "${seen:-0}" -ge 1 ] && [ "$lock" = free ] && [ "$waiting" = yes ] && [ "$cells" = 0 ] \
        && [ "$rc" = 143 ] && [ "$left" = 0 ]; then
        verdict 0 "flag priority" "a priority flag raised while the gate is asked is seen before the lock is taken"
    else
        verdict 1 "flag priority" "seen=${seen:-0} lock=$lock waiting=$waiting cells=$cells rc=$rc left=$left"
    fi

    # Then quiet, and the first cell's driver finds the machine busy past its deadline, in a window that
    # may not resume. The window is given limits other than its own here: on its own, a side that had
    # gone back to a constant would still agree.
    limits="4.5 11 33 7.0"
    fresh; echo 75 >"$home/cell-rc"
    ( export QUIET_LOAD=4.5 QUIET_GPU=11 MEM_MIN_PCT=33 QUIET_HOLD_S=7 MAX_RESUMES=0; flag_sweep "$WORK/g14-refused" ) &
    pid=$!
    sweep_ended "$pid" 180 "$WORK/g14-refused"
    log="$WORK/g14-refused/window.log"
    asked="$(sort -u "$home/asked" 2>/dev/null | tr '\n' ' ' | sed 's/ $//')"
    order="$(grep -o "quiet outside the lock\|lock taken\|evicting production\|ending the sweep\|restoring production\|lock released" "$log" 2>/dev/null | tr '\n' '>')"
    outside="$(cat "$home/asked-limits" 2>/dev/null)"; inside="$(cat "$home/cell-limits" 2>/dev/null)"
    cells="$(cells_started)"
    production="$(tr '\n' ';' <"$home/launchctl" 2>/dev/null)"
    record="$(tr -d ' \n' <"$WORK/g14-refused/validity.json" 2>/dev/null | grep -o '"halted_by_stop_file":[a-z]*,"ended_not_quiet":[a-z]*')"
    left="$(held_or_left)"
    printf '     quiet, then a cell refused: gate asked with the lock [%s]; log order %s\n' "$asked" "$order"
    printf '       limits the window was given [%s], asked outside [%s], given to the cell [%s]\n' "$limits" "$outside" "$inside"
    printf '       cells started %s, rc=%s, production [%s], record [%s], lock or markers left %s\n' \
        "${cells:-0}" "$rc" "$production" "$record" "$left"
    if [ "$asked" = free ] && [ "$left" = 0 ] \
        && [ "${order%%>evicting*}" = "quiet outside the lock>lock taken" ] && [ "${order##*>restoring production>}" = "lock released>" ]; then
        verdict 0 "flag lock" "the lock is taken only after the gate admits, production is evicted after that, and both go back"
    else
        verdict 1 "flag lock" "asked=[$asked] order=$order left=$left"
    fi
    if [ "$outside" = "$limits" ] && [ "$inside" = "$limits" ]; then
        verdict 0 "flag limits" "the gate asked outside the lock has the limits each cell's driver is given"
    else
        verdict 1 "flag limits" "the window was given [$limits]; asked outside the lock with [$outside], the cell's driver was given [$inside]"
    fi
    if [ "${cells:-0}" = 1 ] && [ "$rc" = 0 ] && [ "$production" = "bootout;bootstrap with the step gone;" ] \
        && [ "$record" = '"halted_by_stop_file":false,"ended_not_quiet":true' ] && [ "$left" = 0 ] \
        && grep -q "ending the sweep" "$log" 2>/dev/null; then
        verdict 0 "flag not quiet" "with no resume allowed, a cell the gate refuses ends the sweep: no further cell, production back, the record says why"
    else
        verdict 1 "flag not quiet" "cells=${cells:-0} rc=$rc production=[$production] record=[$record] left=$left"
    fi

    # And the other way: a cell that fails with any other code costs that cell alone.
    fresh; echo 1 >"$home/cell-rc"
    flag_sweep "$WORK/g14-failed" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-failed"
    log="$WORK/g14-failed/window.log"
    planned="$(sed -n 's/.*--- run: \([0-9][0-9]*\) arms x \([0-9][0-9]*\) rounds x \([0-9][0-9]*\) modes.*/\1 \2 \3/p' "$log" 2>/dev/null | head -1)"
    want=0; for n in $planned; do [ "$want" = 0 ] && want=1; want=$((want * n)); done
    cells="$(cells_started)"
    record="$(tr -d ' \n' <"$WORK/g14-failed/validity.json" 2>/dev/null | grep -o '"ended_not_quiet":[a-z]*')"
    left="$(held_or_left)"
    printf '     quiet, and every cell fails with rc 1: planned %s cells, started %s, rc=%s, record [%s], lock or markers left %s\n' \
        "$want" "${cells:-0}" "$rc" "$record" "$left"
    if [ "$want" -gt 1 ] && [ "${cells:-0}" = "$want" ] && [ "$rc" = 0 ] && [ "$left" = 0 ] \
        && [ "$record" = '"ended_not_quiet":false' ] && ! grep -q "ending the sweep" "$log" 2>/dev/null; then
        verdict 0 "flag cell failure" "a cell that fails another way costs that cell alone: every planned cell is tried"
    else
        verdict 1 "flag cell failure" "planned=$want started=${cells:-0} rc=$rc record=[$record] left=$left"
    fi

    # ------------------------------------------------------------ the sweep resumes after a busy spell
    # Ending the sweep on a refused cell gave the lock and production back and cost every cell not yet
    # run. The window now gives both back, waits in the queue as it did at the start, takes both again and
    # runs the refused cell. Here the first cell is refused, and what the window does next is watched:
    # while it waits, when the machine is quiet again, and in each case where it must end the sweep.
    #
    # The sleep log is a stand-in from here on, so that a sleep can be put where a case wants one.
    cat >"$bin/pmset" <<'EOF'
#!/bin/bash
cat "$HOME/sleeps" 2>/dev/null
exit 0
EOF
    chmod +x "$bin/pmset"
    # awk: the window has given the lock back, and the gate has refused it at least once since.
    refused_since='/giving production and the lock back/ {gave = 1} gave && /stand-in driver is busy/ {n++} END {exit !(n >= 1)}'
    recorded() { # <out dir> <key>...: those keys of its validity.json, as key=value
        "$PY" -c '
import json, sys
try:
    data = json.load(open(sys.argv[1] + "/validity.json"))
except Exception as error:
    print("no record:", type(error).__name__)
    raise SystemExit(0)
print(" ".join("%s=%s" % (key, json.dumps(data.get(key, "absent"))) for key in sys.argv[2:]))' "$@"
    }
    holds() { # <window log>: what was taken and given back, in order
        grep -o "quiet outside the lock\|lock taken;\|evicting production\|giving production and the lock back\|restoring production\|lock released\|resumed (" "$1" 2>/dev/null | tr '\n' '>'
    }
    evictions() { tr '\n' ';' <"$home/launchctl" 2>/dev/null; }
    gate_asked() { tr '\n' ' ' <"$home/asked" 2>/dev/null | sed 's/ $//'; } # with the lock free or held, each time
    once="bootout;bootstrap with the step gone;"
    ended_how() { # <out dir>, once its sweep has ended: sets cells, record, reason and left
        cells="$(cells_started)"
        record="$(recorded "$1" resumes ended_not_quiet halted_by_stop_file)"
        reason="$(recorded "$1" end_reason)"
        left="$(held_or_left)"
    }

    # Refused once, and busy from then on. While it waits: no lock, production back, the marker still
    # there, no sampler, no second cell. Production takes a second ask to answer, as it takes many: a
    # window that asked once would call that a failed restore.
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/busy-after"; echo 1 >"$home/cell-rc"; : >"$home/slow-restore"
    flag_sweep "$WORK/g14-resume" &
    pid=$!
    log="$WORK/g14-resume/window.log"
    until_seen "$pid" 600 awk "$refused_since" "$log"
    lock=free; [ -d "$locks/m5-model-load" ] && lock=held
    marker=absent; [ -e "$locks/m5-window-queued/port-flags-$pid" ] && marker=present
    production=down; [ -e "$home/production-up" ] && production=up
    sampler="$(sed -n 's/.*load sampler started (pid \([0-9][0-9]*\),.*/\1/p' "$log" 2>/dev/null | tail -1)"
    sampling=no; [ -n "$sampler" ] && kill -0 "$sampler" 2>/dev/null && sampling=yes
    waiting=no; kill -0 "$pid" 2>/dev/null && waiting=yes
    cells_then="$(cells_started)"
    asked_then="$(sort -u "$home/asked" 2>/dev/null | tr '\n' ' ' | sed 's/ $//')"
    # The first hold's load samples, as they stand with no sampler up: the second hold must add to them.
    cp "$WORK/g14-resume/load-samples.txt" "$WORK/g14-samples-then" 2>/dev/null
    printf '     refused once, then busy: still waiting: %s, lock %s, marker %s, production %s, sampler running: %s, cells started %s, gate asked with the lock [%s]\n' \
        "$waiting" "$lock" "$marker" "$production" "$sampling" "$cells_then" "$asked_then"
    if [ "$waiting" = yes ] && [ "$lock" = free ] && [ "$marker" = present ] && [ "$production" = up ] \
        && [ "$sampling" = no ] && [ -n "$sampler" ] && [ "$cells_then" = 1 ] && [ "$asked_then" = free ]; then
        verdict 0 "flag resume wait" "a refused cell gives the lock and production back, and the window waits with neither"
    else
        verdict 1 "flag resume wait" "waiting=$waiting lock=$lock marker=$marker production=$production sampler running=$sampling (pid ${sampler:-none}) cells=$cells_then asked=[$asked_then]"
    fi
    # Then the machine is quiet again: the refused cell is the next one run, and every cell after it.
    # The machine also slept while the window waited, which the next case reads.
    echo "Entering Sleep" >>"$home/sleeps"
    rm -f "$home/busy"
    sweep_ended "$pid" 900 "$WORK/g14-resume"
    planned="$(sed -n 's/.*--- run: \([0-9][0-9]*\) arms x \([0-9][0-9]*\) rounds x \([0-9][0-9]*\) modes.*/\1 \2 \3/p' "$log" 2>/dev/null | head -1)"
    want=0; for n in $planned; do [ "$want" = 0 ] && want=1; want=$((want * n)); done
    cells="$(cells_started)"
    tried="$(awk '{print $1, $2, $3, $4}' "$WORK/g14-resume/cells.txt" 2>/dev/null | head -2 | tr '\n' ';')"
    order="$(holds "$log")"
    record="$(recorded "$WORK/g14-resume" resumes end_reason ended_not_quiet halted_by_stop_file)"
    slept_between="$(recorded "$WORK/g14-resume" sleeps_before sleeps_after sleeps_under_lock void_timings)"
    left="$(held_or_left)"
    samples_then="$(wc -l <"$WORK/g14-samples-then" 2>/dev/null | tr -d ' ')"
    samples_now="$(wc -l <"$WORK/g14-resume/load-samples.txt" 2>/dev/null | tr -d ' ')"
    samples=lost
    [ "${samples_then:-0}" -ge 1 ] && [ "${samples_now:-0}" -gt "${samples_then:-0}" ] \
        && [ "$(head -n "$samples_then" "$WORK/g14-resume/load-samples.txt")" = "$(cat "$WORK/g14-samples-then")" ] && samples=kept
    printf '     quiet again: rc=%s, planned %s cells, started %s, the first two tries [%s]\n' "$rc" "$want" "${cells:-0}" "$tried"
    printf '       holds %s\n       production [%s], record [%s], lock or markers left %s\n' "$order" "$(evictions)" "$record" "$left"
    printf '       load samples: %s from the first hold, %s in all, the first hold'"'"'s %s\n' "${samples_then:-0}" "${samples_now:-0}" "$samples"
    if [ "$rc" = 0 ] && [ "$want" -gt 1 ] && [ "${cells:-0}" = $((want + 1)) ] && [ "$left" = 0 ] \
        && [ "$tried" = "r1 ar greedy rc=75;r1 ar greedy rc=1;" ] && [ "$(evictions)" = "$once$once" ] \
        && [ "$order" = "quiet outside the lock>lock taken;>evicting production>giving production and the lock back>restoring production>lock released>quiet outside the lock>lock taken;>evicting production>resumed (>restoring production>lock released>" ] \
        && [ "$record" = "resumes=1 end_reason=null ended_not_quiet=false halted_by_stop_file=false" ] \
        && [ "$samples" = kept ] && ! grep -q held "$home/asked" 2>/dev/null; then
        verdict 0 "flag resume" "once the machine is quiet the window takes both again and goes on from the refused cell to the last"
    else
        verdict 1 "flag resume" "rc=$rc planned=$want started=${cells:-0} tried=[$tried] holds=$order production=[$(evictions)] record=[$record] samples=$samples (${samples_then:-0} then, ${samples_now:-0} now) left=$left"
    fi

    # A sleep counts against the timings only inside a hold. Above, one fell between the two holds. Here
    # the machine sleeps during every cell: in the hold that ends in a refusal, and in the one that ends
    # in the report.
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/sleep-in-cell"; echo 1 >"$home/cell-rc"
    flag_sweep "$WORK/g14-slept" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-slept"
    cells="$(cells_started)"
    slept_inside="$(recorded "$WORK/g14-slept" sleeps_before sleeps_after sleeps_under_lock void_timings)"
    printf '     a sleep between two holds: [%s]\n     a sleep in each of %s cells, over two holds: rc=%s [%s]\n' \
        "$slept_between" "${cells:-0}" "$rc" "$slept_inside"
    if [ "$slept_between" = "sleeps_before=0 sleeps_after=1 sleeps_under_lock=0 void_timings=false" ] \
        && [ "${cells:-0}" -gt 2 ] \
        && [ "$slept_inside" = "sleeps_before=0 sleeps_after=$cells sleeps_under_lock=$cells void_timings=true" ]; then
        verdict 0 "flag sleeps" "a sleep while the window waits to resume voids nothing; every sleep inside a hold is counted, and voids the timings"
    else
        verdict 1 "flag sleeps" "between holds [$slept_between], in each of ${cells:-0} cells [$slept_inside]"
    fi

    # Every try refused, one resume allowed: the cell is tried twice, and then the sweep ends. Two rounds
    # are planned here, so that an end which left the first round only would be seen to start the second.
    fresh; echo 75 >"$home/cell-rc"
    MAX_RESUMES=1 SWEEP_ROUNDS=2 flag_sweep "$WORK/g14-cap" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-cap"
    ended_how "$WORK/g14-cap"
    rounds="$(sed -n 's/.*--- run: [0-9][0-9]* arms x \([0-9][0-9]*\) rounds.*/\1/p' "$WORK/g14-cap/window.log" 2>/dev/null | head -1)"
    printf '     every try refused, one resume allowed, %s rounds planned: rc=%s, cells started %s, production [%s], record [%s], %s, left %s\n' \
        "${rounds:-0}" "$rc" "${cells:-0}" "$(evictions)" "$record" "$reason" "$left"
    case "$reason" in *"1 of 1 resumes used"*) named=yes;; *) named=no;; esac
    if [ "$rc" = 0 ] && [ "${rounds:-0}" = 2 ] && [ "${cells:-0}" = 2 ] && [ "$(evictions)" = "$once$once" ] && [ "$left" = 0 ] \
        && [ "$named" = yes ] && [ "$record" = "resumes=1 ended_not_quiet=true halted_by_stop_file=false" ]; then
        verdict 0 "flag resume cap" "a cell refused again once the resumes are used ends the sweep, and the record says so"
    else
        verdict 1 "flag resume cap" "rc=$rc rounds=${rounds:-0} cells=${cells:-0} production=[$(evictions)] record=[$record] $reason left=$left"
    fi

    # A stop while it waits to resume: nothing held, and production not asked back a second time.
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/busy-after"
    flag_sweep "$WORK/g14-stopped" &
    pid=$!
    reached=no; until_seen "$pid" 600 awk "$refused_since" "$WORK/g14-stopped/window.log" && reached=yes
    stop_and_wait "$pid" 60
    clear_hung "$WORK/g14-stopped"
    production=down; [ -e "$home/production-up" ] && production=up
    left="$(held_or_left)"
    printf '     stopped while waiting to resume: reached its wait: %s, rc=%s, production %s [%s], left %s\n' \
        "$reached" "$rc" "$production" "$(evictions)" "$left"
    if [ "$reached" = yes ] && [ "$rc" = 143 ] && [ "$production" = up ] && [ "$(evictions)" = "$once" ] && [ "$left" = 0 ]; then
        verdict 0 "flag resume stop" "a stop while it waits to resume ends it with nothing held, and production is asked back once"
    else
        verdict 1 "flag resume stop" "reached=$reached rc=$rc production=$production [$(evictions)] left=$left"
    fi

    # The stop file ends the sweep with its report, and the record says why: between cells, where it was
    # always read, and while the window waits to resume. `end_reason` is null only for a sweep that ran
    # every cell, so a halt between cells has to name itself too.
    fresh; : >"$locks/m5-window-stop-port-flags"
    flag_sweep "$WORK/g14-stop-first" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-stop-first"
    rm -f "$locks/m5-window-stop-port-flags"
    ended_how "$WORK/g14-stop-first"
    between="rc=$rc, cells started ${cells:-0}, production [$(evictions)], record [$record], $reason, left $left"
    between_ok=no
    case "$reason" in *"stop file"*)
        [ "$rc" = 0 ] && [ "${cells:-0}" = 0 ] && [ "$(evictions)" = "$once" ] && [ "$left" = 0 ] \
            && [ "$record" = "resumes=0 ended_not_quiet=false halted_by_stop_file=true" ] && between_ok=yes ;;
    esac
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/busy-after"
    flag_sweep "$WORK/g14-stop-file" &
    pid=$!
    reached=no; until_seen "$pid" 600 awk "$refused_since" "$WORK/g14-stop-file/window.log" && reached=yes
    : >"$locks/m5-window-stop-port-flags"
    sweep_ended "$pid" 900 "$WORK/g14-stop-file"
    rm -f "$locks/m5-window-stop-port-flags"
    ended_how "$WORK/g14-stop-file"
    printf '     the stop file before the first cell: %s\n' "$between"
    printf '     the stop file while waiting to resume: reached its wait: %s, rc=%s, cells started %s, production [%s], record [%s], %s, left %s\n' \
        "$reached" "$rc" "${cells:-0}" "$(evictions)" "$record" "$reason" "$left"
    case "$reason" in *"stop file"*) named=yes;; *) named=no;; esac
    if [ "$between_ok" = yes ] && [ "$reached" = yes ] && [ "$rc" = 0 ] && [ "${cells:-0}" = 1 ] && [ "$(evictions)" = "$once" ] \
        && [ "$left" = 0 ] && [ "$named" = yes ] && [ "$record" = "resumes=0 ended_not_quiet=false halted_by_stop_file=true" ]; then
        verdict 0 "flag resume stop file" "the stop file ends the sweep with its report, between cells or while it waits to resume, and the record says why"
    else
        verdict 1 "flag resume stop file" "before the first cell: $between; while waiting: reached=$reached rc=$rc cells=${cells:-0} production=[$(evictions)] record=[$record] $reason left=$left"
    fi

    # The waiting a window may do is one sum, over its first wait and each later one, and it is counted
    # before the priority flag is looked at. Three seconds of it are allowed here. First, the gate takes
    # five seconds to answer before the first lock, and the machine is quiet from then on: a window that
    # gave each wait its own three seconds would resume. Second, the refused cell leaves the priority flag
    # up: a window that looked at the flag first would wait on it with no end.
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/slow-first-ask"; echo 1 >"$home/cell-rc"
    QUEUE_BUDGET_S=3 flag_sweep "$WORK/g14-budget" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-budget"
    ended_how "$WORK/g14-budget"
    summed="rc=$rc, cells started ${cells:-0}, gate asked [$(gate_asked)], production [$(evictions)], record [$record], $reason, left $left"
    summed_ok=no
    case "$reason" in *"3s this window may wait were used"*)
        [ "$rc" = 0 ] && [ "${cells:-0}" = 1 ] && [ "$(gate_asked)" = free ] && [ "$(evictions)" = "$once" ] && [ "$left" = 0 ] \
            && [ "$record" = "resumes=0 ended_not_quiet=true halted_by_stop_file=false" ] && summed_ok=yes ;;
    esac
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/priority-after"; echo 1 >"$home/cell-rc"
    QUEUE_BUDGET_S=3 flag_sweep "$WORK/g14-budget-flag" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-budget-flag"
    rm -rf "$locks/m5-window-priority" # the flag the cell raised is this case's, not something the window left
    ended_how "$WORK/g14-budget-flag"
    printf '     three seconds allowed, five used before the first lock, quiet after: %s\n' "$summed"
    printf '     three seconds allowed, the priority flag up after the refusal: rc=%s, cells started %s, production [%s], record [%s], %s, left %s\n' \
        "$rc" "${cells:-0}" "$(evictions)" "$record" "$reason" "$left"
    case "$reason" in *"3s this window may wait were used"*) named=yes;; *) named=no;; esac
    if [ "$summed_ok" = yes ] && [ "$rc" = 0 ] && [ "${cells:-0}" = 1 ] && [ "$(evictions)" = "$once" ] && [ "$left" = 0 ] \
        && [ "$named" = yes ] && [ "$record" = "resumes=0 ended_not_quiet=true halted_by_stop_file=false" ]; then
        verdict 0 "flag resume budget" "the waiting is one sum over every wait and is counted before the priority flag: used up, it ends the sweep with its report"
    else
        verdict 1 "flag resume budget" "five used before the first lock: $summed; flag up after the refusal: rc=$rc cells=${cells:-0} production=[$(evictions)] record=[$record] $reason left=$left"
    fi

    # Production does not come back when it is asked. A window that then went to the queue would have
    # given up the lock with production down: another window could start beside its return, and this one
    # could take the lock again with nothing to evict. It keeps the lock, ends, and asks once more as it leaves.
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/no-restore"; echo 1 >"$home/cell-rc"
    RESTORE_TRIES=1 flag_sweep "$WORK/g14-no-restore" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-no-restore"
    ended_how "$WORK/g14-no-restore"
    order="$(holds "$WORK/g14-no-restore/window.log")"
    printf '     production does not come back: rc=%s, cells started %s, gate asked [%s], holds %s\n' "$rc" "${cells:-0}" "$(gate_asked)" "$order"
    printf '       production [%s], record [%s], %s, left %s\n' "$(evictions)" "$record" "$reason" "$left"
    case "$reason" in *"production did not answer"*) named=yes;; *) named=no;; esac
    if [ "$rc" = 0 ] && [ "${cells:-0}" = 1 ] && [ "$(gate_asked)" = free ] && [ "$left" = 0 ] && [ "$named" = yes ] \
        && [ "$(evictions)" = "bootout;bootstrap with the step gone;bootstrap with the step gone;" ] \
        && [ "$order" = "quiet outside the lock>lock taken;>evicting production>giving production and the lock back>restoring production>restoring production>lock released>" ] \
        && [ "$record" = "resumes=0 ended_not_quiet=false halted_by_stop_file=false" ]; then
        verdict 0 "flag resume restore" "a window whose production does not come back keeps the lock, ends its sweep, and asks again as it leaves"
    else
        verdict 1 "flag resume restore" "rc=$rc cells=${cells:-0} asked=[$(gate_asked)] holds=$order production=[$(evictions)] record=[$record] $reason left=$left"
    fi

    # What the cells run changes while the window waits to resume, which is when the lock is free for a
    # build: the binary, and then the checkout the driver is run from. No cell may run from either: the
    # table has one hash and one commit on it. The stand-in tree is not a repository; a copy of it is.
    cp "$WORK/g9-server" "$WORK/g14-binary"
    { cat "$WORK/g9-server"; echo "# rebuilt while the window waited"; } >"$WORK/g14-rebuilt-binary"
    cp -R "$tree" "$WORK/g14-tree"
    in_tree() { HOME="$home" git -C "$WORK/g14-tree" -c user.name=audit -c user.email=audit@example.invalid "$@"; }
    in_tree init -q && in_tree commit -q --allow-empty -m "as the first hold ran it"
    identity_case() { # <out dir> <worktree, or ""> <binary, or ""> <what changes while it waits...>: sets found
        local out="$1" where="$2" binary="$3" reached=no named=no
        shift 3
        fresh; echo 75 >"$home/cell-rc-first"; : >"$home/busy-after"; echo 1 >"$home/cell-rc"
        flag_sweep "$out" "$where" "$binary" &
        pid=$!
        until_seen "$pid" 600 awk "$refused_since" "$out/window.log" && reached=yes
        "$@"
        rm -f "$home/busy"
        sweep_ended "$pid" 900 "$out"
        ended_how "$out"
        case "$reason" in *"changed while the window waited"*) named=yes;; esac
        found="reached its wait: $reached, rc=$rc, cells started ${cells:-0}, production [$(evictions)], record [$record], left $left, $(printf '%s' "$reason" | cut -c1-140)"
        [ "$reached" = yes ] && [ "$rc" = 0 ] && [ "${cells:-0}" = 1 ] && [ "$(evictions)" = "$once" ] && [ "$left" = 0 ] \
            && [ "$named" = yes ] && [ "$record" = "resumes=0 ended_not_quiet=false halted_by_stop_file=false" ]
    }
    rebuilt_ok=no; identity_case "$WORK/g14-rebuilt" "" "$WORK/g14-binary" cp "$WORK/g14-rebuilt-binary" "$WORK/g14-binary" && rebuilt_ok=yes
    rebuilt="$found"
    committed="$(in_tree rev-parse --short HEAD 2>/dev/null)"
    moved_ok=no; identity_case "$WORK/g14-moved" "$WORK/g14-tree" "" in_tree commit -q --allow-empty -m "made while the window waited" && moved_ok=yes
    printf '     the binary changes while it waits to resume: %s\n' "$rebuilt"
    printf '     the checkout moves (from %s to %s) while it waits to resume: %s\n' "${committed:-no commit}" "$(in_tree rev-parse --short HEAD 2>/dev/null)" "$found"
    if [ "$rebuilt_ok" = yes ] && [ "$moved_ok" = yes ] && [ -n "$committed" ] && [ "$committed" != "$(in_tree rev-parse --short HEAD 2>/dev/null)" ]; then
        verdict 0 "flag resume binary" "a binary or a checkout that changed while the window waited ends the sweep: no cell runs from it, production stays up"
    else
        verdict 1 "flag resume binary" "binary: $rebuilt; checkout (${committed:-no commit}): $found"
    fi

    # A stop that lands in the middle of a step on the lock. Taking it is two things, the directory and
    # its owner line; so was giving it back. Giving it back used to happen only as the window left, with
    # stops ignored; a window that resumes does both between cells, where a stop is acted on at once. One
    # that landed between the two left a lock with no owner line, which no window takes for its own. And
    # an owner line that cannot be written must not leave the directory behind either.
    #
    # `mkdir` and `rm` here do what they are asked, except about the lock. With `$HOME/stop-at-<name>`
    # there, once: the window gets a TERM, and so does whatever started this, as both would from a stop
    # sent to the whole group (Ctrl-C); `rm` is then stopped half way as it would be, the owner line gone
    # and the directory not, unless stops are ignored where it runs. With `$HOME/owner-unwritable` there,
    # once: `mkdir` makes the lock a directory nothing can be written in.
    mkdir -p "$WORK/g14-bin"
    for tool in mkdir rm; do
        cat >"$WORK/g14-bin/$tool" <<'EOF'
#!/bin/bash
name="${0##*/}"
lock="$HOME/.mtplx/locks/m5-model-load"
for arg in "$@"; do
    case "$arg" in
        "$lock" | "$lock"/*)
            if [ "$name" = mkdir ] && [ -e "$HOME/owner-unwritable" ]; then
                /bin/rm -f "$HOME/owner-unwritable"
                /bin/mkdir "$@" && /bin/chmod 555 "$lock"
                exit
            fi
            if [ -e "$HOME/stop-at-$name" ]; then
                /bin/rm -f "$HOME/stop-at-$name"
                for marker in "$HOME"/.mtplx/locks/m5-window-queued/port-flags-*; do
                    [ -e "$marker" ] && kill -TERM "${marker##*-}" && echo "$name" >>"$HOME/stopped-at"
                done
                kill -TERM "$PPID" 2>/dev/null
                if [ "$name" = rm ]; then
                    /bin/rm -f "$lock/owner"
                    kill -TERM $$
                fi
                "/bin/$name" "$@"
                status=$?
                : >"$HOME/lock-step-done"
                exit "$status"
            fi ;;
    esac
done
exec "/bin/$name" "$@"
EOF
        chmod +x "$WORK/g14-bin/$tool"
    done
    step_done() { local i; for ((i = 0; i < 50; i++)); do [ -e "$home/lock-step-done" ] && return 0; sleep 0.2; done; return 1; }
    fresh; : >"$home/stop-at-mkdir"
    PATH="$WORK/g14-bin:$PATH" flag_sweep "$WORK/g14-stop-take" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-stop-take"
    step_done
    taking="stop sent: $(tr '\n' ' ' <"$home/stopped-at" 2>/dev/null | sed 's/ $//'), rc=$rc, production asked $(production_asked) time(s), left $(held_or_left)"
    taking_ok=no
    [ "$(cat "$home/stopped-at" 2>/dev/null)" = mkdir ] && [ "$rc" = 143 ] && [ "$(production_asked)" = 0 ] \
        && [ "$(held_or_left)" = 0 ] && taking_ok=yes
    rm -rf "$locks/m5-model-load" # an owner-less lock, if the case left one, must not hold up the next
    fresh; echo 75 >"$home/cell-rc-first"; : >"$home/stop-at-rm"
    PATH="$WORK/g14-bin:$PATH" flag_sweep "$WORK/g14-stop-give" &
    pid=$!
    sweep_ended "$pid" 900 "$WORK/g14-stop-give"
    giving="stop sent: $(tr '\n' ' ' <"$home/stopped-at" 2>/dev/null | sed 's/ $//'), rc=$rc, production [$(evictions)], left $(held_or_left)"
    giving_ok=no
    [ "$(cat "$home/stopped-at" 2>/dev/null)" = rm ] && [ "$rc" = 143 ] && [ "$(evictions)" = "$once" ] \
        && [ "$(held_or_left)" = 0 ] && giving_ok=yes
    rm -rf "$locks/m5-model-load"
    fresh; : >"$home/owner-unwritable"; echo 1 >"$home/cell-rc"
    PATH="$WORK/g14-bin:$PATH" flag_sweep "$WORK/g14-no-owner" &
    pid=$!
    took=no; until_seen "$pid" 300 grep -q "lock taken; free" "$WORK/g14-no-owner/window.log" && took=yes
    said=no; grep -q "owner line could not be written" "$WORK/g14-no-owner/window.log" 2>/dev/null && said=yes
    stop_and_wait "$pid" 60
    clear_hung "$WORK/g14-no-owner"
    writing="said so: $said, went on to take the lock: $took, stopped rc=$rc, left $(held_or_left)"
    writing_ok=no
    [ "$said" = yes ] && [ "$took" = yes ] && [ "$rc" = 143 ] && [ "$(held_or_left)" = 0 ] && writing_ok=yes
    rm -rf "$locks/m5-model-load"
    printf '     a stop as the lock is taken: %s\n     a stop as the lock is given back between holds: %s\n     an owner line that cannot be written: %s\n' \
        "$taking" "$giving" "$writing"
    if [ "$taking_ok" = yes ] && [ "$giving_ok" = yes ] && [ "$writing_ok" = yes ]; then
        verdict 0 "flag lock steps" "a stop that lands as the lock is taken or given back, or an owner line that cannot be written, leaves no lock behind"
    else
        verdict 1 "flag lock steps" "taking: $taking; giving back: $giving; owner line: $writing"
    fi
fi

# ---------------------------------------------------------------- G15 the nightly chain and the sweep's deadline
# plan_gate_nightly.sh started the sweep with a quiet deadline of an hour, "to wait for real quiet rather
# than error out at fifteen minutes". That deadline is how long a cell may wait once the lock is held and
# production is down: on 2026-12-23 five cells waited it out, five hours, for no row. The sweep waits for
# quiet in its queue now, so the chain gives it no deadline of its own, and one it is given still passes.
say ""
say "G15 plan_gate_nightly.sh gives the sweep no quiet deadline of its own"
chain="$WORK/g15-tree"
mkdir -p "$chain/rust/tools/parity"
cat >"$chain/rust/tools/parity/port_flag_window.sh" <<'EOF'
#!/bin/bash
# Stands in for the sweep: writes down the quiet deadline it was started with, or that it was given none.
printf '%s\n' "${QUIET_DEADLINE-none}" >"$HOME/chain-deadline"
EOF
chain_gives() { # [NAME=value...]: run the shipped chain on the stand-ins; prints what its sweep was started with
    fresh
    env -u QUIET_DEADLINE "$@" HOME="$home" WORKTREE="$chain" CARGO="$WORK/g11-step" RS="$WORK/g11-step" PY="$PY" \
        OUT_DIR="$WORK/g15-out" bash "$HERE/plan_gate_nightly.sh" >/dev/null 2>&1
    cat "$home/chain-deadline" 2>/dev/null || printf 'no sweep was started'
}
own="$(chain_gives)"
given="$(chain_gives QUIET_DEADLINE=123)"
printf '     the sweep is started with a deadline of: %s; and when the chain is given 123: %s\n' "$own" "$given"
if [ "$own" = none ] && [ "$given" = 123 ]; then
    verdict 0 "nightly deadline" "the chain gives the sweep no quiet deadline of its own, and passes on one it is given"
else
    verdict 1 "nightly deadline" "with none given the sweep was started with [$own]; given 123, with [$given]"
fi

# ---------------------------------------------------------------- G16 the priority flag, read again before the lock
# Every window reads the priority flag at the top of a pass. Four of them then did something long before
# they took the lock, and did not read it again. lane_speed_window.sh asks the driver's gate, ten seconds
# and more. block_census, class_timing and fullpack_attribution left their loop and took the lock in a
# second one that waited on the lock alone: a window that lost the grab to another sat there for that
# window's whole run and took the lock the moment it came free, with the flag, the memory and the six
# hours unread. In each case here the flag goes up in that gap, and the window must not take the lock.
say ""
say "G16 the priority flag is read again before the lock: lane_speed, block_census, class_timing, fullpack_attribution"
# First the flag down, which is its directory there and empty: the window takes the lock. (It then
# leaves: this stand-in binary fails its preflight.) One that took the directory for the flag would wait.
fresh
lane_window "$WORK/g16-lane-down" &
pid=$!
if ended "$pid" 300; then wait "$pid"; down_rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; down_rc=hung; fi
took=no; grep -q "lock taken; free" "$WORK/g16-lane-down/window.log" 2>/dev/null && took=yes
held_back="$(grep -c "priority flag" "$WORK/g16-lane-down/window.log" 2>/dev/null)"
down_left="$(held_or_left)"
rm -rf "$locks/m5-model-load"
find "$locks/m5-window-queued" -type f -delete 2>/dev/null
fresh; : >"$home/raise-priority"
lane_window "$WORK/g16-lane" &
pid=$!
until_seen "$pid" 300 grep -q "waiting: priority flag present" "$WORK/g16-lane/window.log"
seen="$(grep -c "priority flag raised while the gate was asked" "$WORK/g16-lane/window.log" 2>/dev/null)"
lock=free; [ -d "$locks/m5-model-load" ] && lock=held
waiting=no; kill -0 "$pid" 2>/dev/null && waiting=yes
stop_and_wait "$pid" 30
rm -rf "$locks/m5-window-priority"
left="$(held_or_left)"
printf '     lane_speed_window.sh, the flag down (its directory empty): took the lock: %s, held back %s time(s), rc=%s, left %s\n' \
    "$took" "${held_back:-0}" "$down_rc" "$down_left"
printf '     lane_speed_window.sh, a flag raised while the gate is asked: seen %s time(s), lock %s, still waiting: %s; stopped rc=%s, left %s\n' \
    "${seen:-0}" "$lock" "$waiting" "$rc" "$left"
if [ "$took" = yes ] && [ "${held_back:-0}" = 0 ] && [ "$down_rc" = 1 ] && [ "$down_left" = 0 ] \
    && [ "${seen:-0}" -ge 1 ] && [ "$lock" = free ] && [ "$waiting" = yes ] && [ "$rc" = 143 ] && [ "$left" = 0 ]; then
    verdict 0 "lane priority" "a priority flag raised while the gate is asked is seen before the lock is taken, and an empty flag directory holds nothing back"
else
    verdict 1 "lane priority" "flag down: took=$took held back=${held_back:-0} rc=$down_rc left=$down_left; raised: seen=${seen:-0} lock=$lock waiting=$waiting rc=$rc left=$left"
fi

# The three older windows look at the memory last. With `$HOME/rival-at-memory` in place and the lock
# free, this does once what another window would have done just then, and takes the lock.
cat >"$bin/vm_stat" <<'EOF'
#!/bin/bash
if [ -e "$HOME/rival-at-memory" ] && [ ! -d "$HOME/.mtplx/locks/m5-model-load" ]; then
    rm -f "$HOME/rival-at-memory"
    mkdir "$HOME/.mtplx/locks/m5-model-load" \
        && echo "rival-window 20261223-000000 pid 1" >"$HOME/.mtplx/locks/m5-model-load/owner"
fi
exec /usr/bin/vm_stat "$@"
EOF
chmod +x "$bin/vm_stat"
flag_lines() { cat "$1"/*.log 2>/dev/null | grep -c "waiting: priority flag present"; } # <out dir>
priority_reread_case() { # <label> <window script> [arguments...]
    local label="$1" script="$2" out="$WORK/g16-$1" lost=no took=no waiting=no before after i
    shift 2
    fresh
    # The flag is up to begin with, which holds the window in its queue where it can be seen to be.
    mkdir -p "$locks/m5-window-priority"; : >"$locks/m5-window-priority/audit"
    g11_window "$script" "$out" 0 "$@" &
    pid=$!
    until_seen "$pid" 90 logged "$out" "waiting: priority flag present"
    # Down, with a rival waiting at the window's look at the memory: the window loses the grab.
    : >"$home/rival-at-memory"
    rm -rf "$locks/m5-window-priority"
    until_seen "$pid" 90 logged "$out" "lock taken under us" && lost=yes
    before="$(flag_lines "$out")"
    # Up again while the rival holds the lock, and then the rival gives the lock back. Either the window
    # says twice more that the flag is up, or (the defect) it takes the lock.
    mkdir -p "$locks/m5-window-priority"; : >"$locks/m5-window-priority/audit"
    rm -rf "$locks/m5-model-load"
    for ((i = 0; i < 90; i++)); do
        if [ -d "$locks/m5-model-load" ]; then took=yes; break; fi
        [ "$(flag_lines "$out")" -ge $((before + 2)) ] && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    after="$(flag_lines "$out")"
    kill -0 "$pid" 2>/dev/null && waiting=yes
    stop_and_wait "$pid" 60
    reap "$home/step.pid" "$home/grand.pid"
    rm -rf "$locks/m5-window-priority"
    left="$(held_or_left)"
    printf '     %s: lost the grab to a rival: %s; flag raised before the rival left: said so %s more time(s), took the lock: %s, still waiting: %s; stopped rc=%s, left %s\n' \
        "$script" "$lost" "$((after - before))" "$took" "$waiting" "$rc" "$left"
    if [ "$lost" = yes ] && [ "$took" = no ] && [ "$((after - before))" -ge 2 ] && [ "$waiting" = yes ] \
        && [ "$rc" = 143 ] && [ "$left" = 0 ]; then
        verdict 0 "$label priority" "a window that lost the lock to another reads the priority flag again before it takes it"
    else
        verdict 1 "$label priority" "lost=$lost said again=$((after - before)) took=$took waiting=$waiting rc=$rc left=$left"
    fi
}
if [ "$(PATH="$bin:$PATH" command -v vm_stat)" != "$bin/vm_stat" ] \
    || [ "$(PATH="$bin:$PATH" command -v launchctl)" != "$bin/launchctl" ] \
    || [ "$(PATH="$bin:$PATH" command -v curl)" != "$bin/curl" ]; then
    verdict 1 "G16" "the stand-in vm_stat, launchctl and curl are not first on PATH, so no window was run"
else
    priority_reread_case census block_census_window.sh
    priority_reread_case class-timing class_timing_window.sh
    priority_reread_case fullpack fullpack_attribution_window.sh \
        "$WORK/g11-census.jsonl" "$WORK/g11-cases.json" "$WORK/g11-cases.json"
fi

# ---------------------------------------------------------------- G17 the sweep's timings, cell by cell
# One load reading over the ceiling, or one sleep, voided every timing of a sweep: 72 cells for one busy
# minute, and a sweep that resumes after a busy spell has one by construction. The report now judges
# each cell by the readings taken while it ran, and the ledger builds its ms columns from the cells that
# are left. What has to hold: a busy moment or a sleep voids the cells it touched and no others; a cell
# that cannot be shown to have been quiet is void; a record with a void cell in it never reads as clean;
# and the table leaves a void cell's timings out without losing its digests.
say ""
say "G17 port_flag_window.sh: a busy moment or a sleep voids the cells it touched, and only those"
# The sweep's own three report blocks, run on the files of a sweep that a case has prepared.
extract_block "$HERE/port_flag_window.sh" "\"\$PY\" - \"\$OUT_DIR\" <<" >"$WORK/g17-merge.py"
extract_block "$HERE/port_flag_window.sh" 'NOT_QUIET_RC" <<' >"$WORK/g17-validity.py"
extract_block "$HERE/port_flag_window.sh" 'python3 - "' >"$WORK/g17-ledger.py"
# The ceiling, the lag and the driver's exit code for a refusal are the sweep's own, read by running the
# lines that set them with nothing set: a default that moved would move the cases below with it.
shipped() { # <name>: what the sweep gives that setting when nothing has set it
    env -u "$1" bash -c "$(grep -m1 "^$1=" "$HERE/port_flag_window.sh"); printf '%s' \"\$$1\"" 2>/dev/null
}
ceiling_shipped="$(shipped MAX_LOAD)"; lag_shipped="$(shipped LOAD_LAG_S)"; refused_shipped="$(shipped NOT_QUIET_RC)"
printf '     the sweep, with nothing set: a ceiling of %s, a lag of %s s, and %s for a refused cell\n' \
    "${ceiling_shipped:-?}" "${lag_shipped:-?}" "${refused_shipped:-?}"
# A quiet sweep, as its files: three rounds of the arms ar, ar-again and w6, greedy, nine cells of 40 s
# that start 200 s apart, all in hold 1, the load 2.0 at every reading and no sleep. Each change puts
# one thing wrong. A cell may be named with a pattern. `modes=2` adds the nine sampled cells after them.
cat >"$WORK/g17-cases.py" <<'EOF'
import contextlib
import fnmatch
import io
import json
import runpy
import sys
from pathlib import Path

work, merge, validity, ledger = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
CEILING, LAG, REFUSED = sys.argv[5], sys.argv[6], sys.argv[7]
ARMS = {"ar": 10.0, "ar-again": 10.2, "w6": 8.0}
OLD = {  # the record as it was written before it had cells in it
    "void": {"void_timings": True, "timings_void_reason": "load1 peaked at 35.0 against a ceiling of 8.0",
             "load1_peak": 35.0, "load1_samples": 55, "load1_ceiling": 8.0},
    "quiet": {"void_timings": False, "timings_void_reason": None,
              "load1_peak": 3.0, "load1_samples": 55, "load1_ceiling": 8.0},
}


def block(path, *args):  # one of the sweep's report blocks, with the arguments the sweep gives it
    said = io.StringIO()
    sys.argv = [path, *args]
    try:
        with contextlib.redirect_stdout(said):
            runpy.run_path(path, run_name="__main__")
    except SystemExit:
        pass
    return said.getvalue()


def case(name, changes):
    out = work / name
    out.mkdir(parents=True)
    cells, at = {}, 10000
    for mode, slower in (("greedy", 0.0), ("sampled", 5.0))[:2 if "modes=2" in changes else 1]:
        for rnd in (1, 2, 3):
            for arm, ms in ARMS.items():
                cells[f"r{rnd}-{arm}-{mode}"] = {
                    "hold": "1", "rc": "0", "start": str(at), "end": str(at + 40), "l0": "2.0", "l1": "2.0",
                    "earlier": [], "recorded": True,
                    "row": {"variant": arm, "prompt": "short", "text_sha": "sha-" + arm, "load1_after": 2.0,
                            "decode_ms_per_token": round(ms + slower + rnd / 100, 2),
                            "server_timings": {"draft_n": 5}}}
                at += 200
    samples = [f"{t} 2.0" for t in range(10000, at, 60)]
    sleeps = {"1": "0"}
    given = {"slept": "0", "lag": LAG, "old-record": "", "modes": "1"}
    rows = sampled = True
    attempt = False
    for change in changes:
        what, _, rest = change.partition("=")
        target, _, value = rest.partition(":")
        hit = [c for cell, c in cells.items() if fnmatch.fnmatchcase(cell, target)]
        if what == "row":
            for c in hit:
                c["row"]["load1_after"] = None if value == "null" else float(value)
        elif what == "ms":
            for c in hit:
                c["row"]["decode_ms_per_token"] = float(value)
        elif what == "sha":
            for c in hit:
                c["row"]["text_sha"] = value
        elif what in ("l0", "l1", "start", "end", "hold", "rc"):
            for c in hit:
                c[what] = value
        elif what == "unrecorded":
            for c in hit:
                c["recorded"] = False
        elif what == "cut":  # the line for the cell's last try, short of its last field
            for c in hit:
                c["cut"] = True
        elif what == "raw-sample":  # a line of the sampler's file: <time>:<load>
            samples.append(f"{target} {value}")
        elif what == "sample":  # <cell>:<seconds after the cell starts>:<load>
            after, _, load = value.partition(":")
            samples += [f"{int(c['start']) + int(after)} {load}" for c in hit]
        elif what == "refused":  # an earlier try of the cell, refused: <cell>:<seconds after its start>:<load>
            after, _, load = value.partition(":")
            for cell, c in cells.items():
                if fnmatch.fnmatchcase(cell, target):
                    began = int(c["start"]) + int(after)
                    c["earlier"].append(f"{cell} 1 {REFUSED} {began} {began + 5} {load} {load}")
        elif what == "sleeps":  # <hold>:<sleeps counted in it>
            sleeps[target] = value
        elif what == "uncounted":  # <hold>
            del sleeps[target]
        elif what == "no-samples":
            sampled = False
        elif what == "no-rows":
            rows = False
        elif what == "attempt":
            attempt = True
        elif what in given:
            given[what] = rest
        else:
            raise SystemExit(f"{name}: no such change as {change}")
    times = []
    for cell, c in cells.items():
        if rows:
            (out / f"cell-{cell}.json").write_text(json.dumps({"runs": [c["row"]], "errors": []}))
        times += c["earlier"]
        if c["recorded"]:
            line = f"{cell} {c['hold']} {c['rc']} {c['start']} {c['end']} {c['l0']} {c['l1']}"
            times.append(line.rsplit(" ", 1)[0] if c.get("cut") else line)
    if attempt:
        row = dict(cells["r1-w6-greedy"]["row"])
        (out / "attempt-1.json").write_text(json.dumps({"runs": [row], "errors": []}))
    (out / "cell-times.txt").write_text("".join(line + "\n" for line in times))
    (out / "hold-sleeps.txt").write_text(
        "".join(f"{hold} {count}\n" for hold, counts in sleeps.items() for count in counts.split(",")))
    if sampled:
        (out / "load-samples.txt").write_text("".join(line + "\n" for line in samples))
    block(merge, str(out))
    block(validity, str(out), "0", "0", "0", "sha", CEILING, "0", "0", given["slept"], "", given["lag"], REFUSED)
    record = json.loads((out / "validity.json").read_text())
    if given["old-record"]:
        record = OLD[given["old-record"]]
        (out / "validity.json").write_text(json.dumps(record))
    (out / "ledger.txt").write_text(block(ledger, str(out)))
    voids = record.get("void_cells")
    if voids is None:
        shown = "no cells in the record"
    elif voids and len(voids) == record["cells_timed"]:
        shown = "all"
    else:
        shown = ",".join(voids) or "none"
    first = next((c["reason"] for c in record.get("cells", []) if c["void"]), "-")
    return (f"{shown}|{json.dumps(record['void_timings'])}|{record.get('cells_timed', '-')}"
            f"|{first}|{record['timings_void_reason']}")


for line in sys.stdin:
    name, _, changes = line.rstrip("\n").partition("|")
    if not name:
        continue
    try:
        print(f"{name}|{case(name, changes.split())}")
    except Exception as error:
        print(f"{name}|raised {type(error).__name__}: {error}")
EOF
cat >"$WORK/g17-cases.txt" <<'EOF'
quiet|
row|row=r2-w6-greedy:9.5
sample-inside|sample=r2-w6-greedy:20:9.5
sample-lag-edge|sample=r2-w6-greedy:100:9.5
sample-past-lag|sample=r2-w6-greedy:101:9.5
sample-before|sample=r2-w6-greedy:-1:9.5
no-lag-edge|lag=0 sample=r2-w6-greedy:40:9.5
no-lag-past|lag=0 sample=r2-w6-greedy:41:9.5
end|l1=r2-w6-greedy:9.5
start|l0=r2-w6-greedy:9.5
at-ceiling|l1=r2-w6-greedy:8.0 row=r1-ar-greedy:8.0
refused-try|refused=r3-ar-greedy:-130:9.5
two|row=r1-ar-greedy:9.5 l1=r3-w6-greedy:12
neighbour|start=r3-ar-greedy:11040 end=r3-ar-greedy:11080 l1=r3-ar-greedy:9.5
rows-and-rc-1|rc=r2-w6-greedy:1
unrecorded|unrecorded=r2-w6-greedy
cut-line|refused=r2-w6-greedy:-130:2.0 cut=r2-w6-greedy
last-line-lost|refused=r2-w6-greedy:-130:2.0 unrecorded=r2-w6-greedy
end-before-start|end=r2-w6-greedy:10900
sample-no-time|raw-sample=?:2.0
sample-no-load|raw-sample=10020:?
unreadable|l1=r2-w6-greedy:999
garbled|l0=r2-w6-greedy:?
no-start|start=r2-w6-greedy:?
row-null|row=r2-w6-greedy:null
row-nan|row=r2-w6-greedy:nan
uncounted|uncounted=1
count-garbled|sleeps=1:?
no-samples|no-samples
attempt|attempt
slept-hold-1|hold=r3-*:2 sleeps=1:1 sleeps=2:0 slept=1
slept-hold-2|hold=r3-*:2 sleeps=1:0 sleeps=2:2 slept=2
slept-negative|sleeps=1:-3 slept=-3
slept-then-not|sleeps=1:1,0 slept=1
partly|row=r2-w6-greedy:9.5 ms=r2-w6-greedy:99 sha=r2-w6-greedy:changed
thin-reference|row=r1-ar-greedy:9.5 row=r2-ar-greedy:9.5
no-null-control|row=r?-ar-again-greedy:9.5
no-reference|row=r?-ar-greedy:9.5
thin-arm|row=r1-w6-greedy:9.5 row=r2-w6-greedy:9.5
thin-null-control|row=r1-ar-again-greedy:9.5 row=r2-ar-again-greedy:9.5
one-column-loses-its-null|modes=2 row=r?-ar-again-sampled:9.5
all-busy|row=*:9.5 ms=r2-w6-greedy:99
none-timed|no-rows
none-timed-busy|no-rows sample=r1-ar-greedy:0:9.5
none-timed-slept|no-rows slept=1
none-timed-unsampled|no-rows no-samples
none-timed-garbled|no-rows raw-sample=10020:?
old-void|old-record=void ms=r2-w6-greedy:99
old-quiet|old-record=quiet
EOF
observed="$("$PY" "$WORK/g17-cases.py" "$WORK/g17" "$WORK/g17-merge.py" "$WORK/g17-validity.py" \
    "$WORK/g17-ledger.py" "$ceiling_shipped" "$lag_shipped" "$refused_shipped" <"$WORK/g17-cases.txt" 2>&1)"
fact() { printf '%s\n' "$observed" | awk -F'|' -v name="$1" -v n="$2" '$1 == name {print $n; exit}'; }
voided() { # <case> <its void cells> <void_timings> <timed cells>: adds to `bad` whatever else it found
    local got
    got="$(fact "$1" 2)|$(fact "$1" 3)|$(fact "$1" 4)"
    printf '       %-22s void: %s; void_timings %s; %s timed\n' "$1" "$(fact "$1" 2)" "$(fact "$1" 3)" "$(fact "$1" 4)"
    [ "$got" = "$2|$3|$4" ] || bad="${bad:+$bad; }$1: [$got], not [$2|$3|$4]"
}
because() { # <case> <ERE for the reason its first void cell is given>
    fact "$1" 5 | grep -qE "$2" || bad="${bad:+$bad; }$1: its reason is [$(fact "$1" 5)]"
}
run_reason() { # <case> <ERE for the reason the record gives for the run>
    fact "$1" 6 | grep -qE "$2" || bad="${bad:+$bad; }$1: the run's reason is [$(fact "$1" 6)]"
}
table() { # <case> <ERE that a line of its ledger must match>
    grep -qE -- "$2" "$WORK/g17/$1/ledger.txt" 2>/dev/null || bad="${bad:+$bad; }$1: no ledger line matches [$2]"
}
no_table() { # <case> <ERE that no line of its ledger may match>
    if grep -qE -- "$2" "$WORK/g17/$1/ledger.txt" 2>/dev/null || [ ! -s "$WORK/g17/$1/ledger.txt" ]; then
        bad="${bad:+$bad; }$1: a ledger line matches [$2], or there is no ledger"
    fi
}
rounds_1_2="r1-ar-again-greedy,r1-ar-greedy,r1-w6-greedy,r2-ar-again-greedy,r2-ar-greedy,r2-w6-greedy"
over_run=" 9\.5 against a ceiling of 8\.0$"
over=" 9\.5 against a ceiling of 8\.0 between its start and 60 s after its end$"

# Each place a load reading comes from, and how far a reading reaches. The 1-minute average lags, so a
# reading counts against a cell that ended up to 60 s before it: to the second, and no further.
printf '     the load, by where it was read:\n'
bad=""
voided quiet none false 9
voided row r2-w6-greedy true 9;             because row "^load1 reached$over"
voided sample-inside r2-w6-greedy true 9;   because sample-inside "^load1 reached$over"
voided sample-lag-edge r2-w6-greedy true 9
voided sample-past-lag none false 9
voided sample-before none false 9
# With a lag of 0, as the sweep can be given: a reading counts up to the second the cell ended in.
voided no-lag-edge r2-w6-greedy true 9
voided no-lag-past none false 9
voided end r2-w6-greedy true 9
voided start r2-w6-greedy true 9
voided at-ceiling none false 9
# A try of the next cell that was refused 30 s after this one ended, at a load of 9.5: it counts against
# this cell, and not against the next, whose rows are from its last try.
voided refused-try r2-w6-greedy true 9
voided two r1-ar-greedy,r3-w6-greedy true 9
# Cells run back to back, as they do: the next cell's own last reading is high 40 s after this one ended.
voided neighbour r2-w6-greedy,r3-ar-greedy true 9
# A cell whose driver left with 1 and rows in its file is judged like any other.
voided rows-and-rc-1 none false 9
run_reason two "^2 of 9 timed cells are void; the ms columns are built from the other 7$"
if [ -z "$bad" ]; then
    verdict 0 "flag cell load" "a load reading over the ceiling voids the cells it was taken in or within 60 s after, and no others"
else
    verdict 1 "flag cell load" "$bad"
fi

# A cell that cannot be shown to have been quiet is void: unknown is not quiet.
printf '     what is not known about a cell:\n'
bad=""
voided unrecorded r2-w6-greedy true 9;  because unrecorded "^no start and end are on record"
# Its last try's line is short of a field, and an earlier try of it, refused on a quiet machine, is whole:
# the earlier one must not answer for it.
voided cut-line r2-w6-greedy true 9;    because cut-line "^the line for its last try is not whole$"
voided unreadable r2-w6-greedy true 9;  because unreadable "^load1 reached 999\.0 "
voided garbled r2-w6-greedy true 9;     because garbled "^a load reading taken while it ran does not parse$"
# A time that does not parse leaves a reading with nowhere to go, so it counts against every cell.
voided no-start all true 9;             because no-start "^a load reading has no time to place it by"
voided sample-no-time all true 9;       because sample-no-time "^a load reading has no time to place it by"
voided sample-no-load r1-ar-greedy true 9
because sample-no-load "^a load reading taken while it ran does not parse$"
# The last line on record for it says the try was refused, and a refused try writes no row: its rows are
# from a try whose line is missing.
voided last-line-lost r2-w6-greedy true 9;  because last-line-lost "^the last try on record for it was refused"
voided end-before-start r2-w6-greedy true 9;  because end-before-start "^its end is before its start$"
voided row-null r2-w6-greedy true 9;    because row-null "^a load reading taken while it ran does not parse$"
voided row-nan r2-w6-greedy true 9;     because row-nan "^a load reading taken while it ran does not parse$"
voided uncounted all true 9;            because uncounted "^the sleeps of hold 1 were not counted$"
voided count-garbled all true 9;        because count-garbled "^the sleeps of hold 1 were not counted$"
voided no-samples all true 9;           because no-samples "^no load samples were recorded"
voided attempt attempt-1 true 10;       because attempt "^no start and end are on record"
if [ -z "$bad" ]; then
    verdict 0 "flag cell unknown" "a cell with no whole record of its last try, a reading that cannot be read or placed, uncounted sleeps or no load samples is void"
else
    verdict 1 "flag cell unknown" "$bad"
fi

# A sleep voids the cells of the hold it fell in. By hold, because the sleep log takes half a minute
# to read: it is read as a hold starts and as it ends.
printf '     a sleep, by the hold it fell in:\n'
bad=""
voided slept-hold-1 "$rounds_1_2" true 9;  because slept-hold-1 "^the machine slept during hold 1$"
voided slept-hold-2 r3-ar-again-greedy,r3-ar-greedy,r3-w6-greedy true 9
because slept-hold-2 "^the machine slept during hold 2$"
voided slept-negative all true 9;          run_reason slept-negative "^machine slept during the window$"
# Two counts for one hold, the second of them zero: the first still stands.
voided slept-then-not all true 9;          because slept-then-not "^the machine slept during hold 1$"
if [ -z "$bad" ]; then
    verdict 0 "flag cell sleep" "a sleep voids the cells of the hold it fell in, and leaves the other hold's"
else
    verdict 1 "flag cell sleep" "$bad"
fi

# The ledger. One of w6's three cells is void and its row says 99 ms: the median is of the other two,
# the row's draft count and digest are still there, and the cell is named above the table. Then what
# leaving cells out can do to a comparison: thin the reference to one cell, or take the null control.
printf '     the table, with void cells left out:\n'
bad=""
table quiet "^timings qualified: 9 timed cells, none void; .* is 2\.0 \(ceiling 8\.0\)$"
table at-ceiling "^timings qualified: 9 timed cells, none void; .* is 8\.0 \(ceiling 8\.0\)$"
table quiet "^w6 +8\.02/3/ 0\.02 +draft_n +15$"
table quiet "^ +short-greedy: -2\.00 resolved \(floor 0\.20\)$"
voided partly r2-w6-greedy true 9
table partly "^TIMINGS PARTLY VOID: 1 of 9 timed cells are left out of the ms columns$"
table partly "^  r2-w6-greedy: load1 reached$over"
table partly "^w6 +8\.02/2/ 0\.02 +draft_n +15$"
table partly "^ +short-greedy: -2\.00 resolved \(floor 0\.20\)$"
table partly "^  w6 +greedy +\['changed', 'sha-w6'\]$"
no_table partly "^TIMINGS VOID|99\.00|/3/90"
voided thin-reference r1-ar-greedy,r2-ar-greedy true 9
table thin-reference "^ar +10\.03/1/ 0\.00 +draft_n +15 +reference$"
table thin-reference "^ +short-greedy: -2\.01 undetermined: the reference has n=1$"
no_table thin-reference "resolved|inside the"
voided no-null-control r1-ar-again-greedy,r2-ar-again-greedy,r3-ar-again-greedy true 9
table no-null-control "^ar-again +- +draft_n +15$"
table no-null-control "^ +short-greedy: -2\.00 undetermined: no null control in this column$"
no_table no-null-control "resolved|inside the|^null control"
voided no-reference r1-ar-greedy,r2-ar-greedy,r3-ar-greedy true 9
table no-reference "^NOTE: no 'ar' rows are left once the void cells are out, so no arm has a reference"
table no-reference "^ar +- +draft_n +15 +reference$"
no_table no-reference "rows landed|short-greedy: "
# The arm itself down to one cell, then the null control down to one: neither is a comparison.
voided thin-arm r1-w6-greedy,r2-w6-greedy true 9
table thin-arm "^w6 +8\.03/1/ 0\.00 +draft_n +15$"
table thin-arm "^ +short-greedy: -1\.99 undetermined: n=1, no spread$"
voided thin-null-control r1-ar-again-greedy,r2-ar-again-greedy true 9
table thin-null-control "^ +short-greedy: -2\.00 undetermined: the null control has n=1$"
no_table thin-null-control "resolved|inside the"
# Two columns, and the null control void in the sampled one only: the greedy column keeps its cells and
# its verdict, and the sampled one has none to give.
voided one-column-loses-its-null r1-ar-again-sampled,r2-ar-again-sampled,r3-ar-again-sampled true 18
table one-column-loses-its-null "^ar-again +10\.22/3/ 0\.02 +- +draft_n +30$"
table one-column-loses-its-null "^w6 +8\.02/3/ 0\.02 +13\.02/3/ 0\.02 +draft_n +30$"
table one-column-loses-its-null "^ +short-greedy: -2\.00 resolved \(floor 0\.20\)$"
table one-column-loses-its-null "^ +short-sampled: -2\.00 undetermined: no null control in this column$"
if [ -z "$bad" ]; then
    verdict 0 "flag cell table" "the ledger leaves a void cell's timings out, keeps its digest and draft count, and calls no thinned comparison resolved"
else
    verdict 1 "flag cell table" "$bad"
fi

# The whole run. With every timed cell void the table is printed whole under the banner, as it was. With
# no cell timed there is no cell to judge and the run's own answer stands. And a record written before
# this, with no cells in it, reads as it did.
printf '     the run as a whole:\n'
bad=""
voided all-busy all true 9
run_reason all-busy "^each of the 9 timed cells is void; the first, r1-ar-again-greedy: load1 reached$over"
table all-busy "^TIMINGS VOID: each of the 9 timed cells is void"
table all-busy "^w6 +8\.03/3/90\.99 +draft_n +15$"
no_table all-busy "PARTLY|^timings qualified"
voided none-timed none false 0
table none-timed "^timings qualified: no sleep, load1 peak 2\.0 over [0-9]+ samples \(ceiling 8\.0\)$"
voided none-timed-busy none true 0;       run_reason none-timed-busy "^load1 peaked at$over_run"
voided none-timed-garbled none true 0;    run_reason none-timed-garbled "^1 load sample\(s\) do not parse$"
voided none-timed-slept none true 0;      run_reason none-timed-slept "^machine slept during the window$"
voided none-timed-unsampled none true 0;  run_reason none-timed-unsampled "^no load samples were recorded"
table none-timed-busy "^TIMINGS VOID: load1 peaked at$over_run"
voided old-void "no cells in the record" true -
table old-void "^TIMINGS VOID: load1 peaked at 35\.0 against a ceiling of 8\.0$"
table old-void "^w6 +8\.03/3/90\.99 +draft_n +15$"
voided old-quiet "no cells in the record" false -
table old-quiet "^timings qualified: no sleep, load1 peak 3\.0 over 55 samples \(ceiling 8\.0\)$"
table old-quiet "^w6 +8\.02/3/ 0\.02 +draft_n +15$"
if [ -z "$bad" ]; then
    verdict 0 "flag cell whole run" "with every timed cell void, none timed, or a record from before, the run reads as it did"
else
    verdict 1 "flag cell whole run" "$bad"
fi

# The shipped sweep, on the stand-ins, writing what those cases were given: two rounds, the second with
# the arms in reverse. The load is a stand-in too: `$HOME/load-now`, which a cell can leave high behind
# it. One cell sleeps, in the first hold. The fifth is refused once, so a second hold begins and the cell
# is tried again in it. One cell, a sampled one, leaves the machine busy as it ends: its own last reading
# is high, and so is the first reading of the cell after it, which is the next arm's greedy one, so that
# each of those arms has one mode void and the other not. One fails with no row, where an earlier run in
# the same directory left rows, a line that vouches for them, a sleep count and a load sample. Readings
# here reach no further than the second they were taken in, since a cell of the stand-in driver lasts a
# moment and not 45 s.
cat >"$bin/sysctl" <<'EOF'
#!/bin/bash
if [ "$*" = "-n vm.loadavg" ] && [ -s "$HOME/load-now" ]; then
    printf '{ %s 0.00 0.00 }\n' "$(cat "$HOME/load-now")"
    exit 0
fi
exec /usr/sbin/sysctl "$@"
EOF
chmod +x "$bin/sysctl"
if [ "$(PATH="$bin:$PATH" command -v sysctl)" != "$bin/sysctl" ] \
    || [ "$(PATH="$bin:$PATH" command -v pmset)" != "$bin/pmset" ] \
    || [ "$(PATH="$bin:$PATH" command -v launchctl)" != "$bin/launchctl" ]; then
    verdict 1 "flag cell record" "the stand-in sysctl, pmset and launchctl are not first on PATH, so no window was run"
else
    fresh
    echo 2.0 >"$home/cell-rows"; echo 2.0 >"$home/load-now"
    echo cell-r1-ar-sampled >"$home/sleep-cell"
    echo cell-r1-ar-pair-greedy >"$home/refuse-cell"
    echo cell-r1-w6-sampled >"$home/busy-cell"
    echo cell-r1-w4-greedy >"$home/fail-cell"
    out="$WORK/g17-sweep"
    mkdir -p "$out"
    echo "r1-w4-greedy 1 0 1 2 0.1 0.1" >"$out/cell-times.txt"
    echo "2 5" >"$out/hold-sleeps.txt"
    echo "1 50.0" >"$out/load-samples.txt"
    echo '{"runs": [{"variant": "w4", "prompt": "short", "decode_ms_per_token": 1.0, "text_sha": "stale", "load1_after": 0.1}], "errors": []}' \
        >"$out/cell-r1-w4-greedy.json"
    SWEEP_ROUNDS=2 SWEEP_MAX_LOAD=8 LOAD_LAG_S=0 flag_sweep "$out" &
    pid=$!
    sweep_ended "$pid" 900 "$out"
    left="$(held_or_left)"
    # What the window wrote, beside what its own log of tries says it did. Expected, in order: a line
    # for each try; the holds they ran in; the refused cell's two tries; each hold's sleeps; the busy
    # cell's two readings and the next cell's, and that it ended after it started; load samples that are
    # a time and a load, the last of them no earlier than the last cell's end, which only the reading
    # taken for the report can be; nothing left of the earlier run; every row under its cell's name;
    # the cells judged void and why; and the lag and ceiling the record says it used.
    cat >"$WORK/g17-wrote.py" <<'EOF'
import json
import sys
from pathlib import Path

out, refused, busy, failed = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
try:
    tried = ["-".join(line.split()[:3]) for line in (out / "cells.txt").read_text().splitlines()]
    times = [line.split() for line in (out / "cell-times.txt").read_text().splitlines()]
    record = json.loads((out / "validity.json").read_text())
    runs = json.loads((out / "port-flags.json").read_text())["runs"]
    after = tried[tried.index(busy) + 1]
    first_hold = sorted(set(tried[:tried.index(refused)]))
    by_name = {line[0]: line for line in times}
    samples = [line.split() for line in (out / "load-samples.txt").read_text().splitlines()]
    began = int(times[0][3])
    judged = {c["cell"]: c for c in record["cells"]}
    void = sorted(name for name, c in judged.items() if c["void"])
    holds = [line[1] for line in times]
    print("a line for each try:", [line[0] for line in times] == tried and all(len(line) == 7 for line in times))
    print("holds:", " ".join(f"{hold}x{holds.count(hold)}" for hold in sorted(set(holds))),
          "in order:", holds == sorted(holds))
    print("the refused cell:", " ".join(f"hold {line[1]} rc={line[2]}" for line in times if line[0] == refused))
    print("sleeps by hold:", (out / "hold-sleeps.txt").read_text().replace("\n", ";"))
    print("the busy cell", busy, "read", by_name[busy][5], "then", by_name[busy][6] + ", and", after,
          by_name[after][5], "then", by_name[after][6])
    print("the busy cell ended after it started:", int(by_name[busy][4]) > int(by_name[busy][3]))
    print("load samples a time and a load:",
          all(len(s) == 2 and began - 60 <= int(s[0]) <= began + 3600 and float(s[1]) in (2.0, 9.5) for s in samples),
          "one or more for each hold and the report:", len(samples) >= 3,
          "the last no earlier than the last cell's end:", int(samples[-1][0]) >= int(times[-1][4]))
    print("of the earlier run:", sum(line[3] == "1" for line in times), "line(s),",
          sum(s[0] == "1" for s in samples), "sample(s),",
          sum(r.get("text_sha") == "stale" for r in runs), "row(s),", "judged" if failed in judged else "not judged")
    print("rows under their cell:", sorted(r.get("cell") for r in runs) == sorted(set(tried) - {failed})
          and all(r["cell"].endswith(f"-{r['variant']}-{r['mode']}") for r in runs), len(runs))
    print("void as expected:", void == sorted(set(first_hold) | {busy, after}), len(void), "of", record["cells_timed"],
          "of", len(set(tried)), "tried")
    print("the first hold's:", sorted({judged[name]["reason"] for name in first_hold}))
    print("the busy cell's and the next:", sorted({judged[name]["reason"] for name in (busy, after)}))
    print("the refused cell void:", judged[refused]["void"], "in hold", judged[refused]["hold"])
    print("lag", record["load1_lag_s"], "ceiling", record["load1_ceiling"], "void_timings", record["void_timings"],
          "sleeps under lock", record["sleeps_under_lock"], "resumes", record["resumes"])
except Exception as error:
    print(f"raised {type(error).__name__}: {error}")
EOF
    wrote="$("$PY" "$WORK/g17-wrote.py" "$out" r1-ar-pair-greedy r1-w6-sampled r1-w4-greedy 2>&1)"
    printf '%s\n' "$wrote" | sed 's/^/       /'
    # The ledger. w6 keeps both greedy cells and one sampled, the one that did not say 99 ms; w6-all
    # keeps one greedy and both sampled. Every row's draft count is still there.
    banner="$(grep -c "TIMINGS PARTLY VOID: 6 of 47 timed cells are left out of the ms columns" "$out/window.log" 2>/dev/null)"
    busy_arm="$(grep -cE "^w6 +10\.00/2/ 0\.00 +10\.00/1/ 0\.00 +draft_n +20$" "$out/window.log" 2>/dev/null)"
    next_arm="$(grep -cE "^w6-all +10\.00/1/ 0\.00 +10\.00/2/ 0\.00 +draft_n +20$" "$out/window.log" 2>/dev/null)"
    printf '       rc=%s, lock or markers left %s; the ledger: banner %s, w6 as expected %s, w6-all as expected %s\n' \
        "$rc" "$left" "$banner" "$busy_arm" "$next_arm"
    want="a line for each try: True
holds: 1x5 2x44 in order: True
the refused cell: hold 1 rc=75 hold 2 rc=0
sleeps by hold: 1 1;2 0;
the busy cell r1-w6-sampled read 2.0 then 9.5, and r1-w6-all-greedy 9.5 then 2.0
the busy cell ended after it started: True
load samples a time and a load: True one or more for each hold and the report: True the last no earlier than the last cell's end: True
of the earlier run: 0 line(s), 0 sample(s), 0 row(s), not judged
rows under their cell: True 47
void as expected: True 6 of 47 of 48 tried
the first hold's: ['the machine slept during hold 1']
the busy cell's and the next: ['load1 reached 9.5 against a ceiling of 8.0 between its start and 0 s after its end']
the refused cell void: False in hold 2
lag 0.0 ceiling 8.0 void_timings True sleeps under lock 1 resumes 1"
    if [ "$wrote" = "$want" ] && [ "$rc" = 0 ] && [ "$left" = 0 ] && [ "$banner" = 1 ] && [ "$busy_arm" = 1 ] && [ "$next_arm" = 1 ]; then
        verdict 0 "flag cell record" "the sweep writes each try's start, end, hold and load, and each hold's sleeps, and its report voids the cells they touch"
    else
        verdict 1 "flag cell record" "rc=$rc left=$left banner=$banner w6=$busy_arm w6-all=$next_arm; wrote [$(printf '%s' "$wrote" | tr '\n' ';')]"
    fi
fi

# ----------------------------------------------------------------- G18 the fused gate, attributed
# The 2026-12-24 01:00 fused window printed `overall 0 of 6 arm-prompt pairs agree` and nothing
# about what it had run. It had compiled a checkout holding nothing the trunk did not into a
# machine-wide target directory whose binary belongs to whichever tree built last; it had left the
# stock control arm out of the window; and its two arms differed only in a fold that moves no bits,
# so both arms measured one configuration twice. A bare count is what a reader met, and a count
# cannot tell "the port's fused kernel disagrees with Python's" from "Python's lane moved bits and
# the port's pairing, which is bit-inert here, did not" — which is how a known lane gap got carried
# around for a day as though it were a trunk numerics regression.
say ""
say "G18 the fused gate names its artifacts, and attributes a fused arm's disagreement"

# (a) The window that runs logs the binary's digest and the tree it came from, and asks the gate
#     for the stock control beside the two fused arms.
fresh
g11_window fused_gate_window.sh "$WORK/g18" 0 1 &
pid=$!
if ended "$pid" 180; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
g18log="$(cat "$WORK/g18"/*.log 2>/dev/null)"
g18_digest="$(printf '%s\n' "$g18log" | grep -c 'provenance: binary .*sha256 [0-9a-f]\{64\}')"
g18_tree_line="$(printf '%s\n' "$g18log" | grep -c 'provenance: tree ')"
g18_arms="$(tr ' ' '\n' <"$home/gate-args" 2>/dev/null | grep -cx -- '--arm')"
g18_stock="$(grep -c -- '--arm stock' "$home/gate-args" 2>/dev/null)"
# The window builds from the tree it lives in now, so a guard that mis-sets WORKTREE would measure
# nothing and say so quietly. This line is what that mistake looked like on 2026-12-24: an
# assignment in this very block overwrote the audit's own `tree`, and the window reported
# `building mtplx-rs (release) from 1`. Ask that it named the stand-in tree.
g18_from_tree="$(printf '%s\n' "$g18log" | grep -c "building mtplx-rs (release) from $tree$")"
printf '       rc=%s, digest line %s, tree line %s, arms asked %s (stock: %s), built from the stand-in tree: %s\n' \
    "$rc" "$g18_digest" "$g18_tree_line" "${g18_arms:-0}" "${g18_stock:-0}" "$g18_from_tree"
if [ "$rc" = 0 ] && [ "$g18_digest" = 1 ] && [ "$g18_tree_line" = 1 ] && [ "${g18_arms:-0}" = 3 ] \
    && [ "${g18_stock:-0}" = 1 ] && [ "$g18_from_tree" = 1 ]; then
    verdict 0 "fused-gate provenance" "the window logs which binary digest and tree it measured, and runs the stock control beside the fused arms"
else
    verdict 1 "fused-gate provenance" "rc=$rc digest=$g18_digest tree=$g18_tree_line arms=${g18_arms:-0} stock=${g18_stock:-0} from_tree=$g18_from_tree: a window that never reached its build leaves nothing to read here, which is the same failure as one that skipped it"
fi

# (b) The same window refuses to serve a binary it did not build. The target directory is emptied,
#     and it must say so before the lock rather than run whatever the previous tree left there.
fresh
rm -f "$home/.cargo-target/release/mtplx-rs"
g11_window fused_gate_window.sh "$WORK/g18b" 0 1 &
pid=$!
if ended "$pid" 180; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
left="$(held_or_left)"
g18_refused="$(cat "$WORK/g18b"/*.log 2>/dev/null | grep -c 'abort: .* is not executable')"
g18_gate_runs="$(grep -c '^gate$' "$home/steps" 2>/dev/null)"
# What it did do, so a failure names itself: whether the window wrote a log at all, whether the
# stand-in binary was really gone when the build ran, and how the window ended. Without this a
# guard that reports rc=1/refused=0 says the window died, and not where.
g18b_files="$(ls "$WORK/g18b" 2>/dev/null | tr '\n' ' ')"
g18b_binary="$(ls -l "$home/.cargo-target/release/mtplx-rs" 2>/dev/null || echo absent)"
g18b_tail="$(cat "$WORK/g18b"/*.log 2>/dev/null | tail -3 | tr '\n' ';')"
printf '#!/bin/bash\necho "stand-in mtplx-rs 0.1.0"\n' >"$home/.cargo-target/release/mtplx-rs"
chmod +x "$home/.cargo-target/release/mtplx-rs"
printf '       rc=%s, refused %s, lock or markers left %s, gate runs %s\n' \
    "$rc" "$g18_refused" "$left" "${g18_gate_runs:-0}"
printf '       files [%s], stand-in binary at the end [%s], log tail [%s]\n' \
    "$g18b_files" "$g18b_binary" "$g18b_tail"
if [ "$rc" != 0 ] && [ "$rc" != hung ] && [ "$g18_refused" = 1 ] && [ "$left" = 0 ] && [ "${g18_gate_runs:-0}" = 0 ]; then
    verdict 0 "fused-gate binary refusal" "an empty target directory ends the window before the lock, with no server started and nothing left held"
else
    verdict 1 "fused-gate binary refusal" "rc=$rc refused=$g18_refused left=$left gate=${g18_gate_runs:-0} files=[$g18b_files] binary=[$g18b_binary] tail=[$g18b_tail]: serving the binary another tree left behind is the defect this guard exists for"
fi

# (c) The classifier must resolve every verdict class rather than answer one way regardless. An
#     emptied or drifted case file has to read as inert, so it must show its own counts as well as
#     exit clean, and every class must have actually come out of the shipped function.
g18_cases="$("$AUDIT_PY" "$HERE/attribution_cases.py" 2>&1)"; rc=$?
g18_missing=""
for class in agree unreproducible python_served_runtime python_lane_only port_lane_only both_moved unexplained_numerics undetermined; do
    printf '%s\n' "$g18_cases" | grep -q "'$class'" || g18_missing="$g18_missing $class"
done
g18_okn="$(printf '%s\n' "$g18_cases" | grep -c '^  \[ok\] ')"
g18_badn="$(printf '%s\n' "$g18_cases" | grep -c '^  \[FAIL\] ')"
printf '       rc=%s, %s cases ok, %s failing, classes never produced:%s\n' \
    "$rc" "$g18_okn" "$g18_badn" "${g18_missing:-none}"
if [ "$rc" = 0 ] && [ "$g18_badn" = 0 ] && [ "$g18_okn" -ge 20 ] && [ -z "$g18_missing" ]; then
    verdict 0 "fused-gate attribution" "the classifier separates agree, a drifting side, Python's own served runtime, each one-sided lane, both-moved, unexplained numerics and the undetermined no-control case"
else
    verdict 1 "fused-gate attribution" "rc=$rc ok=$g18_okn fail=$g18_badn classes never produced:${g18_missing:- none}: a disagreement that cannot be told from a numerics regression is the defect being guarded"
fi

# (d) `quiet_gap_window.sh` builds what it times. Its header promises one binary across three
#     steps, and it used to take WORKTREE from a hardcoded other checkout and RS from the
#     machine-wide target directory, so step 2 timed a 98-commit-old engine while steps 1 and 3
#     served whatever had been built there last.
fresh
HOME="$home" PATH="$bin:$PATH" REPO="$tree" WORKTREE="$tree" PY="$WORK/g11-step" \
    PACK="$WORK/g11-pack" CASES="$WORK/g11-cases.json" PORT="$LANE_PORT" POLL_S=1 POLL=1 \
    MIN_FREE_GIB=0 MAX_LOAD=100000 MTPLX_WINDOW_SERVE_EVICTED=1 OUT_DIR="$WORK/g18d" \
    bash "$HERE/quiet_gap_window.sh" >/dev/null 2>&1 &
pid=$!
if ended "$pid" 180; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
g18dlog="$(cat "$WORK/g18d"/*.log 2>/dev/null)"
# The stamp is matched by shape, not by the current hour: a guard that only passes while the clock
# reads 10:* is a guard that fails tomorrow.
g18d_tree="$(printf '%s\n' "$g18dlog" | grep -Ec "^[0-9][0-9]:[0-9][0-9]:[0-9][0-9] tree $tree at ")"
g18d_rs="$(printf '%s\n' "$g18dlog" | grep -c "binary $tree/rust/target/release/mtplx-rs sha256 ")"
g18d_build="$(grep -c '^build$' "$home/steps" 2>/dev/null)"
printf '       rc=%s, tree line %s, binary served from the tree: %s, cargo builds seen %s\n' \
    "$rc" "$g18d_tree" "${g18d_rs:-0}" "${g18d_build:-0}"
if [ "${g18d_tree:-0}" = 1 ] && [ "${g18d_rs:-0}" = 1 ] && [ "${g18d_build:-0}" -ge 1 ]; then
    verdict 0 "quiet-gap binary build" "the window names its tree and serves the binary it built from that tree, not one left in the machine-wide target dir"
else
    verdict 1 "quiet-gap binary build" "rc=$rc tree=$g18d_tree rs=$g18d_rs builds=${g18d_build:-0}: three steps on two engines is the defect this guard exists for"
fi

# (e) `class_timing_window.sh` names the tree whose engine it times. Its default WORKTREE was a
#     hardcoded other checkout, so the class breakdown printed against trunk's numbers was compiled
#     from a tree 98 commits behind, and the same defect that moved the fused gate's verdict moved
#     this one's absolutes -- which matters because these are the numbers a speed claim is fitted to.
fresh
HOME="$home" PATH="$bin:$PATH" REPO="$tree" WORKTREE="$tree" PY="$WORK/g11-step" \
    PACK="$WORK/g11-pack" OUT_DIR="$WORK/g18e" MIN_FREE_GIB=0 MAX_LOAD=100000 \
    bash "$HERE/class_timing_window.sh" 2,4 128 3 >/dev/null 2>&1 &
pid=$!
if ended "$pid" 180; then wait "$pid"; rc=$?; else kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=hung; fi
g18e="$(cat "$WORK/g18e"/*.log 2>/dev/null)"
g18e_tree="$(printf '%s\n' "$g18e" | grep -Ec "^[0-9][0-9]:[0-9][0-9]:[0-9][0-9] tree $tree at ")"
g18e_dir="$(printf '%s\n' "$g18e" | grep -c "cargo target dir $tree/rust/target")"
printf '       rc=%s, tree line %s, target dir named: %s\n' "$rc" "$g18e_tree" "${g18e_dir:-0}"
if [ "${g18e_tree:-0}" = 1 ] && [ "${g18e_dir:-0}" = 1 ]; then
    verdict 0 "class-timing tree naming" "the class-timing window logs which tree and target directory its timed build came from"
else
    verdict 1 "class-timing tree naming" "rc=$rc tree=$g18e_tree target=$g18e_dir: a class breakdown from an unnamed engine is the defect being guarded"
fi

# ------------------------------------------------------------------------- G19 literal tree defaults
# Fifteen window scripts shipped with `WORKTREE` defaulting to a literal checkout -- six to
# `.qwen/worktrees/perf`, which sits 98 commits behind trunk, and six more to a named trunk path --
# and six of them defaulted `RS` to `~/.cargo-target/release/mtplx-rs`, a machine-wide file holding
# whichever worktree built last, while never building. That is how a per-forward cost model got
# fitted to an engine nobody was asking about, and it is the same defect three windows were already
# fixed for, so the rule is now checked rather than remembered.
say ""
say "G19 no window defaults to a named checkout or the machine-wide binary"

check_tree_defaults() { # <dir> -> prints violations
    local dir="$1" file wt rs
    for file in "$dir"/*.sh; do
        [[ -f "$file" ]] || continue
        # This file carries the bad spellings on purpose: the fixture below has to contain each
        # defect for the checker to be shown able to catch it.
        [[ "$(basename "$file")" == "guard_audit.sh" ]] && continue
        grep -Hn 'WORKTREE="${WORKTREE:-\$REPO/\.qwen/worktrees/' "$file"
        grep -Hn 'RS="${RS:-\$HOME/\.cargo-target/' "$file"
        wt="$(grep -n '^WORKTREE=' "$file" | head -1 | cut -d: -f1)"
        rs="$(grep -n '^RS=' "$file" | head -1 | cut -d: -f1)"
        # A default that expands $WORKTREE above the line defining it yields `/rust/target/...`.
        if [[ -n "$wt" && -n "$rs" ]] && (( rs < wt )) && grep -q '^RS=.*\$WORKTREE' "$file"; then
            printf '%s:%s: RS defaults on $WORKTREE before WORKTREE is set\n' "$file" "$rs"
        fi
    done
}

shipped="$(check_tree_defaults "$HERE")"
badn="$(printf '%s\n' "$shipped" | grep -c . )"

# The checker has to be able to fail: run it over a fixture that carries each defect.
mkdir -p "$WORK/g19-bad"
printf '#!/bin/bash\nWORKTREE="${WORKTREE:-$REPO/.qwen/worktrees/perf}"\n' >"$WORK/g19-bad/a_window.sh"
printf '#!/bin/bash\nRS="${RS:-$HOME/.cargo-target/release/mtplx-rs}"\n' >"$WORK/g19-bad/b_window.sh"
printf '#!/bin/bash\nRS="${RS:-$WORKTREE/rust/target/release/mtplx-rs}"\nWORKTREE="/tmp/x"\n' >"$WORK/g19-bad/c_window.sh"
fixture="$(check_tree_defaults "$WORK/g19-bad")"
caught="$(printf '%s\n' "$fixture" | grep -c . )"
printf '       shipped violations %s, fixture defects caught %s of 3\n' "$badn" "$caught"
if [ "$badn" = 0 ] && [ "$caught" = 3 ]; then
    verdict 0 "window tree defaults" "no shipped window names a checkout or the machine-wide binary, and the checker catches all three shapes when present"
else
    verdict 1 "window tree defaults" "shipped=[$(printf '%s\n' "$shipped" | tr '\n' ';')] fixture caught=$caught/3: a silent foreign tree is the defect being guarded"
fi

say ""
say "=== $PASSN guards proven, $FAILS inert ==="
exit "$FAILS"
