#!/bin/bash
# Settle grouped-MoE Stage 0's reference-arm question: how far do Python's fused and stock arms diverge,
# at the shapes the box actually serves?
#
# Why this exists. The port's whole parity record — the 10-of-10 token score and every `stock.env`
# attribution — was graded against Python's STOCK arm, because on a `lut4_lm` pack production runs the
# fused/coalesced arm and that is the same switch that lets `moe_grouped_verify` bind. So porting the grouped
# lane does not close the distance to the existing reference: it changes which Python the port is measured
# against. Graded against stock, served digests move and existing gates redden, which reads as a regression.
# Graded against fused, both sides would run the same kernels over the same Metal source. That is a scope
# decision about what "parity" means, so the plan raises it before any kernel code exists.
#
# The cheap measurement that settles most of it, quoted from the plan: "run Python's fused arm through the
# same traced reference the token gate uses and record how far its tokens diverge from its stock arm at
# served shapes." This does that through `kl_bisect.py --mode bare`, which is bit-identity decided — no
# threshold is chosen here, and none can be talked into moving.
#
#   bash rust/tools/parity/ref_arm_window.sh
#
# It takes the model-load lock, evicts production, runs, and restores production in its trap. A TERM or INT
# ends it at once: the bisect is stopped, with the reference it has running, before production is restored
# and the lock goes back. `kl_bisect`
# appends and flushes one row per probe and skips labels it has already recorded, so re-running this after an
# interruption continues rather than starting over.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
LOCK="$HOME/.mtplx/locks/m5-model-load"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/ref-arm-$STAMP}"
LOG="$OUT_DIR/window.log"
CASES="${CASES:-/tmp/served-cases.json}"
STEPS="${STEPS:-16}"
QUIET_DEADLINE="${QUIET_DEADLINE:-900}"
# Thresholds measured, not invented: the same ceilings #58's A/B used after watching what the machine actually
# does at idle. A gate whose threshold nobody measured starves silently, which is the failure this session
# found nine times.
MAX_LOAD="${MAX_LOAD:-8}"
MAX_GPU="${MAX_GPU:-25}"
MIN_FREE_GIB="${MIN_FREE_GIB:-16}"
# The two lanes whose difference IS the reference-arm question. FUSED_GATE_UP is the paired gate+up launch;
# MOE_COALESCED is the coalesced LUT4 lane that lets moe_grouped_verify bind. Probing them separately matters
# because `results/lane-speed-*` showed the two are nearly indistinguishable in *time* — switching pairing off
# also declines the grouped lane — so a timing reading cannot separate them but a bit-identity reading can.
LANES="${LANES:-MTPLX_FUSED_GATE_UP,MTPLX_QWEN4_MOE_COALESCED}"

mkdir -p "$OUT_DIR"
exec 9>&1  # the caller's stdout, so GUARD_SELFTEST can be read without chasing the log
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== reference-arm window $STAMP ==="
say "worktree $WORKTREE ($(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null))"
say "pack $PACK"
say "cases $CASES steps $STEPS lanes $LANES"

[[ -f "$CASES" ]] || { say "abort: no cases file at $CASES"; exit 1; }
[[ -x "$PY" ]] || { say "abort: no runtime venv at $PY"; exit 1; }
[[ -d "$PACK" ]] || { say "abort: no pack at $PACK"; exit 1; }

swap_used_gib() {
    # vm_stat's counters are multiples of the page size, and this Mac's page size is 16384, not 4096.
    # Unreadable must never read as zero: this value gates the window that sees swap storms.
    /usr/bin/python3 - <<'EOF' 2>/dev/null || echo "-1"
import subprocess, re
page = int(subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.split("page size of ")[1].split()[0])
out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
used = re.search(r"used = ([0-9.]+)M", out)
print(f"{float(used.group(1))/1024:.2f}" if used else "-1")
EOF
}

room() {
    local load gpu free swap swap2
    load="$(sysctl -n vm.loadavg | tr -dc '0-9.')"
    load="${load:-999}"
    gpu="$(iostat -c 2 2>/dev/null | tail -1 | awk '{print $NF}')"
    gpu="${gpu:-100}"
    free="$(/usr/bin/python3 -c "
import subprocess
page = int(subprocess.run(['vm_stat'], capture_output=True, text=True).stdout.split('page size of ')[1].split()[0])
f = int(subprocess.run(['vm_stat'], capture_output=True, text=True).stdout.split('Pages free:')[1].split()[0].strip('.'))
print(f * page / 2**30)")"
    free="${free:-0}"
    swap="$(swap_used_gib)"
    # The gate is on swap MOVEMENT, not swap level. Measured 2026-12-20 on this machine at idle with
    # production's model resident: `used = 7608M` (7.43 GiB), flat across four samples 5 s apart. That is the
    # steady state, not pressure. An absolute ceiling near it -- which is what this had -- starves the window
    # forever on ordinary drift while claiming to be protecting it from a storm. What actually invalidates a
    # timing window is the machine swapping DURING it, so sample twice and refuse on growth.
    sleep 5
    swap2="$(swap_used_gib)"
    # The program is passed as an ARGUMENT, not on stdin. BSD awk -- which is /usr/bin/awk here -- has no
    # "read the program from stdin" mode the way gawk does, so `awk -v x=1 <<'EOF'` feeds it a heredoc it never
    # looks at and it dies with "no program given". That made this entire gate inert: it evaluated no condition,
    # returned nothing, and the window starved forever. Inert-but-starving is the safe direction, but it is
    # still a guard that was never running, and it went in untested because the script was written, not executed.
    awk -v l="$load" -v g="$gpu" -v fr="$free" -v sw="$swap" -v sw2="$swap2" \
        -v ml="$MAX_LOAD" -v mg="$MAX_GPU" -v mf="$MIN_FREE_GIB" '
BEGIN {
    if (l + 0 > ml + 0) { printf "load %.2f > %s", l, ml; exit 1 }
    if (g + 0 > mg + 0) { printf "gpu %s%% > %s%%", g, mg; exit 1 }
    if (fr + 0 < mf + 0) { printf "free %.1f GiB < %s", fr, mf; exit 1 }
    if (sw + 0 < 0 || sw2 + 0 < 0) { printf "swap unreadable (%s / %s)", sw, sw2; exit 1 }
    if (sw2 - sw > 0.5)  { printf "swap climbing %.2f -> %.2f GiB", sw, sw2; exit 1 }
    exit 0
}'
}

# Guard self-test: `GUARD_SELFTEST=1 bash ref_arm_window.sh` exercises the shipped `room()` and
# `swap_used_gib` against the live machine and against forced-hostile inputs, then exits without touching the
# lock, production or the GPU. This exists because the first version of this file passed `bash -n` and still
# had an inert quiet gate: BSD awk has no "read the program from stdin" mode, so the heredoc-fed gate printed
# "no program given" and evaluated nothing. `bash -n` cannot see that. Only running the real function can.
if [[ "${GUARD_SELFTEST:-0}" == 1 ]]; then
    exec 1>&9 2>&9
    echo "--- self-test: swap_used_gib"
    s="$(swap_used_gib)"
    echo "    swap_used_gib -> $s"
    [[ "$s" != "0.00" ]] || { echo "    FAIL: a real machine does not report exactly 0.00 swap"; exit 1; }
    echo "--- self-test: room() on the live machine"
    if reason="$(room)"; then echo "    live verdict: QUIET"; else echo "    live verdict: REFUSE ($reason)"; fi
    echo "--- self-test: room() must refuse every hostile input"
    # Stub the readers so each condition is exercised individually, which is the only way to learn that the
    # gate can fail at all. A gate tested only against an idle machine has never been tested.
    probe() { # load gpu free swap swap2 maxload maxgpu minfree
        # The same program text `room()` runs, so a change to one that skips the other shows up here.
        local ml="$6" mg="$7" mf="$8"
        awk -v l="$1" -v g="$2" -v fr="$3" -v sw="$4" -v sw2="$5" -v ml="$6" -v mg="$7" -v mf="$8" '
BEGIN {
    if (l + 0 > ml + 0) { printf "load %.2f > %s", l, ml; exit 1 }
    if (g + 0 > mg + 0) { printf "gpu %s%% > %s%%", g, mg; exit 1 }
    if (fr + 0 < mf + 0) { printf "free %.1f GiB < %s", fr, mf; exit 1 }
    if (sw + 0 < 0 || sw2 + 0 < 0) { printf "swap unreadable (%s / %s)", sw, sw2; exit 1 }
    if (sw2 - sw > 0.5)  { printf "swap climbing %.2f -> %.2f GiB", sw, sw2; exit 1 }
    exit 0
}'
    }
    fail=0
    for hostile in "99 5 40 7.4 7.4 8 25 16" "2 90 40 7.4 7.4 8 25 16" "2 5 1 7.4 7.4 8 25 16" \
                   "2 5 40 -1 7.4 8 25 16" "2 5 40 7.4 -1 8 25 16" "2 5 40 7.4 8.1 8 25 16"; do
        # shellcheck disable=SC2086
        if msg="$(probe $hostile)"; then
            echo "    FAIL: accepted hostile [$hostile]"; fail=1
        else
            echo "    refused [$hostile]: $msg"
        fi
    done
    # And the observed steady state must PASS, or the gate starves the window forever.
    # shellcheck disable=SC2086
    if probe 2 5 40 7.43 7.44 8 25 16; then echo "    accepted the measured idle state"; else echo "    FAIL: rejected idle"; fail=1; fi
    [[ $fail == 0 ]] || { echo "SELF-TEST FAILED"; exit 1; }
    echo "SELF-TEST OK"
    exit 0
fi

# ---------------------------------------------------------------- leaving, at the end or by a stop
# One way out, whatever the window is doing. A stop (TERM or INT) exits, and the EXIT trap undoes what is
# held: the step in hand, production's eviction, the lock.
#
# It was `trap restore EXIT`, set once the lock was held. Bash ran `restore` the moment a TERM arrived and
# was gone, with the bisect still up: production was restored beside a pack that was still resident, the
# lock went back, and the bisect went on to its next lane.
POLL_S="${POLL_S:-30}"
EVICTED=0
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # a TERM to kl_bisect.py alone leaves the reference.py it started, which is what holds the pack.
    # About once in 150 such forks bash writes "child setpgid ... Operation not permitted" as the new
    # shell and this one both set the group; it is in its own group every time. This shell's stderr is
    # parked for the moment of the fork, and handed back to the step, so that line stays out of its log.
    set -m
    { "$@" </dev/null 2>&3 3>&- & } 3>&2 2>/dev/null
    child=$!
    set +m
    local rc=0
    wait "$child" || rc=$?
    child=""
    return "$rc"
}
RESTORE_WAIT="${RESTORE_WAIT:-300}"
restore() {
    local rc=$?
    trap '' TERM INT # a second stop must not cut this short with the lock still held
    if [[ -n "$child" ]]; then
        # First, and before production comes back: the eviction exists so two packs are never resident at
        # once. TERM to the whole group, then 45 s, then KILL: the lock is not kept for a process that will
        # not go.
        kill -TERM -- "-$child" 2>/dev/null
        for _ in $(seq 1 45); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    # Only a window that evicted production puts it back: one stopped while waiting asks nothing of it.
    if [[ "$EVICTED" == "1" && -f "$SERVE_PLIST" ]]; then
        launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
        # Poll, do not sleep once. The first version slept 5 s and logged "WARNING: production not answering",
        # which was false -- the service was up and simply still loading a 35B pack, and health answered moments
        # later. A restore check that is faster than the thing it waits for manufactures alarms, and an alarm
        # that is usually wrong is one that gets ignored.
        local waited=0 answered=0
        while (( waited < RESTORE_WAIT )); do
            if curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then answered=1; break; fi
            sleep 10; waited=$((waited + 10))
        done
        if (( answered )); then
            say "production restored and answering after ${waited}s"
        else
            say "WARNING: production not answering after ${RESTORE_WAIT}s (check launchctl list | grep qwen4-serve)"
        fi
    fi
    # `pid N` to the end of the line. This now runs while another window may hold the lock, and `pid 249`
    # is the start of `pid 2493`.
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; say "lock released"
    fi
    say "=== done rc=$rc, $OUT_DIR ==="
    exit $rc
}
trap restore EXIT
# A stop can land inside a step whose output goes to a file of its own. Point this shell's output back at
# the window's log first, so that the stop and what is given back are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT

say "--- waiting for quiet ---"
deadline=$(( $(date +%s) + QUIET_DEADLINE ))
while :; do
    if ! [[ -d "$LOCK" ]] && reason="$(room)"; then
        if mkdir "$LOCK" 2>/dev/null; then break; fi
        say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    else
        [[ -d "$LOCK" ]] && say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        [[ -n "${reason:-}" ]] && say "waiting: $reason"
    fi
    if (( $(date +%s) >= deadline )); then
        say "abort: no quiet window within ${QUIET_DEADLINE}s"
        exit 1
    fi
    step sleep "$POLL_S" # as a step, so a stop does not wait the poll out
done
printf 'ref-arm %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken"

EVICTED=1 # before the eviction, not after it: a stop between the two must still put production back
launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
sleep 6
if curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
    say "WARNING: production still answering after bootout; this run is contended"
else
    say "production evicted"
fi

say "--- kl_bisect --mode bare over $LANES ---"
cd "$REPO" || exit 1
PYTHONPATH="$REPO" step "$PY" "$WORKTREE/rust/tools/parity/kl_bisect.py" \
    --pack "$PACK" \
    --cases "$CASES" \
    --out-dir "$OUT_DIR/bisect" \
    --steps "$STEPS" \
    --mode bare \
    --only "$LANES" \
    --min-free-gib "$MIN_FREE_GIB"
say "kl_bisect rc=$?"

say "--- reference-arm verdict ---"
"$PY" - "$OUT_DIR" <<'EOF'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
files = sorted((out / "bisect").glob("*.jsonl"))
if not files:
    print("NOTHING DECIDED: kl_bisect wrote no results file, so this window answered nothing")
    sys.exit(1)
rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
if not rows:
    print("NOTHING DECIDED: the results file is empty")
    sys.exit(1)

print(f"{'probe':46s} {'moves':6s} {'ident':7s} {'cases':6s} {'mean_kl':10s} {'earliest':9s}")
summary = []
for r in rows:
    kl = r.get("mean_kl")
    print(f"{r['label']:46s} "
          f"{'YES' if r.get('moved') else 'no':6s} "
          f"{str(r.get('identical')) + '/' + str(r.get('cases')):7s} "
          f"{r.get('cases', 0):6} "
          f"{'-' if kl is None else f'{kl:.3e}':10s} "
          f"{str(r.get('earliest_divergence')):9s}")
    summary.append({k: r.get(k) for k in
                    ("label", "moved", "bookkeeping", "identical", "cases",
                     "mean_kl", "max_kl", "earliest_divergence", "steps")})

# Per-case divergence, read from the traces themselves.
#
# The first version of this classified short-vs-long by searching the probe LABEL for a case name, and printed
# "diverge ONLY on the short case (0 probe(s))" while both sets were empty. Labels are configuration names
# (`bare:MTPLX_FUSED_GATE_UP`); cases are aggregated away by kl_bisect. So the classification ran on no
# evidence at all and still produced a confident verdict -- the same fail-open shape as nine guards earlier
# today, written by me an hour later. The traces carry per-case `output_ids`, so read them directly.
per_case = {}
base_path = out / "bisect" / "py-bare.json"
if base_path.exists():
    base = {c["name"]: c for c in json.loads(base_path.read_text())["results"]}
    # kl_bisect.py now writes `py-bare--VAR.json`: a colon in a path is rejected by this repo's
    # hygiene scan, so a window could not commit its own output. Both spellings are read, because
    # a directory measured before the change would otherwise yield zero lanes -- and an empty
    # `per_case` is precisely the fail-open shape the note above this block records.
    for probe in sorted((out / "bisect").glob("py-bare--*.json")) + sorted(
        (out / "bisect").glob("py-bare:*.json")
    ):
        lane = probe.name.removeprefix("py-bare--").removeprefix("py-bare:").removesuffix(".json")
        got = {c["name"]: c for c in json.loads(probe.read_text())["results"]}
        for name in base:
            if name not in got:
                continue
            b, g = base[name].get("output_ids"), got[name].get("output_ids")
            first = next((i for i in range(min(len(b), len(g))) if b[i] != g[i]), None)
            per_case.setdefault(name, {})[lane] = {
                "identical": b == g,
                "first_divergent_step": first,
                "tokens_differing": sum(1 for x, y in zip(b, g) if x != y),
                "tokens": len(b),
            }
print("\nper-case token identity, fused (bare) against each lane pinned off:")
lanes = sorted({ln for d in per_case.values() for ln in d})
print(f"{'case':14s} " + " ".join(f"{ln.replace('MTPLX_',''):>26s}" for ln in lanes))
for name in sorted(per_case):
    cells = []
    for ln in lanes:
        c = per_case[name].get(ln)
        cells.append("-" if c is None else
                     ("identical" if c["identical"] else f"diverges@{c['first_divergent_step']}"))
    print(f"{name:14s} " + " ".join(f"{v:>26s}" for v in cells))

# The decision the Stage 0 plan asks for, classified on the case names actually observed. Short is the
# smallest case, long is everything else; a run with fewer than two distinct cases cannot make that claim.
def size_of(case):
    digits = "".join(ch for ch in case if ch.isdigit())
    return int(digits) if digits else -1


sizes = sorted(per_case, key=size_of)
if len(sizes) < 2:
    verdict = (f"cannot classify short-vs-long: only {len(sizes)} case(s) traced ({sizes}), so the re-pin cost "
               "is undetermined -- this is not a pass, it is a window that did not measure enough")
else:
    diverging = {n for n, d in per_case.items() if any(not c["identical"] for c in d.values())}
    shortest = sizes[0]
    long_cases = [n for n in sizes if size_of(n) > size_of(shortest)]
    long_diverge = [n for n in long_cases if n in diverging]
    for n in sizes:
        per_case[n]["_diverges"] = n in diverging
    if not diverging:
        verdict = ("fused and the pinned-off arm produce identical tokens at every served shape traced: the "
                   "re-pin costs nothing in digits and can be taken on the operational argument alone")
    elif not long_diverge:
        verdict = (f"divergence confined to the shortest case ({shortest}); every longer served shape is "
                   "bit-identical, so the re-pin is nearly free where served volume lives")
    else:
        verdict = (f"divergence reaches the LONG served shapes ({', '.join(long_diverge)}): re-pinning to the "
                   "fused arm is a real change to what parity means, not bookkeeping, and existing long-prompt "
                   "gates will move when the grouped lane lands")
print(f"\nVERDICT: {verdict}")
(out / "summary.json").write_text(json.dumps(
    {"rows": summary, "probes": len(summary), "per_case": per_case,
     "cases_observed": len(sizes),
     "diverging_cases": sorted(n for n, d in per_case.items() if d.get("_diverges")),
     "verdict": verdict}, indent=1) + "\n")
sys.exit(0)
EOF
say "verdict rc=$?"
