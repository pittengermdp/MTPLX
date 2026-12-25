#!/bin/bash
# Does the pair-split lever generalize: BN=32 on the PAIRED gate/up launch, with the fold off?
#
# Chain of evidence that led here, all measured today:
#  - Python's fused decode kernel splits top_k PAIRS across 2 threadgroups (`tk = top_k`, `slots_per_tg =
#    tk // splits`), which is order-preserving -- every output element is still computed in one threadgroup.
#  - The port cannot copy that split directly: its row tile floor is 16*tm*rg = 32 rows and a decode forward
#    has 8 pairs, so pairs always fit in one tile. What the port CAN do is add column tiles by halving BN.
#  - Halving BN is illegal only for a folded paired launch (`BN / 2 >= 32`). Measured just now, the fold moves
#    no bits for the port: fold off is 10 of 10 identical against fold on, top-1 logit gap 0.0000.
#  - BN=32 on the unpaired down launch measured -4.3% served (portlanes-20261224), the only non-null of the
#    day's knobs, which is consistent with the mechanism: it is the only change that raised threadgroup count.
#
# So the arm that matters is fold off AND BN=32 on the gate/up product. The three arms separate the two
# effects, because fold-off has a cost of its own (the standalone FWHT comes back, <=0.18 ms from #87):
#   base     fold on,  BN=64   -- what ships
#   h32off   fold off, BN=64   -- the fold's own cost, alone
#   wide     fold off, BN=32 on gate/up and down -- the column-tiling win, with the fold's cost included
# Order alternates (base, wide, h32off, h32off, wide, base) and every cell keeps its own filename: the two
# earlier harnesses today were bitten by an arm sequence that overwrote cells and always ran one arm last.
set -uo pipefail
WT=/Users/pittengermdp/development/MTPLX/.qwen/worktrees/trunk
P="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
REF=/tmp/mtplx-night/triangle10/py-stock-10.json
O=/tmp/mtplx-night/wide
mkdir -p "$O"; exec >>"$O/run.log" 2>&1
cd "$WT" || exit 1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
BIN="$O/mtplx-rs"
cp rust/target/release/mtplx-rs "$BIN"
say "=== wide-tile A/B opened, frozen $(shasum -a 256 "$BIN" | cut -c1-16) ==="
PLAN_WIDE="tm=2,tn=2,rg=2,bn=32,db=1,tx=32"
arm_env() {
    case "$1" in
        base)   echo "" ;;
        h32off) echo "MTPLX_PREFILL_MOE_FUSED_OUT_H32=0" ;;
        wide)   echo "MTPLX_PREFILL_MOE_FUSED_OUT_H32=0 MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP=$PLAN_WIDE MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=$PLAN_WIDE" ;;
    esac
}
i=0
for cycle in 1 2; do
    for arm in base wide h32off h32off wide base; do
        i=$((i + 1))
        E=$(arm_env "$arm")
        say "--- cell $i arm $arm ($E)"
        env $E timeout 500 "$BIN" parity --pack "$P" --reference "$REF" \
            --out "$O/c$i.json" --max-tokens 128 >/dev/null 2>&1
        say "parity cell $i rc=$?"
        timeout 200 "$BIN" compare --reference "$REF" --candidate "$O/c$i.json" >"$O/c$i.cmp" 2>&1
        say "compare cell $i rc=$? identical=$(grep -cE ': identical,' "$O/c$i.cmp")/10 \
gap=$(grep -oE 'top-1 logit gap [0-9.]+' "$O/c$i.cmp" | awk '{print $4}' | sort -rn | head -1)"
        sleep 10
    done
done
for cycle in 1 2; do
    for arm in base wide h32off; do
        E=$(arm_env "$arm")
        env $E timeout 500 "$BIN" launch-census --pack "$P" --steps 24 \
            --prompt-tokens 2048 --phases --json "$O/ph-$cycle-$arm.json" >/dev/null 2>&1
        say "census $cycle $arm rc=$?"
        sleep 8
    done
done
say "=== closed ==="
/usr/bin/python3 - "$O" <<'PY'
import json, re, statistics as st, glob, os, sys
from pathlib import Path
O = Path(sys.argv[1])
lab = {}
for f in sorted(glob.glob(str(O / "c*.cmp"))):
    i = int(re.match(r"c(\d+)\.cmp$", os.path.basename(f)).group(1))
    txt = open(f).read()
    vals = [float(g) for g in re.findall(r"candidate ([\d.]+)", txt)]
    lab[i] = (st.mean(vals) if len(vals) == 10 else None, len(re.findall(r": identical,", txt)))
order = ["base", "wide", "h32off", "h32off", "wide", "base",
         "base", "wide", "h32off", "h32off", "wide", "base"]
per = {}
for i, arm in enumerate(order, 1):
    if i in lab and lab[i][0]:
        per.setdefault(arm, []).append(lab[i][0])
for arm in ("base", "h32off", "wide"):
    v = per.get(arm, [])
    print(f"  {arm:7s} tok/s mean {st.mean(v):6.2f} (n={len(v)})" if v else f"  {arm:7s} NO CELLS")
b = per.get("base", [])
for arm in ("h32off", "wide"):
    v = per.get(arm, [])
    if v and b:
        d = (st.mean(v) - st.mean(b)) / st.mean(b) * 100
        print(f"  {arm:7s} vs base: {d:+.2f}%  (min arm {min(v):.2f}, max base {max(b):.2f}, "
              f"overlap: {'YES' if min(v) < max(b) and min(b) < max(v) else 'no'})")
print(f"  identity: {[lab[i][1] for i in sorted(lab) if i in lab]}/10 per cell")
ce = {}
for f in sorted(glob.glob(str(O / "ph-*.json"))):
    name = os.path.basename(f)
    m = re.match(r"ph-(\d)-([a-z0-9]+)\.json$", name)
    if not m:
        continue
    arm = m.group(2)
    d = json.load(open(f)); dec = [r for r in d["rows"] if r["token"] > 0]
    if not dec:
        continue
    ph = {p[0]: p[1] for p in (dec[0].get("phases") or [])}
    ce.setdefault(arm, []).append((st.median([r["steps"] for r in dec]),
                                   ph.get("engine.cache_eval", 0), ph.get("engine.forward", 0)))
for arm in ("base", "h32off", "wide"):
    if arm in ce:
        rows = ce[arm]
        print(f"  census {arm:7s} steps {st.mean([r[0] for r in rows]):6.0f}  "
              f"cache_eval {st.mean([r[1] for r in rows]):6.3f} ms  "
              f"forward {st.mean([r[2] for r in rows]):5.3f} ms  (n={len(rows)})")
    else:
        print(f"  census {arm:7s} none")
if "base" in ce and "wide" in ce:
    a = st.mean([r[1] for r in ce["wide"]]); b0 = st.mean([r[1] for r in ce["base"]])
    av = [r[1] for r in ce["wide"]]; bv = [r[1] for r in ce["base"]]
    print(f"  cache_eval wide vs base: {(a - b0) / b0 * 100:+.2f}%  "
          f"overlap: {'YES' if min(av) < max(bv) and min(bv) < max(av) else 'no'}")
print("bar carried from the last two runs: ship only if |effect| > 10% AND arms do not overlap.")
PY
