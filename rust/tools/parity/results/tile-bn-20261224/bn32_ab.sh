#!/bin/bash
# Balanced served-shape A/B of the narrow down-projection tile: same binary, env-only arms, order rotated.
#
# What it settles. BN=32 is proven bit-identical (`a_narrower_tile_writes_the_same_bits`), so the only open
# question is whether doubling the column tiles and halving the staged tile actually raises residency enough
# to matter. The double-buffer experiment an hour earlier produced +-5% figures whose SIGN flipped between
# sessions, so this run carries its own admission bar: ship only if the arms do not overlap AND the effect is
# larger than ~10%. Under that, the answer is "unresolved" and the default stays Python's 64.
#
# The arms differ by one environment variable read per process:
#   default -> Python's table, BN=64 everywhere
#   bn32    -> MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=tm=2,tn=2,rg=2,bn=32,db=1,tx=32
# The per-product name is used rather than the shared one so the paired gate/up launch -- the folded case a
# narrow BN is illegal for -- is untouched by the narrow arm.
set -uo pipefail
WT=/Users/pittengermdp/development/MTPLX/.qwen/worktrees/trunk
P="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
REF=/tmp/mtplx-night/triangle10/py-stock-10.json
O=/tmp/mtplx-night/bn32
mkdir -p "$O"; exec >>"$O/speed.log" 2>&1
cd "$WT" || exit 1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
BIN="$O/mtplx-rs"
cp rust/target/release/mtplx-rs "$BIN"
say "=== BN=32 A/B opened, frozen $(shasum -a 256 "$BIN" | cut -c1-16) ==="
PLAN_DOWN="MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=tm=2,tn=2,rg=2,bn=32,db=1,tx=32"
i=0
for cycle in 1 2; do
    for arm in bn32 default default bn32; do
        i=$((i + 1))
        case "$arm" in bn32) E="$PLAN_DOWN";; *) E="";; esac
        say "--- cell $i arm $arm"
        env $E timeout 500 "$BIN" parity --pack "$P" --reference "$REF" \
            --out "$O/c$i-$arm.json" --max-tokens 128 >/dev/null 2>&1
        say "parity cell $i rc=$?"
        timeout 200 "$BIN" compare --reference "$REF" --candidate "$O/c$i-$arm.json" \
            >"$O/c$i-$arm.cmp" 2>&1
        say "compare cell $i rc=$? identical=$(grep -c ', identical' "$O/c$i-$arm.cmp")"
        sleep 12
    done
done
for cycle in 1 2; do
    for arm in default bn32; do
        case "$arm" in bn32) E="$PLAN_DOWN";; *) E="";; esac
        env $E timeout 500 "$BIN" launch-census --pack "$P" --steps 24 \
            --prompt-tokens 2048 --phases --json "$O/ph-$cycle-$arm.json" >/dev/null 2>&1
        say "census cycle $cycle $arm rc=$?"
        sleep 12
    done
done
say "=== closed ==="
/usr/bin/python3 - "$O" <<'PY'
import json, re, statistics as st, sys, glob, os
from pathlib import Path
O = Path(sys.argv[1])
per = {}
for f in sorted(glob.glob(str(O / "c*-*.cmp"))):
    m = re.match(r"c(\d+)-(bn32|default)\.cmp$", os.path.basename(f))
    if not m:
        continue
    vals = [float(g) for g in re.findall(
        r"tok/s \(wall, prefill included\): reference [\d.]+, candidate ([\d.]+)", open(f).read())]
    ident = len(re.findall(r": identical,", open(f).read()))
    if len(vals) == 10:
        per[(int(m.group(1)), m.group(2))] = (st.mean(vals), ident)
print(f"cells read: {len(per)}/8")
for k in sorted(per):
    print(f"  cell {k[0]} {k[1]:8s}: {per[k][0]:6.2f} tok/s  identical {per[k][1]}/10")
a = [v for (i, arm), (v, _) in per.items() if arm == "bn32"]
b = [v for (i, arm), (v, _) in per.items() if arm == "default"]
if a and b:
    d = (st.mean(a) - st.mean(b)) / st.mean(b) * 100
    print(f"BN=32 {st.mean(a):.2f} vs default {st.mean(b):.2f}: {d:+.2f}%")
    print(f"  spread bn32 {max(a)-min(a):.2f}  default {max(b)-min(b):.2f}  "
          f"overlap: {'YES' if min(b) < max(a) and min(a) < max(b) else 'no'}")
ph = {}
for f in sorted(glob.glob(str(O / "ph-*.json"))):
    m = re.match(r"ph-(\d)-(bn32|default)\.json$", os.path.basename(f))
    d = json.load(open(f)); dec = [r for r in d["rows"] if r["token"] > 0]
    if not dec:
        continue
    ph[(int(m.group(1)), m.group(2))] = (st.median([r["steps"] for r in dec]),
                                         {p[0]: p[1] for p in (dec[0].get("phases") or [])})
for k in sorted(ph):
    steps, v = ph[k]
    print(f"  census {k[0]} {k[1]:8s}: steps {steps:.0f}  cache_eval {v.get('engine.cache_eval', 0):.3f}  "
          f"forward {v.get('engine.forward', 0):.3f}")
ce = {arm: [v['engine.cache_eval'] for (_, a2), (s, v) in ph.items() if a2 == arm] for arm in ("bn32", "default")}
if ce["bn32"] and ce["default"]:
    m1, m2 = st.mean(ce["bn32"]), st.mean(ce["default"])
    print(f"cache_eval: bn32 {m1:.3f} vs default {m2:.3f} ({(m1 - m2) / m2 * 100:+.1f}%)  "
          f"overlap: {'YES' if min(ce['default']) < max(ce['bn32']) and min(ce['bn32']) < max(ce['default']) else 'no'}")
print("admission bar: ship only if non-overlapping AND |effect| > 10%; otherwise record as unresolved.")
PY
