"""Aggregate a samply profile's stacks inside a wall-clock window: busiest threads, top frames.

Record with `samply record --save-only --unstable-presymbolicate -o prof.json.gz -- <command>`,
then pass the window in epoch seconds (first_touch_probe.py prints each request's):
    python3 samply_window.py prof.json.gz prof.json.syms.json <start> <end>
"""
import bisect
import collections
import gzip
import json
import sys

prof_path, syms_path, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
p = json.load(gzip.open(prof_path))
s = json.load(open(syms_path))
strings = s["string_table"]
tables = {}
for d in s["data"]:
    st = sorted(d.get("symbol_table", []), key=lambda e: e["rva"])
    tables[d["debug_name"]] = ([e["rva"] for e in st], st)
libs = p["libs"]
start_ms = p["meta"]["startTime"]

def sym(thread, frame):
    ft, rt = thread["frameTable"], thread["resourceTable"]
    func = ft["func"][frame]
    res = thread["funcTable"]["resource"][func]
    addr = ft["address"][frame]
    if res is None or res < 0:
        return "?"
    lib = libs[rt["lib"][res]]["name"]
    rvas, st = tables.get(lib, ([], []))
    i = bisect.bisect_right(rvas, addr) - 1
    if i >= 0 and addr < st[i]["rva"] + st[i]["size"]:
        return f"{lib}!{strings[st[i]['symbol']]}"
    return f"{lib}!0x{addr:x}"

report = []
for th in p["threads"]:
    sm = th["samples"]
    t = start_ms
    picked = []
    for k in range(sm["length"]):
        t += sm["timeDeltas"][k]
        if t0 * 1000 <= t <= t1 * 1000 and sm["stack"][k] is not None:
            w = sm["weight"][k] if sm.get("weight") else 1
            cpu = (sm.get("threadCPUDelta") or [0] * sm["length"])[k] or 0
            picked.append((sm["stack"][k], w, cpu))
    if picked:
        report.append((sum(w for _, w, _ in picked), sum(c for _, _, c in picked), th, picked))
report.sort(key=lambda r: -r[0])
for total, cpu, th, picked in report[:4]:
    print(f"== thread {th['name']} tid {th['tid']}: {total} samples, cpu delta {cpu}")
    incl, leaf = collections.Counter(), collections.Counter()
    stt = th["stackTable"]
    for stack, w, _ in picked:
        names, k = [], stack
        while k is not None:
            names.append(sym(th, stt["frame"][k]))
            k = stt["prefix"][k]
        leaf[names[0]] += w
        for n in set(names):
            incl[n] += w
    print(" leaf:", *[f"   {c:5d} {n[:150]}" for n, c in leaf.most_common(8)], sep="\n")
    ours = [(n, c) for n, c in incl.most_common(60) if "mtplx" in n or "mlx" in n][:14]
    print(" inclusive (mtplx/mlx frames):", *[f"   {c:5d} {n[:150]}" for n, c in ours], sep="\n")
