"""Attribute a port-vs-Python logit gap to the individual ``MTPLX_*`` kernel lanes.

``stock.env`` turns off the Python runtime's fast lanes so that it runs the plain MLX
graph the Rust port mirrors. Sourcing all of it collapses the trace KL against the port
to ~1e-7; sourcing none of it leaves it at ~3e-2. This tool finds *which* of those
variables carry the difference, one process per configuration.

One process per configuration is not caution, it is the measurement: several lanes are
consulted while the weights are sanitised (``_fuse_gate_up_sanitize`` swaps the modules
themselves), so a flip made after ``mtplx.runtime.load`` returns is silently ignored. A
single-process sweep would report exactly those lanes inert.

Two probes per variable, because they answer different questions:

* ``--mode bare``: bare Python with one lane pinned off, against bare Python. Does
  switching that lane off move Python's numbers at all?
* ``--mode stock-minus``: the stock arm with one pin lifted, against the stock arm. Is
  that pin *needed* for the stock arm's agreement with the port?

Both read the KL against the *base arm of the same mode*, and both are decided by
bit-identity: a lane that changes nothing returns a trace whose KL is exactly 0.0, so no
threshold is chosen and no tolerance is involved.

The KL is a lower bound over the shared top five, scored only through the first
divergent step, and it shrinks with depth: on a 4-layer slice of Qwen4-35B-A3B the whole
44-lane difference measures 2.09e-07 where the full pack measures 3.438e-02. A shallow
pack therefore *detects* a lane and does not *rank* one. Detect on a slice, rank on the
full pack.

    PYTHONPATH=$PWD "<runtime venv python>" rust/tools/parity/kl_bisect.py \
        --pack ~/.mtplx/slices/qwen4-speed-4L --cases cases4.json \
        --out-dir /tmp/sl/bisect --steps 24

Resumable: a configuration already recorded in ``results.jsonl`` is skipped, and so is a
trace file that exists, so an interrupted run -- or a laptop that slept mid-sweep --
continues where it stopped. It starts no server and takes no window lock, but it does
load a model, so keep ``--min-free-gib`` above what else is resident.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))

from compare_kl import compare_case  # noqa: E402


def stock_vars(path: Path) -> dict[str, str]:
    """The ``NAME=value`` assignments ``stock.env`` pins, in file order."""
    pinned: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            pinned[name.strip()] = value.strip()
    return pinned


def python_reads(names: list[str], package: Path) -> dict[str, bool]:
    """Which of ``names`` appear anywhere in the Python package's sources.

    A name Python never mentions is inert by construction and belongs in the report as
    such rather than as a zero-KL probe. Five of ``stock.env``'s are port-only; the port
    does not read ``stock.env``, which is how they came to be in it.
    """
    wanted = set(names)
    hit: set[str] = set()
    for source in package.rglob("*.py"):
        try:
            body = source.read_text(errors="ignore")
        except OSError:
            continue
        for name in wanted - hit:
            if name in body:
                hit.add(name)
    return {name: name in hit for name in names}


def free_gib() -> float:
    """Host free memory in GiB. ``vm_stat``'s counters are page multiples and this
    Mac's page size is 16384, so take it from the header instead of assuming 4096."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = 4096
    pages: dict[str, int] = {}
    for line in out.splitlines():
        head, _, tail = line.partition(":")
        if not tail.strip():
            continue
        digits = re.search(r"\d+", tail)
        if digits:
            pages[head.strip()] = int(digits.group())
        if "page size of" in line:
            found = re.search(r"(\d+)", line)
            if found:
                page = int(found.group())
    usable = sum(pages.get(key, 0) for key in ("Pages free", "Pages speculative", "Pages inactive"))
    return usable * page / 2**30


def wait_for_memory(floor: float, ceiling_s: int = 3600) -> None:
    started = time.perf_counter()
    while True:
        have = free_gib()
        if have >= floor:
            return
        if time.perf_counter() - started > ceiling_s:
            raise RuntimeError(
                f"free memory stuck at {have:.1f} GiB below the {floor:.1f} GiB floor"
            )
        print(f"    waiting: free {have:.1f} GiB < {floor:.1f} GiB", flush=True)
        time.sleep(30)


def config_env(pins: dict[str, str], lifted: tuple[str, ...] = ()) -> dict[str, str]:
    """One configuration's environment: the shell's minus every ``MTPLX_*`` it happens
    to carry, plus the pins, minus any lifted.

    Starting from a scrubbed shell is what makes "bare" mean bare. Python's lanes are on
    unless explicitly falsy, so lifting a pin is the way to switch one back on --
    writing ``=1`` would work too but would not be what production does.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith("MTPLX_")}
    env.update(pins)
    for name in lifted:
        env.pop(name, None)
    return env


def run_reference(
    *,
    pack: Path,
    cases: Path,
    out: Path,
    steps: int,
    env: dict[str, str],
    python: str,
    extra: list[str],
) -> None:
    cmd = [
        python,
        str(HERE / "reference.py"),
        "--pack",
        str(pack),
        "--cases",
        str(cases),
        "--max-tokens",
        str(steps),
        "--trace",
        "--out",
        str(out),
        *extra,
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        raise RuntimeError(f"reference.py failed rc={proc.returncode}: {' / '.join(tail)}")
    print(f"    traced in {time.perf_counter() - started:.1f}s", flush=True)


def load_results(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                done[row["label"]] = row
    return done


NUMBER_FIELDS = ("name", "output_ids", "trace", "forwards")


def fingerprints(path: Path) -> tuple[str, str]:
    """Two digests of a trace file: the model's numbers, and everything else it records.

    They are kept apart because a pin can change the bookkeeping without changing the
    model. ``MTPLX_SUSTAINED_PREFILL`` is the case that forced the split: it makes the
    prefill forwards skip logits nothing reads, so ``prefill_logit_forwards`` goes 1 to 0
    while every traced row stays bit-identical, mean KL exactly 0.0 over 96 steps. A single
    digest would report that pin as a numerics change, which is the error this whole
    exercise exists to avoid making.

    Only the first decides ``moved``. Detection by exact equality needs no threshold and no
    ``logsumexp``, so it also works on the ``forwards`` layout a ``--block-width`` run
    writes, where ``compare_kl`` cannot run at all. Timing fields are excluded because two
    identical runs never agree on them.
    """
    import hashlib

    data = json.loads(path.read_text())
    numbers: list[Any] = []
    record: list[Any] = []
    for case in sorted(data.get("results", []), key=lambda c: c["name"]):
        numbers.append({key: case.get(key) for key in NUMBER_FIELDS})
        record.append(
            {
                key: value
                for key, value in case.items()
                if key not in NUMBER_FIELDS
                and not any(bad in key.lower() for bad in ("second", "elapsed", "duration"))
            }
        )
    digests = []
    for blob in (numbers, record):
        text = json.dumps(blob, sort_keys=True, separators=(",", ":"))
        digests.append(hashlib.sha256(text.encode()).hexdigest()[:16])
    return digests[0], digests[1]


def fingerprint(path: Path) -> str:
    """The numbers digest alone, for callers that only need the detection key."""
    return fingerprints(path)[0]


def measure(base_trace: Path, probe_trace: Path) -> dict[str, Any]:
    """Compare one probe's traces against the base's, with ``compare_kl``'s semantics.

    ``mean_kl`` is ``None`` when the two runs share no comparable step, which is not the
    same answer as ``0.0``. Reporting an empty comparison as a zero divergence is how a
    gate passes on degenerate data.
    """
    base = {c["name"]: c for c in json.loads(base_trace.read_text())["results"]}
    probe = {c["name"]: c for c in json.loads(probe_trace.read_text())["results"]}
    names = [name for name in base if name in probe]
    if not any(base[name].get("trace") for name in names):
        # A speculative layout: forwards rather than traced steps, no logsumexp.
        return {
            "cases": len(names),
            "identical": sum(
                base[name].get("output_ids") == probe[name].get("output_ids") for name in names
            ),
            "steps": 0,
            "mean_kl": None,
            "max_kl": None,
            "earliest_divergence": None,
            "per_case": [],
        }
    rows = [compare_case(base[name], probe[name]) for name in names]
    all_kls = [k for row in rows for k in row.get("_kls") or []]
    divergences = [row["first_divergence"] for row in rows if not row["identical"]]
    for row in rows:
        row.pop("_kls", None)
        row.pop("_top1", None)
    return {
        "cases": len(rows),
        "identical": sum(row["identical"] for row in rows),
        "steps": sum(row["steps"] for row in rows),
        "mean_kl": sum(all_kls) / len(all_kls) if all_kls else None,
        "max_kl": max(all_kls) if all_kls else None,
        "earliest_divergence": min(divergences) if divergences else None,
        "per_case": rows,
    }


def expand_group(spec: str, pinned: dict[str, str]) -> tuple[str, list[str]]:
    """Parse ``LABEL:v1,v2`` into a label and a variable list.

    ``*`` stands for every name ``stock.env`` pins and ``!NAME`` removes one again, so
    "all the pins except the three that already showed up" is one configuration rather
    than forty-six. Group order matters: ``*,!A`` is the set difference.
    """
    label, _, body = spec.partition(":")
    if not label or label == body:
        raise SystemExit(f"--group wants LABEL:v1,v2, got {spec!r}")
    members: list[str] = []
    for token in body.split(","):
        token = token.strip()
        if not token:
            continue
        if token == "*":
            members.extend(pinned)
        elif token.startswith("!"):
            drop = token[1:].strip()
            if drop not in pinned:
                raise SystemExit(f"--group {spec}: {drop} is not pinned by stock.env")
            members = [m for m in members if m != drop]
        elif token in pinned:
            members.append(token)
        else:
            raise SystemExit(f"--group {spec}: {token} is not pinned by stock.env")
    if not members:
        raise SystemExit(f"--group {spec}: empty after expansion")
    return label, members


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--stock-env", type=Path, default=HERE / "stock.env")
    parser.add_argument(
        "--python",
        default=os.environ.get("MTPLX_PARITY_PYTHON") or sys.executable,
        help="the interpreter carrying the MTPLX fork and MLX 0.32.2",
    )
    parser.add_argument("--only", help="comma-separated subset of variables")
    parser.add_argument("--exclude", help="comma-separated names to skip")
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help="probe a set of pins at once instead of one per run: LABEL:v1,v2, with * for "
        "every name stock.env pins and !NAME to drop one. Repeatable. Singles come from "
        "--only/--exclude as usual; pass --no-singles to run only the groups.",
    )
    parser.add_argument("--no-singles", action="store_true", help="run only --group probes")
    parser.add_argument("--mode", choices=("bare", "stock-minus"), default="bare")
    parser.add_argument(
        "--against",
        type=Path,
        help="a second trace file (the port's own `mtplx-rs parity --trace` output) to rank "
        "each probe against. The base-arm comparison detects whether a lane moves numbers at "
        "all; this one says how much of the port gap a pin closes, which is the ranking.",
    )
    parser.add_argument("--min-free-gib", type=float, default=12.0)
    parser.add_argument(
        "--extra", action="append", default=[], help="extra reference.py flag, repeatable"
    )
    args = parser.parse_args()

    # A missing reference is not a measurement result. `measure()` opened this path only after the base arm
    # and every probe had loaded the pack, so a window could spend the best part of an hour discovering a
    # file its own script never made -- which is what ended `block-census-20261224-132006` one probe in,
    # with production already evicted for it. Check it at the boundary, before anything loads.
    if args.against is not None and not (
        args.against.is_file() and args.against.stat().st_size
    ):
        raise SystemExit(
            f"--against {args.against} is not a non-empty file. Make it with "
            f"`mtplx-rs parity --pack <pack> --reference <trace> --trace --out {args.against}`, at the "
            "same --block-width as the --extra passed to this tool, or drop --against to run the "
            "base-arm census alone."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pinned = stock_vars(args.stock_env)
    candidates = list(pinned)
    if args.only:
        keep = {s.strip() for s in args.only.split(",") if s.strip()}
        candidates = [n for n in candidates if n in keep]
    if args.exclude:
        skip = {s.strip() for s in args.exclude.split(",") if s.strip()}
        candidates = [n for n in candidates if n not in skip]

    from_stock = args.mode == "stock-minus"
    # A probe is (label suffix, pins to write, pins to lift). In the stock arm a lane
    # comes back on by lifting its pin, because that is what an unset variable means to
    # Python's defaults; in the bare arm it goes off by writing 0.
    probes: list[tuple[str, dict[str, str], tuple[str, ...]]] = []
    if not args.no_singles:
        for name in candidates:
            probes.append((name, {}, (name,)) if from_stock else (name, {name: "0"}, ()))
    for spec in args.group:
        label, members = expand_group(spec, pinned)
        probes.append((f"group-{label}", {m: "0" for m in members}, ()))
    unread = python_reads(candidates, REPO / "mtplx")
    print(
        f"pack {args.pack}\n{len(candidates)} variables in {args.stock_env.name}; Python reads "
        f"{sum(unread.values())} of them; mode {args.mode}; {len(probes)} probes",
        flush=True,
    )

    results_path = args.out_dir / "results.jsonl"
    done = load_results(results_path)
    base_label = "stock" if from_stock else "bare"
    base_trace = args.out_dir / f"py-{base_label}.json"
    if not base_trace.exists():
        print(f"[base] {base_label}", flush=True)
        wait_for_memory(args.min_free_gib)
        run_reference(
            pack=args.pack,
            cases=args.cases,
            out=base_trace,
            steps=args.steps,
            env=config_env(pinned if from_stock else {}),
            python=args.python,
            extra=args.extra,
        )
    else:
        print(f"[base] {base_label} reused {base_trace.name}", flush=True)

    base_numbers, base_record = fingerprints(base_trace)
    base_fp = base_numbers
    print(f"[base] {base_label} numbers {base_numbers} record {base_record}", flush=True)

    def needs_run(label: str) -> bool:
        """Skip only what is fully recorded. A row measured before `--against` was
        supplied still has its trace file on disk, so re-measuring it costs a
        comparison and not a model load."""
        row = done.get(label)
        if row is None:
            return True
        if row.get("base_fingerprint") != base_fp:
            return True
        return bool(args.against) and row.get("against") != str(args.against)

    keyed = [
        (f"{args.mode}:{suffix}", suffix, set_vars, lifted)
        for suffix, set_vars, lifted in probes
    ]
    pending = [probe for probe in keyed if needs_run(probe[0])]
    print(f"{len(keyed) - len(pending)} already recorded, {len(pending)} to run", flush=True)
    handle = results_path.open("a")
    try:
        for index, (label, suffix, set_vars, lifted) in enumerate(pending, 1):
            # The label keeps its colon (`bare:MTPLX_X`) because results.jsonl and every reader
            # key on that spelling, but a filename may not carry it: scripts/hygiene_scan.sh
            # refuses any tracked path containing a colon, so a finished window left its own
            # evidence uncommittable. The separator is doubled here instead.
            trace = args.out_dir / f"py-{label.replace(':', '--')}.json"
            print(f"[{index}/{len(pending)}] {label}", flush=True)
            if not trace.exists():
                wait_for_memory(args.min_free_gib)
                env = config_env(dict(pinned) if from_stock else {}, lifted)
                for var, value in set_vars.items():
                    env[var] = value
                run_reference(
                    pack=args.pack,
                    cases=args.cases,
                    out=trace,
                    steps=args.steps,
                    env=env,
                    python=args.python,
                    extra=args.extra,
                )
            if not trace.exists():
                continue
            numbers, record = fingerprints(trace)
            row: dict[str, Any] = {
                "label": label,
                "variable": suffix,
                "pins": set_vars,
                "lifted": list(lifted),
                "python_reads": all(
                    unread.get(var, False) for var in {**set_vars, **dict.fromkeys(lifted)}
                ),
                "base_fingerprint": base_fp,
                "fingerprint": numbers,
                # The authoritative detection: exact equality of the model's numbers, with
                # no threshold and no dependence on the KL's step window. `bookkeeping`
                # separates a pin that changes what the run records from one that changes
                # what the model computes -- see fingerprints().
                "moved": numbers != base_numbers,
                "bookkeeping": record != base_record,
            }
            row.update(measure(base_trace, trace))
            if args.against:
                ranked = measure(args.against, trace)
                row["against"] = str(args.against)
                row["ref_mean_kl"] = ranked["mean_kl"]
                row["ref_max_kl"] = ranked["max_kl"]
                row["ref_identical"] = ranked["identical"]
                row["ref_cases"] = ranked["cases"]
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            verdict = "MOVES" if row["moved"] else "inert"
            kl = "-" if row["mean_kl"] is None else f"{row['mean_kl']:.3e}"
            # A speculative trace carries no logsumexp, so the ranking KL is None there
            # exactly as the base KL is. Formatting it aborted the first full block-arm
            # census on its first probe on 2026-12-19; the row had already been written,
            # so only the log line survived.
            ref = row.get("ref_mean_kl")
            ref_text = "-" if ref is None else f"{ref:.3e}"
            extra_note = "" if not args.against else f" vs-ref={ref_text}"
            print(
                f"    {verdict:6s} mean_kl={kl} identical={row['identical']}"
                f"/{row['cases']} earliest={row['earliest_divergence']}{extra_note}",
                flush=True,
            )
    finally:
        handle.close()

    print(f"\nrecorded {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
