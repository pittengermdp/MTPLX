"""Python side of the per-forward launch census.

The Rust tool is `mtplx-rs launch-census` (`rust/crates/mtplx-cli/src/launch_census.rs`). Both count one
unit: a **graph step at a dispatch site** — here `Trace.exported()["steps"]`, which is what
`tests/test_moe_grouped_verify.py` asserts launch counts with, and on the port's side the tally
`crates/mtplx-mlx/src/launches.rs` keeps. The purpose is to settle which of two opposite explanations the
port's ~1.35x trunk cost belongs to: it either dispatches more steps per forward than Python does
(dispatch structure, and the fix is the unported fused lanes), or it dispatches the same steps and runs
them slower (kernel throughput, and the fix is inside the kernels). Timings cannot tell those apart;
counting both sides in one unit can.

What is *not* being counted: neither side's number is Metal encoders or command buffers. MLX may batch
those, so this measures the graph the engines build, which is the quantity the fused-lane claims are
about. `Trace` also reports `launches`, `mlx_encoders` and `mlx_command_buffers`, and this tool prints
them beside the step count so a batching difference is visible rather than assumed away.

Lanes follow the pack's defaults, exactly as production serves them, unless the environment says
otherwise. To read one lane's contribution, run twice — once with its switch falsy — and diff:

    set -a; . rust/tools/parity/stock.env; set +a        # both sides' lanes off, for the stock arm
    MTPLX_FUSED_GATE_UP=0 python3 rust/tools/parity/launch_census_ref.py --pack "$PACK"
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def prompt_ids(length: int) -> list[int]:
    """The same synthetic prompt the Rust tool builds, so both sides see one shape.

    The census counts dispatches, which follow tensor shapes and lane selection rather than which ids
    were drawn, so matching the *length* is what matters and the values only need to be deterministic.
    """

    return [100 + (i % 900) for i in range(length)]


def _summarise(records: list[dict[str, Any]], skip: int) -> dict[str, Any]:
    decode = [r for r in records][skip:]
    steps = [r["steps"] for r in decode if r.get("steps") is not None]
    if not steps:
        return {"forwards": 0}
    kernels: dict[str, int] = {}
    for record in decode:
        for name, count in (record.get("kernels") or {}).items():
            kernels[name] = kernels.get(name, 0) + count
    forwards = max(len(steps), 1)
    return {
        "forwards": len(steps),
        "steps_median": statistics.median(steps),
        "steps_min": min(steps),
        "steps_max": max(steps),
        "launches_median": statistics.median([r["launches"] for r in decode]),
        "encoders_median": statistics.median([r.get("encoders", 0) for r in decode]),
        "command_buffers_median": statistics.median([r.get("command_buffers", 0) for r in decode]),
        "kernels_per_forward": {
            name: round(count / forwards, 2)
            for name, count in sorted(kernels.items(), key=lambda kv: (-kv[1], kv[0]))[:24]
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=8, help="decode forwards to record")
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--block-width", type=int, default=0, help="0 records the AR lane instead")
    parser.add_argument("--json", type=Path, help="also write the records here")
    args = parser.parse_args()

    if args.steps < 2:
        print("--steps must be at least 2: the first recorded forward carries the prompt prefill")
        return 2
    if args.block_width:
        import os

        # Read when the round loop picks its width, as reference.py sets it.
        os.environ["MTPLX_BLOCK_DRAFT_WIDTH"] = str(args.block_width)

    import mlx.core as mx

    from mtplx.engine import runtime as engine_runtime
    from mtplx.runtime import load

    eng = engine_runtime.engine()
    if not engine_runtime.available():
        print(f"engine unavailable: {engine_runtime.unavailable()}")
        return 2

    t0 = time.perf_counter()
    runtime = load(args.pack, mtp=bool(args.block_width))
    print(f"loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    records: list[dict[str, Any]] = []
    untraced: list[str] = []
    target = "forward_ar"
    owner: Any = runtime
    if args.block_width:
        # The block drafter's trunk forward, not the one-token path.
        from mtplx.block_draft import serve_loop

        owner, target = serve_loop, "forward_with_gdn_capture"

    original = getattr(owner, target)

    def recorded(*call_args: Any, **call_kwargs: Any) -> Any:
        ids = call_args[0] if call_args else call_kwargs.get("input_ids")
        eng.record_begin()
        try:
            out = original(*call_args, **call_kwargs)
            # record_end() documents that "the evaluation must be complete (use mx.eval)": MLX is
            # lazy, so without this the window closes over an un-executed graph and reports nothing.
            # That is exactly how the first version of this tool produced 0-step records.
            head = out[0] if isinstance(out, tuple) else out
            if head is not None:
                mx.eval(head)
        finally:
            trace = eng.record_end()
        rows = None
        if ids is not None:
            shape = getattr(ids, "shape", None) or (len(ids) if hasattr(ids, "__len__") else None)
            rows = list(shape) if isinstance(shape, tuple) else shape
        exported = trace.exported()
        records.append(
            {
                "input_rows": rows,
                "steps": len(exported["steps"]),
                "launches": trace.launches,
                "encoders": trace.mlx_encoders,
                "command_buffers": trace.mlx_command_buffers,
                "kernels": trace.kernel_counts(),
            }
        )
        return out

    setattr(owner, target, recorded)

    from mtplx.generation import generate_ar
    from mtplx.sampling import SamplerConfig

    ids = prompt_ids(args.prompt_tokens)
    sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
    try:
        if args.block_width:
            from mtplx.generation import generate_mtpk

            generate_mtpk(
                runtime,
                ids,
                max_tokens=args.steps,
                sampler=sampler,
                speculative_depth=3,
                seed=0,
                mtp_hidden_variant="post_norm",
                mtp_cache_policy="persistent",
                mtp_history_policy="committed",
                verify_strategy="batched",
                speculation_mode="block-drafter",
            )
        else:
            generate_ar(runtime, ids, max_tokens=args.steps, sampler=sampler)
    finally:
        setattr(owner, target, original)

    mx.eval(mx.array([0]))
    if not records:
        print("nothing was recorded: the lane's forward seam was never called")
        return 1

    # Record 0 is the prompt's prefill forward; the rest are decode.
    zero = [i for i, r in enumerate(records) if r["steps"] == 0 and i > 0]
    if zero:
        untraced.append(
            f"{len(zero)} forward call(s) dispatched nothing on this thread (record indices "
            f"{zero}): production's decode replay runs inside the native engine, whose launches "
            f"are not attributed to a Python-side record window"
        )
        print("NOTE: " + untraced[-1])
    summary = _summarise(records, skip=1)
    print(f"lane: {'block, width %d' % args.block_width if args.block_width else 'ar'}")
    print(
        f"first forward (prefill of {args.prompt_tokens} tokens): {records[0]['steps']} steps, "
        f"{records[0]['launches']} launches"
    )
    print(
        f"steps per decode forward: median {summary['steps_median']} over {summary['forwards']} "
        f"forwards (min {summary['steps_min']} max {summary['steps_max']})"
    )
    print(
        f"metal launches {summary['launches_median']}, encoders {summary['encoders_median']}, "
        f"command buffers {summary['command_buffers_median']} per decode forward"
    )
    print("kernels per decode forward, largest first:")
    for name, count in summary["kernels_per_forward"].items():
        print(f"  {name:<52} {count:>7.2f}")
    if args.json:
        args.json.write_text(json.dumps({"records": records, "summary": summary}, indent=1))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
