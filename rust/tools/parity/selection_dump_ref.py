#!/usr/bin/env python3
"""Python's half of the matched block-selection dumps.

Runs ``reference.py`` with every large-prefill block selection written out:

    MTPLX_QWEN4_QSA_SELECTION_DUMP=<dir> PYTHONPATH=$PWD "$PY" \\
        rust/tools/parity/selection_dump_ref.py <reference.py's arguments>

How it hooks in:
- While ``MTPLX_QWEN4_PREFILL_SELECT_STATS`` is set, Python's attention calls
  ``mtplx.kernels.prefill_select_stats.note`` on every
  ``("flash_prefill", block_ids, block_valid)`` selection, before any tier
  (flash, direct, gather, or the dense mask rebuilt from the blocks)
  consumes it.
- This script sets that variable and puts a writer in that function's place,
  so the statistics themselves are never computed.

What it writes, the port's form (``crates/mtplx-qwen4/src/qsa_dump.rs``):
- one ``sel_NNNNNN.safetensors`` per call, in call order;
- ``ids``: int32 ``[rows, 512]``;
- ``valid``: bool, same shape;
- the chunk's ``start``, ``rows`` and ``total`` as metadata.

Then run the port with the same variable naming another directory, and
``compare_selection.py`` on the two.

Python makes these selections only where its sparse lane is on: on a machine
without tensor units, ``MTPLX_QSA_PREFILL=1``, which ``stock.env`` turns off.

A diagnostic only: each call brings the selection to the host mid-forward, so
a run with it is not a speed measurement.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ENV = "MTPLX_QWEN4_QSA_SELECTION_DUMP"
STATS_ENV = "MTPLX_QWEN4_PREFILL_SELECT_STATS"


def main() -> int:
    out = (os.environ.get(ENV) or "").strip()
    if not out:
        print(f"set {ENV} to the directory the selections go to", file=sys.stderr)
        return 2
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("sel_*.safetensors")):
        print(f"{out_dir} already holds selections: give each run its own directory", file=sys.stderr)
        return 2

    import mlx.core as mx
    from mtplx.kernels import prefill_select_stats
    from mtplx.models import qwen4_exp

    if STATS_ENV not in Path(qwen4_exp.__file__).read_text():
        print(f"{qwen4_exp.__file__} has no {STATS_ENV} hook to write from", file=sys.stderr)
        return 2
    os.environ[STATS_ENV] = str(out_dir / "unused")
    written = [0]

    def note(block_ids, block_valid, *, pos_start, total_tokens) -> None:
        ids = block_ids.reshape(-1, block_ids.shape[-1]).astype(mx.int32)
        valid = block_valid.reshape(-1, block_valid.shape[-1]).astype(mx.bool_)
        metadata = {
            "start": str(int(pos_start)),
            "rows": str(int(ids.shape[0])),
            "total": str(int(total_tokens)),
        }
        path = out_dir / f"sel_{written[0]:06d}.safetensors"
        mx.save_safetensors(str(path), {"ids": ids, "valid": valid}, metadata=metadata)
        written[0] += 1

    prefill_select_stats.note = note
    script = Path(__file__).with_name("reference.py")
    sys.argv = [str(script), *sys.argv[1:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        print(f"selection_dump: {written[0]} selections written to {out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
