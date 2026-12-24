#!/usr/bin/env python3
"""Report what the served process will actually run, and refuse a lane arm that changes nothing.

Why this exists. The MTPLX server does not read its fast lanes from the environment alone:
`mtplx/server/openai.py` calls `fast_lane_env_stamp(family, capabilities=...)` and applies each key
**only where the operator left it unset** (`if not str(os.environ.get(key) or "").strip()`). So a launch
that exports nothing still ends up with `MTPLX_QWEN4_MOE_COALESCED=1`, `MTPLX_QWEN4_QPRODUCT=1`,
`MTPLX_ROW_STABLE_QPRODUCT=1`, `MTPLX_QWEN4_DEFERRED_GDN_COMMIT=1`, `MTPLX_PLE_FAST_DECODE=1` and more,
depending on the model family. None of that appears in a recorded operator env, which is exactly how a
lane sweep comes to price a lane nobody turned on: an arm that writes `VAR=0` for a variable whose
effective value is already `0` measures the same configuration twice and reports the difference as
"this lane is worth nothing".

Measured consequence on this machine: `results/lane-speed-20261220-091612` shows `coalesced-off` at
+39.5% against `default` -- so there the contrast was real, and the *default* arm was the one nobody
could see. Both halves matter: without the effective view, an arm's label is a claim about a
configuration, not a record of it.

Usage:

    lane_env_contrast.py --pack <dir> --base-env <file> [--family NAME] [--capabilities a,b] <VAR=VAL>...

Prints JSON on stdout: the family, the stamp, the merged effective configuration, and one entry per arm
with `null_contrast` set. Exit code 1 when any arm is a null contrast, 2 when the family or the stamp
cannot be resolved at all -- because a sweep that silently proceeds without knowing what it armed is the
failure being prevented.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def operator_env(path: Path) -> dict[str, str]:
    """The recorded exports, as the server would see them: blank and commented lines ignored."""
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def family_of(pack: Path) -> str | None:
    """The model family the server would stamp for this pack."""
    config = pack / "config.json"
    if not config.exists():
        return None
    try:
        return json.loads(config.read_text()).get("model_type")
    except (OSError, ValueError):
        return None


def stamp_for(family: str, capabilities: list[str]) -> dict[str, str]:
    """`fast_lane_env_stamp`, asked of the same code the server runs -- not reimplemented here."""
    from mtplx.backends.family_settings import fast_lane_env_stamp  # noqa: PLC0415

    return dict(fast_lane_env_stamp(family, capabilities=tuple(capabilities)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--base-env", required=True, type=Path)
    ap.add_argument("--family", help="override the family read from the pack config")
    ap.add_argument("--capabilities", default="", help="comma-separated, as the server resolves them")
    ap.add_argument("arms", nargs="*", help="VAR=VAL assignments, one per arm")
    args = ap.parse_args()

    base = operator_env(args.base_env)
    family = args.family or family_of(args.pack)
    if not family:
        print(
            json.dumps(
                {
                    "error": "no model family: the pack config has no model_type and --family was not given",
                    "pack": str(args.pack),
                }
            )
        )
        return 2
    capabilities = [c for c in args.capabilities.split(",") if c.strip()]
    try:
        stamp = stamp_for(family, capabilities)
    except Exception as exc:  # the stamp is the whole point; a failed read is not a pass
        print(
            json.dumps(
                {
                    "family": family,
                    "error": f"fast_lane_env_stamp failed: {type(exc).__name__}: {exc}",
                }
            )
        )
        return 2

    # The server's own rule: a stamped key applies only where nothing was exported.
    effective = {**stamp, **{k: v for k, v in base.items() if v}}
    rows = []
    for arm in args.arms:
        key, _, value = arm.partition("=")
        runs_as = effective.get(key)
        rows.append(
            {
                "arm": arm,
                "var": key,
                "assigns": value,
                "effective_without_this_export": runs_as,
                # A null contrast is claimed only where the effective value is KNOWN and equal. Several
                # of these lanes are read "on unless explicitly falsy" by rules this tool does not model
                # (gate/up for a lut4_lm pack is one), so an absent key is unknown, not zero: calling
                # those null would refuse arms that are genuinely contrasts, and a checker that reddens
                # correct work is its own defect.
                "null_contrast": runs_as is not None and runs_as == value,
                "unknown_effective": runs_as is None,
            }
        )
    nulls = [r["arm"] for r in rows if r["null_contrast"]]
    print(
        json.dumps(
            {
                "family": family,
                "capabilities": capabilities,
                "operator_exports": base,
                "stamped": stamp,
                "effective": effective,
                "arms": rows,
                "null_contrasts": nulls,
            },
            indent=1,
        )
    )
    return 1 if nulls else 0


if __name__ == "__main__":
    sys.exit(main())
