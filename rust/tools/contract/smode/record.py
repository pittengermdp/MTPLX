"""Record what the Python server does with S-Mode's compute mode, for the
Rust port's contract test (`rust/crates/mtplx-api/tests/smode_contract.rs`).

No model loads and no server runs: the recorder imports `mtplx.server.openai`
and calls the functions the server calls.

- `parse`: `_parse_s_mode_flag_value`, which reads `--s-mode`,
  `MTPLX_COMPUTE_MODE` and a request's compute-mode fields.
- `requests`: `_reject_per_request_compute_mode_mutation`, run for each loaded
  mode against each request body. Each case keeps the status, the error body
  and the stderr warnings. The error body is built the way the server's
  `HTTPException` handler builds it: the detail's `message` and `code`, passed
  to `_openai_error_content`.
- `smode_runtime`: `default_smode_runtime`.
- `profile_digest`: `_compute_server_profile_digest` for lossless loads, with
  explicit attention-quant identities only. An unknown identity falls back to
  the environment, and an S-Mode load adds keys that depend on the hardware.

Run it from the repository root with the runtime venv's Python:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    "$PY" -I rust/tools/contract/smode/record.py

It writes `rust/tools/contract/smode/fixtures/smode.json`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "fixtures" / "smode.json"

PARSE_VALUES: list[Any] = [
    None,
    True,
    False,
    "",
    0,
    1,
    2,
    3,
    -1,
    0.0,
    1.0,
    1e20,
    "lossless",
    "off",
    "exact",
    "LOSSLESS",
    " Exact ",
    "smode_std",
    "smode-standard",
    "standard",
    "std",
    "s_mode",
    "S-Mode",
    "smode",
    "shit_mode",
    "shitmode",
    "smode_extreme",
    "Extreme",
    "smode-extreme",
    "smode_std ",
    "bogus",
    "  ",
    "s mode",
    "it's",
    "café",
    "tab\there",
    [],
    [1],
    {},
    {"a": 1},
    {"mode": "extreme", "n": [1.5, None, True]},
]

REQUEST_BODIES: list[dict[str, Any]] = [
    {},
    {"compute_mode": None},
    {"compute_mode": "lossless"},
    {"compute_mode": ""},
    {"compute_mode": 0},
    {"s_mode": False},
    {"s_mode": True},
    {"smode": "extreme"},
    {"shit_mode": "std"},
    {"shitmode": 1},
    {"compute_mode": "smode_std"},
    {"compute_mode": "smode_extreme"},
    {"compute_mode": "bogus"},
    {"compute_mode": 7},
    {"compute_mode": 2.5},
    {"compute_mode": [1]},
    {"compute_mode": "lossless", "s_mode": True},
    {"s_mode": True, "compute_mode": "lossless"},
    {"compute_mode": "smode_std", "s_mode": "bogus"},
    {"s_mode": "bogus", "compute_mode": "smode_std"},
    {"compute_mode": "lossless", "smode": "off", "shitmode": "exact"},
    {"S_MODE": True, "Compute_Mode": "extreme"},
    {"messages": [], "s_mode": True},
]

LOADED_MODES = ["lossless", "smode_std", "smode_extreme"]

SMODE_RUNTIME_CASES: list[dict[str, Any]] = [
    {"compute_mode": None},
    {"compute_mode": "lossless"},
    {"compute_mode": "smode_std"},
    {"compute_mode": "extreme"},
    {"compute_mode": "lossless", "speculation_active": "off"},
    {"compute_mode": "smode_std", "speculation_active": "mtp"},
    {"compute_mode": "lossless", "attention_quant_active": "hc-q8"},
    {"compute_mode": "lossless", "kv_quant_active": "", "ngram_table_active": ""},
    {"compute_mode": "smode_extreme", "kv_quant_active": "int8", "ngram_table_active": "ssd"},
]

PACK = "/Users/example/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"

DIGEST_CASES: list[dict[str, Any]] = [
    {"model_path": PACK, "backend_id": "", "attention_quant": "exact"},
    {"model_path": PACK, "backend_id": "qwen3_next", "attention_quant": "exact"},
    {"model_path": "", "backend_id": "", "attention_quant": "exact"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "exact", "precision": ""},
    {"model_path": PACK, "backend_id": "", "attention_quant": "exact", "precision": "speed"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "exact", "paged_kv_quantization": ""},
    {"model_path": PACK, "backend_id": "", "attention_quant": "exact", "paged_kv_quantization": "int8"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "off"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "BF16"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "hc_q8"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "int8"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "q4"},
    {"model_path": PACK, "backend_id": "", "attention_quant": "hc-q4-g64"},
    {"model_path": PACK, "backend_id": "", "attention_quant": " HC_Q4_G32 "},
    {"model_path": "/tmp/café \"q\" \\ ☃", "backend_id": "", "attention_quant": "exact"},
]


def python_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def error_body(exc: Any, openai: Any) -> dict[str, Any]:
    """The body the server's `HTTPException` handler writes for `exc`."""
    detail = exc.detail if isinstance(exc.detail, dict) else None
    message = str(exc.detail)
    code = type(exc).__name__
    if detail is not None:
        if isinstance(detail.get("message"), str) and detail["message"]:
            message = detail["message"]
        if isinstance(detail.get("code"), str) and detail["code"]:
            code = detail["code"]
    return openai._openai_error_content(
        message, status_code=exc.status_code, code=code, detail=detail
    )


def main() -> int:
    os.environ.pop("MTPLX_COMPUTE_MODE", None)
    with tempfile.TemporaryDirectory(prefix="mtplx-smode-record-") as home:
        os.environ["HOME"] = home
        sys.path.insert(0, str(ROOT))
        from fastapi import HTTPException

        from mtplx.engine.contracts import ComputeMode, default_smode_runtime, parse_compute_mode
        from mtplx.server import openai

        parse = []
        for value in PARSE_VALUES:
            try:
                parse.append({"value": value, "mode": openai._parse_s_mode_flag_value(value).wire_name})
            except ValueError as exc:
                parse.append({"value": value, "error": str(exc)})

        requests = []
        for loaded in LOADED_MODES:
            state = SimpleNamespace(compute_mode=parse_compute_mode(loaded))
            for body in REQUEST_BODIES:
                stderr = io.StringIO()
                case: dict[str, Any] = {"loaded": loaded, "body": body}
                with contextlib.redirect_stderr(stderr):
                    try:
                        openai._reject_per_request_compute_mode_mutation(state, body)
                        case["status"] = 200
                    except HTTPException as exc:
                        case["status"] = exc.status_code
                        case["response"] = error_body(exc, openai)
                case["stderr"] = stderr.getvalue().splitlines()
                requests.append(case)

        smode_runtime = []
        for kwargs in SMODE_RUNTIME_CASES:
            args = dict(kwargs)
            mode = args.pop("compute_mode")
            smode_runtime.append({"args": kwargs, "result": default_smode_runtime(mode, **args)})

        digests = []
        for kwargs in DIGEST_CASES:
            digest = openai._compute_server_profile_digest(compute_mode=ComputeMode.LOSSLESS, **kwargs)
            digests.append({"args": kwargs, "digest": digest})

        leftovers = sorted(p.name for p in Path(home).iterdir())
        if leftovers:
            print(f"record.py: the import wrote into HOME: {leftovers}", file=sys.stderr)
            return 1

    document = {
        "python_commit": python_commit(),
        "parse": parse,
        "requests": requests,
        "smode_runtime": smode_runtime,
        "profile_digest": digests,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"record.py: {len(parse)} parse, {len(requests)} request, "
        f"{len(smode_runtime)} smode_runtime and {len(digests)} digest cases -> {OUT.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
