"""Python reference for the Rust port's parity checks.

Runs the Python MTPLX fork (this checkout, on the MTPLX runtime venv's MLX 0.32.2)
on a set of chat cases and writes, per case, the prompt token ids that
``encode_qwen4_chat`` produces and the greedy (temperature 0) token ids that
``generate_ar`` produces. ``mtplx-rs parity`` reads the same case file and compares.

Two modes:

* ``--encode-only``: tokenizer parity only, no model load (cheap, any machine).
* default: also loads the model and decodes ``--max-tokens`` greedy tokens per case.

Two optional recordings, both off by default:

* ``--trace``: for every forward that returns logits, the top 5 token ids and
  their logits (as float32) of the last row. A token mismatch against the Rust
  port can then be read as a near-tie between two candidates or as a real defect.
  The extra host reads add a sync per step, so ``seconds`` is not a timing then.
* ``--dump-dir DIR --dump-case NAME``: for that case, every decoder layer's output
  hidden state ``[B, S, hc * hidden]`` of the first ``--dump-forwards`` forwards,
  plus the layer-0 input and the logits, one safetensors file per forward. Layer
  outputs come from wrapping ``DecoderLayer.__call__``; a deferred-combine return
  ``(hyper, (block_out, inject))`` is written out with ``_hyper_residual_write``
  for the dump only. ``rust/tools/parity/README.md`` lists the environment for the
  stock arm, where every layer returns its hidden state.

Run it from the repository root with the runtime venv's Python, for example::

    PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/parity/reference.py --pack <pack dir> --cases rust/tools/parity/cases.json \
        --out <out.json> --max-tokens 128
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


def _encode(tokenizer: Any, case: dict[str, Any]) -> list[int]:
    from mtplx.tokenizers.qwen4_encoder import encode_qwen4_chat

    encoded = encode_qwen4_chat(
        case["messages"],
        tokenizer,
        reasoning_effort=case.get("reasoning_effort"),
        enable_thinking=case.get("enable_thinking"),
        add_generation_prompt=True,
    )
    return list(encoded.token_ids)


def _load_tokenizer(pack: Path) -> Any:
    from mtplx.runtime import _load_tokenizer_resilient, load_config

    return _load_tokenizer_resilient(pack, load_config(pack))


class _Recorder:
    """Per-forward layer outputs and logits for one case."""

    def __init__(self, dump_dir: Path | None, max_forwards: int) -> None:
        self.dump_dir = dump_dir
        self.max_forwards = max_forwards
        self.dumping = False
        self.forward_index = 0
        self.current: dict[str, Any] | None = None
        self.layer_index: dict[int, int] = {}
        self.trace: list[dict[str, Any]] | None = None

    def start_forward(self) -> None:
        self.flush()
        if self.dumping and self.forward_index < self.max_forwards:
            self.current = {}
        else:
            self.current = None

    def flush(self) -> None:
        if self.current is None:
            return
        import mlx.core as mx

        assert self.dump_dir is not None
        arrays = {key: value for key, value in self.current.items() if value is not None}
        mx.eval(*arrays.values())
        path = self.dump_dir / f"forward_{self.forward_index:03d}.safetensors"
        mx.save_safetensors(str(path), arrays)
        self.forward_index += 1
        self.current = None


def _install_recorder(runtime: Any, recorder: _Recorder) -> None:
    import mlx.core as mx
    from mtplx.models import qwen4_exp

    text = getattr(runtime.model, "language_model", runtime.model)
    inner = getattr(text, "model", text)
    for index, layer in enumerate(getattr(inner, "layers", ())):
        recorder.layer_index[id(layer)] = index

    original_layer_call = qwen4_exp.DecoderLayer.__call__

    def layer_call(self: Any, hidden: Any, **kwargs: Any) -> Any:
        index = recorder.layer_index.get(id(self))
        if index == 0:
            recorder.start_forward()
        out = original_layer_call(self, hidden, **kwargs)
        if recorder.current is not None and index is not None:
            if index == 0:
                recorder.current["input_ids"] = kwargs.get("input_ids")
                recorder.current["layer_in_0"] = hidden
            if isinstance(out, tuple):
                hyper, (block_out, inject) = out
                written = qwen4_exp._hyper_residual_write(hyper, block_out, inject)
            else:
                written = out
            recorder.current[f"layer_{index:02d}"] = written
        return out

    qwen4_exp.DecoderLayer.__call__ = layer_call

    original_forward_ar = runtime.forward_ar

    def forward_ar(*args: Any, **kwargs: Any) -> Any:
        out = original_forward_ar(*args, **kwargs)
        logits = out[0] if isinstance(out, tuple) else out
        if logits is not None:
            last = logits.reshape(-1, logits.shape[-1])[-1]
            if recorder.current is not None:
                recorder.current["logits"] = last
            if recorder.trace is not None:
                top = mx.argsort(-last.astype(mx.float32))[:5]
                values = last[top].astype(mx.float32)
                mx.eval(top, values)
                recorder.trace.append(
                    {"top_ids": top.tolist(), "top_logits": values.tolist()}
                )
        return out

    runtime.forward_ar = forward_ar


def _installed_reports(runtime: Any) -> dict[str, Any]:
    """The ``*_report`` attributes ``mtplx.runtime.load`` left: which lanes it bound."""

    reports: dict[str, Any] = {}
    for name in sorted(getattr(runtime, "__dict__", {})):
        if name.endswith("_report"):
            value = getattr(runtime, name)
            if value is not None:
                reports[name] = repr(value)[:400]
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--dump-dir", type=Path)
    parser.add_argument("--dump-case")
    parser.add_argument("--dump-forwards", type=int, default=4)
    parser.add_argument(
        "--only-model-cases",
        action="store_true",
        help="decode only the cases marked \"model\": true (all cases are still encoded)",
    )
    args = parser.parse_args()
    if (args.dump_dir is None) != (args.dump_case is None):
        parser.error("--dump-dir and --dump-case go together")
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)

    cases = json.loads(args.cases.read_text())["cases"]
    results: list[dict[str, Any]] = []

    runtime = None
    recorder = _Recorder(args.dump_dir, args.dump_forwards)
    reports: dict[str, Any] = {}
    if args.encode_only:
        tokenizer = _load_tokenizer(args.pack)
    else:
        from mtplx.runtime import load

        t0 = time.perf_counter()
        runtime = load(args.pack, mtp=False)
        print(f"loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
        tokenizer = runtime.tokenizer
        reports = _installed_reports(runtime)
        if args.trace or args.dump_dir is not None:
            _install_recorder(runtime, recorder)

    for case in cases:
        prompt_ids = _encode(tokenizer, case)
        entry: dict[str, Any] = {"name": case["name"], "prompt_ids": prompt_ids}
        decode = runtime is not None and (case.get("model") or not args.only_model_cases)
        if decode:
            from mtplx.generation import generate_ar
            from mtplx.sampling import SamplerConfig

            sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
            recorder.dumping = case["name"] == args.dump_case
            recorder.trace = [] if args.trace else None
            t0 = time.perf_counter()
            out = generate_ar(
                runtime,
                prompt_ids,
                max_tokens=args.max_tokens,
                sampler=sampler,
                seed=0,
                # None lets generate_ar stop on the tokenizer's default stop ids,
                # as the server does; an empty set would decode past EOS.
                stop_token_ids=(
                    set(case["stop_token_ids"]) if "stop_token_ids" in case else None
                ),
            )
            entry["output_ids"] = list(out.tokens)
            entry["text"] = out.text
            entry["finish_reason"] = out.finish_reason
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            recorder.flush()
            recorder.dumping = False
            if recorder.trace is not None:
                # The cache-only prefill forwards return logits too; only the
                # last len(tokens) logit forwards picked a token.
                picked = recorder.trace[len(recorder.trace) - len(out.tokens) :]
                entry["prefill_logit_forwards"] = len(recorder.trace) - len(picked)
                entry["trace"] = picked
            print(f"{case['name']}: {len(out.tokens)} tokens", file=sys.stderr)
        results.append(entry)

    import os

    environment = {
        key: value for key, value in sorted(os.environ.items()) if key.startswith("MTPLX_")
    }
    from mtplx.generation import _default_stop_tokens

    document = {
        "environment": environment,
        "installed": reports,
        "stop_token_ids": sorted(_default_stop_tokens(tokenizer)),
        "results": results,
    }
    args.out.write_text(json.dumps(document, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
