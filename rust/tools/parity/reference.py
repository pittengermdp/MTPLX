"""Python reference for the Rust port's parity checks.

Runs the Python MTPLX fork (this checkout, on the MTPLX runtime venv's MLX 0.32.2)
on a set of chat cases and writes, per case, the prompt token ids that
``encode_qwen4_chat`` produces and the greedy (temperature 0) token ids that
``generate_ar`` produces. ``mtplx-rs parity`` reads the same case file and compares.

Two modes:

* ``--encode-only``: tokenizer parity only, no model load (cheap, any machine).
* default: also loads the model and decodes ``--max-tokens`` greedy tokens per case.
* ``--mtp-depth N``: decode with the pack's MTP head instead, through
  ``generate_mtpk`` as the server calls it (batched verify, committed MTP history,
  ``speculation_mode="mtp"`` so ``auto`` does not route to the block drafter), and
  record its speculation counts. Source ``stock-mtp.env`` after ``stock.env`` for
  the stock arm's MTP lane.
* ``--block-width N``: decode with the pack's block drafter instead, through
  ``generate_mtpk`` with ``speculation_mode="block-drafter"`` and a fixed verify
  width of ``N`` rows (``MTPLX_BLOCK_DRAFT_WIDTH``), and record the same counts.
  Source ``stock-block.env`` after ``stock.env`` for the plain-op drafter lane.

``--eager-verify-gates`` computes the hyper-connection gates of verify forwards
as the one-token forward does (see ``_use_eager_verify_gates``); with it the stock
MTP lane's verify forward is bit-identical to the Rust port's.

Two optional recordings, both off by default:

* ``--trace``: for every forward that returns logits, the top 5 token ids and
  their logits (as float32) of the last row, and the row's logsumexp (as the
  port's traces carry it, so ``compare_kl.py`` reads both). A token mismatch against the Rust
  port can then be read as a near-tie between two candidates or as a real defect.
  The extra host reads add a sync per step, so ``seconds`` is not a timing then.
  With ``--mtp-depth`` or ``--block-width`` it records every trunk forward
  instead (``forwards``: its input ids and the top 5 of every row), through
  ``runtime.forward_ar`` (prefill and the MTP lane's plain verify) and the block
  drafter's ``forward_with_gdn_capture``, so verify rounds can be lined up with
  ``mtplx-rs parity --trace``'s ``verify_inputs``.
* ``--dump-dir DIR --dump-case NAME``: for that case, every decoder layer's output
  hidden state ``[B, S, hc * hidden]`` of the first ``--dump-forwards`` forwards,
  plus the layer-0 input and the logits, one safetensors file per forward. Layer
  outputs come from wrapping ``DecoderLayer.__call__``; a deferred-combine return
  ``(hyper, (block_out, inject))`` is written out with ``_hyper_residual_write``
  for the dump only. ``rust/tools/parity/README.md`` lists the environment for the
  stock arm, where every layer returns its hidden state. With ``--mtp-depth`` the
  trunk's forwards (prefill and verify) are dumped, and a forward whose logits
  have several rows (a verify) also writes them all as ``logits_rows``.

Run it from the repository root with the runtime venv's Python, for example::

    PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/parity/reference.py --pack <pack dir> --cases rust/tools/parity/cases.json \
        --out <out.json> --max-tokens 128
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _encode(tokenizer: Any, case: dict[str, Any]) -> list[int]:
    if "prompt_ids" in case:  # a raw prompt's ids as recorded
        return list(case["prompt_ids"])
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
        self.forwards: list[dict[str, Any]] | None = None
        # Trunk decoder-layer calls in progress: probes record only inside one.
        self.layer_depth = 0

    def record_rows(self, input_ids: Any, logits: Any) -> None:
        """Append one forward's input ids and the top 5 of each of its rows."""
        import mlx.core as mx

        assert self.forwards is not None
        rows = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
        top = mx.argsort(-rows, axis=-1)[:, :5]
        values = mx.take_along_axis(rows, top, axis=-1)
        mx.eval(top, values)
        self.forwards.append(
            {
                "input_ids": mx.array(input_ids).reshape(-1).tolist(),
                "rows": [
                    {"top_ids": ids, "top_logits": vals}
                    for ids, vals in zip(top.tolist(), values.tolist(), strict=True)
                ],
            }
        )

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


def _install_probes(recorder: _Recorder, layers: Any) -> None:
    """Record, inside each trunk layer, what ``mtplx-rs parity`` records there:
    the token mixer's input and output (``layer_NN.mixer_in``, ``.mixer``), the
    expert block's (``.moe_in``, ``.moe``), and in it the router logits
    (``.router``), the chosen experts (``.inds``), every expert's output before
    weighting (``.routed``), the shared expert's output (``.shared_mlp``) and its
    gate logit (``.shared_gate``). Each module class is wrapped once; a call
    records only when it is one of these layers' own modules, inside that
    layer's call (a capture-commit GDN replay calls the mixer on its own)."""
    import mlx.core as mx

    names: dict[int, str] = {}
    for index, layer in enumerate(layers):
        prefix = f"layer_{index:02d}."
        mixer = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        modules = {"mixer": mixer, "moe": mlp}
        if mlp is not None:
            modules["router"] = getattr(mlp, "gate", None)
            modules["routed"] = getattr(mlp, "switch_mlp", None)
            modules["shared_mlp"] = getattr(mlp, "shared_expert", None)
            modules["shared_gate"] = getattr(mlp, "shared_expert_gate", None)
        for name, module in modules.items():
            if module is not None:
                names[id(module)] = prefix + name
    inputs = {"mixer": "mixer_in", "moe": "moe_in"}
    wrapped: set[type] = set()

    def wrap(cls: type) -> None:
        original = cls.__call__

        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            out = original(self, *args, **kwargs)
            name = names.get(id(self))
            current = recorder.current
            if name is not None and current is not None and recorder.layer_depth > 0:
                prefix, kind = name.split(".")
                if kind in inputs and args:
                    current[f"{prefix}.{inputs[kind]}"] = args[0]
                if kind == "routed":
                    current[f"{prefix}.inds"] = args[1] if len(args) > 1 else kwargs["indices"]
                if isinstance(out, mx.array):
                    current[name] = out
            return out

        cls.__call__ = call

    for layer in layers:
        for module in (
            getattr(layer, "linear_attn", None),
            getattr(layer, "self_attn", None),
            getattr(layer, "mlp", None),
            getattr(getattr(layer, "mlp", None), "gate", None),
            getattr(getattr(layer, "mlp", None), "switch_mlp", None),
            getattr(getattr(layer, "mlp", None), "shared_expert", None),
            getattr(getattr(layer, "mlp", None), "shared_expert_gate", None),
        ):
            if module is not None and type(module) not in wrapped:
                wrapped.add(type(module))
                wrap(type(module))


def _install_recorder(runtime: Any, recorder: _Recorder) -> None:
    import mlx.core as mx
    from mtplx.models import qwen4_exp

    text = getattr(runtime.model, "language_model", runtime.model)
    inner = getattr(text, "model", text)
    for index, layer in enumerate(getattr(inner, "layers", ())):
        recorder.layer_index[id(layer)] = index

    _install_probes(recorder, getattr(inner, "layers", ()))
    original_layer_call = qwen4_exp.DecoderLayer.__call__

    def layer_call(self: Any, hidden: Any, **kwargs: Any) -> Any:
        index = recorder.layer_index.get(id(self))
        if index == 0:
            recorder.start_forward()
        recorder.layer_depth += index is not None
        try:
            out = original_layer_call(self, hidden, **kwargs)
        finally:
            recorder.layer_depth -= index is not None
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
        if logits is not None and recorder.current is not None:
            rows = logits.reshape(-1, logits.shape[-1])
            recorder.current["logits"] = rows[-1]
            if rows.shape[0] > 1:
                recorder.current["logits_rows"] = rows
        if logits is not None and recorder.forwards is not None:
            recorder.record_rows(args[0] if args else kwargs["input_ids"], logits)
        elif logits is not None:
            last = logits.reshape(-1, logits.shape[-1])[-1]
            if recorder.trace is not None:
                row = last.astype(mx.float32)
                top = mx.argsort(-row)[:5]
                values = row[top]
                lse = mx.logsumexp(row)
                mx.eval(top, values, lse)
                recorder.trace.append(
                    {
                        "top_ids": top.tolist(),
                        "top_logits": values.tolist(),
                        "logsumexp": lse.item(),
                    }
                )
        return out

    runtime.forward_ar = forward_ar

    from mtplx.block_draft import serve_loop

    original_capture = serve_loop.forward_with_gdn_capture

    def forward_with_gdn_capture(model: Any, input_ids: Any, **kwargs: Any) -> Any:
        out = original_capture(model, input_ids, **kwargs)
        if recorder.forwards is not None and out[0] is not None:
            recorder.record_rows(input_ids, out[0])
        return out

    serve_loop.forward_with_gdn_capture = forward_with_gdn_capture


def _use_eager_verify_gates() -> None:
    """Replace ``qwen4_exp._verify_inject`` and ``_verify_silu_div`` with the
    expressions they compile, run eagerly. The eager verify forward compiles them
    to match the compiled verifier, whose fused sigmoid (fast exp) rounds some
    bfloat16 inputs unlike MLX's standalone sigmoid (precise exp), which the
    one-token forward and the Rust port use."""
    import mlx.core as mx
    import mlx.nn as nn
    from mtplx.models import qwen4_exp

    def inject(logits: Any, hc_count: int) -> Any:
        return 2.0 * mx.sigmoid(logits / hc_count)

    def silu_div(logits: Any, hc_count: int) -> Any:
        return nn.silu(logits / hc_count)

    qwen4_exp._verify_inject = inject
    qwen4_exp._verify_silu_div = silu_div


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
        "--mtp-depth",
        type=int,
        default=0,
        help="decode with MTP drafts of up to this many tokens a round (0: generate_ar)",
    )
    parser.add_argument(
        "--block-width",
        type=int,
        default=0,
        help="decode with block-drafter rounds that verify this many rows (0: off)",
    )
    parser.add_argument(
        "--eager-verify-gates",
        action="store_true",
        help="compute the hyper-connection inject and mix gates of verify forwards as "
        "the one-token forward does (standalone sigmoid), not as the compiled "
        "verifier does (fused, fast exp)",
    )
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
    if args.block_width and (args.dump_dir is not None or args.mtp_depth):
        parser.error("--block-width decodes without dumps or --mtp-depth")
    if args.eager_verify_gates:
        _use_eager_verify_gates()
    if args.block_width:
        # Read when the round loop picks its width; one fixed width, no probing.
        os.environ["MTPLX_BLOCK_DRAFT_WIDTH"] = str(args.block_width)
    speculative = bool(args.mtp_depth or args.block_width)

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
        # The block drafter runs inside generate_mtpk, which needs MTP enabled.
        runtime = load(args.pack, mtp=speculative)
        print(f"loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
        tokenizer = runtime.tokenizer
        reports = _installed_reports(runtime)
        if args.eager_verify_gates:
            reports["eager_verify_gates"] = "qwen4_exp._verify_inject and _verify_silu_div run eagerly"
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
            recorder.trace = [] if args.trace and not speculative else None
            recorder.forwards = [] if args.trace and speculative else None
            # None stops on the tokenizer's default stop ids, as the server
            # does; an empty set would decode past EOS.
            stop_token_ids = set(case["stop_token_ids"]) if "stop_token_ids" in case else None
            t0 = time.perf_counter()
            if speculative:
                from mtplx.generation import generate_mtpk

                out = generate_mtpk(
                    runtime,
                    prompt_ids,
                    max_tokens=args.max_tokens,
                    sampler=sampler,
                    speculative_depth=args.mtp_depth or 3,
                    seed=0,
                    stop_token_ids=stop_token_ids,
                    mtp_hidden_variant="post_norm",
                    mtp_cache_policy="persistent",
                    mtp_history_policy="committed",
                    verify_strategy="batched",
                    speculation_mode="block-drafter" if args.block_width else "mtp",
                )
            else:
                out = generate_ar(
                    runtime,
                    prompt_ids,
                    max_tokens=args.max_tokens,
                    sampler=sampler,
                    seed=0,
                    stop_token_ids=stop_token_ids,
                )
            entry["output_ids"] = list(out.tokens)
            entry["text"] = out.text
            entry["finish_reason"] = out.finish_reason
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            if speculative:
                stats = out.stats
                entry["speculation"] = {
                    "depth": args.mtp_depth or args.block_width - 1,
                    "executed_speculation_mode": stats.executed_speculation_mode,
                    "drafted_tokens": stats.drafted_tokens,
                    "accepted_drafts": stats.accepted_drafts,
                    "verify_calls": stats.verify_calls,
                    "drafted_by_depth": list(stats.drafted_by_depth),
                    "accepted_by_depth": list(stats.accepted_by_depth),
                    "context_copy_drafted_tokens": stats.context_copy_drafted_tokens,
                }
            recorder.flush()
            recorder.dumping = False
            if recorder.trace is not None:
                # The cache-only prefill forwards return logits too; only the
                # last len(tokens) logit forwards picked a token.
                picked = recorder.trace[len(recorder.trace) - len(out.tokens) :]
                entry["prefill_logit_forwards"] = len(recorder.trace) - len(picked)
                entry["trace"] = picked
            if recorder.forwards is not None:
                entry["forwards"] = recorder.forwards
            print(f"{case['name']}: {len(out.tokens)} tokens", file=sys.stderr)
        results.append(entry)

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
