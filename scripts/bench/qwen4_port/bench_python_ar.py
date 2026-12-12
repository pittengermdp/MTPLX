"""Time Python's AR greedy decode on chat prompts, for `bench_port_fixes.py`.

Run it from the repository root with `PYTHONPATH` set to it, as `reference.py`
is run: with the environment of `rust/tools/parity/stock.env` for the stock arm,
or without it for the default arm. It loads the pack once, runs a warm-up, then
runs each prompt of `--prompts` with `generate_ar` and prints one JSON line per
prompt.

Decode time per token is measured like the Rust side's: from the first token
callback to the end of generation, divided by `tokens - 1`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="[{name, messages, max_tokens}]")
    parser.add_argument("--warmup-tokens", type=int, default=32)
    args = parser.parse_args()

    from mtplx.generation import generate_ar
    from mtplx.runtime import load
    from mtplx.sampling import SamplerConfig
    from mtplx.tokenizers.qwen4_encoder import encode_qwen4_chat

    prompts = json.loads(args.prompts.read_text())
    started = time.perf_counter()
    runtime = load(args.pack, mtp=False)
    load_s = time.perf_counter() - started
    sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)

    def run(messages: list[dict], max_tokens: int) -> dict:
        ids = list(encode_qwen4_chat(messages, runtime.tokenizer, reasoning_effort=None,
                                     enable_thinking=None, add_generation_prompt=True).token_ids)
        first: list[float] = []

        def on_tokens(_tokens: list[int]) -> None:
            if not first:
                first.append(time.perf_counter())

        sent = time.perf_counter()
        out = generate_ar(runtime, ids, max_tokens=max_tokens, sampler=sampler, seed=0,
                          stop_token_ids=None, token_callback=on_tokens)
        end = time.perf_counter()
        start = first[0] if first else end
        tokens = len(out.tokens)
        stats = out.stats.to_dict()
        return {
            "prompt_tokens": len(ids),
            "completion_tokens": tokens,
            "finish_reason": out.finish_reason,
            "ttft_s": round(start - sent, 4),
            "decode_ms_per_token": round((end - start) * 1000 / max(tokens - 1, 1), 3),
            "text_sha": hashlib.sha256(out.text.encode()).hexdigest()[:16],
            "text_head": out.text[:120],
            "python_stats": {k: v for k, v in stats.items()
                             if isinstance(v, (int, float)) and ("tok_s" in k or k.endswith("_time_s"))},
        }

    run(prompts[0]["messages"], args.warmup_tokens)
    for prompt in prompts:
        result = run(prompt["messages"], prompt["max_tokens"])
        result.update(prompt=prompt["name"], load_s=round(load_s, 1))
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
