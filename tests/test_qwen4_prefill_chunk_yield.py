"""A serial block-draft prefill reports each chunk, so the server can run other
requests' V3 steps between two chunks of a long prompt instead of making a
short request wait for the whole prefill."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import generation as gen, nax_detect
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as openai_mod

from test_v3_ship_parity_and_dflash2 import _make_fake_bd_result  # noqa: E402 - shared fixture


def _qwen4_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import mtplx.block_draft as bd_pkg

    model_dir = tmp_path / "Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    bd_dir = model_dir / "block_drafter"
    bd_dir.mkdir(parents=True)
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    (bd_dir / "model.safetensors").write_bytes(b"fake-weights")
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8"
    )
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "64G")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(
        bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace()
    )
    return SimpleNamespace(
        model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")),
        tokenizer=SimpleNamespace(
            decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None
        ),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(model_dir),
        diagnostic_counters={},
    )


def _generate(rt: SimpleNamespace, prefill_callback) -> object:
    return gen._maybe_generate_block_draft(
        rt,
        [1, 2, 3, 4],
        smode_session=None,
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=prefill_callback,
        vision_splice=None,
        constraint=None,
        first_token_logprobs_top_k=None,
    )


def test_block_draft_prefill_chunks_reach_the_request_prefill_callback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import mtplx.block_draft as bd_pkg

    rt = _qwen4_runtime(tmp_path, monkeypatch)
    seen: list[object] = []

    def fake_generate(*_args, prefill_chunk_callback=None, **_kwargs):
        seen.append(prefill_chunk_callback)
        if prefill_chunk_callback is not None:
            prefill_chunk_callback(512, 2048)
            prefill_chunk_callback(1024, 2048)
        return _make_fake_bd_result()

    monkeypatch.setattr(bd_pkg, "generate_block_draft", fake_generate)
    payloads: list[dict] = []

    assert _generate(rt, payloads.append) is not None
    chunks = [p for p in payloads if p.get("phase") == "chunk"]
    assert [(p["tokens_done"], p["tokens_total"]) for p in chunks] == [
        (512, 2048),
        (1024, 2048),
    ]
    assert all(p["cached_tokens"] == 0 for p in chunks)
    assert chunks[1]["new_prefill_tokens"] == 1024
    assert chunks[1]["prefill_tok_s"] > 0

    # Peer steps run inside the callback may replace the module-global chunk
    # records and MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS; the paused prefill
    # gets its own back.
    monkeypatch.setenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", "2048")
    monkeypatch.setattr(gen, "_PREFILL_CHUNK_RECORDS", [{"start": 0.0, "end": 512.0}])

    def peer_prefill(payload: dict) -> None:
        if payload.get("phase") == "chunk":
            gen._PREFILL_CHUNK_RECORDS[:] = [{"start": 0.0, "end": 45.0}]
            monkeypatch.setenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", "45")

    assert _generate(rt, peer_prefill) is not None
    assert gen._PREFILL_CHUNK_RECORDS == [{"start": 0.0, "end": 512.0}]
    assert gen.os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] == "2048"

    # No request callback: nothing to report to, so no per-chunk hook either.
    seen.clear()
    assert _generate(rt, None) is not None
    assert seen == [None]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 8), ("0", 0), ("3", 3), ("32", 32), ("99", 32), ("-4", 0), ("x", 8)],
)
def test_prefill_v3_yield_steps_reads_and_clamps_its_setting(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int
) -> None:
    if raw is None:
        monkeypatch.delenv("MTPLX_PREFILL_V3_YIELD_STEPS", raising=False)
    else:
        monkeypatch.setenv("MTPLX_PREFILL_V3_YIELD_STEPS", raw)
    assert openai_mod._prefill_v3_yield_steps() == expected
