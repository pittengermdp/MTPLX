#!/usr/bin/env python3
"""Record the Python forge's answers on a tiny synthetic Qwen4 checkpoint.

The Rust port of ``mtplx forge`` (crate ``mtplx-forge``) is contract-tested
against what this script records. Run it with the MTPLX runtime venv's Python,
from the repository root; every file it builds goes under ``--scratch``:

    "$PY" -I rust/tools/forge/record.py --scratch "$TMPDIR/forge-record" \
        --config-35b ~/.mtplx/models/<a Qwen4-35B pack>/config.json \
        --out rust/crates/mtplx-forge/tests/fixtures

``--config-35b`` is read only (its quantization keys are dropped in memory).
The script never writes under ``~/.mtplx/models``: each forge build gets
``--model-root`` inside the scratch directory.

What it writes under ``--out``:

- ``pyjson_cases.json`` is not touched (recorded once by hand).
- ``tiny/<layout>/manifest.json``: the synthetic source (config, text assets,
  tensors with file, dtype and shape; integer buffers carry their values).
  ``layout`` is ``hub`` (experts ``[E, 2I, H]``) or ``bmm`` (``[E, H, 2I]``).
- ``tiny/<layout>/source_sha256.json``: sha256 of every source file.
- ``tiny/<layout>/python/``: the Python build's normalized JSON files
  (``dest/*.json``, ``run/*.json``, ``stdout.json``) and ``binaries.json``
  (size and sha256 of every other file), plus the probe, dry-run, inspect,
  cancel and refusal answers.
- ``tiny/hub/python/shards/``: ``convert_body`` with a 256 KiB shard limit.
- ``quantize_golden.json``: ``mx.quantize`` of a fixed bf16 input.
- ``save_order.json`` and ``save_mixed.json``: the data order and bytes of
  ``mx.save_safetensors``.
- ``tree_tiny.json`` and ``tree_35b.json``: the module tree before and after
  the Quality quantization, with mlx-lm's per-module quantization entries.
- ``recipes.json``: ``NAMED_RECIPES`` as ``named_recipe`` returns them.

Normalization: the scratch paths become ``<SOURCE>``, ``<DEST>``, ``<RUN>``,
``<CANCEL>`` and time stamps ``<TIME>``; nothing else is rewritten.

The synthetic tensors come from one generator the Rust tests reimplement:
element ``i`` (row-major) of tensor ``key`` is the bf16 bit pattern drawn from
``splitmix64(fnv1a64(key) + (i + 1) * 0x9E3779B97F4A7C15)``: sign bit 63,
exponent ``118 + (z >> 32) % 9``, mantissa ``(z >> 8) & 0x7F``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

GOLDEN = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1
BRANDED = "Tiny-MTPLX-Optimized-Quality"
SOURCE_DIR = "tiny-src"
ASSETS = {
    "tokenizer_config.json": json.dumps({"model_max_length": 4096}),
    "chat_template.jinja": "{{ messages }}\n",
    "README.md": "tiny\n",
    "tiktoken/vocab.txt": "a\nb\n",
}
NP_DTYPES = {"BF16": np.uint16, "I64": np.int64, "I32": np.int32, "F32": np.float32}


# ----------------------------------------------------------------- generator
def fnv1a64(text: str) -> int:
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 0x100000001B3) & MASK
    return h


def bf16_bits(key: str, count: int) -> np.ndarray:
    seed = np.uint64(fnv1a64(key))
    with np.errstate(over="ignore"):
        z = seed + np.arange(1, count + 1, dtype=np.uint64) * np.uint64(GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    sign = (z >> np.uint64(63)) << np.uint64(15)
    exponent = (np.uint64(118) + (z >> np.uint64(32)) % np.uint64(9)) << np.uint64(7)
    mantissa = (z >> np.uint64(8)) & np.uint64(0x7F)
    return (sign | exponent | mantissa).astype(np.uint16)


# ----------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def dump_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, indent=1) + "\n")


def tiny_text_args():
    from mtplx.models.qwen4_exp import TextArgs

    a = TextArgs(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=8, indexer_compress_ratio=2, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=128, shared_expert_intermediate_size=128,
    )
    a.vocab_size = 128
    a.linear_num_value_heads, a.linear_num_key_heads = 4, 2
    a.linear_key_head_dim = a.linear_value_head_dim = 16
    a.hc_count, a.hc_lowrank = 2, 16
    a.ple_layer_ids, a.ple_embed_dim = [2], 640
    a.heads_per_ngram, a.ngram_vocab_size_base = 2, 7
    a.make_ngram_vocab_size_divisible_by = 4
    return a


def tiny_config() -> dict[str, Any]:
    args = tiny_text_args()
    text = {**asdict(args), "model_type": "qwen4_moe_text", "dtype": "bfloat16",
            "mtp_num_hidden_layers": 1}
    return {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
            "text_config": text, "tie_word_embeddings": False}


# ----------------------------------------------------------------- tiny source
def source_manifest(layout: str) -> dict[str, Any]:
    """Keys, shapes and file of every source tensor, from the Python model."""
    from mtplx.commands import forge_qwen4_exp as lane
    from mtplx.models.qwen4_exp import Model, ModelArgs, Qwen4ExpMTP

    config = tiny_config()
    args = tiny_text_args()
    model = Model(ModelArgs.from_dict(config))
    raw: dict[str, dict[str, Any]] = {}
    experts: dict[str, list[int]] = {}

    def entry(value: Any) -> dict[str, Any]:
        if mx.issubdtype(value.dtype, mx.floating):
            return {"dtype": "BF16", "shape": list(value.shape)}
        dtype = {"int64": "I64", "int32": "I32"}[str(value.dtype).split(".")[-1]]
        return {"dtype": dtype, "shape": list(value.shape),
                "values": [int(v) for v in np.asarray(value).reshape(-1)]}

    for key, value in tree_flatten(model.parameters()):
        if ".switch_mlp." in key:
            experts[key] = list(value.shape)
            continue
        raw_key = key.replace("language_model.model.", "model.language_model.", 1)
        if key == "language_model.lm_head.weight":
            raw_key = "lm_head.weight"
        item = entry(value)
        if key.endswith("ple.conv_weight"):
            raw_key = raw_key.replace("ple.conv_weight", "ple.conv1d.weight")
            item["shape"] = [item["shape"][0], item["shape"][2], item["shape"][1]]
        elif key.endswith("linear_attn.conv1d.weight"):
            item["shape"] = [item["shape"][0], item["shape"][2], item["shape"][1]]
        raw[raw_key] = item

    def packed(prefix: str, raw_prefix: str) -> None:
        e, inter, hidden = experts[f"{prefix}.switch_mlp.gate_proj.weight"]
        if layout == "hub":
            raw[raw_prefix + ".gate_up_proj"] = {"dtype": "BF16", "shape": [e, 2 * inter, hidden]}
            raw[raw_prefix + ".down_proj"] = {"dtype": "BF16", "shape": [e, hidden, inter]}
        else:
            raw[raw_prefix + ".gate_up_proj"] = {"dtype": "BF16", "shape": [e, hidden, 2 * inter]}
            raw[raw_prefix + ".down_proj"] = {"dtype": "BF16", "shape": [e, inter, hidden]}

    for i in range(args.num_hidden_layers):
        packed(f"language_model.model.layers.{i}.mlp", f"model.language_model.layers.{i}.mlp.experts")
    table = model.layers[1].ple.ple_embedding.ngram_embedding
    for i, count in enumerate((table.rows // 2, table.rows - table.rows // 2)):
        raw[lane.NGRAM_KEY.format(layer=1, index=i)] = {"dtype": "BF16", "shape": [count, table.dim]}
    for name, value in tree_flatten(Qwen4ExpMTP(args).parameters()):
        if ".mlp.switch_mlp." in name:
            experts["mtp." + name] = list(value.shape)
            continue
        raw["mtp." + name] = entry(value)
    packed("mtp.layers.0.mlp", "mtp.layers.0.mlp.experts")

    tensors = []
    for j, (key, item) in enumerate(raw.items()):
        tensors.append({"key": key, "file": f"model-{j % 3 + 1:05d}-of-00003.safetensors", **item})
    return {"layout": layout, "config": config, "assets": ASSETS, "tensors": tensors}


def tensor_bytes(item: dict[str, Any]) -> bytes:
    count = int(np.prod(item["shape"], dtype=np.int64))
    if "values" in item:
        return np.asarray(item["values"], dtype=NP_DTYPES[item["dtype"]]).astype("<" + np.dtype(NP_DTYPES[item["dtype"]]).str[1:]).tobytes()
    return bf16_bits(item["key"], count).astype("<u2").tobytes()


def write_source(manifest: dict[str, Any], root: Path) -> None:
    """The plain writer the Rust tests share: keys sorted inside each file,
    a compact header padded with spaces to 8 bytes, no metadata."""
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    files: dict[str, list[dict[str, Any]]] = {}
    for item in manifest["tensors"]:
        files.setdefault(item["file"], []).append(item)
    weight_map: dict[str, str] = {}
    for name in sorted(files):
        header: dict[str, Any] = {}
        blobs = []
        offset = 0
        for item in sorted(files[name], key=lambda t: t["key"]):
            data = tensor_bytes(item)
            header[item["key"]] = {"dtype": item["dtype"], "shape": item["shape"],
                                   "data_offsets": [offset, offset + len(data)]}
            offset += len(data)
            blobs.append(data)
            weight_map[item["key"]] = name
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * ((8 - len(encoded) % 8) % 8)
        with (root / name).open("wb") as handle:
            handle.write(struct.pack("<Q", len(encoded)))
            handle.write(encoded)
            for blob in blobs:
                handle.write(blob)
    write_text(root / "config.json", json.dumps(manifest["config"], indent=2))
    write_text(root / "model.safetensors.index.json",
               json.dumps({"metadata": {}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    for name, text in manifest["assets"].items():
        write_text(root / name, text)


def source_digests(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


# ----------------------------------------------------------------- forge runs
class Normalizer:
    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        # Longest first, so a path never loses a prefix to a shorter one.
        self.pairs = sorted(pairs, key=lambda kv: -len(kv[0]))

    def __call__(self, text: str) -> str:
        for path, label in self.pairs:
            text = text.replace(path, label)
        return re.sub(r'"(forged_at|cancel_requested_at)": "[^"]*"', r'"\1": "<TIME>"', text)


def forge(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "mtplx.cli", "forge", *args], cwd=REPO, env=env,
                          capture_output=True, text=True, check=False)


def answer(proc: subprocess.CompletedProcess, norm: Normalizer) -> dict[str, Any]:
    stderr = [line for line in proc.stderr.splitlines() if line.strip()]
    return {"exit": proc.returncode, "stdout": norm(proc.stdout),
            "stderr_last": norm(stderr[-1]) if stderr else ""}


def record_pack(dest: Path, run: Path, out: Path, norm: Normalizer) -> None:
    binaries: dict[str, Any] = {}
    for path in sorted(dest.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(dest))
        if path.suffix == ".json" and "/" not in rel:
            write_text(out / "dest" / rel, norm(path.read_text(encoding="utf-8")))
        else:
            binaries[rel] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    dump_json(out / "binaries.json", binaries)
    for path in sorted(run.glob("*.json")):
        write_text(out / "run" / path.name, norm(path.read_text(encoding="utf-8")))


def record_layout(layout: str, scratch: Path, fixtures: Path, env: dict[str, str]) -> None:
    manifest = source_manifest(layout)
    base = fixtures / "tiny" / layout
    dump_json(base / "manifest.json", manifest)
    work = scratch / layout
    if work.exists():
        shutil.rmtree(work)
    src = work / SOURCE_DIR
    write_source(manifest, src)
    dump_json(base / "source_sha256.json", source_digests(src))

    root, run_root, cancel = work / "root", work / "runs", work / "cancel"
    dest = root / BRANDED
    norm = Normalizer([(str(dest), "<DEST>"), (str(src), "<SOURCE>"),
                       (str(run_root / "run1"), "<RUN>"), (str(cancel), "<CANCEL>")])
    env = {**env, "MTPLX_FORGE_CANCEL_DIR": str(cancel)}
    py = base / "python"
    if py.exists():
        shutil.rmtree(py)
    build = ["build", "--repo", str(src), "--recipe", "qwen4-optimized-quality",
             "--verification", "streaming", "--model-root", str(root)]
    answers: dict[str, Any] = {
        "probe_json": answer(forge(["probe", str(src), "--json"], env), norm),
        "probe_text": answer(forge(["probe", str(src)], env), norm),
        "dry_run_json": answer(forge([*build, "--dry-run", "--json"], env), norm),
        "dry_run_text": answer(forge([*build, "--dry-run"], env), norm),
    }
    proc = forge([*build, "--out", str(run_root), "--run-id", "run1", "--branded-name", BRANDED,
                  "--json"], env)
    if proc.returncode != 0:
        raise SystemExit(f"python build failed ({layout}): {proc.stderr[-2000:]}")
    # mlx_lm prints "[INFO] Quantized model ..." on stdout before the JSON.
    start = proc.stdout.index("{")
    write_text(py / "stdout.json", norm(proc.stdout[start:]))
    answers["build_stdout_prefix"] = norm(proc.stdout[:start])
    record_pack(dest, run_root / "run1", py, norm)
    answers["inspect_json"] = answer(forge(["inspect", str(dest), "--json"], env), norm)
    answers["inspect_text"] = answer(forge(["inspect", str(dest)], env), norm)
    answers["cancel"] = answer(forge(["cancel", "run2"], env), norm)
    answers["cancelled_build"] = answer(forge([*build, "--out", str(run_root), "--run-id", "run2",
                                               "--branded-name", BRANDED + "-2"], env), norm)
    if layout == "hub":
        answers.update(record_refusals(manifest, work, env))
        record_shards(src, py / "shards")
        dump_json(py / "probes.json", record_probes(src, dest, work / "probes", env))
    dump_json(py / "answers.json", answers)


def record_probes(src: Path, dest: Path, work: Path, env: dict[str, str]) -> dict[str, Any]:
    """`forge probe` on local folders the build lane does not take: Python's
    verdicts for the Rust probe to match. A `None` in a config patch drops the
    key."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    config = json.loads((src / "config.json").read_text())

    def source_with(name: str, patch: dict[str, Any]) -> Path:
        folder = work / name
        shutil.copytree(src, folder)
        patched = {**config, **patch}
        dump_json(folder / "config.json", {k: v for k, v in patched.items() if v is not None})
        return folder

    def pack_copy(name: str) -> Path:
        # The pack's config records the source's absolute path; pin it so the
        # folder's size does not depend on where the scratch directory is.
        folder = work / name
        shutil.copytree(dest, folder)
        for extra in ("mtplx_runtime.json", "streaming_audit.json"):
            (folder / extra).unlink()
        pack_config = json.loads((folder / "config.json").read_text())
        pack_config["mtplx_quality"]["credits"]["base_model"] = "<SOURCE>"
        dump_json(folder / "config.json", pack_config)
        return folder

    cases: dict[str, Path] = {"missing": work / "missing"}
    (work / "empty").mkdir()
    cases["empty"] = work / "empty"
    (work / "config_only").mkdir()
    dump_json(work / "config_only" / "config.json", config)
    cases["config_only"] = work / "config_only"
    (work / "gguf").mkdir()
    (work / "gguf" / "model-Q4_K_M.gguf").write_bytes(b"")
    cases["gguf"] = work / "gguf"
    cases["llama"] = source_with("llama", {"architectures": ["LlamaForCausalLM"],
                                           "model_type": "llama", "text_config": None})
    cases["autoawq"] = source_with("autoawq", {"quantization_config": {
        "quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"}})
    cases["ct_awq"] = source_with("ct_awq", {"quantization_config": {
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"type": "int", "num_bits": 4}}}}})
    cases["ct_nvfp4"] = source_with("ct_nvfp4", {"quantization_config": {
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"type": "float", "num_bits": 4}}}}})
    cases["mlx_pack"] = pack_copy("mlx_pack")
    no_mtp = pack_copy("mlx_pack_no_mtp")
    (no_mtp / "mtp.safetensors").unlink()
    pack_config = json.loads((no_mtp / "config.json").read_text())
    pack_config["mlx_lm_extra_tensors"].pop("mtp_file", None)
    dump_json(no_mtp / "config.json", pack_config)
    cases["mlx_pack_no_mtp"] = no_mtp
    out: dict[str, Any] = {}
    for name, folder in cases.items():
        norm = Normalizer([(str(folder), "<PROBE>")])
        out[name] = {
            "json": answer(forge(["probe", str(folder), "--json"], env), norm),
            "text": answer(forge(["probe", str(folder)], env), norm),
        }
    return out


def record_refusals(manifest: dict[str, Any], work: Path, env: dict[str, str]) -> dict[str, Any]:
    """Sources the Quality build must refuse, each with Python's last stderr line."""
    out: dict[str, Any] = {}
    variants: dict[str, dict[str, Any]] = {}
    no_mtp = copy.deepcopy(manifest)
    no_mtp["tensors"] = [t for t in no_mtp["tensors"] if not t["key"].startswith("mtp.")]
    variants["refuse_no_mtp"] = no_mtp
    quantized = copy.deepcopy(manifest)
    quantized["config"]["quantization"] = {"group_size": 64, "bits": 8}
    variants["refuse_quantized"] = quantized
    f32 = copy.deepcopy(manifest)
    norm_key = "model.language_model.layers.0.linear_attn.norm.weight"
    for item in f32["tensors"]:
        if item["key"] == norm_key:
            item["dtype"] = "F32"
            item["values"] = [1] * int(np.prod(item["shape"]))
    variants["refuse_f32"] = f32
    unknown = copy.deepcopy(manifest)
    unknown["tensors"].append({"key": "model.language_model.layers.0.mystery_proj.weight",
                               "file": unknown["tensors"][0]["file"], "dtype": "BF16",
                               "shape": [8, 64]})
    variants["refuse_unknown_tensor"] = unknown
    recipe_args = {
        "refuse_overridden_recipe": json.dumps({"name": "qwen4-optimized-quality", "body_bits": 8,
                                                "body_group_size": 64, "body_mode": "affine",
                                                "ngram": {"bits": 4, "group_size": 32},
                                                "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": True}),
        "refuse_ngram_layout": json.dumps({"name": "qwen4-optimized-quality", "body_bits": 8,
                                           "body_group_size": 64, "body_mode": "affine",
                                           "ngram": {"bits": 8, "group_size": 64},
                                           "qwen4_mtp_bits": 8, "qwen4_qsa_8bit": True}),
    }
    for name, variant in variants.items():
        src = work / name / SOURCE_DIR
        write_source(variant, src)
        norm = Normalizer([(str(src), "<SOURCE>"), (str(work / name), "<WORK>")])
        proc = forge(["build", "--repo", str(src), "--recipe", "qwen4-optimized-quality",
                      "--verification", "streaming", "--model-root", str(work / name / "root"),
                      "--out", str(work / name / "runs"), "--run-id", "run1",
                      "--branded-name", BRANDED], env)
        out[name] = {"manifest_patch": name, **answer(proc, norm)}
    src = work / SOURCE_DIR
    norm = Normalizer([(str(src), "<SOURCE>")])
    for name, recipe in recipe_args.items():
        proc = forge(["build", "--repo", str(src), "--recipe", recipe, "--verification", "streaming",
                      "--dry-run", "--model-root", str(work / "root-dry")], env)
        out[name] = {"recipe": recipe, **answer(proc, norm)}
    return out


def record_shards(src: Path, out: Path) -> None:
    """convert_body with a 256 KiB shard limit (the CLI always uses 4 GiB)."""
    from mtplx.commands import forge_qwen4_exp as lane

    recipe = lane.named_recipe(lane.QWEN4_QUALITY_RECIPE)
    recipe["module_overrides"] = [{"suffix": s, "bits": 8, "group_size": 64}
                                  for s in lane.QSA_PROJ_SUFFIXES]
    dest = src.parent / "shards"
    if dest.exists():
        shutil.rmtree(dest)
    lane.convert_body(src, dest, recipe=recipe, body_bits=8, body_group=64, body_mode="affine",
                      shard_bytes=256 * 1024, target_dtype="bf16")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(dest.glob("*.safetensors"))}
    dump_json(out / "binaries.json", files)
    write_text(out / "model.safetensors.index.json",
               (dest / "model.safetensors.index.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------- MLX facts
def record_quantize(fixtures: Path) -> None:
    shape = (16, 256)
    weight = mx.array(bf16_bits("golden.quantize", 16 * 256).reshape(shape)).view(mx.bfloat16)
    cases = []
    for bits, group in ((8, 64), (4, 32)):
        q, s, b = mx.quantize(weight, group_size=group, bits=bits)
        mx.eval(q, s, b)
        cases.append({
            "bits": bits, "group_size": group,
            "weight": {"dtype": "U32", "shape": list(q.shape),
                       "sha256": hashlib.sha256(np.asarray(q).astype("<u4").tobytes()).hexdigest()},
            "scales": {"dtype": "BF16", "shape": list(s.shape),
                       "sha256": hashlib.sha256(np.asarray(s.view(mx.uint16)).astype("<u2").tobytes()).hexdigest()},
            "biases": {"dtype": "BF16", "shape": list(b.shape),
                       "sha256": hashlib.sha256(np.asarray(b.view(mx.uint16)).astype("<u2").tobytes()).hexdigest()},
        })
    dump_json(fixtures / "quantize_golden.json", {
        "mlx_version": mx.__version__, "input": {"key": "golden.quantize", "dtype": "BF16",
                                                 "shape": list(shape)},
        "cases": cases})


def record_save(fixtures: Path, scratch: Path, tree_35b: dict[str, Any]) -> None:
    keys = [k for k, _shape, _dtype in tree_35b["post"]]
    path = scratch / "save_order.safetensors"
    mx.save_safetensors(str(path), {k: mx.zeros((1,), dtype=mx.uint8) for k in keys},
                        metadata={"format": "mlx"})
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    by_offset = sorted((v["data_offsets"][0], k) for k, v in header.items() if k != "__metadata__")
    position = {k: i for i, k in enumerate(keys)}
    dump_json(fixtures / "save_order.json", {"insertion": "tree_35b.json post keys",
                                             "file_order": [position[k] for _, k in by_offset]})

    # Mixed dtypes, each array's bytes given so the Rust test can rebuild it.
    arrays = {
        "zeta.bf16": mx.array(bf16_bits("mixed.bf16", 6).reshape(2, 3)).view(mx.bfloat16),
        "alpha.f32": mx.array(np.array([0.5, -1.25, 3.0], dtype=np.float32)),
        "mid.u32": mx.array(np.array([[1, 2], [3, 4294967295]], dtype=np.uint32)),
        "beta.i64": mx.array(np.array([-3, 7], dtype=np.int64)),
        "gamma.u8": mx.array(np.array([9], dtype=np.uint8)),
    }
    path = scratch / "save_mixed.safetensors"
    mx.save_safetensors(str(path), arrays, metadata={"format": "mlx"})
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    dump_json(fixtures / "save_mixed.json", {
        "insertion": [
            {"key": k, "dtype": {"bfloat16": "BF16", "float32": "F32", "uint32": "U32",
                                 "int64": "I64", "uint8": "U8"}[str(v.dtype).split(".")[-1]],
             "shape": list(v.shape),
             "hex": (np.asarray(v.view(mx.uint16)) if v.dtype == mx.bfloat16 else np.asarray(v)).tobytes().hex()}
            for k, v in arrays.items()],
        "metadata": {"format": "mlx"},
        "header": raw[8:8 + size].decode("utf-8"),
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})


def record_tree(config: dict[str, Any]) -> dict[str, Any]:
    from mlx_lm.utils import quantize_model

    from mtplx.commands import forge_qwen4_exp as lane
    from mtplx.models.qwen4_exp import Model, ModelArgs

    config = copy.deepcopy(config)
    for key in ("quantization", "quantization_config", "hadamard", "mtplx_recipe",
                "mlx_lm_extra_tensors", "mtplx_quality", "model_file"):
        config.pop(key, None)
    if lane.ngram_layer(config) is not None:
        config.setdefault("text_config", {})["ngram_sidecar"] = True
    model = Model(ModelArgs.from_dict(config))
    modules = dict(model.named_modules())
    pre = []
    for key, value in tree_flatten(model.parameters()):
        module = modules.get(key.rsplit(".", 1)[0])
        pre.append([key, list(value.shape), str(value.dtype).split(".")[-1],
                    type(module).__name__ if module is not None else None,
                    hasattr(module, "to_quantized")])
    recipe = lane.named_recipe(lane.QWEN4_QUALITY_RECIPE)
    recipe["module_overrides"] = [{"suffix": s, "bits": 8, "group_size": 64}
                                  for s in lane.QSA_PROJ_SUFFIXES]
    model, qconfig = quantize_model(model, config, 64, 8, mode="affine",
                                    quant_predicate=lane.body_rule(model, recipe))
    post = [[k, list(v.shape), str(v.dtype).split(".")[-1]] for k, v in tree_flatten(model.parameters())]
    return {"config": config, "pre": pre, "post": post, "quantization": qconfig["quantization"]}


BODY_MODE_CASES: list[tuple[dict[str, Any], int | None, int | None]] = [
    ({}, None, None),
    ({"body_bits": 8}, None, None),
    ({"body_bits": 4, "body_group_size": 64}, None, None),
    ({"body_bits": 4, "body_group_size": 128}, None, None),
    ({"body_bits": 3}, None, None),
    ({"body_mode": "auto", "body_bits": 4}, None, None),
    ({"body_mode": " Affine ", "body_bits": 4}, None, None),
    ({"body_mode": "hadamard", "body_bits": 4, "body_group_size": 64}, None, None),
    ({"body_mode": "hadamard", "body_bits": 8}, None, None),
    ({"body_mode": "hadamard", "body_bits": 4, "body_group_size": 128}, None, None),
    ({"body_mode": "lut4"}, None, None),
    ({"body_mode": None, "body_bits": None}, None, None),
    ({"body_bits": 4}, 8, 64),
    ({"body_mode": "hadamard"}, 4, 64),
    ({"body_mode": "hadamard", "body_bits": 4}, None, 16),
]


def record_body_modes(fixtures: Path) -> None:
    """`resolve_body_mode` on a table of recipes: the mode, or the error."""
    from mtplx.commands.forge_qwen4_exp import Qwen4ForgeError, resolve_body_mode

    cases = []
    for recipe, bits, group in BODY_MODE_CASES:
        try:
            result = {"mode": resolve_body_mode(recipe, body_bits=bits, body_group=group)}
        except Qwen4ForgeError as error:
            result = {"error": str(error)}
        cases.append({"recipe": recipe, "body_bits": bits, "body_group": group, **result})
    dump_json(fixtures / "body_modes.json", cases)


def record_recipes(fixtures: Path) -> None:
    from mtplx.commands import forge_qwen4_exp as lane

    dump_json(fixtures / "recipes.json", {name: lane.named_recipe(name) for name in lane.NAMED_RECIPES})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config-35b", type=Path, required=True)
    args = parser.parse_args()
    scratch = args.scratch.expanduser().resolve()
    models = Path("~/.mtplx/models").expanduser().resolve()
    if scratch == models or models in scratch.parents:
        raise SystemExit("--scratch must not be under ~/.mtplx/models")
    scratch.mkdir(parents=True, exist_ok=True)
    fixtures = args.out
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    env.pop("MTPLX_FORGE_MODEL_ROOT", None)
    env.pop("MTPLX_MODEL_DIR", None)

    record_recipes(fixtures)
    record_body_modes(fixtures)
    record_quantize(fixtures)
    tree_tiny = record_tree(tiny_config())
    dump_json(fixtures / "tree_tiny.json", tree_tiny)
    tree_35b = record_tree(json.loads(args.config_35b.read_text(encoding="utf-8")))
    dump_json(fixtures / "tree_35b.json", tree_35b)
    record_save(fixtures, scratch, tree_35b)
    for layout in ("hub", "bmm"):
        record_layout(layout, scratch, fixtures, env)
    print(f"recorded under {fixtures} with MLX {mx.__version__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
