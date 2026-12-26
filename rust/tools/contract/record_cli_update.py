#!/usr/bin/env python3
"""Record Python's `mtplx models --update`, `--install-drafter`, `--repair-file`,
the vision shard check of `mtplx pull` and its pull of a stale or edited pack
against a fake Hub.

Every case runs this checkout's `mtplx.cli.main(argv)` in a subprocess, in a
fresh temporary directory `T` that the case's setup fills with tiny fake model
packs (and their `.mtplx-source.json` markers). A fake server on 127.0.0.1
(an `http.server` thread started per case) answers:

- `GET /releases/models.json`: the setup's models manifest;
- `GET /api/models/{owner}/{repo}` and
  `GET /api/models/{owner}/{repo}/revision/{revision}`: the Hub's model info
  (`id`, `sha`, `siblings` with `rfilename`, `size`, `blobId` and `lfs`), as
  `huggingface_hub.HfApi.model_info(files_metadata=True)` reads it;
- `GET /api/models/{owner}/{repo}/tree/{revision}`: the same files as the
  tree route lists them (`mtplx-rs` reads it; Python does not);
- `GET /{owner}/{repo}/resolve/{revision}/{file}`: the file's bytes at that
  revision, or 404 for a file the setup marks broken.

An unknown repo, revision or file answers 404. The run's environment:
`HOME=T`, `MTPLX_APP_SETTINGS_PATH=T/settings.json`, `MTPLX_MODEL_DIR=T/models`,
`HF_ENDPOINT` and `MTPLX_MODELS_MANIFEST_URL` pointing at the fake server,
`HF_HUB_DISABLE_TELEMETRY=1`, and the tokens, proxies, caches and offline
switches removed (`REMOVED_ENV`). Nothing outside `T` and 127.0.0.1 is read,
written or reached.

Each case becomes `rust/crates/mtplx-cli/tests/fixtures/cli/update/<name>.json`
= `{"argv", "exit_code", "stdout", "stderr", "requests", "tree"}`, with `T`
written as `$TMP` and the server's base URL as `$SERVER`:

- `requests` lists every request Python made, in order, as
  `{"method", "path", "query"}`;
- `tree` maps every file and symlink under `T/models` (and `T/extra`) after
  the run to its text (a symlink as `-> target`), a marker's `pulled_at` as
  `$TIME`;
- in `--progress-json` output the timing fields (`rate_bps`, `elapsed_s`,
  `interval_s`) are written as `"$TIME"` so a rerun rewrites the same bytes,
  and in a `--json` pull that went through `snapshot_download` the sizes that
  count its cache (`disk_bytes`, `stale_bytes`) as `"$CACHE_BYTES"`.

`index.json` holds the cases and every setup, so
`rust/crates/mtplx-cli/tests/cli_update.rs` rebuilds the same setups and
serves the same answers to `mtplx-rs`.

`repair_paths.json` is Python's `normalize_repair_files` on a table of
`--repair-file` values: `{"given": [...]}` with the `files` it answers or the
`error` it raises.

Run it from anywhere; it finds the checkout from its own path:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    "$PY" rust/tools/contract/record_cli_update.py [--tmp-root DIR]

Rerunning it rewrites the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "rust" / "crates" / "mtplx-cli" / "tests" / "fixtures" / "cli" / "update"
VENV_PYTHON = Path("~/Library/Application Support/MTPLX/runtime-venv/bin/python").expanduser()
MANIFEST_PATH = "/releases/models.json"

REMOVED_ENV = (
    "MTPLX_CONFIG",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
    "MTPLX_API_KEY",
    "MTPLX_AUTH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "XDG_CACHE_HOME",
    "HF_ENDPOINT",
    "HF_HUB_OFFLINE",
    "MTPLX_OFFLINE",
    "MTPLX_MODELS_MANIFEST_URL",
    "MTPLX_MODELS_DIR",
    "MTPLX_MODEL_DIRS",
    "MTPLX_DISABLE_HF_HOME_REUSE",
    "MTPLX_AUTO_FETCH_DRAFTER",
    "MTPLX_MEMORY_BUDGET",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

SHA_A = "a" * 40
SHA_B = "b" * 40
PULLED_AT = "2026-12-01T00:00:00Z"
# The registered Qwen4 block drafter and its pinned commit
# (`mtplx/model_updates.py`, `_OPTIONAL_DRAFTER_REGISTRY`).
DRAFTER_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFTER_SHA = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
# Timing fields of the pull events: written as "$TIME".
TIMING_KEYS = ("rate_bps", "elapsed_s", "interval_s")

# A pack `inspect_required_pack_files` and `cached_model_is_complete` accept,
# a few bytes per file.
COMPLETE = {
    ".gitattributes": "*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
    "config.json": '{"model_type": "qwen3_5"}\n',
    "tokenizer.json": '{"version": "1.0"}\n',
    "model.safetensors.index.json": '{"weight_map": {"lm_head.weight": "model.safetensors"}}\n',
    "model.safetensors": "weights\n",
    "mtplx_runtime.json": '{"arch_id": "qwen3_5"}\n',
    "mtp.safetensors": "mtp\n",
    "notes.md": "first revision only\n",
}
# Files the Hub stores in LFS (their siblings carry `lfs.sha256`).
LFS = {"model.safetensors", "mtp.safetensors"}


def size_of(text: str) -> int:
    return len(text.encode("utf-8"))


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def blob_id(text: str) -> str:
    """The git blob id of the file's bytes (the Hub's `blobId`)."""
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def siblings(files: dict[str, str]) -> list[dict[str, Any]]:
    """The Hub's `siblings` for `files` (`?blobs=True` shape)."""
    out: list[dict[str, Any]] = []
    for name in sorted(files):
        text = files[name]
        entry: dict[str, Any] = {"rfilename": name, "size": size_of(text), "blobId": blob_id(text)}
        if name in LFS or name.endswith(".safetensors"):
            entry["lfs"] = {"size": size_of(text), "sha256": sha256_of(text), "pointerSize": 134}
        out.append(entry)
    return out


def marker_files(files: dict[str, str]) -> dict[str, dict[str, Any]]:
    """`_query_repo_snapshot`'s per-file map for `files`, as a pull records it."""
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(files):
        text = files[name]
        entry: dict[str, Any] = {"size": size_of(text), "blob_id": blob_id(text)}
        if name in LFS or name.endswith(".safetensors"):
            entry["sha256"] = sha256_of(text)
        out[name] = entry
    return out


def marker(repo_id: str, sha: str, files: dict[str, str]) -> str:
    """`_write_source_marker`'s bytes for a pull of `files` at `sha`."""
    payload = {
        "repo_id": repo_id,
        "revision": sha,
        "resolved_sha": sha,
        "pulled_at": PULLED_AT,
        "engine_version": "3.0.0",
        "files": marker_files(files),
    }
    return json.dumps(payload, sort_keys=True) + "\n"


def pack(folder: str, files: dict[str, str], root: str = "models") -> dict[str, str]:
    return {f"{root}/{folder}/{name}": text for name, text in files.items()}


def tracked(
    folder: str, repo_id: str, sha: str, files: dict[str, str], root: str = "models"
) -> dict[str, str]:
    """A pack pulled at `sha`: its files and its marker."""
    return {
        **pack(folder, files, root),
        f"{root}/{folder}/.mtplx-source.json": marker(repo_id, sha, files),
    }


def with_files(base: dict[str, str], changes: dict[str, str], drop: tuple[str, ...] = ()) -> dict[str, str]:
    """`base` with `changes`' files replaced or added and `drop` removed."""
    merged = {**base, **changes}
    for name in drop:
        merged.pop(name, None)
    return merged


# Version 2: new weights (a new size), a re-published tokenizer of the same
# size, a new MTP head, a new file, and `notes.md` gone.
COMPLETE_V2 = with_files(
    COMPLETE,
    {
        "model.safetensors": "weights v2\n",
        "tokenizer.json": '{"version": "2.0"}\n',
        "mtp.safetensors": "mtp v2\n",
        "generation_config.json": '{"temperature": 0.7}\n',
    },
    drop=("notes.md",),
)
QWEN4 = with_files(COMPLETE, {"config.json": '{"model_type": "qwen4_moe"}\n'})
QWEN4_V2 = with_files(COMPLETE_V2, {"config.json": '{"model_type": "qwen4_moe"}\n'})
def tiny_safetensors(tensor: str) -> str:
    """A whole safetensors file of one 4-byte tensor, as text: Python reads a
    drafter's header before it accepts it. The header is shorter than 128
    bytes, so its length prefix is one ASCII character and seven NULs."""
    header = json.dumps({tensor: {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}, separators=(",", ":"))
    assert len(header) < 128
    return chr(len(header)) + "\0" * 7 + header + "data"


DRAFTER = {
    "config.json": '{"model_type": "dflash2", "block_size": 16}\n',
    "model.safetensors": tiny_safetensors("w"),
}
# Drafters Python refuses: weights without a safetensors header, a
# `config.json` that is not an object, and an index naming a tensor its shard
# does not hold.
BAD_WEIGHTS = with_files(DRAFTER, {"model.safetensors": "drafter weights\n"})
BAD_CONFIG = with_files(DRAFTER, {"config.json": "[]\n"})
BAD_INDEX = with_files(
    DRAFTER, {"model.safetensors.index.json": '{"weight_map": {"absent": "model.safetensors"}}\n'}
)


def local_drafter(files: dict[str, str]) -> dict[str, str]:
    return {f"block_drafter/{name}": text for name, text in files.items()}


LOCAL_DRAFTER = local_drafter(DRAFTER)


def hub_repo(main: str, revisions: dict[str, dict[str, str]]) -> dict[str, Any]:
    return {
        "main": main,
        "revisions": {sha: siblings(files) for sha, files in revisions.items()},
        "contents": {sha: files for sha, files in revisions.items()},
    }


STALE_HUB = hub_repo(SHA_B, {SHA_A: COMPLETE, SHA_B: COMPLETE_V2})
CURRENT_HUB = hub_repo(SHA_A, {SHA_A: COMPLETE})


def setup(
    files: dict[str, str],
    manifest_models: dict[str, Any],
    hub: dict[str, Any],
    *,
    symlinks: dict[str, str] | None = None,
    broken: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "files": files,
        "symlinks": symlinks or {},
        "manifest": {"schema": 1, "models": manifest_models},
        "manifest_status": 200,
        "hub": hub,
        # `{repo}/{file}` keys whose resolve route answers 404.
        "broken": broken or [],
    }


def setup_current() -> dict[str, Any]:
    return setup(
        tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE),
        {"Owner/Current": {"revision": SHA_A}},
        {"Owner/Current": CURRENT_HUB},
    )


def setup_stale(broken: list[str] | None = None) -> dict[str, Any]:
    files = tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE)
    files.update(tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE))
    return setup(
        files,
        {"Owner/Stale": {"revision": SHA_B}, "Owner/Current": {"revision": SHA_A}},
        {"Owner/Stale": STALE_HUB, "Owner/Current": CURRENT_HUB},
        symlinks={"models/Linked--Stale": "Owner--Stale"},
        broken=broken,
    )


def setup_mixed() -> dict[str, Any]:
    """A stale and a current pack in the primary root, a stale one in a search root."""
    files = tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE)
    files.update(tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE))
    files.update(tracked("Owner--Elsewhere", "Owner/Elsewhere", SHA_A, COMPLETE, root="extra"))
    return setup(
        files,
        {
            "Owner/Stale": {"revision": SHA_B},
            "Owner/Current": {"revision": SHA_A},
            "Owner/Elsewhere": {"revision": SHA_B},
        },
        {"Owner/Stale": STALE_HUB, "Owner/Current": CURRENT_HUB, "Owner/Elsewhere": STALE_HUB},
    )


def setup_search_only() -> dict[str, Any]:
    """The only stale pack lives in a read-only search root."""
    files = tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE)
    files.update(tracked("Owner--Elsewhere", "Owner/Elsewhere", SHA_A, COMPLETE, root="extra"))
    return setup(
        files,
        {"Owner/Current": {"revision": SHA_A}, "Owner/Elsewhere": {"revision": SHA_B}},
        {"Owner/Current": CURRENT_HUB, "Owner/Elsewhere": STALE_HUB},
    )


def setup_engine() -> dict[str, Any]:
    return setup(
        tracked("Owner--Future", "Owner/Future", SHA_A, COMPLETE),
        {"Owner/Future": {"revision": SHA_B, "min_engine_version": "9.1.0"}},
        {"Owner/Future": STALE_HUB},
    )


def setup_leftovers() -> dict[str, Any]:
    """An update killed mid-way left `.stale` copies behind."""
    files = tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE)
    # The original is missing: the copy is it.
    del files["models/Owner--Stale/model.safetensors"]
    files["models/Owner--Stale/model.safetensors.stale"] = COMPLETE["model.safetensors"]
    # The original is back: the copy is superseded.
    files["models/Owner--Stale/mtp.safetensors.stale"] = "old mtp\n"
    return setup(files, {"Owner/Stale": {"revision": SHA_B}}, {"Owner/Stale": STALE_HUB})


def setup_backup() -> dict[str, Any]:
    """A swap was killed after the pack moved aside: only the backup is left."""
    files = {
        path.replace("models/Owner--Stale/", "models/.Owner--Stale.update-backup/", 1): text
        for path, text in tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE).items()
    }
    return setup(files, {"Owner/Stale": {"revision": SHA_B}}, {"Owner/Stale": STALE_HUB})


def setup_sidecar() -> dict[str, Any]:
    """A stale Qwen4 pack with its block drafter installed beside the trunk."""
    files = tracked("Owner--Qwen4-35B-A3B-Old", "Owner/Qwen4-35B-A3B-Old", SHA_A, QWEN4)
    files.update(pack("Owner--Qwen4-35B-A3B-Old", LOCAL_DRAFTER))
    return setup(
        files,
        {"Owner/Qwen4-35B-A3B-Old": {"revision": SHA_B}},
        {"Owner/Qwen4-35B-A3B-Old": hub_repo(SHA_B, {SHA_A: QWEN4, SHA_B: QWEN4_V2})},
    )


def setup_bare() -> dict[str, Any]:
    """A forge-style pack under the bare repo name, with a pull marker."""
    files = tracked("Stale", "Owner/Stale", SHA_A, COMPLETE)
    return setup(files, {"Owner/Stale": {"revision": SHA_B}}, {"Owner/Stale": STALE_HUB})


def setup_misnamed() -> dict[str, Any]:
    """Another build under the bare name of a catalog pack: the update must
    leave it alone and fetch the pack beside it."""
    repo_id = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
    body = '{"model_type": "qwen3_5", "quantization": {"bits": %d}}\n'
    published = with_files(COMPLETE, {"config.json": body % 6})
    return setup(
        pack(repo_id.split("/")[1], with_files(COMPLETE, {"config.json": body % 5})),
        {repo_id: {"revision": SHA_A}},
        {repo_id: hub_repo(SHA_A, {SHA_A: published})},
    )


def setup_unmanifested() -> dict[str, Any]:
    """The manifest does not name the pack: the Hub's default branch decides."""
    files = tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE)
    return setup(files, {}, {"Owner/Stale": STALE_HUB})


def setup_damaged(*, broken: list[str] | None = None, offline: bool = False) -> dict[str, Any]:
    """A current pack whose weights are damaged at their published size, with
    a file of the user's own in it."""
    files = tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE)
    files["models/Owner--Current/model.safetensors"] = "WEIGHTS\n"
    files["models/Owner--Current/local.txt"] = "mine\n"
    return setup(
        files,
        {"Owner/Current": {"revision": SHA_A}},
        {} if offline else {"Owner/Current": CURRENT_HUB},
        broken=broken,
    )


def setup_damaged_stale() -> dict[str, Any]:
    """A stale pack with a damaged file the new revision does not change."""
    files = tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE)
    files["models/Owner--Stale/config.json"] = '{"model_type": "QWEN3_5"}\n'
    return setup(files, {"Owner/Stale": {"revision": SHA_B}}, {"Owner/Stale": STALE_HUB})


def setup_edited() -> dict[str, Any]:
    """A current pack with a plain file the user edited at its published size."""
    files = tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE)
    files["models/Owner--Current/config.json"] = '{"model_type": "QWEN3_5"}\n'
    return setup(files, {"Owner/Current": {"revision": SHA_A}}, {"Owner/Current": CURRENT_HUB})


def setup_vision(repo_id: str, changes: dict[str, str]) -> dict[str, Any]:
    """A complete pack without a pull marker, `changes` its files that are not
    the published ones (all of the published size)."""
    published = with_files(
        COMPLETE,
        {"model-vision.safetensors": "vision v2\n", "target/model-vision.safetensors": "target v2\n"},
    )
    return setup(
        pack(repo_id.replace("/", "--"), with_files(published, changes)),
        {repo_id: {"revision": SHA_A}},
        {repo_id: hub_repo(SHA_A, {SHA_A: published})},
    )


def setup_drafter(
    broken: list[str] | None = None, published: dict[str, str] = DRAFTER
) -> dict[str, Any]:
    files = tracked("Owner--Qwen4-35B-A3B-Test", "Owner/Qwen4-35B-A3B-Test", SHA_A, QWEN4)
    files.update(tracked("Owner--Plain", "Owner/Plain", SHA_A, COMPLETE))
    files.update(tracked("Owner--Qwen4-35B-A3B-Done", "Owner/Qwen4-35B-A3B-Done", SHA_A, QWEN4))
    files.update(pack("Owner--Qwen4-35B-A3B-Done", LOCAL_DRAFTER))
    files.update(tracked("Owner--Qwen4-35B-A3B-Damaged", "Owner/Qwen4-35B-A3B-Damaged", SHA_A, QWEN4))
    files.update(pack("Owner--Qwen4-35B-A3B-Damaged", local_drafter(BAD_WEIGHTS)))
    files["models/not-a-pack.txt"] = "a plain file\n"
    return setup(
        files,
        {"Owner/Qwen4-35B-A3B-Test": {"revision": SHA_A}},
        {DRAFTER_REPO: hub_repo(DRAFTER_SHA, {DRAFTER_SHA: published})},
        symlinks={"models/Linked--Qwen4": "Owner--Qwen4-35B-A3B-Test"},
        broken=broken,
    )


SETUPS: dict[str, dict[str, Any]] = {
    "current": setup_current(),
    "stale": setup_stale(),
    "stale_broken": setup_stale(broken=["Owner/Stale/tokenizer.json"]),
    "mixed": setup_mixed(),
    "search_only": setup_search_only(),
    "engine": setup_engine(),
    "leftovers": setup_leftovers(),
    "backup": setup_backup(),
    "sidecar": setup_sidecar(),
    "bare": setup_bare(),
    "misnamed": setup_misnamed(),
    "unmanifested": setup_unmanifested(),
    "absent": setup({}, {"Owner/Current": {"revision": SHA_A}}, {"Owner/Current": CURRENT_HUB}),
    "damaged": setup_damaged(),
    "damaged_broken": setup_damaged(broken=["Owner/Current/model.safetensors"]),
    "damaged_offline": setup_damaged(offline=True),
    "damaged_stale": setup_damaged_stale(),
    "edited": setup_edited(),
    "vision_root": setup_vision("Youssofal/Vision-Pack", {"model-vision.safetensors": "vision v1\n"}),
    "vision_target": setup_vision("Youssofal/Vision-Pack", {"target/model-vision.safetensors": "target v1\n"}),
    "vision_same": setup_vision("Youssofal/Vision-Pack", {}),
    "vision_other_owner": setup_vision("Owner/Vision-Pack", {"model-vision.safetensors": "vision v1\n"}),
    "unmarked_plain": setup_vision("Owner/Vision-Pack", {"tokenizer.json": '{"version": "0.9"}\n'}),
    "drafter": setup_drafter(),
    "drafter_broken": setup_drafter(broken=[f"{DRAFTER_REPO}/model.safetensors"]),
    "drafter_bad_weights": setup_drafter(published=BAD_WEIGHTS),
    "drafter_bad_config": setup_drafter(published=BAD_CONFIG),
    "drafter_bad_index": setup_drafter(published=BAD_INDEX),
}

QWEN4_DIR = "$TMP/models/Owner--Qwen4-35B-A3B-Test"
LEGACY_REPO = "Youssofal/Vision-Pack"


def output_modes(name: str, setup_name: str, argv: list[str]) -> list[tuple[str, str, list[str]]]:
    """The case in text, `--json` and `--progress-json`."""
    return [
        (f"{name}_text", setup_name, argv),
        (f"{name}_json", setup_name, [*argv, "--json"]),
        (f"{name}_progress", setup_name, [*argv, "--progress-json"]),
    ]


# `--repair-file`, on `models --update` and on `pull`.
REPAIR_CASES = [
    # A damaged file of the size and revision the Hub publishes.
    *output_modes(
        "repair", "damaged", ["models", "--update", "Owner/Current", "--repair-file", "model.safetensors"]
    ),
    # Two files, one of them spelled three ways.
    (
        "repair_two_progress",
        "damaged",
        [
            "models",
            "--update",
            "Owner/Current",
            "--repair-file",
            "./model.safetensors",
            "--repair-file",
            "config.json",
            "--repair-file",
            " model.safetensors ",
            "--progress-json",
        ],
    ),
    # Together with a published update.
    (
        "repair_stale_progress",
        "damaged_stale",
        ["models", "--update", "Owner/Stale", "--repair-file", "config.json", "--progress-json"],
    ),
    # The pack named twice is one pack.
    (
        "repair_twice_named_json",
        "damaged",
        ["models", "--update", "Owner/Current", "Owner/Current", "--repair-file", "model.safetensors", "--json"],
    ),
    # Nothing installed: a whole pull.
    (
        "repair_absent_progress",
        "absent",
        ["models", "--update", "Owner/Current", "--repair-file", "model.safetensors", "--progress-json"],
    ),
    (
        "repair_absent_unpublished_json",
        "absent",
        ["models", "--update", "Owner/Current", "--repair-file", "nope.bin", "--json"],
    ),
    # Failures leave the pack as it was.
    *output_modes(
        "repair_unpublished",
        "damaged",
        [
            "models",
            "--update",
            "Owner/Current",
            "--repair-file",
            "local.txt",
            "--repair-file",
            "model.safetensors",
            "--repair-file",
            "nope.bin",
        ],
    ),
    *output_modes(
        "repair_offline",
        "damaged_offline",
        ["models", "--update", "Owner/Current", "--repair-file", "model.safetensors"],
    ),
    *output_modes(
        "repair_broken",
        "damaged_broken",
        ["models", "--update", "Owner/Current", "--repair-file", "model.safetensors"],
    ),
    # Refusals, before any request. A bad path comes before the pack count.
    *output_modes(
        "repair_bad_path", "damaged", ["models", "--update", "Owner/Current", "Owner/Other", "--repair-file", "../x"]
    ),
    *output_modes(
        "repair_two_packs",
        "damaged",
        ["models", "--update", "Owner/Current", "Owner/Other", "--repair-file", "model.safetensors"],
    ),
    ("repair_every_pack_text", "damaged", ["models", "--update", "--repair-file", "model.safetensors"]),
    *output_modes("repair_without_update", "damaged", ["models", "--repair-file", "../x"]),
    ("repair_with_check_text", "damaged", ["models", "--check", "--repair-file", "model.safetensors"]),
    ("repair_with_list_text", "damaged", ["models", "--repair-file", "model.safetensors", "list"]),
    # `pull`.
    *output_modes("pull_repair", "damaged", ["pull", "Owner/Current", "--repair-file", "model.safetensors"]),
    (
        "pull_repair_two_json",
        "damaged",
        [
            "pull",
            "Owner/Current",
            "--repair-file",
            "./model.safetensors",
            "--repair-file",
            "config.json",
            "--json",
        ],
    ),
    (
        "pull_repair_absent_progress",
        "absent",
        ["pull", "Owner/Current", "--repair-file", "model.safetensors", "--progress-json"],
    ),
    *output_modes(
        "pull_repair_unpublished",
        "damaged",
        ["pull", "Owner/Current", "--repair-file", "local.txt", "--repair-file", "nope.bin"],
    ),
    (
        "pull_repair_unpublished_revision_json",
        "damaged",
        ["pull", "Owner/Current", "--revision", SHA_A, "--repair-file", "nope.bin", "--json"],
    ),
    (
        "pull_repair_offline_progress",
        "damaged_offline",
        ["pull", "Owner/Current", "--repair-file", "model.safetensors", "--progress-json"],
    ),
    *output_modes(
        "pull_repair_broken", "damaged_broken", ["pull", "Owner/Current", "--repair-file", "model.safetensors"]
    ),
    *output_modes("pull_repair_bad_path", "damaged", ["pull", "Owner/Current", "--repair-file", "/etc/passwd"]),
]

# A pack without a pull marker is reused as it is, except that a `Youssofal/`
# one syncs when a vision shard is not the published one.
VISION_CASES = [
    ("pull_vision_root_text", "vision_root", ["pull", LEGACY_REPO]),
    ("pull_vision_root_progress", "vision_root", ["pull", LEGACY_REPO, "--progress-json"]),
    ("pull_vision_target_progress", "vision_target", ["pull", LEGACY_REPO, "--progress-json"]),
    ("pull_vision_same_progress", "vision_same", ["pull", LEGACY_REPO, "--progress-json"]),
    ("pull_vision_other_owner_progress", "vision_other_owner", ["pull", "Owner/Vision-Pack", "--progress-json"]),
    ("update_vision_progress", "vision_root", ["models", "--update", LEGACY_REPO, "--progress-json"]),
]

# `pull` of a pack its marker says is stale: `tokenizer.json` was published
# again at the same size. In `damaged_stale` the user edited `config.json` at
# its size, which the new revision does not change; in `edited` the pack is
# current.
STALE_CASES = [
    *output_modes("pull_stale", "stale", ["pull", "Owner/Stale"]),
    *output_modes("pull_stale_edited", "damaged_stale", ["pull", "Owner/Stale"]),
    *output_modes("pull_edited", "edited", ["pull", "Owner/Current"]),
    # The new revision fails at `tokenizer.json`: what the pack holds then.
    *output_modes("pull_stale_broken", "stale_broken", ["pull", "Owner/Stale"]),
    # No marker: nothing says what the plain file is.
    ("pull_unmarked_plain_progress", "unmarked_plain", ["pull", "Owner/Vision-Pack", "--progress-json"]),
    # An update of the pack with the edited file.
    *output_modes("update_edited", "damaged_stale", ["models", "--update", "Owner/Stale"]),
]

# `--repair-file` values for `normalize_repair_files`.
REPAIR_PATHS = [
    [],
    ["model.safetensors"],
    ["target/model.safetensors", "config.json"],
    ["b", "a", "b"],
    ["./a//b/./c", "a/b/c"],
    [" a.bin\t", "\u2003a.bin", "a.bin\x1f"],
    ["...", "a..b", ".hidden"],
    ["ab:c", ":x"],
    ["it's.bin"],
    [""],
    ["  "],
    ["a", ""],
    ["a\x00b"],
    ["a\\b"],
    ["it's\\bad"],
    ["/etc/passwd"],
    [" /etc/passwd "],
    ["~/x"],
    ["~x"],
    ["a/"],
    ["./"],
    ["C:/x"],
    ["c:x"],
    ["1:x"],
    ["\u00e9:x"],
    [".."],
    ["../x"],
    ["a/../b"],
    ["a/.."],
    ["."],
    ["./."],
    ["good.bin", "../bad.bin", "/worse.bin"],
]

# (name, setup, argv); `$TMP` in argv is the case's temporary directory.
CASES = [
    # --update: nothing to do, in each output mode.
    ("update_none_text", "current", ["models", "--update"]),
    ("update_none_json", "current", ["models", "--update", "--json"]),
    ("update_none_progress", "current", ["models", "--update", "--progress-json"]),
    ("update_search_only_text", "search_only", ["models", "--update", "--model-search-dir", "$TMP/extra"]),
    # A stale pack: the delta lands, in each output mode.
    ("update_stale_json", "stale", ["models", "--update", "Owner/Stale", "--json"]),
    ("update_stale_text", "stale", ["models", "--update", "Owner/Stale"]),
    ("update_stale_progress", "stale", ["models", "--update", "Owner/Stale", "--progress-json"]),
    ("update_all_json", "mixed", ["models", "--update", "--json", "--model-search-dir", "$TMP/extra"]),
    ("update_all_progress", "mixed", ["models", "--update", "--progress-json"]),
    ("update_current_json", "current", ["models", "--update", "Owner/Current", "--json"]),
    ("update_current_progress", "current", ["models", "--update", "Owner/Current", "--progress-json"]),
    ("update_twice_named_json", "stale", ["models", "--update", "Owner/Stale", "Owner/Stale", "--json"]),
    # --installed-path.
    (
        "update_installed_path_json",
        "stale",
        ["models", "--update", "Owner/Stale", "--installed-path", "$TMP/models/Owner--Stale", "--json"],
    ),
    (
        "update_installed_path_two_text",
        "stale",
        ["models", "--update", "Owner/Stale", "Owner/Current", "--installed-path", "$TMP/models/Owner--Stale"],
    ),
    (
        "update_installed_path_two_progress",
        "stale",
        [
            "models",
            "--update",
            "Owner/Stale",
            "Owner/Current",
            "--installed-path",
            "$TMP/models/Owner--Stale",
            "--progress-json",
        ],
    ),
    (
        "update_installed_path_mismatch_json",
        "stale",
        ["models", "--update", "Owner/Current", "--installed-path", "$TMP/models/Owner--Stale", "--json"],
    ),
    (
        "update_installed_path_outside_text",
        "mixed",
        ["models", "--update", "Owner/Elsewhere", "--installed-path", "$TMP/extra/Owner--Elsewhere"],
    ),
    (
        "update_installed_path_missing_json",
        "stale",
        ["models", "--update", "Owner/Nope", "--installed-path", "$TMP/models/Owner--Nope", "--json"],
    ),
    (
        "update_installed_path_symlink_progress",
        "stale",
        ["models", "--update", "Owner/Stale", "--installed-path", "$TMP/models/Linked--Stale", "--progress-json"],
    ),
    # Refusals and failures.
    ("update_unknown_json", "stale", ["models", "--update", "Owner/Unknown", "--json"]),
    ("update_unknown_progress", "stale", ["models", "--update", "Owner/Unknown", "--progress-json"]),
    ("update_engine_text", "engine", ["models", "--update", "Owner/Future"]),
    ("update_engine_json", "engine", ["models", "--update", "Owner/Future", "--json"]),
    ("update_broken_progress", "stale_broken", ["models", "--update", "Owner/Stale", "--progress-json"]),
    ("update_broken_json", "stale_broken", ["models", "--update", "Owner/Stale", "--json"]),
    ("update_broken_text", "stale_broken", ["models", "--update", "Owner/Stale"]),
    # Recovery and layouts.
    ("update_leftovers_json", "leftovers", ["models", "--update", "Owner/Stale", "--json"]),
    ("update_backup_json", "backup", ["models", "--update", "Owner/Stale", "--json"]),
    ("update_sidecar_json", "sidecar", ["models", "--update", "Owner/Qwen4-35B-A3B-Old", "--json"]),
    ("update_bare_json", "bare", ["models", "--update", "Owner/Stale", "--json"]),
    (
        "update_misnamed_json",
        "misnamed",
        ["models", "--update", "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2", "--json"],
    ),
    ("update_unmanifested_json", "unmanifested", ["models", "--update", "Owner/Stale", "--json"]),
    # --install-drafter: the plan.
    ("drafter_dry_text", "drafter", ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--dry-run"]),
    (
        "drafter_dry_json",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--dry-run", "--json"],
    ),
    ("drafter_dry_dir_json", "drafter", ["models", "--install-drafter", QWEN4_DIR, "--dry-run", "--json"]),
    (
        "drafter_dry_progress",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--dry-run", "--progress-json"],
    ),
    (
        "drafter_dry_installed_text",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Done", "--dry-run"],
    ),
    # --install-drafter: the install.
    ("drafter_install_json", "drafter", ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--json"]),
    ("drafter_install_text", "drafter", ["models", "--install-drafter", QWEN4_DIR]),
    (
        "drafter_install_progress",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--progress-json"],
    ),
    (
        "drafter_reinstall_json",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Done", "--json"],
    ),
    # --install-drafter over a damaged drafter: it does not count as
    # installed, and the install replaces it.
    (
        "drafter_dry_damaged_json",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Damaged", "--dry-run", "--json"],
    ),
    (
        "drafter_repair_json",
        "drafter",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Damaged", "--json"],
    ),
    # --install-drafter: refusals and failures.
    ("drafter_not_cached_text", "drafter", ["models", "--install-drafter", "Owner/Nope"]),
    ("drafter_not_cached_json", "drafter", ["models", "--install-drafter", "Owner/Nope", "--json"]),
    ("drafter_no_drafter_json", "drafter", ["models", "--install-drafter", "Owner/Plain", "--json"]),
    (
        "drafter_file_target_progress",
        "drafter",
        ["models", "--install-drafter", "$TMP/models/not-a-pack.txt", "--progress-json"],
    ),
    (
        "drafter_symlink_target_text",
        "drafter",
        ["models", "--install-drafter", "$TMP/models/Linked--Qwen4"],
    ),
    ("drafter_empty_target_json", "drafter", ["models", "--install-drafter", " ", "--json"]),
    (
        "drafter_broken_progress",
        "drafter_broken",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--progress-json"],
    ),
    (
        "drafter_broken_json",
        "drafter_broken",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--json"],
    ),
    # --install-drafter: the published drafter is refused once downloaded, and
    # an installed one stays as it was.
    ("drafter_bad_weights_text", "drafter_bad_weights", ["models", "--install-drafter", QWEN4_DIR]),
    (
        "drafter_bad_weights_json",
        "drafter_bad_weights",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--json"],
    ),
    (
        "drafter_bad_weights_progress",
        "drafter_bad_weights",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Test", "--progress-json"],
    ),
    (
        "drafter_bad_config_json",
        "drafter_bad_config",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Done", "--json"],
    ),
    (
        "drafter_bad_index_json",
        "drafter_bad_index",
        ["models", "--install-drafter", "Owner/Qwen4-35B-A3B-Done", "--json"],
    ),
    *REPAIR_CASES,
    *VISION_CASES,
    *STALE_CASES,
]

CLI = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import mtplx, mtplx.cli\n"
    "assert mtplx.__file__.startswith(sys.argv[1]), mtplx.__file__\n"
    "sys.exit(mtplx.cli.main(sys.argv[2:]))\n"
)
# Reads the table from stdin, writes Python's answers to stdout.
NORMALIZE = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from mtplx.hf_loader import normalize_repair_files\n"
    "rows = []\n"
    "for given in json.load(sys.stdin):\n"
    "    try:\n"
    "        rows.append({'given': given, 'files': list(normalize_repair_files(given))})\n"
    "    except ValueError as error:\n"
    "        rows.append({'given': given, 'error': str(error)})\n"
    "json.dump(rows, sys.stdout)\n"
)


class FakeServer:
    """The manifest and the Hub's model-info, tree and resolve routes, with a request log."""

    def __init__(self, setup: dict[str, Any]) -> None:
        self.setup = setup
        self.requests: list[dict[str, str]] = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _serve(self, with_body: bool) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                server.requests.append({"method": self.command, "path": parsed.path, "query": parsed.query})
                status, body, headers = server.answer(parsed.path)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if with_body:
                    self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 (http.server's name)
                self._serve(True)

            def do_HEAD(self) -> None:  # noqa: N802 (http.server's name)
                self._serve(False)

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def revision(self, repo: dict[str, Any], revision: str) -> str | None:
        sha = repo["main"] if revision == "main" else revision
        return sha if sha in repo["revisions"] else None

    def answer(self, path: str) -> tuple[int, bytes, dict[str, str]]:
        as_json = {"Content-Type": "application/json"}
        missing = (404, b'{"error": "Repository not found"}', as_json)
        if path == MANIFEST_PATH:
            return self.setup["manifest_status"], json.dumps(self.setup["manifest"]).encode(), as_json
        parts = [urllib.parse.unquote(part) for part in path.split("/") if part]
        if len(parts) >= 4 and parts[:2] == ["api", "models"]:
            repo_id = f"{parts[2]}/{parts[3]}"
            repo = self.setup["hub"].get(repo_id)
            if repo is None:
                return missing
            if len(parts) in (4, 6) and (len(parts) == 4 or parts[4] == "revision"):
                sha = self.revision(repo, parts[5] if len(parts) == 6 else "main")
                if sha is None:
                    return missing
                info = {"id": repo_id, "sha": sha, "siblings": repo["revisions"][sha]}
                return 200, json.dumps(info).encode(), as_json
            if len(parts) == 6 and parts[4] == "tree":
                sha = self.revision(repo, parts[5])
                if sha is None:
                    return missing
                entries = []
                for sibling in repo["revisions"][sha]:
                    entry = {
                        "type": "file",
                        "path": sibling["rfilename"],
                        "size": sibling["size"],
                        "oid": sibling["blobId"],
                    }
                    if "lfs" in sibling:
                        entry["lfs"] = {
                            "oid": sibling["lfs"]["sha256"],
                            "size": sibling["lfs"]["size"],
                            "pointerSize": sibling["lfs"]["pointerSize"],
                        }
                    entries.append(entry)
                return 200, json.dumps(entries).encode(), as_json
            return missing
        if len(parts) >= 5 and parts[2] == "resolve":
            repo_id = f"{parts[0]}/{parts[1]}"
            repo = self.setup["hub"].get(repo_id)
            sha = self.revision(repo, parts[3]) if repo is not None else None
            if sha is None:
                return missing
            name = "/".join(parts[4:])
            entry_missing = (404, b'{"error": "Entry not found"}', as_json)
            if f"{repo_id}/{name}" in self.setup["broken"]:
                return entry_missing
            sibling = next((s for s in repo["revisions"][sha] if s["rfilename"] == name), None)
            content = repo["contents"][sha].get(name)
            if sibling is None or content is None:
                return entry_missing
            # The headers `huggingface_hub.get_hf_file_metadata` reads.
            headers = {
                "Content-Type": "application/octet-stream",
                "X-Repo-Commit": sha,
                "ETag": f'"{sibling["blobId"]}"',
            }
            if "lfs" in sibling:
                headers["X-Linked-Etag"] = f'"{sibling["lfs"]["sha256"]}"'
                headers["X-Linked-Size"] = str(sibling["lfs"]["size"])
            return 200, content.encode("utf-8"), headers
        return missing


def build(tmp: Path, setup: dict[str, Any]) -> None:
    for rel, text in setup["files"].items():
        path = tmp / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for rel, target in setup["symlinks"].items():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, tmp / rel)


PULLED_AT_RE = re.compile(r'"pulled_at": "[^"]*"')
# `huggingface_hub.snapshot_download`'s tqdm bar on stderr (Python's `--json`
# update path): its rates and counts vary run to run.
TQDM_RE = re.compile(r"Fetching (\d+) files:[^\n]*")
# A failure's seconds since the last byte, in a pretty `--json` document.
ELAPSED_RE = re.compile(r'("elapsed_since_last_bytes_s": )-?[0-9][0-9.e+-]*')
# The sizes in a pretty `--json` pull that count `huggingface_hub`'s download
# cache, whose timestamps vary in length.
CACHE_BYTES_RE = re.compile(r'("(?:disk|stale)_bytes": )[0-9]+')
# `huggingface_hub`'s download cache inside a `local_dir` (Python's `--json`
# update path): its metadata holds timestamps.
HF_LOCAL_CACHE = "/.cache/huggingface/"


def snapshot(tmp: Path) -> dict[str, str]:
    """Every file and symlink under `models` and `extra`, by its path in `tmp`."""
    out: dict[str, str] = {}
    for top in ("models", "extra"):
        base = tmp / top
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(tmp).as_posix()
            if path.is_symlink():
                out[rel] = "-> " + os.readlink(path)
            elif HF_LOCAL_CACHE in f"/{rel}" and path.is_file():
                out[rel] = "$HF_CACHE"
            elif path.is_file():
                text = path.read_bytes().decode("utf-8", errors="replace")
                out[rel] = PULLED_AT_RE.sub('"pulled_at": "$TIME"', text)
    return out


def scrub_events(stdout: str) -> str:
    """`--progress-json` lines with their timing fields as `"$TIME"`."""
    lines = []
    for line in stdout.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                event = json.loads(stripped)
            except ValueError:
                lines.append(line)
                continue
            if isinstance(event, dict) and "event" in event:
                for key in TIMING_KEYS:
                    if key in event:
                        event[key] = "$TIME"
                if isinstance(event.get("elapsed_since_last_bytes_s"), (int, float)):
                    event["elapsed_since_last_bytes_s"] = "$TIME"
                lines.append(json.dumps(event, sort_keys=True) + "\n")
                continue
        lines.append(line)
    return "".join(lines)


def scrub_stdout(stdout: str, argv: list[str]) -> str:
    """Python's stdout without what varies run to run: the timing fields,
    and the rich progress bar's line (`downloading  ...`) as `$PROGRESS`."""
    if "--progress-json" in argv:
        return scrub_events(stdout)
    lines = []
    for line in stdout.splitlines(keepends=True):
        lines.append("$PROGRESS\n" if line.startswith("downloading  ") else line)
    return ELAPSED_RE.sub(r'\1"$TIME"', "".join(lines))


def used_snapshot_download(requests: list[dict[str, str]]) -> bool:
    """Whether `snapshot_download` ran: its tree listing asks `expand=false`."""
    return any(request["query"] == "recursive=true&expand=false" for request in requests)


def ordered(requests: list[dict[str, str]]) -> list[dict[str, str]]:
    """The request log; sorted when `snapshot_download` fetched in parallel,
    so a rerun writes the same bytes."""
    if used_snapshot_download(requests):
        return sorted(requests, key=lambda request: (request["path"], request["method"], request["query"]))
    return requests


def record(name: str, setup_name: str, argv: list[str], python: str, tmp_root: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="mtplx-cli-update-", dir=tmp_root)).resolve()
    try:
        setup = SETUPS[setup_name]
        build(tmp, setup)
        with FakeServer(setup) as server:
            env = dict(os.environ)
            for key in REMOVED_ENV:
                env.pop(key, None)
            env["HOME"] = str(tmp)
            env["MTPLX_APP_SETTINGS_PATH"] = str(tmp / "settings.json")
            env["MTPLX_MODEL_DIR"] = str(tmp / "models")
            env["HF_ENDPOINT"] = server.url
            env["MTPLX_MODELS_MANIFEST_URL"] = server.url + MANIFEST_PATH
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
            env["COLUMNS"] = "100"
            real_argv = [arg.replace("$TMP", str(tmp)) for arg in argv]
            done = subprocess.run(
                [python, "-I", "-c", CLI, str(REPO), *real_argv],
                cwd=tmp,
                env=env,
                capture_output=True,
                check=False,
                timeout=120,
            )
            requests = list(server.requests)

        def scrub(text: str) -> str:
            return text.replace(str(tmp), "$TMP").replace(server.url, "$SERVER")

        stdout = scrub_stdout(scrub(done.stdout.decode("utf-8")), argv)
        if used_snapshot_download(requests):
            stdout = CACHE_BYTES_RE.sub(r'\1"$CACHE_BYTES"', stdout)
        return {
            "argv": argv,
            "exit_code": done.returncode,
            "stdout": stdout,
            "stderr": TQDM_RE.sub(r"Fetching \1 files: $TQDM", scrub(done.stderr.decode("utf-8"))),
            "requests": ordered(requests),
            "tree": {rel: scrub(text) for rel, text in snapshot(tmp).items()},
        }
    finally:
        shutil.rmtree(tmp)


def record_repair_paths(python: str) -> list[dict[str, Any]]:
    """Python's `normalize_repair_files` on every row of `REPAIR_PATHS`."""
    done = subprocess.run(
        [python, "-I", "-c", NORMALIZE, str(REPO)],
        input=json.dumps(REPAIR_PATHS).encode(),
        capture_output=True,
        check=True,
        timeout=120,
    )
    return json.loads(done.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--python",
        default=str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable,
        help="the interpreter that runs mtplx.cli",
    )
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=Path(tempfile.gettempdir()),
        help="where each case's temporary directory is made",
    )
    parser.add_argument("--only", action="append", help="record only these cases (repeatable)")
    args = parser.parse_args()
    tmp_root = args.tmp_root.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {
        "python_package": "mtplx (this checkout)",
        "manifest_path": MANIFEST_PATH,
        "setups": SETUPS,
        "cases": [],
    }
    for name, setup_name, argv in CASES:
        index["cases"].append({"name": name, "argv": argv, "setup": setup_name, "file": f"{name}.json"})
        if args.only and name not in args.only:
            continue
        case = record(name, setup_name, argv, args.python, tmp_root)
        (OUT / f"{name}.json").write_text(json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{name}: exit {case['exit_code']}, {len(case['requests'])} requests", file=sys.stderr)
    paths = record_repair_paths(args.python)
    (OUT / "repair_paths.json").write_text(json.dumps(paths, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
