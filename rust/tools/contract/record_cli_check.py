#!/usr/bin/env python3
"""Record Python's `mtplx models --check` against a fake manifest and Hub.

Every case runs this checkout's `mtplx.cli.main(argv)` in a subprocess, in a
fresh temporary directory `T` that the case's setup fills with tiny fake model
packs (and their `.mtplx-source.json` markers). A fake server on 127.0.0.1
(an `http.server` thread started per case) answers:

- `GET /releases/models.json`: the setup's models manifest, or the setup's
  error status;
- `GET /api/models/{owner}/{repo}` and
  `GET /api/models/{owner}/{repo}/revision/{revision}`: the Hub's model info
  (`id`, `sha`, `siblings` with `rfilename`, `size`, `blobId` and `lfs`), as
  `huggingface_hub.HfApi.model_info(files_metadata=True)` reads it; an unknown
  repo or revision answers 404.

The run's environment: `HOME=T`, `MTPLX_APP_SETTINGS_PATH=T/settings.json`,
`MTPLX_MODEL_DIR=T/models`, `HF_ENDPOINT` and `MTPLX_MODELS_MANIFEST_URL`
pointing at the fake server, `HF_HUB_DISABLE_TELEMETRY=1`, and the tokens,
proxies, caches and offline switches removed (`REMOVED_ENV`). Nothing outside
`T` and 127.0.0.1 is read, written or reached.

Each case becomes
`rust/crates/mtplx-cli/tests/fixtures/cli/check/<name>.json` =
`{"argv", "exit_code", "stdout", "stderr", "requests"}`, with `T` written as
`$TMP` and the server's base URL as `$SERVER`; `requests` lists every request
Python made, in order, as `{"method", "path", "query"}`. `index.json` holds
the cases and every setup (its files, symlinks, manifest and Hub data), so
`rust/crates/mtplx-cli/tests/cli_check.rs` rebuilds the same setups and
serves the same answers to `mtplx-rs`. The recorder also checks that
`PYTHON_ENGINE_VERSION` in `rust/crates/mtplx-models/src/updates.rs` is
`mtplx.version.__version__`.

Run it from anywhere; it finds the checkout from its own path:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    "$PY" rust/tools/contract/record_cli_check.py [--tmp-root DIR]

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
OUT = REPO / "rust" / "crates" / "mtplx-cli" / "tests" / "fixtures" / "cli" / "check"
UPDATES_RS = REPO / "rust" / "crates" / "mtplx-models" / "src" / "updates.rs"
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
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
PULLED_AT = "2026-12-01T00:00:00Z"

# A pack `inspect_required_pack_files` accepts, a few bytes per file.
COMPLETE = {
    ".gitattributes": "*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
    "config.json": '{"model_type": "qwen3_5"}\n',
    "tokenizer.json": '{"version": "1.0"}\n',
    "model.safetensors.index.json": '{"weight_map": {"lm_head.weight": "model.safetensors"}}\n',
    "model.safetensors": "weights\n",
    "mtplx_runtime.json": '{"arch_id": "qwen3_5"}\n',
    "mtp.safetensors": "mtp\n",
}
# Files the Hub stores in LFS (their siblings carry `lfs.sha256`).
LFS = {"model.safetensors", "mtp.safetensors"}


def size_of(text: str) -> int:
    return len(text.encode("utf-8"))


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def blob_id(name: str, text: str) -> str:
    """A git blob id for the file's bytes (the Hub's `blobId`)."""
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def siblings(files: dict[str, str]) -> list[dict[str, Any]]:
    """The Hub's `siblings` for `files` (`?blobs=True` shape)."""
    out: list[dict[str, Any]] = []
    for name in sorted(files):
        text = files[name]
        entry: dict[str, Any] = {
            "rfilename": name,
            "size": size_of(text),
            "blobId": blob_id(name, text),
        }
        if name in LFS:
            entry["lfs"] = {"size": size_of(text), "sha256": sha256_of(text), "pointerSize": 134}
        out.append(entry)
    return out


def marker_files(files: dict[str, str]) -> dict[str, dict[str, Any]]:
    """`_query_repo_snapshot`'s per-file map for `files`, as a pull records it."""
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(files):
        text = files[name]
        entry: dict[str, Any] = {"size": size_of(text), "blob_id": blob_id(name, text)}
        if name in LFS:
            entry["sha256"] = sha256_of(text)
        out[name] = entry
    return out


def marker(repo_id: str, sha: str, files: dict[str, str]) -> str:
    """`_write_source_marker`'s bytes for a pull of `files` at `sha`."""
    payload = {
        "repo_id": repo_id,
        "revision": "main",
        "resolved_sha": sha,
        "pulled_at": PULLED_AT,
        "engine_version": "3.0.0",
        "files": marker_files(files),
    }
    return json.dumps(payload, sort_keys=True) + "\n"


def pack(folder: str, files: dict[str, str]) -> dict[str, str]:
    return {f"models/{folder}/{name}": text for name, text in files.items()}


def tracked(folder: str, repo_id: str, sha: str, files: dict[str, str]) -> dict[str, str]:
    """A pack pulled at `sha`: its files and its marker."""
    return {**pack(folder, files), f"models/{folder}/.mtplx-source.json": marker(repo_id, sha, files)}


def with_files(base: dict[str, str], changes: dict[str, str]) -> dict[str, str]:
    """`base` with `changes`' files replaced or added."""
    return {**base, **changes}


# Version 2 of a pack: new weights and MTP head bytes, a new file.
COMPLETE_V2 = with_files(
    COMPLETE,
    {
        "model.safetensors": "weights v2\n",
        "mtp.safetensors": "mtp v2\n",
        "generation_config.json": '{"temperature": 0.7}\n',
    },
)
QWEN4 = with_files(COMPLETE, {"config.json": '{"model_type": "qwen4_moe"}\n'})
INKLING = with_files(COMPLETE, {"config.json": '{"model_type": "inkling2_loop"}\n'})
def tiny_safetensors(tensor: str) -> str:
    """A whole safetensors file of one 4-byte tensor, as text: Python reads a
    drafter's header before it accepts it. The header is shorter than 128
    bytes, so its length prefix is one ASCII character and seven NULs."""
    header = json.dumps({tensor: {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}, separators=(",", ":"))
    assert len(header) < 128
    return chr(len(header)) + "\0" * 7 + header + "data"


DRAFTER = {
    "config.json": '{"model_type": "dflash2"}\n',
    "model.safetensors": tiny_safetensors("w"),
}
# Weights without a safetensors header, which Python does not accept.
BAD_DRAFTER = with_files(DRAFTER, {"model.safetensors": "drafter\n"})


def hub_repo(main: str, revisions: dict[str, dict[str, str]]) -> dict[str, Any]:
    return {"main": main, "revisions": {sha: siblings(files) for sha, files in revisions.items()}}


def setup_mixed() -> dict[str, Any]:
    files: dict[str, str] = {}
    files.update(tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE))
    files.update(tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE))
    files.update(tracked("Owner--Future", "Owner/Future", SHA_A, COMPLETE))
    files.update(pack("Owner--Untracked", COMPLETE))
    broken = tracked("Owner--Broken", "Owner/Broken", SHA_A, COMPLETE)
    del broken["models/Owner--Broken/model.safetensors"]
    broken["models/Owner--Broken/tokenizer.json"] = '{"version": "1.0", "longer": true}\n'
    files.update(broken)
    files.update(pack("Owner--Legacy", COMPLETE))
    # The index names a second shard the marker does not list: its size
    # comes from the Hub at the pinned revision.
    sharded = with_files(
        COMPLETE,
        {
            "model.safetensors.index.json": (
                '{"weight_map": {"a": "model.safetensors", "b": "model-00002.safetensors"}}\n'
            )
        },
    )
    files.update(tracked("Owner--Shardless", "Owner/Shardless", SHA_A, sharded))
    # The marker an earlier `mtplx-rs pull` wrote: no commit, sizes as text.
    files.update(pack("Owner--OldRust", COMPLETE))
    files["models/Owner--OldRust/.mtplx-source.json"] = (
        '{"files":{"config.json":"26","model.safetensors":"%s"},'
        '"repo_id":"Owner/OldRust","revision":"main"}\n' % sha256_of(COMPLETE["model.safetensors"])
    )
    files.update(
        tracked("RadixArk--Qwen4-35B-A3B-Test", "RadixArk/Qwen4-35B-A3B-Test", SHA_A, QWEN4)
    )
    files.update(tracked("Owner--Inkling-2-Mini-Test", "Owner/Inkling-2-Mini-Test", SHA_A, INKLING))
    files.update({f"models/Owner--Inkling-2-Mini-Test/drafter/{n}": t for n, t in DRAFTER.items()})
    files.update(pack("Owner--Qwen4-35B-A3B-Half", QWEN4))
    files["models/Owner--Qwen4-35B-A3B-Half/block_drafter/config.json"] = DRAFTER["config.json"]
    # The catalog's own name for a pack, without an owner.
    files.update(pack("Qwen3.5-4B-MTPLX-Optimized-Speed", COMPLETE))
    # Not packs the check tracks: no repo id, hidden, a plain file.
    files.update(pack("a--b--c", COMPLETE))
    files.update(pack(".hidden--Pack", COMPLETE))
    files["models/notes.txt"] = "not a pack\n"
    manifest = {
        "schema": 1,
        "models": {
            "owner/current": {"revision": SHA_A, "note": "Café re-published ☕"},
            "Owner/Stale": {"revision": SHA_B},
            "Owner/Future": {"revision": SHA_C, "min_engine_version": "9.1.0", "note": "needs a newer loader"},
            "Owner/Broken": {"revision": SHA_A},
            "Owner/Legacy": {"revision": SHA_B},
            "Owner/Shardless": {"revision": SHA_A},
            "Owner/OldRust": {"revision": SHA_A},
            "RadixArk/Qwen4-35B-A3B-Test": {"revision": SHA_A},
            "Owner/Inkling-2-Mini-Test": {"revision": SHA_A},
            "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed": {"revision": SHA_A, "min_engine_version": "3.0"},
            "Owner/NotCached": {"revision": SHA_A},
        },
    }
    hub = {
        "Owner/Stale": hub_repo(SHA_B, {SHA_A: COMPLETE, SHA_B: COMPLETE_V2}),
        "Owner/Legacy": hub_repo(SHA_B, {SHA_B: COMPLETE_V2}),
        "Owner/Shardless": hub_repo(
            SHA_A, {SHA_A: with_files(sharded, {"model-00002.safetensors": "shard two\n"})}
        ),
    }
    return {
        "files": files,
        "symlinks": {"models/Linked--Pack": "Owner--Current"},
        "manifest": manifest,
        "manifest_status": 200,
        "hub": hub,
    }


def setup_hub_fallback(manifest_status: int, manifest: Any) -> dict[str, Any]:
    files: dict[str, str] = {}
    files.update(tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE))
    files.update(tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE))
    files.update(tracked("Owner--Gone", "Owner/Gone", SHA_A, COMPLETE))
    files.update(pack("Owner--Untracked", COMPLETE))
    hub = {
        "Owner/Current": hub_repo(SHA_A, {SHA_A: COMPLETE}),
        "Owner/Stale": hub_repo(SHA_B, {SHA_A: COMPLETE, SHA_B: COMPLETE_V2}),
        "Owner/Untracked": hub_repo(SHA_B, {SHA_B: COMPLETE_V2}),
    }
    return {
        "files": files,
        "symlinks": {},
        "manifest": manifest,
        "manifest_status": manifest_status,
        "hub": hub,
    }


def setup_current() -> dict[str, Any]:
    files = tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE)
    files.update(tracked("Owner--Other", "Owner/Other", SHA_B, COMPLETE))
    return {
        "files": files,
        "symlinks": {},
        "manifest": {"schema": 1, "models": {"Owner/Current": {"revision": SHA_A}, "Owner/Other": {"revision": SHA_B}}},
        "manifest_status": 200,
        "hub": {},
    }


def setup_search_root() -> dict[str, Any]:
    """The only stale pack lives in a read-only search root."""
    files = tracked("Owner--Current", "Owner/Current", SHA_A, COMPLETE)
    files.update(
        {
            path.replace("models/", "extra/", 1): text
            for path, text in tracked("Owner--Stale", "Owner/Stale", SHA_A, COMPLETE).items()
        }
    )
    return {
        "files": files,
        "symlinks": {},
        "manifest": {"schema": 1, "models": {"Owner/Current": {"revision": SHA_A}, "Owner/Stale": {"revision": SHA_B}}},
        "manifest_status": 200,
        "hub": {"Owner/Stale": hub_repo(SHA_B, {SHA_A: COMPLETE, SHA_B: COMPLETE_V2})},
    }


def setup_drafter_cache() -> dict[str, Any]:
    """A Qwen4 pack whose block drafter sits in `~/.mtplx/models`."""
    files = tracked("Owner--Qwen4-35B-A3B-Cached", "Owner/Qwen4-35B-A3B-Cached", SHA_A, QWEN4)
    files.update({f".mtplx/models/RadixArk--Qwen4-35B-A3B-Dflash2/{n}": t for n, t in DRAFTER.items()})
    return {
        "files": files,
        "symlinks": {},
        "manifest": {"schema": 1, "models": {"Owner/Qwen4-35B-A3B-Cached": {"revision": SHA_A}}},
        "manifest_status": 200,
        "hub": {},
    }


def setup_identity() -> dict[str, Any]:
    """The V2 catalog pack's name on builds of other body widths."""
    name = "Qwen3.5-4B-MTPLX-Optimized-Speed-V2"

    def build_of(bits: int) -> dict[str, str]:
        config = json.dumps({"model_type": "qwen3_5", "quantization": {"bits": bits}}) + "\n"
        return with_files(COMPLETE, {"config.json": config})

    files = pack(f"Youssofal--{name}", build_of(5))
    files.update(pack(name, build_of(4)))
    files.update(pack(f"{name}-FP16", build_of(6)))
    return {
        "files": files,
        "symlinks": {},
        "manifest": {"schema": 1, "models": {}},
        "manifest_status": 200,
        "hub": {},
    }


def setup_drafter_damaged(cached: dict[str, str]) -> dict[str, Any]:
    """Packs whose own drafter is cut short, damaged, half pulled or only a
    config, beside `cached` in `~/.mtplx/models`: a cached drafter stands in
    for a missing one, never for a damaged one."""
    qwen4 = {
        "Damaged": BAD_DRAFTER,
        "Marked": with_files(DRAFTER, {".mtplx-source.json": "[]\n"}),
        "Pulling": with_files(DRAFTER, {".mtplx-transfer.json": "{}\n"}),
        "Partial": with_files(DRAFTER, {"model.safetensors.incomplete": "dra"}),
        "Half": {"config.json": DRAFTER["config.json"]},
        "Without": {},
    }
    files: dict[str, str] = {}
    models: dict[str, Any] = {}
    for name, drafter in qwen4.items():
        repo_id = f"Owner/Qwen4-35B-A3B-{name}"
        folder = repo_id.replace("/", "--")
        files.update(tracked(folder, repo_id, SHA_A, QWEN4))
        files.update({f"models/{folder}/block_drafter/{n}": t for n, t in drafter.items()})
        models[repo_id] = {"revision": SHA_A}
    files.update({f".mtplx/models/RadixArk--Qwen4-35B-A3B-Dflash2/{n}": t for n, t in cached.items()})
    return {
        "files": files,
        "symlinks": {},
        "manifest": {"schema": 1, "models": models},
        "manifest_status": 200,
        "hub": {},
    }


SETUPS: dict[str, dict[str, Any]] = {
    "none": {"files": {}, "symlinks": {}, "manifest": {"schema": 1, "models": {}}, "manifest_status": 200, "hub": {}},
    "untracked_only": {
        "files": {**pack("a--b--c", COMPLETE), "models/EmptyDir/.keep": ""},
        "symlinks": {},
        "manifest": None,
        "manifest_status": 404,
        "hub": {},
    },
    "mixed": setup_mixed(),
    "current": setup_current(),
    "hub_fallback": setup_hub_fallback(503, None),
    "bad_schema": setup_hub_fallback(200, {"schema": 2, "models": {"Owner/Current": {"revision": SHA_B}}}),
    "search_root": setup_search_root(),
    "drafter_cache": setup_drafter_cache(),
    "identity": setup_identity(),
    "drafter_damaged": setup_drafter_damaged(cached=DRAFTER),
    "drafter_cache_damaged": setup_drafter_damaged(cached=BAD_DRAFTER),
}

# (name, setup, argv); `$TMP` in argv is the case's temporary directory.
CASES = [
    ("none_text", "none", ["models", "--check"]),
    ("none_json", "none", ["models", "--check", "--json"]),
    ("untracked_only_text", "untracked_only", ["models", "--check"]),
    ("mixed_text", "mixed", ["models", "--check"]),
    ("mixed_json", "mixed", ["models", "--check", "--json"]),
    ("current_text", "current", ["models", "--check"]),
    ("current_json", "current", ["models", "--json", "--check"]),
    ("current_list_text", "current", ["models", "--check", "list"]),
    ("hub_fallback_text", "hub_fallback", ["models", "--check"]),
    ("hub_fallback_json", "hub_fallback", ["models", "--check", "--json"]),
    ("bad_schema_text", "bad_schema", ["models", "--check"]),
    ("search_root_text", "search_root", ["models", "--check", "--model-search-dir", "$TMP/extra"]),
    ("search_root_json", "search_root", ["models", "--check", "--json", "--model-search-dir", "$TMP/extra"]),
    ("cache_dir_text", "search_root", ["models", "--check", "--cache-dir", "$TMP/extra"]),
    ("drafter_cache_text", "drafter_cache", ["models", "--check"]),
    ("drafter_cache_json", "drafter_cache", ["models", "--check", "--json"]),
    ("identity_json", "identity", ["models", "--check", "--json"]),
    ("drafter_damaged_text", "drafter_damaged", ["models", "--check"]),
    ("drafter_damaged_json", "drafter_damaged", ["models", "--check", "--json"]),
    ("drafter_cache_damaged_json", "drafter_cache_damaged", ["models", "--check", "--json"]),
]

CLI = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import mtplx, mtplx.cli\n"
    "assert mtplx.__file__.startswith(sys.argv[1]), mtplx.__file__\n"
    "sys.exit(mtplx.cli.main(sys.argv[2:]))\n"
)


class FakeServer:
    """The manifest and the Hub's model-info routes, with a request log."""

    def __init__(self, setup: dict[str, Any]) -> None:
        self.setup = setup
        self.requests: list[dict[str, str]] = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (http.server's name)
                parsed = urllib.parse.urlsplit(self.path)
                server.requests.append({"method": "GET", "path": parsed.path, "query": parsed.query})
                status, body = server.answer(parsed.path)
                data = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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

    def answer(self, path: str) -> tuple[int, str]:
        if path == MANIFEST_PATH:
            manifest = self.setup["manifest"]
            if manifest is None:
                return self.setup["manifest_status"], '{"error": "no manifest"}'
            return self.setup["manifest_status"], json.dumps(manifest)
        parts = [urllib.parse.unquote(part) for part in path.split("/") if part]
        if len(parts) in (4, 6) and parts[:2] == ["api", "models"]:
            repo_id = f"{parts[2]}/{parts[3]}"
            repo = self.setup["hub"].get(repo_id)
            if repo is not None and (len(parts) == 4 or parts[4] == "revision"):
                revision = parts[5] if len(parts) == 6 else "main"
                sha = repo["main"] if revision == "main" else revision
                listed = repo["revisions"].get(sha)
                if listed is not None:
                    return 200, json.dumps({"id": repo_id, "sha": sha, "siblings": listed})
        return 404, '{"error": "Repository not found"}'


def build(tmp: Path, setup: dict[str, Any]) -> None:
    for rel, text in setup["files"].items():
        path = tmp / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for rel, target in setup["symlinks"].items():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, tmp / rel)


def record(name: str, setup_name: str, argv: list[str], python: str, tmp_root: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="mtplx-cli-check-", dir=tmp_root)).resolve()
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

        return {
            "argv": argv,
            "exit_code": done.returncode,
            "stdout": scrub(done.stdout.decode("utf-8")),
            "stderr": scrub(done.stderr.decode("utf-8")),
            "requests": requests,
        }
    finally:
        shutil.rmtree(tmp)


def check_engine_version(python: str) -> str:
    probe = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import mtplx.version\n"
        "print(mtplx.version.__version__)\n"
    )
    python_version = subprocess.run(
        [python, "-I", "-c", probe, str(REPO)], capture_output=True, check=True, text=True
    ).stdout.strip()
    match = re.search(
        r'pub const PYTHON_ENGINE_VERSION: &str = "([^"]+)";',
        UPDATES_RS.read_text(encoding="utf-8"),
    )
    rust_version = match.group(1) if match else None
    if rust_version != python_version:
        raise SystemExit(
            f"PYTHON_ENGINE_VERSION in {UPDATES_RS} is {rust_version!r}, "
            f"but mtplx.version.__version__ is {python_version!r}"
        )
    return python_version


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
    args = parser.parse_args()
    engine_version = check_engine_version(args.python)
    tmp_root = args.tmp_root.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {
        "python_package": "mtplx (this checkout)",
        "engine_version": engine_version,
        "manifest_path": MANIFEST_PATH,
        "setups": SETUPS,
        "cases": [],
    }
    for name, setup, argv in CASES:
        case = record(name, setup, argv, args.python, tmp_root)
        file = f"{name}.json"
        (OUT / file).write_text(json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        index["cases"].append({"name": name, "argv": argv, "setup": setup, "file": file})
        print(f"{name}: exit {case['exit_code']}, {len(case['requests'])} requests", file=sys.stderr)
    (OUT / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
