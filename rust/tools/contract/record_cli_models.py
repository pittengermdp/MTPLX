#!/usr/bin/env python3
"""Record Python's `mtplx list` and `mtplx models list|hide|unhide|reorder`.

Every case runs this checkout's `mtplx.cli.main(argv)` in a subprocess, in a
fresh temporary directory `T` that the case's setup fills with tiny fake model
packs (and, for some setups, the app's `settings.json`):

- `HOME=T`, so the Hugging Face hub cache the listing scans is
  `T/.cache/huggingface/hub`;
- `MTPLX_APP_SETTINGS_PATH=T/settings.json` and `MTPLX_MODEL_DIR=T/models`;
- `MTPLX_CONFIG`, the Hugging Face and API tokens, `HF_HOME`, `HF_HUB_CACHE`,
  `HUGGINGFACE_HUB_CACHE`, `XDG_CACHE_HOME`, `MTPLX_DISABLE_HF_HOME_REUSE` and
  `MTPLX_MODEL_DIRS` removed;
- the working directory `T`.

Nothing outside `T` is read or written. Each case becomes
`rust/crates/mtplx-cli/tests/fixtures/cli/models/<name>.json` =
`{"argv", "exit_code", "stdout", "stderr", "settings_after"}`, with `T`
written as `$TMP`. `settings_after` is the text of `T/settings.json` when the
case created or changed it, else null. `index.json` lists the cases with the
setup each needs; `rust/crates/mtplx-cli/tests/cli_models.rs` builds the same
setups and replays every case against `mtplx-rs`.

Run it from anywhere; it finds the checkout from its own path:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    "$PY" -I rust/tools/contract/record_cli_models.py [--tmp-root DIR]

`--python` names the interpreter that runs the CLI (default: the runtime
venv's, else this one); `--tmp-root` the directory the temporary `T`s go in
(default: the system's). Rerunning it rewrites the same bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CATALOG = REPO / "rust" / "crates" / "mtplx-models" / "catalog.json"
OUT = REPO / "rust" / "crates" / "mtplx-cli" / "tests" / "fixtures" / "cli" / "models"
VENV_PYTHON = Path("~/Library/Application Support/MTPLX/runtime-venv/bin/python").expanduser()

REMOVED_ENV = (
    "MTPLX_CONFIG",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "MTPLX_API_KEY",
    "MTPLX_AUTH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "XDG_CACHE_HOME",
    "MTPLX_DISABLE_HF_HOME_REUSE",
    "MTPLX_MODEL_DIRS",
)

# The files of a pack that `validate_mtplx_model_files` accepts, a few bytes each.
COMPLETE = {
    "config.json": '{"model_type": "qwen3_5"}\n',
    "tokenizer.json": '{"version": "1.0"}\n',
    "model.safetensors.index.json": '{"weight_map": {"lm_head.weight": "model.safetensors"}}\n',
    "model.safetensors": "weights\n",
    "mtplx_runtime.json": '{"arch_id": "qwen3_5"}\n',
    "mtp.safetensors": "mtp\n",
}
# A Hugging Face snapshot `_cached_model_ready_for_repo` accepts: no MTP sidecar
# is needed for a repository outside the catalog.
SNAPSHOT = {
    "config.json": '{"model_type": "qwen3_5"}\n',
    "model.safetensors.index.json": '{"weight_map": {"lm_head.weight": "model.safetensors"}}\n',
    "model.safetensors": "weights\n",
}
SHA_ROOT_HUB = "1111111111111111111111111111111111111111"
SHA_HUB = "2222222222222222222222222222222222222222"
SHA_HALF_HUB = "3333333333333333333333333333333333333333"

SETTINGS = (
    '{"fan_mode": "max", "hidden_models": ["Owner/Partial", "  gone/model ", 7, "Owner/Partial", ""], '
    '"someFutureKey": {"a": 1, "list": [1, 2.5, "x", null, true]}, '
    '"model_order": ["Forge-Build", "owner--hubmodel", "nope"], '
    '"onboarding_completed_at": 787654321.5, "label": "Caf\\u00e9 \\u2615", "port": 8091}\n'
)
BAD_SETTINGS = "[1, 2]\n"
INKLING_STAMP = (
    '{"source": "thinkingmachines/Inkling-2-Mini", "recipe": "speed", '
    '"display_name": "Inkling 2 Mini Optimized Speed"}\n'
)
BODY_6BIT = '{"model_type": "qwen3_5", "quantization": {"bits": 6}}\n'
BODY_5BIT = '{"model_type": "qwen3_5", "text_config": {"quantization": {"bits": 5}}}\n'


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_pack(folder: Path, files: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        write(folder / name, text)


def write_hub_repo(hub: Path, name: str, sha: str, files: dict[str, str]) -> Path:
    repo = hub / name
    write(repo / "refs" / "main", sha)
    snapshot = repo / "snapshots" / sha
    write_pack(snapshot, files)
    return snapshot


def setup_none(tmp: Path) -> None:
    """No model root at all."""


def setup_empty(tmp: Path) -> None:
    (tmp / "models").mkdir()


def setup_packs(tmp: Path) -> None:
    models = tmp / "models"
    write_pack(models / "Owner--Complete", COMPLETE)
    write_pack(models / "Owner--Partial", {"config.json": COMPLETE["config.json"]})
    write_pack(models / "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed", COMPLETE)
    write_pack(
        models / "Forge-Build",
        {
            **COMPLETE,
            "mtplx_runtime.json": (
                '{"arch_id": "qwen3_5", "recommended_profile": " Turbo", '
                '"mtp_file": "draft/mtp.safetensors"}\n'
            ),
            "draft/mtp.safetensors": "draft\n",
        },
    )
    write_pack(
        models / "Owner--Ngram",
        {
            **COMPLETE,
            "config.json": (
                '{"model_type": "qwen3_5", '
                '"mlx_lm_extra_tensors": {"ngram_file": "ngram-table.safetensors"}}\n'
            ),
            "ngram-table-shard-00001-of-00003.safetensors": "n1\n",
            "ngram-table-shard-00003-of-00003.safetensors": "n3\n",
            "ngram-table-layer-5-shard-001-of-002.safetensors": "l1\n",
        },
    )
    (models / "EmptyDir").mkdir()
    write_pack(models / ".hidden-pack", {"config.json": COMPLETE["config.json"]})
    write(models / "notes.txt", "not a pack\n")
    write_hub_repo(models, "models--Owner--RootHub", SHA_ROOT_HUB, {**SNAPSHOT, "tokenizer.json": "{}\n"})
    hub = tmp / ".cache" / "huggingface" / "hub"
    write(hub / "models--Owner--HubModel" / "blobs" / "aaaa", '{"version": "1.0"}\n')
    snapshot = write_hub_repo(hub, "models--Owner--HubModel", SHA_HUB, SNAPSHOT)
    os.symlink("../../blobs/aaaa", snapshot / "tokenizer.json")
    write_hub_repo(hub, "models--Owner--HalfHub", SHA_HALF_HUB, {"config.json": COMPLETE["config.json"]})
    write_pack(tmp / "extra" / "Other--Complete", COMPLETE)


def setup_settings(tmp: Path) -> None:
    setup_packs(tmp)
    write(tmp / "settings.json", SETTINGS)


def setup_bad_settings(tmp: Path) -> None:
    setup_packs(tmp)
    write(tmp / "settings.json", BAD_SETTINGS)


def setup_catalog(tmp: Path) -> None:
    models = tmp / "models"
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))["models"]
    for model in catalog:
        write_pack(models / model["hf_model_id"].strip("/").replace("/", "--"), COMPLETE)
    write(models / "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed" / "mtplx-pack.json", INKLING_STAMP)
    # The V2 pack is told from other builds of its name by its 6-bit body; the
    # loop above left the FP16 one declaring no width.
    write(models / "Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2" / "config.json", BODY_6BIT)
    write_pack(models / "Qwen3.5-4B-MTPLX-Optimized-Speed-V2", {**COMPLETE, "config.json": BODY_5BIT})
    write_pack(models / "Youssofal--Qwen3.6-27B-MTPLX-Optimized", COMPLETE)
    write_pack(models / "Bonsai-3.8-27B-MTPLX-Optimized-Speed", COMPLETE)
    write_pack(models / "mtplx-qwen36-27b-optimized-quality", COMPLETE)
    write_pack(models / "Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-Custom", COMPLETE)
    write_pack(
        models / "Custom-Id",
        {
            **COMPLETE,
            "mtplx_runtime.json": '{"arch_id": "qwen3_5", "public_model_id": "Mtplx_Qwen36 27B Optimized"}\n',
        },
    )


SETUPS = {
    "none": setup_none,
    "empty": setup_empty,
    "packs": setup_packs,
    "settings": setup_settings,
    "bad_settings": setup_bad_settings,
    "catalog": setup_catalog,
}

# (name, setup, argv); `$TMP` in argv is the case's temporary directory.
CASES = [
    ("none_list", "none", ["list"]),
    ("empty_list", "empty", ["list"]),
    ("empty_list_json", "empty", ["list", "--json"]),
    ("packs_list", "packs", ["list"]),
    ("packs_list_json", "packs", ["list", "--json"]),
    (
        "search_dirs_list",
        "packs",
        [
            "list",
            "--model-search-dir", "$TMP/extra",
            "--model-search-dir", "$TMP/missing",
            "--model-search-dir", "$TMP/models/../models",
        ],
    ),
    (
        "search_dirs_list_json",
        "packs",
        ["list", "--json", "--model-search-dir", "$TMP/extra", "--model-search-dir", "$TMP/missing"],
    ),
    ("cache_dir_list_json", "packs", ["list", "--cache-dir", "$TMP/extra", "--json"]),
    ("settings_list", "settings", ["list"]),
    ("settings_list_all", "settings", ["list", "-a"]),
    ("settings_list_json", "settings", ["list", "--json"]),
    ("settings_list_all_json", "settings", ["list", "-a", "--json"]),
    ("models_text", "settings", ["models"]),
    ("models_json", "settings", ["models", "--json"]),
    ("models_list_all", "settings", ["models", "list", "-a"]),
    ("models_top_all_list_json", "settings", ["models", "-a", "list", "--json"]),
    ("hide_json", "settings", ["models", "hide", "Owner/Complete", "--json"]),
    ("hide_text", "settings", ["models", "hide", "Owner--Complete"]),
    ("hide_top_json", "settings", ["models", "--json", "hide", "complete"]),
    ("hide_catalog_json", "settings", ["models", "hide", "qwen4-35b-a3b-optimized-quality", "--json"]),
    ("hide_catalog_text", "settings", ["models", "hide", "optimized-speed"]),
    ("hide_hub_json", "settings", ["models", "hide", "models--Owner--HubModel", "--json"]),
    ("hide_already_hidden", "settings", ["models", "hide", "owner/partial"]),
    ("hide_already_hidden_json", "settings", ["models", "hide", "Owner/Partial", "--json"]),
    ("hide_unknown", "settings", ["models", "hide", "nosuch-model"]),
    ("hide_unknown_json", "settings", ["models", "hide", "Owner/Complet", "--json"]),
    ("hide_empty_json", "settings", ["models", "hide", " ", "--json"]),
    (
        "hide_ambiguous_json",
        "settings",
        ["models", "hide", "complete", "--model-search-dir", "$TMP/extra", "--json"],
    ),
    ("hide_no_settings", "packs", ["models", "hide", "Forge-Build"]),
    ("hide_bad_settings", "bad_settings", ["models", "hide", "Owner/Complete"]),
    ("hide_bad_settings_json", "bad_settings", ["models", "hide", "Owner/Complete", "--json"]),
    ("bad_settings_list", "bad_settings", ["list"]),
    ("unhide_text", "settings", ["models", "unhide", "Owner/Partial"]),
    ("unhide_json", "settings", ["models", "unhide", "owner--partial", "--json"]),
    ("unhide_stale_json", "settings", ["models", "unhide", "gone/model", "--json"]),
    ("unhide_not_hidden", "settings", ["models", "unhide", "Owner/Complete"]),
    ("unhide_not_hidden_json", "settings", ["models", "unhide", "Owner/Complete", "--json"]),
    ("unhide_unknown_json", "settings", ["models", "unhide", "nothing-here", "--json"]),
    ("reorder_json", "settings", ["models", "reorder", "Owner/Complete", "Forge-Build", "--json"]),
    ("reorder_text", "settings", ["models", "reorder", "Owner/HubModel", "Owner/Complete", "owner--complete"]),
    ("reorder_reset_json", "settings", ["models", "reorder", "--reset", "--json"]),
    ("reorder_reset_text", "empty", ["models", "reorder", "--reset"]),
    ("reorder_nothing", "settings", ["models", "reorder"]),
    ("reorder_nothing_json", "settings", ["models", "reorder", "--json"]),
    ("reorder_reset_and_names_json", "settings", ["models", "reorder", "--reset", "Owner/Complete", "--json"]),
    ("reorder_unknown", "settings", ["models", "reorder", "Owner/Complete", "nosuch"]),
    ("reorder_bad_settings_json", "bad_settings", ["models", "reorder", "--reset", "--json"]),
    ("catalog_list_json", "catalog", ["list", "--json"]),
    ("catalog_list", "catalog", ["list"]),
]

CLI = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import mtplx, mtplx.cli\n"
    "assert mtplx.__file__.startswith(sys.argv[1]), mtplx.__file__\n"
    "sys.exit(mtplx.cli.main(sys.argv[2:]))\n"
)


def record(name: str, setup: str, argv: list[str], python: str, tmp_root: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="mtplx-cli-models-", dir=tmp_root)).resolve()
    try:
        SETUPS[setup](tmp)
        settings = tmp / "settings.json"
        before = settings.read_bytes() if settings.exists() else None
        env = dict(os.environ)
        for key in REMOVED_ENV:
            env.pop(key, None)
        env["HOME"] = str(tmp)
        env["MTPLX_APP_SETTINGS_PATH"] = str(settings)
        env["MTPLX_MODEL_DIR"] = str(tmp / "models")
        real_argv = [arg.replace("$TMP", str(tmp)) for arg in argv]
        done = subprocess.run(
            [python, "-I", "-c", CLI, str(REPO), *real_argv],
            cwd=tmp,
            env=env,
            capture_output=True,
            check=False,
        )
        after = settings.read_bytes() if settings.exists() else None
        settings_after = after.decode("utf-8") if after is not None and after != before else None

        def scrub(text: str) -> str:
            return text.replace(str(tmp), "$TMP")

        return {
            "argv": argv,
            "exit_code": done.returncode,
            "stdout": scrub(done.stdout.decode("utf-8")),
            "stderr": scrub(done.stderr.decode("utf-8")),
            "settings_after": scrub(settings_after) if settings_after is not None else None,
        }
    finally:
        shutil.rmtree(tmp)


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
    tmp_root = args.tmp_root.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    index = {"python_package": "mtplx (this checkout)", "cases": []}
    for name, setup, argv in CASES:
        case = record(name, setup, argv, args.python, tmp_root)
        file = f"{name}.json"
        (OUT / file).write_text(json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        index["cases"].append({"name": name, "argv": argv, "setup": setup, "file": file})
        print(f"{name}: exit {case['exit_code']}", file=sys.stderr)
    (OUT / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
