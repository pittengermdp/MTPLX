#!/usr/bin/env python3
"""Record Python's `mtplx remove` and `mtplx models delete|rm`.

Every case runs this checkout's `mtplx.cli.main(argv)` in a subprocess, in a
fresh temporary directory `T` that the case's setup fills with tiny fake model
packs, a folder `T/outside` that no case may touch (it holds the target of two
symlinks and a sentinel file), and, for most setups, the app's `settings.json`:

- `HOME=T`;
- `MTPLX_APP_SETTINGS_PATH=T/settings.json` and `MTPLX_MODEL_DIR=T/models`;
- `MTPLX_CONFIG`, the Hugging Face and API tokens, `HF_HOME`, `HF_HUB_CACHE`,
  `HUGGINGFACE_HUB_CACHE`, `XDG_CACHE_HOME`, `MTPLX_DISABLE_HF_HOME_REUSE` and
  `MTPLX_MODEL_DIRS` removed;
- the working directory `T`;
- standard input `/dev/null`, so nothing is a terminal and a case without
  `--yes` meets "confirmation_required"; a case with a `stdin` text instead
  runs on a pseudo-terminal that has already been typed that text (the
  interactive "Delete this cached model? [y/N] " prompt).

Nothing outside `T` is read or written. Each case becomes
`rust/crates/mtplx-cli/tests/fixtures/cli/remove/<name>.json` =
`{"argv", "stdin", "exit_code", "stdout", "stderr", "settings_after",
"paths_after"}`, with `T` written as `$TMP`. `settings_after` is the text of
`T/settings.json` when the case created or changed it, else null;
`paths_after` is every path under `T` after the run, relative to `T`, a
symlink as `path -> target` and never followed. `index.json` lists the cases
with the setup each needs; `rust/crates/mtplx-cli/tests/cli_remove.rs` builds
the same setups and replays every case against `mtplx-rs`.

Run it from anywhere; it finds the checkout from its own path:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    "$PY" -I rust/tools/contract/record_cli_remove.py [--tmp-root DIR]

`--python` names the interpreter that runs the CLI (default: the runtime
venv's, else this one); `--tmp-root` the directory the temporary `T`s go in
(default: the system's). Rerunning it rewrites the same bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import pty
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "rust" / "crates" / "mtplx-cli" / "tests" / "fixtures" / "cli" / "remove"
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
SNAPSHOT = {
    "config.json": '{"model_type": "qwen3_5"}\n',
    "model.safetensors.index.json": '{"weight_map": {"lm_head.weight": "model.safetensors"}}\n',
    "model.safetensors": "weights\n",
}
SHA_ROOT_HUB = "1111111111111111111111111111111111111111"

# Hidden models and the order name Owner/Complete in several spellings, the
# catalog pack by an alias, and entries that must survive.
SETTINGS = (
    '{"fan_mode": "max", '
    '"hidden_models": ["Owner/Complete", "  owner--complete ", "mtplx-qwen36-27b-optimized-speed", '
    '"Owner/Other", "keep/me", 7], '
    '"someFutureKey": {"a": 1, "list": [1, 2.5, "x", null, true]}, '
    '"model_order": ["Forge-Build", "owner--complete", "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed", '
    '"keep/me"], '
    '"onboarding_completed_at": 787654321.5, "label": "Caf\\u00e9 \\u2615", "port": 8091}\n'
)
MISNAMED = "Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2"
BODY_5BIT = '{"model_type": "qwen3_5", "quantization": {"bits": 5}}\n'
SETTINGS_UNRELATED = '{"hidden_models": ["keep/me"], "model_order": ["other/one"], "port": 8091}\n'
BAD_SETTINGS = "[1, 2]\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_pack(folder: Path, files: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        write(folder / name, text)


def setup_rm(tmp: Path, settings: str | None = SETTINGS) -> None:
    models = tmp / "models"
    write_pack(models / "Owner--Complete", COMPLETE)
    # A pack holding two links that lead out of the root: removing the pack
    # must unlink them, never follow them.
    write_pack(models / "Owner--Other", COMPLETE)
    os.symlink("../../outside/linked-pack", models / "Owner--Other" / "dir-link")
    os.symlink("../../outside/sentinel.txt", models / "Owner--Other" / "file-link")
    write_pack(models / "Forge-Build", COMPLETE)
    write_pack(models / "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed", COMPLETE)
    write_pack(models / ".hidden-pack", {"config.json": COMPLETE["config.json"]})
    write(models / "notes.txt", "not a pack\n")
    repo = models / "models--Owner--RootHub"
    write(repo / "refs" / "main", SHA_ROOT_HUB)
    write_pack(repo / "snapshots" / SHA_ROOT_HUB, {**SNAPSHOT, "tokenizer.json": "{}\n"})
    # Entries that are links: the pack folder itself is a link to a folder
    # outside the root, or to nothing.
    os.symlink("../outside/linked-pack", models / "Linked")
    os.symlink("../outside/not-there", models / "Dangling")
    outside = tmp / "outside"
    write(outside / "sentinel.txt", "must survive\n")
    write_pack(outside / "linked-pack", COMPLETE)
    write_pack(tmp / "extra" / "Owner--Complete", COMPLETE)
    write_pack(tmp / "extra" / "Other--Complete", COMPLETE)
    write_pack(tmp / "extra" / "Only--Extra", COMPLETE)
    if settings is not None:
        write(tmp / "settings.json", settings)


def setup_misnamed(tmp: Path) -> None:
    """A 5-bit build under the name of the 6-bit catalog pack."""
    setup_rm(tmp)
    write_pack(tmp / "models" / MISNAMED, {**COMPLETE, "config.json": BODY_5BIT})


def setup_misnamed_bare(tmp: Path) -> None:
    """The same 5-bit build in a folder named without the owner."""
    setup_rm(tmp)
    bare = MISNAMED.split("--", 1)[1]
    write_pack(tmp / "models" / bare, {**COMPLETE, "config.json": BODY_5BIT})


def setup_nosettings(tmp: Path) -> None:
    setup_rm(tmp, None)


def setup_unrelated_settings(tmp: Path) -> None:
    setup_rm(tmp, SETTINGS_UNRELATED)


def setup_bad_settings(tmp: Path) -> None:
    setup_rm(tmp, BAD_SETTINGS)


SETUPS = {
    "rm": setup_rm,
    "nosettings": setup_nosettings,
    "unrelated_settings": setup_unrelated_settings,
    "bad_settings": setup_bad_settings,
    "misnamed": setup_misnamed,
    "misnamed_bare": setup_misnamed_bare,
}

# (name, setup, argv, stdin); `$TMP` in argv is the case's temporary directory.
# A stdin of None is /dev/null; a text is typed into a pseudo-terminal.
CASES = [
    # The removal itself.
    ("yes_json", "rm", ["remove", "Owner/Complete", "--yes", "--json"], None),
    ("yes_text", "rm", ["remove", "Owner--Complete", "-y"], None),
    ("yes_cache_dir_json", "rm", ["remove", "Owner/Other", "--cache-dir", "$TMP/models", "--yes", "--json"], None),
    ("yes_cache_dir_text", "rm", ["remove", "Forge-Build", "--cache-dir", "$TMP/models", "--yes"], None),
    ("yes_catalog_alias_json", "rm", ["remove", "mtplx-qwen36-27b-optimized-speed", "--yes", "--json"], None),
    ("yes_short_name_json", "rm", ["remove", "complete", "--cache-dir", "$TMP/models", "--yes", "--json"], None),
    ("yes_hidden_folder_json", "rm", ["remove", ".hidden-pack", "--yes", "--json"], None),
    ("yes_hub_folder_json", "rm", ["remove", "models--Owner--RootHub", "--yes", "--json"], None),
    ("yes_nosettings_json", "nosettings", ["remove", "Owner/Complete", "--yes", "--json"], None),
    ("yes_nosettings_text", "nosettings", ["remove", "Owner/Complete", "--yes"], None),
    ("yes_unrelated_settings_json", "unrelated_settings", ["remove", "Owner/Complete", "--yes", "--json"], None),
    ("yes_bad_settings_json", "bad_settings", ["remove", "Owner/Complete", "--yes", "--json"], None),
    ("yes_bad_settings_text", "bad_settings", ["remove", "Owner/Complete", "--yes"], None),
    ("yes_discovery_cache_dir_json", "rm", ["remove", "Only--Extra", "--cache-dir", "$TMP/extra", "--yes", "--json"], None),
    # Links are unlinked, never followed.
    ("yes_symlink_json", "rm", ["remove", "Linked", "--yes", "--json"], None),
    ("yes_symlink_text", "rm", ["remove", "Linked", "--yes"], None),
    ("yes_dangling_symlink_json", "rm", ["remove", "Dangling", "--yes", "--json"], None),
    ("dry_run_symlink_json", "rm", ["remove", "Linked", "--dry-run", "--json"], None),
    ("yes_file_json", "rm", ["remove", "notes.txt", "--yes", "--json"], None),
    ("yes_file_text", "rm", ["remove", "notes.txt", "--yes"], None),
    # Dry runs.
    ("dry_run_json", "rm", ["remove", "Owner/Complete", "--dry-run", "--json"], None),
    ("dry_run_text", "rm", ["remove", "Owner/Complete", "--dry-run"], None),
    ("dry_run_catalog_text", "rm", ["remove", "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed", "--dry-run"], None),
    ("dry_run_nosettings_text", "nosettings", ["remove", "Owner/Complete", "--dry-run"], None),
    ("dry_run_nosettings_json", "nosettings", ["remove", "Owner/Complete", "--dry-run", "--json"], None),
    ("dry_run_unrelated_settings_text", "unrelated_settings", ["remove", "Owner/Complete", "--dry-run"], None),
    ("dry_run_bad_settings_json", "bad_settings", ["remove", "Owner/Complete", "--dry-run", "--json"], None),
    ("dry_run_and_yes_json", "rm", ["remove", "Owner/Complete", "--dry-run", "--yes", "--json"], None),
    ("dry_run_missing_json", "rm", ["remove", "Nope/Missing", "--dry-run", "--json"], None),
    # Without --yes and without a terminal.
    ("confirm_required_json", "rm", ["remove", "Owner/Complete", "--json"], None),
    ("confirm_required_text", "rm", ["remove", "Owner/Complete"], None),
    ("confirm_required_symlink_json", "rm", ["remove", "Linked", "--json"], None),
    # The interactive prompt, on a pseudo-terminal.
    ("prompt_yes_text", "rm", ["remove", "Owner/Complete"], "y\n"),
    ("prompt_yes_json", "rm", ["remove", "Owner/Complete", "--json"], "  YES \n"),
    ("prompt_no_text", "rm", ["remove", "Owner/Complete"], "n\n"),
    ("prompt_no_json", "rm", ["remove", "Owner/Complete", "--json"], "\n"),
    ("prompt_other_text", "rm", ["remove", "Owner/Complete"], "sure\n"),
    ("prompt_models_rm_yes", "rm", ["models", "rm", "Forge-Build"], "y\n"),
    ("prompt_symlink_yes_json", "rm", ["remove", "Linked", "--json"], "y\n"),
    # Not found.
    ("notfound_text", "rm", ["remove", "Nope/Missing"], None),
    ("notfound_json", "rm", ["remove", "Nope/Missing", "--json"], None),
    ("notfound_missing_ok_text", "rm", ["remove", "Nope/Missing", "--missing-ok"], None),
    ("notfound_missing_ok_json", "rm", ["remove", "Nope/Missing", "--missing-ok", "--json"], None),
    ("notfound_suggestion_text", "rm", ["remove", "Owner/Complet"], None),
    ("notfound_suggestion_json", "rm", ["remove", "Owner/Complet", "--json", "--missing-ok"], None),
    ("notfound_bare_name_json", "rm", ["remove", "Mystery", "--yes", "--json"], None),
    (
        "notfound_ambiguous_short_json",
        "rm",
        ["remove", "complete", "--model-search-dir", "$TMP/extra", "--yes", "--json"],
        None,
    ),
    ("notfound_nosettings_text", "nosettings", ["remove", "Nope/Missing", "--missing-ok"], None),
    # A build that is not the catalog pack whose name it carries: only its
    # folder name removes it.
    ("misnamed_repo_json", "misnamed", ["remove", MISNAMED.replace("--", "/"), "--yes", "--json"], None),
    ("misnamed_alias_json", "misnamed", ["remove", "qwen35-4b-optimized-speed-v2", "--yes", "--json"], None),
    ("misnamed_folder_json", "misnamed", ["remove", MISNAMED, "--yes", "--json"], None),
    ("misnamed_repo_text", "misnamed", ["remove", MISNAMED.replace("--", "/"), "--yes"], None),
    ("misnamed_repo_dry_run_json", "misnamed", ["remove", MISNAMED.replace("--", "/"), "--dry-run", "--json"], None),
    ("misnamed_repo_missing_ok_json", "misnamed", ["remove", MISNAMED.replace("--", "/"), "--missing-ok", "--json"], None),
    (
        "misnamed_repo_cache_dir_json",
        "misnamed",
        ["remove", MISNAMED.replace("--", "/"), "--cache-dir", "$TMP/models", "--yes", "--json"],
        None,
    ),
    ("misnamed_bare_json", "misnamed_bare", ["remove", MISNAMED.replace("--", "/"), "--yes", "--json"], None),
    ("misnamed_bare_alias_json", "misnamed_bare", ["remove", "qwen35-4b-optimized-speed-v2", "--yes", "--json"], None),
    ("misnamed_bare_folder_json", "misnamed_bare", ["remove", MISNAMED.split("--", 1)[1], "--yes", "--json"], None),
    # Refs that must never reach a deletion.
    ("traversal_json", "rm", ["remove", "../outside", "--yes", "--json"], None),
    ("traversal_text", "rm", ["remove", "../outside", "--yes"], None),
    ("traversal_inner_json", "rm", ["remove", "a/../../b", "--yes", "--json"], None),
    ("traversal_inner_text", "rm", ["remove", "a/../../b", "--yes"], None),
    ("dotdot_json", "rm", ["remove", "..", "--yes", "--json"], None),
    ("dot_json", "rm", ["remove", ".", "--yes", "--json"], None),
    ("owner_dotdot_json", "rm", ["remove", "Owner/..", "--yes", "--json"], None),
    ("absolute_json", "rm", ["remove", "$TMP/outside", "--yes", "--json"], None),
    ("home_json", "rm", ["remove", "~", "--yes", "--json"], None),
    ("backslash_json", "rm", ["remove", "Owner\\Complete", "--yes", "--json"], None),
    ("three_parts_json", "rm", ["remove", "Owner/Complete/more", "--yes", "--json"], None),
    ("models_prefix_json", "rm", ["remove", "models/Owner--Complete", "--yes", "--json"], None),
    ("empty_json", "rm", ["remove", " ", "--yes", "--json"], None),
    ("empty_text", "rm", ["remove", "", "--yes"], None),
    # More than one root.
    (
        "two_copies_json",
        "rm",
        ["remove", "Owner/Complete", "--model-search-dir", "$TMP/extra", "--yes", "--json"],
        None,
    ),
    (
        "two_copies_text",
        "rm",
        ["remove", "Owner/Complete", "--model-search-dir", "$TMP/extra", "--yes"],
        None,
    ),
    (
        "two_copies_cache_dir_json",
        "rm",
        [
            "remove", "Owner/Complete", "--cache-dir", "$TMP/models",
            "--model-search-dir", "$TMP/extra", "--yes", "--json",
        ],
        None,
    ),
    (
        "discovery_only_json",
        "rm",
        ["remove", "Only--Extra", "--model-search-dir", "$TMP/extra", "--yes", "--json"],
        None,
    ),
    (
        "discovery_only_text",
        "rm",
        ["remove", "Only--Extra", "--model-search-dir", "$TMP/extra", "--yes"],
        None,
    ),
    ("discovery_only_not_listed_json", "rm", ["remove", "Only--Extra", "--yes", "--json"], None),
    # `models delete` and its alias `rm`.
    ("models_rm_yes_json", "rm", ["models", "rm", "Owner/Complete", "--yes", "--json"], None),
    ("models_delete_yes_text", "rm", ["models", "delete", "Owner--Complete", "-y"], None),
    ("models_delete_dry_run_text", "rm", ["models", "delete", "Owner/Complete", "--dry-run"], None),
    ("models_delete_dry_run_json", "rm", ["models", "delete", "Owner/Complete", "--dry-run", "--json"], None),
    ("models_delete_notfound_text", "rm", ["models", "delete", "Nope/X"], None),
    ("models_delete_notfound_missing_ok_text", "rm", ["models", "delete", "Nope/X", "--missing-ok"], None),
    ("models_delete_notfound_missing_ok_json", "rm", ["models", "delete", "Nope/X", "--missing-ok", "--json"], None),
    ("models_top_json_rm", "rm", ["models", "--json", "rm", "Owner/Complete", "-y"], None),
    (
        "models_top_cache_dir_rm",
        "rm",
        ["models", "--cache-dir", "$TMP/models", "rm", "Owner/Complete", "-y", "--json"],
        None,
    ),
    (
        "models_top_search_dir_rm",
        "rm",
        ["models", "--model-search-dir", "$TMP/extra", "rm", "Owner/Complete", "-y", "--json"],
        None,
    ),
    (
        "models_sub_cache_dir_rm",
        "rm",
        ["models", "rm", "Only--Extra", "--cache-dir", "$TMP/extra", "-y", "--json"],
        None,
    ),
    ("models_rm_confirm_required_json", "rm", ["models", "rm", "Owner/Complete", "--json"], None),
    ("models_rm_confirm_required_text", "rm", ["models", "delete", "Owner/Complete"], None),
    ("models_rm_traversal_json", "rm", ["models", "rm", "../outside", "-y", "--json"], None),
    ("models_rm_traversal_text", "rm", ["models", "rm", "../outside", "-y"], None),
    ("models_rm_symlink_json", "rm", ["models", "rm", "Linked", "-y", "--json"], None),
    ("models_rm_prompt_no", "rm", ["models", "rm", "Owner/Complete"], "no\n"),
]

CLI = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import mtplx, mtplx.cli\n"
    "assert mtplx.__file__.startswith(sys.argv[1]), mtplx.__file__\n"
    "sys.exit(mtplx.cli.main(sys.argv[2:]))\n"
)


def listing(root: Path) -> list[str]:
    """Every path under `root`, relative, sorted; a symlink as `path -> target`,
    never followed."""

    found: list[str] = []

    def walk(directory: Path) -> None:
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for child in children:
            relative = Path(child.path).relative_to(root).as_posix()
            if child.is_symlink():
                found.append(f"{relative} -> {os.readlink(child.path)}")
            elif child.is_dir(follow_symlinks=False):
                found.append(relative + "/")
                walk(Path(child.path))
            else:
                found.append(relative)

    walk(root)
    return sorted(found)


def run_cli(python: str, argv: list[str], tmp: Path, env: dict[str, str], stdin: str | None):
    command = [python, "-I", "-c", CLI, str(REPO), *argv]
    if stdin is None:
        return subprocess.run(
            command, cwd=tmp, env=env, capture_output=True, check=False, stdin=subprocess.DEVNULL
        )
    master, slave = pty.openpty()
    try:
        os.write(master, stdin.encode("utf-8"))
        return subprocess.run(
            command, cwd=tmp, env=env, capture_output=True, check=False, stdin=slave
        )
    finally:
        os.close(slave)
        os.close(master)


def record(name: str, setup: str, argv: list[str], stdin: str | None, python: str, tmp_root: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="mtplx-cli-remove-", dir=tmp_root)).resolve()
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
        done = run_cli(python, real_argv, tmp, env, stdin)
        after = settings.read_bytes() if settings.exists() else None
        settings_after = after.decode("utf-8") if after is not None and after != before else None
        paths_after = listing(tmp)
        # Nothing may reach the folder no case is allowed to touch.
        if "outside/sentinel.txt" not in paths_after or "outside/linked-pack/config.json" not in paths_after:
            raise SystemExit(f"{name}: a case reached {tmp}/outside")

        def scrub(text: str) -> str:
            return text.replace(str(tmp), "$TMP")

        return {
            "argv": argv,
            "stdin": stdin,
            "exit_code": done.returncode,
            "stdout": scrub(done.stdout.decode("utf-8")),
            "stderr": scrub(done.stderr.decode("utf-8")),
            "settings_after": scrub(settings_after) if settings_after is not None else None,
            "paths_after": paths_after,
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
    for name, setup, argv, stdin in CASES:
        case = record(name, setup, argv, stdin, args.python, tmp_root)
        file = f"{name}.json"
        (OUT / file).write_text(json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        index["cases"].append({"name": name, "argv": argv, "setup": setup, "stdin": stdin, "file": file})
        print(f"{name}: exit {case['exit_code']}", file=sys.stderr)
    (OUT / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
