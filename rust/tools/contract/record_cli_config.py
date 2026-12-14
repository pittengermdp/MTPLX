#!/usr/bin/env python3
"""Record Python's `mtplx config` for the Rust port's `mtplx-rs config`.

Run from the repository root with the runtime venv's interpreter:

    "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/contract/record_cli_config.py

Every case runs `mtplx.cli.main(argv)` in a subprocess with a fresh temporary HOME and
the config file inside it, so the real `~/.mtplx` is never read or written. The
temporary directory's path is replaced by the literal `$TMP` in everything stored.
Output: rust/crates/mtplx-cli/tests/fixtures/cli/config/{index.json,<case>.json}.
Rerunning it leaves the fixtures unchanged.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "rust" / "crates" / "mtplx-cli" / "tests" / "fixtures" / "cli" / "config"
CONFIG = "$TMP/config.toml"

# `$TMP` in an argv entry is the case's temporary directory.
POPULATED = (
    "# my config\n"
    'model = "mtplx/Some-Model"   # the model\n'
    'model_dirs = ["/a", "/b"]\n'
    'profile = "turbo"\n'
    "max_active_requests = 4\n"
    "batch_wait_ms = 12\n"
    "temperature = 0.7\n"
    "allow_swap = true\n"
    'embedding_models = "solo-embed"\n'
    'unknown_key = "kept"\n'
    "\n"
    "[custom]\n"
    "# a comment in the table\n"
    'note = "hello"\n'
)
WITH_COMMENT = (
    "# MTPLX user configuration\n"
    "# the model to serve\n"
    'model = "old/Model"\n'
    "# profile comment\n"
    'profile = "stable"\n'
    "\n"
    "[custom]\n"
    "model = 'table key stays'\n"
)
MULTILINE = (
    "# keep me\n"
    "model_dirs = [\n"
    '  "/one",  # first\n'
    '  "/two",\n'
    "]\n"
    'note = """\n'
    "two\n"
    'lines"""\n'
    "context_window = 8192\n"
    "\n"
    "[[array_table]]\n"
    "x = 1\n"
)

CASES: list[tuple[str, list[str], str | None]] = []


def case(name: str, argv: list[str], before: str | None = None) -> None:
    CASES.append((name, argv, before))


def cfg(*rest: str) -> list[str]:
    return [*rest, "--config", CONFIG]


case("show_missing_text", cfg("config", "show"))
case("show_missing_json", cfg("config", "show", "--json"))
case("show_populated_text", cfg("config", "show"), POPULATED)
case("show_populated_json", cfg("config", "show", "--json"), POPULATED)
case(
    "show_coerced_values",
    cfg("config", "show"),
    'profile = "SAFE"\ncontext_window = "64k"\nallow_swap = 1\ntop_p = 3\n'
    'thermal_control = ""\nreasoning = 5\nembedding_models = ["a", " ", 7]\n'
    'paged_kv_quantization = "8bit"\nreranker_models = "r"\n',
)
case("show_bad_profile_kept", cfg("config", "show", "--json"), 'profile = "nope"\n')
case("show_malformed", cfg("config", "show"), "model = \n")
case("set_string_existing_comment", cfg("config", "set", "model", "org/New-Model"), WITH_COMMENT)
case("set_string_json", cfg("config", "set", "model", "org/New-Model", "--json"), WITH_COMMENT)
case("set_string_unicode", cfg("config", "set", "model_dir", "/Users/modèle/😀 dir"), WITH_COMMENT)
case("set_string_quote_backslash", cfg("config", "set", "model", 'a"b\\c\td'), None)
case("set_missing_file", cfg("config", "set", "reasoning", "on"))
case("set_bool_true", cfg("config", "set", "allow_swap", "true"), POPULATED)
case("set_bool_yes", cfg("config", "set", "experimental_mtp_cohorts", "Yes"), POPULATED)
case("set_bool_zero", cfg("config", "set", "retrieval_trust_remote_code", "0"), POPULATED)
case("set_bool_bad", cfg("config", "set", "allow_swap", "maybe"), POPULATED)
case("set_int", cfg("config", "set", "max_active_requests", "8"), POPULATED)
case("set_int_underscore", cfg("config", "set", "context_window", "1_000"), POPULATED)
case("set_int_bad", cfg("config", "set", "context_window", "64k"), POPULATED)
case("set_int_low", cfg("config", "set", "top_k", "0"), POPULATED)
case("set_int_zero_ok", cfg("config", "set", "retrieval_max_tokens", "0"), POPULATED)
case("set_int_negative", cfg("config", "set", "retrieval_max_tokens", "-5"), POPULATED)
case("set_float", cfg("config", "set", "temperature", "0.25"), POPULATED)
case("set_float_integral", cfg("config", "set", "batch_wait_ms", "100"), POPULATED)
case("set_float_exponent", cfg("config", "set", "top_p", "1e-5"), POPULATED)
case("set_float_big_exponent", cfg("config", "set", "retrieval_idle_timeout", "1e16"), POPULATED)
case("set_float_nan", cfg("config", "set", "temperature", "nan"), POPULATED)
case("set_float_inf", cfg("config", "set", "temperature", "inf"), POPULATED)
case("set_float_bad", cfg("config", "set", "top_p", "warm"), POPULATED)
case("set_float_negative_timeout", cfg("config", "set", "retrieval_idle_timeout", "-1"), POPULATED)
case("set_list", cfg("config", "set", "model_dirs", '["/x", " /y "]'), POPULATED)
case("set_list_empty", cfg("config", "set", "model_dirs", "[]"), POPULATED)
case("set_list_bad_json", cfg("config", "set", "model_dirs", "/x"), POPULATED)
case("set_list_bad_item", cfg("config", "set", "model_dirs", '["/x", ""]'), POPULATED)
case("set_list_multiline_replace", cfg("config", "set", "model_dirs", '["/new"]'), MULTILINE)
case("set_profile", cfg("config", "set", "profile", "Turbo"), POPULATED)
case("set_profile_alias", cfg("config", "set", "profile", "safe"), POPULATED)
case("set_profile_auto", cfg("config", "set", "profile", " AUTO "), POPULATED)
case("set_profile_bad", cfg("config", "set", "profile", "warp"), POPULATED)
case("set_thermal_bad", cfg("config", "set", "thermal_control", "hot"), POPULATED)
case("set_paged_kv", cfg("config", "set", "paged_kv_quantization", "8bit"), POPULATED)
case("set_paged_kv_bad", cfg("config", "set", "paged_kv_quantization", "q3"), POPULATED)
case("set_scheduler_bad", cfg("config", "set", "scheduler_mode", "fast"), POPULATED)
case("set_scheduler", cfg("config", "set", "scheduler_mode", "mtp_batch"), POPULATED)
case("set_batching_bad", cfg("config", "set", "batching_preset", "x"), POPULATED)
case("set_ssd_bad", cfg("config", "set", "ssd_session_cache", "maybe"), POPULATED)
case("set_ram_policy_bad", cfg("config", "set", "ram_session_cache_policy", "huge"), POPULATED)
case("set_reasoning_bad", cfg("config", "set", "reasoning", "maybe"), POPULATED)
case("set_precision_bad", cfg("config", "set", "precision", "fine"), POPULATED)
case("set_reasoning_effort", cfg("config", "set", "reasoning_effort", "xhigh"), POPULATED)
case("set_reasoning_effort_bad", cfg("config", "set", "reasoning_effort", "max"), POPULATED)
case("set_client_terminal", cfg("config", "set", "pi_opens_in", "terminal"), POPULATED)
case("set_client_app", cfg("config", "set", "codex_opens_in", "mtplx-app"), POPULATED)
case("set_duplicate_key_refused", cfg("config", "set", "model", "m"), 'model = "a"\nmodel = "b"\n')
case("set_multiline_file_scalar", cfg("config", "set", "context_window", "4096"), MULTILINE)
case("set_new_key_before_table", cfg("config", "set", "top_p", "0.9"), "a = 1\n\n\n[t]\nb = 2\n")
case("set_crlf_file", cfg("config", "set", "model", "m"), 'model = "x"\r\n# c\r\n')
case("set_dry_run", cfg("config", "set", "model", "dry/Run", "--dry-run"), POPULATED)
case("set_dry_run_json", cfg("config", "set", "top_k", "5", "--dry-run", "--json"), POPULATED)
case("set_unknown_key", cfg("config", "set", "nonsense", "1"), POPULATED)
case("set_key_padded", cfg("config", "set", " model ", " padded "), POPULATED)
case("set_malformed", cfg("config", "set", "model", "m"), "model = \n")
case("set_malformed_dry_run", cfg("config", "set", "model", "m", "--dry-run"), "[unclosed\n")
case("unset_set_key", cfg("config", "unset", "model"), POPULATED)
case("unset_set_key_json", cfg("config", "unset", "model_dirs", "--json"), POPULATED)
case("unset_multiline_key", cfg("config", "unset", "model_dirs"), MULTILINE)
case("unset_unset_key", cfg("config", "unset", "top_k"), POPULATED)
case("unset_unset_key_json", cfg("config", "unset", "top_k", "--json"), POPULATED)
case("unset_missing_file", cfg("config", "unset", "model"))
case("unset_dry_run", cfg("config", "unset", "model", "--dry-run"), POPULATED)
case("unset_dry_run_json", cfg("config", "unset", "model", "--dry-run", "--json"), POPULATED)
case("unset_unknown_key", cfg("config", "unset", "nonsense"), POPULATED)
case("unset_malformed", cfg("config", "unset", "model"), "model = \n")
case("reset_yes", cfg("config", "reset", "--yes"), POPULATED)
case("reset_yes_json", cfg("config", "reset", "--yes", "--json"), POPULATED)
case("reset_yes_missing", cfg("config", "reset", "--yes"))
case("reset_dry_run", cfg("config", "reset", "--dry-run"), POPULATED)
case("reset_dry_run_json", cfg("config", "reset", "--dry-run", "--json"), POPULATED)
case("reset_noninteractive", cfg("config", "reset"), POPULATED)
case("reset_noninteractive_json", cfg("config", "reset", "--json"), POPULATED)

DRIVER = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from mtplx.cli import main\n"
    "raise SystemExit(main(sys.argv[2:]))\n"
)

SCRUBBED_ENV = (
    "MTPLX_CONFIG",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "MTPLX_API_KEY",
    "MTPLX_AUTH",
)


def run_case(name: str, argv: list[str], before: str | None, scratch: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="cfgcase-", dir=scratch))
    try:
        home = str(tmp)
        config = tmp / "config.toml"
        if before is not None:
            config.write_bytes(before.encode("utf-8"))
        env = dict(os.environ)
        for key in SCRUBBED_ENV:
            env.pop(key, None)
        env.update(
            HOME=home,
            MTPLX_APP_SETTINGS_PATH=str(tmp / "settings.json"),
            MTPLX_MODEL_DIR=str(tmp / "models"),
        )
        real = [item.replace("$TMP", home) for item in argv]
        done = subprocess.run(
            [sys.executable, "-I", "-c", DRIVER, str(ROOT), *real],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=300,
        )
        after = config.read_bytes().decode("utf-8") if config.exists() else None
        leftovers = sorted(p.name for p in tmp.iterdir() if p.name != "config.toml")
        if leftovers:
            raise SystemExit(f"{name}: unexpected files left in the temp dir: {leftovers}")

        def scrub(text: str) -> str:
            return text.replace(home, "$TMP")

        return {
            "argv": argv,
            "exit_code": done.returncode,
            "stdout": scrub(done.stdout.decode("utf-8")),
            "stderr": scrub(done.stderr.decode("utf-8")),
            "config_after": after,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    scratch = Path(os.environ.get("MTPLX_RECORD_SCRATCH") or tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.glob("*.json"):
        stale.unlink()
    index = []
    for name, argv, before in CASES:
        dump(OUT / f"{name}.json", run_case(name, argv, before, scratch))
        index.append({"name": name, "argv": argv, "config_before": before, "file": "config.toml"})
    dump(OUT / "index.json", {"python_package": "mtplx (this checkout)", "cases": index})
    print(f"recorded {len(index)} cases in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
