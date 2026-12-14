# Contract fixtures for `mtplx-rs bench`

`mtplx-rs bench` answers as Python's `mtplx bench` does for the actions that
need no model in the process: `compare`, `run --harness http`, `serve` and
`aime`. `record.py` runs Python's own code on a fixed grid of inputs and writes
what it answered into `rust/crates/mtplx-bench/tests/fixtures/python/`; the
Rust tests replay those answers without a model, a server or a GPU.

## Recording

Nothing here loads a model, so recording needs no lock and runs on any Mac with
the MTPLX runtime venv. From the repository root:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
PYTHONPATH=$PWD "$PY" -P rust/tools/contract/bench/record.py
```

`--only AREA ...` re-records some areas and leaves the others' files alone.
`index.json` names the Python version and commit. The fixtures hold CPython
3.14's `json` and `ast` error messages, so record with the runtime venv's
Python, not another.

## What each area holds

| Fixture | Python it records | Rust it checks |
|---|---|---|
| `pyjson.json` | `json.dumps` with and without `indent`, `sort_keys` and `ensure_ascii`, float `repr` | `mtplx_bench::pyjson` |
| `jsoncheck.json` | `json.loads` error messages (`JSONDecodeError` text, line and column) | `jsoncheck` |
| `validators.json`, `quality.json` | `validate_benchmark_output` and `summarize_benchmark_quality` (`validators/basic.py`) | `validators` |
| `aime_grade.json` | the boxed and `candidate_answer` markers, stable boundaries, the 400-character fallback and `grade` (`validators/aime.py`) | `aime` |
| `aime_declared.json` | `_extract_final_visible_answer` and its declared-answer heuristics (`runners/aime.py`) | `declared` |
| `suites.json` | `PROMPT_SUITES`, `prompt_suite_path`, `load_prompt_suite` and its errors, `BenchmarkRecord` lines | `suite` |
| `envelope.json` | `runtime_kpis.py`: token windows, the decode-trace summary, runtime metrics, strict gates, quality failures, acceptance smells, the console summary | `envelope` |
| `compare.json` | `_cmd_bench_compare_envelopes` on pairs of envelopes and nightly summaries, with each flag | `compare` |
| `serve.json` | `_cmd_bench_serve` against a local server whose routes answer ok, not ok, text, 401/403 and nothing | `tests/http.rs` |
| `aime_format.json` | the question line, the grid and the summary `bench aime` prints | `aime_report` |
| `aime_runner.json` | `AIMERunner` on canned server-sent events through a fake `httpx`: the requests and cancels it sends, its events, and every line of its run file | `tests/aime.rs` |

`aime_runner.json` runs with the visible-submission pass off and the metrics
lookup stubbed, as `mtplx-rs bench aime` runs; `volatile_row_keys` and
`volatile_summary_keys` name the clock fields the test does not compare.
