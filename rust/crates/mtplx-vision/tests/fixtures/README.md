Generated fixtures for the mtplx-vision Rust tests. Every file here is the
output of the Python oracle: `rust/tools/vision/make_fixtures.py` only calls
the functions in `mtplx/vision/` and `mtplx/server/openai.py` (it never
re-implements them) and writes their results. Regenerate with

    PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -B rust/tools/vision/make_fixtures.py --out rust/crates/mtplx-vision/tests/fixtures

run from the repository root; the script deletes and recreates the output
directory, and two runs give byte-identical files.
