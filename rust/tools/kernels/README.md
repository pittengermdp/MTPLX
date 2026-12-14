# Kernel fixtures

Recorded inputs and outputs of Python's native primitives, for the Rust kernels' bit-identity
tests. The tensors live outside the repository (1.1 GB for the QSA cases). The manifest beside each
script is checked in. It holds every tensor's SHA-256, the MLX version, the device and Python's
timing. A test checks each fixture against the manifest before it compares anything.

## QSA sparse-GQA (`qsa_sparse_gqa_record.py`)

The runtime venv's installed `mtplx_qsa_kernels` is production's build. On MP-M5 its metallib
holds only the GQA-12 (Flash-Next) specializations, so record against a build of this
checkout's `native_extensions/qsa_kernels`, which instantiates GQA 8 (Qwen4-35B-A3B) too:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
OUT=/tmp/qsa-ext
cmake -S native_extensions/qsa_kernels -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PY" -DMLX_DIR="$SITE/mlx/share/cmake/MLX" \
  -Dnanobind_DIR="$SITE/nanobind/cmake" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$OUT/pkg/mtplx_qsa_kernels"
cmake --build "$OUT/build"
cp native_extensions/qsa_kernels/mtplx_qsa_kernels/__init__.py "$OUT/pkg/mtplx_qsa_kernels/"
```

Then record from the repository root (add `--time` to time Python's primitive at each case):

```bash
PYTHONPATH="$PWD:$OUT/pkg" "$PY" rust/tools/kernels/qsa_sparse_gqa_record.py --time
```

The fixtures go to `~/Library/Caches/MTPLX/kernel-fixtures/qsa_sparse_gqa`, or under
`$MTPLX_KERNEL_FIXTURES` when it is set. The inputs come from fixed seeds, so a re-recording
reproduces the manifest's hashes. The tests:

```bash
cd rust
cargo test -p mtplx-qwen4 qsa_sparse -- --nocapture
cargo test --release -p mtplx-qwen4 qsa_sparse -- --ignored --nocapture
```

The first is the bit-identity test. It skips, and says so, when the fixtures are absent. The
second times the Rust kernel at each case beside the manifest's Python median. Run it on a quiet
GPU, interleaved with `--time` re-recordings.

Set `MTPLX_KERNEL_FIXTURES_REQUIRED=1` (or `true`, `yes`, `on`) where a pass must mean the kernel
was compared, such as a gate run before a push. Then a missing or partial fixture set fails both
tests, naming the missing cases, instead of skipping them. Unset, the default, they skip as above.
