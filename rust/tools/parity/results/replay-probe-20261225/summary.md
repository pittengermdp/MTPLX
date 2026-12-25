# Replay probe: bits survive compilation, custom kernels do not compile (2026-12-25)

Question this settles: `results/graph_build_cost.rs` bounded compiled replay at ~1.0-1.9 ms of the 2.65-2.80 ms
served gap, which made it the apparent top lever — but it costs a restructure of `Cache` (`KvCache.keys/values` out
of `Option<Array>`, the write offset as a graph input, because `compile_with_state` binds state through
`Updatable`). Two things had to be true before spending that effort, and only one is.

## Measured, by `crates/mtplx-mlx/tests/compile_bit_identity.rs`

| case | elements differing | max abs diff |
| --- | --- | --- |
| elementwise `sigmoid`/`mul`/`add`, compiled vs run as the engine runs it | **0** | 0e0 |
| dense matmul `[64,128]x[128,64]`, compiled vs eager | **0** | 0e0 |
| shapeless vs shaped trace of the same graph | **0** | 0e0 |
| one cached trace reused across 4 different inputs | **0** | 0e0 |
| `fwht32` — a real `mx.fast.metal_kernel` — compiled | **REFUSED** | `[Primitive::output_shapes] CustomKernel cannot infer output shapes` |

Assertions are on the **count of differing elements**, not `max == 0.0`: same claim, no float equality, and the
magnitude is printed alongside so a future mismatch reports its size rather than only its existence.

## Reading

**Bit-identity is not the obstacle.** The `lib.rs` warning that a compiled `silu` is not bit-identical to
`x * sigmoid(x)` as two kernels does *not* generalize: that compares a compiled activation against a different op
sequence, whereas replay would trace the *same* sequence. Every same-ops case here is exact, and trace reuse across
inputs is exact too, so a cached program does not leak state between tokens.

**MLX's tracing path excludes custom kernels, and that is fatal to the plan as scoped.** The port's expert tile
launches, its rotations, and its `gather_qmm` paths are all `mx.fast.metal_kernel`. The refusal is inside MLX core
for the pinned 0.32.2: the Rust binding *does* declare output shapes
(`mlx-sys/src/mlx-c/mlx/c/fast.cpp` passes `config.output_shapes`), so this is not a missing argument that the port
could supply. Provenance limit, stated because it matters: the core headers are not vendored in this checkout, so
the attribution rests on the error's own tag plus the shim's declared shapes, not on reading the raising code.

**Consequence — the ordering flips.** A replayed decode step cannot contain the launches, so replay would cover
only the ~830 cheap elementwise/reshape nodes at 0.15-0.34 µs: **a few tenths of a millisecond, not 1-1.9 ms.** The
cache restructure is not worth that, and `compiled-decode-step-replay-deferred` should stay deferred for a *new*
reason — not the `Option<Array>` difficulty alone, but because the hot ops are untraceable.

What remains is **kernel fusion**, now with a second and measured justification: eliminating a `metal_kernel`
removes ~1.4 µs of host construction per launch on top of the bytes, and the port issues ~490 of them per forward
(101 rotations, 101 tiles, 291 affine `gather_qmm`). Python's folded design runs ~120 per forward — so the host
construction difference alone is roughly 0.5 ms/token, and the GPU-side difference is the larger part of the gap.

## Not asserted, deliberately

The `fwht32` refusal prints rather than asserts. If a future MLX can trace custom kernels, that branch stops
firing and the test still passes — because "MLX 0.32.2 cannot" is a version fact, not a property this repo should
freeze into a failure. The moment it changes, replay becomes worth revisiting, and the print is the record of what
was true when the decision was made.

Gates at commit: 21 suites green in release across mtplx-mlx/qwen4/engine, 4 passed in debug, `clippy
--all-targets --release` 0 warnings, `cargo fmt --all -- --check` rc 0, hygiene rc 0.
