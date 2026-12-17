# MTP merge-loss probe

Measures how much of a trained LoRA residual survives
`merge_installed_mtp_lora_adapters` — the path in `mtplx/mtp_adapters.py` that
bakes an FP32 sidecar adapter into its base linear and casts the sum to BF16:

```python
base_weight = mx.dequantize(...).astype(mx.float32)
delta = (mx.matmul(module.lora_b, module.lora_a) * scaling).astype(mx.float32)
merged_weight = (base_weight + delta).astype(mx.bfloat16)
```

A residual smaller than half the BF16 step at that weight cannot move the rounded
result, so the merge discards it. This is the same measurement Probe A of
`dissecting-ai.dev/writing/qwen4-rl-recipes-and-mcp` reports for its own merge,
where 73.59% of 1,405,091,840 adapted weights fell below half a BF16 ULP.

## Run

```sh
export PATH="$HOME/.cargo/bin:$PATH"          # the pinned nightly, not Homebrew
cd rust && cargo build -p mtplx-forge --bin mtplx-merge-probe

~/.cargo-target/debug/mtplx-merge-probe \
  --adapter ~/.mtplx/MTPLX-*/Contents/Resources/StepAdapters/c4-mtp-adapter-*.npz \
  --pack    ~/.mtplx/models/<pack>/mtp.safetensors \
  --dump-head 8192
```

`--dump-head N` emits N leading dequantized weights per tensor as raw **f32 bit
patterns** (`head_bits`) as well as shortest-round-trip decimals, so another
implementation can be compared bitwise rather than through rounded text.

Flags: `--bits` overrides the recipe block (required when a pack's metadata
contradicts its own geometry); `--mode auto|exact|coupled`; `--scale-grid` sets the
residual-magnitude sensitivity multipliers; `--dump-head` as above.

## What it reports

Per measured tensor: the shape, the precision the file's geometry implies
(`Q8/g64`), the distribution of BF16 half-steps and of the pack's own stored
half-steps, and a tally at each grid scale. Pooled over tensors by element count
— never by averaging percentages — under `pooled_over_measured_tensors`.

Two criteria, because "vanished" has two readings:

- `below_half_step_pct` — `|delta| < 0.5 * step(bf16, weight)`;
- `unchanged_on_cast_pct` — `bf16(weight + delta) == bf16(weight)`, which is what
  a merged pack actually loses.

They agree to ~0.1% here because the base is already on the BF16 grid.

## Pairing modes, and which numbers are measurements

`exact` walks each weight against the residual that would really be merged into
it; it needs the sidecar and the pack to agree on geometry. `coupled` walks the
real weight and draws each residual magnitude from the real adapter's empirical
multiset — both marginals are measured, only their joint is assumed independent.

**The shipped `c4-mtp-adapter-*-r4.npz` targets `Step-3.7-Flash` (hidden 4096,
vocab 128896). No pack on this machine has that geometry**, so every local
number is coupled, not exact. The probe records each refusal under
`exact_pairings` rather than working around it.

## Verification

`crosscheck.py` recomputes the same quantities through routes that share no code
with the probe, and all four must hold:

1. the sidecar read through `numpy` rather than the probe's zip/npy parser;
2. the dequantized base — **bitwise**, `mx.dequantize` against `head_bits`;
3. the BF16 step — by adding one to the 16-bit pattern, not by exponent
   subtraction;
4. the coupled rate — exactly, via `searchsorted(pool, half_step)`, so no random
   draw is shared with the probe's.

```sh
"<MTPLX runtime venv>/bin/python3" rust/tools/merge-probe/crosscheck.py \
  --pack ~/.mtplx/models/<pack> --adapter <sidecar.npz> --out report.json
```

Two semantics this caught, both of which the probe now implements:

- `mx.dequantize` returns **bfloat16**, so the base entering the merge is always a
  BF16 grid point; keeping the probe's base in raw f32 arithmetic left ~75% of
  elements off-grid and inflated the vanishing rate.
- the affine step is selected by `row * groups + column / group_size`; dividing
  by the group *count* instead of the group *width* shifted every magnitude.

With those fixed the head dumps agree bitwise, 0 differing elements of 8,192 on
every measured tensor.

## Measured on Qwen4-35B-A3B

Optimized-Quality, `mtp.safetensors`, 27,262,976 elements across
`q_proj`/`k_proj`/`v_proj`/`o_proj`, paired with the real r4 sidecar's residual
magnitudes (median |delta| 2.18e-5 against a median BF16 half-step of 3.05e-5):

| residual scale | below half-step | unchanged on cast | below half the pack grid |
|---|---|---|---|
| 0.25x | 86.19% | 86.12% | 100.00% |
| 0.5x  | 75.76% | 75.68% | 99.98% |
| **1.0x (as trained)** | **61.48%** | **61.39%** | **99.54%** |
| 2x    | 45.33% | 45.24% | 96.29% |
| 4x    | 30.23% | 30.16% | 85.72% |
| 8x    | 18.36% | 18.32% | 67.36% |

So merging this adapter into this trunk discards about **61% of its elements at
the BF16 cast**, and about **99.5% of them again** if the result is re-encoded
into the pack's own 8-bit grid. Compare 73.59% for the article's r=16/80-step
merge: same order, reached here by a rank-4 adapter that is a decade smaller in
magnitude.

Four of the sidecar's twenty declared targets (`q_proj`, `k_proj` in both MTP
layers) hold exactly zero residual — their `.npy` members compress to ~100% —
and every target's `depth_scales` is `[1.0, 1.0, 0.0]`, so the adapter is off at
draft depth 3 regardless of rounding.

## The pack-metadata finding

Optimized-Speed's `config.json` states `mtplx_recipe.mtp = {bits: 4,
group_size: 32}`, but its `mtp.safetensors` is byte-identical to
Optimized-Quality's `q_proj` tensor (`e3343d6b6af5cf8c`, `[8192, 512]` packed
against `[8192, 32]` scales), which is the 8-bit / group-64 geometry. The file
cannot carry a group size of 32 at any bit width, and `mx.dequantize` reproduces
it exactly at 8.

The probe therefore **refuses** a run whose recipe contradicts the file's geometry
and names the tensor, the stated group size and the geometric one. Read naively,
the Speed metadata makes `q_proj` a `Q4/g128` tensor, which inflates the measured
vanishing rate to 98.62% on a base that does not exist. Overridden with
`--bits 8`, the Speed trunk measures **61.3891% — identical to Quality to four
decimal places, over the same 27,262,976 elements**, because the two packs ship the
same MTP weights.

Two consequences worth separating:

- the MTP trunk's precision is not what `mtplx_recipe.mtp` says for at least one
  shipped pack, so anything that sizes, audits or reasons about MTP memory from
  that block is working from a wrong number;
- the 98.62% figure is the artifact of that metadata, not a result. It is recorded
  here only so nobody reports it as a finding.
