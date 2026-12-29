# Production answer parity: the shared-expert prefill width, the oracle, and the lane ablations (2026-12-29)

Worktree: `rust-beat-python`. Scope: the served answer-parity gaps against live
production 3.0 — autumn (35-token prompt), the 3,523-token repeated prompt,
target-only AR after "The ocean stretches beyond", and a reusable
production-matching quality oracle.

## 1. Autumn: the `MTPLX_FUSED_GATE_UP=1` prefill mechanism

The README's earlier note — Python's `MTPLX_FUSED_GATE_UP=1` changes a prefill
body of more than 32 rows (unchanged at 32, changed at 33) while the port's
pairing is bit-inert — is a feature of **MLX 0.32.2's affine
`quantized_matmul`**, not of the routed `lut4_lm` pairing.

Python's `_fuse_gate_up_sanitize` builds `_FusedGateUpMLP` for the shared
expert: `gu_weight = concatenate([gate_proj, up_proj], axis=0)`. On the
Optimized-Speed pack that is one affine 8-bit group-64 projection of
**1,024** output rows (2 * 512), where the unfused arm runs two **512**-row
projections. The router stays its own 256-row projection in both arms.

On this machine (`applegpu_g17s`, M5 Max, MLX 0.32.2) an affine quantized
matmul with N output rows and M input rows rounds as follows (deterministic
integer-derived packed weights and inputs; see
[`fused-gateup-prefill-ref.json`](../fused-gateup-prefill-ref.json), written by
[`fused_gateup_prefill_ref.py`](../fused_gateup_prefill_ref.py)):

| rows | N=1024 fused gu vs two N=512 (production arm) | router N=256 vs its joined 1280 slice | fused gu vs joined 1280 slice |
| ---: | :---: | :---: | :---: |
| 1, 8, 32 | **equal** | **equal** | **equal** |
| 33, 34, 35, 48, 64, 128, 256, 511 | **different** | **different** | **different** (through 256) |
| 512, 513, 600, 1024 | **equal** (Python's rows >= 512 `_projection` uses DQ-GEMM) | **different** | **equal** |
| 1025, 1280, 2048, 3523 | **equal** | **equal** | **equal** |

(Plain qmm at 512 still differs between N=1024 and N=512; Python's production
shared projection switches to dequantize + dense matmul from 512 rows, which
removes that particular difference. The port's `wide_rows` lane requires
`out_features >= 2048`, so it keeps qmm for N=512/1024; the fixture checks
that Python's production DQ-GEMM at the fused N=1024 has the same bits as the
port's qmm at every row count.)

The port's measured M5 glue leaves `Fusion::MoeJoin` **off** (and joins the
router with the shared gate/up only on some other configs). Before this batch
`SparseMoe::load` therefore ran the shared expert as two 512-row projections:
Python's *unfused* arm. That predicts exactly the observed boundary:

- 30-token ocean: rows <= 32 → fused and unfused bits equal → the port matched.
- 35-token autumn: rows 34/35 → fused and unfused bits differ from the first
  token's prefill forward → the port diverged after a shared prefix.
- 39-token arithmetic: rows 38/39 differ but the answer "391" is robust.
- 3,523-token prompt: chunks >= 1025 rows → equal; this mechanism does not
  explain the long-prompt divergence.
- AR: prefill body 29 rows <= 32 and decode rows 1 → equal; not the AR cause.

### Port fix (`crates/mtplx-qwen4/src/moe.rs`)

`SparseMoe::load` now mirrors Python's shared-expert layout:

- `MTPLX_FUSED_GATE_UP` is read as Python's `_fuse_gate_up_sanitize` reads it:
  truthy env, or a `lut4_lm` pack with the variable not explicitly falsy.
  For the Optimized-Speed pack (lut4 routed gate/up) that is on by default;
  for a pure affine pack it is off unless requested.
- When on, the shared `gate_proj` and `up_proj` are concatenated along their
  output rows into one 1,024-row `QuantizedLinear` (`join_shared_gate_up`),
  split after the matmul (`split_shared_gate_up`) and fed to the shared down
  projection and gate. The router remains its own 256-row projection.
- `SparseMoe::load` no longer passes the router/shared parts to `MoeJoin`:
  Python always runs the router as `self.gate`, and a joined 1,280-row call
  rounds differently from the 256-row router for 33..1024 rows. (`Projections`
  still supports a joined construction; the module tests build one explicitly
  to pin the decode-width equivalence.)
- `GroupedMoe::fuse` takes the two row views of the fused shared pack for its
  own gate/up packing (`shared_halves`).

Tests in `moe.rs` (all 14 `moe::tests` pass):

- `fused_shared_gate_up_matches_pythons_width_boundaries`: builds the two
  layouts with the pack's geometry and pins output equality at 32 rows, 33,
  35, 64, 256, 512, 513 and 1024 against MLX's width boundary.
- `fused_shared_gate_up_matches_productions_prefill_fixture`: reconstructs the
  deterministic packed weights and inputs and checks router, separate gate/up,
  fused gate/up (1024), joined (1280) and Python's production fused digest at
  every fixture row count, including 33..511 and 3,523.
- `the_fused_switch_reads_the_pack_kind`: the two-clause switch reading for
  lut4 and affine packs.

### What else the 35-token autumn prompt needs

The shared-expert width fix repairs rows 0..33 of a `34 + 1` split, but the
port's block prefill currently ends with a **one-row decode finish** while
Python's block prefill is one whole-prompt forward. For rows >= 32 that finish
runs decode lanes (grouped MoE, one-row HC read, GDN step, dense-verify QSA)
instead of Python's prefill lanes (wide HC read, GDN prework, chunk/sorted
MoE, prefill dense QSA). The ocean 30-row prompt matched under the split by
coincidence of its near-ties; it is not evidence the split is production's
geometry. The prepared minimal change (not applied pending live confirmation,
`/tmp/lane_prefill_ge32.patch`, for `mtplx-engine/src/lane.rs`) makes
`prefill_whole_prompt` true for cold block lanes when `prompt.len() >= 32`
(Python's `verify_route_max_rows() == 31` boundary):

```rust
!restored
    && matches!(mode, LaneMode::Block { .. })
    && (prefill_all || width.chunk > base.chunk || prompt_tokens >= 32)
```

with the unit test pinning 31 false / 32 true and the existing wide/short
assertions updated. The live arm comparison `rs_turbo_block` vs
`rs_block_all` (whole-prompt `MTPLX_RS_BLOCK_PREFILL_ALL=1`) confirms the rule:
details in §3.

## 2. Production-matching quality oracle (`production_oracle.py`)

[`production_oracle.py`](../production_oracle.py) runs the five production
answer-parity cases under one bounded `/tmp/mtplx-heavy.lock` hold:

| case | arm | prompt / max tokens |
| --- | --- | --- |
| `ocean` | block | "Write one sentence about the ocean." / 48 |
| `arithmetic` | block | "What is 17 * 23? Answer with the number only." / 16 |
| `autumn` | block | "Explain in one sentence why leaves change color in autumn." / 48 |
| `long_repeat_3523` | block | `("The ocean is deep and old. " * 500).strip()` / 24 |
| `ar_ocean` | target-only AR | ocean prompt / 48 |

- Python arm: the overlay (`PYTHONPATH=~/.mtplx/overlay-hol/pkg`) with the seven
  live operator exports and the resolved production line, generation mode
  `mtp` (resolves to block-drafter) for block cases and `ar` for AR.
- Rust arm: `mtplx-rs serve --profile turbo` with the production line; wide
  prefill is granted from `MTPLX_RS_PROFILE=turbo`.
- Comparisons are exact on content, `finish_reason` and `usage`; missing cases
  are failures, and every divergence is printed with its first differing
  character. `--record-baseline` writes the Python answers to a reusable file
  (`production-oracle-expected.json`); `--rust-only --baseline ...` grades a
  Rust build against the recorded production answers without a Python load.
- Ports 18301/18302; never touches live production 8003; lock wait bounded.

Usage:

```bash
# live Python + Rust, record the baseline
python3 rust/tools/parity/production_oracle.py --both \
  --rust-bin /tmp/mtplx-rs-answer-parity-1219 \
  --out rust/tools/parity/results/production-oracle-20261229.json \
  --record-baseline rust/tools/parity/production-oracle-expected.json

# Rust only against the recorded production answers
python3 rust/tools/parity/production_oracle.py --rust-only \
  --rust-bin /tmp/mtplx-rs-answer-parity-1219 \
  --baseline rust/tools/parity/production-oracle-expected.json
```

## 3. Live ablations (pending heavy-lock slot)

The planned focused arms, run under `/tmp/mtplx-heavy.lock` with
`/tmp/mtplx-rs-answer-parity-1219` (sha256 `ed621835...`, includes the
wide-prefill/V3 changes and this batch's `moe.rs` fix):

- block: `py_turbo_block` (production), `py_block_fused_off` (`MTPLX_FUSED_GATE_UP=0`),
  `py_block_chunk34` (forces Python's 34 + 1 prefill on autumn),
  `py_block_deferred_off`, `py_block_wide_off` (3,523 control), `rs_turbo_block`,
  `rs_block_all` (`MTPLX_RS_BLOCK_PREFILL_ALL=1`), `rs_block_fused_off`,
  `rs_block_base2048` (3,523 with the old base geometry);
- AR: `py_turbo_ar`, `py_ar_compiled_off` (`MTPLX_COMPILED_GDN=0` and
  `MTPLX_QWEN4EXP_COMPILE=0`), `py_ar_hc_v3_off`, `py_ar_compiled_v3_off`,
  `py_ar_lanes_off`, `py_ar_moe_off`, `py_ar_ple_off`, `py_ar_qproduct_off`,
  `py_ar_hc_off`, `py_ar_qsa_dense_off`, `py_ar_opdiet_off`,
  `py_ar_gdn_fused_off`; `rs_turbo_ar`, `rs_ar_hc_v3_off`, `rs_ar_moe_off`,
  `rs_ar_ple_off`, `rs_ar_qsa_dense_off`, `rs_ar_gdn_step_off`,
  `rs_ar_qproduct_off`, `rs_ar_hc_off`, `rs_ar_lanes_off`.

**Result.** _Pending: the shared heavy lock was held by splash-native's R8
confirmation chain through this writing; the arms are queued and will be
recorded here and in `results/answer-parity-20261229.json`._

## 4. Static AR assessment

Python production AR enables `MTPLX_COMPILED_GDN=1` /
`MTPLX_QWEN4EXP_COMPILE=1`, `MTPLX_FUSED_GDN_STEP=1`,
`MTPLX_FUSED_HC_V3=1`, `MTPLX_QWEN4_MOE_COALESCED=1`, fast PLE decode and the
dense QSA verify lane. Its one context-dependent numeric path for AR is the
grouped-MoE shared-gate table: `moe_grouped_verify._tables_for_context` uses
the fused sigmoid table (`context != EAGER_PLAIN`) inside the compiled GDN
runs and on the prefill-phase first token, but the **plain** standalone
sigmoid on eager QSA/PLE layers under `attention_phase("ar_decode")`. The two
bf16 tables differ at exactly one input pattern, `0xc0db` (-6.84375; fused
`0x3a8c`, plain `0x3a8b`). The Rust `GroupedMoe` currently passes the fused
table for every layer. Whether that single-pattern difference (or compiled
GDN, or a grouped-MoE/PLE/QSA lane) causes the "horizon" vs "edge of sight"
divergence is what the AR arms in §3 settle; `py_ar_compiled_off` and
`py_ar_moe_off` isolate the GDN vs eager-layer table split, and
`rs_ar_moe_off` / `rs_ar_lanes_off` the port's side.

## 5. Open / residual

- Autumn and the 3,523-token prompt await the live confirmation in §3; the
  `>= 32` whole-prompt block prefill patch is prepared but not applied.
- Restored block lanes still use the prompt-minus-last split; Python's restored
  block prefill covers the whole restored suffix.
- Prompts > 2,048 with the wide grant disabled and a final chunk of 1..31 rows
  can still take different tail lanes than Python's prefill routes.
- Pure affine packs (Quality): routed gate/up pairing and the production
  `MTPLX_FUSED_GATE_UP=1` stamp are not modeled; shared expert fusion is.
- AR lane attribution and any required gate-table-context / compiled-GDN fix.
- 262K-context validation remains with the QSA/admission work.
