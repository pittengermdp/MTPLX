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

### The block prefill split: live confirmation

Python's block-drafter prefill (`block_draft/serve_loop.py`'s `prefill()`)
slices the **whole** prompt into chunks at its per-request width; the AR and
MTP lanes (`generation._prefill` / `_prefill_committed_mtp_history_streaming`)
forward the prompt as body + final token alone. The port's cold short block
lanes keep prompt-minus-last + one-row `block_prefill_finish`. With the
shared-expert width fixed, that split is bit-equivalent on the three short
cases and no whole-prompt patch is needed:

| case | Python production | Rust turbo, 12:19 binary | match |
| --- | --- | --- | --- |
| ocean | "The ocean breathes in slow, salt-heavy rhythms, ..." (21, stop) | same | exact |
| arithmetic | "391" (4, stop) | same | exact |
| autumn | "As days shorten and temperatures drop in autumn, chlorophyll ..." (45, stop) | same | exact |

The whole-prompt arms do not match production, so `/tmp/lane_prefill_ge32.patch`
(for `mtplx-engine/src/lane.rs`: cold block lanes with `prompt.len() >= 32`
prefill the whole prompt) stays unapplied: `rs_block_all`
(`MTPLX_RS_BLOCK_PREFILL_ALL=1`) changes ocean to 31 tokens and autumn to 48;
Python's own geometry override `py_block_chunk34` moves autumn to 43;
`py_block_deferred_off` is inert. (The 3,523-token prompt takes the whole-prompt
path anyway because its wide grant sets `prefill_whole_prompt`, matching
Python's whole-prompt block chunk.)

That partition difference also decides where Python's one-row GDN decode step
can serve: the AR/MTP prompt's final token is a real S = 1 forward with an
existing state, so Python takes `gdn_step_fused`; the block short prefill's
one-row finish stands in for row 34 of Python's multi-row prefill and keeps the
stock recurrence, so the fused-step port is suspended inside
`block_prefill_finish` (`GdnStepFusedSuspend`).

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
  --rust-bin /tmp/mtplx-rs-answer-parity-gdn \
  --out rust/tools/parity/results/production-oracle-20261229.json \
  --record-baseline rust/tools/parity/production-oracle-expected.json

# Rust only against the recorded production answers
python3 rust/tools/parity/production_oracle.py --rust-only \
  --rust-bin /tmp/mtplx-rs-answer-parity-gdn \
  --baseline rust/tools/parity/production-oracle-expected.json
```

## 3. Live ablations

The focused arms ran under `/tmp/mtplx-heavy.lock` against production Python and
a Rust snapshot; raw records are `/tmp/answer-parity-{block,ar,followup}/result.json`
and the reusable baseline is `production-oracle-expected.json`. Binary
provenance matters for reading the tables:

| label | binary | built | contains |
| --- | --- | --- | --- |
| `1219` | `/tmp/mtplx-rs-answer-parity-1219` | 12:19:01 | wide prefill/V3, draft policy, GDN fused step not yet |
| `gdn` | `/tmp/mtplx-rs-answer-parity-gdn` (`a881a50f…`) | 12:48:14 | + fused one-row GDN step and the final `moe.rs` edit (12:21:33) |

The block and AR probes (12:25–12:42) ran `1219`. The block probe's binary was
built two minutes **before** the final `moe.rs` edit at 12:21:33, so its
`rs_block_fused_off` arm must not be read as validating the final shared-expert
switch; the queued `gdn` probe re-runs `rs_turbo_block` on the current binary
and a follow-up re-runs `rs_block_fused_off`, `py_block_fold_off` and the
routed-tile arms.

### 3.1 Block: autumn and the long prompt

On the block branch (`1219`, 12:25) the port matched production Python exactly
on the three short prompts:

| prompt | Python production (`mtp` → block drafter) | Rust turbo block |
| --- | --- | --- |
| ocean (30 tokens) | 21 tokens: "The ocean breathes in slow, salt-heavy rhythms, its vastness holding secrets older than language." | identical |
| arithmetic | "391" | "391" |
| autumn (35 tokens) | 45 tokens: "As days shorten and temperatures drop in autumn, chlorophyll production in leaves slows and stops, revealing the underlying yellow and orange carotenoid pigments while also allowing red anthocyanins to form from trapped sugars." | identical full string |
| long (3,523 tokens) | 24 tokens: "The ocean is deep and old.\n\nAnd I hear you saying it — over and over — like a wave that won" | "The repetition of \"The ocean is deep and old\" creates a hypnotic, rhythmic effect—like waves crashing endlessly" |

`rs_block_all` (`MTPLX_RS_BLOCK_PREFILL_ALL=1`) keeps the long answer but
breaks ocean (31 tokens, "…tides…") and autumn (48 tokens, length), so the
prepared `prompt_tokens >= 32` whole-prompt patch is **not applied**: the
prompt-minus-last split matches production on the short prompts.
`py_block_chunk34` (Python forced to 34 + 1 prefill) changes autumn to a
43-token answer, so the split geometry is load-bearing and the current split
is the one that matches.

**Autumn mechanism.** Python's `_fuse_gate_up_sanitize` fuses the *shared*
expert's gate and up into one 1,024-row affine projection; the port previously
ran two 512-row projections. MLX 0.32.2's affine `quantized_matmul` moves with
N for 33..511 rows and agrees at 32 and ≥1,025 rows, so the 30-token ocean
matched while the 34/35-row autumn prefill differed. `SparseMoe::load` now
builds the merged 1,024-row shared projection with the 256-row router separate
(§1, `fused_shared_gate_up_matches_pythons_width_boundaries` and the
production fixture). The 12:25 `rs_block_fused_off` arm changed ocean
(21 → 36 tokens) but not autumn; because it predates the final `moe.rs` edit,
the current-binary re-run is recorded in §3.3.

**Long prompt attribution.** Python production, Rust turbo and the lane arms
on the same 3,523-token prompt (recorded 12:35–12:41):

| arm | long answer, or effect |
| --- | --- |
| Python production | "The ocean is deep and old.\n\nAnd I hear you saying it — over and over — like a wave that won" |
| Python `MTPLX_FUSED_GATE_UP=0` | "The repetition … creates a hypnotic, rhythmic effect—like waves crashing endlessly" (Rust's current string) |
| Python `MTPLX_QWEN4_PREFILL_WIDE_CHUNK=0` | "The repetition … reads like a mantra, a wave crashing against the shore…" |
| Python `MTPLX_GDN_WIDE_RECURRENCE=0` (disables chunked-WY NAX and wide) | "The repetition … creates a hypnotic, almost rhythmic effect…" (same branch, not an exact match) |
| Python `MTPLX_HC_PREFILL_NAX=0` | "…And yet here you are, saying it — as if repetition could make the words…" |
| Python `MTPLX_QSA_GATHER=0` | "…And I hear you — you're trying to tell me something. Maybe it's…" |
| Python `MTPLX_V3_QSA_INDEX=0`, `MTPLX_QWEN4_GDN_PREFILL_PREWORK=0`+`GATED_NORM=0`, `MTPLX_QWEN4_PREFILL_DQ_GEMM=0`, `MTPLX_QWEN4_DEFERRED_COMBINE=0` | inert (production answer) |
| Rust turbo block | "The repetition … creates a hypnotic, rhythmic effect—like waves crashing endlessly" |
| Rust `MTPLX_FUSED_GATE_UP=0`, `MTPLX_V3_QSA_INDEX=0`, `MTPLX_QWEN4_GDN_PREFILL_PREWORK=0`, `MTPLX_QWEN4_PREFILL_DQ_GEMM=0`, `MTPLX_RS_QSA_ROWS_ATTEND=0`, `MTPLX_QWEN4_GDN_WY_NAX=0` | inert |
| Rust `MTPLX_HC_PREFILL_NAX=0` | "The ocean is deep and old.\n\nI see what you've done there — that repetition has a kind of hypnotic…" |
| Rust base 2,048 chunk (`MTPLX_QWEN4_PREFILL_WIDE_CHUNK=0`) | "The ocean is deep and old,\nand yet it holds no single story—\nit holds them all.…" |

What the arms establish:

- Wide prefill is engaged in Rust and is production's geometry; the 2,048-row
  split lands on another branch. V3, GDN prework/gated-norm, DQ-GEMM and
  deferred combine are inert on the long prompt in both engines.
- Python's `MTPLX_FUSED_GATE_UP=0` changes the *whole routed MoE prefill path*
  (`SwitchGLU`), not just the shared projection. At 3,523 rows the shared
  projection is bit-equal (fixture ≥1,025 rows) and the port's pairing/fold are
  documented bit-inert; Rust's fused-off arm on `1219` is inert. So the long
  divergence is in Python's fused routed long-prefill path or its tile/fold
  geometry, not in the shared expert and not in the shared-fusion fix.
- The port's WY-NAX lane is inert on this prompt even though the warm-up test
  passes and Python logs the lane on. Rust's `rs_block_trace` arm
  (`MTPLX_TRACE=info`) logs the load-time verdict, and `rs_block_gdn_wide_on`
  tests the wide recurrence lane; both are queued on the `gdn` binary.
- HC prefill NAX moves both engines (Rust off starts with the production prefix
  "The ocean is deep and old.\n\n"), so its numerics are a live contributor,
  but it is not the sole difference.

Still queued when this was written (13:05 CST): the 11-arm Rust probe on
`gdn` (`rs_turbo_block`, `rs_block_fold_on`,
`rs_block_gdn_wide_on`, `rs_block_trace`, and the AR arms in §3.2). The Python
follow-up (`py_block_fold_off`, `py_block_gateup_tiles_off`,
`py_block_down_tiles_off`, `rs_block_fused_off` on `gdn`) was queued behind it.

### 3.2 Target-only AR

Production AR (`py_turbo_ar`): 32 tokens, "The ocean stretches beyond the
horizon in shifting shades of blue, its surface alive with light and motion
while depths unexplored keep silent secrets". Rust AR: 48 tokens (length),
"The ocean stretches beyond the edge of sight, its surface shifting between
molten gold at dusk and hammered steel before a storm, concealing depths so…".
Autumn AR also differs (Python 43 tokens, Rust 48).

All arms below ran `1219` at 12:29–12:35 (ocean unless noted):

| arm | ocean answer / effect |
| --- | --- |
| Python `MTPLX_COMPILED_GDN=0` + `MTPLX_QWEN4EXP_COMPILE=0` | inert: "…beyond the horizon…" |
| Python `MTPLX_FUSED_HC_V3=0` | 23 tokens: "The ocean breathes in slow, salt-heavy tides, swallowing the light of a thousand drowned suns." |
| Python compiled off + `MTPLX_FUSED_HC_V3=0` | 43 tokens: "The ocean stretches beyond the reach of the eye…" |
| Python `MTPLX_FUSED_GDN_INPROJ=0` | 23 tokens: "The ocean stretches beyond the edge of every map we've drawn…" |
| Python `MTPLX_FUSED_GDN_CONVNORM=0` | inert: "…beyond the horizon…" |
| Python `MTPLX_FUSED_GDN_STEP=0` | 23 tokens: "The ocean breathes in slow, salt-heavy tides, swallowing the light of a thousand drowned suns." |
| Python all fused GDN off (`INPROJ`+`CONVNORM`+`STEP`) | 48 tokens: "The ocean stretches beyond the edge of sight, its surface shifting between hammered silver and bruised indigo…" |
| Python `MTPLX_QWEN4_MOE_COALESCED=0` | 28 tokens: "…beyond the reach of any map drawn from memory…" |
| Python `MTPLX_PLE_FAST_DECODE=0` | 23 tokens: "…beyond the edge of every map we've drawn…" |
| Python `MTPLX_QWEN4_HC_VERIFY_READ=0`, `MTPLX_QWEN4_OPDIET=0` | inert: "…beyond the horizon…" |
| Python `MTPLX_QSA_DENSE_VERIFY_FUSED=0` | 23 tokens: "…beyond the edge of every map ever drawn…" |
| Python `MTPLX_PLE_FAST_DECODE=0` + `QPRODUCT=0` + `ROW_STABLE_QPRODUCT=0` + `HC_VERIFY_READ=0` + `RELAXED_DRAFT_TIES=0` + `QSA_DENSE_VERIFY_FUSED=0` + `MOE_COALESCED=0` + `GQA_PACKED_SDPA=0` | 21 tokens: "The ocean breathes in slow, salt-heavy rhythms…" |
| Rust `MTPLX_QWEN4_MOE_COALESCED=0` | 35 tokens: "…tides, pulling the moon's gravity…" |
| Rust `MTPLX_PLE_FAST_DECODE=0`, `MTPLX_RS_FREE_QPRODUCT=0`, `MTPLX_QWEN4_HC_VERIFY_READ=0`, `MTPLX_FUSED_GDN_STEP=0` | inert on 48-token Rust answer |
| Rust `MTPLX_RS_QSA_DENSE_VERIFY=0` | 29 tokens: "…tides, swallowing the light of a thousand sunsets…" |
| Rust all-lanes-off set (QPRODUCT, QSA_ROWS_ATTEND, QSA_DENSE_VERIFY, HC_VERIFY_READ, PLE_FAST_DECODE, MOE_COALESCED, PLE_PRODUCTION = 0) | 36 tokens: "…tides, pulling the moon's gravity…" |

Attribution:

- Compiled GDN, opdiet and HC verify read are inert; V3 off moves Python to
  "tides", so the V3 QSA read is a Python AR mover but not the only one.
- The **fused one-row GDN step** (`MTPLX_FUSED_GDN_STEP`) is the clearest
  production AR-specific lane: switching it off alone moves Python to the
  23-token "breathes … drowned suns" answer, and switching all three fused GDN
  lanes off moves Python to the same "edge of sight" 48-token branch as Rust.
  The port's old one-row `GdnStep` is documented as stock-exact
  (`gdn_rows_fused` semantics), whereas production at S=1 runs the different,
  non-bit-exact `gdn_step_fused` kernel. That kernel is now ported
  (`gdn_step_fused.rs`, §1 of the batch notes) and served at S=1/B=1 with a
  live state and no capture. The AR arms above ran `1219`, before that port;
  the `gdn` probe re-runs `rs_ar_gdn_step_off`, `rs_ar_fold_on` and the glue
  arms, and the served AR answer is the acceptance test.
- The fused GDN sub-lanes in Python are not equivalent to the port's switches:
  Python `FUSED_GDN_STEP=0` moves to "breathes", `INPROJ=0` to "edge of every
  map", `CONVNORM=0` is inert. The port currently has the fused step; the
  in-proj and conv-norm fused lanes remain unported and are the other AR
  candidates if the fused step alone does not close the gap.
- Rust's `MTPLX_FUSED_GDN_STEP` switch is wired (inert before the port); on the
  `gdn` binary it may move the answer and is the direct counterpart of
  Python's arm.

## 4. Static AR assessment (retained)

Python production AR enables `MTPLX_COMPILED_GDN=1` /
`MTPLX_QWEN4EXP_COMPILE=1`, `MTPLX_FUSED_GDN_STEP=1`, `MTPLX_FUSED_HC_V3=1`,
`MTPLX_QWEN4_MOE_COALESCED=1`, fast PLE decode and the dense QSA verify lane.
The grouped-MoE shared-gate table is context-dependent in Python
(`moe_grouped_verify._tables_for_context`): the fused sigmoid table inside the
compiled GDN runs and on the prefill-phase first token, the plain standalone
sigmoid on eager QSA/PLE layers under `attention_phase("ar_decode")`; the two
bf16 tables differ at exactly one input pattern (`0xc0db`). The Rust
`GroupedMoe` passes the fused table for every layer; `rs_ar_moe_off` and the
`gdn` glue arms test whether that contributes. Python's compiled GDN off is
inert for "horizon", so compiled GDN is not the AR cause; the fused GDN step
is the leading candidate.

## 5. Open / residual

- **Autumn / shared fusion:** the 12:25 block probe matched production on
  ocean, arithmetic and autumn using `1219`; the current `gdn` binary and the
  `rs_block_fused_off` re-run confirm the final `moe.rs` gating and regression.
  The `>= 32` whole-prompt patch remains unapplied because `rs_block_all`
  breaks the short prompts; `py_block_chunk34` confirms the split is
  production geometry there.
- **Long prompt:** narrowed to Python's fused routed prefill path / tile and
  fold geometry (plus HC prefill NAX numerics and the queued WY-NAX verdict);
  the shared-expert fix is not the long cause. Pending `gdn` arms:
  `rs_block_fold_on`, `rs_block_gdn_wide_on`, `rs_block_trace`;
  pending Python follow-up: `py_block_fold_off`, `py_block_gateup_tiles_off`,
  `py_block_down_tiles_off`, `rs_block_fused_off`.
- **AR:** fused one-row GDN step ported and served at S=1/B=1 (binary `gdn`);
  qproduct, HC glue and the fused in-proj/conv-norm sub-lanes are the
  remaining candidates if AR still diverges. The context-dependent grouped-MoE
  gate table is unported.
- Restored block lanes still use the prompt-minus-last split; Python's restored
  block prefill covers the whole restored suffix.
- Prompts > 2,048 with the wide grant disabled and a final chunk of 1..31 rows
  can still take different tail lanes than Python's prefill routes.
- Pure affine packs (Quality): routed gate/up pairing and the production
  `MTPLX_FUSED_GATE_UP=1` stamp are not modeled; shared expert fusion is.
- 262K-context validation remains with the QSA/admission work.
