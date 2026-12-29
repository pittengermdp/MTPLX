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

All recorded arms ran under `/tmp/mtplx-heavy.lock` against production Python
and a Rust snapshot. Raw records are
`/tmp/answer-parity-{block,ar,followup,gdn,python}/result.json`; the trimmed
evidence artifact is [`answer-parity-20261229.json`](answer-parity-20261229.json)
(five runs, 61 arm entries including one duplicate). Binary provenance:

| label | binary | built | contains |
| --- | --- | --- | --- |
| `1219` | `/tmp/mtplx-rs-answer-parity-1219` | 12:19:01 | wide prefill/V3, draft policy; pre-final `moe.rs`; no fused one-row GDN step |
| `gdn` | `/tmp/mtplx-rs-answer-parity-gdn` (`a881a50f…`) | 12:48:14 | + fused one-row GDN step and the final `moe.rs` edit (12:21:33) |
| `gdnin` | `/tmp/mtplx-rs-answer-parity-gdnin` (`c0df4b87…`) | 13:32:42 | `gdn` + fused GDN in-proj lane with the turbo default temporarily on |
| `gdnin2` | `/tmp/mtplx-rs-answer-parity-gdnin2` (`6a4f07e8…`) | 13:36 | same code with the fused in-proj lane kept opt-in (turbo default reverted) |

The block, AR and follow-up runs (12:25–12:42) used `1219`. The current-binary
`gdn` probe (13:21) ran 12 unique arms, and the Python follow-up
(13:23–13:25) ran five. The `gdnin` probe (13:33) ran the in-proj experiment,
and `gdnin2` (13:36) re-confirmed the reverted binary.

### 3.1 Block: short prompts match on the current binary; the long prompt

**Confirmed on `gdn` (13:21).** `rs_turbo_block` equals Python production on
ocean (21 tokens), arithmetic (`391`) and autumn (45 tokens, the full string);
the long prompt still differs:

| prompt | Python production (`mtp` → block drafter) | Rust `gdn` turbo block |
| --- | --- | --- |
| ocean (30 tokens) | 21: "The ocean breathes in slow, salt-heavy rhythms, its vastness holding secrets older than language." | identical |
| arithmetic | "391" | "391" |
| autumn (35 tokens) | 45: "As days shorten and temperatures drop in autumn, chlorophyll production in leaves slows and stops, revealing the underlying yellow and orange carotenoid pigments while also allowing red anthocyanins to form from trapped sugars." | identical full string |
| long (3,523 tokens) | 24: "The ocean is deep and old.\n\nAnd I hear you saying it — over and over — like a wave that won" | "The repetition of \"The ocean is deep and old\" creates a hypnotic, rhythmic effect—like waves crashing endlessly" |

The `1219` block run matched the same three short prompts. The `gdn` arms add:

| arm | result |
| --- | --- |
| `rs_block_fused_off` (`MTPLX_FUSED_GATE_UP=0`) | ocean 36 tokens ("…tides, pulling the moon's gravity…"), **autumn identical 45**, long unchanged |
| `rs_block_fold_on` (`MTPLX_PREFILL_MOE_FUSED_OUT_H32=1`) | all four prompts identical to `rs_turbo_block` — the fold is bit-inert, including at 3,523 rows |
| `rs_block_gdn_wide_on` (`MTPLX_QWEN4_GDN_WIDE=1`) | long unchanged |
| `rs_block_trace` (`MTPLX_TRACE=info`) | `[gdn-chunked-wy-nax] on for ('mlx.core.bfloat16', 'mlx.core.float32', 'mlx.core.bfloat16', 16, 128, 32, 128, True): first 128 rows within 1.2e-03 RMS (outputs) and 3.5e-04 (state) of the stock kernel`; no fallback message, long unchanged |

`rs_block_all` (`MTPLX_RS_BLOCK_PREFILL_ALL=1`) keeps long but breaks ocean
(31 tokens, "…tides…") and autumn (48 tokens, length), so the prepared
`prompt_tokens >= 32` whole-prompt patch is **not applied**.
`py_block_chunk34` (Python forced to 34 + 1 prefill) changes autumn to 43
tokens, so the split geometry is load-bearing and the current split is the one
that matches.

**Autumn and the shared-expert layout.** `SparseMoe::load` now builds Python's
layout — router separate, shared gate+up fused into one 1,024-row projection
(§1), pinned by `fused_shared_gate_up_matches_pythons_width_boundaries` and the
production fixture. On the served path the `gdn` `rs_block_fused_off` arm moves
ocean (21 → 36) but leaves autumn identical, so the served autumn answer is
insensitive to that switch. The earlier attribution of the autumn fix to the
shared projection alone is therefore not supported by the arm; the batch's
other changed prefill lanes (wide HC read, QSA V3/token ordering) may also
contribute. What is confirmed is that the current binary matches production on
all three short prompts and that the short block path is unaffected by the
fused GDN step (the block one-row finish suspends it).

**Fused GDN in-proj experiment (13:33–13:36).** A `MTPLX_FUSED_GDN_INPROJ` lane
was implemented (commits `56842f76`, `066daf56`): when on, the four GDN input
projections run as one joined call at every row count, as Python's
`_FusedGDNInProj` does. On `gdnin` with the lane enabled in the turbo profile,
`rs_turbo_block` gave ocean 48 tokens ("…reach of the eye…"), autumn 43
("…slows and eventually stops…") and long "…meditative effect"; `rs_turbo_ar`
gave ocean 23 ("…edge of every map ever drawn…") and autumn 47. On the same
binary `rs_block_inproj_off` and `rs_ar_inproj_off`
(`MTPLX_FUSED_GDN_INPROJ=0`) reproduced the `gdn` answers exactly (block
21/391/45/rhythmic; AR 39/45). The lane therefore breaks block parity and does
not reach Python's AR answer, so it was removed from the turbo profile and kept
opt-in/default off. `gdnin2` (13:36) confirms the reverted binary reproduces
`gdn`: block ocean 21, arithmetic 391, autumn 45, long rhythmic; AR ocean 39,
autumn 45. This negative result also means Rust's joined in-proj qmm does not
reproduce Python's fused `_projection` numerics at these widths.

Follow-up arms (13:36–13:38) isolate the geometry interaction:

- `rs_block_all_inproj_off` (`MTPLX_RS_BLOCK_PREFILL_ALL=1`,
  `MTPLX_FUSED_GDN_INPROJ=0`, `gdnin`): ocean 31, autumn 48, long rhythmic —
  identical to the old `1219` `rs_block_all`; whole-prompt alone still breaks
  both short cases.
- `rs_block_all` (whole prompt, lane on, `gdnin`): ocean 48
  ("…farthest reach of the eye…"), autumn **45 = production baseline**, long
  "…meditative effect…". With the lane on, autumn matches production only
  under whole-prompt geometry; ocean matches under neither geometry.
- `py_block_inproj_off` (Python block, `MTPLX_FUSED_GDN_INPROJ=0`): ocean 28
  ("…before any word we've invented to describe it."), autumn 45 unchanged,
  long "…reads like a mantra, a tide coming in and receding". Python's block
  prefill therefore **does** use the fused in-proj; the negative result is that
  Rust's joined path does not reproduce Python's fused `_projection` numerics,
  not that Python ignores the lane. The row-count/split interaction (autumn
  fixed only at whole-prompt + lane-on, ocean at neither) calls for a same-M
  single-layer Python-vs-Rust fixture of the fused projection.

**Long prompt (3,523 tokens).** Production's first generated text is "And"
after "The ocean is deep and old.\n\n"; Rust generates "The repetition…".
Attribution (`1219` unless marked `gdn`):

| arm | long answer / effect |
| --- | --- |
| Python production | "The ocean is deep and old.\n\nAnd I hear you saying it — over and over — like a wave that won" |
| Python `MTPLX_FUSED_GATE_UP=0` | moves to Rust's "The repetition … creates a hypnotic, rhythmic effect—like waves crashing endlessly" |
| Python `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0` (`gdn`, `py_block_fold_off`) | production baseline — **fold inert on long** |
| Python `MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES=0` (`gdn`) | production baseline — **inert** (lut4 always takes the tile path) |
| Python `MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES=0` (`gdn`) | production baseline — **inert** (same reason) |
| Python `MTPLX_QWEN4_PREFILL_WIDE_CHUNK=0` | "The repetition … reads like a mantra, a wave crashing against the shore…" |
| Python `MTPLX_GDN_WIDE_RECURRENCE=0` (disables chunked-WY NAX and wide) | "The repetition … creates a hypnotic, almost rhythmic effect…" (same branch, not an exact match) |
| Python `MTPLX_HC_PREFILL_NAX=0` | "…And yet here you are, saying it — as if repetition could make the words…" |
| Python `MTPLX_QSA_GATHER=0` | "…And I hear you — you're trying to tell me something. Maybe it's…" |
| Python `MTPLX_V3_QSA_INDEX=0`, `MTPLX_QWEN4_GDN_PREFILL_PREWORK=0`+`GATED_NORM=0`, `MTPLX_QWEN4_PREFILL_DQ_GEMM=0`, `MTPLX_QWEN4_DEFERRED_COMBINE=0` | inert (production answer) |
| Rust turbo block (`gdn`) | "The repetition … creates a hypnotic, rhythmic effect—like waves crashing endlessly" |
| Rust `MTPLX_FUSED_GATE_UP=0`, `MTPLX_V3_QSA_INDEX=0`, `MTPLX_QWEN4_GDN_PREFILL_PREWORK=0`, `MTPLX_QWEN4_PREFILL_DQ_GEMM=0`, `MTPLX_RS_QSA_ROWS_ATTEND=0`, `MTPLX_QWEN4_GDN_WY_NAX=0` | inert |
| Rust `MTPLX_PREFILL_MOE_FUSED_OUT_H32=1` (`gdn`) | inert on all four prompts |
| Rust `MTPLX_HC_PREFILL_NAX=0` | "The ocean is deep and old.\n\nI see what you've done there — that repetition has a kind of hypnotic…" |
| Rust base 2,048 chunk (`MTPLX_QWEN4_PREFILL_WIDE_CHUNK=0`) | "The ocean is deep and old,\nand yet it holds no single story—\nit holds them all.…" |

What the arms establish:

- Fold is ruled out in both engines (`py_block_fold_off` returns production's
  answer; `rs_block_fold_on` is inert on all four prompts), and the Python
  gate/up/down tile switches are inert because `gate_up_enabled` /
  `down_enabled` return true unconditionally for `mode="lut4_lm"`. The fold
  default flip would not fix long.
- Wide prefill is engaged in Rust and is production's geometry; the 2,048-row
  split lands on another branch. V3, GDN prework/gated-norm, DQ-GEMM and
  deferred combine are inert on the long prompt in both engines.
- The port's WY-NAX warm-up passes and the lane is on, with no fallback; the
  wide recurrence lane on is inert. The long difference is therefore not a
  WY-NAX check failure.
- Python's `MTPLX_FUSED_GATE_UP=0` changes the *whole routed MoE prefill path*
  (`SwitchGLU`), not just the shared projection. At 3,523 rows the shared
  projection is bit-equal (fixture ≥1,025 rows), the fold and tile switches are
  ruled out, and Rust's fused-off arm is inert. The project README already
  records the responsible unresolved gap: Python's fused lane changes numbers
  while the port's pairing changes none (`results/fused-gate-20261224-attributed.json`,
  "mechanism not yet identified"; candidates are tile scheduling for a
  1,024-row buffer versus two 512-row launches and rounding order in the
  vendored `PAIR` epilogue). This is a pre-existing routed-pairing gap exposed
  at long prefill, not something the shared-fusion fix addresses.
- HC prefill NAX and QSA gather move both engines' long answers, so their bits
  (Rust's wide HC read and rows-gather) are additional contributors to isolate
  once the routed-pairing gap is closed.

### 3.2 Target-only AR

Production AR (`py_turbo_ar`): ocean 32 tokens, "The ocean stretches beyond the
horizon in shifting shades of blue, its surface alive with light and motion
while depths unexplored keep silent secrets"; autumn 43 tokens, "…slows and
eventually stops, …". Rust AR on `gdn`: ocean 39 tokens (stop), "The ocean
breathes in slow, salt-heavy tides, its vast darkness cradling creatures older
than memory, pulsing with a rhythm that makes the land feel like a temporary
thing."; autumn 45 tokens, "…slows and stops, …". The fused GDN step moved Rust
off the previous 48-token "edge of sight" answer, but AR parity is not
achieved.

Earlier (`1219`) AR arms, ocean unless noted:

| arm | ocean answer / effect |
| --- | --- |
| Python `MTPLX_COMPILED_GDN=0` + `MTPLX_QWEN4EXP_COMPILE=0` | inert: "…beyond the horizon…" |
| Python `MTPLX_FUSED_HC_V3=0` | 23: "The ocean breathes in slow, salt-heavy tides, swallowing the light of a thousand drowned suns." |
| Python compiled off + `MTPLX_FUSED_HC_V3=0` | 43: "The ocean stretches beyond the reach of the eye…" |
| Python `MTPLX_FUSED_GDN_INPROJ=0` | 23: "The ocean stretches beyond the edge of every map we've drawn…" |
| Python `MTPLX_FUSED_GDN_CONVNORM=0` | inert: "…beyond the horizon…" |
| Python `MTPLX_FUSED_GDN_STEP=0` | 23: "The ocean breathes in slow, salt-heavy tides, swallowing the light of a thousand drowned suns." |
| Python all fused GDN off (`INPROJ`+`CONVNORM`+`STEP`) | 48: "The ocean stretches beyond the edge of sight, its surface shifting between hammered silver and bruised indigo…" |
| Python `MTPLX_QWEN4_MOE_COALESCED=0` | 28: "…beyond the reach of any map drawn from memory…" |
| Python `MTPLX_PLE_FAST_DECODE=0` | 23: "…beyond the edge of every map we've drawn…" |
| Python `MTPLX_QWEN4_HC_VERIFY_READ=0`, `MTPLX_QWEN4_OPDIET=0` | inert: "…beyond the horizon…" |
| Python `MTPLX_QSA_DENSE_VERIFY_FUSED=0` | 23: "…beyond the edge of every map ever drawn…" |
| Python `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0` (`py_ar_fold_off`, `gdn`) | production baseline — fold inert for AR |
| Rust `MTPLX_QWEN4_MOE_COALESCED=0` | 35: "…tides, pulling the moon's gravity…" |
| Rust `MTPLX_PLE_FAST_DECODE=0`, `MTPLX_RS_FREE_QPRODUCT=0`, `MTPLX_QWEN4_HC_VERIFY_READ=0`, `MTPLX_FUSED_GDN_STEP=0` (`1219`) | inert on the 48-token answer |
| Rust `MTPLX_RS_QSA_DENSE_VERIFY=0` | 29: "…tides, swallowing the light of a thousand sunsets…" |
| Rust all-lanes-off set (QPRODUCT, QSA_ROWS_ATTEND, QSA_DENSE_VERIFY, HC_VERIFY_READ, PLE_FAST_DECODE, MOE_COALESCED, PLE_PRODUCTION = 0) | 36: "…tides, pulling the moon's gravity…" |

`gdn`-binary AR arms and the Python follow-up:

| arm | result |
| --- | --- |
| Rust `rs_turbo_ar` (`gdn`) | ocean 39 "The ocean breathes in slow, salt-heavy tides, its vast darkness cradling creatures older than memory…"; autumn 45 "…slows and stops…" |
| Rust `rs_ar_gdn_step_off` (`gdn`, `MTPLX_FUSED_GDN_STEP=0`) | ocean 48 "edge of sight…" — the fused step is what moved the answer |
| Rust `rs_ar_ple_prod_off` (`gdn`, `MTPLX_RS_PLE_PRODUCTION=0`) | ocean 21: "The ocean breathes in slow, salt-heavy rhythms…" — PLE production is a mover |
| Rust `rs_ar_gdn_glue_off`, `rs_ar_attn_glue_off` (`gdn`) | identical to turbo (39) — inert |
| Rust `rs_ar_fold_on`, `rs_ar_fold_on_step_off` (`gdn`) | 39 / 48 — fold inert for AR |
| Python `py_ar_qkv_fused_off` (`gdn`, `MTPLX_FUSED_QSA_QKV=0`) | ocean 23: "The ocean stretches beyond the edge of every map ever drawn, its depths keeping secrets older than the continents above." — **fused QSA QKV is a Python AR mover** |
| Python `py_ar_fold_off` (`gdn`, `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0`) | ocean 32 "…horizon…", autumn 43 — fold inert for AR |
| Rust `rs_turbo_ar` (`gdnin`, in-proj lane on) | ocean 23 "…edge of every map ever drawn…"; autumn 47 — moved AR but not to "horizon" |
| Rust `rs_ar_inproj_off` (`gdnin`, `MTPLX_FUSED_GDN_INPROJ=0`) | ocean 39 "…breathes … tides … darkness…"; autumn 45 — exact `gdn` answers |
| Rust `rs_turbo_block` / `rs_turbo_ar` (`gdnin2`, reverted) | block 21/391/45/rhythmic; AR 39/45 — matches `gdn` |

Attribution:

- The fused one-row GDN step (`MTPLX_FUSED_GDN_STEP`) is active and necessary:
  switching it off returns the 48-token "edge of sight" answer; on `gdn` it
  moves AR to the "breathes … tides" branch. It does not reach Python's
  "horizon".
- Compiled GDN, opdiet, HC verify read and fold are inert. The fused GDN
  sub-lanes are not equivalent to the port's switches: Python `INPROJ=0` moves
  to "edge of every map", `CONVNORM=0` is inert. The port implemented
  `MTPLX_FUSED_GDN_INPROJ` and tested it on `gdnin`; enabling it moved AR to
  the "edge of every map ever drawn" branch but broke block parity, so it is
  kept opt-in and is not a parity fix. `CONVNORM` remains unported; PLE
  production bits, fused QSA QKV, MoE pairing/coalesced and the grouped-MoE
  gate table are the leading remaining AR candidates.
- A second unported lane was exposed by the Python follow-up: fused QSA QKV
  (`MTPLX_FUSED_QSA_QKV=0` moves Python to 23 tokens "edge of every map ever
  drawn"). Rust's attention glue-off arm is inert, so the port's attention glue
  does not reproduce Python's fused-QKV bits.
- PLE production is a Rust mover (`rs_ar_ple_prod_off` → 21 tokens); Python's
  `PLE_FAST_DECODE=0` also moves Python. The grouped-MoE coalesced table and
  QSA dense verify remain movers in both engines, and the context-dependent
  grouped-MoE shared-gate table (`moe_grouped_verify._tables_for_context`, the
  single `0xc0db` bf16 pattern difference) is still unported.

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
inert for "horizon", so compiled GDN is not the AR cause; the fused GDN step is
ported and active, and the fused GDN in-proj plus fused QSA QKV are the leading
unported AR lanes.

## 5. Open / residual

- **Autumn / short block:** current `gdn` binary matches production on ocean
  (21), arithmetic (`391`) and autumn (45 exact). `rs_block_fused_off` moves
  ocean only and leaves autumn identical; the shared-fusion layout is
  production's layout and is unit-pinned, but the served autumn answer is not
  sensitive to that switch, so the exact contribution of the shared projection
  versus other batch prefill lanes is not isolated. The `>= 32` whole-prompt
  patch stays unapplied (`rs_block_all` breaks ocean/autumn; `py_block_chunk34`
  confirms the split is production geometry).
- **Long prompt:** fold, fold-off, tile switches and WY-NAX fallback are ruled
  out; the remaining gap is Python's fused routed gate/up (paired) arithmetic
  vs the port's bit-inert pairing — the README's known unresolved `PAIR`
  numerics — plus possible HC wide-read and rows-gather bit differences. No
  default flip closes it.
- **AR:** fused one-row GDN step is ported and active (moved ocean 48 → 39,
  autumn 48 → 45) but parity remains open. The fused GDN in-proj lane is
  implemented but opt-in only: enabling it in turbo broke block parity and did
  not reach "horizon" (`gdnin`), and the reverted `gdnin2` binary reproduces
  `gdn`. Leading unported lanes: fused QSA QKV (`MTPLX_FUSED_QSA_QKV`), fused
  GDN conv-norm; PLE production bits, MoE pairing/coalesced and the
  context-dependent grouped-MoE gate table are also candidates.
- Restored block lanes still use the prompt-minus-last split; Python's restored
  block prefill covers the whole restored suffix.
- Prompts > 2,048 with the wide grant disabled and a final chunk of 1..31 rows
  can still take different tail lanes than Python's prefill routes.
- Pure affine packs (Quality): routed gate/up pairing and the production
  `MTPLX_FUSED_GATE_UP=1` stamp are not modeled; shared expert fusion is.
- 262K-context validation remains with the QSA/admission work.
