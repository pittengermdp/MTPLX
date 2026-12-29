# Compiled GDN scope for the MTPLX Rust port

Read-only investigation, 2026-12-29. Worktree: `/Users/pittengermdp/development/MTPLX/.claude/worktrees/rust-beat-python` (HEAD `b62a96ea` plus other agents' uncommitted changes in `mtplx-mlx`/`hyper.rs`/`model.rs`; none of them add compiled GDN). Live production package: `~/.mtplx/overlay-hol/pkg/mtplx` (Python 3.0; repo Python is 3.1.0 and has the same compiled-GDN code at shifted line numbers). No model server or model weights were loaded. One short GPU probe of `mx.compile` (no model) is recorded at the end.

## 0. Bottom line

1. **Python's "compiled GDN" is a whole-decoder-layer compiled-run lane, not a compiled GDN kernel.** It groups consecutive linear-attention (`GatedDeltaNet`) decoder layers that do not carry PLE, wraps the *entire layer call* (HC read/write, GDN attention, MoE expert block, deferred HC-combine plumbing) in `mx.compile`, and replays all layers of a run in one graph. QSA/full-attention layers and the PLE layer stay eager. See `qwen4_exp.py:14107-14375`.
2. **`MTPLX_COMPILED_GDN` and `MTPLX_QWEN4EXP_COMPILE` are coupled aliases for one lane, not independent switches.** Either explicit falsy value kills both; either truthy enables; server production defaults *both* to `1` for `qwen4`-family packs. Rust currently reads neither.
3. **The lane is an optimization for Python's host graph-build bottleneck, not a new numerical contract.** Python's own comment puts decode graph build at 20.79 ms/token against `<=14 ms` GPU work, and the `42.6 -> 51.9 t/s` receipt was measured together with a since-removed pipelined-AR lane. The lane's tests assert bit equality to eager on a tiny path, but at production defaults the compile context can choose different gate lowerings (documented JIT-vs-AOT sigmoid differences). There is **no production-default `MTPLX_COMPILED_GDN=0` ablation in the tree**, including in the 2026-12-29 ocean ablation that produced `horizon` vs `edge of sight`.
4. **Rust has no compiled-GDN lane, but it already has the closest and safer analog:** `MTPLX_RS_LAUNCH_REPLAY` records the real MLX Metal launches of a whole GDN layer (custom kernels included) and replays them bit-exactly; `MTPLX_RS_WHOLE_VERIFY` does the same for a fixed-capacity verify. Both are **off by default**, and every measured served A/B so far has replay **slower** (`~+0.11-0.30 ms/token` decode, `~+0.26-1.0 ms/call` verify). See `replay.rs`, `model/whole.rs`, and `rust/tools/parity/README.md` §§ "The port's launch replay is still slower" and "Fixed-capacity verify and whole-verify replay".
5. **A direct `mx.compile` port is possible but unattractive.** `mlx-rs` exposes shaped compile, and the repo's "MLX cannot trace custom kernels" conclusion is confounded: the failing Rust test used `cached_compile!`'s default `shapeless=true`; on the same MLX 0.32.2, Python `mx.compile(..., shapeless=False)` traces a custom Metal kernel fine while `shapeless=True` fails identically. But `mlx-rs` compile rejects closure-captured arrays (Python's version captures all weights), so a Rust whole-layer compile must pass every weight as an input (hundreds per run) or extend `mlx-rs`; that is a large refactor with no proven Rust payoff.
6. **Recommendation: do not make compiled GDN a production-switch prerequisite.** Run two cheap missing ablations first (Python production AR with `MTPLX_COMPILED_GDN=0`; Rust AR with GDN-only launch replay `MTPLX_RS_REPLAY_SKIP=6`). If Python's AR branch is unchanged by compiled-GDN-off (my expectation, high confidence), compiled GDN is ruled out as the cause of `horizon` vs `edge of sight`; exact AR parity is then a different lane-parity problem. If compiled-GDN-off *does* move Python's AR branch, port the specific compiled-context lowering (or a grouped `mtplx-replay` lane), not necessarily `mx.compile`.
7. **Blocker?** Compiled GDN is **not** a blocker for production switching. The open items listed by the port's own 2026-12-29 note include AR lane-by-lane parity, the native replay executor and compiled GDN "still not ported", and v3 routes on block-drafter verify (`rust/tools/parity/README.md:4412`); autumn/long-prompt divergence is reported in the same section. Compiled GDN is one candidate optimizer among those.

---

## 1. Python live 3.0 compiled GDN

### 1.1 Flags, coupling, defaults

- Parsed once in `Qwen4ExpTextModel.__init__` (`~/.mtplx/overlay-hol/pkg/mtplx/models/qwen4_exp.py:13675-13692`; repo `mtplx/models/qwen4_exp.py:13798-13818`):
  - truthy set `{"1","true","yes","on"}`; an explicit value outside that set on *either* name sets `_gdn_compile_explicit_off` and wins over everything; otherwise `_gdn_compiled_env = gdn_truthy or qwen4_truthy`.
  - Both unset -> off at the model level.
  - `MTPLX_QWEN4EXP_COMPILE` is only an alias; no other code path reads it (`profiles.py:439-440` allowlists both; release note `docs/releases/v2.10.2.md:21` records explicit kill-switch precedence).
- Served Python production defaults both to `"1"` inside `if _served_model_type_is_qwen4_exp(args)` (`server/openai.py:1307`, `1349-1382`; applied at server startup `server/openai.py:5525`): if neither name is explicitly falsy, any unset one is set to `"1"`. Thus `Qwen4-35B-A3B` (`qwen4_moe_text`) and Flash-Next (`qwen4_exp_text`) both get the lane on by default when served, including the `py_turbo_ar` arm of the 2026-12-29 ablation (`env_overrides: {}`).
- Read at **model construction**, not per request; changing the env requires a process restart. Rust should mirror load-time reading if it ever implements this.

### 1.2 Exact entry conditions

Gate in `Qwen4ExpTextModel._forward` (`qwen4_exp.py:13948-13966`; repo `14072-14091`):

| condition | value | notes |
|---|---|---|
| env | `_gdn_compiled_env` true, `_gdn_compile_explicit_off` false | see 1.1 |
| `h.shape[1]` (S, rows per sequence) | `1 <= S <= 4` | covers AR decode S=1, MTP/verify widths S=2..4 |
| `h.shape[0]` (B, batch lanes) | `1 <= B <= 16` | covers solo and concurrent cohorts |
| total hidden rows | `B*S`, so 1..64 | GDN state shapes are B-dependent and S-invariant |
| `taps` | must be `None` | compiled runs keep no per-layer outputs; doc `qwen4_exp.py:13905-13908` |
| `ssm_mask` | must be `None` | `create_ssm_mask(h, cache[self.ssm_idx])` calls `ArraysCache.make_mask(N)`, which returns None unless the cache has `left_padding` or `lengths` set; so ordinary AR/verify is None, padded/masked batches stay eager |
| deferred GDN state | `_DEFERRED_GDN_PREV_KEEP.get() is None` | deferred-GDN verify (block drafter) disables the lane (`qwen4_exp.py:6134-6148`, `block_draft/serve_loop.py:3985-4020,4438-4445`) |
| cache | `cache[self.ssm_idx] is not None`; for each run, every layer's two state slots must be non-None | otherwise that run falls back to eager layer-by-layer (`qwen4_exp.py:14301-14333`) |
| phase | **no phase check** | gate is shape-only. Comment says "Prefill and masked/padded forwards stay eager", but a <=4-row prefill/final chunk with populated cache is not phase-excluded. First prefill chunk has None states and falls back; in practice prefill chunks are >4 rows. |
| PLE/QSA | excluded | PLE layer and full-attention/QSA layers stay eager; PLE layer breaks a run |
| verify capture | allowed | `capture=True` returns six verify rows per layer; `_VERIFY_CAPTURE` context var (`qwen4_exp.py:5745`, `6127-6132`) |
| deferred HC combine | allowed | `pending`/`defer_combine` threading is inside the graph and across run/eager boundaries; `MTPLX_QWEN4_DEFERRED_COMBINE` defaults on (`qwen4_exp.py:1983-1990`; `kernels/qwen4_m4_stage3.py:46,61-75`) |
| dtype | no explicit gate; `defer_active` only for bf16/fp16 | compiled lane itself has no dtype check (so fp16 reaches it); the compiled-GDN parity tests in the tree exercise bf16 |

`taps` and `_DEFERRED_GDN_PREV_KEEP` are why block-drafter verify/one-row prefill-finish and deferred-GDN verify rounds stay eager; MTP verify with no taps and cached state can take the lane.

### 1.3 What is compiled (layers, grouping, graph I/O)

- `_build_decode_runs()` (`qwen4_exp.py:14116-14129`; repo `14247-14260`) scans `self.layers` and emits a `("run", idxs)` for each maximal contiguous block of layers with `layer.is_linear` (`layer_type == "linear_attention"`, set at `qwen4_exp.py:13538-13540`) and no `ple` submodule, and `("eager", i)` for the rest.
- `_compiled_run_fn()` (`14131-14200`; repo `14262-14331`) does **not** compile only GDN attention: its `step()` calls `layer(h, ...)` for each `DecoderLayer` in the run. `DecoderLayer.__call__` (`13551-13615`) runs PLE (excluded from runs), `attn_hyper_connection` (HC read), `linear_attn` (GDN projections + recurrence + norm), `mlp_hyper_connection` (HC read/write), and `self.mlp` (MoE or dense MLP). So the graph contains **HC read/write + GDN + MoE/MLP + deferred-combine state** for those layers.
- Actual runs for the shipped packs (from their `config.json`; `ple_layer_ids` is one-indexed, so layer index 1):
  - Flash-Next 48L (`~/.mtplx/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed/config.json`): 36 GDN layers, PLE on layer 1, 12 full-attention layers (3,7,...,47). Runs: `(0,)`, `eager 1`, `(2,)`, `eager 3`, `(4,5,6)`, `eager 7`, ... `(44,45,46)`, `eager 47` -> **13 compiled runs / 35 GDN layers** + 13 eager layers.
  - Qwen4-35B-A3B 40L (`~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed/config.json`): 30 GDN layers, PLE layer 1, 10 full-attention layers -> **11 compiled runs / 29 GDN layers** + 11 eager layers.
  - Run layout is config-derived, not hard-coded to these two packs.
- Graph inputs/outputs (`_compiled_run_fn`, `_decode_layers_compiled` `14240-14375`):
  - inputs: `h` plus flattened `(conv, state)` per layer, plus optional `pending=(block_out,inject)` when a deferred HC write enters the run.
  - outputs: `h`, updated `(conv,state)` per layer, optionally `pending` out, and when `capture=True`, six verify rows per layer.
- Cache key: `(idxs, capture, batch_size, defer_active, has_pending_in, defer_out)`, LRU max 64 (`13693-13695`, `14202-14238`). S is not in the Python key because MLX's compile cache specializes on input shapes; each S=1..4 gets its own trace inside the same compiled callable. Weights/PLE tables are closed over as constants (Python compile allows captured arrays).
- Inside the trace: `with _launch_cuts_traced_body(), compiled_step_body()` (`14169`). This makes `launch_cuts.call_context()` return `COMPILED` even though the Python body is outside `compiled_step_body`; see `kernels/launch_cuts.py:519-570`. Custom Metal kernels inside the layer (e.g. `gdn_step_fused`, `moe_grouped_verify`, HC v3) are traced by the shaped `mx.compile` graph; Python's custom kernel call declares `output_shapes` (e.g. `kernels/gdn_step_fused.py:237-303`).
- PLE handling across runs: `pending_ple_handles` are finished at the eager PLE layer and `mx.async_eval` is called at run boundaries before a pending PLE layer (`_decode_layers_compiled` `14265-14296`, `14369-14370`). Deferred HC writes (`pending`) cross run/eager boundaries (`14252-14258`, `14334-14360`).

### 1.4 Numerics: identical to eager or can differ?

- **Design intent and tests:** bit-preserving host-overhead reduction. `tests/test_qwen4_exp_compile.py:23-48` tests flag aliasing/kill precedence. `tests/test_hc_deferred_combine_and_prefill.py:384-432` (`test_compiled_gdn_decode_runs_deferred_combine_parity`) asserts `_bits_equal` between compiled-on and compiled-off outputs and updated states for an 8-layer bf16 tiny model at rows 1 and 4, with deferred combine on/off, including a replay after the trace. `tests/test_commit_state_only.py:108-151` asserts every cache slot and next output are bit-equal between `_gdn_compiled_env=False/True` at keeps 1..3. `tests/test_qwen4_exp_capture_commit.py:132-163` uses `allclose(2e-5)` for commit-vs-fresh-forward, not for compiled-vs-eager (both golden and test run the same compiled lane).
- **Why production default is not guaranteed identical by construction:**
  - `launch_cuts.call_context()` distinguishes `COMPILED`, `EAGER_VERIFY`, `EAGER_PLAIN` (`launch_cuts.py:519-560`). The kernels are the same in all three, but gate lowerings differ: `hc_verify_read.py:82-95` states the inject gate is fused in a compiled step and eager verify, standalone precise sigmoid in eager one-row decode; `moe_grouped_verify.py:360-366` uses `gate_table(fused=True)` unless context is `EAGER_PLAIN`; `hc_verify_read.read_rows` chooses `plain_inject = context == EAGER_PLAIN and rows == 1` (`hc_verify_read.py:2324-2345`). A compiled GDN run therefore changes which lowering a GDN layer's HC/MoE takes versus eager one-row AR decode whenever those lanes are enabled.
  - The port's own optimization study measured the mechanism: JIT `sigmoid` differs from AOT `sigmoid` by <=1 f32 ulp in 24-31% of inputs; bf16 `y*sigmoid(z)` fused flips only at `z=-6.84375`, 0.1% of elements at sigma>=4; fp16 flips more often; "never move a standalone `sigmoid` into a compile or MetalKernel that stock runs as its own op" (`docs/plans/2026-12-11-rust-port-optimization.md:39-41,243`). The compiled GDN graph can fuse standalone sigmoids (beta, gated-norm gate, shared-expert gate) and selects compiled-context lanes.
  - In AR production with HC v3 on (`MTPLX_FUSED_HC_V3=1`), `GatedResidual._verify_rows_read_context` returns None at one row when the stream kernels fit (`qwen4_exp.py:2141-2145`), so `hc_verify_read` is skipped in both compiled and eager AR; the remaining compiled-vs-eager context differences at AR rows=1 are the MoE block's activation/gate tables (shared-expert fast-exp gate; `moe_shared._table_for_call` also keys its compiled/fused silu table on `in_compiled_step_body` for dtype cases where the tables disagree) and any graph-fusion effects. At verify widths S=2..4, context is `COMPILED` vs `EAGER_VERIFY`, whose fused-gate choice is the same; `hc_verify_read` proofs per context can still differ. So **AR bit-identity is likely in practice when v3 is on, but it is not proven by a production-default A/B**.
- **What the existing evidence does and does not show:**
  - `rust/tools/parity/results/kl-bisect-slice/summary.json` (4-layer slice of Qwen4-35B-A3B) toggled `MTPLX_COMPILED_GDN` on top of the *stock* arm (all fused lanes off, both compile flags 0) and got `moved:false` / `identical 4/4` short and `2/2` long; same for `MTPLX_QWEN4EXP_COMPILE`. That proves same-ops compile preserves bits on the plain graph; it does not exercise compiled-context gate lowering because `MTPLX_QWEN4_MOE_COALESCED=0`, `MTPLX_QWEN4_HC_VERIFY_READ=0`, `MTPLX_FUSED_HC_V3=0`, etc. in `stock.env`.
  - The original commit `9815971e` claims "zero quality change", but it landed three pieces together (pipelined AR, resident n-gram table, compiled GDN); the only AR receipt is `42.6 -> 51.9 t/s`, not a clean compiled-GDN-only quality/performance A/B.
  - The 2026-12-29 ocean ablation (`rust/tools/parity/results/lane-ablation-20261229.json`, README `4287-4412`) toggled many lanes but **never toggled compiled GDN**. `py_turbo_ar` (compile on, v3 on) = "The ocean stretches beyond the horizon..." (32 tok); `py_turbo_ar_hc_v3_off` (compile still on, v3 off) = "breathes ... tides ..." (23 tok). The block arms are at width 8 (S=8 > 4) and pass taps, so compiled GDN cannot engage there; the block differences (`rhythms` etc.) are not compiled-GDN effects.
  - `moe_grouped_verify.install` self-checks both reference and candidate in the `COMPILED` context (`moe_grouped_verify.py:7630-7699`); the `EAGER_PLAIN` shared-gate table is a different lowering, so an eager-AR + coalesced-MoE run (what `MTPLX_COMPILED_GDN=0` creates at production defaults) is a combination whose gate table is not the one the install proof compared. Treat any change from compiled-off as a context-lowering effect, not as proof that graph compilation is mathematically required.

**Verdict:** compiled GDN is intended to be numerically transparent and is tested bit-exact on a small path, but it is *not* guaranteed bit-identical to eager at every production configuration. The risk is small, low-order-bit gate flips, not a changed algorithm. It must be treated as a potential mover until a production-default `MTPLX_COMPILED_GDN=0` A/B says otherwise.

### 1.5 Performance rationale and what the receipts actually show

- `qwen4_exp.py:14108-14114`: qL=1 decode was CPU-dispatch bound, "~20.8 ms of Python graph construction per token against <=14 ms of GPU work (measured 2026-08-27, ar-lane census: build=20.79 ms, wait=0.00 ms)". GDN layers have fixed decode state shapes, so contiguous non-PLE runs compile once and replay in C++; QSA (growing KV/raw-key concat) and PLE (token-id consumer) stay eager.
- `server/openai.py:1310-1317`: "Compiled GDN runs (2026-08-27 receipts, measured together with a pipelined AR lane: 42.6 -> 51.9 t/s AR, GPU 57% -> 96.6% busy). That lane needed a RAM-resident n-gram table, stopped engaging once the table streamed from SSD on every Mac, and is gone with its `MTPLX_AR_PIPELINE` flag; the compiled GDN runs remain."
- Commit `9815971e` message: three pieces landed together; census `build=20.8 ms, GPU wait=0.00 ms`; "zero quality change"; no compiled-GDN-only tok/s split in the tree.
- So the Python payoff is real only because Python's per-token graph build is larger than GPU work; the exact isolated compiled-GDN contribution is unmeasured here.

### 1.6 Adjacent compiled lanes (scope boundary, not the same switch)

- `MTPLX_COMPILED_TARGET_PREFIX` / `a3b_compiled_target_prefix.py` compiles a whole 40-layer A3B target graph for the MTP-batch `target_prefix` route (`a3b_compiled_target_prefix.py:1-20,76-82,415,440,465`); the server sets it in `mtp_batch` mode. It is separate from `MTPLX_COMPILED_GDN`.
- `MTPLX_COMPILE_AR_FORWARD` (`compiled_forward.py`, `runtime.py:475-522`) compiles the whole trunk AR forward for fully-resident standard-KV loads; off by default, not the GDN lane.
- Fixed-M4 compiled verify (`qwen4_fixed_verify.py`, `graphbank.py`) has a separate recorded/banked verify path; `tests/test_qwen4_exp_capture_commit.py:345-412` shows installed fixed-M4 replay still enters `_decode_layers_compiled` when `_gdn_compiled_env=True`, so compiled GDN is not strictly AR-only in Python's verify machinery.
- The draft head / MTP head layers are not in `Qwen4ExpTextModel._decode_runs`; compiled GDN is a trunk lane.

---

## 2. Rust side

### 2.1 Existing GDN decode/prefill/fused lanes

- `rust/crates/mtplx-qwen4/src/gdn.rs`: `GatedDeltaNet` (`forward` at 325, `chain` at 499, `commit` at 596); input projections (`in_proj_qkv/z/b/a` optionally joined), conv+silu+l2norm, recurrence, gated RMS norm, output projection.
  - `forward` selects `GdnStep` when `GdnStep::takes(inputs)` (`gdn.rs:378-390`); otherwise runs `chain()` (stock chain, recurrence lanes).
  - `GdnStep` (`gdn_step.rs:1-18,37,118-212`) is one Metal launch for rows 1..=16, **B=1**, bf16, float32 state, 128-wide heads, 4-tap conv; it mirrors Python's `gdn_rows_fused.py` and is proved per layer against the chain at first use (`gdn.rs:390-410`).
  - `gdn.rs:24-145`: `GdnCache` holds `conv`, `state`, `capture`; stacks lanes for concurrent B>1 and splits back; capture/commit supports verify rollback.
- `rust/crates/mtplx-qwen4/src/gdn_prefill.rs`: prompt prefill rows (`MIN_ROWS=32`) prework (conv+silu+split+l2norm) and gated norm in two Metal launches; switch `MTPLX_QWEN4_GDN_PREFILL_PREWORK` (`Fused::Prework`, default on).
- `rust/crates/mtplx-qwen4/src/recurrence.rs`: stock `gated_delta_kernel` + chunked-WY-NAX (`MTPLX_QWEN4_GDN_WY_NAX`, default on on tensor-unit GPUs) + wide (`MTPLX_QWEN4_GDN_WIDE`, default off); both class C vs stock and first-use checked (`recurrence.rs:1-40`).
- `rust/crates/mtplx-qwen4/src/glue.rs`: compiled micro-graphs (`cached_compile!`) for HC write, l2norm pieces, gated product, RoPE pair (`Many`, shaped=false), router renorm (`Binary`, shaped=false); no whole-layer compile.
- Switches in `fused.rs:13-35,86-100,110-125`: `Fused::Reads` (`MTPLX_QWEN4_HC_VERIFY_READ`), `Steps` (`MTPLX_FUSED_GDN_STEP`), `Prework`, `WideReads`, `Combine`, `Drafts`, `DraftHead`, `PleFast`; defaults `switch_on(var, true)`. `FusedExperts` (`MTPLX_QWEN4_MOE_COALESCED`) also defaults on (`moe_grouped.rs:72-112`).
- HC lanes: `stream_read.rs`/`Fused::Reads`, `hc_v3.rs` (`MTPLX_FUSED_HC_V3`, default off unless `--profile turbo` sets it at `production_flags.rs:474`), `hc_q8.rs` (opt-in S-mode verify read).
- **No compiled-GDN code and no `MTPLX_COMPILED_GDN`/`MTPLX_QWEN4EXP_COMPILE` reader exists in Rust** (grep over `rust/crates`, `rust/tools`; only `stock.env` and parity docs mention the Python names). `rust/crates/mtplx-cli/src/production_flags.rs` does not set them; Python env passed to Rust is silently ignored.
- **No deferred-GDN-verify (`gdn_deferred_verify`) and no deferred HC combine in Rust.** `model.rs:1-2` says "the stock path (no deferred combine, no compiled decode runs)". `hc_q8.rs` notes it writes where Python defers. Therefore Python's `_DEFERRED_GDN_PREV_KEEP` guard has no Rust counterpart; only `taps`/mask/capture/whole-verify boundaries matter here.

### 2.2 Where a compiled/grouped decode path would hook in

- `Model::run_inner` (`rust/crates/mtplx-qwen4/src/model.rs:1337-1435`, layer loop at 1398-1428) builds one layer at a time; `layer_forward` (`1464-1512`) applies PLE (if any) and then either:
  - **existing replay hook:** if `Mixer::Linear(_)` and `LayerReplay` exists, `replay.whole(&hidden, q8, &mut cache.gdn, weights, build)` (`model.rs:1485-1501`; `replay.rs:213-290`), which records/replays the whole GDN layer including MoE and HC; or
  - eager `layer.read` → `mix` → `layer.rest` (for attention layers `attention_forward` has its own enter/leave replay sites).
- A grouped compiled-GDN path would sit exactly where the `replay.whole` block sits: precompute runs from `Config.text.layer_types`/`Config::has_ple`, and before the loop (or at the start of each run) call one grouped program with `h` and all run caches, then distribute updated states back. PLE-bearing layers cannot sit *inside* a multi-layer run because Rust's PLE is a separate pre-layer module that injects into `hidden` between layers; a PLE layer therefore remains a run boundary (and can stay eager, or be served by the existing single-layer `replay.whole` after PLE). QSA/full-attention layers and taps/mask/whole-verify paths stay eager/their existing path.
- **Do not mistake existing `LaunchReplay` for compiled GDN:** `MTPLX_RS_LAUNCH_REPLAY` is per-layer, off by default, requires `Fused::Reads`, `Fused::Steps`, `FusedExperts` and `[1, rows 1..=16, _]` bf16 (single sequence only; `replay.rs:130-160`), and records actual Metal launches rather than `mx.compile`. `MTPLX_RS_WHOLE_VERIFY` records a whole fixed-capacity (256-key) verify for sampled block requests; it is mutually exclusive with `MTPLX_RS_LAUNCH_REPLAY` (`model.rs:418-427`) and is not an AR lane.

### 2.3 mlx-rs compile support and what it can/cannot do

- `mlx-rs` 0.34.0 (fork `pittengermdp/mlx-rs@553f4ad`) links MLX 0.32.2; `mlx_rs::transforms::compile::compile(f, shapeless)` exists and is used by `mtplx-mlx::cached_compile!` (`mtplx-mlx/src/lib.rs:108-160`).
- Supported signatures: unary/binary/ternary/`Many` (`&[Array] -> Result<Vec<Array>, Exception>`), cached per thread and stream. The macro defaults `shapeless=true`; pass `false` for graphs with slices/reshapes/concat, and compile per shape.
- **Custom kernels:** The repo's `compile_bit_identity.rs` custom-kernel test used `cached_compile!(Binary, ..., (&input,&signs))`, i.e. default `shapeless=true`, and hit `[Primitive::output_shapes] CustomKernel cannot infer output shapes` (`compile_bit_identity.rs:217-246`). My short probe on the same MLX 0.32.2 shows the limitation is **shapeless tracing**, not custom kernels:
  - `mx.compile(launch, shapeless=False)` over an `mx.fast.metal_kernel(..., output_shapes=[...])`: **OK, bits equal**;
  - `mx.compile(launch, shapeless=True)`: **ValueError: `[Primitive::output_shapes] CustomKernel cannot infer output shapes`**.
  So a Rust whole-layer compile would need shaped compile; whether `mlx-rs`'s shaped path traces `MetalKernel` (including `fwht32`, `gdn_step`, `moe_grouped`, `hc_v3`, `lut4`) has **not** been verified in Rust (the existing test only proves the shapeless failure). This should be a 30-minute probe before ruling the direct compile route in or out.
- **Captured arrays:** `mlx-rs` compile does **not** accept closure-captured `Array`s (`compile_bit_identity.rs:40-42`: "MLX rejects a compiled closure that captures an array (`Attempting to compile a function with uncaptured inputs is not allowed`), so every case here passes all its arrays as arguments"). Python `mx.compile` captures weights from the layer closure; I verified a closure-captured weight array compiles and runs in Python. A Rust whole-layer compile therefore must pass every weight (GDN projections, HC weights, MoE/LUT4 weights, norms, tables) as input arrays, or extend `mlx-rs` with captured-input support / use `compile_with_state` for weights. For a 3-layer run that is on the order of 100-150 arrays per call; collecting/cloning them every step erodes the headroom.
- **Numerics:** `compile_bit_identity.rs` finds 0 differing elements for same-ops elementwise, dense matmul, shaped-vs-shaped trace and cached trace reuse; however the plan doc records JIT-vs-AOT sigmoid differences and says not to pull standalone sigmoids into compiled kernels (`docs/plans/2026-12-11-rust-port-optimization.md:39-41,243`). `mtplx-mlx` already compiles `silu/swiglu/softplus/gated_delta_g/log_g` shapeless; their inputs are passed, not captured. A whole-layer compile would pull standalone `sigmoid` calls (GDN beta/gate, HC gates, shared expert gate) into a larger JIT graph, so bit-identity is not automatic.

### 2.4 Existing launch replay: the real Rust analog, and why it is currently off

- `mtplx-replay` (`rust/crates/mtplx-replay/`) hooks MLX's Metal encoder; `Recorder::install()` must run before MLX compiles its first kernel. `Site<K>` records a call, pins weights, seals a program, proves it by a second recording plus bit checks, then replays; refusal falls back to MLX. It records **actual launches, including custom kernels**, so it sidesteps the shapeless-compile limitation entirely.
- `MTPLX_RS_LAUNCH_REPLAY=1` installs a recorder at model load (`model.rs:419-427`); `LayerReplay::whole` records each GDN layer's read+mixer+HC/MoE; attention gets enter/leave and pool sites; `MTPLX_RS_REPLAY_SKIP` bitmask: bit0 skips whole (GDN) layers, bit1 skips attention enter/leave, bit2 skips pool (`replay.rs:36-45,213-421`). `MTPLX_RS_REPLAY_SKIP=6` therefore leaves only whole GDN-layer replay. Integration test: 870 kinds proven, 27,110 runs, bit-exact (`README.md:1405`).
- **Measured served results (all off by default):**
  - `MTPLX_RS_LAUNCH_REPLAY=1` vs off, 3 rounds: replay-on 167.7 vs replay-off 182.1 tok/s (`README.md:1402-1408`).
  - Served table (`README.md:2769-2785`): short verify 13.758 -> 14.022 ms/call; 8K verify 14.926 -> 15.940; short decode 5.896 -> 6.006 ms/tok; 8K decode 5.944 -> 6.245. Outputs matched.
  - Per-layer replay subset table (`README.md:2883-2910`): replay-all 16.611 vs no-replay 14.805 ms verify/call; GDN-only 16.215; attention-only 14.843; no subset wins. "Production's native engine instead replays the whole verify as one program ... port's replay is 30 recurrent whole sites plus 10 attention enter/leave pairs."
  - Whole-verify replay (`README.md:3036-3065`): host build fell 6.8-8.3 -> 1.6-1.7 ms, but total rose 13.1-13.8 -> 14.7-14.8 ms; the normal path's build is largely hidden behind GPU work, and replay adds apply overhead. Native executor bridge (`MTPLX_RS_NATIVE_REPLAY`, off) gave 13.6-13.8 ms vs 14.7-14.8 MLX-primitive replay vs 13.1-13.4 normal (`README.md:3307-3315`).
- `model/whole.rs` records a whole fixed-capacity dense verify with ids/positions/live-counts/grams as inputs and cache/GDN/PLE captures as outputs; kind includes rows/q8/capture/taps/layout; it rejects non-fixed or unsupported layouts. It is a negative result for the current design, not a production lane.
- Consequence: the Rust runtime's per-token host build is much smaller than Python's (graph_build_cost: ~1.9-2.0 ms of ~1,617 nodes; `graph_build_cost.rs:1-70`) and is overlapped by launch-ahead. The measured replay overhead currently exceeds the hidden build cost.

### 2.5 Can a Rust compiled GDN be bit-identical to eager?

- **Via `mtplx-replay` (recorded launches):** yes by construction if the `Site` proof passes; it replays the exact launches (custom kernels included) and checks output bits on two recordings; a mismatch refuses and leaves the layer eager. This is the parity-safe option. It is also a *different numeric contract* from Python `mx.compile`: it reproduces Rust eager bits, not Python's compiled-context fast-exp lowerings.
- **Via `mx.compile`:** not guaranteed. Same-ops compile is measured exact in simple cases, but a whole-layer graph can fuse standalone sigmoids and, if it mirrors Python's compiled-context kernel selection, can select different gate lowerings. At bf16/rows=1 the measured flip rate is tiny; at fp16 it is materially larger. Without per-layer/per-pack bit proofs, it would be Class B/C, not Class A. Quantified risk from the repo's measurements: f32 sigmoid JIT-vs-AOT 1-ulp differences in 24-31% of inputs; bf16 `y*sigmoid(z)` flips at `z=-6.84375` only (0.1% at sigma>=4); fp16 gated-RMSNorm 14/262,144; qmv->qmm switches with row count for concatenated projections. Treat any output change as potential token flip on near-ties, which the ocean ablation shows this model is sensitive to.
- **Python compiled-GDN parity vs Rust:** Python's compiled lane is not defined as "bit-identical to Python eager"; its production default is the compiled lane. If the goal is "Rust output equals Python production output", matching Python's compiled-context lowerings matters only if the ablation shows they move the target output. A bit-exact Rust replay lane by itself would match Rust eager, not necessarily Python's compiled lowering.

---

## 3. Concrete port and validation plan

### 3.1 Decision tree

1. **Does Python production output change when compiled GDN is disabled?** Run the missing Python arms (§3.2). If no: compiled GDN is an optimization only; do not port for parity. If yes: compiled GDN is a production numerical mover; go to step 3.
2. **Does Rust's existing GDN-only launch replay help performance?** Run `MTPLX_RS_LAUNCH_REPLAY=1` with `MTPLX_RS_REPLAY_SKIP=6` (§3.2). If it is flat/faster: the practical "compiled GDN" already exists via grouped replay; consider exposing/grouping it. If slower (expected from current per-layer data): direct compile is unlikely to pay; keep the lane off/absent.
3. **If a compiled-GDN implementation is still required** (either Python ablation proves it moves outputs, or a future Rust profile makes graph build non-overlapped): implement **grouped GDN-run recorded-launch replay** first, not `mx.compile`. Only consider direct `mx.compile` after a Rust shaped-compile custom-kernel probe and a weight-input refactor; treat it as a research project.

### 3.2 Ablations to run (no model server changes beyond normal A/B; no code changes)

Use the existing lane-ablation harness / `lane-ablation-20261229.json` style. The production Python leaf server has compiled GDN ON by default; set the env explicitly on the arm to be sure. In Python, either flag falsy kills both; set both for clarity. Run the prompt matrix on **both the ocean prompt (30 prompt tokens) and the autumn prompt (35 prompt tokens, the other known divergent case)**; record exact text and token IDs. The block width-8 arms are controls where compiled GDN is gated off (S=8, taps), so they should be unchanged by the compile flags.

**Python arms (ocean prompt, temperature 0, max_tokens 48, turbo, AR):**

| arm | env delta | expected / purpose |
|---|---|---|
| `py_turbo_ar` baseline | none (known: horizon, 32) | reference, compiled on + v3 on |
| `py_turbo_ar_compiled_off` | `MTPLX_COMPILED_GDN=0`, `MTPLX_QWEN4EXP_COMPILE=0` | **decisive**: does compiled GDN move the AR branch? |
| `py_turbo_ar_hc_v3_off` | `MTPLX_FUSED_HC_V3=0` (known: tides, 23) | reference, compiled on + v3 off |
| `py_turbo_ar_hc_v3_compiled_off` | `MTPLX_FUSED_HC_V3=0` + both compile flags 0 | isolates compiled-context vs eager HC read when v3 off |
| `py_turbo_block_compiled_off` (control) | `MTPLX_COMPILED_GDN=0` on block width 8 | expect identical to `py_turbo_block` (rhythms, 21): S=8 > 4 and block passes taps, so compiled GDN does not engage. Any difference is not compiled GDN. |
| `py_turbo_ar_compiled_off_hc_read_off` (optional) | compile 0 + `MTPLX_QWEN4_HC_VERIFY_READ=0` | isolates the one-row HC verify read if P1/P3 differ |
| MTP depth-3 (optional) | baseline vs compile 0 | only if MTP verify acceptance matters; S<=4 can engage compiled GDN; block width 8 doesn't |

**Python reference/eager arms (optional, in-process):** source `stock.env` (sets both compile flags 0, HC v3 0, all fused lanes 0) and run `reference.py --max-tokens ...` for a true eager baseline; note `reference.py` does **not** apply server defaults, so a no-env reference run is already compiled-GDN-off, not production. For production-default semantics use the served arms or export the family stamp.

**Rust arms (existing code, AR, same prompt):**

| arm | env delta | purpose |
|---|---|---|
| `rs_turbo_ar_v3` baseline | none (known: edge of sight, 48) | reference |
| `rs_turbo_ar_v3_off` | `MTPLX_FUSED_HC_V3=0` (known: edge of sight, 32) | reference |
| `rs_turbo_ar_gdn_replay` | `MTPLX_RS_LAUNCH_REPLAY=1`, `MTPLX_RS_REPLAY_SKIP=6` | whole-GDN-layer launch replay (closest existing analog); expect same tokens (bit-exact replay) + timing |
| `rs_turbo_ar_gdn_replay_v3_off` | above + `MTPLX_FUSED_HC_V3=0` | same |
| `rs_turbo_ar_full_replay` (optional) | `MTPLX_RS_LAUNCH_REPLAY=1` (skip 0) | full replay upper bound |
| `rs_turbo_block_*` (optional) | same replay flags on block width 8 | verify control; GDN-only sites only (attention not replayed) |

Notes: `MTPLX_RS_LAUNCH_REPLAY` must be set at model load; it is incompatible with `MTPLX_RS_WHOLE_VERIFY`; it requires `Fused::Reads`, `Fused::Steps`, `FusedExperts` enabled and bf16. `MTPLX_RS_REPLAY_SKIP=6` leaves only whole GDN layers (bit 0 unset). Expect Rust replay-on to keep the text identical; if it does not, inspect the replay report/refusal rather than treating it as compiled-GDN equivalence.

**Interpretation:**

- `py_turbo_ar_compiled_off` == `py_turbo_ar` -> compiled GDN does **not** explain Python's `horizon` branch; Rust's `horizon` vs `edge` divergence is from another lane. Remove compiled GDN from the blocker list for parity; optionally leave lane absent/ignored.
- `py_turbo_ar_compiled_off` != `py_turbo_ar` -> Python production's AR branch depends on compiled-context behavior. Compare with `py_turbo_ar_hc_v3_off` and `py_turbo_ar_hc_v3_compiled_off`: if the compiled-off v3-off arm matches v3-off-compiled-on (`tides`), the compiled context is not the cause; if compiled-off v3-off differs from both, the compiled-context HC/MoE gate lowering is the mover. For Rust exact-AR parity, reproduce that specific lowering (e.g. match Python's EAGER_PLAIN inject gate / MoE gate table) rather than porting graph compilation blindly.
- `py_turbo_block_compiled_off` should equal `py_turbo_block`; if it does not, investigate, because compiled GDN is gated off at width 8 with taps.
- `rs_turbo_ar_gdn_replay` tokens should equal `rs_turbo_ar_v3` (or v3-off baseline); its tok/s and verify/call tell whether GDN-only replay is viable. If it is slower, that is direct evidence against building a compiled-GDN lane for performance.

### 3.3 If implementing: recommended API/design (grouped GDN-run replay)

**Module/API (proposed):**

- Extend `mtplx-qwen4::replay` with a `RunReplay` (or a `runs` mode on `model::Model`) that records N contiguous GDN layers as one `mtplx_replay::Site`. Reuse `Site::call` with inputs `[h, conv0, state0, conv1, state1, ...]`, outputs `[h', conv0', state0', ... (+ capture rows if enabled)]`, and a `weights` closure concatenating all run layers' `arrays()`.
- Keep `LayerReplay::whole` for single/layer fallbacks; add a `CompiledGdn`/`GdnRuns` prepared at model load:
  - runs from `Config.text.layer_types` + `Config::has_ple`; maximal consecutive `LayerType::LinearAttention` layers **without a PLE layer inside** (mirror Python's grouping): Flash-Next -> 13 runs / 35 layers; 35B -> 11 runs / 29 layers. A PLE layer can remain on the existing single-layer `replay.whole` after `Ple::forward` or stay eager; do not put it inside a multi-layer run.
  - inputs/outputs as above; include `Kind { batch, rows, q8, capture, row_stable, free_rows }`; only B=1 initially, then B<=16; bf16 first, fp16 after proof.
  - eligibility: gate behind env at `Model::load`; `taps` none, mask none, cache states present, `!whole::enabled()`/not fixed-dense replay, `!cache.capturing()` initially (or implement capture outputs for commit), `Fused::Reads/Steps/FusedExperts` enabled, pointer/recorder installed; any refusal/unsupported -> eager path.
  - `Site` gives two-call proof and fallback; expose `Report` counts (proven/recorded/refused/runs) and a startup line/health field; add `MTPLX_RS_REPLAY_SKIP`-style force for A/B.
- Env parsing: read `MTPLX_COMPILED_GDN` and `MTPLX_QWEN4EXP_COMPILE` with Python's exact truthy/falsy alias semantics (`1,true,yes,on`; explicit falsy on either kills; both unset -> default). Default **OFF** in Rust until a served A/B proves it; if Python server-default parity is required for the env receipt, let `--profile turbo`/qwen4 server stamp set both only after the gate. Do not alias `MTPLX_COMPILED_GDN=1` directly to the current per-layer `MTPLX_RS_LAUNCH_REPLAY` without measuring; and never silently make `MTPLX_COMPILED_GDN=1` slower while pretending it is Python's lane.
- Telemetry: startup line / health fields: enabled, runs/layers covered, sites proven/refused, engaged forwards; per-request or periodic counts; mirror `MTPLX_RS_LAUNCH_REPLAY` report style.
- Interaction: `MTPLX_RS_WHOLE_VERIFY` takes precedence for fixed-dense sampled verify (do not nest); `MTPLX_RS_LAUNCH_REPLAY` may be the underlying recorder; avoid double-recording the same layer; q8 verify lane / `verify_lane` and `FreeRows` modes must be in `Kind` or force fallback.

**Direct `mx.compile` variant (not recommended unless probe passes):**

- Probe 1: Rust shaped compile of `fwht32`/a trivial `MetalKernel` with `cached_compile!(..., false)`; if it fails in Rust, direct compile is dead without an mlx-rs/mlx-sys fix.
- Probe 2: captured weight arrays in Rust compile; if rejected, all weights become explicit inputs (or extend mlx-rs). Estimate ~100-150 arrays per 3-layer run; requires refactoring layer forward to read weights from an input slice rather than `self`, for GDN, HC, norms, MoE/LUT4 — large.
- Numeric proof needed per (dtype, GPU, rows): hidden state, GDN state, logits; fp16 likely not bit-exact for gated norms; treat as Class B/C.

### 3.4 Tests and fixtures if implemented

- Env/gating unit tests mirroring `tests/test_qwen4_exp_compile.py:23-48`: alias OR, explicit-falsy precedence on either name, both unset, server/profile stamp, kill switch overrides profile.
- Run-grouping tests for 48L/40L configs: expected runs/layers; PLE boundary, attention boundary, taps, mask, cache None, S>4, B>16, capture, whole-verify precedence.
- Bit-parity: reuse `mtplx_replay` Site proof (two recordings + bit checks) and add direct comparisons for random inputs at rows 1..4 (bf16/fp16), B=1 (then cohorts), with/without capture/commit, against the eager path built with `Fused`/`CompiledGdn` forced off; assert exact bits (or document tolerance where Python explicitly allows).
- Existing relevant tests: `tests/test_hc_deferred_combine_and_prefill.py:384-432` (compiled vs eager bit equality, 8L bf16, rows 1/4, deferred combine); `tests/test_commit_state_only.py:108-151` (cache-slot bits, compiled/eager); `tests/test_qwen4_exp_capture_commit.py:132-163` (commit vs fresh, allclose 2e-5); `tests/test_server_openai.py:991` (env allowlist); parity `kl-bisect` style.
- Python fixtures to record if matching compiled-context: per-forward logits/hidden dumps from Python production (`MTPLX_COMPILED_GDN=1` and `=0`) for the ocean/autumn prompts, plus block width 8 and MTP depth 3 if in scope; store prompt ids and outputs under `rust/tools/parity/results`.
- Performance gate: served A/B using `bench_port_fixes.py`/`port_flag_window.sh` style, AR and MTP/block; require no regression and no TTFT regression; report engagement counts; if no gain, leave off and record negative result like replay/whole-verify.

### 3.5 Effort, risk, and performance expectation

| option | effort | main risk | expected result |
|---|---:|---|---|
| No code; accept Python env as ignored / document; run ablations | XS (hours) | none runtime; parity contract must be accepted | recommended for production switch; compiled GDN likely inert at AR |
| Alias/force existing GDN-only `LaunchReplay` under new env | S (1-2 days) if just mapping; not recommended to enable default | replay is slower; doesn't reproduce Python compiled-context numerics; not grouped | negative today; measure first with `MTPLX_RS_REPLAY_SKIP=6` |
| Grouped GDN-run replay via `mtplx-replay` | M (3-6 days + perf gate) | added site/apply overhead; PLE/capture/B>1/whole-verify interactions; bit-exact to Rust eager, not Python compiled context | ~0 to negative on current Rust; only proceed if measurement justifies |
| Direct `mx.compile` whole-layer runs | L (weeks) | shaped custom-kernel support unverified; weight-as-input refactor; numeric proofs; fp16 | unlikely to pay; Python's 20.8 ms build does not exist in Rust |
| Whole-program/native replay executor (broader) | L | separate project; native executor measured slightly slower than normal on whole verify | future structural lever, not compiled GDN |

**Why not expect Python's win:** Python's compiled lane replaced ~20.8 ms of per-token Python graph build. Rust's host build is ~1.9-2.0 ms (~1,617 nodes) and is overlapped by launch-ahead; whole-verify replay cut build by ~5-6 ms but made total time worse because build was hidden and apply added cost; per-layer replay is slower on served decode/verify. Theoretical max gain if all GDN-layer build were removed and on critical path: ~1-1.5 ms/token (GDN layers are 35/48 or 29/40 layers); likely net ~0 or negative with current replay mechanics. If graph build ever becomes non-overlapped (e.g. PLE hashing/gather moves off host, or host becomes bottleneck), re-evaluate.

---

## 4. Done definition and blocker assessment

**"Done" for compiled-GDN parity (if the lane is pursued):**

1. Env surface matches Python: `MTPLX_COMPILED_GDN` + `MTPLX_QWEN4EXP_COMPILE` coupled alias semantics, explicit-falsy kill precedence, load-time read, profile/server default documented (or explicitly stated as not defaulted in Rust).
2. Engagement envelope documented and implemented: B/S row gates, taps/mask/cache/deferred-state boundaries, PLE/QSA eager, capture/verify and whole-verify precedence, fallback on any unsupported shape/mode.
3. Numerics: bit-identical to Rust eager on every supported production shape (preferred proof: `mtplx-replay` Site two-call proof), or an explicit Class B/C tolerance with KL/token acceptance if matching Python's compiled-context lowering; no silent fallback to a different math path. Tests cover AR S=1, verify S=2..4, capture/commit, B>1 if claimed, bf16/fp16 as claimed.
4. Performance: served A/B shows no regression (and ideally a win) in AR + verify; otherwise lane stays off and the negative result is recorded. No TTFT/decode regression; no extra memory pressure beyond recorder pins.
5. Observability: startup/report counts of runs/layers proven/refused/engaged and fallback reasons; `MTPLX_COMPILED_GDN=0` and `MTPLX_QWEN4EXP_COMPILE=0` both disable cleanly.
6. Ablations: Python production-default compiled-off AR/block/MTP arms recorded and explain the AR branch; Rust replay-only and (if built) grouped-lane arms recorded.

**Is it a blocker for production switching?**

- **No, not for compiled GDN by itself.** Current Rust production (without compiled GDN) already matches or beats Python in 5/6 served decode columns in the 2026-12-27 comparison (`README.md` § "Final served comparison") and the lane is a host-overhead optimization whose Python benefit is tied to a 20.8 ms Python graph build. The existing Rust analog is measured slower, bit-exact, and off by default.
- **Conditional caveat:** If the missing Python production-default `MTPLX_COMPILED_GDN=0` ablation shows compiled GDN changes the target AR/MTP outputs, then compiled-GDN *numeric behavior* becomes part of exact-output parity; that is a parity requirement (match the compiled-context lowering), not evidence that Rust must port `mx.compile`. Resolve with the ablation before scheduling port work.
- **Actual blockers remain broader lane parity:** per `README.md:4412`, AR lane-by-lane parity, autumn/long-prompt divergence, native replay executor, and v3 on block-drafter verify are still open. The 2026-12-29 ablation shows Rust AR reaches the "stretches" branch even with v3 off, so at least one non-compiled lane still differs; `horizon` vs `edge of sight` is unresolved after the shared prefix. Chasing compiled GDN without isolating that lane risks optimizing the wrong thing.

**Remaining production-readiness items (non-exhaustive, from the port's own notes):**

- Resolve Python-production AR/MTP parity by lane: run the compiled-GDN-off arms above, then attribute the remaining `horizon` vs `edge of sight` continuation and autumn/long divergences to specific lanes (`FUSED_GATE_UP`, `MOE_COALESCED`, `FUSED_QSA_QKV`, HC v3/read, prefill split, etc.). The existing 4-layer KL bisect movers were `FUSED_GATE_UP`, `FUSED_QSA_QKV`, `MOE_COALESCED` (plus GDN recurrence lanes on the long arm); compiled GDN and HC v3 did not move numbers on that slice with the stock arm.
- Keep the normal production lanes (fused GDN step/prework, HC v3, MoE coalesced, QSA lanes) as the default; compiled GDN is optional and should remain off unless a served A/B shows both bit parity and a win.
- If exact Python-production output is the acceptance bar and compiled GDN proves to move it, reproduce the compiled-context lowerings (or grouped replay with matching lowering) as a separate, gated parity item; do not assume `MTPLX_RS_LAUNCH_REPLAY` (bit-exact to Rust eager) reproduces Python's compiled lane.
- Separate open lanes outside this scope: native replay executor/whole-program replay, v3 routes on block-drafter verify, draft scoring above width 4 (`nax_q4_matmul`), long-context prefill selection, and Python's `MTPLX_COMPILED_TARGET_PREFIX` path if `mtp_batch`/target-prefix is in production acceptance.

---

## 5. Evidence index (exact paths / anchors)

**Python live overlay:**
- `~/.mtplx/overlay-hol/pkg/mtplx/models/qwen4_exp.py`: flags `13675-13692`; layer call / is_linear / PLE `13531-13615`; `_forward` compiled gate `13904-13966`; runs/compiled fn/decode `14107-14375`; verify capture `5745`,`6127-6132`; deferred GDN `6134-6148`; `GatedDeltaNet` `1079-1310`; fused step `1606-1640`; HC context/v3 `1983-2100`, `2117-2210`, `2420-2510`.
- `.../server/openai.py`: family condition `1307`; compiled-GDN receipts/comment `1310-1317`; alias parsing/defaults `1349-1382`; overrides applied `5525`.
- `.../profiles.py`: allowlist `439-440`.
- `.../kernels/launch_cuts.py`: context semantics `519-570`.
- `.../kernels/hc_verify_read.py`: context lowerings `82-95`, `1327-1331`, `2324-2345`.
- `.../kernels/moe_grouped_verify.py`: gate tables `323-366`, install proofs `7600-7720`; `MIN_ROWS/MAX_ROWS` `94-100`.
- `.../block_draft/serve_loop.py`: deferred GDN enabling `3985-4020`; deferred scope/taps `4438-4475`.
- `.../a3b_compiled_target_prefix.py`: separate target-prefix compiled lane `1-20,76-82,415,440,465`.

**Repo Python/tests/docs:**
- `mtplx/models/qwen4_exp.py:13798-13818` flags, `14072-14091` gate, `14247-14312` runs/fn, `14371-14507` decode layers.
- `tests/test_qwen4_exp_compile.py:23-48`; `tests/test_hc_deferred_combine_and_prefill.py:384-432`; `tests/test_commit_state_only.py:108-151`; `tests/test_qwen4_exp_capture_commit.py:132-163,345-412`; `tests/test_server_openai.py:991`.
- `docs/releases/v2.10.2.md:21`; `docs/plans/2026-12-11-rust-port-optimization.md:39-41,243,513-525`; commit `9815971e` message; `159e78d0` message.

**Rust:**
- `rust/crates/mtplx-qwen4/src/gdn.rs`: cache `24-145`, `forward` `325`, `launch` `378`, `chain` `499`, `commit` `596`.
- `rust/crates/mtplx-qwen4/src/gdn_step.rs`: docs `1-18`, `MAX_ROWS` `37`, `takes` `189-196`, `run` `212`.
- `rust/crates/mtplx-qwen4/src/gdn_prefill.rs`: docs `1-10`, `MIN_ROWS` `28`.
- `rust/crates/mtplx-qwen4/src/recurrence.rs`: docs `1-30`, `switch_on` `217-230`.
- `rust/crates/mtplx-qwen4/src/fused.rs`: lanes/switches `13-35,86-100,110-125`.
- `rust/crates/mtplx-qwen4/src/model.rs`: stock-path doc `1-2`; recorder install `407-427`; layer loop `1337-1435` (loop `1398-1428`); `layer_forward` `1464-1512`; replay hook `1485-1501`.
- `rust/crates/mtplx-qwen4/src/replay.rs`: docs `1-20`; switch `36`; `Kind::of` `130-160`; `whole` `213-290`.
- `rust/crates/mtplx-qwen4/src/model/whole.rs`: docs `1-30`; fixed-dense verify replay.
- `rust/crates/mtplx-mlx/src/lib.rs`: compile helpers `108-160`; activations `168-233`.
- `rust/crates/mtplx-mlx/tests/compile_bit_identity.rs`: findings `1-42`; custom kernel test `217-246`.
- `rust/crates/mtplx-mlx/tests/graph_build_cost.rs`: `1-70`.
- `rust/crates/mtplx-mlx/src/moe_grouped.rs`: `72-112`; `lut4/kernels.rs`, `row_stable.rs`, `gdn_step.rs`, `hc_v3.rs` all build `MetalKernel`s.
- `rust/crates/mtplx-cli/src/production_flags.rs`: turbo sets HC v3 `474`; no compiled-GDN flag.
- `rust/tools/parity/stock.env`: both compile flags `34,41-42`; `rust/tools/parity/README.md`: sections `1402` (replay status), `2769` (replay slower), `2883` (per-layer loses), `3036` (whole-verify negative), `3307` (native replay), `4287-4412` (ocean lane ablation; compiled GDN not toggled; still open); `results/lane-ablation-20261229.json`; `results/kl-bisect-slice/summary.json`; `results/replay-probe-20261225/summary.md`.

**Probe performed (no model):** runtime venv Python, MLX 0.32.2, default device GPU; trivial `mx.fast.metal_kernel` with declared output shape:
- `mx.compile(launch, shapeless=False)` -> executes, bits equal to eager;
- `mx.compile(launch, shapeless=True)` -> `ValueError: [Primitive::output_shapes] CustomKernel cannot infer output shapes`;
- closure-captured weight array in `mx.compile` -> works in Python.
This isolates the Rust `compile_bit_identity` custom-kernel refusal to its `shapeless=true` default; it does not prove Rust's shaped path works (still to probe), nor that Python's compiled GDN is numerically identical at production defaults.
