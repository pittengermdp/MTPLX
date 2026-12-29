# Native Replay Executor — Scope Report (Rust port of MTPLX)

**Worktree (read-only):** `/Users/pittengermdp/development/MTPLX/.claude/worktrees/rust-beat-python` @ `b62a96ea` (`fix(verify): keep AR HC v3 out of block prefill and record parity probes`, 2026-12-29)
**Method:** source/README/results inspection only. No model servers, no benchmarks, no workspace edits. (Other agents have concurrent uncommitted changes in `mtplx-mlx`/`qwen4`; I made none. Line references are to the state inspected at `b62a96ea` plus those working-tree edits.)
**Deliverable:** this file.

---

## Bottom line

1. **Python's native executor is a Metal-launch recorder plus an own-queue replayer around MLX**, with a Python-side `ReplaySite` lifecycle (warm → record twice → bit-check → replay → fallback). It is default-on in production, but it is an *execution-layer* optimization: MLX stays the reference and fallback, every program is bit-checked, and `MTPLX_NATIVE_ENGINE=0` on the block ocean run changed native rounds to `0/11` while leaving the 21-token answer, draft/accept counts and verify widths identical.
2. **Rust already has the core recorder/builder/sealed/Site and a working native-executor bridge**, but only two narrow replay sites exist (`MTPLX_RS_LAUNCH_REPLAY` per-layer, off; `MTPLX_RS_WHOLE_VERIFY` fixed-dense whole verify, sampled-only and off) and **every measured form is slower or neutral**. The fixed-dense path *without* replay is the only isolated positive: ~0.2–0.3 ms/round.
3. **Native replay is not required for the production switch** (correctness/parity), and it would not by itself close the current performance gap. The Rust engine stages are still behind Python at pinned width 4 (verify 13.80/15.15 ms vs Python 12.57/12.79 ms; draft 1.30/1.40 vs 1.21/1.21 ms); Rust's wins are in client/transport overhead and some short-prompt columns. Python's own measured replay prize is ~0.40–0.57 ms/token on warm/later block-8 requests (6–9%; short prompt 0.57), ~0.69–1.21 ms/token on MTP3 (9–16%), and **zero/negative on AR**.
4. **Recommendation: do not port now.** Keep the Rust switches off. Revisit only if the GPU verify floor drops enough that the 6.2–6.8 ms host graph build becomes exposed, or if the execution can encode a replayed whole verify asynchronously without the synchronous input-eval/serial-apply penalty that made the current whole-verify experiments lose. A focused revisit plan is in §5.

---

## 1. What the native executor actually is in Python

### 1.1 Identity and packaging

- Pure-Python side: `mtplx/engine/` (~15.6k lines: `site.py` 4.3k, `contracts.py` 1.8k, `v3_verifier.py` 1.4k, `runtime.py` 1.4k, `verdict_table.py` 1.1k, `sites.py` 0.7k, `builder.py` 0.5k, `ir.py` 0.4k, switches/coverage/etc.). Compiled side: `native/engine/` (~14.7k lines ObjC++/C++/headers: `recorder.mm` 915, `executor.mm` 2828, `executor.h` 678, `engine.h` 193, `kernels.mm` 617, `v3_round_builder.mm` 1584, `v3_metal_registry.mm` 893, `ple_ssd.mm` 3176, etc.).
- `native/VERSION` = **0.7.0**; `mtplx/engine/runtime.py:39` `NATIVE_API = 2`; required native symbols are checked at load (`runtime.py:42`); `native/engine/v3_abi.h:26` `kNativeApiVersion = 2`. The module is built per Python version against the pinned MLX through `native/package.py` (nanobind), and `runtime.available()` loads it lazily, never raising on import.
- `mtplx/engine/coverage.py` lists the served backends (`inkling2_loop`, `qwen4_exp`, `qwen4_moe`, `qwen4`, `qwen3_5_moe`, `qwen3_5`) and reports `serves` in `/health` when the module loads. This is a **capability list**, not a claim that every route runs on every block-drafter verify.
- Two different native things share the package:
  1. **The launch recorder/executor** (`engine.h`, `recorder.mm`, `executor.mm`, `dense_replay.h`, `dense_decode.h`, `batch_mtp*.h`, `history_rows.cpp`). This is what `ReplaySite` uses and what this report scopes.
  2. **The v3 runtime-parameterized round builder** (`v3_abi.h`, `v3_round_builder.*`, `v3_metal_registry.*`, `mtplx/engine/v3_verifier.py`, `contracts.py`). It consumes C1–C6 ABI structs (C2 `RoundSlotInputABI`, C4 `DecisionCommitABI`, C6 `RuntimeReceiptABI`) and is a separate direct-Metal route. The parity log is explicit: the v3 route switches (`MTPLX_V3_MOE_PANEL`, `MTPLX_V3_GDN_TREE`, `MTPLX_V3_HC_DECODE`, `MTPLX_V3_GQA_PAGED_ATTEND`, `MTPLX_V3_QSA_INDEX`, `MTPLX_V3_PLE_SEGMENTED`, `MTPLX_V3_DENSE_MLP`) left the block-drafter verify launch count at 770.55–771/run and GPU time at 12.04–12.11 ms, with acceptances unchanged; "the verify is the native engine's replay of MLX launches; the v3 operations are not on it" (`rust/tools/parity/README.md:2177-2199`). Do not conflate v3 coverage with block-drafter replay.

### 1.2 Recording → building → sealing → replaying

**Recording** (`native/engine/recorder.mm`):

- `install_hooks` (`recorder.mm:703`) obtains the AGX compute-encoder class by asking the device for an encoder, then wraps the methods with `class_replaceMethod` (`:617`) in `install_encoder_hooks` (`:627`): setComputePipelineState, setBuffer:offset:atIndex:, setBufferOffset, setBuffers, setBytes, setThreadgroupMemoryLength, both dispatch forms, both memory barriers, endEncoding; optional indirect dispatch, strided binds, executeCommandsInBuffer, setTexture.
- A recording is **thread-local** (`thread_local Recorder* t_recorder`, `recorder.mm:219`); `record_begin` (`:765`) / `record_end` (`:793`) capture the launches of one evaluation on that thread. The trace records pipeline, every buffer binding (offset, slot, access), inline bytes, threadgroup memory, dispatch grid/group, indirect grid, barriers and marks.
- Pipeline **reflection** (`kernels.mm`) maps each PSO to kernel name, per-slot kind (buffer / threadgroup memory), and read/write access. Kernels compiled before hooks or that cannot be reflected are refused (`KernelInfo.reflected`, `problem`). Unsupported calls (two encoders open, out-of-range slots, dispatch without pipeline, etc.) mark `Trace::unsupported`.
- The engine commits its own command buffers on its **own `MTLCommandQueue`**; MLX's queue and the engine's are not ordered against each other. `h_commit` (`recorder.mm:414`) tracks every non-engine command buffer per queue and by in-flight buffer id, and `wait_for_mlx` (`:815`) / `encode_wait_for_mlx` implement a GPU-ordered `MTLSharedEvent` handoff so a faster secondary queue cannot let an earlier MLX producer still be in flight. `Engine::init` (`executor.mm:461`) installs these hooks the first time a site asks for the engine; they stay for the process life (about 5 µs per command buffer; at 16.6 CBs/one-token step that is ~0.1 ms/token, measured).
- Buffers up to `kSnapshotBytes = 64 KiB` (`engine.h`) are snapshotted at first bind so small host-written constants can be restored; a buffer whose bytes change during the recording without any recorded write is flagged `changed` and refused as a constant.

**Building** (`mtplx/engine/builder.py`):

- `build_ir` (`builder.py:129`) assigns every traced buffer a role: input / output / pinned weight / constant / seed / temp (`ROLE_CODE`, `builder.py:22`), using declared inputs, pinned weights, output pointers, first-use order, and whether any recorded step writes it.
- A single declared input may be **written** (`clobbered=True`, `builder.py:250-260`); if two inputs share the buffer it refuses `clobbered_shared_buffer`. Outputs may alias inputs (`builder.py:341-350`) or another output, with offset checks (`output_view_offset`). MLX's recycled-constant behavior is handled (`reused_constant`, `:210-235`); an undeclared read-then-written buffer becomes a **seed**; a constant is copied up to `CONST_LIMIT = 16 MiB` (`builder.py:20`) with a per-launch extent proof (`_constant_read_size`, `:96`). Refusals carry stable codes (`cpu_primitive`, `unknown_kernel`, `kernel_*`, `unbound_argument`, `const_changed`, `undeclared_external`, `output_not_computed`, etc.).
- `ReplaySite` (`site.py:1893`) is the policy layer. For each geometry key (shapes + layout, and for block-drafter the cache capacity signature), it walks: warm calls served by MLX (`WARM_CALLS = 2`, `site.py:142`); a quiet-start period (96 tokens default, `:149`; 1 token for a family that has already served live, `:227`) in which no recording/check happens; then **record twice** ("MLX copies a state bank whole when something still holds it, so one recording can carry launches the steady path does not make"); compare the two recordings structurally, seal the program, and run a **first-use bit check** of the replay's outputs against MLX; from then on replay serves live, while MLX stays the reference/fallback. Shadow mode checks every round; any mismatch refuses that key and MLX serves it.
- Copy settling: `settle_copies=True` sites treat two recordings that differ only by MLX copy launches as one program, keeping the shorter (`without_copies_pair`, `site.py:1395`; `without_copies`, `:1412`). The builder rewrites aliases so MLX's incidental copies are not replayed. State-window checks (`begin` docstring, `site.py:2426`; `_begin_check`, `:2700`) allow verifying a program that writes only a few rows of a state bank, on private copies or in place; `inputs_grown` / `relax_tail` handle a short input buffer or a written input whose tail is not read; `alias_input` maps outputs back to donated inputs.
- Program limits/budgets: default 96 programs / 256 MiB per site (`site.py:150`, `:160`), LRU-evicted; block-drafter **verify/round** sites scale with host RAM (`serve_loop.py:1371-1386`): 192 programs / 512 MiB at ≥48 GiB, 144 / 384 MiB at ≥32 GiB, otherwise 96 / 256 MiB. The propose site keeps the default budget (`runtime.py:1011-1018`). `MTPLX_NATIVE_ENGINE_PROGRAMS` / `MTPLX_NATIVE_ENGINE_PROGRAM_MB` override.
- A site reports `calls`, `native`, `native_share`, `fallback`, `programs_built/refused/evicted`, `refusals`, launch/command-buffer counts, `launch/command_buffer/encode/gpu/cpu` per-run timings, `native_wall_ms_per_run`, etc. (`site.py:2132-2235`; `dispatch_counters`, `:2105`; `_count_native`, `:3215`).

**Sealing and running** (`native/engine/executor.h` / `executor.mm`):

- `Engine::seal` (`executor.mm:708`) resolves each role: inputs bind the caller's arrays; outputs get pooled buffers; pinned arrays bind where MLX holds them; constants and all inline `setBytes` payloads are packed into **one constants buffer** (so a launch binds buffer+offset instead of handing Metal bytes); working memory is shared in a pool sized by the largest program's temporary use; `Seed` buffers restart each run with recorded bytes. It validates roles and alias ranges.
- `Engine::run` (`executor.mm:2235`): legality check (`bind_run`), encode launches into one or more command buffers on the engine queue, commit, wait; `RunStats` (`executor.h:109`) reports launches, command buffers, encode/gpu/wall/cpu/wait times, prepare/outputs, binds/skipped, passes/barriers, grown inputs, malloc probes. `RunOptions` (`executor.h:255`) selects dispatch (`kConcurrent/kSerial/kHybrid`, `:241`), barriers (`kRecorded/kMinimal/kNamed/kNone/kPasses`, `:247`), `min_run`, `copy_inline`, `encode_early`, `split`, `fill`, profile hooks. `Engine::step_round` (`executor.mm:2376`) is the C++ single-crossing fast path decoding the int32 decision packet and commit pair from unified memory; `submit`/`collect` (`:2427`/`:2481`), `run_patient`, spin-lead, and `batch_mtp_step` exist for overlap and multi-program steps.
- Python wrapper: `Engine` (`runtime.py:547`) exposes `can_run`, `run`, `submit`, `collect`, `step_round`, `batch_mtp_step`, `run_patient`, `time_form`, `clone_layout`, `mark_tail`, `relax_input`, counters, profile. Defaults: `MTPLX_NATIVE_ENGINE_FAST_STEP` on (single C++ crossing + spin lead), `MTPLX_NATIVE_ENGINE_EARLY_COMMIT` on, engine `MTPLX_NATIVE_ENGINE_SPLIT` 256, `MTPLX_NATIVE_ENGINE_DISPATCH` hybrid, `MTPLX_NATIVE_ENGINE_BARRIERS` minimal; sites may override dispatch/split. Block-drafter sites resolve their own split: propose `split=0` (one command buffer, `block_draft/runtime.py:1014`), verify/round default `DEFAULT_ROUND_SPLIT = 128` (`block_draft/serve_loop.py:129`, `:1355`, `:1443-1454`).
- **Legality** (`Engine::can_run`, `executor.mm:1119`): shape/dtype/layout must match the recording; a clobbered input must have a single holder (or the caller settles/drains MLX); a short written input may be grown up to `kGrowLimit = 8 MiB`; MLX work must have drained (`settle`/`drain`) before a replay; output layouts are restored by the caller via `clone_layout` when needed. A refusal from the legality check leaves inputs untouched; an error after commit is `failed:...`; a timed-out replay is abandoned and the engine refuses runs until the GPU releases it.

### 1.3 Which sites/rounds it accelerates

Named `ReplaySite`s in the tree (36 `ReplaySite(` constructions, grouped by name):

| Site name | Where | What it covers |
|---|---|---|
| `block_draft.propose` | `block_draft/runtime.py:43`, `_build_site` `:993-1020` | Block drafter proposal (draft layers, fixed rings); `split=0`, `settle_copies=True`, default program budget |
| `block_draft.verify` | `block_draft/serve_loop.py:126`, `_verify_site` `:1331-1367` | Target verify over block drafts; `settle_copies=True`, split from `_resolve_round_split()` (default 128), state windows |
| `block_draft.round` | `block_draft/serve_loop.py:127`, `_round_site` `:1468-1555` | Fused draft+verify round site (eligible configs); stage classifier counts a `*.round` site in **both** draft and verify (`engine/sites.py:400-417`) |
| `qwen4.verify` | `engine/sites_qwen4.py:17` | Qwen4 family verify |
| `qwen4.commit` | `engine/commit_qwen4.py:42` | Rejected-window commit |
| `qwen4.round` | `qwen4_round_program.py:84`, site `:314` | Fused draft+verify round for Qwen4 MTP/block programs |
| `qwen4.draft` | `qwen4_draft_program.py:66`, site `:342` | Qwen4 draft program |
| `qwen35.verify`, `qwen35.dense.verify` | `engine/sites_qwen35.py:27,33` | Qwen 3.6/3.5 verify |
| `inkling.step` | `models/inkling/fast/engine_site.py:50` | Inkling 2 Mini decode step |
| `inkling.batch_verify`, `inkling.batch_tree_verify` | `models/inkling/fast/batch_kernels.py:79-80` | Inkling batch verify/tree verify |

**Block ocean run** (the lead's receipt; the ablation in `rust/tools/parity/results/lane-ablation-20261229.json` uses the live production 3.0 overlay; the repo Python source is 3.1.0):

- `py_turbo_block`: greedy (`temperature 0`), block width 8, 30 prompt tokens, `max_tokens 48`, 21 completion tokens, `drafted_tokens 77`, `accepted_drafts 11`, `verify_calls 11`, `verify_width_counts {"8": 11}`, `prefill_native_steps 1/1`, `draft_native_rounds 11/11`, `verify_native_rounds 8/11`. Receipt `native_program_launches = 11593` (lead-provided; not stored in the JSON).
- `py_turbo_ar`: target-only AR; **no draft or verify rounds and no native rounds** (`draft_native_rounds 0`, `verify_native_rounds 0`; `prefill_native_steps 0`). Replay has no AR site.
- `py_turbo_block_native_off` (`MTPLX_NATIVE_ENGINE=0`): same branch/content (21 tokens), same `drafted_tokens 77`, `accepted_drafts 11`, `verify_width_counts {"8": 11}`, `prefill_native_steps 1/1`, but `draft_native_rounds 0/11`, `verify_native_rounds 0/11`.
- `prefill_native_steps 1/1` is **not replay**: it tracks prefill custom-kernel coverage. `native_program_launches` counts the Metal launches of replayed programs; `custom_metal_dispatches` / `mlx_recorded_dispatches` split them (`server/openai.py:34126-34230`; `generation.py:12090-12102`, `:28011-28035`).
- With 19 native runs and 11,593 launches, the average is ~610 launches/run. Using recorded short-verify launch counts (731/753.22/765.76/770.55 per run; README `:2617-2618`, `:2502-2503`, `:2355-2356`, `:2185-2190`), 8 verify runs account for ~5,848–6,168 launches and the 11 propose runs for ~493–522 each (inferred, not separately reported).
- Why verify is 8/11 while propose is 11/11: the propose site was already live from warm-up requests; the verify geometry (new capacity/width key) went through the first-use lifecycle (warm/record/prove) and/or quiet-start, so 3 verify calls were served by MLX and 8 by the program. Python 3.1 `/health` elsewhere reports verify native share 90.8%, draft native share 87.4% (`README:2353-2356`), and a cold block request already replays 92–96% of its rounds (`docs/plans/2026-12-11-rust-dioxus-port.md:5017-5027`).
- **v3 is not on this verify**: the 3.0/3.1 production block-drafter verify is the replay of MLX launches; v3 kernel switches are inert on its launch count and GPU time (`README:2177-2199`). The native engine's `serves` list includes v3 backends because other routes use them.

### 1.4 What replay coalesces/skips — and what it does not

**Skipped or coalesced (host/encoding layer):**

- MLX graph construction, op dispatch, allocator calls and Python-level control flow for every replayed round; the recorded launch list is encoded directly.
- Per-launch inline bytes: packed once into one constants buffer at seal; a launch binds buffer+offset.
- Redundant pipeline/buffer binds: Rust's `RawEncoder` (`bridge.mm:264`) and Python's `Engine::encode` bind cache (`executor.mm:1329-1546`) skip a pipeline/buffer/inline binding already in place; `RunStats.binds_skipped` counts them.
- Barriers: default `minimal` recomputes barriers from buffer read/write dependencies, and `hybrid`/`serial` dispatch runs dependent launch chains in a serial pass (no barrier) while keeping concurrent elsewhere; `passes` uses pass boundaries. All forms compute the same bits.
- Command-buffer count: launches are grouped into a small number of command buffers (site split, default 128 for block verify/round, 256 engine default, 0/single for propose); production's verify profile shows ~731–771 launches in ~7.15 command buffers (`README:2185-2186`, `:2402-2408`).
- MLX's incidental copy launches: copy-settling sites (`settle_copies=True`) treat two recordings differing only by copies as one program and keep the shorter, rewriting aliases; state is donated into banks where the site proves ownership (`clobbered` inputs, `alias_input`).
- Short-context fixed-M4 verify: skips the QSA indexer selection (dense-only window), uses one-pass fused dense attention (`qsa_dense_verify`), and writes/pools raw keys only for later growth (`README:2186-2188`; `graphbank.py:1036-1043`).
- Launch cuts (`MTPLX_QWEN4_LAUNCH_CUTS`, default set) and other fused lanes reduce the launch list *before* recording; `cut_dispatches` are tracked per site. These are graph/kernel fusions, not a replay effect — the port has its own fused lanes.

**Not skipped or changed:**

- The **Metal launches themselves**: production's verify still executes ~731–771 launches per run (8K profile 811); replay does not fuse them. Python's native engine is not a kernel-fusion engine.
- The GPU work, arithmetic, kernels, grids, precision, and thus outputs. Replay reorders/encodes the same launches; dispatch/barrier variants are checked to give the same bits.
- Prefill, sampling/acceptance logic, drafter token yield, model graph, scheduler, memory-guard admission (except fixed-bank capacity bucketing tied to engine-on).
- The first calls of a new geometry: they stay on MLX and pay recording/check cost; quiet-start deliberately prevents recording inside a short answer. Python's measurement: first MTP3 request at a length is **0.44–1.04 ms/token slower** with the engine on; block-8 cold requests move ≤0.16 ms; AR has no site and engine-on is ~0.29 ms/token slower on average (hooks ~0.1 ms/token).

So "coalescing" means **host-side encoding coalescing**, not launch-count collapse. Replay's win in Python's own trace was a lower **GPU idle** fraction (block-8 round idle 3.2 → 1.3 ms, MTP3 4.4 → 2.8 ms; port-plan §7 traces), not less GPU busy time.

### 1.5 Fixed-capacity banks/buffers required

For a whole verify to be one recorded program across rounds, every dynamic shape/offset that would otherwise appear in the launch list has to be either a fixed-capacity buffer or a runtime input. Python does this primarily through the **fixed-M4 QSA bank**:

- `TensorOffsetQSACache` (`graphbank.py:1036-1043`) is the fixed-capacity Qwen4 QSA state for compiled target verification. It owns **five graph leaves**: attention keys, attention values, logical token offset, **raw indexer keys**, and **pooled indexer keys** (plus a `rope_delta` rotary origin). All buffers are granted once; the enabled path only performs fixed-shape slice updates (`fixed_capacity = True`, `step = 256`, `:1060-1061`).
- Capacity sizing (`_bank_capacity`, `graphbank.py:1147-1215`): rows are a multiple of the QSA ratio; on the rows-gather lane also a multiple of the K/V growth step (256), and further rounded to the rows-gather **capacity bucket 8192** (`_FIXED_M4_CAPACITY_BUCKET`, `:2718`; worst case 7,936 rows over the 256-row step; ~215 MiB/conversation at the Flash-Next 28,416 B/row geometry). On the dense lane, capacity is rounded **only inside an attention class** to the dense **bucket 1024** (`_FIXED_M4_DENSE_BUCKET`, `:2760`; at most 1,020 rows over exact; ~27.6 MiB/conversation). Dense rounding is gated on: native engine on, GPU default device, `head_dim == 256`; `MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET=0` restores exact sizing; with the engine off, `_fixed_m4_dense_bucket` returns 0 (so engine-off also changes bank capacity, though not bits within a class). Dense attention's key-length thresholds (`_DENSE_CLASS_FROM`/`_UP_TO`, `:2788-2795`) are why dense cannot simply round arbitrarily; rows-gather is bit-identical under padding.
- `FixedM4CapacityPlan` (`graphbank.py:2875`, `for_request` `:2910-2922`): reserve = `min(max_tokens + width, max(1024, width))` (initial growth reserve 1024, `:2708-2713`); `rows(offset, ratio, kv_step)` computes the bank rows (prompt + reserve, then ratio/step + bucket). For the ocean run, 30 prompt + `max_tokens 48` + default width 4 gives ~82 needed rows → dense bucket **1024 rows** (derived from the admission code; the ablation JSON does not record bank capacity). Long contexts use the rows-gather 8192 bucket once the rows-gather floor is crossed.
- Fixed-M4 **admission** (`generation.py:504-585`, `:791-840`; install in `qwen4_fixed_verify.py:60`, `:738`, `:807`; server stamps it for the fixed-M4 geometry at `server/openai.py:1383-1410`): requires compiled fixed-M4 verify installed, `verify_strategy == "batched"`, `compiled_mode` not `off`/`parity`, not a float32 GDN key-scale geometry, not retired, and the memory gate (`_qwen4_fixed_m4_lane_fits`, `:1532-1650`) must fit the request under a 97% pressure line; adoption/resize/copy of the conversation's held buffers is priced; vision requests have position/rope-delta refusal rules. The fixed-M4 lane is on by default for the served Qwen4 fixed-M4 geometry via the server stamp (explicit operator `MTPLX_QWEN4_FIXED_M4_VERIFY=0` wins).
- Other state that must be fixed-shape or handled as windows: the block drafter's fixed circular rings (`StaticContextRing` / draft rings), GDN conv/state and PLE conv/history capture arrays, the drafter's taps, RoPE tables, and the MTP/capture state. `ReplaySite` `StateWindow`s name KV/QSA banks; first-use checks either run on private copies or in place on banks that keep their own output (`site.py:2426` docstring), with `extra_refs` ownership accounting; `grow` handles a written input arriving in a shorter buffer (`kGrowLimit` 8 MiB); `relax_tail` lowers the required length after a run proves it never touches the allocator's slack.
- Memory budget context (`site.py:150-160`): default site 96 programs/256 MiB; block drafter 192/512 MiB at ≥48 GiB. A program's constants are small (~0.5 MB for the Flash-Next verify step); host recording ~2.18 MB for 1,241 launches; the executor's temp pool is shared and can be 8–78 MiB for that step.

**Mapping to Rust:** current Rust `FIXED_DENSE_KEYS = 256` (`crates/mtplx-qwen4/src/lib.rs:65`) and a fixed dense whole-verify site cover a much narrower case; the production-equivalent bank would need dense bucket 1024 (and rows-gather 8192 for long contexts), fixed QSA leaves (keys, values, raw keys, pooled keys, offset/position/rope delta), fixed draft ring/GDN/PLE capture handling, and either clobbered/donated input support or a copy strategy.

### 1.6 What it does not change: numerics, outputs, receipts

- **Numerics:** the recorded program contains the same kernels and grids over the same inputs; first-use and shadow checks compare integer views of every output (NaN payloads and signed zeros count) against MLX (`site.py` `_bits`, `compare_outputs`, `_begin_check`). Any mismatch refuses the key and MLX serves it. The engine's dispatch/barrier variants are asserted to give the same bits.
- **Outputs:** the 2026-12-12/13 Python A/B found one-token and block-8 text identical with engine on/off in every pair; MTP3 text differed in 4 of 7 requests in each round but was not repeatable with either setting (default-wired/replicate changed too), so it is not attributable to replay (`docs/plans/2026-12-11-rust-dioxus-port.md:5020-5032`). The block ocean lane ablation is stronger: `MTPLX_NATIVE_ENGINE=0` gave the same 21-token "rhythms…" answer, same 77 drafts/11 accepted, same `{8: 11}` verify widths, with native rounds 0/11. The AR arm has no native rounds at all.
- **Receipts:** replay adds native accounting (`native_program_launches`, `native_command_buffers`, `custom_metal_dispatches`, `mlx_recorded_dispatches`, per-site dispatch, `draft_native_rounds`, `verify_native_rounds`, `native_round_pct`, native wall/GPU/encode timings, fallback/decline counters); it does not change tokens/usage/finish/acceptance. `prefill_native_steps` counts prefill custom-kernel coverage and is unchanged by engine-off.
- **Production implication:** Python 3.1's server treats the native module as the served path: without `_engine` it logs `Native Metal engine UNAVAILABLE ... serving via slower MLX fallback`, and its first engine-less samples were 7.9–9.3 ms/token at short and 6.6–8.6 at 8K (`README:2345-2360`). That is a performance dependency, not a correctness one; the MLX fallback preserves output.

---

## 2. Current Rust `mtplx-replay` capabilities

### 2.1 Crate map

| File | Lines | What it does |
|---|---:|---|
| `crates/mtplx-replay/src/lib.rs` | 36 | Public API: `builder`, `compare`, `program`, `recording`, `Recorder`, `Pins`, `Recorded`, `ReplayError`, `Sealed`, `Site`, `Report`, `Refusal` |
| `recording.rs` | 91 | Trace as data: `Launch`, `Binding`, `Dispatch` (Groups/Threads/Indirect), `Fault` (UnknownKernel/Kernel/Unbound), `SeenBuffer`, `Recording`, `ArrayPlace` — the same shape as Python's trace |
| `record.rs` | 403 | `Recorder::install`, `Recorder::record(name, inputs, pins, call)`; `Pins`; `Sealed`; trace read; fault mapping; per-input `Array::contiguous`/eval; held buffers |
| `builder.rs` | 480 | Rust port of `builder.py`'s role rules; **stricter** than Python: "a program never writes into an input, and a buffer too large for the recorder to copy has to be declared or pinned" (`:1-5`); roles Input/Output{start}/Pinned/Const/Work{start}; refuses `input_written` (`:231`), `pinned_written`, `const_changed`, `undeclared_external`, `undeclared_state`, `output_not_computed`, `output_view_offset`, malformed programs |
| `program.rs` | 45 | `Role`, `Buffer`, `Declared`, `Program` |
| `compare.rs` | 270 | Structural difference between two recordings, following data sources rather than addresses; used by `Site` to detect baked-in values |
| `sealed.rs` | 405 | Seals `Program` into either an **MLX-primitive replay** (default) or the **native executor** (`MTPLX_RS_NATIVE_REPLAY`); `apply`; `runs`; `work_bytes`; profile printing |
| `site.rs` | 211 | `Site<K>` lifecycle: first call records; second call records again, compares structure and bits; then replay; refusal -> `None` (caller builds on MLX); `Report { proven, recorded, refused, runs }` |
| `ffi.rs` | 184 | Rust mirrors of the C bridge structs and functions |
| `native/bridge.h` | 175 | C surface: recorder, describe, seal/apply for MLX replay, seal/apply/profile for native executor |
| `native/bridge.mm` | 729 | Compiles the recorder; `replay_record_*`; `Program`/`RawEncoder`/`Replay` primitive that re-encodes the recorded launches inside MLX's graph and returns arrays; `replay_apply` |
| `native/engine_executor.mm` | 412 | Maps `ReplaySpec` to `mtplx_engine::ProgramSpec`, pins weights per program with model-scoped retirement, calls `Engine::seal`/`Engine::run` with defaults hybrid/minimal/split 256; synchronous `replay_native_apply`; profile accessors |
| `build.rs` | 69 | Compiles production `native/engine` sources (`history_rows.cpp`, `kernels.mm`, `recorder.mm`, `executor.mm`, `limits.mm`, `ple_ssd.mm`, `v3_metal_registry.mm`, `v3_round_builder.mm`) plus both bridge files against workspace MLX headers |

Tests: `tests/replay.rs` records real MLX work and compares bit-for-bit; covers replay on recorded/new inputs, chaining replays inside one MLX graph, unpinned weight refusal, baked-position difference, non-row layout, row views, nested replay prohibition, failed-call cleanup, and `Site` serve/refuse behavior. `tests/builder.rs` tests builder rules on hand-written recordings (including `input_written` at `:123`). The parity log's replay-bit gate reports **870 kinds proven, 27,110 runs** (`README:1404-1409`, `:2780-2784`).

### 2.2 Implemented sites

Only two replay mechanisms are wired into the model/engine:

1. **Per-layer launch replay — `MTPLX_RS_LAUNCH_REPLAY`** (`crates/mtplx-qwen4/src/replay.rs:36`; off by default; requires the `mtplx-qwen4` model):
   - Sites per layer (`LayerReplay`, `:193`): a recurrent layer's `whole` forward; an attention layer's `enter` (read + cache input side) and `leave` (output side); a `pool` site for indexer key pooling.
   - Applied in `model.rs:462` (`LayerReplay::new`) and `layer_forward`/`attention_forward` (`model.rs:1462-`); `MTPLX_RS_REPLAY_SKIP` bitmask (`:42`) leaves selected sites on MLX for A/B.
   - Kinds (`Kind`, `:84`) key on rows, q8, mixing mode (plain/capture/int8), row-stable kernels, free-rows. Only bf16, fused reads/steps/experts lanes, rows 1..`MAX_ROWS`.
   - Not a whole verify: the cache writes/selection/attention between `enter` and `leave` stay on MLX; README: "the port's replay is 30 recurrent whole sites plus 10 attention enter/leave pairs" and "a whole-verify site needs the QSA selection and dense mask launches to be static; the port's cache grows every round" (`:2899-2907`).
   - Measured slower (see §3).
2. **Fixed-capacity whole verify — `MTPLX_RS_WHOLE_VERIFY`** (`crates/mtplx-qwen4/src/model/whole.rs:22`; off by default):
   - `WholeVerify` wraps one `Site<Kind>` named `"whole verify"` (`:78`), used only from `Model::forward_tapped` on the block-drafter path (`model.rs:1244`); `Kind` = rows, q8, free_rows, capture, tap hash, layout hash (`whole.rs:41-49`).
   - Admission in `whole.forward` (`whole.rs:90-140`): cache must be `fixed_dense`; one `ids` row of 1..16 rows; `logits_keep == Some(rows)`; position array set; `cache.capturing()`, no vision, `!RowStable::active()`, `FreeRows::active()`, non-empty taps; rope table covers `start + rows`; every attention layer must have `kv.skip_qsa`, no int8 KV, no int8 lane, `keys.shape[2] >= start + rows`; every GDN/PLE layer must be capturing with conv/state or conv/history; PLE histories must agree; n-gram table gather. Inputs are token ids, position, optional gathered embedding, then each layer's conv/state/KV keys/values; outputs are logits, taps, PLE conv/window, GDN parts, KV keys/values; the cache and GDN/PLE state are restored after the run (`whole.rs:260-456`).
   - `MTPLX_RS_FIXED_DENSE` (`whole.rs:24`, `:37`) admits the **fixed dense verify without the whole-verify site**; `fixed_requested = WHOLE_VERIFY || FIXED_DENSE`. `fixed_dense_supported` (`model.rs:1055`) additionally requires `MTPLX_RS_QSA_DENSE_VERIFY` (`qsa_dense::enabled`, class-C, off by default; `qsa_dense.rs:1-10`, `:51-57`) and the production bf16 geometry `heads=16, kv_heads=2, head_dim=256`; the caller then calls `prepare_fixed_dense(cache, 256)` (`lane.rs:1156`).
   - **Only sampled block requests are admitted**: `lane.rs:1141-1157` requires `sampler.is_some()`, `!cache.fixed_dense()`, `fixed_dense_supported()`, and `cache.offset() + budget + 4 <= FIXED_DENSE_KEYS (256)`. The comment says "The greedy path keeps row-stable verification and never takes it." So the Rust whole-verify/fixed-dense lane does **not** cover the production greedy block-ocean request, whereas Python's `block_draft.verify` did (8/11 native on temperature 0).
   - `MTPLX_RS_WHOLE_VERIFY` and `MTPLX_RS_LAUNCH_REPLAY` cannot both be on: `Model::load_with` returns `Unsupported` (`model.rs:419-423`).
   - No `block_draft.propose`/`block_draft.verify`/`block_draft.round`, `qwen4.verify`/`qwen4.draft`/`qwen4.round`/`qwen4.commit`, `qwen35.*`, or `inkling.*` replay sites exist in Rust. The block drafter's verify path (`block_forward`/`block_verify`) is eager; only the narrow fixed-dense sampled case reaches `whole`.

### 2.3 Recording vs execution paths and switches (actual names)

| Switch | Where read | Default | Effect |
|---|---|---|---|
| `MTPLX_RS_LAUNCH_REPLAY` | `qwen4/replay.rs:36` | off | Per-layer replay sites (recurrent whole, attention enter/leave, pool); requires model loaded with it on |
| `MTPLX_RS_REPLAY_SKIP` | `qwen4/replay.rs:42` | 0 | Bitmask (0/1/2) to leave sites on MLX for A/B |
| `MTPLX_RS_WHOLE_VERIFY` | `qwen4/model/whole.rs:22` | off | Fixed dense whole-verify site; also enables fixed dense admission |
| `MTPLX_RS_FIXED_DENSE` | `whole.rs:24`; `examples/verify_arms.rs:127` | off | Fixed 256-key dense verify **without** the whole-verify site |
| `MTPLX_RS_NATIVE_REPLAY` | `replay/src/sealed.rs:32` | off | Seal recorded programs into the native executor instead of MLX-primitive replay; on refusal falls back silently (trace only) |
| `MTPLX_RS_NATIVE_REPLAY_TRACE` | `sealed.rs:45` | off | Print seal/refusal trace |
| `MTPLX_RS_REPLAY_DISPATCH` | `engine_executor.mm:282-297` | `hybrid` | concurrent / serial / hybrid |
| `MTPLX_RS_REPLAY_BARRIERS` | same | `minimal` | recorded / minimal / named / none / passes |
| `MTPLX_RS_REPLAY_SPLIT` | same | 256 | launches per command buffer (0 = one) |
| `MTPLX_RS_REPLAY_MIN_RUN` | same | 4 | hybrid serial-run minimum |
| `MTPLX_RS_REPLAY_ENCODE_EARLY` | same | off | encode before waiting for MLX |
| `MTPLX_RS_REPLAY_COPY_INLINE` | same | off | send inline constants as bytes as MLX does |
| `MTPLX_RS_REPLAY_PROFILE` | same; `sealed.rs:57` | off | per-launch GPU profile printed |
| `MTPLX_RS_WHOLE_VERIFY_TRACE` | `whole.rs:26` | off | print whole-verify report |
| `MTPLX_RS_QSA_DENSE_VERIFY` | `qwen4/qsa_dense.rs:56` | off (class-C) | Prerequisite for fixed dense; `--profile turbo` sets it (`production_flags.rs:462-479`) |
| `MTPLX_RS_PRODUCTION_VERIFY` | engine/mtp/turbo | off; turbo sets | Production-faithful verify scope; includes free-row greedy quantized guard; does not enable whole/fixed switches |
| `MTPLX_RS_QSA_ROWS_ATTEND` | qwen4 | off; turbo sets | Rows-gather attention, separate from replay |

There is **no** `MTPLX_RS_FIXED_DENSE_KEYS` environment switch; fixed capacity is the compile-time `FIXED_DENSE_KEYS: i32 = 256` (`crates/mtplx-qwen4/src/lib.rs:65`). The brief's names map as: `MTPLX_RS_NATIVE_REPLAY` (real), `MTPLX_RS_FIXED_DENSE` (real), `MTPLX_RS_WHOLE_VERIFY` (real); the per-layer switch is `MTPLX_RS_LAUNCH_REPLAY`, not `MTPLX_RS_NATIVE_REPLAY`.

**Native bridge behavior:** `engine_executor.mm` compiles the production executor sources. `replay_native_seal` maps `ReplaySpec` to `ProgramSpec`, pins weights per program with a synthetic `rust-replay-N` model id and `Engine::pin_for_model`, and seals; `replay_native_apply` calls `Engine::run` with `default_options()` (hybrid/minimal/split 256) and returns new MLX arrays. `Sealed::apply` first calls `eval(inputs.iter().copied())` on the native path (`sealed.rs:339-342`) because the production executor refuses unscheduled arrays; the stream argument is ignored; there is no `submit`/`collect`, `step_round`, `batch_mtp_step`, spin-lead or launch-ahead integration in the Rust bridge (`MTPLX_RS_REPLAY_ENCODE_EARLY` exists only as a `RunOptions` flag inside the synchronous `run`). The MLX-primitive backend (`bridge.mm` `Replay` primitive, `:326-500`) is different: it encodes the recorded launches as one MLX primitive so MLX schedules/orders it and keeps arrays alive; that is the backend that can chain inside an MLX graph and overlaps with launch-ahead.

### 2.4 Host apply cost and whole-verify measurements

On the real pack, history 60, four rows, after first-use compile (`README:3053-3068`):

| Path | Host build | Total |
|---|---:|---:|
| Normal dense verify | 6.8–8.3 ms | 13.1–13.8 ms |
| Fixed dense verify, no replay | 5.9–6.5 ms | 12.9–13.1 ms |
| Fixed dense verify, whole replay (MLX-primitive backend) | 1.6–1.7 ms | 14.7–14.8 ms |
| Fixed whole replay through native executor bridge (`MTPLX_RS_NATIVE_REPLAY`) | — | 13.6–13.8 ms |
| Normal lanes, paired native-bridge example | — | 13.1–13.4 ms |

- Replay report: `proven: 1, recorded: 0, refused: [], runs: 6`; every round's logits bit-equal to the normal path. Served control (4 rounds, same production-lane environment, only whole switch): short lanes 7.057 vs whole 7.303 ms/token (−3.4%); 8K admission inactive, 7.089 vs 7.107, identical outputs.
- Native bridge: "sealed a recorded whole verify and ran it bit-identically"; total 13.6–13.8 vs 14.7–14.8 for MLX-primitive replay and 13.1–13.4 for normal lanes. Best form was `concurrent/recorded` with split 64–512; production default `hybrid/minimal` was ~1 ms slower (`README:3294-3314`). It remains off by default because "its synchronous input evaluation and execution do not beat MLX's own graph on this program."
- Fixed dense without replay: 12.9–13.1 vs 13.1–13.8 normal (about 0.2–0.3 ms); the served A/B for `MTPLX_RS_FIXED_DENSE` could not be run in that window because load stayed above 30 (`README:3152-3160`).

Interpretation: the normal path's 6.2–6.8 ms host build is largely hidden behind GPU work by launch-ahead; the replayed path's ~1.6 ms host apply is serial before the same ~13.2 ms of GPU work, so removing host build cannot help and adds apply time. The GPU floor is the binding constraint.

### 2.5 What is missing versus Python

| Area | Python | Rust today | Required for a Python-equivalent block-drafter replay? |
|---|---|---|---|
| Recorder / trace / reflection | `recorder.mm`, `kernels.mm` | Present; same sources | No |
| Builder / roles | inputs, outputs, pinned, const (16 MiB + extent proof), seed, temps; **clobbered inputs**; output aliasing; copy settling | inputs, outputs (start), pinned, const (64 KiB snapshot), work (start); **refuses writes to inputs**; no `Seed` outputs role; no copy settling | **Yes**: state banks are written in place; without donation/clobber support the verify program will be refused or must copy whole banks |
| State-window checks | `_begin_check` windows, in-place/private copy, `extra_refs`, `protect_banks`, `root_nonbanks`, grown/relaxed inputs | `Site` bit-check is whole-output only; bridge grows short inputs in `Engine::run` but `Site` has no windows/ownership logic | **Yes** |
| Site lifecycle | warm calls, quiet start, record twice, structural + bit check, shadow, per-key refusals, LRU cache/budget, health/report | Simple record-twice/prove/live per `Kind`; no warm/quiet policy, no cache/eviction, no per-key health; `Report` only proven/recorded/refused/runs | **Yes** for parity and production behavior |
| Block-drafter sites | `block_draft.propose`, `block_draft.verify`, `block_draft.round` | None; only per-layer and narrow fixed-dense whole verify | **Yes** (both verify and propose) |
| Greedy block verify | Fixed-M4 replay serves greedy (ocean is `temperature 0`); `block_draft.verify` 8/11 | Whole/fixed admission requires `sampler.is_some()`; greedy never takes it | **Yes** (remove sampled-only gate; handle row-stable/production-verify scope) |
| Fixed bank capacity | 1024-row dense bucket, 8192-row rows-gather bucket, exact otherwise; five QSA leaves; admission/memory gate | `FIXED_DENSE_KEYS = 256`; fixed dense/whole; no rows-gather bucket; `MTPLX_RS_QSA_DENSE_VERIFY` prerequisite | **Yes** |
| Fixed-bank write semantics | Fixed-shape slice updates/donation; state kept in place | `put_along_axis` returns new K/V arrays each round (`attention.rs:98-137`); no clobbered input in builder | **Yes**, or whole-bank copies will likely erase the fixed-path gain |
| Whole-verify overlap | own queue, commit hook ordering, submit/collect, encode-early, spin lead, early commit, step_round, batch_mtp | bridge calls synchronous `Engine::run`; inputs evaluated first; no submit/collect/step_round | **Yes** — this is the measured reason whole replay loses |
| Per-layer sites | Present as part of larger site set | Per-layer launch replay exists; measured slower; not whole verify | Not sufficient; likely retire rather than extend |
| propose site | `block_draft.propose` split=0, fixed rings, program budget | None | Yes, after verify if it wins |
| Other families | `qwen4.verify/draft/round/commit`, `qwen35.*`, `inkling.*` | None | Out of scope for block ocean; needed only if matching Python's full `serves`/native coverage |
| Auxiliary native ops | `write_history_rows`, `write_history_rows_many`, `commit_kv_pair`, `launch_atomic`, `read_packet_fast`, `read_u32_pair`, `write_scalar_inplace`, `overwrite_descriptor`, `is_donatable` (`runtime.py:42-63`) | None exposed in bridge | Needed if sites rely on them (history rows/PLE, atomic commits, fast packet reads) |
| v3 round builder | `v3_round_builder.mm` + ABI, separate from replay | Compiled by `build.rs`, but no Rust bridge/API; v3 kernels are not on block-drafter verify anyway | No for block-drafter verify; separate project for v3 routes |
| Health/receipts | native rounds, launches, CBs, site timings, fallback/refusals | No server health wiring for replay; only local `Report` | Yes if switch requires production-like `/health`/receipt fields; can be added independently of replay |

---

## 3. Evidence: why earlier Rust replay experiments were slower or neutral

### 3.1 Early design findings (2026-12-25)

`rust/tools/parity/results/replay-probe-20261225/summary.md` records that MLX's compiled replay path cannot trace `mx.fast.metal_kernel` (the port's expert tiles, rotations, `gather_qmm` are all custom Metal kernels): bits survive compilation exactly, but the hot custom launches cannot be in a compiled MLX trace. The remaining compiled-replay prize was a few tenths of a millisecond; that is why the port later used a direct launch recorder (`mtplx-replay`), not `mx.compile`. The current recorder can include custom kernels; the issue is execution overhead/overlap, not traceability.

### 3.2 Python's own engine-on/off measurement (the real prize)

From `docs/plans/2026-12-11-rust-dioxus-port.md:4883-4935`, `:4966-5035` (MP-M5, 2026-12-12/13; mean of two rounds in opposite orders; raw results `scripts/bench/replay/results/MP-M5-replay-item13.json`; production overlay, Quality pack):

- **MTP3, later/steady requests:** engine-on saves **0.69–1.21 ms/token** (9–16%); e.g. 1.5K later 6.15 vs 7.36 (−1.21), 8K later 6.62 vs 7.31 (−0.69), 22.5K later 6.84 vs 7.63 (−0.79).
- **MTP3, first request at each length (records):** engine-on is **0.44–1.04 ms/token slower**; e.g. 8K first 8.69 vs 7.65 (+1.04), 1.5K first 8.18 vs 7.50 (+0.68).
- **Block-8:** warm/later savings **0.40–0.52 ms/token** (6–9%) at every length; short prompt 0.57 ms (6%); a cold request moves by ≤0.16 ms. Examples: short 8.41 vs 8.98 (0.57); 1.5K warm 5.40 vs 5.92 (0.52); 8K warm 6.22 vs 6.66 (0.44); 8K steady 5.84 vs 6.33 (0.49).
- **One-token/AR:** no replay site; engine-on is **0.10–0.70 ms/token slower** (mean 0.29); hooks cost ~0.1 ms/token (~5 µs/CB × 16.6 CBs) plus first-use engine init. This is why AR should never enable the recorder.
- Program coverage: first MTP3 request at a length replays 78–85% of rounds; later 99–100%. Cold block requests replay 92–96%; later 100%.
- Output text: one-token and block-8 identical on/off in every pair; MTP3 non-repeatable with either setting and not attributed to replay.
- **Trace decomposition** (`port-plan` §7): replay's saving was GPU idle reduction (block-8 round idle 3.2 → 1.3 ms; MTP3 4.4 → 2.8 ms), while GPU busy stayed ~22 ms (at that time). Python's replay raises command buffers (block-8 round 29.8 → 43.9) because it splits encode, but reduces idle.

This is the upper-bound evidence for what a replay layer can buy: ~6–9% on warm block-8, ~9–16% on MTP3, **0 on AR**, negative on first requests. Current production 3.1 `/health` still reports high native share (verify 90.8%, draft 87.4%; `block_draft.verify` 765.76 launches/run, GPU p50 13.72 ms) and the 3.1 server logs a slower MLX fallback without the module (`README:2345-2360`).

### 3.3 Rust per-layer replay (2026-12-27/28)

- `MTPLX_RS_LAUNCH_REPLAY=1` enabled; 60 kinds proven, 150 recorded once, 0 refused, 3,240 program runs after one 128-token run (`README:2884-2887`).
- Short prompt A/B: replay-on **167.7 tok/s vs replay-off 182.1 tok/s** (medians over six requests, load 2–3); lane remains off by default (`README:750-755`).
- First 8K block round recorded in **21.47 ms** vs **14.62 ms** replay-off; later rounds 14.35–16.56 ms; no steady-state win (`README:812-813`).
- Replay on/off served A/B (`README:2769-2779`): short verify/call **13.758 → 14.022 ms**; 8K **14.926 → 15.940 ms**; short decode 5.896 → 6.006 ms/token; 8K 5.944 → 6.245. "The per-layer replay still adds about 1 ms of verify time at 8K."
- Subset A/B (`README:2888-2906`): short/8K verify/call: no replay 14.805/16.267; replay all 16.611/16.526; GDN only 16.215/16.465; attention only 14.843/16.521; all except pool 16.643/16.432. **No subset wins.** Per-layer site apply costs more than the build it saves; production replays one whole program, not 30+10 sites.

### 3.4 Rust whole-verify / fixed-dense (2026-12-28)

- Negative result table in §2.4: host build 7 ms → 1.6 ms, but total **rose** 13.1–13.8 → 14.7–14.8 ms; fixed path without replay 12.9–13.1 ms (saves 0.2–0.3 ms, partly by skipping indexer cache writes); logits bit-equal; `proven:1, recorded:0, refused:[], runs:6` (`README:3036-3074`).
- Served control: short 7.057 vs 7.303 ms/token (−3.4%); 8K admission inactive 7.089 vs 7.107; identical outputs; whole mode stays opt-in and is not a speed win (`README:3076-3082`).
- Native executor bridge: bit-identical, total 13.6–13.8 ms vs 14.7–14.8 MLX replay vs 13.1–13.4 normal; best form concurrent/recorded split 64–512; production default hybrid/minimal ~1 ms slower; off by default because synchronous input eval/execution do not beat MLX's graph (`README:3294-3314`).
- Fixed dense alone: 12.9–13.1 vs 13.1–13.8 normal; served A/B not run due load >30 (`README:3152-3160`).
- Why it loses: normal host build is overlapped with GPU work by launch-ahead (the project measured launch-ahead 1 as best; 0 is far worse, 6/12 worse: `README:2860-2880`). Replay's ~1.6 ms apply is serial before the same ~13.2 ms GPU work. README conclusions: "replay is off: it cuts graph-build time but not the GPU floor" (`:2384-2389`); "The host-build/whole-replay direction is closed by this measurement" (`:3101`); "The next targets are the draft token yield (round count) and the per-dispatch kernel/host work, not launch-count fusion" (`:2387-2389`).

### 3.5 Current engine-stage gap (why replay is not the missing lever)

- Pinned-width-4 like-for-like (`README:2485-2525`): Rust vs Python 3.1: short verify 13.801 vs 12.565 ms; 8K 15.153 vs 12.792; short draft 1.296 vs 1.207; 8K 1.396 vs 1.213; server predicted decode 5.816/5.999 vs 5.222/5.308; client decode 5.863/6.046 vs 5.570/5.674 (Python faster 5.3%/6.6%).
- Default adaptive earlier (`README:2395-2410`): verify_arms all-lanes 14.173 vs Python 14.074 engine wall / 13.714 GPU; server verify 16.013 vs 14.584; draft 1.468 vs 1.347; launched/run 551 vs 765.98; server predicted 6.125 vs 5.516; client 6.172 vs 5.950 at 8K; client overhead 0.047 vs 0.434 (Rust wins transport).
- Post-fusion gap table (`README:2811-2835`): verify/call short 15.009 vs 13.685, 8K 16.741 vs 14.634; client 6.533 vs 6.337 short, 6.602 vs 6.185 8K; port loses decode/verify/8K draft/prefill/TTFT, wins client overhead and short TTFT.
- Python's native profile for width-4 short verify is **12.152 ms GPU in 731 launches**; 8K is 13.924 ms in 811 launches. Its largest kernels are MoE 5.137 ms, hyper 2.471 ms at 8K; the port's matching remainder is ~8.1–9.5 ms; the port's GPU verify is close to Python's default engine wall (0.7–3.3%) at some points but behind at pinned width 4; the gap is **GPU work/kernels and width policy**, not host build alone (`README:2609-2632`, `:2848-2910`).
- **v3 is not the block-drafter verify** and should not be ported for it (`README:2177-2199`); `MTPLX_QSA_ROWS_ATTEND` / gather and other lanes are separate experiments, many negative.
- **Final ocean validation (2026-12-29)**: with `MTPLX_RS_PRODUCTION_VERIFY=1`, `MTPLX_FUSED_HC_V3=1`, `MTPLX_RS_BLOCK_PREFILL_ALL` unset, the cold 30-token ocean request returned Python's exact 21-token answer and 77 drafts/11 verify calls; still divergent: autumn, long repeat, AR continuation (`README:4392-4412`). The native replay executor and compiled GDN remain unported; v3 routes are not on block-drafter verify; AR lane-by-lane parity and long-context prefill selection remain open (`README:4411-4414`).
- **Bottom line from the log:** the port's recorded replay is off; replay cuts graph-build time but not the GPU floor; its short A/B was slower; the host-build/whole-replay direction is closed by measurement; the next targets are draft token yield and per-dispatch kernel/host work (`README:2384-2389`, `:3101`, `:4411-4414`).

---

## 4. Is replay required for the production switch? What is left on the table?

### 4.1 Correctness / production-switch requirement: **No**

- `MTPLX_NATIVE_ENGINE=0` leaves the block ocean **answer identical** (same 21 tokens, same branch), with `draft_native_rounds` and `verify_native_rounds` going to **0/11**, and it also leaves draft count (77), accepted drafts (11), verify width counts (`{8: 11}`) and prefill native-step coverage (1/1) unchanged (`lane-ablation-20261229.json`, `arms.py_turbo_block` vs `py_turbo_block_native_off`; README:4300-4346). AR has no native rounds at all.
- Python's own shadow/bit checks and MLX fallback exist precisely because replay is an optimization, not part of the numerical contract. The engine's outputs are integer-view compared with MLX on first use and shadow rounds; mismatches refuse the program.
- The production switch's parity gates (six-mode parity 10/10, six law tests, 8K ledger, replay-bit test, served A/B quality) pass without replay; the ocean output was matched with replay absent (`README:4392-4404`).
- **Exception — observability:** if "production switch" includes matching production `/health`/receipt fields (`native_program_launches`, `native_command_buffers`, `draft_native_rounds`, `verify_native_rounds`, `native_site_dispatches`, `native_engine` status), Rust currently has no server wiring for these (`server/openai.py:34126-34270`, `generation.py:12090-12102`, `:28011-28035`). That is a telemetry/schema gap that can be filled independently; it does not require executing replays. A Rust server could report zeros or its own counters, or port accounting once a replay exists.

### 4.2 Performance left on the table if Rust omits replay

**Python's measured prize (upper bound from its own implementation):**

| Workload | Replay benefit | Notes |
|---|---:|---|
| Block-8, warm/later | **0.40–0.52 ms/token (6–9%)**; short prompt 0.57 ms | Cold request ≤0.16 ms; first request records/checks |
| MTP3, later | **0.69–1.21 ms/token (9–16%)** | First MTP3 request at each length is 0.44–1.04 ms/token **slower** |
| One-token / AR | **none**; engine-on ~0.29 ms/token slower average | No site; hooks ~0.1 ms/token + init |
| Block ocean native coverage | 8/11 verify, 11/11 propose; 11,593 launches | 19 native rounds; 3 verify calls on MLX (first-use lifecycle/quiet) |

If one naively transfers Python's block-8 6–9% to Rust's ~5.8–6.0 ms/token, replay could be worth ~0.35–0.55 ms/token — comparable to Rust's current short/8K decode gap. **But that is a ceiling from Python's execution model, not what the Rust implementation currently achieves.**

**Rust's measured result with replay is negative/neutral:**

- Per-layer replay: 167.7 vs 182.1 tok/s; +0.2–1.0 ms verify; no subset wins (§3.3).
- Whole verify: host build falls 7 → 1.6 ms but total rises 13.1–13.8 → 14.7–14.8 ms (MLX replay) or 13.6–13.8 ms (native bridge), i.e. **+0.5 to +1.5 ms/round** vs normal lanes; served short −3.4%; 8K inactive (§3.4).
- Fixed dense **without** replay is the only isolated positive: **12.9–13.1 vs 13.1–13.8 ms**, ~**0.2–0.3 ms/round**; served A/B not yet run.
- Therefore the performance currently left on the table by omitting replay in Rust is approximately **0.2–0.3 ms/round at best** (the fixed-dense bank without replay), not Python's 0.4–0.57 ms/token. The host build is 6.2–6.8 ms, but it is overlapped by launch-ahead; removing an overlapped build cannot help, and adding serial apply hurts. The theoretical prize becomes real only if the build is exposed or the replay is encoded asynchronously.

### 4.3 Do Rust's per-round timings already beat Python without replay?

**No on the engine stages; yes on transport/client overhead and some short columns.**

| Measurement | Rust | Python 3.1 | Winner |
|---|---:|---:|---|
| Pinned width 4, short verify/call | 13.801 ms | 12.565 ms whole (12.207 engine wall) | Python |
| Pinned width 4, 8K verify/call | 15.153 ms | 12.792 ms whole (12.554 wall) | Python |
| Pinned width 4, short draft/round | 1.296 ms | 1.207 ms | Python |
| Pinned width 4, 8K draft/round | 1.396 ms | 1.213 ms | Python |
| Pinned width 4, short client decode | 5.863 ms/token | 5.570 ms/token | Python (5.3%) |
| Pinned width 4, 8K client decode | 6.046 ms/token | 5.674 ms/token | Python (6.6%) |
| Default adaptive, verify_arms 8K | 14.173 ms | 14.074 ms engine wall / 13.714 GPU | Python slightly / GPU behind 3.3% |
| Default adaptive, server verify/call | 16.013 ms | 14.584 ms | Python |
| Default adaptive, server draft/round | 1.468 ms | 1.347 ms | Python (8.2%) |
| Default adaptive, server predicted decode 8K | 6.125 ms/token | 5.516 ms/token | Python (9.9%) |
| Default adaptive, client decode 8K | 6.172 ms/token | 5.950 ms/token | Python (3.7%) |
| Default adaptive, client decode short | 6.251 ms/token | 6.506 ms/token | **Rust (3.9%)** |
| Client overhead | +0.047–0.052 ms/token | +0.358–0.444 ms/token | **Rust** |
| Launches per verify | 551 | 765.98 | **Rust** (fewer) |
| Short TTFT | 78.4 ms | 119.9 ms | **Rust** |
| Fresh ocean ablation final config | exact 21-token answer, 77 drafts, 11 verify calls | exact 21-token answer | parity reached |

Rust is not "already faster per round"; it is faster at transport and some short-prompt client columns, and roughly close on `verify_arms` default adaptive engine wall. The remaining gap is GPU/kernel work (MoE, attention, width-8), draft token yield, and per-dispatch host work — exactly what the README says next (`README:2384-2389`, `:3101`, `:4411-4414`). Replay alone cannot close it: it does not reduce the GPU floor, and the port's whole-verify replay is slower, while Python's replay benefit is partly what Rust's launch-ahead already achieves (hiding host build).

The ocean ablation's single-request timings are not a clean speed comparison: `py_turbo_block` predicted 1190.3 ms vs `py_turbo_block_native_off` 275.2 ms in the serialized ablation (cold/order/module-load confound), while `broader_probe.arms.python_turbo_block` reports 418.8 ms for ocean; the warm served repeat measured Rust decode 275.9 ms vs Python 215.1 ms (83.4 vs 97.6 tok/s) (`README:4269`). Use the round counters and output identity, not that arm's raw wall time, to judge replay.

---

## 5. Recommendation and contingent port plan

### 5.1 Decision

**Do not port the native replay executor now.** It is not required for correctness/parity; the port's own experiments show it is slower or neutral; the current gap is GPU/kernel work and width policy. Keep `MTPLX_RS_LAUNCH_REPLAY`, `MTPLX_RS_WHOLE_VERIFY`, `MTPLX_RS_FIXED_DENSE`, `MTPLX_RS_NATIVE_REPLAY` off. Do not add block-drafter replay sites until the revisit conditions below hold.

### 5.2 Conditions to revisit

Revisit only if one or more becomes true, and verify with a quiet served A/B before writing site code:

1. **The GPU verify floor drops enough that host build is exposed.** Today Rust normal verify is ~13.1–13.8 ms with 6.2–6.8 ms host build hidden by launch-ahead; Python's width-4 GPU verify is 12.15–13.92 ms. If Rust's GPU work falls to, say, ~10–11 ms and host build remains >1 ms, or `MTPLX_QWEN4_LAUNCH_AHEAD` is reduced to 0 because GPU work is short, removing host build could pay.
2. **A non-overlapped path appears** (synchronous validation/benchmark/CLI path where launch-ahead cannot hide graph build). Then a whole-verify replay that removes 6–7 ms of host build may win even if the served path does not.
3. **Replay can be encoded without serial input evaluation**: own-queue `submit`/`collect`, encode-early, event handoff, or integration with launch-ahead such that replay apply overlaps MLX/GPU work. Without this, the measured whole-verify regression (+0.5 to +1.5 ms) will repeat.
4. **Fixed-dense without replay proves a reproducible served win** (~0.2–0.3 ms/round isolated) with the production lanes and greedy+sampled coverage; only then is it worth adding whole replay on top.
5. **The switch requires production `/health`/receipt parity.** Then add native accounting/telemetry (possibly with no replay execution); consider execution only after 1–4.

### 5.3 Concrete plan if revisited (targeted, not full parity)

**Target sites (ordered):**
1. `block_draft.verify` (and the fixed-M4 bank it needs) for Qwen4 block-drafter — the production default and the site in the ocean receipt. Cover **both greedy and sampled** block verify; Python's ocean is greedy (`temperature 0`) and still 8/11 native.
2. `block_draft.propose` only after verify shows a win (draft is ~1.2–1.4 ms/round; expected smaller absolute gain; Python's 0.40–0.57 ms/token block-8 total includes both stages).
3. Do **not** revive per-layer sites (`MTPLX_RS_LAUNCH_REPLAY`); measured negative. Do **not** port v3 routes for block verify; they are not on it.

**Fixed-capacity bank requirements for the port:**
- Qwen4 fixed-M4 QSA bank with fixed rows per QSA layer: keys, values, raw indexer keys, pooled indexer keys, logical offset/position, rope delta (and optional kv_i8/S-Mode leaves); fixed-shape slice updates or equivalent (no whole-bank copy per round).
- Dense bucket 1024 rows within attention class; rows-gather bucket 8192 rows for long contexts (step 256; ratio 4 etc.); exact otherwise; `MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET` semantics; memory gate/pressure (97% line), adoption/resize/copy bill, session-bank accounting.
- Fixed draft ring/GDN/PLE capture windows/taps; state-bank ownership (`extra_refs`) and in-place/private-copy check strategy; grow/relax-tail handling.
- Fixed-M4 admission: `verify_strategy=batched`, not off/parity, no float32 GDN key scale, vision rules; installed for the served geometry; must admit greedy as well as sampled (Python's ocean is greedy) and extend capacity beyond 256 keys (dense 1024 bucket / rows-gather 8192).
- Prefill must size/adopt the bank (as Python's promotion does) so the first verify already has fixed capacity; otherwise first turns re-record.

**Builder / site changes:**
- Add clobbered/donated input support and output alias mapping to `mtplx-replay`'s builder (or design the site to avoid writing inputs, but then expect whole-bank copies); add Python's `Seed`/output-start semantics where needed; raise constant handling beyond 64 KiB snapshot or prove extents as Python does (`CONST_LIMIT` 16 MiB, `_constant_read_size`).
- Add Python-like `ReplaySite` lifecycle: warm calls (2), quiet start (96/1 tokens), record twice, structural + bit check, shadow mode, per-key refusal, per-key LRU program cache (96/256 MiB default; 192/512 MiB on ≥48 GiB for block drafter), state-window checks, grown/relaxed inputs.
- Execution overlap: expose `submit`/`collect`, `step_round`/`batch_mtp_step`, encode-early, spin lead, early commit; evaluate inputs in the right order; integrate with launch-ahead or use own-queue encode while MLX work is in flight. The whole point is to avoid adding serial apply in front of GPU work.
- Health/receipts: per-site `native`, `launches`, `command_buffers`, `native_wall_ms_per_run`, fallback/refusal reasons, `native_program_launches`, `draft_native_rounds`, `verify_native_rounds`, `native_round_pct`; only if needed for production switch.

**Expected win (with evidence):**
- Fixed dense without replay: **+0.2–0.3 ms/round** isolated (`whole_verify` example); must reproduce served.
- Whole replay: only if apply is no longer serial; theoretical ceiling is host build (6.2–6.8 ms) but Python's measured realized gain is **0.40–0.57 ms/token block-8** and **0.69–1.21 ms/token MTP3**; current Rust implementations are **negative (+0.5–1.5 ms/round)**. Set a go/no-go gate: replay-on must beat replay-off by >0.5 ms/token (or >0.3 ms/verify) in a quiet served A/B with width pinned, identical outputs, same acceptances, and no GPU/other-lane regression. Do not claim a win from host-build reduction alone.

**Validation / fixture strategy:**
- Unit/bit: `cargo test -p mtplx-replay` (replay/builder tests), fixed KV scatter/dense attention tests (`fixed_kv_scatter_matches_the_positional_slice_update`, `fixed_dense_attention_matches_the_stock_dense_path`), dense kernel dynamic-length test; add 1024-row bucket and boundary tests at attention-class thresholds; state-ownership/donation tests.
- Real pack: `whole_verify` example comparing normal/fixed/fixed+replay bit-for-bit; `verify_arms` with `MTPLX_RS_FIXED_DENSE=1`; report `proven/recorded/refused/runs`; require zero refusals and identical logits.
- Production-quality gates: six-mode parity (10/10 each), six sampled-law tests, 8K ledger parity, replay-bit test (870 kinds/27,110 runs), block ocean exact 21-token answer, arithmetic "391", autumn/long-prompt diagnostics; acceptance/round counts; compare to `results/lane-ablation-20261229.json`.
- Served A/B: quiet gate, arm-order rotation, width pinned (4 and 8), load recorded, single-model or account for dual-resident; measure `verify_seconds`/`verify_calls`, `sampled_stats`, server predicted and client decode, TTFT; require no regression in non-replay lanes; include 8K and short.
- Python oracle: run Python `MTPLX_NATIVE_ENGINE_PROFILE=1`/`DUMP` on the same pack/prompts to capture launch counts/kernels/site reports; compare `native_program_launches`, command buffers, per-site launches; use the 3.1 native engine (v0.7.0) if the 3.0 overlay is unavailable.
- No model server/heavy benchmark in this scoping task.

**Risks:**
- **No win / negative win:** most likely outcome given current measurements; whole replay serial apply and GPU floor.
- **Memory:** 1024-row dense bucket costs up to ~27.6 MiB/conversation; 8192-row rows-gather bucket up to ~215 MiB; session-bank adoption/resize/copy and memory admission at 97% line; first turns may copy/resize; bank must not push long contexts into memory refusal.
- **Bit exactness across capacity classes:** dense attention arithmetic changes at key-length thresholds 1024/4096/16384/65536; bucket rounding must stay inside a class; rows-gather padding is bit-equal but dense is not. Python measured capacity pairs differing in 53–59% of bf16 outputs across thresholds; do not generalize.
- **Ownership/donation:** block verify writes state banks; replaying without a correct ownership/check strategy may corrupt live state or force whole-bank copies that eat the gain. Python's `extra_refs`/in-place checks/`root_nonbanks`/grown inputs exist for this; the Rust builder currently refuses input writes. Timeouts/abandoned replays and input clobbering must be handled (`ReplayLost` in Python).
- **Greedy/sampled & production scope:** Python's native verify serves greedy ocean; Rust's fixed/whole is sampled-only and requires `MTPLX_RS_QSA_DENSE_VERIFY`; production lanes (`MTPLX_RS_PRODUCTION_VERIFY`, HC v3, qproduct, PLE, QSA dense/rows-attend) change the graph and launch list; a replay site must be gated consistently or it will replay the wrong program or refuse everything.
- **Model-family coverage:** the engine is general but block-drafter/Qwen4 is only one family; matching Python's full `serves` list (qwen35, Inkling, qwen4 MTP/draft/round/commit) is much larger than the block ocean target; v3 is separate.
- **Receipts/health drift:** counters must not misreport; prefill native steps are not replay; `native_program_launches` semantics differ from total graph steps; Windows/Linux irrelevant (macOS only).
- **Measurement noise:** single-request timings and thermal/load swings can invert small effects; the project's own replay history shows 2-round A/Bs can mislead; require rotated, load-gated windows and exact outputs.
- **Effort/opportunity cost:** Python's engine is ~14.7k native lines and ~15.6k Python (4.3k of it `site.py`); the port-plan design estimated Qwen4's replay subset at ~5.0k ObjC++ + 0.6k bindings + 4.3–5.9k Python + 250–600 lines of glue per site (`docs/plans/2026-12-11-rust-dioxus-port.md` "A Rust replay engine: the design"). Rust has ~2.1k Rust (plus ~0.7k tests) + 1.3k native bridge. A focused block-verify/propose plus overlap/lifecycle port is roughly **2–4 engineer-weeks** of careful work, with a real chance of no win; the GPU work (MoE/attention/width) is the higher-probability path to closing the performance gap.

**Go/no-go gates for any future work:**
- Gate A (fixed bank alone): served A/B with width 4/8, greedy+sampled, 0/11 native replay, bit-identical outputs, improvement ≥0.2 ms/round or clear reduction in first-request/geometry cost; if not, stop.
- Gate B (whole replay): replay-on total < replay-off total by ≥0.3 ms/verify with identical outputs/acceptances and no other-lane regression; if host build remains hidden and replay adds serial apply, stop at fixed bank.
- Gate C (propose): only after Gate B; measure draft+verify aggregate, not isolated site wins.
- Gate D (production): six-mode parity/law/ledger/replay-bits/ocean/AR diagnostics green; health/receipt semantics documented; no memory-guard regression.

---

## Appendix A — Switches and defaults (quick reference)

**Python (`mtplx/engine/switches.py`):** `MTPLX_NATIVE_ENGINE` (rollback; default on wherever module loads; `0` = MLX only, exact bank; `shadow` = compare every round); `MTPLX_NATIVE_ENGINE_REPLAY=0` records/builds/dumps but never replays (`:59`); `MTPLX_NATIVE_ENGINE_DISPATCH` hybrid; `MTPLX_NATIVE_ENGINE_BARRIERS` minimal; `MTPLX_NATIVE_ENGINE_SPLIT` 256; `MTPLX_NATIVE_ENGINE_FAST_STEP` on; `MTPLX_NATIVE_ENGINE_EARLY_COMMIT` on; `MTPLX_NATIVE_ENGINE_ENCODE_EARLY` off (lever); `MTPLX_NATIVE_ENGINE_SPIN_US` 0; `MTPLX_NATIVE_ENGINE_WARM_CALLS` 2; `MTPLX_NATIVE_ENGINE_QUIET_TOKENS` 96; `MTPLX_NATIVE_ENGINE_PROGRAMS` 96; `MTPLX_NATIVE_ENGINE_PROGRAM_MB` 256; `MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET` 1024 (rollback; 0 exact); `MTPLX_FIXED_M4_COPY_WINDOWS` engine; `MTPLX_QWEN4_FIXED_M4_NARROW` on; `MTPLX_NATIVE_ENGINE_MODULE/DUMP/PROFILE/DIAGNOSE/MIXED` diagnostics; `MTPLX_QWEN4_FIXED_M4_VERIFY` server-stamped default on for the fixed-M4 geometry (`qwen4_fixed_verify.py:60`, `server/openai.py:1398`).

**Rust:** `MTPLX_RS_LAUNCH_REPLAY` (off), `MTPLX_RS_REPLAY_SKIP` (0), `MTPLX_RS_WHOLE_VERIFY` (off), `MTPLX_RS_FIXED_DENSE` (off), `MTPLX_RS_NATIVE_REPLAY` (off), `MTPLX_RS_NATIVE_REPLAY_TRACE` (off), `MTPLX_RS_REPLAY_DISPATCH` (hybrid), `MTPLX_RS_REPLAY_BARRIERS` (minimal), `MTPLX_RS_REPLAY_SPLIT` (256), `MTPLX_RS_REPLAY_MIN_RUN` (4), `MTPLX_RS_REPLAY_ENCODE_EARLY` (off), `MTPLX_RS_REPLAY_COPY_INLINE` (off), `MTPLX_RS_REPLAY_PROFILE` (off), `MTPLX_RS_WHOLE_VERIFY_TRACE` (off), `MTPLX_RS_QSA_DENSE_VERIFY` (off; turbo sets), `MTPLX_RS_PRODUCTION_VERIFY` (off; turbo sets), `MTPLX_RS_QSA_ROWS_ATTEND` (off; turbo sets). Fixed dense capacity is compile-time `FIXED_DENSE_KEYS = 256`.

## Appendix B — File/line index

- Python engine: `mtplx/engine/site.py:1-30` lifecycle doc; `:142` warm calls; `:149` quiet; `:150/160` program budget; `:1893` `ReplaySite`; `:2105` dispatch counters; `:2426` begin; `:2700` first-use check; `:3139` native run; `:3215` native accounting; `:1395/1412` copy settling; `mtplx/engine/builder.py:20` const limit; `:129` build_ir; `:250-260` clobbered inputs; `:341-360` output aliases; `mtplx/engine/sites.py:400-417` stage classification; `mtplx/block_draft/runtime.py:43` propose site; `:993-1020` site config; `mtplx/block_draft/serve_loop.py:126-129` site names/split; `:1331-1367` verify site; `:1371-1386` program budget; `:6187-6200` quiet determination; `:6520-6640` verify site begin; `mtplx/block_draft/runtime.py:1712/1842` round program docs; `mtplx/qwen4_draft_program.py:66`; `mtplx/qwen4_round_program.py:84`; `mtplx/engine/sites_qwen4.py:17`; `mtplx/engine/commit_qwen4.py:42`; `mtplx/engine/sites_qwen35.py:27,33`; `mtplx/models/inkling/fast/engine_site.py:50`; `mtplx/models/inkling/fast/batch_kernels.py:79-80`.
- Native module: `native/VERSION`; `native/engine/v3_abi.h:26`; `native/engine/recorder.mm:414` commit hook; `:617` class_replaceMethod; `:627` install_encoder_hooks; `:703` install_hooks; `:765/793` record begin/end; `:815` wait_for_mlx; `native/engine/executor.h:28` roles; `:109` RunStats; `:241/247/255` dispatch/barriers/options; `:282` Engine; `:344/360/364` step_round/submit/collect; `native/engine/executor.mm:256` output pool; `:461` init; `:708` seal; `:1119` can_run; `:2235` run; `:2376` step_round; `:2427/2481` submit/collect; `native/engine/v3_round_builder.h:1-20` v3 overview; `native/package.py` (module packaging).
- Fixed bank/admission: `mtplx/graphbank.py:1036` TensorOffsetQSACache; `:1039-1043` five leaves; `:1060-1061` fixed/step; `:1147-1215` bank capacity/dense classes; `:2708` reserve; `:2718` rows-gather bucket; `:2760` dense bucket; `:2800-2835` dense bucket gate; `:2875-2937` FixedM4CapacityPlan; `mtplx/generation.py:504-585` fixed-M4 requested; `:791-840` admission; `:1532-1650` memory gate; `mtplx/qwen4_fixed_verify.py:60/738/807`; `mtplx/server/openai.py:1383-1410` server stamp; `mtplx/engine/coverage.py:22-62` served backends/status; `mtplx/engine/switches.py:40/59/79` switches.
- Rust crate: `rust/crates/mtplx-replay/src/lib.rs:1-36`; `builder.rs:1-5` stricter rules; `:231` input_written; `record.rs:169-250` Recorder; `sealed.rs:32` native switch; `:286-315` seal; `:339-342` native eval; `site.rs:1-200`; `native/bridge.mm:326` Replay primitive; `native/engine_executor.mm:62` native engine; `:107` build_spec; `:282` default options; `:301` native seal; `:368` native apply; `build.rs:8-59` compiled engine sources; `crates/mtplx-qwen4/src/replay.rs:36/42/84/193-380` per-layer replay; `crates/mtplx-qwen4/src/model/whole.rs:22/24/30/37/90-140/461-529` whole verify; `crates/mtplx-qwen4/src/lib.rs:65` FIXED_DENSE_KEYS; `crates/mtplx-qwen4/src/model.rs:418-427` load/mutual exclusion; `:462/506` site setup; `:1055-1065` fixed_dense_supported; `:1244` whole call; `:1317` run_whole; `crates/mtplx-qwen4/src/attention.rs:98-137` fixed KV scatter; `:169-207` reserve/fixed_length; `:754-833` attend_cache fixed path; `crates/mtplx-qwen4/src/qsa_dense.rs:1-10/51-57` class-C lane; `crates/mtplx-engine/src/lane.rs:1125-1157` block_step/fixed admission; `crates/mtplx-cli/src/production_flags.rs:462-479` turbo flags; `crates/mtplx-engine/examples/whole_verify.rs`; `examples/verify_arms.rs:127-144`.
- Evidence: `rust/tools/parity/README.md` sections at `:250-290` (port deficit), `:726-760` (rows-gather/copy/replay), `:812-816` (first 8K round), `:1402-1452` (why graph build not replayed / compile probe), `:2177-2199` (v3 not on block verify), `:2345-2410` (3.1 target, stage table, replay off), `:2485-2525` (pinned width 4), `:2609-2632` (production profile), `:2727-2785` (qk norm/launch replay), `:2811-2910` (post-fusion gap, build vs replay), `:3036-3107` (fixed-capacity negative result, cost-based width), `:3152-3160` (fixed dense alone), `:3240-3314` (HC verify/native bridge), `:4208-4414` (ocean ablation/final validation/open items); `rust/tools/parity/results/replay-probe-20261225/summary.md`; `rust/tools/parity/results/lane-ablation-20261229.json` (`arms.py_turbo_block`, `py_turbo_block_native_off`, `py_turbo_ar`, `broader_probe`); `docs/plans/2026-12-11-rust-dioxus-port.md:1519-1543` (item 13 recommendation), `:4883-4935` (replay measurement setup), `:4966-5035` (MTP3/block-8/AR tables), `:5035-5170` (Rust vs Python replay comparison), `:5157-5210` (design); `docs/plans/2026-12-11-rust-port-optimization.md:142-153`, `:1015-1020` (earlier replay measurements).

## Appendix C — Block ocean launch arithmetic

- Receipt: `native_program_launches = 11593`; native rounds: 11 propose + 8 verify = 19; average 610.2 launches/native run.
- If verify ≈731 launches/run (short width-4 profile, `README:2617`): 8 × 731 = 5,848; remaining 5,745 / 11 = **522.3** launches/propose run.
- If verify ≈753.22 (3.1 short site, `README:2502`): 8 × 753.22 = 6,025.8; remaining 5,567.2 / 11 = **506.1**.
- If verify ≈765.76 (3.1 health, `README:2355`): 8 × 765.76 = 6,126.1; remaining 5,466.9 / 11 = **497.0**.
- If verify ≈770.55 (`README:2185`): 8 × 770.55 = 6,164.4; remaining 5,428.6 / 11 = **493.5**.
- The ocean run used width 8 (verify width 8, 8 query rows); short profiles vary 731–771 launches by lane/width, so the propose range 493–522 is an estimate, not a reported counter. The 3 verify calls on MLX are consistent with the first-use lifecycle (warm/record/prove) for that geometry; the propose site was already live (11/11).
