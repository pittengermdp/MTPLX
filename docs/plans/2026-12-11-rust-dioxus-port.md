# Porting MTPLX to Rust, with a Dioxus UI

Status: proposed, 2026-12-11. Branch `feat/rust-dioxus-port` on `pittengermdp/MTPLX`.

The Python package stays in the tree for the whole port. It is the reference every
phase is checked against: a phase is done when the Rust code produces the same tokens
(or the same bytes, for kernels and caches) as the Python fork on the same inputs.

## 1. What there is to port

Measured on this branch (`wc -l`, 2026-12-11).

| Area | Lines | Notes |
|---|---:|---|
| `mtplx/` Python | 631,418 | 190K in top-level modules (`generation.py` 27K, `graphbank.py` 8.8K, `session_bank.py` 8.7K, `cache_state.py` 5.6K, …) |
| `mtplx/kernels/` | 127,614 | 148 files; 121 build Metal source for `mx.fast.metal_kernel` |
| `mtplx/models/` | 100,249 | Qwen4 `qwen4_exp.py` 15.9K; Inkling 75.6K; DeepSeek-V4 4.3K; Laguna 2.2K; Prism 0.8K |
| `mtplx/server/` | 77,108 | `openai.py` 64.6K (FastAPI + uvicorn, ~30 routes), `responses.py`, `request_policy.py` |
| `mtplx/commands/` + `cli.py` | 45,500 | `public.py` 21.9K, `forge.py` 6K |
| `mtplx/block_draft/` | 20,620 | DFlash2 block drafting; `serve_loop.py` 10K |
| `mtplx/engine/` + `engine_session.py` | 21,700 | round programs, cohort builders, `ReplaySite` |
| `mtplx/backends/` | 14,591 | descriptors, Gemma4 assistant |
| `mtplx/batching/` + `model_scheduler.py` | 9,200 | V3 continuous batching (3.7K) and the owner thread (1.5K) |
| `mtplx/smode/`, `vision/`, `ui/`, `benchmarks/`, `kpi/` | 28,400 | |
| `native/` + `native_extensions/` | 23,977 | C++/ObjC++/Metal: `_engine` replay engine, `ple_ssd.mm`, three MLX primitives |
| `apps/MTPLXApp` (Swift) | 168,223 | 400 files, 13.4K of them one test file |
| `dashboard/` (Vite/TS) | 6,330 | |
| `tests/` (pytest) | 490,692 | 1,097 files |

Subsystem notes that shape the plan:

- **GPU code is portable.** 121 of 148 kernel files launch through `mx.fast.metal_kernel`
  (grid, threadgroup, `template=`, `header=`, `init_value`, `ensure_row_contiguous`).
  mlx-c exposes the same call (`mlx_fast_metal_kernel_*`). Kernel bodies are composed in
  Python (f-strings, `.replace`, per-shape `lru_cache`), and some splice in MLX's own
  `quantized.h` text so results stay bit-identical to MLX's quantized matmul. The Rust
  side needs the same templating and a vendored copy of the MLX 0.32.2 kernel headers.
- **Three things are not `metal_kernel`**, and none is needed for correctness:
  the `_engine` replay engine (it swizzles MLX's Metal encoder, records launches and
  replays them; the MLX path is its reference and fallback), three C++ MLX primitives
  (`Qwen4QSASparseGQAPrimitive`, `GateUpSwiGLU*`, `GdnNormGateOutQMV8`), and
  `ple_ssd.mm`, the SSD-resident n-gram table reader.
- **The server** is one process: FastAPI handlers → `ModelWorkScheduler` (one owner
  thread is the only thread touching MLX) → generation → a loop-fed queue → SSE.
  V3 batching runs inside the owner thread's work items.
- **Qwen4 prompts are not Jinja.** `tokenizers/qwen4_encoder.py` (930 lines) builds
  segments and encodes them with the HF `tokenizers` backend, control tokens by id,
  text with special-token matching off. This ports directly onto the `tokenizers` crate.

## 2. Technology choices

### ML layer: mlx-rs 0.34.0 (MTPLX fork) on MLX 0.32.2

| Option | Verdict |
|---|---|
| **mlx-rs 0.34.0** (mlx-sys 0.7.0 → mlx-c → MLX **v0.32.2**), from the fork below | **Chosen.** Same MLX release as the Python runtime (`mlx 0.32.2` in the runtime venv), so the same Metal kernels run the same ops: greedy parity is reachable. Covers what Qwen4 needs: `quantized_matmul`, `gather_qmm` (MoE), `fast::rms_norm/rope/sdpa`, `conv1d`, `argpartition`, `fast::metal_kernel`, `compile`, `async_eval`, safetensors I/O. Links the runtime venv's MLX wheel by default (`rust/.cargo/config.toml`); with `MLX_SYS_PREBUILT=` (empty) it builds MLX statically from source with the Metal toolchain (installed on both Macs). |
| mlx-c directly (own bindgen) | Kept as the escape hatch: mlx-sys already is this; we add our own `extern "C"` only where mlx-rs has no wrapper. |
| candle 0.11 (Metal backend) | Rejected. Different kernels (no parity possible), no MLX affine 8-bit group-64 format, no `gather_qmm`, no `metal_kernel` equivalent for 187K lines of MTPLX Metal. |
| Linking the wheel's `libmlx.dylib` | **Default.** `rust/.cargo/config.toml` sets `MLX_SYS_PREBUILT` to the runtime venv's `mlx`, and `rust/crates/mlx-rpath.rs`, the build script of each crate that links MLX, adds the `lib/` mlx-sys publishes (`DEP_MLX_LIB_DIR`) to the rpath: 16 s builds instead of about 3 min, the identical dylib and metallib Python runs, and release MLX in debug builds. A shipped app must bundle `libmlx.dylib`, `libjaccl.dylib` and `mlx.metallib`. A source build of the same tag gave bit-identical results in the mlx-rs audit. |

The workspace pins `pittengermdp/mlx-rs` at `553f4adc` (branch `mtplx/0.34-fixes`, since
2026-12-13; `341da145` before): tag `v0.34.0` plus five audited changes. Compiled
closures retrace per scoped stream (0.34.0 replays the first stream's graph under
`with_stream`), compiled activations are reused instead of retraced per call,
`save_numpy` reports MLX errors, `Device::info` is wrapped, and MLX can be linked
prebuilt. `553f4adc` adds the hermetic mlx-sys build, the port's wrappers, zero-copy
arrays, `Array::buffer_info` and `metal::is_nax_available`, which `tensor_unit_hardware`
now calls. The crate versions stay 0.34.0 / 0.7.0. The fork's `main` (`22890aba`) is
MLX 0.32.4 / mlx-c v0.8.0. Against the runtime venv's MLX its mlx-sys build stops
("MLX_SYS_PREBUILT holds MLX 0.32.2, but mlx-c requires MLX 0.32.4"), and linking an
MLX 0.32.4 would leave the MLX Python runs, so the pin stays on the 0.32.2 line until
the Python runtime moves. The test of MLX 0.32.4 is recorded in the next subsection. The
audit also found two defaults that differ from Python's and must be set at every call
site: `QuantizedMatmulOptions { transpose: true }` and
`MetalKernelOptions { ensure_row_contiguous: true }` (unless the Python site passes
False). `MLX_ENABLE_TF32` changes f32 matmul results on M5, so both runtimes must see
the same value in a parity run.

Python's three C++ MLX primitives (`Qwen4QSASparseGQAPrimitive`, `GateUpSwiGLU`,
`GdnNormGateOutQMV8`) are ported as `fast::MetalKernel` calls first, with the vendored
MLX 0.32.2 headers in each kernel's header string (path A, the user's decision on
2026-12-12). A thin C++ shim (`crates/mtplx-mlx/shim/`, `extern "C"`, compiled with `cc`
against the MLX headers mlx-sys builds and linked into the same static libmlx) is path B,
taken only for a primitive where A fails. It only subclasses `Primitive` and dispatches;
all logic stays in Rust. Phase 5 item 12 says when A fails and records the path each
primitive took. Phase 1 needs none.

### The MLX 0.32.4 test (2026-12-13, MP-M5)

The user asked for MLX 0.32.4 to be tested against the 0.32.2 pair the port and
production run. Moving the port to the fork's `main`, and production Python to 0.32.4,
stay the user's decisions. Neither has been done.

- Setup.
  - Python 0.32.4 ran in a scratch venv: the runtime venv's packages, `mlx` and
    `mlx-metal` 0.32.4, and `mtplx_qsa_kernels` rebuilt against 0.32.4 headers. Its
    pyproject pins `mlx==0.32.2`, so the build needs `--no-deps`.
  - Both Python versions ran production's package (the overlay copy) with the native
    engine off. `mtplx._engine` does not compile against 0.32.4, because MLX's
    allocator API changed: `allocator::free` is gone, `malloc` returns `Data`, and
    `set_data` takes a new signature. That gives 12 errors in `executor.mm`,
    `executor.h`, `v3_metal_registry.mm` and `history_rows.cpp`.
  - The port was built at `d1dd1344` with the pin moved to `22890aba` (MLX 0.32.4,
    mlx-c v0.8.0). No source changed.
  - Two unit tests fail on 0.32.4, out of 352 passed and 2 ignored:
    - `row_stable::kernels_cover_four_bits_groups_and_fp16`. 0.32.4's `load_vector`
      sums 2–6-bit inputs in float32 instead of the input type. So the row-stable
      4-bit one-row kernels, copied from 0.32.2, no longer equal MLX's qmv: all 36
      4-bit cases differ, plus 6 odd-shape fp16 8-bit cases. Every Qwen4 layer the
      port reads is 8-bit group 64, and the Qwen4-shape test passes.
    - `qsa::a_rebuilt_cache_equals_the_cold_prefills`. A pooled key cache now comes
      out of a cold prefill row-contiguous, while the rebuilt view keeps its old
      strides. The values and the selections are equal.
- Correctness, Optimized-Quality pack, under the load lock (22:10–22:38). The guard
  never fired.
  - Python 0.32.4 against Python 0.32.2, natural-text gate, 12,367 positions:
    - mean KL 1.25e-2 and top-1 96.22%;
    - text accuracy 75.94%, against 75.75% on 0.32.2;
    - that is within the noise-floor gate. The control, 0.32.2 against itself,
      gives KL 0 and 100% top-1.
    - On the Optimized-Speed pack the same comparison gives KL 1.24e-2, top-1 96.02%
      and text 75.93% against 75.78%.
  - Python's own greedy tokens move: 9 of the 15 reference cases change against the
    0.32.2 references, between tokens 5 and 24 (long 2 of 3, short 3 of 3, QSA lanes
    1 of 3, the six GDN cases 3 of 6).
  - The port on 0.32.4 against Python on 0.32.4 is identical on every arm:
    - stock long 3 of 3, short 3 of 3, MTP3 3 of 3 (acceptance 38.7%) and block 8
      3 of 3 (25.0%);
    - QSA lanes 3 of 3; GDN WY-NAX 3 of 3; both GDN lanes 6 of 6, with the lane
      counts of 0.32.2 and no fallback;
    - concurrency, one-token, MTP3 and the bank: every request got its solo tokens.
- Timing, Optimized-Quality pack (22:50–23:12). `bench_port_fixes`, three rounds,
  variants interleaved; medians of 0.32.4 against 0.32.2.

  | Variant | Decode short | Decode 1.5K | Decode 8K | First token short | 1.5K | 8K |
  |---|---|---|---|---|---|---|
  | Port, one-token | −1.3% | −2.3% | −0.9% | −4.7% | −6.0% | −9.0% |
  | Port, MTP3 | −0.1% | +3.7% | −3.8% | −5.9% | −7.7% | −9.1% |
  | Port, block 8 | +9.6% | +3.8% | −7.3% | −5.2% | −5.9% | −10.2% |
  | Python, one-token | −1.2% | −0.9% | −0.3% | −7.1% | +0.5% | −5.9% |

  - One-token decode is 14.56 against 14.75 ms per token short, 14.50 against 14.84 at
    1.5K, and 15.71 against 15.85 at 8K. Only at 1.5K do the round ranges not
    overlap.
  - The MTP3 and block 8 decode figures follow acceptance, not kernel speed, because
    0.32.4 writes different tokens. Block 8 short accepts 0.226 against 0.262 and is
    9.6% slower. At 8K it accepts 0.454 against 0.41 and is 7.3% faster.
  - Python's figures are with the native engine off on both versions, so they are
    not production's speed.
- Reading. 0.32.4 passes the correctness gates. It is faster in prefill (first token
  5–10% sooner in the port) and slightly faster in one-token decode (1–2%).
- Before either side could move:
  - production's native engine must be ported to the new allocator API;
  - `mtplx_qsa_kernels` must drop its `mlx==0.32.2` pin;
  - the port's copies of 0.32.2 kernels must be brought to 0.32.4: the row-stable
    4-bit qmv, item 8's `sdpa_vector` (97 lines differ) and the Steel tier's
    `steel_attention.h` (148 lines);
  - 0.32.4 also changes `quantized.h`, `fp_quantized*.h` and `gemv_masked.h`, and adds
    gated-delta kernels.
- Decision (the user, 2026-12-14): wait, and move both sides together. The port stays
  pinned to MLX 0.32.2 (mlx-rs `553f4adc`), and no fork-main build enters
  `feat/rust-dioxus-port` until then.
  - 0.32.4 moves later, with production, in one combined move: once the native engine
    uses the new allocator API and `mtplx_qsa_kernels` drops its `mlx==0.32.2` pin.
  - The exact references are reset once, on both sides, as part of that move.

### Server: axum 0.8 + tokio

axum (the user's dashboard already uses 0.8.9) with `axum::response::sse`. The model
lives on one dedicated engine thread, mirroring the Python owner thread; HTTP handlers
send it typed work items over a channel and receive tokens over a bounded channel. Phase 3a
grows that thread's loop into the V3 scheduler.

### UI: Dioxus 0.8.0-alpha.4

Newest on crates.io on 2026-12-11 (published 2026-11-27; stable is 0.7.10). Desktop
feature, run with plain `cargo run` (no `dx` needed for desktop; the installed `dx` is
0.7.10 and stays untouched). Follows the conventions of `mtplx-dual-dashboard`: closed
string sets are enums, identifiers are newtypes, wire types added later are
`#[serde(default)]`, no `#[allow]`.

### Other crates

`tokenizers` 0.23.2 (stable; 1.0 is still rc), `safetensors` 0.8 (headers; mmap of the
n-gram table), `memmap2`, `serde`/`serde_json`, `clap`, `tracing`, `thiserror`/`anyhow`.

## 3. Layout

A Cargo workspace at `rust/`, beside the Python package it is checked against.

```
rust/
  Cargo.toml                 workspace, pinned versions
  crates/
    mtplx-mlx/               mlx-rs re-export, QuantLinear, shard loader, metal_kernel wrapper (+ C++ shim if item 12 needs one)
    mtplx-pack/              typed pack config (config.json, mtplx_runtime.json, quantization map), tokenizer, Qwen4 encoder, reasoning split
    mtplx-qwen4/             Qwen4 text model: embeddings + n-gram PLE, hyper-connections, GDN, attention + QSA indexer, MoE, head; caches
    mtplx-engine/            engine thread and V3 scheduler, lanes (one token, MTP, block draft), sampler, stops (later: session bank)
    mtplx-server/            axum OpenAI-compatible API, SSE
    mtplx-app/               Dioxus desktop UI
    mtplx-cli/               `mtplx-rs` binary: serve, generate, app
  tools/parity/              Python reference harness + comparison
```

Model families after Qwen4 get their own `mtplx-<family>` crates behind a shared
`Model` trait in `mtplx-engine`.

## 4. Phases

Each phase ends with a parity check against the Python fork, run on MP-M5 with the
Qwen4-35B-A3B Optimized-Quality pack (and, where it matters, MP-M2's FP16 pack), plus
`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings -D clippy::pedantic`
and `cargo test`.

Each phase is also profiled, following section 7. A change to a hot path gets a
baseline before it and a profile after it, and the phase's results section records the
numbers beside its parity results. Phase 8 is a final optimization pass over all of the
port's code.

### Phase 1 — vertical slice (this session)

Scope:
- Workspace, `mtplx-mlx`, `mtplx-pack`, `mtplx-qwen4`, `mtplx-engine`, `mtplx-server`,
  `mtplx-app`, `mtplx-cli`.
- Load the Qwen4-35B-A3B MTPLX pack (8-bit affine group-64 trunk, n-gram sidecar table;
  the vision tower, MTP head and block drafter are not loaded).
- Plain autoregressive decode: chunked prefill, one-token decode, greedy and
  temperature/top-p/top-k sampling, EOS and stop strings. Plain MLX ops only, except a
  custom kernel where the Python default path's numerics require it (see §5).
- `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE and
  non-streaming): `chat.completion.chunk` frames, `reasoning_content` deltas for the
  `<think>` part, `usage` and `finish_reason` on the last frame, `data: [DONE]`.
- A Dioxus window that shows the server's status from `/health`: model id, state
  (loading / ready / generating), context window, active request, last request's
  prefill and decode tok/s, process memory.

Proves:
1. Tokenization: the Rust encoder gives the same prompt ids as `encode_qwen4_chat` on a
   fixture set of conversations (system, multi-turn, reasoning on/off, unicode,
   literal control strings in user text).
2. Model: at temperature 0 the Rust engine emits the same token ids as the Python
   fork's `generate_ar` (stock arm, §5) on the same prompts, through the parity harness
   in `rust/tools/parity`; the default arm's agreement is reported.
3. Serving: an unmodified OpenAI client streams a chat completion from the Rust server.
4. UI: Dioxus 0.8 alpha drives a desktop window against the server.

### Phase 2 — speculation: native MTP and DFlash2 block drafting

MTP head (`mtp.safetensors`, depth ≤ 3) with batched verify; the DFlash2 block drafter
(`block_drafter/`: 5 Qwen3-style bf16 layers with gated causal convs before and after
each sublayer, over taps from target layers 19, 23, 27, 31 and 35 concatenated to
10240 wide; a block of the anchor and 7 mask tokens; a pairwise selector over the top
16 candidates) with multi-width verify. Parity: greedy output identical to phase 1 AR
(speculation is lossless at temperature 0, see "Phase 2 design" for the condition);
acceptance rate within 2 points of Python on the same prompts; tok/s reported next to
Python's. Phase 2a is MTP; phase 2b, the block drafter, reuses 2a's verify and commit.

### Phase 3a — V3 scheduler and concurrency

Continuous batching up to 16 lanes, chunked prefill with SRPT + DRR fairness, short
prefill fast track, decode micro-batches, cancel, priorities, at contexts up to the
2,048-token dense limit. Includes both head-of-line fixes from
`fix/qwen4-concurrent-head-of-line` (already in this branch): a long prefill yields to
the scheduler after every chunk (for a time priced from the chunk's, since 3.1.0), and a
stream whose session the client did not name closes without waiting behind another
request's generation for its end-of-turn save (`MTPLX_STREAM_COMMIT_WAIT_BUSY_S`,
0.5 s). Parity: each request's greedy tokens under concurrency equal its solo run;
latency of a small request during a long prefill and during decode, at contexts up to
2,048 tokens, measured against the fixed Python on the same machine and prompts.

Stages 1 (interleaved lanes, the policy, priorities, cancel), 2a (batched one-token
decode) and 2b (batched MTP rounds) are built. On the real pack every request's tokens
under concurrency equal its solo run, one-token and MTP3, with a 22.5K prompt among them
(2026-12-12). The speed of batched decode against interleaved and stock batching is
still to be measured. Design and status in §5c.

### Phase 3b — QSA: prompts past 2,048 tokens

The QSA indexer and its cache, under the phase 3a scheduler: past `T // 4 > 512`, the
eager oracle (`_select_eager`: relu-scored mean-pooled 4-token key blocks, the top 512
blocks plus the tail) masks the SDPA, as section 5 describes. The oracle comes first;
Python's fast paths (gather, flash, fused and compiled indexers, the sparse GQA
primitive) are phase 5's QSA lanes. Parity: greedy tokens equal Python's on long
prompts (4K, 8K, 22K); then the head-of-line test of a small request during a 22K
prefill meets the fixed Python numbers on the same machine.

Stage 1 (the eager oracle, contexts to 32,768) is built. Stage 2 ran the gate on the
real pack: tokens equal Python's at 4K, 8K and 22K, MTP equals one-token decoding, and a
short request's first token during a 22K prefill comes about six times sooner than
Python's; it finishes later until phase 5's QSA lanes speed up the prefill. Design and
results in §5d.

### Phase 4 — session bank and SSD session cache

In-memory prefix snapshots (GDN conv/recurrent state, KV, hyper-connection and PLE
state), restore of the longest matching prefix, session ids from the six headers and
metadata, post-commit, then the SSD cold tier (manifest, codec, single writer, disk
budget, reconcile) in its own directory, not the Python server's `~/.mtplx/session-bank`.
Parity: identical tokens with and without a hit; the same hit/miss reasons as Python on
a scripted multi-turn conversation.

### Phase 5 — Metal kernel lanes

Port the fast paths behind a per-lane switch, largest win first: QSA sparse prefill and
verify, GDN fused decode/verify, MoE grouped/staged, hyper-connection fused read/write,
PLE fast decode, int8 KV attention, sampling top-k. Kernel templating moves from Python
f-strings to Rust; MLX 0.32.2 headers are vendored. The C++ primitives become
`fast::MetalKernel` calls where they can, with the shim as the fallback (item 12);
`ple_ssd.mm` is rewritten in Rust; the replay engine is measured before any port, and
ported only if the numbers call for it (item 13; it is speed only). Parity: each kernel bit-identical to the Python kernel on recorded fixtures; end
to end tokens identical with every lane on; tok/s at or above Python on M5 (BF16 pack)
and M2 (FP16 pack). On M2 at 6b984dda (2026-12-13/14), AR is level with Python and ahead
of it with item 10's glue on, but MTP and block drafting are 13–37% behind on the Quality
pack (9–44% on production's 5g64 pack) at the same acceptance. The port's GPU works about
25% longer in each verify round ("MP-M2 at 6b984dda" in section 7).

The Qwen4-35B-A3B items, in the order the measurements in
`docs/plans/2026-12-11-rust-port-optimization.md` (sections 4–5) put them. Each gets its
own switch.

1. **GDN `wide` recurrence** (Python's `gdn_recurrence_wide`). Prefill +3–7% per chunk,
   and −0.15 ms per 8-row verify on M5, −0.45 ms on M2 fp16. No gain at 1-row decode on
   either Mac. rms_rel 2e-5 against the stock recurrence.
   - **Built with item 2**, which owns their shared dispatch: its notes below cover both.
     **Off by default.** On natural text past the first chunk it misses the noise-floor
     gate's top-1 clause against the plus nudge, where WY-NAX alone passes on the same
     prefixes (item 2's record). `MTPLX_QWEN4_GDN_WIDE=1` turns it on.
2. **Chunked-WY GDN recurrence on NAX**, for prefill chunks of 512 rows or more, M5 only.
   +7–10% per chunk, and it makes a 4,096-row chunk worth it. rms_rel 1.2e-3. It needs
   no C++: Python launches it as two `mx.fast.metal_kernel` calls
   (`mtplx/kernels/gdn_chunked_wy_nax.py`, lines 1013 and 1025) whose header includes
   `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` and whose source uses
   `mpp::tensor_ops::matmul2d`, so `fast::MetalKernel` launches the same source through
   the same MLX. (Corrected 2026-12-12: this item and study row 13 had put it in the C++
   shim.)
   - **Where Python's production runs items 1 and 2 (traced 2026-12-12, before the
     port).** One track owns both: they share one dispatch.
     - *What runs.* MP-M5's LaunchAgent (`com.pittengermdp.mtplx-qwen4-serve`) runs
       `mtplx serve` from the runtime venv, with `PYTHONPATH=~/.mtplx/overlay-hol/pkg`.
       It sets no `MTPLX_` switch. Since 2026-12-11 it serves the Optimized-Speed pack
       (backup `.bak-20261211-before-speed` has the Quality pack); the GDN geometry is the
       same in both packs. The overlay's `gdn_chunked_wy_nax.py` and
       `gdn_recurrence_wide.py` are byte-identical to this checkout's. Its `qwen4_exp.py`
       differs only in a hyper-connection device gate (line 2067).
     - *Which forwards.* `qwen4_exp.GatedDeltaNet.__call__` (`qwen4_exp.py:1116`) calls
       `gdn_recurrence_wide.gated_delta_update`. That function serves only a
       prefill-phase forward (`current_attention_phase() == "prefill"`) with no mask,
       and only while `MTPLX_GDN_WIDE_RECURRENCE` is on (default: on NAX). Inside it:
       - T ≥ 256 with `MTPLX_GDN_CHUNKED_WY_NAX` on (default: on NAX): WY-NAX, on
         log-space gates. `_compute_log_g` is compiled shapeless:
         `-exp(A_log.f32) * softplus(a + dt_bias)`, launched with `IS_LOG_G`. Beta is
         `sigmoid(b)`.
       - 128 ≤ T (below 256, or WY-NAX off or ineligible): `wide`, on mlx-lm's
         `compute_g`.
       - Anything else: mlx-lm's stock kernel.
     - *What never reaches them.* Decode (one row, the fused GDN step kernel) and verify
       (2–16 rows: `gdn_rows_fused`, the deferred verify) are not prefill-phase forwards,
       so Python never runs either lane at a verify's width. The study's `wide` win at
       3–128 rows (§4.5) is not what production runs. Switching `wide` off also switches
       WY-NAX off in Qwen4, because WY-NAX is reached through `wide`'s function.
     - *Checks.* WY-NAX is checked at load, in the prefill warm-up (`runtime.py:1849`): a
       128-row canary against the stock kernel, bounds 3e-3 on y and 1e-3 on state, rms
       relative. Production's error log shows the check on every start:
       `on for (bf16, f32, bf16, 16, 128, 32, 128, True)` at 1.2e-3 on y and 3.5e-4 on
       state. `wide` is checked on its first eligible forward, bounds 1e-3 and 1e-5. The
       log shows it mid-run at 0.8–4.3e-6 on y and 1.0–1.2e-7 on state, each time after a
       request whose prefill forward had 128–255 rows. A failed check sends that geometry
       to the stock kernel for the process.
     - *At which token counts.* Production prefills the prompt but its last token, in
       4,096-row chunks: the auto chunk on Macs with 48 GiB or more and enough headroom.
       Tail coalescing cannot act at 4,096, because its cap is 4,096. The last token
       runs as a one-row decode. So a body under 128 rows runs stock, a body of 128–255
       runs `wide`, and every chunk of 256 rows or more runs WY-NAX, a short last chunk
       included. At 8K and 22.5K every chunk is WY-NAX: 8,191 = 4,096 + 4,095, and
       22,527 = 5 × 4,096 + 2,047. Session-bank boundary captures cut a chunk's
       recurrence into segments (`_boundary_capture_offsets`), and each segment picks its
       lane by its own length.
     - *The parity cases.* The ten short chat cases have 25–102 prompt tokens, so they
       run stock on both sides. Under `stock.env`'s 2,048-row chunks, every chunk of the
       4K, 8K and 22K cases has 2,047 rows or more, so each is a WY-NAX chunk. No
       standard case reaches `wide`. Its gate adds cases whose body, or last chunk, has
       128–255 rows.
     - *The port's dispatch follows production, not the study.* It runs only on a
       single-sequence forward whose cache does not capture for a commit: a prefill
       chunk. A verify forward captures, and its commit replays the stock kernel over
       the kept rows, so a capturing forward must run the stock kernel. On NAX, T ≥ 256
       runs WY-NAX, 128 ≤ T runs `wide`, and anything shorter runs stock.
       - `MTPLX_QWEN4_GDN_WY_NAX` and `MTPLX_QWEN4_GDN_WIDE` are read per forward. Unlike
         Python's switches, each turns off only its own lane. On NAX, WY-NAX is on by
         default and `wide` is off since its gate (below).
       - Each lane gets Python's first-use check per geometry, with Python's bounds,
         latched for the process; a failure leaves that geometry on the stock kernel.
       - Verify and decode forwards are unchanged.
   - **Built** (2026-12-12, `fa30d25b` with the fix `7a51ae98`, branch
     `feat/rust-port-gdn-recurrence`; switches `MTPLX_QWEN4_GDN_WY_NAX` and
     `MTPLX_QWEN4_GDN_WIDE`; on NAX, WY-NAX is on by default and `wide` is off since the
     noise-floor gate). Both
     lanes are `fast::MetalKernel` launches of Python's Metal source, byte for byte
     (`crates/mtplx-qwen4/src/recurrence/`), with Python's grids, threadgroups and template
     arguments; WY-NAX runs on the log-space gates (`mtplx_mlx::gated_delta_log_g`, compiled
     like `_compute_log_g`).
     - *Dispatch.* `gdn.rs`'s forward calls `recurrence::run` with `batch == 1 &&
       !cache.capture`: a prefill chunk. On it, T ≥ 256 tries WY-NAX, then `wide`; 128 ≤ T
       tries `wide`; anything else, and every decode and verify forward, runs the stock
       kernel. The switches are read only on a prefill forward of 128 rows or more.
     - *Checks.* Each lane gets Python's first-use check per geometry: 128 rows against the
       stock kernel, Python's bounds, latched for the process. WY-NAX's runs at load
       (`Model::warm_recurrence`), `wide`'s on its first eligible forward, as in Python;
       each is logged in Python's words. A failure sends
       that geometry to the next lane or the stock kernel. `parity` prints the verdicts and
       how many forwards each lane served.
     - *Kernel level: Python's bits.* `gdn_recurrence_ref.py` records Python's outputs on
       nine seeded cases (128 to 4,096 rows: the canary, the 256-row floor, ragged chunks, a
       zero state, 2,047, 2,048 and 4,096 rows; `wide` at 200 and 255 rows) as sha256
       digests. The port matches every one: the seven intermediates and both outputs of
       WY-NAX, and `wide`'s outputs (`cargo test -p mtplx-qwen4 recurrence`, 14 tests).
       Python's precompute kernel never writes the top-right 32x32 block of each 64x64
       `m_out`/`t_out` tile, so that block holds the buffer's earlier contents (the first
       recording differed from a re-run there and only there). The scan never reads it: with
       that block filled with NaN, +Inf, -Inf or 65,504 on every WY case, `y` and the state
       are still Python's bits (`the_scan_never_reads_the_unwritten_block`), so stale NaN
       or Inf bytes from MLX's pool cannot reach the output and the port does not clear the
       block. Both sides zero it only before hashing.
     - *Gates* (2026-12-13, at `a94c5ccd`): `cargo fmt --all --check` clean; `cargo clippy
       --workspace --all-targets -- -D warnings -W clippy::pedantic` clean, with no nursery
       warning in `recurrence.rs`; `cargo test --workspace` 300 passed, 0 failed.
     - *Model level* (MP-M5, 2026-12-13, Quality pack, 2,048-row chunks, the binary of
       `7a51ae98`, Rust copies with keepalive off and a 1-byte wired limit). The gate
       cases are the 4K, 8K and 22.5K ledgers and three cases that reach `wide`:
       ledger-wide-body (a 229-row prompt), ledger-wide-tail and ledger-wide-tail-6k
       (last chunks of 128–255 rows). 64 tokens each. On them the lanes arm served
       11,610 stock, 90 `wide` and 630 WY-NAX layer calls, with no fallback.
       - *Against Python's lanes arm: identical, logit for logit.* 6 of 6 cases give
         identical tokens. With `reference.py --trace` now recording each row's
         logsumexp (`a94c5ccd`), the port's traces equal Python's at every one of the 384
         steps: the same top-5 ids, the same top-5 logits (max |d| 0), and logsumexp
         within 1.4e-6, the f32 reduction order. The stock arms match the same way.
       - *Against the stock arm: KL and greedy.* Mean KL 4.38e-3, max 0.577, top-1
         0.987, 3 of 6 cases identical. KL is taken at the generated positions, through
         the first divergence, so every compared step has the same context on both
         sides. **The lanes do not meet the plan's 0.002 against stock.**

         | case | tokens | steps | mean KL | max KL | top-1 | step-0 KL |
         |---|---|---|---|---|---|---|
         | ledger-4096 | identical | 64 | 2.0e-3 | 9.5e-2 | 1.000 | 6.3e-3 |
         | ledger-8192 | diverge@16 | 17 | 4.4e-3 | 3.8e-2 | 0.941 | 2.2e-3 |
         | ledger-22528 | diverge@6 | 7 | 9.2e-3 | 2.3e-2 | 0.857 | 2.3e-2 |
         | ledger-wide-body | identical | 64 | 9.4e-3 | 5.8e-1 | 1.000 | 5.8e-1 |
         | ledger-wide-tail | identical | 64 | 1.2e-3 | 4.6e-2 | 1.000 | 3.9e-3 |
         | ledger-wide-tail-6k | diverge@17 | 18 | 4.2e-3 | 2.8e-2 | 0.944 | 8.6e-3 |

       - *It is the drift Python's production already ships.* Python's own stock and
         lanes arms, traced on the same cases, give mean 4.377e-3, max 0.5773, top-1
         0.9872, and the same step-0 KL in every case. Python turns both lanes on by
         default on NAX and production sets neither switch (traced above), so Python on
         MP-M5 serves exactly these numerics, and the port's lanes reproduce them.
       - *Where the mean comes from.* The median step KL is 2e-7 to 3e-6 in every case.
         A few steps carry the mean: decode steps where stock's top two are close (8K
         step 6, a margin of 0.125 nats; 22.5K steps 5–6, a margin of 0, where the picks
         part), and step 0. Without its step 0, wide-body's mean is 4.3e-4.
       - *Step 0: the model amplifying rounding, not lane error.* Step 0 is the logit read
         right after the prefill, so it carries the lanes' whole prefill drift; decode
         steps run the stock one-row kernel. Two scratch builds (never committed) gave
         the floors, each on exactly the forwards a lane would serve:
         - The stock kernel on float32 inputs gave the stock arm's bits at all 384 steps:
           the stock kernel already accumulates in float32, so stock *is* the float32
           sequential recurrence, and a float32 floor cannot separate lane error from
           amplification.
         - The stock kernel in float32 with its keys scaled by 1 + 2^-20, and by
           1 − 2^-20: a pure rounding nudge, 1.9e-5 and 1.8e-5 rms on the first 128 rows
           of `y` at kernel level, where `wide`'s canary gives 2.0e-5 (over a whole
           2,048-row call, 4.7e-5 on `y` and 9.5e-7 on the state). Their KL from stock
           is mean 1.9e-3 (5 of 6 identical, max 0.094) and 4.5e-3 (3 of 6, max 0.266):
           the lanes' 4.38e-3 sits inside that floor, and one nudge misses 0.002 as the
           lanes do. Step 0:

           | case | lanes | nudge + | nudge − |
           |---|---|---|---|
           | ledger-4096 | 6.3e-3 | 3.1e-3 | 3.0e-3 |
           | ledger-8192 | 2.2e-3 | 1.2e-2 | 1.5e-3 |
           | ledger-22528 | 2.3e-2 | 1.7e-2 | 4.6e-3 |
           | ledger-wide-body | 5.8e-1 | 3.5e-2 | 2.7e-1 |
           | ledger-wide-tail | 3.9e-3 | 7.8e-3 | 1.5e-2 |
           | ledger-wide-tail-6k | 8.6e-3 | 2.4e-2 | 2.0e-2 |

           wide-body's step 0 is a hypersensitive row: there both arms pick token 474,
           and its runner-up falls from 23.875 to 20.625 with the lanes and to 22.5 under
           the minus nudge, a step-0 KL of 0.27. In three cases a nudge moves step 0 more than the
           lanes do; in the other three the lanes sit within 2.2× of the larger nudge.
       - *The rest, with the lanes on.* MTP3 and block-8: 6 of 6 identical to the lanes
         one-token arm (acceptance 60.3% and 70.8%). The short cases in one-token, MTP3
         and block-8: 3 of 3 identical to Python's stock reference each; no lane runs
         on them. Concurrency, AR and MTP3, with a 22.5K prompt among three short ones:
         every request got its solo tokens. The stock arm on the three wide cases: 3 of
         3 identical to Python's stock arm. Verify after a `wide` prefill (wide-body):
         MTP3's verify forward against the one-token forwards of the same tokens, 4 of 4
         rows exact, logits max |d| 0.
     - *The noise-floor gate past the first chunk* (MP-M5, 2026-12-13, the lanes of
       `6d9672c1`; the rule is "The KL gate past the first chunk" in this section).
       QSA's KL harness (item 7) ran on its natural-text prompts: plan prose
       interleaved with Rust and Python source, nat-8k and nat-22k. Each prefix is
       prefilled in 2,048-row chunks, and then every later token is teacher-forced.
       Each decode position is compared over the whole vocabulary with stock's
       log-probs, and MLX's buffer cache is capped at 2 GiB. Stock's recurrence
       already computes in float32, so the floor is the ±2^-20 nudge to stock's
       keys, both signs, on exactly the forwards a lane would serve. Each gate run
       loaded five arms against one stock dump; stock against itself gave KL 0 and
       100% top-1 both times. The floor's own two signs differ by 0.22 and 0.30
       points of top-1 on the two pairs of prefixes, close to the gate's 0.25.
       - *WY-NAX: passes against both signs* (07:33–07:55). Prefixes of 6,144 and
         12,288 tokens are whole chunks, so WY-NAX served all 270 prefill calls
         (9 chunks × 30 layers) and `wide` had none to serve. 12,367 positions.

         | arm, against stock | mean KL | top-1 | next-token accuracy on the text |
         |---|---|---|---|
         | lanes | 1.237e-2 | 95.80% | 75.78% |
         | nudge + | 1.262e-2 | 95.75% | 75.96% |
         | nudge − | 1.208e-2 | 95.97% | 75.94% |
         | stock | — | — | 75.69% |

         - Mean KL: 0.98× the plus floor and 1.02× the minus floor (the gate
           allows 1.5×).
         - Top-1: 0.05 points above the plus floor and 0.17 below the minus floor,
           within the gate's 0.25.
         - Accuracy on the text: 0.09 points above stock's.
       - *`wide`: fails on top-1 against the plus sign* (08:36–08:55). Prefixes of
         6,344 and 12,488 tokens end in a 200-row chunk, which `wide` served (60
         calls, its check passed); WY-NAX served the 270 full chunks before it.
         11,967 positions.

         | arm, against stock | mean KL | top-1 | next-token accuracy on the text |
         |---|---|---|---|
         | lanes | 1.261e-2 | 95.63% | 76.11% |
         | WY-NAX alone (10:00, one more load) | 1.177e-2 | 95.94% | 76.13% |
         | nudge + | 1.181e-2 | 96.04% | 76.22% |
         | nudge − | 1.214e-2 | 95.74% | 76.17% |
         | stock | — | — | 76.11% |

         - Mean KL: 1.07× and 1.04× the floors, which passes.
         - Accuracy on the text: equal to stock's, which passes.
         - Top-1: 0.41 points below the plus floor, which fails the 0.25 bound,
           and 0.11 below the minus floor.
         - The shortfall is `wide`'s. With `MTPLX_QWEN4_GDN_WIDE=0`, against the
           same stock dump, WY-NAX alone passes: KL 1.00× and 0.97× the floors, and
           top-1 0.10 points below the plus floor and 0.20 above the minus floor.
         - Adding `wide` on the two 200-row tails costs 0.31 points of top-1. It
           gains 0.26 on the 6,344 prefix and loses 0.42 on the 12,488 one. That is
           about one sign-to-sign spread of the floor here (0.30), but the rule
           decides, so `wide` is now off by default (below).
       - Beside the gate, the absolute bounds miss in every arm, the nudges
         included, as the rule expects past the first chunk: about 1.2e-2 nats
         against 0.002, and about 96% against 98.5%.
       - The first chunk meets the rule by identical tokens. 4K and wide-body give
         64 of 64 against stock, and no lane runs on the 3 short cases.
         wide-body's step-0 KL of 0.58 is a rounding-sensitive row: the minus
         nudge moves the same row by 0.27.
       - The prompt-row KL was not measured for these lanes. The ledger cases are
         the parity table above.
     - *Speed* (the same window, 3 rounds in a rotated order, load 3.5–5, all three arms
       with the same caps; `scripts/bench/qwen4_port/bench_port_fixes.py`, per-chunk
       `engine.prefill` spans). The lanes' gain is smaller than this window's
       round-to-round spread: round 1's lanes and 4,096-row runs (03:36–03:37) were about
       25% slower in every chunk, and stock's round 2 about 10%. Both views:

       | prompt | TTFT median: stock | lanes | lanes, 4,096-row chunks | per-chunk minima: lanes | lanes, 4,096 |
       |---|---|---|---|---|---|
       | 8K cold | 3.23 s | 3.01 s | 3.93 s | −9.3% | −11.2% |
       | 8K warm | 2.76 s | 2.83 s | 2.87 s | −7.6% | −12.7% |
       | 22.5K cold | 8.59 s | 8.73 s | 8.36 s | −4.5% | −7.8% |
       | 22.5K warm | 8.54 s | 8.88 s | 8.32 s | +1.6% | −3.9% |

       The minima are the sum of each chunk's fastest round, against stock's.
       - Per 2,048-row chunk the lanes save about 35–80 ms, a roughly constant GDN cost.
         At 8K that is +7–11% prefill tok/s (stock 3,374, 3,165, 3,112 and 3,048 over
         chunks 0–3; lanes 3,495, 3,618, 3,543 and 3,402), Python's +7–10%. At 22.5K
         attention dominates the later chunks (stock falls from 3,606 to 2,312 tok/s), so
         the share shrinks; the warm 22.5K run's +1.6% comes from a 1,100 ms outlier chunk
         and the slow round.
       - 4,096-row chunks with the lanes save another 2–6% of prefill time on the minima,
         and 4–6% on the 22.5K TTFT medians. The first 4,096-row forward in a fresh
         process pays once for its new shapes (the 8K cold median, 3.93 s). Python's
         production prefills in 4,096-row chunks (traced above), but the port keeps 2,048
         here: every exact reference `stock.env` pins is recorded at 2,048, so the width
         is a decision of its own.
       - Decode runs the stock kernel in every arm: medians of 15.0–18.5 ms per token,
         the high ones in the slow rounds.
     - *Default.* On NAX, WY-NAX is on by default, as Python serves it on MP-M5. It
       passes the noise-floor gate past the first chunk that the user adopted.
       - `wide` is off by default, although Python serves it. With it, the lanes miss
         that gate's top-1 clause against the plus nudge by 0.16 points beyond the
         bound, and WY-NAX alone passes on the same prefixes.
       - So the port's default differs from Python's production on prefill chunks of
         128–255 rows. The exact match, token for token and logit for logit, is with
         `gdn-recurrence.env`, which sets `MTPLX_QWEN4_GDN_WIDE=1`.
       - Neither lane meets 0.002 against the stock arm on the parity cases (mean
         4.38e-3 with both on, step 0 up to 0.577). That bound is below those cases' own
         rounding floor, 1.9e-3 to 4.5e-3.
       - `MTPLX_QWEN4_GDN_WY_NAX=0` gives the stock arm.
     - *Not done.* The engine could tell the model what kind of forward it runs, instead of
       the model reading it from `batch == 1 && !capture`. That needs `mtp.rs`, `block.rs`
       and `lane.rs`, which other tracks are editing; no forward is misclassified today
       (a lane needs 128 rows or more, a verify captures, a lanes batch has more than one
       row).
     - The NAX check is glue's `mtplx_mlx::tensor_units()` (MLX 0.32.2's
       `is_nax_available`, plus `MTPLX_FORCE_GPU_FAMILY_FALLBACK`), shared with QSA.
   - **Merge** (2026-12-13). The lanes merged into `feat/rust-dioxus-port` as `2d3fad86`,
     after item 10's MoE split. The same MP-M5 window covered both; the rest of it is in
     item 10's merge record.
     - With `stock.env` (both lanes off), all 6,360 GDN layer calls were stock, and every
       case matched Python's stock.
     - Long parity ran three lane arms on top of `stock.env`, each against a Python
       reference with its lanes on:
       - The shipped default, WY-NAX alone (`MTPLX_QWEN4_GDN_WY_NAX=1`, `wide` at 0),
         ran only the three ledger cases against `py-lanes.json`: 3 of 3 identical, with
         510 WY-NAX calls and no `wide` call. Python has no arm with WY-NAX alone, since
         its `wide` switch gates the whole dispatch. On these cases, though, `wide` never
         serves: their tails are 35, 32 and 49 rows. So there Python's lanes arm is the
         WY-NAX-only arm. The three cases with a 128–255-row chunk need `wide`, so they
         are compared with both lanes on.
       - Both lanes on (`gdn-recurrence.env`) ran all six cases: 6 of 6 identical, with
         90 `wide` and 630 WY-NAX calls, and no fallback.
       - Item 7's QSA lanes (`qsa-lanes.env`) ran against their own reference: 3 of 3
         identical.
3. **PLE prefetch.** One `madvise(MADV_WILLNEED)` per prefill chunk, issued a chunk
   ahead, plus a one-step-ahead prefetch at decode. Cold rows go from 0.33 to 0.06 ms per
   token on M5, and from 4.0 to 0.18 ms on M2.
   - It changes no math, so it can land before this phase.
   - A resident 12.8 GB table is the alternative. It would also let the PLE gather run on
     the GPU, so the decode loop could build step N+1 from a lazy token, which Python
     cannot do either.
   - **The prefill half is built** (2026-12-12, `c8a38ea7`, switch
     `MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD`, on unless set to 0). Before each prefill chunk
     runs, a detached worker advises the next chunk's rows, and at the first step the
     chunk's own. Measured on MP-M5 beside production with the Quality pack. Each run got
     a fresh APFS clone of the table, so its pages started uncached while the weights
     stayed warm. Five interleaved rounds; medians:

     | Prompt tokens | Cold TTFT, before | Cold, after | Warm, before | Warm, after |
     |---:|---:|---:|---:|---:|
     | 1,536 | 2.78 s | 0.78 s | 0.51 s | 0.50 s |
     | 8,192 | 11.29 s | 2.99 s | 2.61 s | 2.78 s |
     | 22,528 | 27.34 s | 11.36 s | 10.69 s | 10.34 s |

     From 8K up a cold first request now takes within 10% of a warm one. With the
     prefetch on, tokens equal Python's at 4K, 8K and 22K and on the short cases, and
     every request under concurrency got its solo tokens, one-token and MTP3. Warm 8K
     came out 6% slower at the median and warm 22K 3% faster, which is within this run's
     spread. The PLE Criterion bench (§7) is the place to measure the warm cost directly.
   - **The decode half is built** (2026-12-12, `c8be05aa`, switch
     `MTPLX_QWEN4_PLE_DECODE_PREFETCH`, on unless set to 0). Step N+1's rows depend on
     token N, so there is no step ahead to prefetch into. Instead, every forward of at
     most 64 positions (decode steps, verifies, batched decode and MTP rounds) first
     advises all the rows its PLE layer will gather, from each lane's cached history and
     the new ids. The Qwen4 packs have one PLE layer, 8 heads and bigram and trigram
     hashes, so a step gathers 16 rows in three tensors each. Advised together, their
     pages are read side by side; the gather alone faulted them in one at a time.
     Python covers the cost by pre-reading the whole table at startup
     (`MTPLX_NGRAM_PREWARM`). The port keeps the table on SSD instead, by choice: it
     reads only rows in use, and the kernel can drop them under memory pressure.

     One build, the switch off against on, five interleaved rounds on MP-M5 beside
     production. Quality pack, each run a fresh APFS clone of the table, 256 tokens
     after a 1,536-token prompt, load average 5–6; medians (min–max):

     | | Off | On |
     |---|---:|---:|
     | Cold decode, ms a token | 18.37 (17.84–18.64) | 16.11 (16.06–16.16) |
     | Warm decode, ms a token | 16.22 (15.85–16.58) | 15.93 (15.88–16.01) |
     | Cold TTFT, 1,536 / 8,192 tokens | 0.737 / 2.894 s | 0.736 / 2.860 s |
     | Warm TTFT, 1,536 / 8,192 tokens | 0.496 / 2.642 s | 0.490 / 2.620 s |
     | Table resident after the run | 3.23 GB | 3.23 GB |

     The cold table's decode cost falls from 2.15 to 0.18 ms a token. With it on,
     tokens match the references on the long and short cases in one-token, MTP3 (40.0%
     acceptance) and block-8 (24.7%) decoding, and under concurrency (one-token and MTP3)
     every request got its solo tokens. The run read 12K tokens of new text, and that
     put 25% of the table in the page cache in both arms: about 16 KB, one page, for
     each 64-byte row touched. The prefetch adds none. Those are clean file pages, which
     the kernel drops first; one model load clears them (§7's baseline saw 0% resident
     after a load). A follow-up measured the whole process, with `/usr/bin/time -l`
     around the server, over 3 rounds an arm of the same requests (prompts of 1,536 and
     8,192 tokens). Peak RSS was 36.1 GB off and 36.7 GB on (medians), inside each
     arm's run-to-run spread of about 2 GB. Major faults were 197,209 against 197,272,
     the weights' load included. The prefetch only reads pages the gather would fault
     anyway, so neither moves; cold decode again came out at 18.05 against 16.35 ms a
     token. Reading rows with `F_NOCACHE` would keep even
     touched rows out of the cache, at the cost of re-reading repeated rows; it is
     untried.
4. **Load warm-up**: one real prefill at model load, before the server reports ready.
   §7's first-use trace of `c8be05aa` split a fresh process's first 2,543-token request
   (2.98 s, against 1.06 s for its repeat). About 1.2 s is the driver wiring the weights
   and paging them in for the first time; 0.25–0.5 s is cold n-gram rows; shader
   compilation is 0, since the pipelines came from Metal's shader cache. A warm-up
   prefill pays the wiring and fills MLX's buffer cache before the first user arrives.
   Experts the warm-up prompt does not route to still page in on first use, so its
   length is set by measurement. It changes no math.
   Built in `42a8b40a`: `serve --warmup-tokens` (`MTPLX_WARMUP_COUNT`, default 16; 0
   skips it) runs a greedy generation from "MTPLX warmup." in the server's decoding mode
   before it reports ready, as Python's `_run_startup_warmup` does, and reports it in the
   engine status (`warmup`). On MP-M5 (2026-12-12; two interleaved rounds against
   `dedf5542`, a fresh n-gram table clone each run, a 2,500-token prompt) the first
   request after ready reached its first token in 1.37–1.45 s, against 3.13 s for the old
   build on the same warm page cache (6.94 s when it ran first, on a cold one). Ready
   comes about 1.3 s later (4.4 against 3.1 s).
5. **Wired limit and GPU keepalive.** The same trace found every request re-wiring about
   38 GiB. Wired memory rose from about 1 to 39 GiB inside each request's time to first
   token and fell back in the 3 s before the next: 0.52–0.56 s of driver time a request,
   up to about 0.23 s of it before the first token. macOS drops an idle process's Metal
   residency about 2.5 s after its last command buffer, and a chat turn nearly always
   follows more than 2.5 s of quiet. Python sets `mx.set_wired_limit` and, while a
   request finished in the last 600 s, runs a tiny kernel every second
   (`MTPLX_GPU_KEEPALIVE`; the beat holds the set only when a wired limit applies).
   Built in `42a8b40a`, `09c8ba4c` and `711445ed`. Every engine applies Python's Metal caps
   before the load: the memory limit is 75% of RAM, from 128 GiB up at most RAM less
   38 GiB, and the wired limit 60% of RAM under the memory limit and macOS's recommended
   working set (90 and 76.8 GiB on a 128 GiB Mac; `MTPLX_MEMORY_LIMIT_BYTES` and
   `MTPLX_WIRED_LIMIT_BYTES` override them; `memory_caps` in the engine status). Under a
   wired limit it beats the GPU every second (`MTPLX_GPU_KEEPALIVE_INTERVAL_S`) while a
   request finished, or the engine became ready, within the last 600 s
   (`MTPLX_GPU_KEEPALIVE_ATTENTIVE_S`), and parks untimed after. On MP-M5 a request after
   5 s of quiet reached its first token in 0.045–0.090 s, against 0.41–0.67 s for the old
   build. Its repeats skip most of the prefill (0.04 s sent at once, in both builds), so
   the difference is the re-wire. Wired memory stayed about 38 GiB above the baseline
   between requests, where the old build's fell back to it. It changes no math.
   The wired limit is Python's rule, not a memory plan, and the set it holds is a
   process's whole working set, about 38 GiB for the Quality pack, kept while idle. A test
   copy beside production runs with `MTPLX_GPU_KEEPALIVE=0`, which brings back the old idle
   behaviour. A value of 0 for `MTPLX_WIRED_LIMIT_BYTES` does not turn wiring off: both
   engines read it as no value and fall back to the default wired limit (Python's
   `_parse_metal_memory_size_bytes`, Rust's `parse_size`), so the test copies that applied
   the caps with `=0` until the evening of 2026-12-12 could wire up to 76.8 GiB. A Rust copy
   runs with `MTPLX_WIRED_LIMIT_BYTES=1`, which wires nothing. A Python Qwen4 copy cannot:
   its caps refuse a wired or memory limit below the pack's weight files plus 6 GiB
   (`configured_cap_below_model_minimum`; 42.7 GiB for the Quality pack, 29.7 GiB for
   Speed), so it runs with the wired limit unset and `--memory-limit` at or above that
   floor. The floor only lets it start: for the 22.5K-token cases the Quality copy needs
   `--memory-limit 48G`, since at 44G the block-drafter copy shed its own prefill (projected
   46.4 GB against a 45.8 GB threshold; item 13's run, 2026-12-12). Under-wiring that family
   collapsed decode to 8.5 tok/s (2026-08-27). On 2026-12-12
   phase 4's window saw one test copy beside MP-M5's production make production trim its
   cache (`pressure_trim`, level 4), idle, at 35–38% free memory with swap nearly full.
   The deferred live checks ran on 2026-12-12 in one window under the MP-M5 test rules
   (20:34–20:39, production idle). Each build loaded a fresh copy with
   `MTPLX_GPU_KEEPALIVE_ATTENTIVE_S=20`, waited 10 s after ready with no request, sent the
   2,500-token text, and sampled wired memory every few seconds:
   - From ready: `42a8b40a` alone let wired memory fall from 42.9 to the 7.7 GiB baseline
     within 2 s of ready, and its first request took 2.45 s to the first token. The
     current build (with `09c8ba4c`) held 42.7–42.9 GiB through the 10 s and answered in
     1.31 s.
   - Expiry: after the request both builds held about 46 GiB for 20 s and were back at
     7.5–7.8 GiB by 25 s, so the keepalive parks when its window ends. Unit tests cover it
     too (`next_job_stops_beating_when_the_attentive_window_ends`).
   - With the warm-up on, and the keepalive and wired limit off as for any test copy, the
     live contract check matched 30 of 30 cases and the admin-route check passed 7 of 7
     steps. Tokens equaled the references on the long (4K, 8K, 22.5K) and short cases in
     one-token, MTP3 and block-8 decoding. Under concurrency (one-token, MTP3, and with the
     session bank on) every request got its solo tokens. That build also merged
     bank-admin's `fee8e08a`.

   Production served no request during the window and logged only idle trims.
6. **Row-stable affine `qmv` for greedy verify** (Python's `mtplx_row_stable_affine_qmv`,
   `mtplx/row_stable_verify.py`). It decides whether speculation pays. At ea7e34f0 the
   port's MTP depth 3 decoded at 21.4 ms a token and block width 8 at 22.3, both slower
   than its AR at 20.0, while Python's server drafted at 9.1 (its AR 14.0; §7). It
   computes every verify row with the one-row `qmv` arithmetic in a single dispatch.
   That replaces phase 2's `RowStable` mode, which calls
   `quantized_matmul` once per row. One interleaved pair, at a load average of about 22,
   gave 67 against 34 ms per MTP verify round with and without the per-row calls, and 68
   against 52 ms per block-drafter round. Gate: bit-identical to one-row
   `quantized_matmul`, as Python proves at first use and the `RowStable` test checks.
   `RowStable` also runs the hyper-connection read's dense bf16 projections and attention
   (one query row at a time) once per row; each needs a single-launch form with one-row
   numerics too, gated by `compare_verify_rows.py` (every verify row bit-identical to its
   one-token row). The experts need none: under `RowStable` they are already one unsorted
   `gather_qmm` call at any width.

   **Done on `feat/rust-port-row-stable-verify` (`cc06420d`, 2026-12-12).** Each piece has
   its own switch, on by default, and `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` still turns the
   whole mode off.
   - Quantized projections (`mtplx-mlx/src/row_stable.rs`): Python's row-stable `qmv` and
     `qproduct` Metal kernels, ported through `fast::MetalKernel` from byte-identical
     sources and built with `ensure_row_contiguous` set; the one-row `quantized_matmul`
     calls pass `transpose` explicitly. `qproduct` serves 2–16 rows with bf16 or fp16
     scales and `qmv` the rest (4 or 8 bits, K > 128). Each shape is proven at first use
     against one-row calls and falls back to them on a mismatch.
     `MTPLX_ROW_STABLE_QMV=0` restores the per-row calls; `MTPLX_ROW_STABLE_QPRODUCT=0`
     keeps `qmv` only.
   - Dense projections (`dense_rows.rs`): one batched gemv. A strided `[rows, 1, K]` view
     times `W.T` broadcast to `[rows, K, N]` keeps MLX from collapsing the batch into one
     GEMM, so every row runs the one-row gemv tiling. Proven at first use too.
     `MTPLX_ROW_STABLE_DENSE_GEMV=0` restores the per-row calls.
   - Attention (`mtplx-qwen4/src/attention.rs`): the rows go in groups of at most 32/GQA
     that cross none of MLX 0.32.2's vector-SDPA key-count boundaries, each group one
     SDPA call with every row's bool mask (a masked key adds exactly zero). Valid at
     GQA ≥ 6 (Qwen4: 8). `MTPLX_ROW_STABLE_ATTENTION_GROUPS=0` restores per-row calls.

   Gate, on MP-M5 with the Quality pack:
   - unit tests: bit-identical to one-row calls on every verify shape at 2–16 rows (and
     `qmv` at 17–32), bf16 and fp16, including the 248,320-row vocabulary head;
   - `mtplx-rs parity`: identical in all 6 compares, one-token, MTP3 and block-8 on the
     short cases and at 4K, 8K and 22K, and the one-token runs equal the stock references;
   - `compare_verify_rows.py` on an MTP3 dump: 4 of 4 verify rows exact, 0 probes
     differ, logits max|d| 0 (MTP7: rows 0–3 exact; rows 4–7, past the first rejected
     draft, have no matching one-token forward);
   - `mtplx-rs concurrency`: every request got its solo tokens, one-token, MTP3 (the 8K
     mix; the lead's merge window runs the 22K mix) and row-stable batching with and
     without MTP3 (40 requests, verify rounds up to 16 rows).

   Speed, MP-M5 (M5 Max, 128 GB), Quality pack, 2026-12-12 23:11 to 2026-12-13 00:07,
   production idle, test copies with `MTPLX_GPU_KEEPALIVE=0 MTPLX_WIRED_LIMIT_BYTES=1`.
   Verify rounds from `mtplx-rs parity` on the short cases (cases 2 and 3), medians of
   5 interleaved runs, load average 4–6:

   | | `ed98b00b` | `cc06420d` | change |
   |---|---|---|---|
   | MTP3 verify, ms per round | 31.30 | 24.95 | −20% |
   | MTP3, ms per token | 17.93 | 14.73 | −18% |
   | Block-8 verify, ms per round | 48.35 | 34.00 | −30% |
   | Block-8, ms per token | 21.25 | 15.54 | −27% |

   One piece off at a time, added verify ms per round (MTP3 / block-8): quantized
   projections per row +5.4 / not run; `qmv` only, no `qproduct` +1.0 / +3.3; dense per
   row +0.8 / +2.8; attention per row +0.1 / +0.8. With exact verify off (stock
   multi-row kernels, other tokens) MTP3 verifies in 22.6 ms, so exactness now costs
   about 2.3 ms a round, against 8.7 before.

   `bench_port_fixes.py` (§7), decode ms per token, medians of 5 interleaved rounds
   (2026-12-13 00:43–00:50 and 02:24–02:58, each round started at a load average of 4.0–5.1
   and ran at 3.6–8.1). Short: 61-token prompt, 512 tokens; long: 1,548-token prompt, 384
   tokens. In every round each prompt's text was the same in all six variants.

   | ms per token | `ed98b00b` short | `cc06420d` short | `ed98b00b` long | `cc06420d` long |
   |---|---|---|---|---|
   | One token (AR) | 16.33 (16.07–16.47) | 16.59 (15.94–16.75) | 16.21 (16.12–16.50) | 16.42 (16.30–16.71) |
   | MTP3 | 17.09 (16.96–17.18) | 13.87 (13.77–14.31) | 13.63 (13.51–13.64) | 10.98 (10.90–11.05) |
   | Block-8 | 19.09 (18.90–19.25) | 13.23 (13.17–13.40) | 10.72 (10.38–10.76) | 7.32 (7.28–7.48) |

   MTP3 fell 19% on both prompts, and block-8 31% (short) and 32% (long). Both drafters
   now decode faster than AR on both prompts, where before both were slower on the short
   one: MTP3 at 0.84 and 0.67 of AR's time, block-8 at 0.80 and 0.45. AR's medians differ
   by 0.2 ms (1.3–1.6%) inside overlapping ranges. On the one-token path the branch adds
   only a thread-local check, with no array op or launch.
   Another track ran two short GPU probes (under 0.5 s each) at about 02:27, during round 2.
   That round's one outlier, MTP3 short at 14.31, is the top of its range. Without round 2
   no median moves more than 0.14 ms.

   On its merge into `feat/rust-dioxus-port` (`fb8b4de0`; MP-M5, Quality pack,
   2026-12-13 02:08–02:11, production idle, one test copy at a time with
   `MTPLX_GPU_KEEPALIVE=0 MTPLX_WIRED_LIMIT_BYTES=1`; the engine-handle runs also with
   `MTPLX_MEMORY_LIMIT_BYTES=56000000000`): fmt, pedantic clippy and 300 workspace tests
   pass. With `tools/parity/stock.env` sourced, parity is identical on the long cases
   (4K, 8K, 22.5K) and the short ones in one-token, MTP3 (acceptance 40.0%) and block-8
   (24.7%) decoding. Under concurrency on the full mixed set, 22.5K included, every
   request got its solo tokens in one-token and MTP3 decoding and with the session bank
   on. A streamed 22.5K-token chat over HTTP completed in all six runs, bank on (cold
   and warm) and off, one-token and MTP3: every token, a finish reason and the done
   marker, first token 8.3–8.8 s cold and 0.05–0.06 s on the bank's warm repeat, free
   memory at least 46%. The live contract matched 30 of 30 and the admin check passed
   7 of 7.
7. **QSA lanes**: the fast indexer and sparse attention past 2,048 tokens, over phase 3b's
   QSA cache and oracle. Traced first (§5d, "Phase 5 item 7 traced"): on M5, production
   runs four Metal kernels for every prefill chunk of a 4K to 22.5K prompt. They halve a
   full-attention layer's prefill (0.23 to 0.10 s at 22.5K), about 1.3 s of the 3.8 s
   gap over ten layers; the oracle already runs at the stock arm's speed. They are
   ported in that order: the sparse attention, then the selector.
8. **GQA-sharing decode SDPA for verify rows**: load each K/V block once for all query
   rows of its KV group. Estimated −1 ms per 8-row verify at the 2K budget on M5, and
   −2.5 ms on M2. Python has no such kernel; it changes the reduction order.

   Built on `feat/rust-port-gqa-verify-sdpa`, off by default (2026-12-13):
   - `MTPLX_QWEN4_GQA_VERIFY_SDPA=1` (`gqa_verify.rs`) serves the row-stable verify
     attention that item 6's groups serve, at 2–16 rows with B=1, through three
     `MetalKernel` sources copied from MLX 0.32.2's `sdpa_vector.h`. That is one launch
     on MLX's one-pass path and two on its 2-pass path, with every query vector computed
     with MLX's one-row arithmetic:
     - the one-pass kernel per (head, row);
     - the 2-pass first kernel per (KV head, block) for all GQA × rows vectors of the KV
       head, so each K/V block is loaded once per KV group;
     - MLX's `2pass_2` for every row.
   - Each row takes the pass and block count MLX picks for it alone, and rows that
     straddle a boundary go in runs. MLX's `_gqa` 2-pass variant (head dim 64/128, GQA 8,
     8,192 keys, no mask) is not copied, and those calls stay on the groups.
   - So the change is exact, not a new reduction order: each launch shape is proven
     bit-identical to the one-row SDPA calls at first use, and a shape whose proof fails
     or that MLX rejects stays on the groups.
   - On MP-M2 the first kernel's widest threadgroup is over the pipeline's limit (640
     threads at 2 vectors per simdgroup, 448 at 4). The proof steps down to groups of 16
     or 8 simdgroups (a KV group in 2–4 threadgroups), which changes no bits.
   - QSA's per-row masks pass through: a masked key is skipped as MLX skips it. QSA
     stage 2's block tiers route ahead of the lane, unchanged.

   Gate, MP-M5 and MP-M2 (GPU class `s` on both), Quality pack:
   - unit tests: bit-identical to one-row calls at 2–16 rows, bf16 and fp16, on both
     passes at every block count, with QSA masks and in every layout;
   - for the record, `rms_rel` against MLX's multi-row SDPA (the call a non-row-stable
     verify makes): 0 at 2–4 rows; at 5–16 rows, where MLX takes its composed fallback,
     4.0–5.0e-3 in bf16 and 5.0–6.5e-4 in fp16;
   - natural text: verify forwards of 2–16 rows over the README from 200, 1,000, 6,144 and
     12,288 tokens. 940 of 940 rows were bit-identical on M5 (bf16) and on M2 (fp16):
     KL 0, top-1 agreement 100%, next-token accuracy equal;
   - `mtplx-rs parity` on M5, with `stock.env` and `gdn-recurrence.env` sourced: MTP3
     (acceptance 60.3%) and block-8 (70.8%) with the lane were identical to Python's
     references in all 6 ledger cases (4K to 22.5K included), and to the lane-off runs;
   - `mtplx-rs concurrency` (MTP3, the lane on): 6 of 6 requests got their solo tokens.

   Speed, MP-M5, 2026-12-13 21:46–21:56. Production was idle, with one test copy
   (keepalive off, wired limit 1 byte, MLX limit 50 GB) and 1-minute load averages of
   4–11.

   SDPA microbench, ten layers chained as a forward runs them (each layer's output is the
   next one's query), first quartile of 30 rounds, µs. Chained, bf16 and fp16 agree
   within 5%.
   "Masked" rows each have QSA-like masks (512 four-key blocks plus the open tail):

   | rows, keys | lane | item 6's groups | lane − groups |
   |---|---|---|---|
   | 3, 1,021 (one-pass) | 816 | 675 | +0.14 ms |
   | 5, 2,043 | 844 | 1,102 | −0.26 ms |
   | 8, 2,040 | 1,248 | 1,459 | −0.21 ms |
   | 16, 2,032 | 4,367 | 2,967 | +1.40 ms |
   | 8, 8,184 | 3,143 | 3,546 | −0.40 ms |
   | 8, 4,100, masked | 1,798 | 1,647 | +0.15 ms |
   | 8, 8,184, masked | 2,446 | 2,144 | +0.30 ms |

   Greedy verify forward (`verify_step_timing`). Each row count starts from a fresh
   prefill, and the arms alternate. The table gives the median of 34 paired differences
   (groups minus lane, ms; positive means the lane is faster), with how often the lane
   was faster. A forward takes 19–36 ms:

   | rows | 300 | 1,500 | 1,960 | 4,100 (QSA masks) | 8,100 (QSA masks) |
   |---|---|---|---|---|---|
   | 3 | +0.26 (24/34) | +0.30 (28/34) | +0.37 (32/34) | +0.17 (21/34) | +0.08 (20/34) |
   | 5 | −0.21 (14/34) | −0.36 (11/34) | −0.11 (13/34) | −0.55 (5/34) | −0.22 (10/34) |
   | 8 | +0.17 (22/34) | +0.23 (23/34) | +0.25 (26/34) | −0.14 (11/34) | −0.40 (7/34) |

   `bench_port_fixes.py`, decode ms per token, medians of 3 interleaved rounds (ranges in
   brackets). Every run's text was the same in all four variants. The long prompt decodes
   past QSA's dense limit, so its verify rows carry masks:

   | ms per token | short (61-token prompt, 256 tokens) | long (2,096-token prompt, 256 tokens) |
   |---|---|---|
   | MTP3, lane off | 11.77 (11.49–11.90) | 10.90 (10.71–10.94) |
   | MTP3, lane on | 11.57 (11.53–11.65), −1.7% | 10.64 (10.59–10.74), −2.4% |
   | Block-8, lane off | 10.67 (10.65–10.68) | 9.45 (9.42–9.46) |
   | Block-8, lane on | 10.48 (10.48–10.53), −1.8% | 9.59 (9.50–9.82), +1.5% |

   The estimate does not hold on M5. MLX's 2-pass kernel already runs a KV head's GQA
   query heads in one threadgroup, so a K/V block was already loaded once per head group
   for each row. The lane adds only sharing across rows, and fewer launches. Under QSA's
   masks each row reads a different quarter of the keys, and the lane's 1,024-thread
   groups lose to MLX's 256-thread ones. At 16 rows (four vectors per simdgroup) the lane
   is slower even without masks.

   MP-M2 (M2 Max, fp16 Quality pack, at `513fd180`, production paused; logs in
   `m2-tests/pause2c/` of the shared notes):
   - Natural text: 940 of 940 rows bit-identical, KL 0. The lane made 7,400 calls with
     0 fallbacks and passed 31 proofs.
   - Microbench, fp16, layers evaluated together, µs. Without masks the lane beats the
     groups at 8 rows: 1,926 against 2,643 at 2,040 keys, and 5,507 against 6,526 at
     8,184. With masks at 8,184 keys the groups win: 2,461 against 3,238 at 5 rows, and
     3,753 against 4,382 at 8 rows.
   - Verify forward, paired gain at 8 rows (a forward takes 56–66 ms): +0.95 ms at 300
     keys, +0.84 at 1,500, +0.57 at 1,960, −0.20 at 4,100 and −0.60 at 8,100. At 3 rows
     the gain is within ±0.2 past 300 keys, and at 5 rows −0.1 to −0.4.
   - End to end, decode ms per token, lane off → on, medians of 3 rounds, tokens identical:

     | | short | 2K | 8K | 22.5K |
     |---|---|---|---|---|
     | MTP3 | 21.16 → 20.99 | 20.62 → 20.77 | 21.17 → 21.31 | 22.79 → 23.01 |
     | Block-8 | 20.38 → 20.28 | 22.21 → 22.25 | 23.28 → 23.46 | 25.08 → 25.73 |

     That is no gain on M2, and block-8 at 22.5K is 2.6% slower.

   The lane stays off by default. End to end on M5 it was faster only for MTP3 (about 2%,
   in overlapping ranges) and for block-8 on the short prompt. It was slower for block-8
   under QSA's masks, on both Macs, and showed no gain on M2. A lane limited to the shapes it wins (verify rows of 4 or fewer, or rows
   without masks) needs its own end-to-end check before it could default on.

   MLX 0.32.4 changes `sdpa_vector.h` (97 diff lines against 0.32.2). The `mlx-rs` pin
   `553f4adc` still builds 0.32.2. A move to 0.32.4 needs the copied kernels resynced
   against its `sdpa_vector.h` before their proofs can hold; until then a failing proof
   leaves each shape on item 6's groups.
9. **`mask="causal"` SDPA**, plus Python's pad16 rule for 5–15 verify rows on NAX. This is
   MLX's NAX attention kernel: prefill attention 1.5–2.6× faster on M5, rms_rel 4e-3.
   - Python's Qwen4 path also uses a mask array, so this changes both runtimes.
   - It is a switch in `attention.rs`, not a kernel to port.
   - On M2 `causal` is bit-identical. It was faster at 3 rows, and slower at 8 rows and
     at prefill widths.

   Built on `feat/rust-port-causal-mask`, off by default (2026-12-12):
   - `MTPLX_QWEN4_CAUSAL_SDPA` (`causal.rs`) lets dense attention of several rows take
     `causal` where the study measured it faster: from 5 rows on a GPU with tensor units,
     at 2 to 4 rows on others. The tensor-unit answer is glue's route gate
     `mtplx_mlx::tensor_units()`, so `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` takes the other
     rule. Between 5 and 15 rows on M5 the queries are left-padded to 16 rows under
     Python's guards and its `MTPLX_QWEN4_SDPA_PAD16` switch.
   - The arm in `attend` comes after QSA's selection arms and the row-stable verify, so
     neither mask is replaced (`causal_leaves_selection_and_row_stable_masks_alone`). It
     keeps the array unless the keys are exactly the rows' history.
   - `mtplx-rs kl` runs both arms on one loaded model. The stock arm decodes greedily and
     the causal arm is fed its tokens; each step reports KL(stock ‖ causal) over the
     vocabulary and whether the argmaxes agree, and `--time-repeats` times each arm's
     first token per prefill chunk. It sets MLX's wired limit to 0 itself: both engines
     read `MTPLX_WIRED_LIMIT_BYTES=0` as unset and wire their default, 60% of the RAM, so
     test copies now set it to 1.

   Findings:
   - Python's production reaches neither `causal` nor pad16 for Qwen4. Its `Attention`
     opts out of attention_split (`_mtplx_generic_sdpa_rewrites_unsupported`), so
     `prefill_attention_nax` never hooks it. Its dense exit passes the boolean array to
     `_sdpa_causal_maybe_pad16`, which pads only the string `"causal"`. Turning the switch
     on therefore moves the port off Python's tokens on M5.
   - MLX 0.32.2 serves `causal` at head dim 256 with its NAX kernel only from 1,024 query
     rows. Below that both spellings take the same kernels and give the same bits,
     unpadded.
   - `causal` can only replace `Selection::Dense`, which QSA ends at about 2,051 tokens.
     A prompt up to 2K takes it on every chunk. A 4K–22.5K prompt takes it on its first
     2,048-row chunk only, and QSA's mask stays on the rest. The gain lands at 1–2K
     tokens.
   - Greedy verify runs under `RowStable`, one row per call, so pad16 reaches only
     sampling verify, `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` and stock batching.

   Gates:
   - fmt; clippy `-D warnings -D clippy::pedantic` clean, nursery 239 warnings as on
     `f148cb0b`; `cargo test --workspace` 293 passed, 0 failed.
   - Unit, M5, bf16 (fp16 in brackets): `causal` gives the array's bits at 3, 4, 8, 64
     and 512 rows; at 2,048 rows rms_rel is 3.9e-3 (5.9e-4). pad16 at 5, 8 and 15 rows is
     within 1e-4. On MP-M2, at unit level with the same MLX build and no model, every
     shape is bit-identical, padded ones too.
   - KL on M5, Quality pack, 64 steps a case (the 22.5K case under a 56 GB memory cap,
     the rest under MLX's default limit). The stock arm's tokens equal the Python
     references wherever one exists.

     | case | prompt tokens | KL mean | KL max | argmax agree | first flip (stock margin) |
     |---|---:|---:|---:|---:|---|
     | single-user | 34 | 0 | 0 | 64/64 | none |
     | system-and-user | 44 | 0 | 0 | 49/49 | none |
     | code-question | 45 | 0 | 0 | 64/64 | none |
     | ledger-1536 | 1,565 | 1.12e-3 | 6.47e-2 | 64/64 | none |
     | ledger-2000 | 2,034 | 1.46e-3 | 6.29e-2 | 62/64 | step 6 (0.5) |
     | ledger-4096 | 4,131 | 4.38e-4 | 1.40e-2 | 64/64 | none |
     | ledger-8192 | 8,224 | 1.98e-3 | 3.66e-2 | 63/64 | step 16 (0.125) |
     | ledger-22528 | 22,577 | 2.11e-3 | 6.27e-2 | 63/64 | step 5 (0, a tie) |

   - Greedy parity with the switch on, against the stock references: the short cases
     are 3 of 3 identical in one-token, MTP3 and block-8 decoding. Of the long cases, 4K
     is identical, 8K parts at token 16 and 22.5K at token 5, the same in all three
     modes: the near-tie flips kl found. MTP3 and block-8 give the causal one-token run's
     tokens, 3 of 3, so speculation stays exact within the arm.
   - Concurrency with the switch on: one-token and MTP3, each 40 of 40 requests got
     their solo tokens.

   Speed on M5, bf16, one layer's SDPA at the pack's 16 query and 2 KV heads of 256 (min
   µs per evaluated call, `causal::tests::sdpa_timing`):

   | rows at offset | array | `causal` | pad16 |
   |---|---:|---:|---:|
   | 3 at 1,021 | 276 | 250 | |
   | 8 at 2,040 | 586 | 583 | 474 |
   | 8 at 8,184 | 494 | 505 | 393 |
   | 34 at 0 | 160 | 161 | |
   | 512 at 0 | 259 | 257 | |
   | 1,024 at 0 | 575 | 436 | |
   | 1,536 at 0 | 1,265 | 700 | |
   | 2,048 at 0 | 2,264 | 1,048 | |
   | 2,048 at 8,192 | 11,043 | 7,237 | |
   | 4,096 at 0 | 8,783 | 3,370 | |

   A 2,048-row chunk at offset 0 spends about 12 ms less in attention over the 10
   attention layers. The rows at offset 8,192 are never reached in the port, since QSA's
   mask takes them. pad16 saves about 0.1 ms a layer at 8 verify rows.

   First token on M5 (`mtplx-rs kl --time-repeats`: engine chunking with its PLE
   lookahead, MLX's default memory limit, nothing wired; medians, with the first
   chunk's milliseconds):

   | case | repeats | stock | causal | first chunk |
   |---|---:|---:|---:|---|
   | short (34–45 tokens) | 3 | 81–91 ms | same | same |
   | ledger-1536 | 3 | 0.458 s | 0.451 s | 441 → 435 |
   | ledger-2000 | 3 | 0.578 s | 0.562 s | 561 → 546 |
   | ledger-4096 | 3 | 1.347 s | 1.319 s | within noise |
   | ledger-8192 | 5 | 2.575 s | 2.570 s | within noise |
   | ledger-22528 | 5 | 8.829 s | 8.834 s | within noise |

   At 4K–22.5K only the first chunk changes, about −12 ms, inside the ±20–30 ms between
   repeats. A 22.5K run under a 56 GB cap drifted from 7.7 to 10.6 s across repeats
   whichever arm ran, so it is not used for time.

   The user kept it off by default (2026-12-13); `MTPLX_QWEN4_CAUSAL_SDPA=1` turns it on.
   As measured, it would not pass the gate either: the 2K case's top-1 agreement on the
   dense first chunk is 62 of 64 (96.9%), under the 98.5% that the first-chunk rule of
   "The KL gate past the first chunk" asks.

   On its merge into `feat/rust-dioxus-port` (`04a5ec22`, with `chore/rust-port-mlx-rpath`
   at `d28d3e1d` as `025c6b4d`; MP-M5, Quality pack, 2026-12-13 07:20–07:24, production
   idle, one test copy, `MTPLX_GPU_KEEPALIVE=0 MTPLX_WIRED_LIMIT_BYTES=1`, the
   engine-handle runs also with `MTPLX_MEMORY_LIMIT_BYTES=56000000000`):
   - `attend` keeps row-stable's grouped arm first and takes this arm after it;
   - fmt, pedantic clippy and 307 workspace tests pass;
   - `env -i mtplx-rs --help` starts, its rpath pointing at mlx-sys's library directory;
   - with `tools/parity/stock.env` sourced, parity is identical on the long cases and the
     short ones in one-token, MTP3 (acceptance 40.0%) and block-8 (24.7%) decoding;
   - concurrency on the full mixed set, 22.5K included, gave every request its solo
     tokens in one-token and MTP3 decoding and with the session bank;
   - a streamed 22.5K-token chat completed in all six runs (first token 7.5–8.2 s cold,
     0.04–0.06 s on the bank's warm repeat);
   - the live contract matched 30 of 30 and the admin check passed 7 of 7.

10. **Exact decode fusions (`all+`, study §5 rows 5–8, with row 11's compiled router).**
    Plain mlx-rs rewrites with no custom kernel, which cut the stock step's launches by
    a third (3,525 to 2,393):
    - hyper-connections: the concat, fold4 (the /4 folded into the down weights) and a
      compiled read and write;
    - attention: a RoPE table, compiled q/k prep and gate epilogue, and a q‖k‖v concat;
    - GDN: the `in_proj` concat, compiled glue, and the gated norm with an AOT sigmoid;
    - MoE: a compiled router, a router‖shared-gate concat, and the mean fold.

    Together, on the study's trunk on M5 bf16, a step went from 14.21 to 12.92 ms at
    ctx 1K (+10% tok/s) and from 15.62 to 13.63 ms at 8K (+15%), and verify rows 3 and 8
    ran 8% and 5% faster. None is in the port at `c0b20243`: `gdn.rs` runs `in_proj_qkv`
    on its own, attention computes cos and sin at every call and projects q, k and v
    separately, and `hyper.rs` has no fold or compiled read. Rows 3 and 4 of the study
    (one `async_eval` a step, the step-grown KV cache) are already in.
    - Logits were bit-identical at rows 1, 3 and 8 on M5 bf16 in every run. On M5 the
      gate is therefore that identity check, with no KL gate, and the item can land ahead
      of the gated items.
    - Identity depends on the GPU, the dtype and the row count (study §3). On M2 bf16
      the `in_proj` concat is not exact at 8 rows; in fp16 neither fold4 nor the fused
      gated-norm sigmoid is. Each fusion gets its own switch and an identity gate per
      (GPU, dtype, rows), and M2's FP16 pack takes the study's fp16 list. For strict
      parity the three standalone sigmoids (hyper-connection mix, attention gate, GDN z
      gate) stay their own launches (study §6).
    - The study measured its trunk against stock MLX. The port's own gain is measured
      when the item lands.

    **Landed on `feat/rust-port-glue-fusions` (2026-12-13).** All four groups are in
    `crates/mtplx-qwen4` (`glue.rs` and the layers), with the three `all+` pieces: q‖k‖v,
    router‖shared gate‖shared up (`shared_expert_gate` is `[1, 2048]` and stays apart), and
    the HC mean fold (norm weight ×0.25, so the read's sum over the streams is the stock
    mean). The compiled functions go through `cached_compile!`, and the three standalone
    sigmoids stay their own launches.
    - Switches: `MTPLX_QWEN4_EXACT_HC_GLUE`, `_GDN_GLUE`, `_ATTN_GLUE` and `_MOE_GLUE`.
      The MoE group was later split into two pieces, `_MOE_JOIN_GLUE` and
      `_MOE_RENORM_GLUE`, with `_MOE_GLUE` as their shared switch (below).
      `1` turns a group on and `0` turns it off. Unset follows `Glue::measured`: on only
      for bf16 weights on a GPU with tensor units (MLX's NAX rule, in
      `mtplx_mlx::tensor_unit_hardware`), and there every group except MoE's, which was
      measured slower (below). `parity` prints the set (`exact glue: hc gdn attn` by
      default on M5; `hc gdn attn moe-renorm` since the MoE split).
      - M2 Max with fp16 weights (MLX architecture `applegpu_g14s`): every group on by
        default, all five, since 2026-12-13. The MP-M2 tests at `6b984dda` measured it
        on the Quality pack in fp16 against Python's production overlay.
        - Each group alone, and all five, gave Python's stock tokens in one-token, MTP3
          and block 8.
        - All five decoded 3.4–4.9% faster than none, about 1 ms per token. That put
          Rust's one-token decode 2.4–5.3% ahead of Python's on every prompt.
        - The join was not timed apart from the renorm on M2, so it stays in the set
          that was measured.
        - Other M1–M4 GPUs and dtypes keep the stock step until measured.
        - The table keys on `mtplx_mlx::gpu_architecture`.
        - Checked on MP-M2 at `e7c99f92` (pause 2e, 2026-12-14), against Python's stock
          references, `stock.env` sourced, no glue switch set:
          - the read returns `applegpu_g14s`, and the default logs `exact glue: hc gdn
            attn moe-join moe-renorm`;
          - Quality fp16: short 10 of 10 and long 3 of 3 identical, the same tokens
            as the all-five run at `6b984dda`;
          - production's 5g64 pack takes the fp16 default too: one-token short 10 of 10
            and long 3 of 3, block 4 short 10 of 10 and long 3 of 3 (acceptance 80.4%
            long), against Python references recorded fresh for it.
    - Unit tests: each group is bit-identical to its stock spelling on the Quality pack's
      shapes, at 1, 3, 4, 8 and 16 rows, in lanes, plain and row-stable.
    - Joins: a joined projection runs as one call at one row and under `RowStable`, which
      covers every verify forward. Otherwise each part runs on its slice of the joined
      weight. A probe on M5 found an unguarded join equal to its parts at 1, 3, 8 and 9
      rows, and different from 16 rows (GDN and attention) and from 64 rows (router).
    - Real model, M5, Quality pack, binary `edf01d34`. The later commits move the NAX
      detector into `mtplx-mlx` and turn MoE's default off. The leave-one-out runs below
      cover that default, and their outputs were identical too.
      - Parity, glue on vs off: short 10 of 10 and long 3 of 3 (4K, 8K and 22K prompts, 64
        tokens) are identical for one-token, MTP3 and block-8. Glue on also matches Python
        (3 of 3 short, 3 of 3 long).
      - Concurrency: AR 4 of 4, MTP3 4 of 4, batched 40 of 40 and batched MTP3 40 of 40
        requests got their solo tokens. The last three ran under
        `MTPLX_MEMORY_LIMIT_BYTES=56000000000`.
    - Decode ms/token on M5 bf16, measured with the section 7 harness. Each cell is the
      median of 5 interleaved rounds with the order rotated. Every arm ran with
      `MTPLX_WIRED_LIMIT_BYTES=1 MTPLX_GPU_KEEPALIVE=0` and no memory cap. Outputs were
      identical across arms in every round. A round is void if the 1-minute load went
      over 8 before or after any arm; none of these five did (peak 7.2).

      | arm | ctx 1K | ctx 8K | short prompt (61 tokens) |
      |---|---|---|---|
      | glue off | 16.32 | 17.16 | 16.33 |
      | hc only | 15.79 (3.3% faster) | 16.72 (2.6% faster) | 15.60 (4.5% faster) |
      | gdn only | 15.88 (2.7% faster) | 16.69 (2.7% faster) | 15.77 (3.5% faster) |
      | attn only | 16.20 (0.7% faster) | 17.14 (0.2% faster) | 16.09 (1.5% faster) |
      | moe only | 16.60 (1.7% slower) | 17.51 (2.0% slower) | 16.43 (0.6% slower) |
      | all on | **14.95 (8.4% faster)** | **15.92 (7.2% faster)** | **14.87 (9.0% faster)** |

      With everything on, decode goes from 61.3 to 66.9 tok/s at ctx 1K (+9.2%) and from
      58.3 to 62.8 at 8K (+7.8%). The groups don't add up: alone they give about 5%, and
      together 8.4%. MoE alone was slower in every round at every length.
    - Leave-one-out (all on against all on with one group off), same harness and
      settings. Each cell is the median of 4 kept rounds; a fifth was void (load 8.73).

      | arm | ctx 1K | ctx 8K | short prompt |
      |---|---|---|---|
      | all on | 15.06 | 15.87 | 14.88 |
      | minus hc | 15.87 (5.3% slower) | 16.80 (5.8% slower) | 15.66 (5.3% slower) |
      | minus gdn | 15.55 (3.2% slower) | 16.53 (4.2% slower) | 15.57 (4.7% slower) |
      | minus attn | 15.11 (0.3% slower) | 16.05 (1.1% slower) | 14.91 (0.2% slower) |
      | minus moe | **14.74 (2.1% faster)** | **15.71 (1.0% faster)** | **14.64 (1.6% faster)** |

      HC, GDN and attention each help inside the full set. MoE costs time there as well
      as alone: dropping it was faster in 11 of 12 paired runs. So the MoE group defaults
      off on M5 bf16 (`1ca8575c`), and `MTPLX_QWEN4_EXACT_MOE_GLUE=1` still turns it on.
      The default set measured 14.74 ms at ctx 1K (67.8 tok/s) and 15.71 at 8K. Against
      the five-round glue-off medians, from another window, that is about 9.6% and 8.4%
      faster.
    - **MoE split (2026-12-13, branch `feat/rust-port-moe-glue-split`).** The MoE group is
      now two fusion groups with their own switches:
      - the router‖`shared_expert.gate_proj`‖`shared_expert.up_proj` join, `moe-join`,
        `MTPLX_QWEN4_EXACT_MOE_JOIN_GLUE`;
      - the compiled router renorm, `moe-renorm`, `MTPLX_QWEN4_EXACT_MOE_RENORM_GLUE`.

      `MTPLX_QWEN4_EXACT_MOE_GLUE` still sets both pieces, and a piece's own switch
      overrides it (`Glue::switched`). Unit tests show each piece alone is bit-identical
      to the stock block at every decode call shape, plain and row-stable.

      Timing used the same harness and settings as above: M5, Quality pack,
      `MTPLX_WIRED_LIMIT_BYTES=1 MTPLX_GPU_KEEPALIVE=0` on every arm, one copy at a time,
      the order rotated each round, and a round void if the 1-minute load went over 8.
      The binary was `64b459a3`, from `32c315dd`, with each arm's switches set explicitly.
      Base is every group on but MoE, the default before this split. Rust outputs were
      identical across all arms in every kept round.

      Each cell gives the arm's median ms/token, then the paired median difference
      against base in the same round, then how many of those paired runs were faster.
      Per-round drift (up to about 0.5 ms) is as large as these effects, so the paired
      difference is the statistic to read.

      Three arms, 5 kept rounds of 6 (round 3 void, load 9.31):

      | arm | ctx 1K | ctx 8K | short prompt (61 tokens) |
      |---|---|---|---|
      | base (all on but MoE) | 15.05 | 15.91 | 14.94 |
      | + join | 14.97, +0.9%, 2/5 | 15.96, +0.1%, 2/5 | 15.10, −0.1%, 3/5 |
      | + renorm | 15.00, −0.3%, 3/5 | 16.02, −0.7%, 3/5 | 14.79, −1.3%, 4/5 |

      The "both" arm (the earlier whole MoE group), 3 kept rounds with the order fully
      rotated:

      | arm | ctx 1K | ctx 8K | short prompt |
      |---|---|---|---|
      | base | 15.01 | 15.98 | 14.88 |
      | + renorm | 14.89, −0.9%, 2/3 | 15.79, −1.2%, 2/3 | 14.77, −0.7%, 2/3 |
      | + join + renorm | 15.05, +0.3%, 0/3 | 15.99, −0.4%, 2/3 | 14.86, +0.3%, 1/3 |
      | both against + renorm | +1.4%, 0/3 faster | +0.7%, 1/3 | +0.4%, 1/3 |

      Before and after, per piece:

      | piece | before (base) → after (base + piece), paired median | default on M5 bf16 |
      |---|---|---|
      | renorm | 1K 15.02 → 14.96 (−0.6%), 8K 15.95 → 15.96 (−0.8%), short 14.91 → 14.78 (−1.0%); 8 rounds, faster in 16 of 24 paired runs | **on** |
      | join | 1K 15.04 → 14.97 (+0.9%), 8K 15.91 → 15.96 (+0.1%), short 14.94 → 15.10 (−0.1%); 5 rounds, faster in 7 of 15 | off |

      - The compiled renorm alone is a small gain: about 0.6–1.0% by paired median, and
        −0.5%, −0.2% and −0.9% by paired mean. It won 5 of 8 rounds. That leans faster but
        is not decisive (a one-sided sign test over the 24 runs gives p ≈ 0.08). It
        defaults on (`Glue::measured`), and `MTPLX_QWEN4_EXACT_MOE_RENORM_GLUE=0` turns it
        off.
      - The join alone neither helps nor costs measurably, so it defaults off.
      - With both on, the renorm's gain is gone: both was 0.4–1.4% slower than the renorm
        alone and level with base (−0.4% to +0.3%). The earlier leave-one-out MoE loss
        (1.0–2.1%) therefore mostly comes from the two pieces together; the join erases
        the renorm's gain. On this base it is smaller: relative to base, both is now
        about level. Base has changed since then: row-stable verify, the causal mask and
        the QSA lanes have merged.
      - Lint and tests on the branch: `cargo fmt --all`, `clippy --workspace --all-targets
        -D warnings -D clippy::pedantic` are clean; `cargo test --workspace` gives 330
        passed, 1 ignored. The raw rounds, scripts and aggregation are in the shared notes
        folder, under `moe-split-timing/`.
      - **Merge** (2026-12-13). The split merged into `feat/rust-dioxus-port` as
        `a4407c18`, and items 1 and 2's GDN lanes merged right after it (`2d3fad86`).
        One MP-M5 window, beside production, covered both: 14:16–14:20, lock released
        14:19:57, lowest free 34.7 GiB. Load was 5.2–7.6, so it is not a timing.
        - 343 tests passed, 1 ignored.
        - Every parity run logged `exact glue: hc gdn attn moe-renorm`. With
          `stock.env` the long, short, MTP3 (40.0%) and block-8 (24.7%) cases were
          identical to Python's stock.
        - Concurrency (one-token, MTP3, and the session bank) gave every request its
          solo tokens.
        - The four streamed 22.5K runs finished, first token 5.9–6.0 s cold and
          0.04–0.06 s warm.
        - The live contract matched 30 of 30, and admin passed 7 of 7.
    - Follow-ups:
      - Allow unguarded joins up to 8 rows on M5, where the probe found them exact.
      - Done (2026-12-13, `8e008cf9`): with the mlx-rs pin at `553f4adc`,
        `tensor_unit_hardware` calls `mlx_rs::metal::is_nax_available()`, which also
        checks that the linked MLX has its NAX kernels. The port's copy of the parser is
        gone.
    - Lint: `cargo fmt --all` and `clippy --workspace --all-targets -D warnings -D
      clippy::pedantic` are clean. Nursery flags nothing on the changed lines; the 256
      nursery warnings elsewhere in the workspace were there before and are left.
      `cargo test --workspace`: 266 passed at `1ca8575c` (265 at `edf01d34`).
    - On its merge into `feat/rust-dioxus-port` (`99846ac4`, then row-stable's medians as
      `c58b38d7` and item 7's lanes as `d863c3af`; MP-M5, Quality pack, 2026-12-13
      07:58–08:01, production idle, one test copy, `MTPLX_GPU_KEEPALIVE=0
      MTPLX_WIRED_LIMIT_BYTES=1`, the engine-handle runs also with
      `MTPLX_MEMORY_LIMIT_BYTES=56000000000`):
      - fmt, pedantic clippy and 327 workspace tests pass (1 ignored);
      - `tools/parity/stock.env` sets no glue switch, and each parity run logged `exact
        glue: hc gdn attn`. With it sourced, parity is identical to Python's stock on the
        long cases and the short ones in one-token, MTP3 (acceptance 40.0%) and block-8
        (24.7%) decoding;
      - with the shipped defaults (glue and item 7's lanes on), concurrency on the full
        mixed set, 22.5K included, gave every request its solo tokens in one-token and
        MTP3 decoding and with the session bank;
      - a streamed 22.5K-token chat completed in all six runs (first token 6.1–6.9 s
        cold and 0.05–0.07 s on the bank's warm repeat, at a load average of 8.8–10.6,
        so not a timing);
      - the live contract matched 30 of 30 and the admin check passed 7 of 7.
11. **`quantized_matmul` at 6–12 rows padded to 16** (study row 14). At those widths M5
    runs a slow batched-qmv path: the vocabulary projection at 8 rows went from 1.95 to
    1.47 ms, and the `in_proj` concat at 9–12 rows 40–70 µs faster. It is class C (qmm
    and qmv round differently), so its gate is the KL and greedy check, as for items 8
    and 9.

    Built on `feat/rust-port-qmm-pad16` (2026-12-13), **off by default**: an opt-in
    switch. On M5 it slows block-8 decoding where it reaches, it cannot reach MTP3, and
    past the first chunk its next-token accuracy is one token under stock's.
    - `MTPLX_QMM_PAD16` (`mtplx-mlx/src/qmm_pad.rs`) pads a stock `quantized_matmul` of 6
      to 12 rows with zero rows to 16, runs it, and keeps the first rows.
      `QuantizedLinear::matmul` asks it first. It acts where MLX 0.32.2's
      `get_qmv_batch_limit(K, N)` puts the rows on `qmv_wide` and 16 rows on `qmm`: on a GPU
      with tensor units (`mtplx_mlx::tensor_units()`), generation 17 or later, a limit of 16
      or less, and K above 128 (`qmv_quad` takes K of 64 and 128). On M5 that is 13 where K
      or N is above 4,096, so it pads only the wide projections. On the two-die `d` class it
      follows MLX's table for that class (12). `QmmPad16::force` sets it for one thread;
      `padded_calls()` counts the calls it padded.
    - It leaves every row-stable forward alone (greedy verify runs one-row arithmetic), the
      one-row decode, and every projection whose limit is above 16.
    - Where it reaches with the shipped defaults, on M5 with the Quality pack:
      - the trunk's attention `q_proj` with its gate and GDN `in_proj_qkv` (N 8,192) in a
        prefill forward of 6 to 12 rows: a short prompt of that length, or a chunk's tail
        or a warm suffix of that width;
      - block-8's drafter: `lm_head` on 7 rows in `block_propose`, the drafter's gate/up
        (N 6,144) and down (K 6,144) at 8 rows in each of 5 layers, and its `fc`
        (K 10,240) at 6 to 8 rows when it observes. These change drafts, not the greedy
        tokens.
      - Not MTP3: verify is row-stable, decode is one row, and the MTP head runs 1 to 3
        rows. Not `in_proj_z`, `o_proj`/`out_proj`, the drafter's q/o, k/v, the shared
        expert or the router: their limit is 25 or more.
      - None of the parity cases reaches it in the trunk: the short prompts are 34 to 45
        tokens, and the long cases' tails are 31 to 48 rows.
    - `tools/parity/stock.env` sets `MTPLX_QMM_PAD16=0`; Python never pads
      `quantized_matmul`.

    Gates:
    - fmt; clippy `-D warnings -D clippy::pedantic` clean; `cargo test --workspace` 362
      passed, 0 failed (on the merge of `53bd7292`).
    - Unit, M5 (7 tests): a padded call equals a hand-padded 16-row call bit for bit in both
      leading layouts; the forward pads exactly where the rule says, within max|y|/64 of
      the plain call, and elsewhere gives the plain call's bits; row-stable rows are never
      padded; the architecture table and switch values.
    - MP-M2 (M2 Max, `applegpu_g14s`, the MP-M2 test session, `f26c96c9`): the 7 tests
      pass and the rule pads nothing. MLX gives generation 13 and 14 a limit of 6 on wide
      shapes, so 6 to 12 rows already run `qmm` there. Forced padding never won: in fp16
      +0.3% to +25% at 6 to 13 rows (0 of 63 rows faster), in bf16 −0.4% to +33%; even
      `in_proj_z` and `o_proj` at 6 to 9 rows, which run `qmv`, got slower (`o_proj` at 6
      rows 0.200 → 0.250 ms). M2 needs no rule of its own.

    Correctness on MP-M5 (Quality pack, binaries of `f04b936e`, 2026-12-13 23:40 to
    2026-12-14 00:05):
    - Greedy parity with the switch on, against the stock references: the short cases 3 of
      3 identical in one-token, MTP3 and block-8 decoding; the long cases (4K, 8K, 22.5K)
      3 of 3 identical in one-token. Block-8 with the switch off: 3 of 3. Block-8's
      acceptance went from 192 of 776 drafts (24.7%) off to 191 of 783 (24.4%) on: the
      drafts move, the tokens do not.
    - The noise-floor gate past the first chunk. QSA's KL harness (item 7) ran on nat-8k
      cut at 6,152 tokens (3 × 2,048 + 8) and nat-22k at 12,299 (6 × 2,048 + 11), so the
      lane serves the 8- and 11-row tail chunks: 40 padded calls a prompt, `q_proj` or
      `in_proj_qkv` in each of the 40 layers. 12,348 teacher-forced positions, MLX's
      buffer cache capped at 2 GiB. Stock accumulates these calls in float32 and rounds
      once to bf16, so the floor is a ±2^-20 nudge to stock's float32 result on exactly
      the lane's calls (a scratch build). Stock against itself gave KL 0 and 100% top-1.

      | arm, against stock | mean KL | top-1 | next-token accuracy on the text |
      |---|---|---|---|
      | lane | 9.839e-3 | 96.28% | 75.89% (9,371) |
      | nudge + | 9.353e-3 | 96.31% | 75.91% (9,373) |
      | nudge − | 1.008e-2 | 96.26% | 75.74% (9,352) |
      | stock | — | — | 75.90% (9,372) |

      - Mean KL: 1.05× the plus floor and 0.98× the minus floor (the gate allows 1.5×).
        Top-1: 0.02 points under the plus floor and 0.02 over the minus floor. Both pass.
      - Next-token accuracy: one token under stock's, so "no lower than stock's" fails
        as written. It is not one flip. Against stock, by bucket of positions after the
        prefix:

        | prompt (positions) | [0,64) | [64,512) | [512,2048) | [2048,end) | total |
        |---|---:|---:|---:|---:|---:|
        | nat-8k at 6,152 (2,071) | −1 | 0 | +2 | 0 | +1 |
        | nat-22k at 12,299 (10,277) | 0 | +1 | −7 | +4 | −2 |

        Top-1 differs from stock at 459 positions (61 and 398), the only places where
        rightness can change; the harness counts by bucket, not by position. The floors'
        own totals move +1 and −20 from stock's.
    - The short prompt: nat-8k's first 12 tokens in one 12-row forward (40 padded calls),
      then 8,211 teacher-forced positions. Its floor ran first in the timing window
      (00:18–00:23), against the same stock dump.

      | arm, against stock | mean KL | top-1 | next-token accuracy on the text |
      |---|---|---|---|
      | lane | 1.431e-2 | 96.08% | 74.60% (6,125) |
      | nudge + | 1.349e-2 | 96.10% | 74.56% (6,122) |
      | nudge − | 1.370e-2 | 96.07% | 74.51% (6,118) |
      | stock | — | — | 74.47% (6,115) |

      - The lane misses the absolute bounds: mean KL 7.2× the 0.002 allowed, top-1 2.42
        points under 98.5%. The rounding-size nudge on the same 40 calls misses them as
        far (6.7× and 6.9×; 2.40 and 2.43 points). So once 8,192 positions are measured
        after the first chunk, those bounds cannot be met by a lane that only changes
        rounding in it.
      - Against the floor the lane passes: 1.06× and 1.04× its KL, top-1 within 0.02
        points. It gets 10 more of the text's tokens right than stock.

    Speed on MP-M5, bf16, one evaluated call (p25 ms, plain → padded,
    `qmm_pad::tests::timing`, 2026-12-14 00:23):

    | shape | 6 rows | 7 | 8 | 9 | 10 | 11 | 12 |
    |---|---|---|---|---|---|---|---|
    | `lm_head` q8 (K 2,048, N 248,320) | 1.412 → 1.602 | 1.497 → 1.481 | 1.510 → 1.504 | 1.709 → 1.497 | 1.719 → 1.493 | 2.184 → 1.490 | 2.214 → 1.495 |
    | `q_proj` / `in_proj_qkv` q8 (N 8,192) | 0.169 → 0.231 | 0.169 → 0.243 | 0.173 → 0.252 | 0.179 → 0.252 | 0.179 → 0.251 | 0.193 → 0.253 | 0.193 → 0.254 |
    | drafter gate/up q4 (N 6,144) | 0.151 → 0.210 | 0.158 → 0.208 | 0.157 → 0.209 | 0.162 → 0.206 | 0.161 → 0.208 | 0.169 → 0.210 | 0.169 → 0.199 |
    | drafter down q4 (K 6,144) | 0.155 → 0.206 | 0.158 → 0.204 | 0.157 → 0.206 | 0.166 → 0.208 | 0.163 → 0.207 | 0.173 → 0.209 | 0.174 → 0.207 |
    | drafter `fc` q4 (K 10,240) | 0.172 → 0.250 | 0.181 → 0.250 | 0.182 → 0.250 | 0.189 → 0.248 | 0.190 → 0.250 | 0.216 → 0.255 | 0.212 → 0.252 |

    - `lm_head` gains 12–32% at 9 to 12 rows, breaks even at 7 and 8, and loses 13% at 6.
      The study's 8-row gain (1.95 → 1.47 ms) does not reproduce: at 8 rows `qmv_wide` is
      already 1.51 ms here.
    - The 8,192-wide trunk projections lose 31–46% and the drafter's 18–45%. At 13 rows,
      where MLX itself runs `qmm`, the N 8,192 call costs 0.250 ms plain, as much as the
      padded call: for these shapes `qmm` is slower than `qmv_wide`, the pad's own two
      small kernels aside, and MLX's crossover at 13 fits them. fp16 gives the same
      picture.

    End to end on MP-M5 (`scripts/bench/qwen4_port/bench_port_fixes.py`, 5 rounds
    rotating the arm order, a 61-token prompt with 512 tokens out and a 1,548-token
    prompt with 384 out, 2026-12-14 00:23–00:38). Median ms per decoded token; every arm
    gave the same text.

    | arm | short | long | acceptance, short / long |
    |---|---:|---:|---|
    | MTP3, off | 12.760 | 9.844 | 38.8% / 62.5% |
    | MTP3, on | 12.566 | 9.718 | 38.8% / 62.5% |
    | block-8, off | 12.551 | 7.247 | 26.2% / 58.4% |
    | block-8, on | 13.312 (+6.1%) | 7.351 (+1.4%) | 26.2% / 59.4% |

    - Block-8 is slower with the switch on, in 4 of 5 paired rounds on each prompt
      (median +0.81 and +0.16 ms per token).
    - MTP3 cannot reach the lane: none of its calls has 6 to 12 rows, and its acceptance
      with the switch on equals the off arm's to the last digit, where block-8's moved.
      So its 1.3–1.5% is not the lane's; its off arm also had one slow round (14.4 and
      11.1 ms).

    Decision (the integration owner, 2026-12-14): off by default, kept as an opt-in
    switch. It is slower where the shipped defaults reach it, it cannot reach MTP3, and
    the floor gate does not allow next-token accuracy under stock's; a default-on would
    need the user's call on that margin. The pad pays only on `lm_head` at 9 to 12 rows,
    which no shipped path reaches: greedy verify is row-stable, and the drafter's
    `lm_head` runs 7 rows.
12. **The three C++ MLX primitives: `fast::MetalKernel` first (A), a shim only where A
    fails (B).** The user's decision (2026-12-12): "Try A and if not successful then do B."
    - `Qwen4QSASparseGQAPrimitive` (`native_extensions/qsa_kernels/`, 262 lines of C++
      over MLX's steel attention templates) belongs to item 7's QSA lanes. `GateUpSwiGLU`
      (`native_extensions/verify_mlp/gate_up`) and `GdnNormGateOutQMV8`
      (`native_extensions/verify_mlp/gdn_tail`) are verify-path fusions.
    - A: each becomes one or more `fast::MetalKernel` calls from Rust, with the vendored
      MLX 0.32.2 headers in the kernel's header string.
    - B: a thin C++ shim (`crates/mtplx-mlx/shim/`, `extern "C"`, built by `cc`) that
      only subclasses `Primitive` and dispatches. All logic stays in Rust.
    - A fails for a primitive when it cannot be expressed through `metal_kernel` (it
      needs a kernel chosen per shape at eval time, say, or several dispatches with
      scratch buffers that cannot be chained), when it is not bit-identical to Python's
      primitive on the gate, or when it is measurably slower than Python's primitive
      beyond run-to-run spread.
    - This item records, per primitive, the path taken and why.
    - **Recorded (2026-12-12).** A trace first settled which of the three Qwen4-35B-A3B
      runs with production's defaults. Neither Mac's LaunchAgent sets an `MTPLX_` switch.
      Line numbers are production's overlay (`~/.mtplx/overlay-hol/pkg`).
      - `Qwen4QSASparseGQAPrimitive` moved to item 7's track, which records its path. On
        M5, Python's sparse prefill takes the NAX lane. This Steel primitive is the M1–M4
        lane: MP-M2's production runs it past 32,768 history tokens.
      - `GateUpSwiGLU*`: **phase 7; Qwen4 does not run it.** Qwen4's shared expert is a
        `Qwen3NextMLP`, the class `mtplx/native_mlp.py` patches: `SparseMoeBlock`
        (`qwen4_exp.py:2741`) inherits `Qwen3NextSparseMoeBlock`'s constructor. Three gates
        keep it off:
        - `configure_native_mlp` runs for every model (`runtime.py:1181`) but returns
          before patching unless `MTPLX_MLP_CALL_VARIANT` or `MTPLX_NATIVE_MLP_ROWWISE` is
          set.
        - A call is eligible only with 4-bit projections (`native_mlp.py:124`). All three
          Qwen4 packs (Quality, Speed and MP-M2's `Experts5g64-FP16`) store the shared
          expert 8-bit, group 64.
        - Its extension, `mtplx_native_mlp`, is installed on neither Mac: it is not in the
          runtime venv or in either overlay.
      - `GdnNormGateOutQMV8`: **phase 7; Qwen4 does not run it.** The verify capture path
        (`gdn_forward_with_capture`) calls it only under `MTPLX_NATIVE_GDN_TAIL=1`
        (`gdn_capture.py:3146`). Otherwise the path applies `gdn.norm(out, z)`, which for
        Qwen4 is `SigmoidRMSNormGated` (`qwen4_exp.py:947`). The kernel gates with
        Qwen3-Next's SiLU, `gate * sigmoid(gate)`
        (`native_extensions/verify_mlp/gdn_tail/gdn_tail.metal:80`; its stock fallback does
        the same), not Qwen4's `sigmoid(gate)`. Switched on, it would change Qwen4's
        outputs. It ships in the same uninstalled `mtplx_native_mlp`.
      - No primitive needed path B, so no shim exists yet. If one is needed, this track
        creates the single `crates/mtplx-mlx/shim/`, and the QSA and replay tracks add
        their entries to it.
13. **The replay engine: measured, not ported (2026-12-13).** Python's `_engine` replay
    (`MTPLX_NATIVE_ENGINE`, `mtplx/engine/switches.py`) is on wherever its compiled module
    loads, production included. The user's decision (2026-12-12) was to measure first. §7's
    "Replay engine measurement" has the run, and "A Rust replay engine: the design" has the
    design.
    - **What Python's replay buys:** on Python's served path, once a length's programs are
      recorded, it saves 0.69–1.21 ms per token in MTP3 (9–16%) and 0.40–0.57 ms in
      block-8 (6–9%). These are the mean of two rounds run in opposite orders.
      - The first MTP3 request at each length, which records, is 0.44–1.04 ms per token
        slower.
      - One-token decoding has no site. With the engine-on unit first it ran 0.15–1.13 ms
        per token slower; with the engine-off unit first, −0.19 to +0.27 ms. Over both
        orders that is 0.10–0.70 ms (mean 0.29), of which the hooks explain about 0.1 ms.
        Two rounds cannot split the rest between the engine, run order and load.
      - Both rounds ran at load 8 or under (5.2–7.1 and 3.5–7.97). A round at 16.6–21.1
        is not used.
    - **The port's gap to Python is GPU work.** Row-stable `cc06420d`, which has item 6,
      is 59% (MTP3) and 72% (block-8) slower per token than Python with the engine off at
      8K, at equal acceptance.
      - Its GPU works 12 ms longer per block-8 round and 9.5 ms longer per MTP3 round,
        which a replay does not touch.
      - The kernels and fusions of items 7–11 are what close it.
    - **A replay's ceiling** in the port today is the GPU's idle time: 21% of a block-8
      round at 8K, 23% of an MTP3 round and 20% of a one-token step. Python's replay
      recovers about 2 ms a round, 5–6% at the port's round lengths.
    - **The port commits eight to eleven times Python's command buffers,** because it
      keeps MLX's 50 MiB per-buffer rule in decode. Python lifts the rule
      (`mtplx/engine/buffer_limits.py`).
    - **Recommendation: don't port now.**
      1. Port the decode buffer rule and measure it.
      2. Then items 7–11.
      3. Then rerun the harness, and build shape B for the verify and draft rounds only if
         the GPU still idles more than about 10% of a round.

Items 8 and 9 have no Python kernel to match. Their gate is the KL and greedy check
against the stock arm on the parity cases.

**The KL gate past the first chunk** (the user's decision, 2026-12-13). Past the first
2,048-row chunk, no arm can meet `scripts/kld_gate.py`'s absolute bounds (mean KL at most
0.002 nats, top-1 agreement at least 98.5%, over at least 8,192 tokens), a more exact arm
included. On natural text at 8K–22.5K, the stock arm with only its masked SDPA in
float32 sits 0.0102 nats and 96.26% top-1 from stock (item 7). On the parity cases a
rounding-size nudge to stock's GDN keys sits 1.9e-3 to 4.5e-3 nats from stock (items 1
and 2). So the port gates a class C lane this way:
- Short prompts and the dense first chunk: identical tokens, or the absolute bounds
  where the lane changes them.
- Past the first chunk: against a measured noise floor. The text is natural (prose and
  code), with at least 8,192 teacher-forced decode positions after a prefilled prefix
  the lane serves. The lane's mean KL from stock is at most 1.5× the floor's, its top-1
  agreement within 0.25 points of the floor's, and its next-token accuracy on the text
  no lower than stock's. The floor perturbs stock by no more than rounding: float32 for
  the arithmetic the lane replaces, or a nudge of ±2^-20 (both signs) where stock
  already computes in float32.
- Reported beside it: the absolute bounds, the prompt-row KL, and the synthetic ledger
  prompts as a stress case.

`scripts/kld_gate.py` keeps its bounds for Python's own gates.

Item 3 is built in both halves, prefill (`c8a38ea7`) and decode (`c8be05aa`), each
behind its own switch and on by default. §7's cold-gather bench puts the decode hint at
about 10× on a cold gather: 3.68 against 0.37 ms for one step's 16 rows. Items 4 and 5
are built (`42a8b40a`, with `09c8ba4c` and `711445ed`): they take away the fixed costs a
fresh process and an idle server paid, and item 5's live checks passed (2026-12-12). The work
goes on with item 6 and item 10 (exact on M5, so it needs no KL gate there and can land
beside item 6), then items 1, 2, 7–9 and 11. Item 12's primitives land with the lanes
that use them, and item 13's measurements come before any replay port. Live runs follow
the MP-M5 test rules: the load lock, 10 minutes of production idle,
`MTPLX_GPU_KEEPALIVE=0`, `MTPLX_WIRED_LIMIT_BYTES=1` on Rust copies (Python Qwen4 copies leave it
unset and keep `--memory-limit` at or above the weights plus 6 GiB; `=0` falls back to the default
wired limit; item 5), and one test copy at a time. After the merges of phase 4's session bank,
phase 6's routes and the profiling toolkit into `feat/rust-dioxus-port`, parity holds.
On phase 6's merge (`e1994796`), tokens equal the references on the long and short cases
in one-token, MTP3 and block-8 decoding. Under concurrency (one-token, MTP3, and with the
session bank on) every request got its solo tokens (2026-12-12). The profiling merge on
top (`52e43d59`) changes only the PLE bench. Phase 6's live run left two open questions
for the session bank. The first is answered: the engine runs report, clear-session,
clear-all and SSD-archive commands between lanes, and the five admin routes answer from
the bank (`feat/rust-port-bank-admin`, §5f). The second, two chat turns in one named
session both missing the bank, is the inexact-restore work on `feat/rust-port-session-bank`.

### Phase 6 — full UI and API breadth

The Dioxus app replaces `apps/MTPLXApp` and `dashboard/`: model catalog and pull,
start/stop, chat, settings, metrics, thermal. Remaining routes: `/v1/completions`,
`/v1/responses`, `/v1/messages` (+ `count_tokens`), embeddings, rerank, admin, settings,
`/v1/mtplx/*`, metrics stream; tool-call parsers (Qwen XML, Pythonic), reasoning effort,
logprobs; the `mtplx` CLI commands people use (serve, pull, list, settings, doctor).
Parity: route-by-route contract tests against recorded Python responses.

### Phase 7 — the rest, then retiring Python

Other model families (Qwen3.5/3.6 A3B, Laguna, DeepSeek-V4, Inkling, Gemma4 pair),
vision, forge (pack building), benchmarks, thermal/fan control, S-Mode. Also the two C++
verify primitives Qwen4 does not run, `GateUpSwiGLU` (4-bit `Qwen3NextMLP`) and
`GdnNormGateOutQMV8` (a SiLU-gated GDN tail), for the families they fit (phase 5 item
12, A then B, as item 12 defines them). Python is
removed only when every family the user serves has passed its parity phase and phase 8
has recorded its last comparison against Python.

**Scope: Qwen4-35B-A3B only (the user's decision, 2026-12-13).** The user serves only
Qwen4-35B-A3B for now, and will add Qwen4 27B when it is released. Until the user asks for
another family, none is ported, and "every family the user serves" in the rule above means
Qwen4-35B-A3B.
- **The two verify primitives wait.** Neither fits a Qwen4-35B-A3B pack (item 12):
  - `GateUpSwiGLU` needs a 4-bit `Qwen3NextMLP`, and all three packs store the shared
    expert 8-bit.
  - `GdnNormGateOutQMV8` gates with SiLU where Qwen4 gates with a sigmoid.
- **Qwen4 27B, when it lands.** Python builds `DenseMLP` (a plain SwiGLU) for a Qwen4
  config with no experts (`qwen4_exp.py:13548`, `model_type` `qwen4`). `mtplx-qwen4` loads a
  `SparseMoe` in every layer (`model.rs:269`), so a dense pack needs that path first.
- **A scope of the other families was read on 2026-12-13, for when one is added.** It was
  read from the Python fork, the packs' `config.json` and the Hugging Face file listings;
  nothing was pulled or ported. Sizes are repository totals, and peaks come from
  `catalog.json`. "MP-M5" means a test copy fits beside production (49 GB or less).

  | Family | `model_type` | Pack, size, peak | MP-M5 | New beside `mtplx-qwen4` |
  |---|---|---|---|---|
  | Qwen3.5/3.6/3.8 | `qwen3_5`, `qwen3_5_moe` | Qwen3.6-35B-A3B-MTPLX-Optimized-Speed, 21.0 GB, 28 GiB | yes | pre-norm layers and a final norm in place of hyper-connections; GDN q/k `rms_norm` scaling and a SiLU gated norm; a dense MLP; a Jinja prompt. Both primitives fit this family: Qwen3.8-27B-MTPLX-Optimized-Speed has a 4-bit dense MLP and an 8-bit GDN `out_proj`. |
  | Gemma4 pair | `gemma4` + `gemma4_assistant` | Gemma4-MTPLX-Optimized-Speed (31B + drafter), 17.7 GB, 18 GiB | yes | a sliding-window cache with rollback; the Gemma block (sandwich norms, `k_eq_v`, proportional RoPE, softcap); a drafter that reads the target's KV |
  | Inkling 2 Mini | `inkling2_loop` | Inkling-2-Mini-MTPLX-Bare-Speed, 16.0 GB, 18.2 GiB | yes | looped layers, depth reads, attention without RoPE, four short convs, NVFP4/MXFP8 experts |
  | Laguna-S-2.1 | `laguna` | mlx-community/Laguna-S-2.1-oQ4e, 64.1 GB, 74 GiB | no | AR only; YaRN; sliding windows; a sigmoid router; 4–8-bit mixed weights |
  | DeepSeek-V4-Flash | `deepseek_v4` | mlx-community/DeepSeek-V4-Flash-4bit, 151.5 GB (over 128 GiB) | no | compressed sparse attention, Sinkhorn hyper-connections, hash-routed MoE, mxfp4 experts |

  - **Engine.** The engine is typed to `mtplx_qwen4` (`Cache`, `MtpCache`, `DraftRing`,
    `Model`), and parity runs through it. Any non-Qwen family first needs the shared
    `Model` trait of §3.
  - **Prompts.** Every family except Qwen4 and Gemma4 formats prompts with the pack's
    Jinja template, and `mtplx-pack` has no Jinja engine yet.

**S-Mode's lossy kernel lanes (measured 2026-12-14, `feat/rust-port-smode-kernels`).**
Python's `qwen4_moe` recipe (`mtplx/smode/profile.py`) turns on four GPU lanes that change
bits: the rot8 QSA indexer, the QSA INT8 KV cache, the hyper-connection verify read in Q8
and dense prefill W4A8. The port runs each by path A behind its own switch, off by default,
until S-Mode's policy (`ComputeMode`, `--s-mode`) can turn them on. A lane defaults on only
if it is measured faster than the stock path and passes the noise-floor gate (phase 5, "The
KL gate past the first chunk"). None does both, so all four stay off.

| Lane | Switch | Model gate | Whole forwards on the model | Default |
|---|---|---|---|---|
| rot8 indexer | `MTPLX_SMODE_QSA_ROT8` | fails: top-1 0.48 points under the floor | level at decode, 1 to 3% slower at 4 and 8-row verifies | off |
| QSA INT8 KV | `MTPLX_QSA_KV_INT8` | passes | decode level to 3% slower; 4K verifies level; 4 to 9% faster at 20K verifies | off |
| HC verify Q8 | `MTPLX_QWEN4_HC_VERIFY_Q8` | fails: top-1 0.34 to 0.36 points under the floor | 6 to 9% faster at 4 and 8-row verifies | off |
| Dense prefill W4A8 | `MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX` | not run | 9 to 14 times slower a projection | off |

- **How the model gate ran.**
  - Two pause windows on MP-M5 under the load lock (10:42 to 11:03 and 13:01 to 13:45; a
    window at 11:17 was stopped by the memory guard in its timing step), each loading the
    Optimized-Quality pack beside idle production.
  - Teacher-forced natural text: nat-8k past a 6,144-token prefix and nat-22k past 12,288
    tokens, 12,360 scored rows (12,367 in the first window), each past a prefix the lanes
    serve. Every arm is compared row by row with one stock decode dump: mean KL, top-1
    agreement, and accuracy on the text (stock 75.78%).
  - Each floor changes exactly the calls its lane replaces. INT8 KV: the attention in
    float32, rounded once. HC Q8: the hyper-connection reads in float32, rounded once.
    rot8, whose stock scorer is already float32: each score times 1 ± 2^-20, the sign
    alternating along the blocks, both phases. A uniform nudge was tried first and measures
    nothing: it keeps the scores' order, so top-k picks the same blocks.
  - Verify arms run 4 and 8-row teacher-forced verifies under `RowStable`. Stock run that
    way equals the decode dump exactly (KL 0, top-1 100%), so one dump serves every width.
  - The scratch harness and its switches were never committed.
- **Quality.**

  | Arm | Rows a forward | Mean KL | Top-1 | Text |
  |---|---|---|---|---|
  | INT8 KV | 1 | 8.99e-3 | 96.21% | 75.95% |
  | float32 attention (floor) | 1 | 8.96e-3 | 96.15% | 75.73% |
  | rot8 | 1 | 9.33e-3 | 96.11% | 75.82% |
  | nudged scores (floor, + / −) | 1 | 7.54e-3 / 7.61e-3 | 96.58% / 96.59% | 75.71% / 76.00% |
  | HC Q8 | 4 / 8 | 1.13e-2 / 1.13e-2 | 95.89% / 95.91% | 75.90% / 75.91% |
  | float32 HC reads (floor) | 4 / 8 | 1.03e-2 / 1.03e-2 | 96.25% / 96.25% | 75.80% / 75.80% |

  The floors themselves sit near 1e-2: on this text, any rounding change in attention, the
  indexer or the hyper-connection reads moves 3.4 to 3.9% of top-1 choices. INT8 KV is 1.00
  times its floor's KL and 0.06 points above its top-1. HC Q8 is 1.11 times and 0.34 to
  0.36 points under (508 against 463 disagreeing rows at 4 wide). rot8 is 1.23 times and
  0.48 points under (481 against 422). Every arm's accuracy on the text is at or above
  stock's.
- **Speed** (ms a forward, median of 5 interleaved bursts of 16 forwards, one cache an arm;
  widths over 1 are captured verifies under `RowStable`):

  | Context | Rows | Stock | INT8 KV | HC Q8 | Both |
  |---|---|---|---|---|---|
  | 4K | 1 | 15.61 | 16.09 | 15.61 | 15.65 |
  | 4K | 4 | 23.89 | 23.56 | 22.00 | 22.50 |
  | 4K | 8 | 33.59 | 34.26 | 31.17 | 31.89 |
  | 8K | 1 | 16.06 | 16.12 | 16.38 | 15.99 |
  | 8K | 4 | 25.22 | 25.27 | 22.86 | 23.24 |
  | 8K | 8 | 36.84 | 35.80 | 34.68 | 33.93 |
  | 20K | 1 | 16.17 | 16.19 | 16.37 | 16.42 |
  | 20K | 4 | 26.10 | 25.03 | 24.00 | 22.93 |
  | 20K | 8 | 40.12 | 36.66 | 36.48 | 35.46 |

  HC Q8 does not serve one-row forwards: its 1-row column is stock arithmetic in an arm of
  its own, and shows the noise between arms (up to 2%). rot8 against stock,
  stock / rot8 at 1, 4 and 8 rows: 4K 15.89 / 15.81, 24.71 / 25.45, 35.17 / 36.08; 8K
  16.36 / 16.46, 25.29 / 25.98, 37.19 / 38.04; 20K 16.57 / 16.54, 25.65 / 26.30, 39.25 /
  39.56. The first window's 4K and 8K rot8 rounds overlapped another session's build and
  were run again.
- **rot8 indexer** (`crates/mtplx-qwen4/src/rot8.rs`, `MTPLX_SMODE_QSA_ROT8`; `9af8d34c`,
  `22d4ff52`). A mirror of each QSA layer's pooled indexer keys, WHT-rotated and stored
  as block-32 symmetric INT8 with f16 scales, scored by Python's fused kernel (rotated
  queries, packed int8 dot on tensor-unit GPUs, relu head sum, causal frontier,
  tie-break). It replaces the eager scorer where Python's does: decode, verify and
  narrow mask forwards whose context holds more than `block_topk` complete blocks and at
  least `MTPLX_SMODE_QSA_ROT8_MIN_BLOCKS` (512); never the large-prefill selectors.
  The mirror syncs lazily from the pooled keys, drops blocks on a trim, and a trimmed
  mirror equals a rebuilt one.
  - Kernel level: both kernels and their header are Python's bytes, launched with
    Python's grids and template arguments; the mirror and the scorer (half4 and int8x4,
    with and without the frontier, 1 to 33 rows, 128 and 256-wide keys, up to 40,000
    blocks) give Python's bits on recorded inputs (`tools/parity/qsa_rot8_ref.py`).
    `measure_qsa_rot8_quality`'s receipt matches Python's: at 5,644 blocks KL 4.27e-5,
    Jaccard 0.9913, recall 0.9956; at 2,056 blocks KL 4.40e-5, Jaccard 0.9937.
  - Without a model (release, load 8 to 12 beside production), ms a forward of one
    indexer layer, mirror upkeep included, stock against rot8:

    | context | 1 row | 4 rows | 8 rows |
    |---|---|---|---|
    | 4K | 0.212 / 0.210 | 0.265 / 0.302 | 0.273 / 0.315 |
    | 8K | 0.195 / 0.195 | 0.273 / 0.311 | 0.292 / 0.312 |
    | 22.5K | 0.225 / 0.222 | 0.361 / 0.397 | 0.358 / 0.397 |

    The scorer alone (µs a scoring, eager / rot8): 1,024 blocks 46 / 33 at 1 row and
    61 / 43 at 8; 5,632 blocks 39 / 33 at 1 row, 57 / 67 at 8, 67 / 98 at 16; 16,384
    blocks 47 / 41, 84 / 133, 112 / 229. The port's eager scorer is one float32 GEMM
    over the pooled keys, which MLX amortizes over rows; the rot8 kernel rotates the
    queries in every threadgroup and launches a threadgroup row per query row, so it
    wins at one row and loses from 8 rows on long contexts.
  - On the model it fails both halves: 1 to 3% slower than stock at 4 and 8-row verifies
    and level at decode, and top-1 0.48 points under its floor. It stays off.
- **QSA symmetric INT8 KV cache** (`crates/mtplx-qwen4/src/kv_int8.rs`,
  `MTPLX_QSA_KV_INT8`, `auto` meaning a GPU with tensor units; `28f27d7b`, merged
  `64f9f019`). Each QSA layer's KV cache gets an INT8 mirror (symmetric, per-token and
  head scales), synced from the bf16 buffers on first use, appended each forward,
  truncated on a trim and rebuilt after a restore. Decode steps and verifies of 1 to 16
  rows (forwards that emit logits, one sequence, bf16) attend over it with Python's
  kernels: dense attend (direct, or split and combine) while the context fits
  `block_topk`, then the split token attend over the indexer's selected blocks plus the
  open tail, the output gate fused. Prefill chunks, the MTP head and the block drafter
  stay on the stock path. With rot8 on, the token lists come from rot8's scores.
  - Kernel level: all 16 kernels and their headers are Python's bytes; 7 quantize, 32
    dense and 22 token cases give Python's bits with Python's launches
    (`tools/parity/qsa_kv_int8_ref.py`). Under `RowStable` the lane forces the one-row
    split count, so verify rows equal their one-token decodes bit for bit (Python's
    split count by rows does not: 8 of 8 and 16 of 16 rows differ).
  - Error against a CPU float32 oracle on real indexer selections: the lane's attention
    1.25 to 1.30% relative L2 (stock bf16 0.38 to 0.54%); after `o_proj` the lane is
    1.25 to 1.36% off stock.
  - Without a model (release, ms a forward of one attention layer, stock SDPA under the
    selection mask plus the gate / the lane, mirror append alone):

    | context | 1 row | 4 rows | 8 rows | append |
    |---|---|---|---|---|
    | 4K | 0.050 / 0.033 | 0.081 / 0.053 | 0.255 / 0.082 | 0.020 |
    | 8K | 0.060 / 0.031 | 0.123 / 0.057 | 0.496 / 0.084 | 0.020 |
    | 22.5K | 0.085 / 0.034 | 0.201 / 0.057 | 1.178 / 0.093 | 0.022 |

  - The port keeps the bf16 cache beside the mirror (about 1,040 bytes a token a QSA
    layer, 51% on top of those layers' KV); Python drops its bf16 copy. Token lists are
    ascending where Python's are in argpartition order.
  - On the model it passes the gate (KL 1.00 times its floor, top-1 0.06 points above).
    Whole forwards are level to 3% slower at decode and level at 4K verifies, 3% faster at
    8K and 8 rows, and 4 and 9%
    faster at 20K and 4 and 8 rows: far less than the layer timing promised, since attention
    is a small part of a forward. It stays off by default, as it is faster only on long
    contexts' verifies and costs the mirror's memory; S-Mode's policy is where a context
    threshold for it belongs, after a measurement past 20K.
- **Hyper-connection verify read in Q8** (`crates/mtplx-qwen4/src/hc_q8.rs`,
  `MTPLX_QWEN4_HC_VERIFY_Q8`; `beee5a4e`, merged `c3b862f6`). Every trunk read (attention
  and expert) and the final mixer of a verify forward of 2 to 16 rows read the streams
  through an 8-bit affine pack (group 64) of the down, inject and up weights, built at
  load from the bf16 weights only when the switch is on (about 0.36 GB). A forward is a
  verify when its cache captures (`Cache::capturing`: every verify sets capture, commit
  clears it). Within a layer the attention write folds into the expert read, as Python
  does; Python's cross-layer deferred combine is not ported, so each layer's last write
  stays its own launch. Python's routes on M5: rows 1 to 2 fused (2 launches), 3 to 6
  portable (3), 7 to 8 tensor-unit up (3), 9 to 16 tensor-unit down and up (4).
  - Kernel level: 100 cases (rows 2 to 16, read and final mix, with and without the
    pending write, default and portable routing) give Python's bits, with Python's
    kernels, grids, threadgroups and template arguments
    (`tools/parity/hc_verify_q8_ref.py`).
    Off, or on any forward it does not serve, reads and writes are stock bits.
  - Error against a CPU float32 oracle (random Qwen4-shaped weights, glue on): the lane's
    mixed input 2.1 to 3.3e-3 relative rms, stock bf16 5.1 to 5.3e-3; inject 2.2 to
    2.5e-3 against 2.6 to 2.9e-3. The kernels accumulate in float32 where the stock read
    rounds intermediates to bf16.
  - Without a model (81 independent calls an eval, µs a call, bf16 / Q8 read): 2 rows
    32 / 19 to 30, 4 rows 28 to 31 / 18 to 19, 8 rows 30 to 35 / 20 to 21, 16 rows 160 /
    23 to 24. The folded read costs about 0.6 of a write and read. The stock read at 16
    rows (160 µs, five times its 8-row cost) is a slow MLX path of its own.
  - With the switch on a verify row no longer equals its one-token decode under
    `RowStable`, so greedy MTP output can part from one-token output. The MTP head's
    hyper-connections and batched one-token decode stay bf16 (Python serves both).
  - On the model it is 6 to 9% faster at every verify width and context measured, and its
    KL is 1.11 times its floor, but its top-1 is 0.34 to 0.36 points under the floor's,
    past the 0.25-point bound (about 1.4 standard deviations on 12,360 rows). It stays off.
    A larger text sample would show whether the top-1 gap is real.
- **Dense prefill W4A8** (`crates/mtplx-qwen4/src/prefill_w4a8.rs`,
  `MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX=1`, `MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN`
  default 2048; `a0dae989`). Python's three kernels (int8 activation quantizer, the
  tensor-unit GEMM, split-K reduce) with Python's grids and split-K table, behind a
  thread-local scope the engine enters around each prompt chunk's forward only (the
  last prompt token, the MTP head and the block drafter stay off it).
  - What it serves on Qwen4-35B-A3B, as Python does: `in_proj_qkv` (8192×2048) and
    `in_proj_z` (4096×2048) of the 30 GDN layers, their `out_proj` (2048×4096) and the
    10 attention layers' `o_proj` (2048×4096). All four are 8-bit group 64, so it runs
    W8A8 without requantizing; q/k/v are fused and the MoE has no dense projections.
    On M5, Python's `_linear` sends prefill projections of 512 rows or more to
    dequantize-and-matmul first (`MTPLX_QWEN4_PREFILL_DQ_GEMM` unset), so the lane only
    sees forwards of 16 to 511 rows: a prompt's ragged last chunk. The port copies that
    floor.
  - Kernel level: Python's bits at every stage of 21 cases (the served shapes at 16,
    22, 100, 511 and 2,048 rows with split-K 2 and 3, 4-bit g64 and g32, f16 and f32
    inputs, NaN and zero rows), the whole split-K table on one die and two, and
    Python's launch geometry (`tools/parity/prefill_w4a8_ref.py`). Off, the GDN block,
    the attention layer and every projection give stock bits.
  - Error against a CPU float32 oracle: the lane 0.81 to 0.90% relative rms (max
    error 0.037 to 0.049 of the oracle's rms), stock 0.17 to 0.30%. Through whole
    blocks at 100 rows the lane is 3.03% rms off the stock GDN block, 1.35% off
    attention.
  - **It is 9 to 14 times slower than stock `quantized_matmul`** (µs a call, release,
    medians of 7, interleaved, stock / lane):

    | projection | 100 rows | 256 rows | 511 rows | 2,048 rows |
    |---|---|---|---|---|
    | `in_proj_qkv` 8192×2048 | 104 / 1,338 | 178 / 1,817 | 398 / 3,630 | 1,347 / 13,522 |
    | `in_proj_z` 4096×2048 | 85 / 1,178 | 140 / 1,571 | 217 / 2,072 | 721 / 6,944 |
    | `out_proj`, `o_proj` 2048×4096 | 215 / 1,933 | 122 / 1,671 | 206 / 2,101 | 691 / 6,805 |

    Python's own lane, timed the same way, is 7.3 to 13.8 times slower than stock (its
    portable build 11 to 20 times), and the port's launch costs what Python's does (100
    rows of `in_proj_qkv`: 1,338 against 1,355 µs). The lane stays off, and no model
    gate was run for it: it fails the speed half of the rule at every width.
  - Python's S-Mode stamps `FORCE_NAX=1` on M5, so its prefill tails of 16 to 511 rows
    pay this: about 140 ms more for a 100-row tail across the 40 layers. That is
    Python's default, for the Python side to take up.

**The Optimized-Speed pack's LUT4 experts (scoped 2026-12-13; steps 1–5 done 2026-12-15).**
Production serves the Optimized-Speed pack, and when this was scoped the port loaded only
Optimized-Quality: the load stopped at layer 0 with "missing tensor ...gate_proj.weight"
(`moe.rs:51`, `weights.rs:152`; the gap is noted in §5d's Steel tier merge window). **That
blocker is closed on MP-M5.** Steps 1–5 are done: the pack loads whole, a forward runs through
all 40 layers, and the port's tokens equal Python's on every decode arm (step 5's record below).
What still keeps the port off production's pack is step 6 — a GPU without tensor units cannot run
`lut4_lm` at all, and production's fused lanes are unported — although neither MP-M2 pack stores
`lut4_lm` (0 of 285 and 0 of 386 `quantization` entries), so no pack served there needs it. This
scope was read from the pack's safetensors headers, its `config.json`, the Python fork and
the workspace; nothing was loaded.
- **What the pack stores.**
  - The routed `gate_proj` and `up_proj` in all 40 layers are `lut4_lm`.
  - `down_proj` is `lut4_lm` in 21 layers (1, 3, 5–7, 9, 14, 16–18, 20, 21, 24, 25, 29, 30
    and 35–39).
  - Each `lut4_lm` tensor has a `lut4_weight` U32 `[256, out, in/8]`, `scales` F16
    `[256, out, in/32]` and `hadamard_in_signs` I8 `[in]`, with no biases.
  - The other 19 `down_proj` are affine 8-bit group 64, as in Quality, so the expert type
    is picked per tensor. (`mtplx_runtime.json`'s `forge_recipe.dn8_layers` lists 8 layers,
    against 19 in `config.json` and the headers, so the reader never reads that field.)
  - Every other tensor of the text model matches Quality's format and has an explicit
    per-module entry in `quantization`.
- **The format** (`qwen4_exp.py:3142-3290`; `config.json` `hadamard`; `mtplx_runtime.json`
  `lut4_lm`):
  - Codes are nibbles, 8 to a word: element j of a word is `(w >> 4j) & 0xF`, so input k
    is word k/8, nibble k%8.
  - Bit 3 of a code is the sign, and bits 0–2 index 8 Lloyd-Max magnitudes held as f16
    (`_LM4_MAG_EXACT`, :3142). The weight is level × scale, with one scale per 32 inputs
    and no offset.
  - The weights are stored rotated, and the input is rotated to match: `x_rot = H32(s ⊙ x)`
    per 32-wide block (`sign_mode` "pre"). The transform is Sylvester order, butterfly
    strides 1 to 16, then × 1/√32 (:3197).
  - Python's reference does all of this in float32. The kernels round `x_rot` (the FWHT
    output, `prefill_moe_tiles.py:2030`) and the dequantized weights to bf16.
  - Gate and up carry byte-identical signs. Python checks that only on its fused path
    (:3174, called from :5555), so the stock arm never runs the check. Each LUT4 `down_proj`
    has its own signs over its 512 inputs.
- **The reader** (small: about 400–600 lines with tests).
  - `quantization_for` (`config.rs:224`) reads only `bits` and `group_size`. It also needs
    `mode`, `weight_key`, `hadamard_block` and `sign_mode`.
  - A `Lut4Switch` beside `QuantizedSwitch` (`mtplx-mlx/src/linear.rs:232`) holds the
    weight, scales and signs. An `ExpertSwitch` enum of the two fills `SparseMoe`'s three
    projections (`moe.rs:26-28`). `Weights` picks the variant by the module's quantization
    entry and requires the tensor to agree. Python picks by the tensor and falls back to the
    pack's `hadamard` section (`_install_lut4_switch_linears`, `qwen4_exp.py:5360`); neither
    Qwen4-35B-A3B pack needs that fallback.
  - It mirrors Python's load checks (:5360-5432, :3157), plus the fused path's sign check:
    - no `.weight` or `.biases` beside `lut4_weight`;
    - a 3-D u32 weight and 3-D f16 or bf16 scales with matching leading dims;
    - group 32 or 64, bits 4, `sign_mode` "pre", and `hadamard_block` 0 or 32;
    - int8 signs of length `in`, each ±1, with gate and up byte-identical.
- **A second load bug, in the MTP sidecar** (small). `contract_group_size`
  (`mtp.rs:70-102`) returns 32 for this pack, and `Weights::load_mtp` (`weights.rs:86-105`)
  applies it to every module. Only the sidecar's routed experts are 4-bit group 32. Its
  attention, router and shared expert are 8-bit group 64, so bits come out as 16. Bits and
  group size have to come per module from the shapes. The sidecar's experts are affine.
- **The kernels Python's stock arm runs.**
  - `Lut4SwitchLinear` never calls `gather_qmm`, and it raises rather than fall back to it
    (`qwen4_exp.py:3408-3475`).
  - `stock.env` sets `MTPLX_FUSED_GATE_UP=0`, `MTPLX_QWEN4_MOE_COALESCED=0` and
    `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0`. So the three projections stay unfused, and every
    call goes through `prefill_moe_tiles.down` or `switch_down` (`prefill_moe_tiles.py:2613`,
    `:3729`), one-token decode included.
  - Each call runs the FWHT32 kernel (`mtplx_prefill_fwht32_vec`, :1971, via
    `_rotate_lut4_input`, :1980), then a per-expert tile kernel chosen by `_path()`. On M5
    that is the NAX source (:565, about 490 MSL lines, plans from `plan()` at :505). On M1–M4
    it is the simdgroup source (:1058, about 250).
  - So for LUT4 the stock arm is not plain MLX, and identical tokens need those kernels.
  - The calls count rows in routed pairs (tokens × top-8). Decode is 8 pairs and an MTP3
    verify 32, and both go unsorted with a row map. A block-8 verify is 64 or 72 pairs,
    and it goes sorted through `switch_down`, as prefill does. Sorting starts at 64 pairs,
    and `plan()` switches tiling at 12,288 pairs.
- **The first kernel path** (medium: about 600–900 lines of Rust, about 660 lines of copied
  MSL and about 2,900 lines of vendored MLX headers).
  - Port the stock arm's chain with `fast::MetalKernel`, item 12's rule.
  - The chain is the FWHT32 kernel, the NAX tile kernel with `_LUT4_HEADER` (:210), and
    the row sort and unsort around them, behind `Lut4Switch::forward(x, indices, sorted)`.
  - The launch has to match Python's exactly:
    - `plan()`'s tile plans, which depend on the pair count, the GPU core count (dual-die
      plans at 65 cores or more, :496) and the `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN*`
      overrides;
    - the `_schedule` prefix sums (:1746) and the grid with its swizzle (:1813);
    - the `ST` template parameter, which is the scale dtype (F16, so the dequantizer's float
      branch, :249), not the activation dtype.
  - The NAX source needs MLX's NAX headers, which Python takes from its MLX install
    (`moe_sorted_gather_nax._mlx_headers`, `moe_sorted_gather_nax.py:206`): `gemm_nax.h`
    (with `nax.h` and `transforms.h`), `quantized_utils.h` and `quantized_nax.h`, plus two
    functors from `unary_ops.h` and `binary_ops.h`. `mtplx-mlx/metal/` vendors only the
    steel and attention headers, so these are vendored from MLX 0.32.2 and inlined through
    `metal.rs::inline_headers`.
  - That one path serves decode, MTP, verify and prefill, as in the stock arm. The
    simdgroup source for M1–M4 follows once the gate passes on M5.
- **Production's chain, later** (large: more than 3,000 MSL lines).
  - Production sets no `MTPLX_` switch, so it fuses gate and up and takes the coalesced
    kernels:
    - decode: the folded route-GLU, then the fused down (`moe_grouped_verify.py:4646`,
      `:5337`);
    - verify of 4–16 rows: the grouped kernels (:3879, :5962), or staged-NAX at 5–16 rows
      under S-Mode (`moe_staged_nax.py`);
    - prefill: the tile kernel with down's FWHT fused into the gate/up epilogue
      (`out_h32`).
  - Python accepts these against its float32 reference by tolerance, not bit for bit:
    cosine at least 0.9995 and relative L2 at most 0.03 in bf16 (`moe_grouped_verify.py:7495`).
  - So each lands after the first path as its own phase 5-style lane, with its own gate.
  - **Lane inventory (2026-12-15), with the card order adopted.** Read from Python's kernels and
    confirmed at runtime by the production-arm reference load that step 5's attribution window
    captured (`production-arm-lane-log.txt`; its own startup names the lanes it turns on):

    | lane | launches replaced vs stock | bits changed? | gate | est. lines |
    |---|---|---|---|---|
    | PAIR, fused gate+up tile launch | 6 → 2 per gate/up call | unproven; MSL claims stock's rounding | identity on recorded fixtures; KL only if it fails | ~500–700 Rust, MSL already vendored, ~250 recorder |
    | OUT_H32, down's FWHT in the epilogue | down's FWHT32 launch → 0 | claimed bit-identical, unproven | same identity gate as PAIR (one card) | ~150–250 plus `out_signs` plumbing |
    | Coalesced decode, M ≤ 3 | stock's ≥8 → 3 whole-trunk launches | yes | class C: fixture bits against the recorded **production arm**, the token gate against a production-arm `reference.py`, noise-floor KL past the first chunk, then speed | ~1,300–1,800 (≈1,100 MSL vendored, 500–700 Rust) |
    | Grouped verify, M 4–10 and 11–16 | → 4 and 5 | yes | class C at verify widths, plus §5b row-stability (verify rows equal decode rows) | ~1,200–1,600 |
    | Staged NAX, M 5–8 and 9–16 under S-Mode | → 4 and 5, no per-row weight re-dequant | yes | class C, and only after S-Mode's port scope lands | ~1,800–2,400 |

    First card is **PAIR plus OUT_H32**: the cheapest two, both *claimed* bit-identical to the stock
    chain, so they are gateable on fixtures with no quality risk, and if that holds the cutover-parity
    question reduces to "port the fusions and nothing changes but speed".

    The runtime load confirms the split the pack advertises: production prints `sanitize fused
    gate+up: 80 modules` and `sanitize installed Lut4SwitchLinear: 21 modules`, where the stock arm
    installs **101** — 80 plus 21, matching this section's count of `down_proj` being `lut4_lm` in
    exactly 21 layers. Production's fused arm therefore replaces 80 of the 101 module launches with
    pairs and keeps the 21 downs, which is the arithmetic behind the ~500–700-line estimate for PAIR
    and why it is the first card rather than the coalesced decode path.
- **The identity gate.**
  1. Kernels, on one layer's LUT4 experts from the pack with fixed random inputs:
     - `Lut4Switch::forward` equals Python's `down`/`switch_down` bit for bit.
     - Cases: gate/up (2,048 inputs) and down (512), sorted and unsorted, at 8, 32, 64, 72,
       512, 12,280, 12,288 and 16,384 pairs (decode, MTP3, block-8, either side of the plan
       switch, and a 2,048-token chunk).
     - A pair's output is the same at every width, and the same sorted (copied rows) as
       unsorted (row map). The port's `RowStable` mode runs the unsorted call at every
       width (`moe.rs:117`), and verify rows must equal decode rows (§5b).
     - A Rust float32 reference (dequant, FWHT, matmul) stays within about one bf16 ulp of
       `_lut4_indexed_mm_ref`. The kernel against either reference meets Python's canary
       tolerances (`_checked_lut4`, `prefill_moe_tiles.py:2393`).
  2. Tokens, on the Optimized-Speed pack: identical to the Python stock arm on the parity
     cases in one-token, MTP3 and block-8 decoding. `reference.py` and the Rust `parity`
     command already take `--pack`. A later lane that changes the kernels gates as class C
     (the KL gate in phase 5).
- **Runs.**
  - The kernel check reads one layer's LUT4 tensors (0.45 GB). The token gate needs a test
    copy of the pack (38.3 GB on disk).
  - Both run on MP-M5 under the load lock and the window queue, and nothing loads on MP-M2.
- **Order.**
  1. The reader and the MTP fix. Done 2026-12-13. Unit tests read the Speed pack's
     `config.json` (gate and up `lut4_lm` in all 40 layers, `down_proj` in the 21) and both
     packs' MTP sidecar headers (Speed's experts 4-bit group 32, everything else 8-bit
     group 64), without loading tensors. A LUT4 forward returns `Unsupported` until step 3. Beyond the checks listed, it accepts
     what Python accepts: a 32-block with no signs (a signless rotation), a `lut4_lm` entry
     without `bits` or `group_size` (4 bits, the group from the shapes), and gate and up of
     different formats. The Speed pack still does not load end to end, since step 3 has to
     land before a forward runs.
  2. The float32 reference. Done 2026-12-14: `mtplx_mlx::lut4` (`Lut4Switch::reference`,
     `fwht32`, `dequantize`) mirrors `_lut4_indexed_mm_ref` op for op and gives Python's
     bits on all eight cases `lut4_mm_ref.py` records (`lut4-mm-ref.json`: gate and down
     widths, one token, MTP3, a sorted block-8 batch, signless, unrotated, groups of 64).
     Finding: on the M5 GPU, MLX's float32 matmul of two or more rows runs at reduced
     precision (up to 3e-4 of the sum of the terms' magnitudes, against 1e-7 on the CPU),
     so Python's "exact float32" reference is not exact there, and the port's matches it.
     Step 4 decides which device the kernel gate's reference runs on; the canary
     tolerances leave room for either.
  3. The vendored MLX headers, then the FWHT32 and NAX tile kernels. Done 2026-12-14:
     `mtplx_mlx::lut4::kernels` builds Python's two kernels from Python's Metal text, byte
     for byte by SHA-256: both bodies, `_LUT4_HEADER`, and MLX's headers as `_mlx_headers`
     assembles them, for which seven more headers are vendored. `plan`, `_schedule`, the
     launch sizes and the 22 template arguments are Python's.
     - `Lut4Switch::forward` is the stock arm of `Lut4SwitchLinear.__call__`: sorted, and
       unsorted with `sort_rows`'s row map. Unaligned projections and work off the GPU
       take the float32 reference. `ExpertSwitch::forward` now runs `lut4_lm` experts.
     - That arm is the one `stock.env`, the parity reference, selects
       (`MTPLX_FUSED_GATE_UP=0`, `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0`). Python's default for
       a `lut4_lm` pack fuses gate and up into one paired launch (`PAIR`, its own paired
       plan, sorted at every width) and the down rotation into the launch before it
       (`OUT_H32`). Those are production's lanes (step 6), and nothing yet shows them
       bit-equal to the unfused arm.
     - It gives Python's kernels' bits on all 20 cases `lut4_kernel_ref.py` records
       (`lut4-kernel-ref.json`, 48.3M outputs). Fourteen run on 64 experts at narrowed
       widths: gate and down, one token, MTP3, block-8, 3,064 and 3,072 pairs (either
       side of the wide tile plan), unsorted and sorted, signless, unrotated, groups of
       64, and f16 rows. Six run at the pack's shapes: 256 experts, gate 2,048 to 512 and
       down 512 to 2,048, from one token to 12,280, 12,288 and 16,384 pairs.
     - A pair's bits do not depend on its call (1 to 384 tokens, both plans, sorted or
       not), so an expert block's sorted call gives its row-stable call's bits.
     - Each output is its bf16 operands' products, summed in float64 and rounded once,
       within float32 accumulation's error. Python's first-use canary passes (cos
       0.999995, rel L2 0.0032), but it is not run per call as `_checked_lut4` does.
     - On a GPU without tensor units the forward refuses (step 6). It also refuses token
       rows that are not one for every `k` routes, and a projection whose public fields no
       longer agree, both of which the kernels would read past. Python's kernel path does
       not check the rows. A forced plan whose launch passes `i32` is refused too, where Python
       raises at launch.
     - Not yet done: speed, and the real pack's tensors (steps 4 and 5).
  4. The kernel gate. Done 2026-12-14, on layer 1 of the Speed pack: gate, up and down all
     `lut4_lm`, 256 experts, 453 MB. It ran in a 15-second MP-M5 window under the load lock.
     - `Lut4Switch::forward` gives the bits of Python's `Lut4SwitchLinear` (the stock arm) in
       all 48 calls `lut4_layer_ref.py` records (`lut4-layer-ref.json`, 255.8M outputs):
       gate, up and down at 8, 32, 64, 72, 512, 12,280, 12,288 and 16,384 pairs, unsorted
       and sorted, on seeded rows and distinct router choices per token. Every call's tile
       plan is Python's: (2,2,2) up to 12,280 pairs, (2,4,4) from 12,288.
     - A pair's output is the same at every width, sorted or not, on both sides.
     - The reference's device is the CPU, where MLX's float32 matmul is float32. There the
       port's reference gives Python's bits at 1, 4 and 9 tokens. Against it, the kernel is
       within the thresholds of Python's canary over every output (worst cos 0.999995, rel
       L2 0.0032).
     - The test is `mtplx-qwen4`'s `tests/lut4_layer.rs`, ignored by default and pointed at
       the pack by `MTPLX_LUT4_PACK`. It checks the nine tensors' SHA-256 and reads the
       layer through `Weights::load_matching`, which opens only the shards that hold a kept
       tensor and reads only those tensors: MLX's peak was 745 MB. The recorder holds
       Python's own outputs to the same checks.
     - Not yet done: the other 39 layers and the whole model (step 5's token gate), and
       production's fused lanes (step 6).
  5. The token gate on the Optimized-Speed pack. **Done 2026-12-15, passed.** MP-M5 window
     09:22:40–09:24:17 under the load lock, one model copy at a time, `stock.env` both sides,
     the port's binary built at a10296a4 (sha256 57662ed2e3073446). `reference.py --pack` gave
     Python's one-token reference on the ten model cases of `cases.json`; `mtplx-rs parity` then
     ran the same cases in **one-token, `--mtp-depth 3` and `--block-width 8`** arms against that
     one reference: **10 of 10 cases identical in each arm.** The routed experts went through the
     step 3 kernel arm, and the engine's counters say the stock recurrence throughout (28,530 /
     12,420 / 8,730 stock calls, wide 0, WY-NAX 0, no fallbacks), so this is the stock arm
     against the stock arm. Acceptance over all cases: 46.0% (541/1,175) in MTP3, 35.7%
     (666/1,867) in block 8.
     - The whole-model load passed on its own first, in the same hour: `cargo test --release
       -p mtplx-qwen4 --test lut4_speed_all -- --ignored` opened every shard, read all 40 layers'
       `lut4_lm` experts and ran a forward through the model — 248,320 logits, 10.81 s, a 13 s
       window step, 27.0 GiB minimum free.
     - **Wall tok/s in these steps is against Python's in-process `generate_ar`, not its server**,
       so it is not phase 8's speed gate: 31.4 → 47.8 and 35.8 → 50.5 one-token, 35.8 → 69.8 in
       MTP3, 35.8 → 80.9 in block 8. The server-vs-server run on this pack is still owed.
     - **`lut4_token_gate.py`'s verdict was an arm mismatch, not a numerics result, and the script
       needs fixing before it is trusted.** Run on the same pack at 09:06 it reported 0 of 3
       identical, because its runner starts both servers without pinning a generation mode and
       records neither: Python came up on "Sustained MTP runtime" with the block drafter loaded
       while the port took its own `serve` default — and §5h already documents that Python's
       speculative answer differs from Python's own one-token answer on near ties. Prompt ids
       matched exactly (34 / 44 / 45), so the encoder was never in question. Pin both sides and
       record each mode, or score against `reference.py` as above.
     - Not settled here: step 6 (the simdgroup source, so a GPU without tensor units can run
       `lut4_lm` at all) and production's fused lanes (`PAIR`, `OUT_H32`, the grouped and
       coalesced kernels), both still unported.
  6. The simdgroup source, then production's lanes, one at a time.

Progress (2026-12-13, section 5g): S-Mode's surface and thermal/fan control are ported
on `feat/rust-port-tools`, each checked against recorded Python output. Forge,
benchmarks and S-Mode's kernel lanes are left for sessions of their own.

Progress (2026-12-14, section 5g): smart fans, the max-fan lifecycle, the Overdrive
governor with its hardware readers, and the ThermalForge installers are ported on
`feat/rust-port-smartfans`, each checked against recorded Python output.

**Forge (built 2026-12-14).** `rust/crates/mtplx-forge` and `mtplx-rs forge` build the
Optimized-Quality pack from a BF16 Qwen4 checkpoint with streaming verification
(`mtplx forge build --recipe qwen4-optimized-quality --verification streaming`), and carry the
file-only commands. Everything else refuses before it writes, with a diagnostic naming the gap.
- **What is ported.**
  - `probe` for local folders.
  - The recipe table and `--dry-run` plan (`resolve_forge_recipe`, `dry_run_payload`,
    `format_dry_run_plan`).
  - `cancel` (the marker file a build polls).
  - `inspect` of a pack's `mtplx_runtime.json`.
  - `verify`'s file checks: the checksums `quality_pack` records, and every shard's header,
    extents and index.
  - The build itself, `_cmd_build`'s streaming path with `run_lane`:
    - the n-gram sidecar, 4-bit g32, written in place shard by shard;
    - the trunk: `Model.sanitize`, then `quantize_model`'s predicate with the QSA 8-bit
      overrides, 8-bit g64 affine, in 4 GiB shards with `model.safetensors.index.json`;
    - the MTP head, 8-bit g64 with the +1 norm shift;
    - the config patch, the tokenizer assets, and the checksums;
    - `audit_pack`, the streaming audit;
    - `mtplx_quality`, `mtplx_runtime.json`, and the run's files (`download`, `convert`,
      `source_manifest`, `converted_checksums`, `calibrate`, `streaming_audit`, `brand`,
      `forge`).
- **How it is checked: against Python, byte for byte.**
  - `rust/tools/forge/record.py` records the fixtures under
    `crates/mtplx-forge/tests/fixtures` (MLX 0.32.2, mlx_lm 0.31.3, about 20 s). It runs
    Python's forge on two synthetic Qwen4 checkpoints:
    - `hub`: packed `gate_up_proj` experts in `hf_linear` layout;
    - `bmm`: the transposed layout.
    Both have two n-gram shards and an MTP head with fused experts.
  - The recordings also include:
    - a golden `mx.quantize`, and MLX's save layout (sorted header, insertion-order data);
    - the 35B pack's module tree;
    - the refusals, 10 probe cases and a 15-case `resolve_body_mode` table.
  - `cargo test -p mtplx-forge` (24 tests) checks the Rust build against them:
    - **Byte-identical (SHA-256):** `model.safetensors`, `mtp.safetensors`,
      `ngram-table.safetensors` and the copied assets.
    - **Identical after paths and times are normalized:** `config.json`, the index,
      `mtplx_runtime.json`, `streaming_audit.json` and every run file.
    - **Also checked:** the build's stdout, a 256 KiB-shard split, probe and dry-run output
      as text and JSON, `inspect`, `cancel` and a cancelled build, and six refusals:
      - no MTP head;
      - a quantized source;
      - an F32 tensor;
      - a tensor the model lacks (MLX's strict-load message, whole);
      - an overridden Quality recipe;
      - an 8-bit n-gram table.
    - **Damage `verify` and `audit_pack` must name:** a flipped byte, an index entry with
      no tensor, a truncated shard, and a wrong checksum.
    - **The 35B pack's plan, from its config alone:** the trunk's 2058 stored tensors, in
      order and with their shapes, and the 285 `quantization` entries, as `quantize_model`
      makes them.
    - **Gap refusals:** the port's own refusals open no run directory and write no pack.
  - Every test writes under Cargo's scratch directory and passes `--model-root` and the
    cancel directory, so nothing touches `~/.mtplx`.
- **Not run on a real checkpoint yet.** The build holds one output shard (at most 4 GiB) and
  its quantized pieces in memory at a time. A 35B build needs the BF16 source (about
  70 GB) and a model root that is not production's.
- **Differences from Python.**
  - stdout carries only the JSON. Python's mlx_lm prints
    `[INFO] Quantized model with X bits per weight.` ahead of it.
  - `verify` prints its own document (`checksums`, `inventory`, `loaded_model_verify`) and
    exits 0. Python's prints verification rows from a loaded model.
  - `recipes` is new: Python has no command that lists the presets.
  - A bare model name counts as a Hub reference, because the catalog Python resolves it
    through is not carried.
- **Gaps, each refused by name** (`rust_port_gap:<name>` in the message or `diagnostic`):
  - Recipes:
    - `recipe`: every recipe but the two Optimized-Quality ones, so the Hadamard `lut4_lm`
      Speed packs too;
    - `fp16_body`: fp16 bodies for M1/M2;
    - `reuse_ngram`: reusing an n-gram sidecar.
  - Verification:
    - `full_load_verify`: full-load verification and `--verify-existing`, which load the
      model, as calibration does;
    - `loaded_model_verify`: `verify --stamp`.
  - Sources:
    - `vision`: the vision-tower graft;
    - `hub_source` and `file_source`: Hub and single-file sources;
    - `already_mtplx` and `mtp_sidecar`: packs already forged or with an MTP sidecar
      (Python verifies and restamps them);
    - `architecture`: non-Qwen4 checkpoints, since `inspect_model`'s compatibility registry
      is not ported;
    - `inspect_model`: `inspect` of a folder with no runtime file.
  - The module tree refuses `split_vocab`, `hadamard` and `attention_bias` configs.
  - Shapes come from the source. Python also checks them against the instantiated model.
  - Not subcommands: `publish`, `discover`, `census`, `day-zero`, `inkling`,
    `inkling-native` and the fp16 sibling.

**Benchmarks: `mtplx-rs bench` (built 2026-12-14, branch `feat/rust-port-bench`).** The
`mtplx bench` actions that need no model in the process are ported into a new crate,
`mtplx-bench` (no MLX), which the `bench` command of `mtplx-cli` calls. The contract tests
replay Python's own answers without a model or a server. `rust/tools/contract/bench/record.py`
records them into `rust/crates/mtplx-bench/tests/fixtures/python/`, and its README lists
what each fixture holds.
- **The pure modules.**
  - `suite`: `PROMPT_SUITES`, `prompt_suite_path` and `load_prompt_suite` (a strict
    `PromptCase`, with the packaged suites built in), and `BenchmarkRecord` lines with sorted
    keys.
  - `validators`: `validate_benchmark_output` and `summarize_benchmark_quality`.
    - JSON goes through `jsoncheck`, a port of the errors CPython's `json.loads` raises.
    - Python syntax goes through Ruff's parser (`ruff_python_parser` 0.0.22). Its wording
      differs from CPython's `ast`, so only the pass or fail and the detail's shape match
      Python.
  - `aime` and `declared`: the answer markers, stable boundaries, the 400-character fallback,
    `grade`, and the runner's declared-answer heuristics (`_extract_final_visible_answer`).
  - `envelope` (`runtime_kpis.py`): the token windows, the decode-trace summary, runtime
    metrics, strict gates, quality failures, acceptance smells and the console summary.
  - `compare`: `bench compare`, with `--strict`, `--strict-cold`, `--strict-exactness` and
    `--cold-regression-tolerance-pct`.
  - `pyjson`: `json.dumps` byte for byte.
- **`bench run --harness http`.**
  - It streams each prompt of a suite to `/v1/chat/completions`, with `metadata.cache_mode`
    set to bypass.
  - It validates each answer, then writes `records.jsonl`, `decode-trace.jsonl` and
    `envelope.json` in Python's shape. `--dry-run` prints the plan.
  - It exits 4 when a validator fails, and 5 when a request or an asked-for strict gate
    fails.
  - A client reads no thermal telemetry, so `--strict` fails, as Python's gate does without
    telemetry.
  - Not ported: the `depth-sweep` and `direct-http` harnesses, which load the model in the
    process.
- **`bench serve`.** It sends `GET /health` and `GET /metrics` and prints Python's report,
  urllib's error text included. It exits 0 when the server is healthy, else 5.
- **`bench aime`.**
  - It checks `/health`, then streams the 30 AIME 2026 questions (`--quick`: the first 5)
    one at a time, with thinking on and Python's prompts, request metadata and headers.
  - Each stream stops at the first stable visible `candidate_answer=N` or `\boxed{N}`. The
    client then posts `/v1/mtplx/cancel/{id}`, looks the request's final metrics up in
    `/metrics`, and grades.
  - Rows (163 keys, in Python's order) and the summary line go to
    `~/.mtplx/benchmarks/aime/<run_id>.jsonl`.
  - It prints Python's question lines, the ✓·✗ grid and the headline. `--json` adds the
    summary. Ctrl-C cancels, keeping the partial row.
  - **Where it differs from Python.**
    - Python's command asks the server to run `AIMERunner` (`/v1/mtplx/benchmarks/aime/*`)
      and follows its events. The Rust server has no such routes, so the CLI runs the
      runner itself, and it cannot attach to a run already in progress.
    - The rescue passes are not made. With thinking on, Python's default for every model,
      answer verification and cap recovery are off anyway. But Python adds a
      visible-submission pass when a question ends in reasoning with no visible answer, and
      the port records that question as an abstain.
    - Python's server adopts the client's `x-mtplx-request-id`, and the Rust server names
      each request itself (`chat.rs:176`). So against `mtplx-rs serve` the cancel after an
      early answer misses (dropping the stream still ends the request). The metrics lookup
      also polls `/metrics` for its 10 seconds without finding the row.
- **Tests.** `cargo test -p mtplx-bench` runs 51 tests, none of which needs a model or a
  GPU:
  - 42 unit tests replay the pure modules' fixtures and the printed lines of `bench aime`.
  - `tests/http.rs` (5) replays the serve reports Python recorded, then checks the files,
    exits and gates of `bench run` on fake servers.
  - `tests/aime.rs` (4) replays Python's two runner scenarios: the same requests, cancels and
    events, and the same file lines, all but the clock. It also covers a cancelled run, the
    command's output, and its two refusals.
- **Not ported (later cards).** The in-server AIME routes and an app benchmark tab, `bench tune`,
  `bench nightly` and `bench suite`, the quality suite (it executes Python in a sandbox), and
  the prefill ladder. The AIME rescue passes ARE ported (this run's bench commits): a capped,
  reasoning-only first pass gets Python's `visible_submission_messages` request, graded on top
  of the first pass, with the first pass kept when the rescue fails.
  - The in-server routes card was scoped (2026-12-15, ticket t5 of followups-1214): nine
    routes over an in-server runner (`start`, `active`, `history`, per-run detail, `pause`,
    `resume`, `skip`, `cancel`, `stream`), with NO engine concept — Python's runner drives
    the server's own HTTP chat API (`mtplx/benchmarks/runners/aime.py`, registered at
    `mtplx/server/openai.py:55146+`). Any faithful port needs a new cross-crate interface —
    a public runner module in `mtplx-bench` consumed by `mtplx-server`, or duplication
    (rejected) — roughly 600–1200 lines across 2–3 crates including the SSE controls. The
    open design question (which crate owns the run state machine) must be answered before
    coding; t5's stop report carries the full route table with file:line schemas.
  - **Answered 2026-12-15: `mtplx-bench` owns the run state machine.** Extend its `Runner` with the
    control plane and add the registry hub there; `mtplx-server` contributes the nine routes and
    holds one `Arc<AimeRuns>` in `AppState`, driving the runner over loopback HTTP exactly as
    Python's in-server runner does. The three constraints that decide it: a run must survive the
    client disconnecting (the hub spawns the detached task and treats subscribers as optional, so a
    disconnect only unsubscribes); the CLI must not duplicate the lifecycle (both entry points call
    the same `Runner`); and `mtplx-bench` stays MLX-free because it gains no dependency — it is
    already an HTTP client, `axum` remains a dev-dependency, and the server-hosted runner reaches
    generation through its own chat route rather than through engine types. Rejected: **server owns
    it** (relocates ~1,300 contract-tested lines, breaks `cargo test -p mtplx-bench`'s model-free
    fixture harness, makes `bench aime` require the routes on the target when today it works against
    any OpenAI endpoint, and contradicts the CLI decision above — at least 1,600 lines of churn);
    **engine owns it** (the machine is prompts, grading, JSONL and an HTTP client, none of it
    scheduler domain, ~1,000 lines of dataset and validator assets dragged into `mtplx-engine`, and
    an in-process submit escapes the loopback shape the fixtures replay); **a new `mtplx-aime`
    crate** (~80 lines of packaging that buys nothing). Priority sits below the speed work: the
    rescue pass and per-request ids completed the CLI path, so what the routes still buy is the
    app's benchmark tab and attaching to a run another client started.

### Phase 8 — profile-driven optimization of all the port's code

The last stage covers every crate: `mtplx-mlx`, `mtplx-qwen4`, `mtplx-engine`,
`mtplx-server`, `mtplx-cli` and `mtplx-app`. It runs after phase 7's families are in and
before Python is removed, so Python is still there to measure against.

1. **Profile a fixed workload set** with the release binary. Each workload uses the
   section 7 tools: a CPU profile, a Metal System Trace and page-in counts, plus heap
   profiles for the server.
   - Prompts of 128 to 22.5K tokens, each cold (first touch) and warm.
   - AR, MTP and block drafting.
   - 1 to 4 concurrent streams.
   - MP-M5 with the BF16 pack. MP-M2 with its FP16 pack, only when the user allows a
     production pause there. Run on MP-M2 on 2026-12-13/14: "MP-M2 at 6b984dda" in
     section 7.
2. **Rank the hot spots** by their share of wall time in those profiles, and write the
   ranked list into this document before changing any code. (Done on MP-M5, 2026-12-13: §7, "Phase 8 profiles: the workload set
   and the ranked hot spots".) Re-score the study's ranked
   list (its section 5) against these profiles too: most of it was measured on a
   synthetic trunk at fixed commits, not on the port as it then stands.
   - GPU: kernel time, launches per step, idle gaps between command buffers.
   - Memory and I/O: page-ins of the n-gram table and weights, peak memory.
   - CPU: graph build per step (study section 4.9), PLE hashing and gather, the
     tokenizer and encoder, sampling, scheduler decisions, SSE serialization, heap
     allocations per token.
   - **Zero-copy candidates** (2026-12-12, read from the code; sizes from the pack config,
     times estimated at about 600 GB/s and not yet measured). Prefetch moves SSD→RAM
     reads earlier; zero copy removes RAM→RAM copies. They meet at the GPU, where a Metal
     buffer must be resident. So the n-gram table keeps its prefetch and a small CPU
     copy, and never becomes a no-copy GPU buffer over the map: that would pin all
     12.8 GB, against the choice to keep the table on SSD.
     1. *Session restore from SSD* (phase 4's `mtplx-bank` store `load`, the engine's
        `ssd.rs` `array_of`, `words_of` and `le_bytes`). A restore copies four times: a
        `fs::read` per block, the join, the per-word conversion, `Array::from_slice`. A
        save copies two or three times. A 22.5K-token entry is about 0.5 GB (KV
        20 KiB a token, about 460 MB, plus 60 MiB of GDN state). Fix: map the block
        files, hash the mapped bytes, and reinterpret them in place (little-endian, so
        no conversion), for one copy into MLX, or none if MLX can wrap page-aligned
        external memory. On an SSD hit, advise every block at once. Metric: time to
        first token of a resumed 22.5K session.
     2. *Batched decode, 2+ lanes* (`model.rs` lanes forward, `GdnCache::stack` and
        `split_into`). Each step, every GDN layer (30) concatenates each lane's f32
        state, 2 MiB a layer and 60 MiB a lane, then splits it back into views, so the
        next step copies again. That is about 0.2 ms a lane a step, double the state
        traffic the kernel itself needs. `PleCache::stack` does the same on a small
        scale. Fix: one persistent `[max_lanes, …]` state per layer, a row per lane,
        updated in place (a donated `slice_update`, or a kernel that takes row indices).
        Metric: ms a token at 2 and 4 lanes; a Metal System Trace should show the
        concatenations.
     3. *Weight load* (`weights.rs`, `Array::load_safetensors`). One copy from file to
        MLX buffers, with the file's page cache held alongside while loading. Fix: map
        each shard and wrap it as one GPU buffer, the tensors as offset views
        (safetensors offsets are not page-aligned, so one buffer a file, or a repack).
        Gains load time and peak memory while loading; decode is unchanged.
     4. *N-gram gather* (`ple.rs` `gather`): three copies of a few KB per layer per step.
        Trim to one with reused buffers, only if a profile shows it.
     5. Not worth it: the block drafter's window concatenation, about 10 MiB a round,
        tens of µs.

     Already zero copy:
     - The KV cache is written in place and copied only when it grows, every 256 rows.
       Check that donation really happens: decode ms a token should not climb linearly
       with context because of KV writes.
     - Batched attention reads per-lane views.
     - The sampler reads the logits in place.

     The server's own token and JSON handling has not been traced.
3. **Work the list from the top.** Each item gets a baseline, one change, and a
   measurement against the baseline. It is kept only when it holds up under the section 7
   rules and the exact-token checks still pass. A reverted attempt is recorded with its
   numbers too, so it is not tried again blind.
4. **Gate:**
   - Every kept change has its before and after row.
   - On both Macs, tok/s and time to first token over the workload set are at or above
     Python's.
   - Tokens are unchanged on the parity cases and under concurrency.
   - The Criterion benches are checked in, so later changes start from a baseline.

## 5. Phase 1 design notes

### The model, as the Python fork computes it

Qwen4-35B-A3B (`mtplx/models/qwen4_exp.py`): hidden 2048, 40 layers in the pattern
GDN, GDN, GDN, full attention (×10), every layer MoE (256 experts, top 8, plus a gated
shared expert), vocab 248,320, bf16 activations, 8-bit affine group-64 weights.

1. **Embedding**: 8-bit quantized `embed_tokens`, no scaling, then tiled ×4 into the
   hyper-connection streams (`[B, S, 8192]`). There is no input/post-attention norm and
   no final `model.norm`: each block's `hc_norm` and the final mixer play those roles.
2. **Hyper-connections** (`GatedResidual`): `normed = rms_norm(x as [4, 2048]) * hc_norm`;
   `mix = sigmoid(up(silu(down(normed) / 4)))`; `mixed = mean_streams(mix * normed)`;
   `inject = 2 * sigmoid(block_inject(normed) / 4)`; write
   `hyper + block_out[None, :] * inject[:, None]`. The final mixer has no inject.
3. **PLE on layer index 1** (`ple_layer_ids` is one-based): 16 hashed n-gram row ids per
   token (bigram and trigram heads, multipliers/primes/offsets stored in the pack, EOS
   resets the history), rows read from the 12.8 GB 4-bit `ngram-table.safetensors`
   (mmap, never loaded whole) and dequantized with `mx.dequantize`; then a key/query
   gate, `sqrt(|g|)·sign(g)`, sigmoid, and a dilated (3) depthwise conv (kernel 4).
4. **GDN layers**: `in_proj_qkv/z/a/b`, depthwise conv (kernel 4, state of 3 rows), L2-norm
   of q and k in float32 (`q` scaled by `128^-0.5`), the gated-delta recurrence with
   float32 state `[32, 128, 128]` (mlx-lm's `gated_delta_step` Metal kernel, used
   verbatim through `fast::MetalKernel`), sigmoid-gated RMSNorm, `out_proj`.
5. **Full attention**: `q_proj` gives q and an output gate per head; per-head q/k RMSNorm;
   partial RoPE on the first 64 of 256 dims (θ = 1e7; text-only mrope equals plain rope);
   GQA 16:2 SDPA; `out * sigmoid(gate)`; `o_proj`. The QSA indexer leaves attention
   exactly dense while `T // 4 <= 512` (T ≤ ~2051); past that, the eager oracle
   (`_select_eager`: relu-scored mean-pooled 4-token key blocks, top 512 blocks plus the
   tail) masks the SDPA.
6. **MoE**: `softmax(gate(x), precise)`, `argpartition` top 8, renormalized,
   `gather_qmm` gate/up/down with SiLU, weighted sum, plus
   `sigmoid(shared_expert_gate(x)) * shared_expert(x)`. The same MLX ops in the same order
   (summation order follows `argpartition`'s order).
7. **Head**: final mixer, 8-bit `lm_head`, bf16 logits, `argmax` for greedy.

`generate_ar` prefills `prompt[:-1]` cache-only in chunks, then runs the last prompt
token for logits, then decodes one token at a time. The Rust engine uses the same
chunking, because chunk shapes change which matmul kernels MLX picks.

### Which Python run phase 1 is checked against

Python's default decode path routes many ops through custom Metal kernels. Most are
labelled Class A (bit-identical to the stock graph and probe-checked at first use); a
few change numerics (Class C): the wide and chunked-WY GDN prefill (prompts ≥ 128
tokens), the V3 QSA indexer scorer and selector (past ~2051 tokens), and the V3 MoE
panel. Phase 1 is plain MLX ops plus mlx-lm's stock GDN kernel, so it is gated on:

- **Stock arm (the gate)**: the Python fork with the fast paths off
  (`MTPLX_GDN_WIDE_RECURRENCE=0 MTPLX_GDN_CHUNKED_WY_NAX=0 MTPLX_V3_QSA_INDEX=0
  MTPLX_V3_MOE_PANEL=0 MTPLX_QWEN4_LAUNCH_CUTS=0 MTPLX_QWEN4_MOE_COALESCED=0
  MTPLX_V3_HC_DECODE=0 MTPLX_QWEN4_DEFERRED_COMBINE=0 MTPLX_PLE_GPU=0
  MTPLX_NATIVE_ENGINE=0`, the full list in `rust/tools/parity/README.md`). Rust must
  emit identical token ids at temperature 0.
- **Default arm (reported)**: the Python fork as it runs by default. On short prompts
  only Class A kernels and the MoE panel differ from stock; the report gives the number
  of identical tokens and the first divergence, if any. Full default-path parity is
  phase 5's gate, when the Class C kernels are ported.

Prompts in the phase 1 gate stay under 2,048 tokens (dense attention); one long-context
case exercises the eager indexer and is reported, not gated.

### Phase 1 as built: limits carried into later phases

- **Context is capped at 2,048 tokens**, the dense-attention limit. A longer prompt is
  refused with a 400, and generation stops at the cap with `finish_reason: "length"`.
  The QSA indexer and its cache, and with them prompts past 2,048 tokens, move to
  phase 3b, after the scheduler.
- **No tool calls and no media.** A request with `tools`, or with image, audio or
  video parts, is refused with a 400. The encoder already renders tool schemas,
  assistant tool calls and tool results like Python's (the parity cases cover them);
  parsing tool calls out of the output is phase 6.
- **`n` must be 1**; `logprobs` is not returned.
- **Sampling runs on the host**: top-k, then top-p, over the last row's logits, with
  a splitmix64 generator seeded by `seed`. A seeded request repeats exactly within
  the Rust port, but sampled tokens do not match Python's MLX generator; only
  temperature 0 is checked for parity.
- **The engine serves one request at a time**; others wait in its queue
  (`queued_requests` in `/health`). Concurrency is phase 3a.
- **Weights are read at load**, so `/health` says `ready` only once the trunk is
  resident and `load_seconds` is the real load time.

### Phase 1 results (2026-12-11, MP-M5, Optimized-Quality pack)

| Check | Result |
|---|---|
| Encoder: Rust vs `encode_qwen4_chat`, 10 cases | 10 of 10 identical prompt ids |
| 4-layer slice: per-layer dumps, forwards 0 to 3 | every array bit-identical to the stock arm |
| Full model, Rust vs Python **stock arm**, 3 cases × up to 128 greedy tokens | 3 of 3 identical (128, 49 and 128 tokens; same text and finish reasons); top-1 logit gap 0.0000 at every step |
| Full model, Rust vs Python **default arm** | first divergence at tokens 55, 8 and 24 |
| Python default arm vs Python stock arm | the same three divergences, with the same picks and margins: the default arm's kernel lanes change the numerics, not the port |
| `openai` 3.66.0 client against `mtplx-rs serve` | model list, a streamed completion (reasoning and content split, usage on the last chunk) and a non-streamed one |

The Rust port runs on the mlx-rs fork. The Python runs used the runtime venv's MLX 0.32.2, with
`MLX_ENABLE_TF32` unset in both processes.

## 5b. Phase 2 design

### Python's MTP path, as the Rust port follows it

The server reaches `generate_mtpk` (`mtplx/generation.py`), depth 3, verify strategy
`batched` for Qwen4, MTP history policy `committed`. On the stock arm with context copy
and the lookup chain off (`rust/tools/parity/stock-mtp.env`) every round is:

1. **Draft.** The head reads the trunk's widened stream after its last layer (before
   the final mixer) at the round's last committed position and the embedding of the
   round's first token: `x = fc_hidden(rms(h)).per-substream + fc_embedding(rms(emb))`
   (the two `pre_fc_norm` weights shifted by one at load). One full-attention decoder
   layer with the head's own weights (trunk layer code, no PLE, 8-bit gs64 quantized
   modules), then the head's own mixer and the trunk's `lm_head`. Depth `i + 1` reads
   the head's own pre-mixer output of depth `i` and its argmax token. The head's
   attention cache keeps one row per position `t`: (trunk hidden at `t`, token at
   `t + 1`), roped at `t`; prefill seeds the prompt's rows.
2. **Verify.** One trunk forward over the first token and the `k` drafts, logits for
   every row. Draft `j + 1` is accepted when it equals the argmax of row `j`; the
   count stops at the first mismatch or an accepted stop id.
3. **Commit.** Keep `1 + accepted` rows: attention caches are trimmed
   (`KvCache::trim`); GDN layers rebuild their conv tail from the cached rows and the
   kept ones and run the delta-rule kernel again from the pre-verify state over the
   kept rows (the verify captured its inputs); PLE layers rebuild their conv tail and
   n-gram history. No repair forward. The head's cache is cut back to the round's
   authoritative row and gains the trunk hidden of each accepted draft's position.
   A round that drafts nothing (`k = 0`: at the context's end, or before a position a
   token policy overlays) still runs that authoritative row, alone or in a batched
   round, so the head stays one row behind the trunk and a bank commit can publish
   the turn's end. A real-model test checks the offset (`#[ignore]`, run by hand under
   the model-load lock); it passed on MP-M5 on the Quality pack (2026-12-13).
4. The argmax of the last kept row (the correction, or the bonus when every draft
   held) is the next round's first token.

### Python's block-drafter path, as the Rust port follows it

`generate_mtpk` hands greedy Qwen4 requests to `generate_block_draft`
(`mtplx/block_draft/serve_loop.py`) when the pack has `block_drafter/`. The default
server round is one compiled program (`MTPLX_FUSED_GDN_INPROJ=1`); the Rust port
follows the non-fused round on plain ops, which the stock arm runs
(`rust/tools/parity/stock-block.env`):

1. **Taps.** Every trunk forward also returns, per position, the mixed attention input
   of layers 20, 24, 28, 32 and 36 (the taps of layers 19, 23, 27, 31 and 35;
   `attn_hyper_connection(h)[0]`, none of them behind a PLE block), concatenated to
   10240 columns.
2. **Observe.** For committed positions the drafter computes
   `context = hidden_norm(fc(taps))` and, per drafter layer, roped `k_norm(k_proj)` keys
   and `v_proj` values into its ring (no input norm and no convolution on this path).
3. **Propose.** The block is the anchor (the token emitted last, at the ring's end) and
   seven `<|MASK|>` tokens, embedded with the trunk's embedding. Five layers of
   attention over the ring and the block (causal in the block, window 2048) and a
   SwiGLU MLP, each sublayer wrapped in a gated causal convolution (kernel 2, groups of
   16 channels; one side before the sublayer and one after, kernels predicted from the
   sublayer's input). The trunk's `lm_head` scores the seven mask rows; the top 16 of
   each row and a pairwise selector (rank 256) give a `[7, 16, 16]` transition table;
   a greedy walk over it gives the drafts.
4. **Verify and commit** as MTP does, over the anchor and `width - 1` drafts (width 8 on
   M5-class Macs, 4 on others: Python's fixed greedy widths). The drafter then observes
   the taps of the kept rows; its ring needs no rollback.

The drafter is quantized at load (affine, 4 bits, groups of 64) except its
convolutions and selector, as `load_or_cached_block_drafter` does. Its numerics
change only which drafts are proposed, never the output.

### Lossless only if verify rows equal decode rows

Every emitted token is a trunk argmax, but of a row from a `1 + k`-row forward, while
phase 1 AR computes every row in a one-row forward. MLX picks other kernels for more
rows (`quantized_matmul` with M > 1 accumulates in another order: Python's issue #700,
`mtplx/row_stable_verify.py`; dense `matmul` moves from gemv to gemm), so a verify row
can differ in the last bits from the decode row and flip a near-tie. Python hooks
quantized matmuls and the attention gate during greedy verify; bf16 matmuls, MoE
gathers, the GDN conv and SDPA with several query rows are not hooked, and no Qwen4
MTP-versus-AR measurement exists. The Rust port measures it first: Rust MTP against
Rust AR on the parity cases; any divergence is traced with layer dumps of the verify
rows against the one-row rows, and closed per op (row-by-row matmuls where they are
cheap, a port of Python's row-stable quantized-matmul kernel where they are not).
Splitting the whole verify into one-row forwards would be exact but would remove the
speedup.

Measured on the three parity cases (traces of every emitted row on both sides):

- **Python does not reach identity either.** Its MTP run leaves its own AR output at
  tokens 19, 8 and 41, its block-drafter run at 19, 8 and 24, each at a near-tie (the
  AR row's top two 0.125 to 0.25 apart). `exact_verify_required` in
  `mtplx/attention_context.py` records the same: the guard "never delivered MTP==AR
  greedy identity (cross-M frame flips survive stock kernels)". No Python verify row
  of these runs is bit-equal to its one-row row past the first token.
- **Rust's verify rows now equal its one-token rows, bit for bit.** Layer dumps of the
  first MTP verify (`--dump-dir` with `--mtp-depth`, with probes inside every layer)
  against the one-token forwards of the same tokens (`compare_verify_rows.py`) found,
  past the quantized projections that Python's `row_stable_verify` already covers:
  - the hyper-connection read's three dense bf16 projections (`input_mix_weight_down`,
    `input_mix_weight_up`, `block_inject_weight`), which MLX computes with a GEMM at
    several rows and a GEMV at one; a few outputs round otherwise (the single-user
    case's first verify: row 2 at layer 33);
  - in the block drafter's 8-row verify, the experts: 8 rows of 8 routes reach
    `SwitchGLU`'s 64-route threshold and take the expert-sorted `gather_qmm`;
  - and attention: 8 query rows at GQA 8 pass MLX's vector-kernel bound
    (`rows * gqa <= 32`) and take its composed fallback.

  `mtplx_mlx::RowStable`, held around both verify forwards (greedy only; never
  prefill), now covers all of them: quantized and dense projections one row at a
  time, attention one query row at a time over the keys a one-token decode at its
  position sees, and the unsorted expert call at any width. Every verify row is then
  bit-identical to its one-token row, and both drafters' output is the one-token
  output (results below). `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` turns it off, as it
  turns off Python's row-stable quantized projections.
- **Why Rust and Python verify rows differed.** Besides the GEMM above (Python's
  stock arm turns its verify-width read, `hc_verify_read`, off), Python's eager
  verify computes the hyper-connection inject and mix gates with
  `qwen4_exp._verify_inject` and `_verify_silu_div`. Both are `@mx.compile`d to match
  the compiled verifier, where MLX's fused sigmoid uses a fast exp that rounds some
  bf16 inputs unlike the standalone sigmoid both one-token forwards use. With them run
  eagerly (`reference.py --eager-verify-gates`), Python's verify forward was
  bit-identical to the Rust port's (then row-stable in its quantized projections
  only): 1,611 of 1,614 dumped arrays, the other three dump artifacts. The
  attention output gate is not a cause: Python's `precise_attention_gate` equals the
  standalone `output * sigmoid(gate)` on every bf16 gate value.

### Checks

| Check | How |
|---|---|
| Rust MTP vs Rust AR | `mtplx-rs parity --mtp-depth 3` against the AR results file, `compare` |
| Rust MTP vs Python AR (stock arm) | the same file against `py-stock-128.json` |
| Acceptance and tok/s vs Python MTP | `reference.py --mtp-depth 3` with `stock.env` and `stock-mtp.env`, then `compare` (prints acceptance per case and overall, and wall tok/s) |
| Rust block drafter vs Rust AR and Python | `mtplx-rs parity --block-width 8` against the AR file; `reference.py --block-width 8` with `stock.env` and `stock-block.env` for acceptance and tok/s |

### Phase 2 results (2026-12-11, MP-M5, Optimized-Quality pack, stock arm)

The three parity cases, up to 128 greedy tokens each (single-user, system-and-user,
code-question). Rust and Python one-token decoding stay identical (3 of 3, top-1
logit gap 0 at every step). Where each speculative run leaves that output:

| Run | Leaves the one-token output at token |
|---|---|
| Python MTP, depth 3 | 19, 8, 41 |
| Python block drafter, width 8 | 19, 8, 24 |
| Rust MTP, depth 3, row-stable verify off | 19, 8, 24 |
| Rust block drafter, width 8, row-stable off | 19, 8, 24 |
| Rust MTP, depth 3, row-stable verify (default) | never: 3 of 3 identical, top-1 gap 0.0000 at every step |
| Rust block drafter, width 8, row-stable (default) | never: 3 of 3 identical, top-1 gap 0.0000 at every step |

Every part is a near-tie: the one-token row's top two are 0 to 0.25 apart. With
row-stable verify every verify row is bit-identical to its one-token row
(`compare_verify_rows.py` on the single-user case's first MTP verify: every probe of
every layer and the logits), so no near-tie can flip.

Acceptance, over all three cases. Python's runs part from the one-token text at the
tokens above and draft over their own text after that, so this is not like-for-like;
a teacher-forced measurement (both drafters over the same token sequence) would be.

| Drafter | Rust (row-stable, the one-token text) | Python |
|---|---|---|
| MTP, depth 3 | 40.0% (164/410); depth 1: 69.6% | 38.2% (160/419); 73.8% |
| Block drafter, width 8 | 24.7% (192/776); depth 1: 67.3% | 22.4% (187/833); 68.9% |

Speed, from a back-to-back sweep on a quiet machine (production idle) before
row-stable verify went in: tokens per second over cases 2 and 3 (the first case
carries the warm-up), wall time with prefill.

| Decode | Rust | Python |
|---|---|---|
| One token at a time | 51.0 | 39.9 |
| MTP, depth 3 | 57.0 (6.3 ms drafting + 31.1 ms verify per round) | 32.7 |
| Block drafter, width 8 | 73.5 (4.2 + 29.4 ms per round) | 45.9 |

Row-stable verify runs every projection, attention and expert call of a verify once
per row, so it costs launches; on a shared machine the 128-token identity runs took
3.4 s (MTP) and 4.7 s (block drafter) for the single-user case with traces on, slower
than one-token decoding. Its cost on a quiet machine is measured next. Python gets
the quantized projections' numerics from one launch with its row-stable `qmv` Metal
kernel (`mtplx/row_stable_verify.py`); that kernel, and single-launch equivalents for
the dense hyper-connection read and attention, are phase 5 work (done in phase 5 item 6;
the experts were already one call).

Against the phase 2 gate: identity with one-token decoding is met for both drafters
(Python meets it for neither); acceptance is 1.8 points above Python for MTP and 2.3
above for the block drafter, over different texts; tok/s with row-stable verify is
measured next.

### Phase 2 limits

- Speculation serves greedy requests (`mtplx-rs serve --mtp-depth N` or
  `--block-width N`, one drafter at a time); sampled requests
  keep the one-token path (Python's sampled MTP with rejection sampling comes later).
- No adaptive depth or width and no context-copy or lookup-chain rounds yet; the
  block drafter runs the plain-op round, not the fused program or its Metal kernels,
  and holds one window of context (the trunk's dense attention limit).
- Layer dumps work on the one-token and MTP paths, not yet the block drafter's. A trace
  (`--trace`) works on all three: the speculative ones record each emitted token's
  verify row and each round's verify input.
- Row-stable verify trades speed for exactness until phase 5: every projection and
  attention call of a verify runs once per row (see the speed table). Phase 5 item 6
  makes them single launches.

## 5c. Phase 3a design

### Stage 1 as built: interleaved lanes

The engine thread serves up to 16 requests at once. Each request is a lane
(`mtplx-engine/src/lane.rs`) that runs in steps: one 2,048-row prefill chunk of the
prompt but its last token, then the last token with the first emitted token, then one
decode step (a token, or one MTP or block round). A lane runs the forwards its path runs
alone, in the same order, on its own caches; `generate`, `generate_mtp` and
`generate_block` now drive one lane to its end. So a request's tokens do not depend on
which other lanes run between its steps, and with row-stable verify its greedy tokens
under concurrency are its solo tokens. `mtplx-rs concurrency` serves a results file's
prompts alone and then together and fails if any request's tokens differ.

Between steps the thread takes new requests, drops cancelled ones and asks the policy
(`mtplx-engine/src/scheduler.rs`, Python V3's `_choose_next_action` and prefill
selection, no MLX) what runs next:

- a decode round over every decoding lane when one has waited 120 ms for its turn;
- else a prefill step when a prefill has at most 1,024 tokens left or is foreground;
- else a decode round right after a prefill step;
- else a prefill step while prefill time stays within half the decode time;
- else whichever phase did not run last.

The prefill to run is a starving one first (a deficit of four 2,048-token quanta), then
the higher priority, the fewest tokens left, the earlier request; the pick's deficit
drops a quantum and every other prefill's grows one. A decode round steps its lanes in
priority, then arrival, order. Admission is first come, up to 16 lanes.

Priorities come from `X-MTPLX-Priority` or `metadata.priority`, with Python's words
(`high`/`urgent`/`interactive`/`1`, `normal`/`default`/`standard`/`0`,
`low`/`background`/`batch`/`-1`). High is foreground: Python maps it to
`RequestPriority.INTERACTIVE`, which its enum does not have. A client that disconnects
cancels its request, also while the request waits or prefills and has no token to send.
`/health` reports the requests holding lanes and the scheduler's counts.

The first head-of-line fix has no separate knob here: there is no solo path for a long
prefill to hold, since every request is a lane and the policy decides after every chunk.
Python's V3 serves the block drafter only to a lone request; here block lanes
interleave like the others.

### Not in stage 1

- Batched forwards. Lanes step one at a time with batch 1. Under row-stable greedy
  verify a batch of B rows runs B per-row projections, so batching would save launches
  but not weight reads; the gain waits for phase 5's row-stable kernels. Stage 2 runs the
  decoding lanes as one forward over merged caches (per-lane offsets, GDN state
  concatenated, as Python's `BatchedQSACache`), and must still give solo tokens. Stage
  2a, below, does this for one-token lanes.
- The second head-of-line fix (a stream's end-of-turn save not waiting behind another
  request) needs the session bank: phase 4.
- Memory-priced admission, prefix coalescing, `TOOL_TURN` priority and the post-commit
  queue: nothing in the port feeds them yet.

### Stage 2a as built: batched one-token decode

A decode round runs the next forwards of its one-token lanes as one forward,
`Model::forward_lanes`: batch = lanes, one new row each. Row-wise work (embedding,
hyper-connections, projections, experts, head) runs over the batch. Each layer stacks the
lanes' GDN conv tails and recurrent states, and their PLE conv tails and n-gram
histories, along the batch axis, runs the unchanged layer code, and splits them back; the
recurrence kernel and the depthwise convs compute each batch element on its own (a unit
test checks both convs bit for bit at the model's shapes, 16 lanes against one).
Attention projects and normalizes every lane at once and rotates each at its own
position; then each lane writes its keys into its own KV cache and attends over only
those keys with the one-query-row kernel its solo decode uses, so there is no padding
and no mask. The forward runs under `RowStable` (every projection one row at a time, the
experts on the unsorted call), built so that each lane's tokens are its solo tokens.

Python keeps a merged cache across rounds and changes it only when lanes join or leave
(`merge_qwen4_caches`, `append_qwen4_slot_caches`, `drop_qwen4_batch_slots`), and its
batched AR forward runs MLX's multi-row kernels. This stage stacks and splits the GDN
and PLE states every forward instead, so lanes join and leave freely; the price is one
copy of the states per round, about 61 MiB of GDN state per lane (30 layers of
32 × 128 × 128 f32). A merged cache is worth building if the copy shows up in the
measurements.

A round with fewer than two one-token lanes that go on runs them alone. Each lane
samples its own logits row with its own sampler before the forward, and a lane that
stops or fills its budget joins no forward. A failed batched forward fails every request
in it (a lane whose own sampling fails, such as on non-finite logits, fails alone). MTP
lanes batch in stage 2b, below; block lanes still step alone.

`MTPLX_BATCHED_DECODE=0` interleaves as stage 1 did; `MTPLX_ROW_STABLE_BATCHED_DECODE=0`
runs the batch on MLX's multi-row kernels (each weight read once for every lane; a row
can round otherwise than alone), which measures what phase 5's row-stable kernels could
recover. `mtplx-rs concurrency --batching interleave|row-stable|stock` picks one per
run, and `/health` reports `batched_forwards` and `largest_batch`.

Exactness on the pack: four requests, one with a 22.5K prompt, submitted 50 ms apart,
each got its solo tokens, one-token (62 batched forwards, up to 3 lanes) and MTP3 (27
batched MTP rounds) (2026-12-12). Speed against `--batching interleave` and `stock`: not
yet measured.

### Stage 2b as built: batched MTP rounds

The MTP lanes of a decode round (past their first token) run their rounds together,
`Engine::mtp_round`. Each lane plans its round as its solo round does: k drafts, the
depth cut to the budget left and the context's room. The drafts go depth by depth, the
lanes that draft at a depth sharing one head forward (`Model::mtp_forward_lanes`, the
lanes layer path over the head's attention caches), with one wait for every lane's
drafts. Then one trunk forward verifies every lane (`Model::verify_lanes`): each lane's
first token and drafts, padded to the longest lane's rows with its first token, every
lane's cache capturing for its commit. The stacked GDN and PLE caches carry the capture,
and the split gives each lane its rows of it. Each lane then accepts over its own drafts
and commits its accepted rows: the KV trim drops the padded rows with the rejected ones,
and the GDN and PLE states are rebuilt from the captured prefix, the same rebuild a solo
round makes after a rejection. The head's history and the stream follow per lane, as
solo. Under row-stable batching the draft and verify forwards are built under
`RowStable` (`MTPLX_ROW_STABLE_GREEDY_VERIFY=0` turns it off, as for a solo verify), so
that each lane's tokens are its solo tokens. One projection keeps several rows
together: the head's `fc_hidden` reads a position's `hc` rows, which a solo draft
(outside the mode) projects in one GEMM, so under the mode each position still goes in
one call, the very call of the lane's solo draft. Under stock batching the shared
verify is not row-stable, unlike a solo verify, so stock is a baseline to measure, not a
mode that keeps greedy tokens. A lane whose solo round or commit fails fails alone; a
failed shared forward fails the lanes in it. Unit tests check, bit for bit, the
depthwise convs over 2, 5 and 16 lanes padded from 1 to 4 rows and the recurrence over 4
lanes padded from 1 to 4 rows at the model's head sizes, and `fc_hidden` over 1 to 16
lanes under the mode, each against the lane alone.

Python's `_decode_batched_mtp` drafts one K for every lane and verifies `[B, 1 + K]`,
cutting each lane's emitted tokens to its budget afterwards. The port keeps each lane's
own k, so a lane's caches after the round are its solo caches; the price is the padded
rows, none when every lane drafts the full depth. A lane whose context has no room for
the padded rows (within a round of the context limit) runs its solo round, as do the
lanes of a round with fewer than two MTP lanes. The commit's head history stays per
lane: it waits on nothing. `/health` and the concurrency report count
`batched_mtp_rounds`.

## 5d. Phase 3b design

### Stage 1 as built: the eager QSA oracle

Each full-attention layer loads its QSA indexer (`qsa.rs`, `QsaIndexer`) when the pack
carries `self_attn.indexer.*`: the ten trunk layers and the MTP head's layer, which
Python builds as a full-attention `DecoderLayer` with its own indexer and `QSACache`, so
the head's drafts select past the budget as the trunk does. (Both Qwen4-35B-A3B packs
carry indexer tensors on exactly those ten trunk layers, five each, and the head's.) A
forward projects `index_qk_proj` once, splits the four 128-wide query heads from the one
key head, and per sequence: RMS-norms the queries and rotates their first 64 dims at
their positions (the attention's own `inv_freq`); writes the keys at their absolute
positions; pools each block of four keys it completes (float32 mean, `k_layernorm`, RoPE
at the block's first position); and selects. While `T // 4 <= 512` the selection is
dense and attention runs as before. Past that, `_select_eager`'s expression gives one
boolean mask `[1, 1, S, T]` for the SDPA: float32 scores of the queries against the
pooled blocks, relu-summed over the heads and scaled by `1/sqrt(128)`, invisible blocks
at `-inf` and the `1e-12 * block` tie-break, `argpartition` for the 512 best, those
blocks' tokens plus the query's open tail, causal. The indexer's state (`QsaCache`: raw
keys, pooled blocks, their count and the float32 transposed mirror the scores read)
lives in the layer's `KvCache`, grows as `QSACache` grows (step 256, doubling) and keeps
the mirror in Python's layout. Its lengths follow the KV offset: each call clamps the
pooled count to `offset / 4`, so a trimmed cache (a rejected draft, a failed forward)
pools its blocks again from the keys the next forward rewrites, bit for bit the blocks
it had.

The selection keeps phase 2's rule that verify rows equal decode rows. Under `RowStable`
a forward of several rows takes, row by row, the steps a one-token decode at that row's
position takes: it writes the row's key, pools the block the row completes, and selects
with the row's own query against the blocks visible to it (a mask over `p + 1` keys, or
none while that decode is dense). The cache so passes through the very states a run of
decodes would, its buffer growths and the mirror's layout included, and each row then
attends alone with its mask. Without the mode (prefill chunks, the stock verify) the
rows share one selection, as Python's do. A lanes forward projects the indexer for every
lane at once and selects per lane, so each lane's selection is its solo selection.

The engine's context limit is `MTPLX_CONTEXT_LIMIT` (default 32,768, capped at the
pack's `max_position_embeddings`, 1,048,576); a malformed value fails the load. The port
has no memory-priced admission yet, so the default stays where the parity cases reach.
`stock.env` adds `MTPLX_QWEN4_QSA_POOLED_DIRECT=0` (a Metal scorer from 4,096 blocks)
and `MTPLX_QSA_PREFILL=0` (the sparse prefill lane) to keep Python on the eager
selector, and pins Python's prefill to the port's schedule: on the stock arm `_prefill`
ran the whole prompt body in one forward, while the port runs it in 2,048-row chunks.
That changes every call shape past the first chunk and the mirror's layout history, so
`MTPLX_SUSTAINED_PREFILL=1` with `MTPLX_PREFILL_CHUNK_SIZE=2048` (an explicit width,
which also stops tail coalescing) gives Python the same chunks, and
`MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE=0` keeps its dense prefill attention one call
whatever memory is free. A body of 2,048 tokens or fewer runs one chunk either way, so
the phase 1 and 2 cases are unchanged. `stock-mtp.env` turns the chunking off again, and
Python's one-forward MTP prefill refuses prompts of 16,384 tokens or more, so long MTP
runs are checked against the port's own one-token runs. Past 131,072 tokens Python's MTP
draft attends to the last 8,192 keys only (`MTPLX_QWEN4_MTP_ATTN_WINDOW`) and skips the
head's block scoring; the port's draft selects over the whole context there, so its
drafts (not its tokens: the trunk verifies them) may differ from Python's above 128K.
Unit tests check the mask against a host-built reference (top blocks by relu-summed
score, tail, causal, no row seeing past its position), the dense-to-sparse step at 2,052
keys at the pack's budget, repooling after a trim, the per-row masks and the cache's
buffers (values and layout) under `RowStable` against stepped decodes, crossing into the
sparse regime and across the pooled buffers' first growth, a row-stable sparse verify's
attention output against stepped one-token forwards, and lanes against each lane's own
forward for a decode round and a row-stable verify round, bit for bit. The host
reference prepares its own queries and pools its own blocks from the projected keys
(bf16 rounding emulated), with distinct random norm weights, so a swapped or dropped
norm fails it.

The indexer keeps one sequence per cache: a forward of several sequences in one cache is
refused (they go through the lanes path, a cache each). The MTP head takes its prompt
history in one forward whose output is dropped; the engine evaluates only the head's
cache arrays, which do not depend on the selection, so that forward's mask and attention
(a `[T, T]` plane at 22K) are built lazily and never computed. Python does not build
them at all (`_QSA_HISTORY_ONLY`). Anything that comes to evaluate that output must skip
the selection first.

Python's fast paths (pooled-direct and NAX scorers, fused and compiled indexers, gather,
flash and the sparse prefill lane) are phase 5's QSA lanes.

### Stage 2 as run: the long-prompt gate

Run on MP-M5 on 2026-12-11 with the Quality pack and a release build, one model copy at
a time beside production (`rust/tools/parity`, scripted in the session's scratchpad).
The release profile now keeps artifacts unstripped: macOS 27.2's dyld refuses stripped
proc-macro dylibs ("mis-aligned LINKEDIT string pool"), which broke every release build.

`mtplx-rs parity` now prints what the load found: QSA indexers on 10 of 10 trunk
full-attention layers and on the MTP head, and no tensor of the shards left unread.
Greedy, 64 tokens a case: the port's one-token runs equal Python's stock arm at 4,109,
8,202 and 22,555 prompt tokens; its MTP3 runs equal its one-token runs (acceptance 66.7%
at 22K, 57.4% over the three); the phase 1 short cases still equal (128 tokens). Both
runtimes find the three codes each ledger asks for (the 22K answer reaches the third as
the 64-token cap falls). A 22,577-token prompt served with three short ones, 50 ms
apart, gives every request its solo tokens, one-token (64 batched forwards) and MTP3 (30
batched MTP rounds), with 38 prefill chunks and 3 prefill preemptions.

Head-of-line, `latency.py` over HTTP against the port's `serve` and Python's server
running production's code (`~/.mtplx/overlay-hol`, the same pack, one-token, default
fast paths), medians of five, a 16-token short request:

| | Port | Python |
|---|---|---|
| Alone: first token | 93 ms | 102 ms |
| During a 22.5K prefill: first token | 667 ms | 4,082 ms |
| During a 22.5K prefill: short request done | 7,479 ms | 4,689 ms |
| The long prompt's first token | 7,400 ms | 4,220 ms |
| During a decode: first token | 113 ms | 92 ms |
| During a decode: short request done | 501 ms | 1,036 ms |
| Longest gap in the running stream | 120 ms | 80 ms |

The port answers a short request about six times sooner during a long prefill: its
prefill runs in 2,048-row chunks that the V3 policy interleaves, while Python's short
request waits out the whole prefill (its first token lands with the long prompt's). The
short request then finishes later in the port, for two reasons. The policy, ported as
Python's `_choose_next_action` has it, alternates one prefill chunk (about 0.6 s at 22K)
with one decode round once both wait, so the short request gains a token per chunk. And
the eager oracle prefills 22.5K tokens in 7.4 s against Python's 4.2 s on its fast QSA
lanes, which phase 5 ports: the port's prefill attention is MLX's unfused fallback (head
dim 256 with a boolean mask), scoring every key of the context before the mask keeps
about 2,048, where Python's sparse prefill lane reads only the kept blocks; Python also
ran its chunked-WY and wide GDN recurrences and tuned MoE prefill tiles. In the decode
case the running stream stalls while the short prompt prefills, then the two share one
row-stable forward a token, about 26 ms a round against 15 ms for one stream (the short
request's 25.8 ms a token against 15.2 alone), so the running stream's longest gap is
the short request's prefill plus one shared round, and the short request finishes in
half Python's time. Python's short request crawls at 63 ms a token while its running
stream averages 15.9 ms a token over all 256, about its solo speed. Load averaged 12 to
33 from other processes throughout, so absolute times carry noise. The least free memory
during any run was 21.5 GiB. `latency.py` now opens each long prompt with a run-unique
line: the same prompt every repeat let Python's SessionBank skip the prefill from the
second repeat on, and the port has no session cache until phase 4.

### Stage 2: decode rounds between prefill chunks

`serve --decode-per-prefill R` (default 0.5; 0 is Python V3's policy) lets decoders run
between a long prompt's chunks: after a chunk, decode rounds run for `R` times its time
(the burst of prefills since the last decode round) before the next chunk; the fast
track, the 120 ms decode pause and the time share keep their precedence, so ratios past
2 act as 2. Measured on MP-M5 the same evening, one copy at a time, medians of five; the
first V3 pass ran under memory pressure (9.5 to 14.4 s for the long prompt) and was
re-run, and the two passes at 0.5 differ by up to 1.5 s in the stream case, so other
work on the machine moves these numbers by 10 to 15%.

16-token request sent 50 ms into a 22.5K prefill (`prefill`):

| | V3 (0) | 0.25 | 0.5 | 1.0 | Python |
|---|---|---|---|---|---|
| Short request: first token | 674 ms | 680 ms | 661 ms | 663 ms | 3,862 ms |
| Short request: done | 7,305 ms | 1,494 ms | 900 ms | 893 ms | 4,361 ms |
| Long prompt: first token | 7,202 ms | 7,574 ms | 7,702 ms | 7,497 ms | 3,926 ms |

22.5K prompt sent while a 1,024-token request streams (`stream`):

| | V3 (0) | 0.25 | 0.5 | 1.0 | Python |
|---|---|---|---|---|---|
| Long prompt: first token | 7,505 ms | 9,654 ms | 11,844 ms | 13,702 ms | 4,771 ms |
| Stream tokens until then | 12 | 101 | 193 | 374 | 8 |
| Longest gap in the stream | 968 ms | 936 ms | 1,148 ms | 967 ms | 1,005 ms |

A short request now finishes in 0.9 s at 0.5 instead of 7.3 s, five times sooner than on
Python's server, for 0.3 to 0.5 s on the long prompt it ran beside: once it is done the
prefill runs alone again. The cost lands when the other request keeps decoding: a stream
already running gets 16 tokens a second instead of 1.6 at 0.5, and the long prompt
beside it waits about 1.5 times as long (1.3 times at 0.25, 1.8 times at 1.0). The
longest gap stays one prefill chunk, about a second for the last chunks of a 22K prompt,
whatever the ratio: only smaller chunks or a faster prefill (phase 5) shorten it.
Python's server behaves as V3 does once a stream runs (8 tokens in 4.8 s), and prefills
whole otherwise. The default is 0.5, the smallest ratio measured at which the short
request finishes in one decode window; 1.0 only lengthens the long prompt's wait.

### Phase 5 item 7 traced: the QSA lanes production runs

Traced on MP-M5 on 2026-12-12, before porting anything, from production's own code and
switches:

- the overlay the LaunchAgent puts on `PYTHONPATH` (`~/.mtplx/overlay-hol`, whose QSA
  files equal this checkout's but for `qsa_prefill_direct.py`'s GQA list);
- the environment that `_server_runtime_env_overrides` and the turbo profile resolve,
  with the same QSA switches for both packs;
- the device probes (`applegpu_g17s`: tensor units, MPP compile, sparse lane on).

The timings are one full-attention layer at the real geometry, prefilled chunk by chunk
with an evaluation after each, warm (the second run), against the same layer in the Rust
oracle:

- 16 query heads and 2 KV heads of 256, an indexer of 4 heads of 128;
- 8-bit group-64 projections with random weights;
- the pack has 10 such layers.

Both harnesses are scratch (a one-layer Python script and an ignored Rust test). A
real-model trace in a load slot is still to confirm the shares.

**Prefill.** Production prefills in chunks of 4,096 rows (`MTPLX_QWEN4_PREFILL_WIDE_CHUNK`,
granted per request against memory, else 2,048). A chunk takes the sparse lane when it
has at least 32 rows and either:

- its earliest query has 32,768 tokens of history, or
- it has 2,048 rows or more and reaches 4,096 tokens (`MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=4096`).

So every chunk of a 4K, 8K or 22.5K prompt takes it, the first one included, except a
short tail. The lane is four Metal kernels through `mx.fast.metal_kernel`:

1. `mtplx_qsa_prefill_mpp_scores_q16_h4d128_s8k16`, the reuse score kernel (8 or 4 key
   tiles for few rows over a long context): each row's relu-summed block scores, float32
   `[rows, blocks]`, on the tensor units, in row chunks of at most a 128 MiB plane. They
   are within 1e-4 of the eager float32 matmul, not equal to it.
2. `mtplx_qsa_prefill_topk_blocks_simd_nrt_k512_r4`: the exact 512 best blocks of each
   row, ascending, with their validity, below 8,192 blocks (32K tokens). The kept-keys
   selector serves 8,192 to 65,536 blocks, and `qsa_verify_select`'s top-k beyond.
3. `mtplx_qsa_dsplit4_merge2`: the union of two neighbouring rows' blocks.
4. `mtplx_qsa_nax_dsplit4_pair`: the two rows' attention over that union and their open
   tail, read from the KV cache in place. QK and PV run on the tensor units, the
   probabilities are float16, and the softmax is online.

Around those four:

- Python proves (1) against its tile kernel and (2) against its network selector at
  first use. Both proofs pass on M5.
- The query preparation and the pooling stay eager on this path; no kernel of theirs runs.
- Rows 32 to 63 take `qsa_nax_half2`'s other paired kernel. Chunks under 32 rows at
  2,048 tokens or more take v3's score select. At these lengths both are only chunk tails.
- The C++ `Qwen4QSASparseGQAPrimitive` (the direct tier) is not reached on M5: the flash
  tier serves first. It is the M1 to M4 lane.

**Decode and verify.** At 22.5K both cost about 1 ms a layer whether the lanes are on or
off, so they move tokens per second little and time to first token not at all:

- a one-token decode goes through v3's score select and a masked SDPA: 0.98 ms stock,
  1.05 ms production;
- a 4-row verify goes through v3's score select without the masked SDPA: 1.21 ms stock,
  0.93 ms production.

Production's verify runs inside the compiled fixed-M4 verifier, which the harness does
not reproduce. It belongs with item 6's row-stable verify.

**Measured at 22.5K**, one layer, seconds:

| Arm | Chunk | Layer | Selector | Attention |
|---|---|---|---|---|
| Python production | 4,096 | 0.100 | 0.011 | 0.078 |
| Python production | 2,048 | 0.113 | 0.014 | 0.084 |
| Python, `MTPLX_QSA_PREFILL=0` | 2,048 | 0.210 | 0.025 | 0.170 |
| Python stock arm | 2,048 | 0.221 | 0.037 | 0.170 |
| Rust oracle | 2,048 | 0.216 | 0.036 | 0.180 |
| Rust oracle | 4,096 | 0.230 | 0.038 | 0.192 |

Python's attention column at 2,048 rows includes the first chunk's dense SDPA (6.5 ms):
that chunk reaches only 2,048 tokens. The Rust rows split each chunk at the selection
(evaluated with the cache writes) and the rest of the layer, so their attention column
holds the projections as well.

The oracle costs what Python's stock arm costs (0.216 against 0.221 s), so the whole
per-layer difference is the lanes: 0.13 s a layer at production's 4,096-row chunks, or
1.3 s over the ten full-attention layers. That is about a third of the 22.5K gap (8.01
against 4.24 s to the first token). The rest is outside QSA. A process's first run
costs about twice as much on the stock path on both sides (0.43 s Python, 0.44 s Rust)
and 0.14 s on Python's lanes.

**Port order, by share of the gap:**

1. The sparse attention, kernels (3) and (4). It is class C against the oracle: the KL
   and greedy gate, behind `MTPLX_QWEN4_QSA_PREFILL_ATTENTION`. Its kernels are
   bit-identical to Python's.
2. The selector, kernels (1) and (2). Class C against the oracle, behind
   `MTPLX_QWEN4_QSA_PREFILL_SELECTOR`. With it off, the oracle's selection feeds (3) and
   (4) in the block form of Python's `eager_selector`.
3. Later, and not needed from 4K to 22.5K:
   - the kept-keys selector (32K to 262K tokens; the port selects those contexts on the
     eager path until then);
   - `qsa_nax_half2`'s paired kernel for 32 to 63 rows;
   - v3's tail and decode selectors (class C, small);
   - the verify lanes, with item 6.
4. Not QSA: production's 4,096-row chunks. The engine prefills 2,048 rows
   (`PREFILL_CHUNK_ROWS`). The last chunk decides which lane serves the prompt's tail: a
   22,554-row prefill ends in a 26-row chunk at 2,048 rows but a 2,074-row chunk at 4,096.
   So tokens equal to Python's production arm need the same chunks, or the tail lane.

**Left out:**

- the C++ primitive, never reached on M5;
- lanes production does not run at these lengths: `qsa_prefill_flash`, the gather tier,
  the fused and compiled indexers, the decode flash skip, draft rows (past 32K) and the
  MTP window (past 128K);
- S-Mode's `qsa_index_rot8`, which is phase 7.

**Path.** All four kernels take path A: Python's Metal source, byte for byte, through
`fast::MetalKernel`. The port links the same MLX, so the generated kernel is the same. No
lane needs the shim (path B).

**The C++ primitive.** The primitives track ported `Qwen4QSASparseGQAPrimitive` by path A
too (`feat/rust-port-qsa-sparse-gqa`, local, six commits on `ec5d7a3b`, handed to this
item). It is bit-identical to Python's primitive on nine recorded cases and off by default
(`MTPLX_QWEN4_QSA_SPARSE_GQA`). It is Python's direct tier, which only GPUs without tensor
units reach (M1 to M4), past 32,768 tokens of history.
- On MP-M5, production's installed `mtplx_qsa_kernels` holds only the Flash-Next (GQA 12)
  specializations, so Qwen4 never runs it there.
- The primitives track reports that MP-M2's production overlay ships the GQA-8 build and
  runs it past 32,768 tokens.
- It landed as stage 2 of this item, after the merge window of groups 1 and 2: "Item 7
  stage 2: the Steel tier" below.
- Its tokens and first-token time against Python's on MP-M2: "MP-M2 at 6b984dda" in
  section 7.

### Item 7 groups 1 and 2: the sparse attention and the selector

`crates/mtplx-qwen4/src/qsa_lanes.rs` holds the four kernels (sources under
`src/qsa_lanes/`) and their launches, and `QsaIndexer::select` hands a chunk to them.

- **When.** A forward that is not a row-stable verify takes the lane when all of these
  hold:
  - it has at least 64 rows (Python's dsplit4 width; its 32 to 63 row kernel is not
    ported, so those forwards keep the mask);
  - it passes `_qsa_large_prefill_enabled` with production's crossovers;
  - the layer has the lane's geometry (16 query heads over 2 KV heads of 256; 4 indexer
    heads of 128; budget 512; blocks of 4);
  - the queries are bf16 or f16;
  - the GPU has tensor units and the kernels passed their first-use probe.
- **What.** `Selection::Blocks` carries each row's 512 block ids (ascending) and their
  validity. With the selector, they come from kernels (1) and (2), in row chunks of at
  most a 128 MiB score plane. Without it, or past 8,191 blocks, they come from
  `QsaIndexer::eager_blocks`: the oracle's own top-k, sorted, with padding at block 0, as
  Python's `_select_eager` returns it for this lane. `attend` then runs kernels (3) and
  (4) over the KV cache in place.
- **Switches.** `MTPLX_QWEN4_QSA_PREFILL_ATTENTION` and
  `MTPLX_QWEN4_QSA_PREFILL_SELECTOR` are on by default where the GPU has tensor units, as
  Python's lane is. `rust/tools/parity/stock.env` sets both to 0, so the stock-arm checks
  stay on the oracle.
- **Fail closed.** At the first eligible chunk the four kernels run once on zero inputs
  and are evaluated, as Python's `qsa_prefill_mpp_compile_supported` probe does. If that
  fails (a Metal SDK that cannot compile the tensor-unit pipelines), the lane stays off
  and `qsa_lanes::counts().unavailable` says so, instead of the request failing.
  `counts()` also counts the Metal selections, the eager selections and the sparse
  attentions, Python's lane counts.
- **Exactness.** Each kernel is bit-identical to Python's:
  - `rust/tools/parity/qsa_lanes_ref.py` runs Python's lane on seeded inputs and records
    each kernel's source digests and each stage's output digests in
    `qsa-lanes-ref.json`. There are five cases: a context just past the budget, an odd
    row count, the 8- and 4-tile reuse variants, and a production-shaped 4,096-row chunk.
  - `qsa_lanes::tests::stages_match_python` draws the same inputs and matches every
    digest.
  - Against the oracle the lane is class C. The scores are within 1e-4 of the float32
    matmul (Python's own bound), and the top-k is exact over those scores (the oracle's
    `score - block * 1e-12` tie-break). The attention is within 0.002 (largest) and
    1.1e-4 (mean) of the masked SDPA over the same blocks (float16 probabilities); the
    test's bounds are four times those.
  - `qsa::tests::the_block_form_carries_the_masks_selection` checks that the eager block
    form is exactly the mask's selection.
  - `qsa::tests::a_wide_chunk_past_the_crossover_selects_blocks` runs `select` on a
    2,048-row chunk reaching 4,096 tokens. It takes the Metal selector, and its blocks
    equal the eager block form on at least 95% of rows (the scores differ within 1e-4, so
    near-ties may swap). A 32-row chunk and a layer the lane does not fit keep the mask.
  - All of these and the rest of `qsa::tests` and `qsa_lanes::tests` pass on M5
    (macOS 27.2, MLX 0.32.2).
- **Gates.** `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D
  warnings` (the workspace's pedantic level) passes; `cargo test --workspace` passes, 262
  tests. `qsa.rs` and `qsa_lanes.rs` are also free of nursery warnings.

**Measured.** One full-attention layer at the real geometry, warm, as in the trace above
(seconds a layer; Python's production arm prefills in its 4,096-row chunks, the stock
arm and the port in 2,048-row ones unless the chunk column says otherwise):

| Prompt | Chunk | Python production | Python stock | Python stock + lane | Rust oracle | Rust lane |
|---|---|---|---|---|---|---|
| 22.5K | 2,048 | 0.113 | 0.221 | 0.112 | 0.216 | 0.114 |
| 22.5K | 4,096 | 0.100 | | | 0.230 | 0.098 |
| 8K | 2,048 | 0.031 (4,096) | 0.042 | | 0.040 | 0.032 |
| 4K | 2,048 | 0.023 (4,096) | | | 0.015 | 0.014 |

- "Python stock + lane" is `stock.env` with `qsa-lanes.env` (the four kernels, nothing
  else). It ran the lane on every wide chunk: 20 Metal selections and 20 sparse
  attentions over two runs.
- At 4,096-row chunks the port's lane matches Python's chunk for chunk: each of the five
  full chunks costs 11.6 to 20.3 ms against Python's 12.0 to 20.6 ms, 0.3 to 0.5 ms less.
- At 4K a single 4,096-row chunk on Python's lane (0.023 s) costs more than two 2,048-row
  chunks on the oracle (0.015 s). The port's lane serves only the second of its two
  chunks there, which reaches 4,096 tokens.
- Decode and verify stay off the lane. A one-token decode costs the port 0.44 ms at
  22.5K (Python stock 0.98, production 1.05). A 4-row verify costs 0.62 ms (Python
  1.21 and 0.93).
- A process's first lane chunk pays the kernels' compilation and the probe: 0.48 s, then
  0.14 s for the 8-tile score variant at 16K tokens. Python's first 4K run of the same
  layer took 4.2 s on its lanes.

**On the real model.** The Quality pack on MP-M5 beside production, under the load lock,
binary 0bdc84d7. Prompts are the ledger cases of 4,131, 8,224 and 22,577 tokens; 64
greedy tokens.

- **Token parity.**
  - The lanes against Python's lane (`stock.env` then `qsa-lanes.env`): 3 of 3 identical.
  - The same with MTP depth 3: 3 of 3 (acceptance 58.2%, 121 of 208).
  - The oracle (both switches 0) against Python's stock arm: 3 of 3.
  - Short prompts with the lanes against `py-stock-128.json`: 3 of 3.
  - Python's own lane changes the greedy tokens against its stock arm at 8K and 22.5K
    (not at 4K); the port reproduces each Python arm.
- **Concurrency.** Four mixed requests 50 ms apart, the lanes on: every request gets its
  solo tokens, plain and with MTP depth 3.
- **KL.** Every comparison is teacher-forced against the oracle's log-probs, prefilling
  in 2,048-row chunks, with two references beside the lane: the oracle against itself (a
  control) and the oracle with nothing changed but its masked SDPA run in float32 (a more
  exact oracle: the floor any change to attention arithmetic meets).

  | Positions | Count | Lane | Float32 oracle (floor) | Control |
  |---|---|---|---|---|
  | Prompt rows of the ledger prompts (§4.2's gate): every third row from 2,048, and chunk ends | 9,606 | mean KL 0.693, top-1 77.97% | 0.682, 77.55% | 0, 100% |
  | Decode, Python stock's 64-token continuation of each ledger prompt | 192 | 1.58e-3, 190 of 192 | 1.35e-3, 189 of 192 | 0, all |
  | Decode, the ledger prompts' own text after a 4,096, 6,144 or 12,288-token prefix | 12,401 | 0.675, 77.95% | 0.697, 78.00% | 0, 100% |
  | Decode, natural text after a 6,144 or 12,288-token prefix | 12,367 | 1.024e-2, 96.22% | 1.023e-2, 96.26% | 0, 100% |

  - **The harness is sound.** Every control is exactly 0. On prompt rows the first 2,048
    rows run the same code in both arms (the lane serves no row there), and their KL is
    exactly 0 on all 2,052 sampled rows. The ledger's decode dump ran without the 2 GiB
    MLX cache cap its compares ran with, so its 0 also shows the cap changes nothing.
  - **The ledger prompts are a stress case.** They are synthetic records of random ids
    ("amber-776: record 00083: orchid-2080."), unpredictable by construction: every arm
    is right on the text 28 to 31% of the time, at about 2.7 nats of entropy, among
    near-ties that any perturbation flips. There the lane and the floor sit at 0.7 nats,
    on prompt rows and at decode positions alike.
    - On prompt rows the KL is flat from the first row of every sparse chunk, 0.54 to
      0.83 in each 512-row quarter, and far lower at chunk-end rows (0.005, 0.18 and 0.20
      by prompt).
    - At decode positions it does not decay with distance from the prefix: 0.745 over
      the first 512, 0.668 after.
    - Python stock's own continuation is low-entropy text where every arm agrees, hence
      the 192 positions' small KL. It is no gate.
  - **Natural text** is the plan's prose (three `docs/plans` files besides this one and
    the README files) interleaved with Rust and Python source (`qsa.rs`, `gdn.rs`,
    `scheduler.rs`, `attention_math.py`, `block_attention.py`, `cache_state.py`) in
    pieces of about 1,500 tokens, tokenized by the pack's own tokenizer, 8,224 and 22,577
    tokens long:
    - The lane sits on the floor. Mean KL by prompt is 8.25e-3 and 1.064e-2 (floor
      7.20e-3 and 1.085e-2); over the first 512 positions 1.23e-2 (floor 1.20e-2), after
      them 1.006e-2 (1.007e-2).
    - Top-1 against the oracle: 11,900 of 12,367 against the floor's 11,905. Each arm
      disagrees with the oracle about 465 times, so the 5 are noise (about ±30).
    - Right on the text: the lane 75.80%, the floor 75.76%, the oracle 75.69%.
  - **The absolute gate cannot be met at these lengths by any arm.** §4.2 asks mean KL ≤
    0.002 and top-1 ≥ 98.5%; the more exact oracle gives 0.0102 and 96.26% on natural
    text. Past 2,048 tokens any change to attention arithmetic moves this model about
    0.01 nats on natural text and 0.7 on the stress case: QSA's discrete block
    selection, re-chosen at every row and decode step, amplifies it. Python's lane does
    the same against its stock arm, changing the greedy tokens at 8K and 22.5K, and
    Python production runs that lane.
  - **No-model probes at production geometry** (2,048 rows at 2,048 and at 20,480
    tokens, a cache exactly as long as the context):
    - The selection is causal and per row. No selected block is past a row's visible
      blocks, and every row's 512 equal an exact float32 top-512 of the same scores.
    - No row sees the next token, even with each row's query aimed at that token's key.
    - Over the same selection, the lane's attention is within 8.3e-4 (mean) of float32
      SDPA. MLX's bf16 SDPA, the oracle's, is within 6.9e-3.
  - **The gate: the noise floor, adopted by the user** (2026-12-13; "The KL gate past
    the first chunk" in phase 5). The lane passes it, so the lanes stay on by default.
    - Decode positions on natural text, at least 8,192 of them: the lane's mean KL at
      most 1.5 times the float32 oracle's (measured 1.00 times), its top-1 within 0.25
      points of the floor's (measured 0.04 below), and its accuracy on the text no lower
      than the oracle's (0.11 points better).
    - Reported beside it: §4.2's absolute bounds on prompt rows, which the lane fails
      (0.693, 77.97%) and so does every arm, the float32 oracle included (0.682,
      77.55%); and the ledger's decode positions as the stress case (0.97 times the
      floor).
- **Time to first token.** `ttft.py` over HTTP, three rounds each, medians in seconds,
  16 tokens; the port's `serve` at 0bdc84d7 against Python's server, both with a 48 GiB
  memory limit, the wired limit unset (each engine clamps it to the memory limit) and
  keepalive off; Quality pack; load 3.8 to 5.3:

  | Prompt | Oracle | Lanes | Python |
  |---|---|---|---|
  | 61 tokens | 0.117 | 0.118 | 0.120 |
  | 8,249 tokens | 2.608 | 2.509 | 1.530 |
  | 8,249 tokens, repeated | 2.550 | 2.453 | 1.468 |
  | 22,586 tokens | 8.211 | 6.989 | 4.044 |
  | 22,586 tokens, repeated | 8.267 | 7.076 | 4.202 |

  - The lanes take 1.19 to 1.22 s off the 22.5K prompt, 29% of the gap to Python
    (the trace's estimate was 1.3 s), and 0.10 s off 8K.
  - The oracle's and the lanes' outputs are identical at every length.
  - Decode does not move: 16.4 ms a token at 22.5K on both (Python 9.1 to 11.3).
- **The 22.5K prefill by layer kind** (22,577 tokens, two reps each; the split's
  per-module syncs add about 0.9 s to the port's total).
  - The port, in 2,048-row chunks:

    | Seconds | Lanes | Oracle |
    |---|---|---|
    | Prefill, unsplit | 6.78 to 6.88 | 8.16 to 8.19 |
    | Full attention (QSA) | 0.94 to 0.99 | 2.35 to 2.41 |
    | GDN | 2.26 to 2.35 | 2.37 to 2.42 |
    | MoE | 2.94 to 3.02 | 3.05 to 3.09 |
    | Hyper-connections | 1.43 to 1.46 | 1.48 to 1.49 |
    | PLE | 0.09 to 0.10 | 0.10 to 0.11 |

    The lanes cut full attention by 1.4 s and change nothing else.
  - Python's split harness does not reproduce its server. It prefills the prompt in
    7.35 to 7.47 s at 2,048-row chunks and 6.62 to 7.08 s at 4,096, against the server's
    4.04 s to the first token. The harness ran without compile. Its full attention cost
    what the stock arm's does (2.28 to 2.46 s; 0.22 s a layer in the trace above, against
    0.11 on the lane), so its lane most likely did not run, and it may miss more. It did
    run the product profiles' `SUSTAINED_PREFILL_ENV` (`MTPLX_SUSTAINED_PREFILL=1`), so
    it chunked as production does; without that, Python prefills the prompt in one
    forward. Its per-kind times compare two harnesses, not the port against the server,
    and are not used here.
  - Where the remaining 2.95 s between the port's lanes (6.99 s) and Python's server
    (4.04 s) goes is open. It needs a trace of the server's own 22.5K prefill: a Metal
    System Trace as item 13 took, or the split run with the server's whole profile
    (compile on, the lane engaged and confirmed by its counters).
- **Head-of-line.** `latency.py` against the port's `serve` with the lanes, medians of
  five, a 16-token short request, the wired limit 1 byte and keepalive off. Phase 3b's
  column ran with the default wiring, so the comparison favours phase 3b:

  | | Lanes | Phase 3b |
  |---|---|---|
  | During a 22.5K prefill: first token | 541 ms | 667 ms |
  | During a 22.5K prefill: short request done | 6,036 ms | 7,479 ms |
  | The long prompt's first token | 6,046 ms | 7,400 ms |
  | Alone: first token | 31 ms | 93 ms |

- **Merge.** On its merge into `feat/rust-dioxus-port` (`d863c3af`, after item 10's glue;
  the window and conditions are in item 10's record), the lanes passed both parity arms.
  With `stock.env` sourced (both lane switches 0), the long cases are identical to
  Python's stock. With `qsa-lanes.env` on top, they match Python's lane reference
  (`stock.env` then `qsa-lanes.env`, whose tokens differ from stock at 8K and 22.5K),
  3 of 3. Concurrency, six streamed 22.5K chats and the live contract passed with the
  lanes on by default.

### Item 7 stage 2: the Steel tier

`crates/mtplx-qwen4/src/qsa_sparse.rs` is the primitives track's port of
`Qwen4QSASparseGQAPrimitive` by path A, merged with its history (`fb3521b4`): the
extension's `.metal` and kernel header byte for byte, over MLX 0.32.2's Steel attention
headers (`crates/mtplx-mlx/metal/`), as one `fast::MetalKernel` launch.
- **Where it runs.** It is Python's direct tier, the consumer `_qsa_prefill_dispatch_tier`
  tries after the flash tier. The indexer hands a chunk's blocks to attention as
  `Selection::Blocks(blocks, Tier::Direct)`, and attention casts their ids to the kernel's
  `uint32 [1, 1, S, 512]`. The flash tier's chunks are `Tier::Flash` and take the lanes'
  kernels, as before. The indexer admits a chunk to the direct tier only when the flash
  tier declines it and all of these hold:
  - `MTPLX_QWEN4_QSA_SPARSE_GQA` is on. It is off by default. This is the port's own
    switch; Python runs its direct tier wherever its extension is built.
  - The GPU has no tensor units (`mtplx_mlx::tensor_units()`, read once). On an M5 the
    flash tier serves first, as in Python.
  - The chunk is past the sparse crossover (`takes_sparse_lane`, Python's
    `_qsa_large_prefill_enabled`).
  - Its history is at least `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` (default 32,768, never
    under 2,049).
  - Its context is within 1,048,576 tokens.
  - The layer has a packaged specialization: 16 or 24 query heads over 2 key heads of
    256. This is fixed at load.
  - The forward is not under `RowStable`.
  - The first-use probe compiled and ran the kernel, as Python's
    `qsa_prefill_direct_ready` probes its extension. A failed probe leaves the tier off;
    it does not fail the request.
- **Its producer.** The direct tier is fed the eager oracle's selection in block form.
  Python's M1–M4 producer is its Metal selector with the `mlx` score producer: float32
  scores and an exact top-k. The port's Metal selector reads only the tensor-unit scores.
  Both producers choose by float32 scores. Their blocks were compared on MP-M2 on
  2026-12-13 (`tools/parity/selection_dump_ref.py` and `compare_selection.py`), on two
  ledger prompts of 40,963 and 65,539 tokens. They agree on every row of the 200
  chunk-layers past 32,768: 409,600 rows. On the same two prompts the port's tier and
  Python's then gave the same 64 tokens (2 of 2, top-1 gap 0), with 200 direct launches on
  each side ("MP-M2 at 6b984dda" in section 7). So on M1–M4 the direct tier is exact against
  Python's where measured: the same blocks, the same kernel bits, the same tokens. The two
  producers are still different code, so their agreement on other prompts is measured, not
  proved.
- **Gate.**
  - The kernel is bit-identical to Python's primitive on the nine recorded cases
    (`tools/kernels/qsa_sparse_gqa.json`; inputs under `MTPLX_KERNEL_FIXTURES`, and the
    README there rebuilds them).
  - On each case, the blocks the port hands the kernel equal Python's buffer.
  - On an indexer selection of 2,048 rows reaching 4,160 tokens, the kernel's largest
    error against float32 is 5.8e-4, where masked SDPA's is 2.6e-3.
  - Kernel timing on the M5: Rust equals Python within ±0.3% (the primitives track).
- **Open.**
  - The first real-model run, on MP-M5 with the tensor-unit check forced off, is in the
    merge record below.
  - On M1–M4 itself: measured on MP-M2 on 2026-12-13 ("MP-M2 at 6b984dda" in section 7).
    Tokens, blocks and kernel bits equal Python's on the two ledger prompts, and the
    first-token time is recorded there.
  - Chunk planning. When its chunk size is `auto`, as production's profile sets it, Python
    folds a final prefill remainder of 1 to 512 rows into the chunk before it. The port runs
    that tail as its own forward, so past 32,768 tokens such a tail takes a different path
    on the two sides. `stock.env` pins 2,048, which turns the merge off, so the parity runs
    above are not affected.
  - Reporting. The direct tier's count is `qsa_sparse::launches()`, also written to
    `MTPLX_QSA_PREFILL_ENGAGEMENT_FILE`. It does not appear in the lanes' `Counts`,
    whose `eager_selections` include the direct tier's selections. A failed probe
    leaves no counter.
  - The wide crossover. `takes_sparse_lane` fixes it at 4,096 tokens (`WIDE_MIN_CONTEXT`,
    the value production's turbo profile sets). Python reads
    `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT`, which its portable profile leaves unset
    (`tests/test_flash_next_fast_lanes.py`), so on M1–M4 Python's floor is 32,768.
    - At the default direct floor nothing differs. Below 32,768 no tier serves on M1–M4,
      so the port builds the oracle's mask, as Python does. MP-M2's selection dumps
      showed this: the port dumped 150 chunk-layers below 32,768 that Python's hook never
      saw, and both sides attend them through `_select_eager`'s mask.
    - With `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` lowered, the two sides differ. The
      port's direct tier serves 2,048-row chunks below 32,768 tokens of history, once
      their context reaches 4,096. Python's direct tier serves only from 32,768.
      The tier's first real-model run (MP-M5, tensor-unit check forced off, floor at
      2,049) is this case. All of its 110 launches were below 32,768 tokens of history,
      where Python launches none while `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT` is unset.
    - A paired run with a lowered direct floor must give Python
      `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=4096` as well.
  - Admission covers each clause of the kernel's `unsupported_reason`: the cache
    holds the keys in the queries' dtype. A call the kernel still refused would fail
    the request, where Python would rebuild the mask.
- **Merge.** Merged into `feat/rust-dioxus-port` as `d1dd1344`, with the mlx-rs pin at
  `553f4adc` (`8e008cf9`). The window ran on 2026-12-13 on MP-M5 under the load lock,
  Optimized-Quality pack, one copy beside production.
  - With `stock.env` sourced, these are identical to Python's stock oracle: the long
    cases (4K, 8K and 22.5K, 64 tokens), the short one-token cases, MTP3 (acceptance
    40.0%) and block 8 (24.7%). Every run logs `exact glue: hc gdn attn moe-renorm`.
  - Lane arms against their references: QSA lanes 3 of 3; GDN WY-NAX alone (the
    default) 3 of 3, with 510 WY-NAX calls; both GDN lanes 6 of 6, with 90 wide and
    630 WY-NAX calls and no fallback.
  - The tier's first real-model run used `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`,
    `MTPLX_QWEN4_QSA_SPARSE_GQA=1` and `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT=2049`,
    against Python's stock long reference. It ran clean, with 110 direct-kernel
    launches in the engagement file. Tokens were reported, not gated: 2 of 3 cases are
    identical, and ledger-8192 diverges at token 6. That fits the class C bound above,
    because Python's stock oracle takes masked SDPA where the port took the kernel.
  - Concurrency on the mixed set (one-token, MTP3, one-token with the bank): every
    concurrent request got its solo tokens.
  - Streamed 22.5K, cold: the server answered with the bank (first token 5.85 s) and
    without it (5.76 s).
  - The guard stopped the window twice on free memory (24%, under its 25% line), never
    on production traffic. Production held 31 GB resident and 17 GB compressed after
    156K-token sessions, so the 49 GB Quality copy ran at the line. The arms not yet
    run were repeated with MLX's memory limit at 50 GB instead of 56.
  - Not run: the bank's warm restore over HTTP, the MTP3 streams, the live contract
    and the admin checks. A pass on the 36 GB Optimized-Speed pack failed at load
    (next bullet). This merge changes no server code, so these checks move to the
    next merge window, on the Quality pack.
  - The port cannot load the Optimized-Speed pack, the one production serves: "missing
    tensor model.layers.0.mlp.switch_mlp.gate_proj.weight". That pack stores the
    experts' `gate_proj` and `up_proj` in all 40 layers, and `down_proj` in 21, as 4-bit
    lookup tables over Hadamard-rotated inputs (`lut4_weight`, `hadamard_in_signs`,
    `scales`), a format the port does not read. Every port result so far is on the
    Optimized-Quality pack.

## 5e. Phase 4 design

### Exact restores only where a cold prefill ends a forward

On MLX 0.32.2 on M5 the bits of a row depend on the width of the forward that
computed it: `qmm`, `gather_qmm` and the dense GEMMs give a row different low
bits in a 1,024-row forward than in a 2,048-row one (own test,
`row_invariance.py`). A turn's state is therefore only bit-identical to the state
a cold prefill of the next prompt would build at positions where that cold prefill
also ends a forward: every 2,048 tokens (`PREFILL_CHUNK_ROWS`) and the prompt's
body (all but its last token). The port restores only there:

- `mtplx_bank::Grid::ends_forward` accepts a checkpoint `c` for a prompt of `n`
  tokens when `0 < c <= n - 1` and `c` is a multiple of 2,048 or `n - 1`.
- A lane that banks takes a checkpoint after each prefill chunk, so an entry's
  checkpoints are its own forward ends. A checkpoint at the new prompt's body that
  is not a chunk multiple is therefore the stored prompt's body too: the same
  prompt asked again.
- Decode rows are never reused (verify forwards have their own widths).

So a restore resumes at the largest multiple of 2,048 within the common prefix, or
at the body when the same prompt comes again. Python resumes at its newest
boundary within the match (prompt end, tail rungs, 256-token blocks) and accepts
the rounding-class change; the port does not. Below a 2,048-token shared prefix
the port misses where Python hits: a continued entry without a usable checkpoint
reports `no_snapshot_coverage`, an earlier divergence `prefix_divergence_at_token`.
A width-invariant prefill (phase 5's kernels, or MLX's) would let the grid shrink
to any position; the grid is one constant.

### What an entry holds

| Part | Kept as | Restored by |
|---|---|---|
| GDN conv and recurrent state, PLE conv and id history, per checkpoint | handles taken after the chunk (no copy) | moved into a new `Cache` |
| Trunk KV, QSA raw and pooled rows | handles to the lane's buffers at its end | rows below `c` copied into buffers of the cold run's capacity (`kv_capacity` replays `update_and_fetch`'s 256-step growth; QSA replays its raw and pooled growth and the float32 mirror, transposed or contiguous as the cold run left it) |
| MTP head cache | handles at the lane's end, plus the trunk's hidden row at each checkpoint | trimmed to `c - 1` rows; the head's row `c - 1` is recomputed from the saved hidden row and `prompt[c]` together with the new rows |
| Block drafter ring | handles at the lane's end | trimmed to `c`; the new taps are observed from `c` |

Head and ring rows were computed at the stored run's widths, so their bits can
differ from a cold run's. Drafts never change tokens (verify is row-stable), only
acceptance. The hyper-connection state has no cache: it is recomputed every forward.

A lane keeps at most `MTPLX_RS_SESSION_BANK_CHECKPOINTS` (default 8) checkpoints:
the body, the newest, and those 1, 2, 4, 8 … chunks behind the newest. A restored
lane inherits the entry's checkpoints at or below its position.

### Bookkeeping: `mtplx-bank`

The crate has no MLX in it, and the engine keeps the arrays keyed by its `EntryId`.

- **Lookup**: the hit with the largest usable checkpoint, then the larger match.
- **Reasons**, in Python's strings:
  - a continued entry (match within 8 tokens of its prompt end) with another
    identity reports the first differing key: model, template, schema, profile,
    else policy;
  - a continued entry without coverage reports `no_snapshot_coverage`;
  - a prompt continuing one of the last 16 evicted entries reports `evicted`;
  - otherwise `prefix_divergence_at_token`, or `new_session` when the bank is empty.
- **Budgets**: Python's formulas and `MTPLX_SESSION_BANK_*` variables, with
  per-session retention and a global LRU that takes idle entries (unused for longer
  than the 600 s active pin) first, plus idle expiry.

### Sessions and the server

`mtplx-server/src/session.rs` names a request's session as Python does:

- the six headers in order, with the Claude Code agent suffix and side requests;
- then metadata, then the body's `user`, `chat_id` and `conversation_id`;
- `x-mtplx-cache-mode` / `metadata.cache_mode` bypass;
- Open WebUI background tasks.

`banking.rs` turns those into the engine's `SessionKey`:

- An unnamed prompt that continues a session's committed turn joins it
  (`longest_prefix`); otherwise the engine names it `anon-<16 hex>` (`new`).
- Background tasks report `background_bypass` and bypasses report `new_session`
  with no session, and neither restores nor commits.

Every response carries `mtplx_stats` with:

- `session_cache_hit`, `cache_miss_reason`, `cached_tokens`, `new_prefill_tokens`;
- `cache_source` (`ram`, `ssd`, `none`), `session_restore_mode`;
- `session_id`, `request_session_source`.

That covers the non-stream body and the last SSE chunk, and
`usage.prompt_tokens_details.cached_tokens` is filled in. A stop string no longer
drops the receiver: the relay sets a flag the engine reads as a cancel, then waits
for the last event, which carries the outcome.

### The post-commit save and the head-of-line rule

Python commits after the final frame and makes a stream of an unnamed session wait
behind another request's save for up to 30 s. The port commits on the engine
thread in `Serving::finish`, before the request's last event: the commit moves
array handles into the bank, which takes microseconds. Nothing is copied until a
later request restores. The SSD write-through stages bytes only while no lane
runs, one array per loop turn, checking for new requests between arrays, and
the writer thread pauses while lanes run. So no stream, named or not, waits
behind a save, and a stream never waits behind another request's SSD write.

### The SSD tier

The tier lives in `~/.mtplx/rust-session-bank`; the store refuses `.mtplx/session-bank`.

- **Manifest**: JSON; a row is the commit point.
- **Blobs**: content-addressed by SHA-256, split along the token axis into
  256-row blocks, so consecutive turns share every block below their common
  prefix. Raw little-endian bytes with an xxh3 check.
- **Writer**: one thread, a queue of 32, a 4 GiB backlog and 128 GiB per hour,
  dropping rather than waiting. The newest entry of a session wins.
- **Disk budget**: Python's formula — the cap by RAM, a 10 GiB free floor, and
  `max((free + store) / 4, 2 × largest)`. LRU eviction takes corrupt rows first.
- **Reconcile at open**: stale temporaries, rows whose blobs are gone,
  unreferenced blobs, and a format change archives the old manifest.

A RAM miss, or a RAM hit below what the store offers, restores from the store
(`cache_source: ssd`). The engine thread never waits for the writer: while the writer
holds the store, a lookup skips the SSD tier (`busy_skips` in the status) instead of
stalling every running lane.

An entry goes to disk as named tensors:
- `C<p>.L<i>.*` for the checkpoint at `p` (and `C<p>.hidden` for MTP);
- `P.L<i>.*` for the trunk's KV and QSA rows up to the last checkpoint;
- `H.*` for the head's rows;
- `D.R<i>.*` for the drafter's ring.

Arrays go out as their row-major little-endian words, with bf16 viewed as `u16`, so a
restore from disk is bit-identical to one from RAM.

`mtplx-rs serve` starts with the SSD tier off. Python defaults to on;
`--ssd-session-cache on` turns the port's on in `~/.mtplx/rust-session-bank`. Off
keeps a port under test from writing gigabytes per turn unasked, and the tier's effect
on a running prefill is not settled: in one AR run with the tier on, a 22.5K-token
prefill took 32% longer while the previous 22.5K-token entry was being staged and
written (see the results below). Until the writer's interaction with prefill is
measured, the default stays off.

### Where the port differs from Python

- **Restores below one prefill chunk.** A shared prefix shorter than
  `PREFILL_CHUNK_ROWS` misses where Python hits, and a hit resumes at a chunk
  boundary where Python resumes at its newest boundary. `cached_tokens` is never above
  Python's (see the first subsection). With `--session-bank-restore inexact`, or a
  request's `x-mtplx-session-restore: inexact`, the port also resumes where the last turn
  ended, as Python does, giving up bit-identity with a cold run (see "Opt-in inexact
  restores").
- **Busy sessions.** A second request in a session that is generating does not get
  Python's 409. It runs in its own lane, and both commit.
- **Stop strings.** A turn ended by a stop string reaches the engine as a cancel and
  does not commit. Python also cancels generation on a stop sequence (cancel origin
  `stop_sequence`). Whether Python then commits was not compared; the scripted
  conversation uses no stop strings.
- **Bank maintenance.** The post-commit near-lane and Python's common-prefix adoption
  for unnamed sessions above 4,096 shared tokens are replaced by `longest_prefix`
  over committed turns.
- **No token splicing.** Python splices its committed tokens over small differences in
  the client's re-rendered history (`committed_reasoning_canonicalization`), so its match
  can run past a whitespace token the client changed. The port matches the prompt as sent.
- **No single lease per session.** Python keeps one lease (the newest state) per session,
  so a diverging turn in a named session drops the state the next turn could resume from.
  The port keeps up to three entries per session (`MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES`).

### Phase 4 results (2026-12-12, MP-M5, Optimized-Quality pack)

Run on ebd5f218 (phase 4 merged with `feat/rust-dioxus-port` at 4b2c05d6), one model copy
at a time, beside the production Python server on port 8003.

**Nothing changes without a hit.** `mtplx-rs parity` on the ten `encode-ref.json` cases, 128
tokens each, gives tokens identical to 4b2c05d6 on 10 of 10 cases in AR, MTP3 and block8.

**Hits restore the cold tokens.** `mtplx-rs bank-parity` serves each case on a fresh engine
(cold) and on one holding the conversation's entries (banked), and compares the greedy tokens.
Every check passed in all three modes. With a 2,048-token chunk the cases are a 5,120-token
first turn, its next turn, the same prompt asked again, a prompt diverging after 1.5 chunks,
one diverging after 0.75 chunks, and, with `--ssd-dir`, a third turn after an engine restart
that only the SSD tier can serve.

| Case | Cached | Source | TTFT cold → banked, AR | MTP | Block | Restore (AR / MTP / block) |
|---|---|---|---|---|---|---|
| next turn | 4,096 | RAM | 1,660 → 506 ms | 1,775 → 474 ms | 1,636 → 452 ms | 0.8 / 0.6 / 0.5 ms |
| asked again | 5,119 | RAM | 1,665 → 50 ms | 1,662 → 24 ms | 1,548 → 24 ms | 3.9 / 3.4 / 4.7 ms |
| diverges after 1.5 chunks | 2,048 | RAM | 1,589 → 870 ms | 1,504 → 896 ms | 1,421 → 837 ms | 0.7 / 0.6 / 0.5 ms |
| diverges after 0.75 chunk | 0 (`prefix_divergence_at_token`) | | 892 → 891 ms | 867 → 874 ms | 797 → 803 ms | |
| third turn after a restart | 4,096 | SSD | 3,707 → 954 ms | 3,902 → 858 ms | 3,566 → 841 ms | 324 / 298 / 290 ms |

The cold engine of each case runs first, so its TTFT includes page-ins of the PLE table that
the banked engine then finds resident: the first turn, a miss on both sides, took 3,882 ms cold
and 1,559 ms banked in AR. The SSD restores read files written seconds earlier, so the page
cache was warm; a restore from a cold page cache was not measured (clearing it needs root).
Decode rates were no lower on the banked engines in any mode.

**What an entry costs.** A checkpoint holds 64.5 MB in AR and block mode (the GDN conv and
recurrent state, the PLE conv state and id history of every layer) and 16 KB more in MTP mode
(the hidden row). An entry of 22,544 tokens keeps 7 checkpoints (at most 8; the body, the newest
and those 1, 2, 4, 8 chunks behind it) and 571 MB of trunk KV and QSA buffers (about 25 KB a
token, capacity included), plus 61 MB of MTP head rows or 117 MB of drafter ring. After the
restart the SSD store held one entry of 315 MB.

**Holding checkpoints costs nothing measurable.** Two 22,528-token prompts, each prefilled on
a cold engine and on one keeping checkpoints (`retain` drops older handles after each chunk):

| Run | Prompt a, cold → keeping | Prompt b, cold → keeping |
|---|---|---|
| AR, RAM only | 8,847 → 9,414 ms (+6.4%) | 9,204 → 8,633 ms (−6.2%) |
| AR, RAM only, again | 9,937 → 9,257 ms (−6.8%) | 9,329 → 9,835 ms (+5.4%) |
| AR, SSD tier on | 9,113 → 10,137 ms (+11%) | 10,130 → 13,395 ms (+32%) |
| MTP, SSD tier on | 10,099 → 11,327 ms (+12%) | 10,671 → 10,144 ms (−5%) |
| Block, SSD tier on | 8,924 → 9,146 ms (+2.5%) | 8,784 → 8,744 ms (−0.5%) |

RAM only, each prompt moves by about 6% either way from run to run, which is the noise of single
runs. The one large figure, +32%, came from a run with the SSD tier on, while the
previous 22.5K-token entry (about 1 GB) was being staged and written; it did not recur in the
MTP and block runs, which also had the tier on, and it was not investigated further. The tier is
off by default.

**Concurrency.** `mtplx-rs concurrency --session-bank`, each case in its own session: all 10
requests served together got their solo tokens, in AR and with MTP3 drafts.

**Reasons against Python.** `tools/parity/bank_reasons.py` sends nine scripted turns, the first
prompt 5,087 tokens long (a long system prompt), to the Python server (the repository's code on port 8123, SSD tier
off, inline post-commit, `MTPLX_STREAM_TERMINAL_FRAME_BEFORE_COMMIT=0`) and to `mtplx-rs serve`
(port 8124), both in MTP mode:

| Turn | Python | Port |
|---|---|---|
| named session, first turn | `new_session` | `new_session` |
| its next turn | hit, 5,151 cached | hit, 4,096 cached |
| the same prompt again | hit, 5,173 | hit, 5,172 |
| another named session, unrelated | `prefix_divergence_at_token` | `prefix_divergence_at_token` |
| Open WebUI title task | `background_bypass` | `background_bypass` |
| `x-mtplx-cache-mode: bypass` | `new_session` | `new_session` |
| unnamed, continues the conversation | hit, 5,237, `common_prefix_reuse` | hit, 4,096, `longest_prefix` |
| named, diverges early | `prefix_divergence_at_token` | `prefix_divergence_at_token` |
| named, continues (streamed) | `prefix_divergence_at_token` | hit, 5,260 |

Whether each turn hit, the miss reason and the kind of session source agree on 8 of 9 turns.
Where Python caches more it has spliced its own committed tokens over a whitespace token that the
client's re-rendered history changed (`committed_reasoning_canonicalization`); the port does not
splice, so its restore falls to the chunk grid, and because Python's committed stream then runs
past the client's, it names the unnamed turn's session by `common_prefix_reuse` where the port's
committed stream is a prefix (`longest_prefix`). The streamed turn misses in Python because a
named session keeps one lease: the diverging turn before it replaced the session's newest state,
while the port keeps up to three entries per session and restores from the earlier one. With the
Python server in AR mode and speculation off, its continued turns all miss with
`policy_mismatch`: the entries it stores fail its own MTP-history identity check, so that mode
is no reference for reasons.

**Timing (§7).** `scripts/bench/qwen4_port/bench_port_fixes.py` (profiling's harness at
50ed8fc2) ran three AR variants interleaved, rotating their order each round, 2 rounds, waiting
for a quiet GPU before each: 4b2c05d6 (the branch phase 4 merges), phase 4 with
`--no-session-bank`, and phase 4 with the bank on. Each long prompt runs first at its length
(the PLE table's pages come in), again with a different first line (page cache warm, no shared
prefix), and again unchanged (`--warm-hit`: a bank hit when the bank is on). The ea7e34f0
column is profiling's §7 baseline run, taken earlier the same day, for reference only.
Medians; TTFT includes the HTTP round trip.

| Prompt | TTFT ea7e34f0 (ref.) | TTFT 4b2c05d6 | phase 4, bank off | phase 4, bank on | cached (bank on) | decode ms/token 4b2c05d6 / off / on |
|---|---|---|---|---|---|---|
| short (256 tokens out) | 126 ms | 120 ms | 121 ms | 118 ms | 0 | 19.6 / 19.4 / 19.3 |
| 2K, first at length | 4,472 ms | 1,182 ms | 1,191 ms | 1,182 ms | 0 | 18.4 / 18.1 / 18.3 |
| 2K, page cache warm | 692 ms | 691 ms | 693 ms | 687 ms | 0 | 15.8 / 15.8 / 15.8 |
| 2K, same prompt again | 687 ms | 687 ms | 690 ms | **35 ms** | 2,104 (2 of 2) | 16.0 / 16.2 / 15.8 |
| 8K, first at length | 8,303 ms | 2,661 ms | 2,731 ms | 2,640 ms | 0 | 16.7 / 16.7 / 16.5 |
| 8K, page cache warm | 2,585 ms | 2,707 ms | 2,711 ms | 2,646 ms | 0 | 16.6 / 16.2 / 16.2 |
| 8K, same prompt again | 2,643 ms | 2,705 ms | 2,719 ms | **44 ms** | 8,248 (2 of 2) | 16.2 / 17.0 / 16.3 |
| 22.5K, first at length | 22,732 ms | 8,606 ms | 8,735 ms | 8,402 ms | 0 | 17.4 / 17.0 / 16.4 |
| 22.5K, page cache warm | 8,014 ms | 8,887 ms | 8,770 ms | 8,287 ms | 0 | 17.4 / 19.5 / 16.5 |
| 22.5K, same prompt again | 8,502 ms | 8,884 ms | 9,093 ms | **68 ms** | 22,585 (2 of 2) | 17.6 / 17.5 / 16.4 |

The three variants produced the same text on every prompt. A hit cuts TTFT by 20× at 2K, 61× at
8K and 130× at 22.5K: what is left is the restore, the one-token forward of the prompt's last
token and the HTTP round trip. Without a hit, phase 4 with the bank off has a TTFT within 3% of
4b2c05d6 on every row (+0.8%, +2.6% and +1.5% on the first-at-length rows) and the same decode
rate except on one row (22.5K page cache warm, 19.5 against 17.4 ms/token). With the bank on,
keeping checkpoints, its TTFT is at or below the other two on every row and its decode within
0.2 ms/token of theirs. These are two rounds of single requests, so differences under about 3%
are noise. The large ea7e34f0 first-at-length figures are the PLE prefetch that 4b2c05d6 adds, not
phase 4.

### Opt-in inexact restores

Added 2026-12-12 at the user's request, after phase 6 found that a short two-turn chat never
hits: turn 1's 42 committed tokens hold no restore point that a cold prefill of turn 2 also
has. Off by default. With it off, the bank behaves as described above and every exactness
gate holds unchanged.

**The trade-off.** An exact restore gives the tokens a cold run gives, bit for bit. An
inexact restore does not promise that. It resumes from a state that no cold prefill of the
new prompt passes through: the end of the last turn, or a position inside a forward of the
new prompt's cold prefill. The bf16 rounding of that state differs from the cold run's, so
logits move slightly, and greedy text can change from the first position where the cold
run's top two tokens were nearly tied. In exchange, every continued turn of a chat resumes
where the turn before ended, as in Python, so the next turn prefills only its new tokens.
Use it where time to the first token matters more than reproducing a cold run. Never use it
for parity work: no parity gate runs with it on, and a client must not take an inexact
restore's text as the bit-identical path's. In practice the text does change: of 90 measured
inexact restores, 2 gave the cold run's text, and the first difference came a median 7 to 13
tokens into the reply (see the results below).

- **The switch.** `mtplx-rs serve --session-bank-restore exact|inexact`, defaulting to
  `MTPLX_RS_SESSION_BANK_RESTORE` and then to `exact` (`BankOptions::inexact` in the engine).
  One request can override the server either way with the header
  `x-mtplx-session-restore: exact|inexact`, or `metadata.session_restore`
  (`SessionKey::inexact`). This is a port extension: Python always resumes where the last turn
  ended, so it has neither switch.
- **What the client sees.** On a hit, when the server or the request restores inexactly,
  `mtplx_stats.session_restore_precision` is `exact` or `inexact`, so `cached_tokens` from an
  inexact restore is never taken for an exact hit. On an exact server without the header the
  key is absent. `session_restore_mode` keeps Python's meaning (cold, clone, reference_lease).
- **Where it restores.** `Grid::admits` decides a restore and whether it is exact. A
  checkpoint whose state is a cold prefill's, at a position where the prompt's own cold
  prefill ends a forward, restores exactly, as before. An inexact request also restores from
  any other stored checkpoint above 0 within the prompt's body and its common prefix. Both
  the RAM index and the SSD store take the largest admitted position, an exact one winning a
  tie.
- **The turn-end checkpoint.** A lane of an inexact request that commits adds one
  checkpoint at its cache's end, outside the checkpoint budget. The cache holds every
  committed token but the last sampled one, which was never forwarded (all of them when a
  speculative round accepted the stop). An MTP lane adds it only when its head holds the rows
  before the end and the hidden row; a block lane only when the drafter's ring reaches the
  end.
- **Which checkpoints are exact.** Each entry lists the positions whose state is not a cold
  prefill's (`EntryInfo::inexact`, `EntryMeta::inexact`): the turn end, and every prefill
  checkpoint of a lane that started from an inexact restore. Inherited checkpoints keep their
  flag. An exact request never restores from a listed position, so an SSD store written by an
  inexact server stays exact for an exact one. The SSD store is format 2 (a store of format 1
  is archived on open). Its entry id hashes the list only when it is not empty, so existing
  ids are unchanged.
- **The gate.** `MTPLX_RS_LANE_TRACE=1` makes every lane record its top-5 logits per token.
  `bank-parity --restore inexact` needs it. It turns the switch on and serves conversations of
  several first-turn lengths: `--inexact-lengths`, default 48, 160, 700, 2,600 and 5,200
  tokens, two of each from different parts of the text. Each turn runs cold and in a session,
  with these checks:
  - A first turn must miss and match its cold run. Asked again, it must restore exactly at
    its body and match.
  - Each later turn adds the turn before's reply and 32 new tokens, and must restore at or
    past that turn's end.
  - An `exact` restore, or a run without a restore, must not move a single logit.
  - Before its first divergence, an inexact restore's top-1 logit must stay within
    `--inexact-tolerance` of the cold run's. The divergence must fall where the cold run's
    top two logits are within twice that.
  - One more conversation opts out per request (`SessionKey::inexact = Some(false)`), and its
    short later turns must miss as on an exact server.
  - With `--ssd-dir`, the engine restarts on the SSD tier it wrote, and a fourth turn of every
    conversation restores from disk at or past the end of the conversation's newest turn. That
    turn is the first turn asked again, because the SSD tier keeps only a session's newest
    entry.

### Opt-in inexact restore results (2026-12-12, MP-M5, Optimized-Quality pack)

Run on 0c32fd46 (this branch with `feat/rust-dioxus-port` at c0b20243 merged) against ed98b00b.
The two differ from c0b20243 only in `/health`, which none of these runs use. The inexact suite
ran again on 17267380, after the fix below. One model copy at a time beside the production
Python server on port 8003, with `MTPLX_GPU_KEEPALIVE=0` and `MTPLX_WIRED_LIMIT_BYTES=0` (which,
it turned out, wires the default limit; phase 5 item 5), and only after production had served no
request for 10 minutes.

**With the switch off nothing changes.**

- `mtplx-rs parity` on the ten `encode-ref.json` cases, 128 tokens each, gives tokens identical
  to ed98b00b on 10 of 10 cases in AR, MTP3 and block8, with the same draft acceptance: 46.9%
  (543 of 1,159) in MTP3, 32.4% (646 of 1,992) in block8.
- `bank-parity --ssd-dir` serves the same tokens as ed98b00b on all 18 requests in AR, MTP and
  block, the restart onto the SSD tier included. Every check passes on both builds.
- An earlier run of fa8159c9 against 81ca9d45 found the same in `parity` (all three modes) and
  in AR bank-parity.

**An inexact restore changes the text.** `bank-parity --restore inexact --ssd-dir` with
`MTPLX_RS_LANE_TRACE=1` passes every check in all three modes. Over 30 inexact restores per mode:

| | AR | MTP3 | Block8 |
|---|---|---|---|
| Inexact restores giving the cold run's tokens | 0 | 1 | 1 |
| Median first divergence (tokens into the reply) | 7 | 12 | 13 |
| Top-1 logit drift before it, median / largest | 0.375 / 3.75 | 0.5 / 2.625 | 0.5 / 2.875 |
| Largest cold top-two gap at a divergence | 2.125 | 0.5 | 2.125 |

- A miss or an exact restore moved no logit in any of the 72 runs without an inexact restore.
- An inexact restore resumes from a state the lane built by decoding the reply one token at a
  time, where a cold run prefills the same tokens in chunks. The bf16 rounding differs, so the
  logits move a little, and greedy text follows the cold run only until a near tie. Python
  always resumes where the last turn ended, so its continued turns start from the same kind of
  state; their divergence from a cold run was not measured.
- `--inexact-tolerance` defaults to 5 logits, above the largest drift seen (3.75). The gate exists
  to catch a broken restore, which would move logits far more and diverge where the cold run had
  a clear lead, not to bound rounding.

**What it saves.** TTFT of a later turn, cold against restored, mean over two conversations and
turns 2 and 3, in ms. Each later turn adds the previous reply and 32 new tokens:

| First turn | AR | MTP3 | Block8 |
|---|---|---|---|
| 48 tokens | 266 → 94 | 167 → 83 | 155 → 80 |
| 160 tokens | 199 → 126 | 184 → 114 | 182 → 112 |
| 700 tokens | 325 → 96 | 316 → 85 | 316 → 83 |
| 2,600 tokens | 869 → 96 | 872 → 88 | 854 → 80 |
| 5,200 tokens | 1,660 → 104 | 1,652 → 87 | 1,684 → 82 |

- **After a restart, from the SSD tier:** about 1.6 s → 390–415 ms at 5,200 tokens, and
  870 → 275–282 ms at 2,600. At 700 tokens it is about 310 → 180 ms. Under 200 tokens a disk
  restore costs about what a cold prefill does.
- **Over HTTP:** `serve --mtp-depth 3` with `--session-bank-restore inexact` was given a scripted
  conversation (a 5,087-token first turn, four turns), six three-turn short chats and one chat
  without a session. Every later turn hit (17 of 17), where an exact server misses the short
  chats' later turns (phase 6).
  - 6 of the 17 gave the cold text; all 8 first turns did.
  - A short chat's later turn went from about 100–160 ms to 54–78 ms; the median saved was 75 ms.
    The scripted conversation's went from 1.6–1.7 s to 81–84 ms.
  - An exact server given `x-mtplx-session-restore: inexact` behaved the same: 17 of 17 hits,
    6 with the cold text, 77 ms median saved.

**Two corrections the runs forced.**

- The suite first expected the fourth turn, after the restart, to restore at the third turn's
  end. The SSD tier keeps only a session's newest entry, though, and the newest is the first turn
  asked again, so the engine was right to restore at that turn's end. The fourth turn now
  continues the newest turn.
- The provisional tolerance of 1 logit was below the measured drift.

**Production beside a test copy.** Loading a copy pushes about 25 GB into the compressor, so
production evicts its session bank even when idle. The user accepted that cost for test
windows. Loads while production served long agent prompts made it shed a prefill and cancel a
generation twice (15:50 and 16:35). After that, every load waited for 10 idle minutes, and a
guard unloaded on any request line.

## 5f. Phase 6 design

Written 2026-12-12 by the phase 6 session (rust-port-api-ui), from a read of the Python
surface: `mtplx/server/openai.py` and `responses.py`, the tool parsers in `openai.py` and
`omlx_bridge/tool_calling.py`, `apps/MTPLXApp`, `dashboard/` and `mtplx/commands/public.py`.

### Shape

| Crate | Holds | Depends on |
|---|---|---|
| `mtplx-api` (new) | Wire types and pure state machines: errors, the chat event stream and its chat, completions, Responses and Anthropic Messages encoders; request translation for Responses and Messages; the tool-call parsers; logprob shapes; the settings model | serde, serde_json, regex. No MLX, no tokenizer |
| `mtplx-models` (new) | The model catalog (exported from `mtplx/model_catalog.py`), model roots, local pack listing, Hugging Face pull, host facts (chip, memory, disk, thermal pressure) | reqwest (rustls), sha2, serde, tokio. No MLX |
| `mtplx-server` | Routes, the backend trait, per-request metrics and the dashboard state, auth | `mtplx-api`, `mtplx-engine`, `mtplx-pack` |
| `mtplx-cli` | `mtplx-rs serve`, plus `pull`, `list`, `settings`, `doctor` and `encode` | `mtplx-models`, `mtplx-server` |
| `mtplx-app` | The Dioxus window that replaces `apps/MTPLXApp` and `dashboard/` | `mtplx-api`, `mtplx-models` |

**One chat pipeline under every text route.** Python's `/v1/responses` and `/v1/messages` call the chat
route and translate its SSE (`responses.py:stream_from_chat_sse`,
`openai.py:_anthropic_stream_from_openai_sse`). The port keeps that structure:
encoder → engine → `DeltaDecoder` → tool stream → `ChatEvent`s (role, reasoning delta, content delta,
tool-call header, tool-call arguments, finish with usage and timings). The chat SSE and JSON bodies,
the Responses events and the Messages events are encoders over the same `ChatEvent` sequence, so the
adapters emit events in the order Python's do. `/v1/completions` uses the raw-text path (no chat
template, no reasoning split), as `_encode_plain_text` does.

**The routes reach the engine through a trait.** `Backend` (`submit`, `status`, `tokenizer`) is implemented
by `EngineHandle`. The contract tests swap in a fake that replays token ids.

### Routes

| Route | Python | Port |
|---|---|---|
| `POST /v1/chat/completions` | `openai.py:56152` | phase 1, plus tools, logprobs, reasoning-effort spellings, live settings defaults |
| `POST /v1/completions` | `:61857` | string, token-id list or string list (joined with `\n`), stream and JSON, first-token logprobs, and prompt scoring (echo with logprobs and `max_tokens` 0 or absent), answered as one JSON body whatever `stream` says |
| `POST /v1/responses` | `:61618`, `responses.py` | `translate_request`'s validation and messages, `payload_from_chat`, the 9-step event sequence with `sequence_number`. Python emits no reasoning items, so the port emits none |
| `POST /v1/messages` | `:61740` | `_anthropic_to_chat_request`, thinking, text and `tool_use` blocks, `signature: "mtplx-reasoning"`, the keep-alive thinking deltas, stop-reason order |
| `POST /v1/messages/count_tokens` | `:61788` | `{"input_tokens": n}` from the chat encoder |
| `POST /v1/embeddings`, `POST /v1/rerank` | `:56030`, `:56111` | Python serves these from separate retrieval models (`--embedding-model`, `--reranker-model`), never the chat model. With none configured Python answers 404, and the port answers the same 404 bodies. Retrieval model forwards are a model family of their own (phase 7) |
| `GET`/`POST /v1/mtplx/settings` (and `/mtplx/settings`) | `:54639` | `mtplx_api::settings`: pydantic's lax types (422), the read-only, restart-required and unknown key classes (400 with Python's `detail`), and `_coerce_setting`'s rules. The record lives in memory, as in Python. Later requests take `temperature`, `top_p`, `top_k`, `reasoning_effort` and a `false` `enable_thinking` as defaults (the request still wins), and `max_response_tokens` caps every request. The other keys are stored and echoed. The engine keeps the draft mode and depth `serve` started with: `generation_mode: "mtp"` without MTP is Python's 400, any other mode or depth change a 409 like Python's fixed-depth refusal, and `adaptive_policy` other than `none` a 400 |
| `GET /v1/mtplx/snapshot`, `GET /v1/mtplx/metrics/stream`, `GET /metrics`, `GET /v1/mtplx/prefill_history`, `GET /v1/mtplx/flight` | `:54656` to `:55839` | from a dashboard state the server keeps: in-flight registry, rolling decode rates, lifetime counters, recent request rows, a broadcast bus for `progress`, `prefill`, `completed`, `cancelled`, `request_error` and `new_max_tps`. `/metrics` is JSON in Python too |
| `POST /v1/mtplx/cancel/{id}` | `:54684` | trips the request's cancel flag, which the engine polls before every step. An unknown id is 200 with `ok: false`, as in Python |
| `GET /v1/mtplx/app/capabilities` | `:54726` | Python's keys, with the port's mutable-settings list |
| `GET /v1/mtplx/thermal/status` | `:55109` | built in phase 7 (section 5g, "Thermal and fan control"): the status from `mtplx-thermal`. `POST /v1/mtplx/thermal/fan_mode` runs the verified Max and restore, Smart mode's controller and the Overdrive governor (section 5g, "Smart fans, the max lifecycle and Overdrive"). In phase 6 it was a read-only stub, and the fan-mode route answered `verified: false` |
| `/admin/sessions`, `/admin/sessions/{id}/clear`, `/admin/cache/clear`, `/admin/cache/ssd`, `/admin/cache/ssd/archive` | `:55841` | over a `SessionAdmin` trait: `BankAdmin` answers from the engine's bank in Python's shapes, and `NoSessionBank`, for a server without one, returns Python's no-bank bodies |
| `GET /health` | `:54281` | the Rust keys stay (`status`, `engine`, ...), and Python's core keys are added (`ok`, `model`, `context_window`, `generation_mode`, `active_requests`, `requests_completed`, `api_key_required`, `chip`, ...). `warmup` and `metal_memory_caps` use Python's receipt shapes, built from the engine's `warmup` and `memory_caps`. Not yet: the warm-up's `tok_s` (the engine reports no decode rate for it) and `gpu_keepalive` (the engine does not publish its keepalive). |
| `GET /v1/models` | `:55925` | Python's chat entry and the `capability` filter |
| `GET /v1`, `GET /` | `:54252`, `:54219` | the landing JSON. `/` serves Python's chat page (`chat_ui.rs`, phase 7) |

Errors use Python's body, `{"error": {"message", "type", "code", "param"}}`, with
`_openai_error_type`'s mapping from the status. Authentication follows `_request_api_key`: a
`Bearer` token, or `X-API-Key`, when the server has a key; a non-localhost bind without one is refused.

### Tool calls

- **Qwen4's strict parser is the one that matters** (`_parse_generated_tool_calls`, `openai.py:13643`).
  - Envelopes: `<tool_call>…</tool_call>`, namespaced `<ns:tool_call>`, and the bracket dialect.
  - Payloads, tried in order: JSON, Qwen XML (`<function=…><parameter=…>`), `<invoke name=…>`.
  - Values are typed from the tool's schema in Python's exact mode, and keys are repaired only when the match is unambiguous.
  - Any protocol error turns the text back into content.
- **Streaming** follows `_QwenXMLToolCallStreamParser`. Nothing goes out until a call is complete. Then the client gets a header delta (`index`, `id: call_<24 hex>`, `type`, `function.name`, `arguments: ""`), and then the arguments as compact JSON in one delta. `finish_reason` is `tool_calls`, unless the length limit cut the generation.
- **The Pythonic parser is LFM2's** `<|tool_call_start|>[f(a=1)]<|tool_call_end|>` envelope (`tool_calling.py:586-732`), not a Qwen format. It is ported for completeness.
- **The decoder keeps the markup.** The pack's `tokenizer-compat` marks `<tool_call>`, `</tool_call>`, `<think>` and `</think>` special, and Python decodes with `skip_special_tokens=False`. So when tools are on, `DeltaDecoder` keeps the tool-call markup in the content text.

### Reasoning effort and logprobs

- **Effort is a prompt-level hint.** `reasoning_effort` is read from the request, then
  `chat_template_kwargs.reasoning_effort`, then `enable_thinking`. Responses reads `reasoning.effort`
  (`off`/`none` → off, `minimal` → low, `max` → xhigh). Messages reads a flat `reasoning_effort`, then
  `output_config.effort`, then `thinking.type`. All of them resolve through `mtplx-pack`'s ladder (off, low, high, xhigh).
- **The thinking budget is served on the chat routes** (chat, and Responses and Messages through their chat translation). Python's thinking guard (`thinking_guard.py`) forces a bridge text and `</think>` once a request's budget is spent, then bans `<think>` for a re-entry window. Phase 6 left it out because it needs forced tokens in the engine; phase 7 adds it. The parts that need no engine are in `mtplx-api`:
  - `thinking_guard.rs`: the state machine and its env config, including Python's quirks (no re-close once dormant; the forced `</think>` counts as a natural close);
  - `thinking_budget.rs`: the four client spellings and the operator budget, with Python's precedence.

  Their tests use vectors measured on Python's own code. `quiet_for` lets a speculative lane commit several tokens between two observes and still engage where the token-by-token lane would; a test checks this.

  The route side (`mtplx-server/src/guard.rs`):
  - The chat route resolves the budget once the prompt is encoded: the client's cap (read only when the request thinks and its thinking controls apply, as Python's request policy reads it), else the operator's `--agent-thinking-budget` (`off` by default, `auto` or a number) for a request that declares tools, or for every thinking request under `MTPLX_THINKING_GUARD_SCOPE=all`, then the `MTPLX_THINKING_*` variables. The variables are read on each request, as Python reads them; tests give the state their own (`AppState::set_guard_env`). The markers and the bridge are encoded once per text.
  - A guarded request carries a `TokenPolicy` over the guard (`Job.policy`). It observes when the engine asks about the next position: while quiet it answers `Free(quiet_for)`, while steering the forced id or the `<think>` ban, one position at a time (`Free(1)` where a ban is suppressed inside a tool call). Transitions are logged under `mtplx::thinking_guard`.
  - When the generation ends, the relay observes up to the token before the last (Python's loop never observes the last token) and reads the summary. It never observes backwards: after a stop string the policy may have seen more tokens than the client got.
  - The recent row (`/metrics`, the snapshot) carries `thinking_guard`, the summary or `{}` on every request, and `request_thinking_budget` and `request_thinking_budget_field` when the client sent a cap and thought, even when the environment switched the guard off. The client's `mtplx_stats` gets neither, as in Python.
  - The fake backend asks a request's policy as the engine does and writes a forced id in place of the script's next token, logging every overlaid position (`FakeBackend::steered`). A contract test runs a client cap, no cap and an operator budget with tools through the chat route: the forced positions, the bans, the reasoning and content split and the recent row.
  - Where the port differs from Python, on purpose:
    - Guarded output on the MTP and block lanes follows Python's one-token cadence. Python's MTP lane engages up to `depth + 1` tokens late, and counts `reentry_banned_positions` once per verify row.
    - `MTPLX_THINKING_BUDGET=none` is ignored, as Python's config path ignores it (its routing helper reads it as off).
    - Integers in the variables and the flag parse as Rust's `i64`; Python's `int()` also takes underscores and non-ASCII digits.
    - A client budget past `u64` counts as no budget (serde_json reads it as a float); Python honours it as an int.
    - Python's module docstring promises a re-close after dormancy; its code and tests do not, and neither does the port.
  - Not yet checked against Python's own answers: guarded chat recordings need a Python copy in an MP-M5 window, and so does a live check of the real engine on all three lanes.

  The engine hook is in, with the interface agreed with the lead (`mtplx-engine/src/policy.rs`):
  - `Request.policy` is a per-request `TokenPolicy`. The engine asks it before each sampled position, and it answers `Free(n)` (no overlay for the next `n` positions) or `Overlay`, a sparse change to that position's raw logits.
  - `Sampler::sample_with` subtracts the overlay before temperature, top-k and top-p, as Python's `penalty_overlay`. Greedy takes the first maximum of the f32 row, the lowest id on a tie as `argmax`. The first token's logprobs and the trace still read the raw row.
  - Without a policy nothing is called and `sample_with(row, None)` runs the old path op for op.
  - Each position is asked once: a lane keeps the answer for its next position, which the handle asks for before it forms a decode round.
  - Speculative lanes keep drafting. After `Free(n)` a round drafts at most `n - 1` tokens, so every row it verifies is free. After `Overlay` it drafts nothing, verifies row 0 alone (the head still gets its row, see §5b) and takes that row's overlaid argmax, as a one-token lane would; the first token is re-taken the same way.
  - An overlaid MTP lane sits out the batched round that step and runs alone; free lanes batch with their drafts capped. So greedy output with a policy is the same on one-token, MTP and block lanes, which a real-model test checks (`#[ignore]`, run by hand under the model-load lock). It passed on MP-M5 on the Quality pack (2026-12-13), solo and batched, and in the same window short stock parity (128 tokens, one-token, MTP3 and block 8) stayed 3 of 3 identical to Python's stock reference, so the policy step leaves output without a policy unchanged. Python's MTP lane engages up to `depth + 1` tokens late; the port follows Python's token-by-token cadence on every lane.
- **Logprobs are first-token only, as in Python.** They are served with `max_tokens` 1, no streaming and no stop strings, and K is at most `MTPLX_PROMPT_LOGPROBS_MAX` (128 when unset, blank or 0), read on each request as Python's `_logprobs_top_k_limit` reads it and shared with prompt scoring. Chat answers `choices[0].logprobs.content[]` with `token`, `logprob`, `bytes` and `top_logprobs`. Completions answers `tokens`, `token_logprobs`, `top_logprobs`, `text_offset` and `token_ids`. The values are a plain float32 log-softmax of the raw logits row, before temperature, top-k or top-p, as Python's `first_token_logprobs` takes them. The engine computes them (`first_logprobs` in `mtplx-engine`, the interface agreed with the lead: `Request.logprobs_top_k`, `Generation.first_token_logprobs`) at a lane's first sample. A logprobs request always runs as a one-token lane, never drafting, so that sample comes from its own solo row, and only such a request reads the row back to the host. Chat's `bytes` are the token's own bytes through the `ByteLevel` table, `null` where Python's rule gives none.
- **Prompt scoring is served** on `/v1/completions` (`echo` with `logprobs`, `max_tokens` 0 or absent), as Python's `_prompt_scoring_response` answers it.
  - The route checks the context first (only the prompt has to fit, since nothing is generated), then the sampler fields, then K against the shared logprobs cap (`logprobs={k} exceeds the prompt-scoring limit of {max} (MTPLX_PROMPT_LOGPROBS_MAX)`), then the length against `MTPLX_PROMPT_SCORE_MAX_TOKENS` (8,192 when unset, blank or 0). Both variables are read on each request, as Python reads them.
  - `stream`, `stop`, `temperature` and the other generation fields change nothing; the answer is one JSON body. `echo` without `logprobs` still generates.
  - The body has Python's keys in Python's order and no `timings`: the echoed text as the concatenation of each token decoded alone, `tokens`, `token_logprobs` and `top_logprobs` (index 0 `null` and `{}`), code-point `text_offset`, `token_ids`, the prompt-only `usage`, and `mtplx_stats` with `mode: prompt_scoring`, `prefill_chunk_tokens`, `prompt_tokens`, `scored_positions`, `top_k` and `prompt_eval_time_s`. A row keys alternatives by text: the best of colliding texts keeps the key, and the actual token's own value is written over it in place (byte pieces that decode to U+FFFD collide). Each distinct id is decoded once.
  - Python writes no metrics row for a scored prompt, so neither does the port. The request is listed in flight while it runs, and `/v1/mtplx/cancel/{id}` stops it between chunks.
  - The engine's design (`Request.score_top_k`, `Generation.prompt_scores`, `mtplx-engine/src/score.rs`):
    - A scoring request runs as its own lane from a cold cache: no bank lookup, no restore, no commit.
    - Each scheduler step runs one 256-row chunk of the whole prompt (Python's `PROMPT_SCORING_CHUNK_SIZE`, for the same GEMM shapes), so other lanes decode between chunks and a cancel takes effect between them.
    - Each chunk's logits are reduced on the device and dropped before the next forward: an f32 `logsumexp`, the top K through Python's block-64 prefilter (`_exact_top_k_ids`), and the next prompt token's logprob. Only `[rows, K]` ids and values and `[rows]` logprobs are read back, then sorted on the host by descending logprob and ascending id.
    - So one chunk's logits exist at a time, never the 22 GB a whole 22K-row prompt's f32 logits would take. A test scores 8,192 rows and bounds the peak. A real-model test (`#[ignore]`, run by hand under the model-load lock) requires that a 600-row prompt's lane scores equal, bit for bit, the same 256-, 256- and 88-row forwards called directly on one cache, and that 8,192 rows at K 128 peak no higher than a plain prefill of the same prompt plus 0.8 GB. It reports the distance from one forward over the whole prompt chunk by chunk without gating it, so a state lost at a chunk boundary would still show as later chunks far from it and the first close. That was the first oracle, and on MP-M5 (2026-12-13) the chunks sat a mean 0.21 nats (max 2.14) and 72.8% top-1 from it on the synthetic prompt. The 600-row forward and the chunks take different GDN recurrence lanes and GEMM shapes, and on this model rounding-size differences move scores that far (the KL gate past the first chunk, phase 5). The test in this form passed on MP-M5 (2026-12-14, Quality pack). The lane equalled its chunk forwards bit for bit, and 8,192 rows at K 128 peaked at 1.08 GB against a plain prefill's 2.44 GB, in 4.7 s. Against one forward, chunk 1 sat farthest (mean 0.251 nats, 72.3% top-1) and chunks 2 and 3 closer (0.175 and 0.160; 74.2% and 70.1%), so no state is lost across chunks.
    - The lane ends after its last chunk, before any decode. It sends no token, and only a lane that ran every chunk returns scores. A cancelled one ends without them, and the route answers 500.
  - Scoring runs between other lanes' decode steps, where Python serialises it under its lock. The values are the same; the timings differ. Ties at the K-th entry are unspecified in both.
  - Not yet checked: the scores against Python's own on the same prompts (live recordings and `check_live.py` in an MP-M5 window), which chunk the same way and are the real oracle.

### CLI

`mtplx-rs` keeps its name, so it never shadows Python's `mtplx` on `PATH`. As built:

- Decisions (the user, 2026-12-14):
  - `pull` and `serve` read a local-like ref (`models/Foo`, a first segment `models`,
    `outputs`, the plan/tool prefixes, an existing relative path) as a local folder, as
    Python's `_is_local_like_model_ref` does, and only fix it in the shared
    `mtplx_models::resolve::repo_id_from_ref`: parity work on its own branch, not deferred.
  - Bare `mtplx-rs` and `bench` commands keep Python's server discovery
    (`cli_support::discover`: the persisted app port, then 8091, 8000, 18083, 18085).
    No guard is added. Windows and farm scripts keep passing an explicit `--port`, and a
    missing one is a script bug, not a discovery bug.


| Command | What it does, and how it differs from Python |
|---|---|
| `mtplx-rs pull <model> [--model-dir \| --cache-dir] [--revision] [--endpoint] [--no-drafter] [--repair-file REL_PATH]... [--json] [--progress-json]` | Resolves a catalog name or alias, `Owner/Repo` or a Hub URL (`mtplx_models::resolve::repo_id_from_ref`), asks the Hub which commit the revision names now (the model-info route Python's `_query_repo_snapshot` calls), lists the repository tree at that commit and downloads every missing file from it into `<root>/<Owner>--<Repo>` behind `.mtplx-transfer.json`. When the Hub does not name a commit, the pull goes on at the revision itself, as Python's does. Each file streams to `<name>.part` with HTTP `Range` resume, its length and its LFS `sha256` or git blob id are checked before the rename, and a failed request or body retries from the `.part` up to three attempts. A file already there at its published size is judged as by Python's `--progress-json` pull, but for LFS files, which are always hashed (Python trusts the marker). A plain file stays while the Hub publishes the blob id the pack's markers record for it, so a file the user edited at its size is kept, and is fetched when the Hub has published it again; one no marker names must hash to its git blob id (`mtplx_models::pull`, `pull/recorded.rs`). A plain file that is not what its marker records is looked up in the repository's history (the Hub's `commits` and `paths-info` routes, `pull/history.rs`): another version the repository published at that path is stale and is fetched, which mends the packs earlier versions of the port left with an old file under a new marker; anything else, or no answer within 30 s, is the user's edit and stays. Python does not ask, for its pull leaves no such pack; `models --check` compares markers only, as Python's, and calls it current. While a pull is unfinished, `.mtplx-transfer.json` lists the files it has replaced and their digests (`landed`), which override the last finished pull's `.mtplx-source.json`, so an interrupted pull claims nothing it did not fetch, and the files it set out to fetch (`parts`, the port's own key). A `.part` goes on only when it was cut off a download of the same published file; any other is discarded, as Python discards an `.incomplete` file. `--json` goes the same way; Python's goes through `snapshot_download`, which fetches every file again, overwrites edits and can exit 0 with a marker that names a file the Hub refused. Ends by writing Python's `.mtplx-source.json`: `repo_id` and `revision`, and with a commit also `resolved_sha`, `pulled_at`, `engine_version` (3.1.0, the Python version the port matches) and each file's `size`, `blob_id` and LFS `sha256`, the bytes Python's `_write_source_marker` writes. The result's `resolved_sha` is that commit. Python records `"revision": null` when no `--revision` is given; `mtplx-rs pull` asks for `main` by default and records `"main"`. `--endpoint` defaults to `HF_ENDPOINT`, else the public Hub. Progress goes to stderr, the pack's path to stdout. `--progress-json` prints Python's events, one compact JSON object per line on stdout (`resolving`, `start` or `resume`, `progress`, `retrying`, `verifying`, `complete`, then `result`, or `failed` or `cancelled` on a failure or SIGINT, exit 1 or 130), with the keys the Swift downloader reads; `--json` prints the result (or Python's error payload) as one `indent=2, sort_keys` document; neither writes to stderr, and `--progress-json` wins when both are given. After the pack, a pack whose family has a registered drafter (Qwen4 35B-A3B, Inkling 2 Mini) and a host with the memory floor (36 or 32 GiB, after `MTPLX_MEMORY_BUDGET`) gets the drafter pulled beside its `block_drafter` or `drafter` folder at the pinned revision and swapped in once its `config.json` and every `.safetensors` file can be read, best effort; `--no-drafter`, `HF_HUB_OFFLINE`, `MTPLX_OFFLINE` or `MTPLX_AUTO_FETCH_DRAFTER=0` skip it, and an attempt adds `optional_drafter` to the result. A drafter folder a pack's own JSON names (`optional_drafter.target_subdir`) must be plain names inside the pack, or nothing is fetched: Python joins it unchecked. `--repair-file REL_PATH` (repeatable) downloads that file again from its first byte, whatever is on disk, and renames it over the old copy once it verifies; every other file that is present stays. A path that names no file inside the pack is refused with exit 2 before any request, a file the revision does not publish with exit 1 before anything is written. Not yet: a default model when none is named, the Hugging Face cache scan, `--download-backend`, backoff between retries. A pull of a pack already present re-hashes its LFS files to prove them, and in a pack without a pull marker the plain ones too, so a stale `model-vision.safetensors` or `tokenizer.json` there is fetched again whoever published it (Python checks only that shard, and only for `Youssofal/` packs) |
| `mtplx-rs list [--model-dir \| --cache-dir] [--model-search-dir DIR]... [-a] [--json]` | Python's `mtplx list`, the same text and JSON (`mtplx_models::library`): every pack under the model roots (the download folder from `--model-dir`, `MTPLX_MODEL_DIR` or `~/.mtplx/models`, then each `--model-search-dir`, then `MTPLX_MODEL_DIRS`), Hugging Face `models--Owner--Repo` layouts by their ready snapshot, and without `--model-dir` the ready repositories of the Hugging Face hub cache. Each row carries its size, `validate_mtplx_model_files`, the launch profile it recommends and its catalog id. Folders that are missing or on an unplugged drive are reported. The app's `settings.json` (`MTPLX_APP_SETTINGS_PATH`) orders the rows and hides some; `-a` shows those too. Not yet: defaults from `~/.mtplx/config.toml` (`model_dir`, `model_dirs`) |
| `mtplx-rs remove MODEL [--model-dir \| --cache-dir] [--model-search-dir DIR]... [--missing-ok] [-y] [--dry-run] [--json]` | Python's `mtplx remove`: deletes one pack from the download folder, the same text, JSON and exit codes (`mtplx_models::library::resolve_cached_model_target` and `remove_cached_model`, `mtplx-cli/src/remove.rs`). A ref with a path separator or a `.`/`..` part is refused; a folder name that exists wins over the alias table; with `--model-dir` alone that folder is the only one searched, otherwise a pack held by two roots, or only by a `--model-search-dir`, is refused and the message names `--cache-dir`. A ref that matches no folder is tried as a selector (catalog id, repo id, slug or basename) before `removed: false` with Python's suggestions (exit 1, 0 with `--missing-ok`). A folder that carries a catalog pack's name but holds another build (`is_another_build`) is not that pack: asked for by repo id or alias the answer is `removed: false` with the folder's name as the suggestion, and only that name removes it. This fork's Python does the same; upstream 3.1.0 deletes the folder. A containment fence refuses anything not directly inside the download folder. A symlink (even a dangling one) is unlinked and never followed, and links inside a removed pack go with it; a plain file is refused. `--dry-run` prints the size and the `settings.json` entries that would go. Without `--yes` and a terminal it exits 1 with `confirmation_required`; on a terminal it asks `Delete this cached model? [y/N] ` and only `y` or `yes` goes on. After the removal the pack's ids are dropped from `hidden_models` and `model_order` (other keys kept; no file is created when nothing matches; a failed write is a `warning`). Differs from Python: end of input at the prompt is a no (exit 1) where Python prints a traceback; a settings write failure's `warning` carries Rust's error text; defaults from `~/.mtplx/config.toml` do not exist yet, so `--model-dir` always counts as named. Delete reads refs as Python's `_is_local_like_model_ref` does (an existing relative path, or a first segment `models`, `outputs`, `RESEARCH:PLANS` or `REFERENCES:TOOLS`, is a path, not a repository); `mtplx_models::resolve::repo_id_from_ref`, which pull and serve use, does not yet |
| `mtplx-rs models [list [-a] \| hide MODEL \| unhide MODEL \| reorder [MODEL... \| --reset] \| delete\|rm MODEL] [--check \| --update [REPO...] [--installed-path DIR] [--repair-file REL_PATH]... \| --install-drafter REPO_OR_DIR [--dry-run]] [--progress-json]` | Python's `mtplx models`: with no subcommand or `list`, the listing above. `hide` and `unhide` add or drop the model's id in `settings.json`'s `hidden_models`; `reorder` writes `model_order`, or clears it with `--reset`. A model is named by its catalog id, repo, slug, folder name or path, or the part after `/` or `--`; an unknown one gets Python's suggestions, an ambiguous one its candidates. The file is rewritten as Python does: other keys kept in place, a temporary file renamed over it, a new file mode 0600, an existing one keeping its mode, and a file that is not a JSON object left alone. Each subcommand takes `--model-dir`, `--model-search-dir` and `--json`. `--check` (with no subcommand or `list`) is Python's `mtplx models --check`: each cached pack's pull marker against the models manifest (`MTPLX_MODELS_MANIFEST_URL`, else `https://mtplx.com/releases/models.json`, 5 s) and, for a pack the manifest does not name, the Hub (`--endpoint`, else `HF_ENDPOINT`), as current, update-available, repair-needed, engine-update-required or unknown, with the bytes an update or repair downloads and the pack's optional drafter; text or `--json`, exit 0, and a network failure is no update information. `delete` (alias `rm`) is `mtplx-rs remove` below, its messages headed `mtplx models delete`. `--update [REPO...]` is Python's `mtplx models --update`: the named packs (or every pack in the download root the check finds stale or in need of repair) synced to the manifest's revision through a staging folder beside the pack (`.<name>.update-staging`: unchanged files hard-linked, only changed files downloaded), verified (size and digest of every file, the required files, completeness), then swapped in under the `.<name>.update.lock` lock through `.<name>.update-backup`; a failure leaves the pack as it was, a swap cut short is undone by the next run, and a symlinked pack, staging, backup or lock path is refused. `--installed-path DIR` (with one REPO) updates that folder; `--repair-file REL_PATH` (repeatable, with one REPO) downloads that file again into the staging folder even when the revisions match, and fails before staging anything when the revision does not publish it or the Hub gives no listing; `--json` prints `{"updated": [...]}`, `--progress-json` streams the pull events with `downloaded_bytes`; exit 1 when a pack failed, 2 for `--installed-path` or `--repair-file` without exactly one REPO or for a bad `--repair-file` path, 130 when interrupted. `--install-drafter REPO_OR_DIR` fetches only a cached pack's optional drafter into its folder inside the pack, staged and swapped in the same way (the trunk is not downloaded); `--dry-run` prints the plan and fetches nothing. The lock files stay after release, as Python's do (every process locks the same file). Unlike Python, `--json` updates take the same staged delta path (Python's goes through `snapshot_download`), and text mode prints no progress bar. Not yet: defaults from `~/.mtplx/config.toml` (`model_dir`, `model_dirs`) |
| `mtplx-rs settings [get\|set\|key=value…] [--url \| --host --port] [--api-key \| --api-key-file] [--json]` | An HTTP client of `/v1/mtplx/settings` with Python's `key=value` parsing (JSON, else text), its output lines and its `restart_required` and `unknown_settings` messages. Without `--port` it finds the server as Python does (`cli_support::discover`). It probes the app's persisted port, then 8091 (Rust's default), 8000, 18083 and 18085. `set` refuses when more than one server answers. The key comes from `--api-key`, `--api-key-file`, `MTPLX_API_KEY` or `MTPLX_AUTH` (`cli_support::api_key`). It goes only to a server whose keyless `/health` or 401 proves it is MTPLX. A 401 or 403 prints Python's `Authentication required` line and exits 1. For a 422 it prints the server's message and exits 2, where Python prints a generic failure and exits 1 |
| `mtplx-rs config show\|set KEY VALUE\|unset KEY\|reset [--config P] [--dry-run] [--json] [--yes]` | Python's `mtplx config` on the user config (`--config`, else `MTPLX_CONFIG`, else `~/.mtplx/config.toml`), with its 44 keys, value checks and messages, output lines, JSON and exit codes (`config.rs`, `user_config.rs`). Writes go through a port of `toml_lines.py` (`toml_lines.rs`), never a TOML writer, so a file edited here is byte for byte the file Python would write, comments, other sections and unknown keys kept. The write is atomic (a same-directory temp file, then a rename), a new file is 0600 and an existing file keeps its mode. `toml_edit` only parses, to refuse malformed TOML before and after an edit. `reset` without `--yes` off a terminal exits 2. A TOML parse error reads as `<message> (at line L, column C)` in the parser's own words, and the parser is TOML 1.1, where Python's is 1.0. `set` takes whole numbers up to 64 bits (Python has no limit). The terminal choices for the `*_opens_in` keys are read with `plutil` |
| `mtplx-rs doctor [--url \| --host --port] [--api-key \| --api-key-file] [--model-dir] [--summary \| --json]` | A subset of `build_diagnostic_checks`: the chip (arm64), macOS (14 or later), memory (total and reclaimable), free disk at the model root (a warning under 50 GiB), `model.cache` (a warning when the model root, `--model-dir` else `MTPLX_MODEL_DIR` else `~/.mtplx/models`, holds no complete pack; Python asks only for its default model), the server's `/health` (which also covers Python's `port.mtplx_server`), `power.low_power_mode` and `power.thermal_pressure` (`pmset -g`, `pmset -g therm`, read as Python reads them), `app.last_failed_start` (the app's report, `MTPLX_START_FAILURE_REPORT` else `~/.mtplx/logs/last-failed-start.log`: a warning when under 14 days old, with its header and last 60 lines under `observed`), `powermetrics` and `smc`. Checks Python also has carry its ids. `--summary` prints Python's short report (`MTPLX doctor: <verdict>`, `PASS|WARN|FAIL <id>: ...`, the fix under each that did not pass). It finds the server and sends the key as `settings` does; a refused key is a warning. Text output exits 1 on a failed check, where Python always exits 0; `--json` exits 0 as in Python |
| `mtplx-rs status [--url \| --host --port] [--api-key \| --api-key-file] [--model-dir] [--json]` | Python's `mtplx status` lines for the Rust port: this binary (Python prints its interpreter), the platform, the working directory, the model root and its complete packs, the Hub token `mtplx-rs pull` would send (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`; it does not read `hf auth login`'s), the `smc` fan tool, and the server's `/health`, which Python's text leaves out. `--json` names Python's `huggingface` and `thermal_control` sections. It exits 0 except for a bad API-key flag (2), as Python's does |
| `mtplx-rs stop [--host] [--port] [--api-key \| --api-key-file] [--grace-seconds] [--json]` | Python's `mtplx stop` (`ops::stop`). Without `--port` it finds the server as `settings` does and refuses when more than one answers. It signals only the pid the server's `/health` reports (`jit.router_pid`, else `startup.pid`), and only after `lsof` shows that pid owns the listening socket for the host. It sends SIGTERM, then SIGKILL after the grace (10 s), and SIGKILL only when the socket has not moved and `ps` shows the same start time and command. It refuses a non-loopback `--host`, a port held by something that is not MTPLX, and a gate it cannot confirm as MTPLX; the texts, JSON results and exit codes are Python's. Not ported: the 15 s grace Python gives a JIT router, and its app launch-id check, since the Rust server has neither. `--url` is refused |
| `mtplx-rs serve --pack <dir, catalog name, repo or URL> [--model-dir]` | `--pack` resolves through `mtplx_models::resolve::resolve_pack`, so a pulled model serves by name. With `MTPLX_APP_PARENT_PID` set (the app sets it to its own pid), the server stops within a second or two of that process going away, as Python's watchdog does (`ps -o stat=`, a zombie counts as gone). `--api-key`, `--api-key-file`, `--no-auth`, `--trust-network`, `--rate-limit` and `--cors-origin` resolve as Python's `mtplx serve` resolves them (`serve_auth.rs`). A missing key file is created with a fresh `mtplx-` key (mode 0600), and the key is printed once. The source is `flag`, `file`, `env:MTPLX_API_KEY`, `env:MTPLX_AUTH`, `none` or `disabled_by_no_auth_flag`. A keyless bind off localhost is refused with Python's lines and exit 2 before anything loads, unless `--no-auth --trust-network`. After the ready line it prints Python's `Chat UI` (through the browser sign-in when a key is set), `API key` and `Health check` lines. All of this goes to stderr, where Python's CLI prints to stdout. `--agent-thinking-budget` (`off`, `auto` or a number, with Python's help text) sets the operator's thinking budget for agent requests (§5f) |
| `mtplx-rs encode --pack P --request R` | Prints a chat request's prompt ids. The contract recorder uses it |
| `mtplx-rs max --on\|--max\|--off\|--status\|--install\|--grant-sudo\|--revoke-sudo [--no-daemon] [--json] [--dry-run]` (alias `mtplx-rs fan`) | Phase 7 (section 5g): Python's `mtplx max`, with its output lines, its sorted `--json` and its exit codes. `--status` first restores fans a dead max session left pinned. `--install` installs ThermalForge with the passwordless sudoers rule for that binary; `--grant-sudo` and `--revoke-sudo` install and remove the rule alone |
| `mtplx-rs forge probe <dir> [--json]` | `probe_source` for local folders, the same JSON and message as `mtplx forge probe` for Qwen4 checkpoints, GGUF, config-only and unrecognized sources. Hub ids, single files, forged or MTP-sidecar packs and other architectures fail closed with `rust_port_gap:<name>` (phase 7, Forge) |
| `mtplx-rs forge build --repo <dir> --recipe qwen4-optimized-quality --verification streaming --out O --run-id R --branded-name N [--model-root] [--json] [--dry-run]` | The Optimized-Quality build with streaming verification, byte-identical to Python's on the contract checkpoints, and the `--dry-run` plan for any recipe. Other recipes, full-load verification, `--verify-existing`, fp16 bodies and vision grafts refuse before writing. stdout has no mlx_lm `[INFO]` line |
| `mtplx-rs forge inspect <pack> [--json]` | Prints the pack's `mtplx_runtime.json` (indent 2, sorted). A folder without one refuses (`rust_port_gap:inspect_model`) |
| `mtplx-rs forge verify <pack> [--json]` | File checks only: the `quality_pack` checksums and every shard's header, extents and index; prints `checksums`, `inventory` and `loaded_model_verify`. `--stamp` refuses |
| `mtplx-rs forge cancel <run-id>` | Writes the cancel marker (`$MTPLX_FORGE_CANCEL_DIR`, else `~/.mtplx/forge-cancel`) that a running build checks before and after converting; the build then exits 130 |
| `mtplx-rs forge recipes [--json]` | New: the named recipes `--recipe` accepts, marking the two the Rust build runs |
| `mtplx-rs bench compare\|run\|serve\|aime` (phase 7) | The `mtplx bench` actions that need no model in the process, through `mtplx-bench`; see phase 7's benchmarks record. `run` is the `http` harness only, against a running server. `aime` runs the AIME runner in the client rather than in the server. Without `--url` or `--port`, each finds the running server as the other commands do. As in Python, `aime` refuses to guess when more than one is running. Python's `bench serve` takes `http://127.0.0.1:8000` instead. The key comes from `--api-key`, `--api-key-file`, `MTPLX_API_KEY` or `MTPLX_AUTH` |

### App

`rust/crates/mtplx-app`, one window with a sidebar (Dioxus 0.8.0-alpha.4, desktop; reqwest on the
desktop launcher's tokio runtime). `rust/tools/app/bundle.sh` wraps the binary, and `mtplx-rs`
beside it, in a minimal `MTPLX.app` so the window has a bundle id.

- **Server:** starts `mtplx-rs serve` as a child process (pack or model name, MTP drafts; the field
  starts on the default Quality pack when it is installed and complete), logs to
  `~/.mtplx/logs/mtplx-app-serve.log`, stops it with SIGINT then a kill after five seconds, and
  shows the engine's state, pack, context window, load time, uptime, speculation, totals and MLX
  memory from `/health`. It reads whatever server answers at its URL, so it adopts one already
  running.
- **Models:** the packs on this Mac with Serve buttons, and the catalog with a filter and Pull,
  which runs `mtplx_models::pull` on a runtime worker and shows a progress bar.
- **Chat:** streams `/v1/chat/completions`, with the reasoning folded above each answer, and a
  Stop button that calls `/v1/mtplx/cancel/{id}`.
- **Metrics:** decode and prefill rates, first token, lifetime totals and MLX memory, a five-minute
  decode sparkline, the requests in flight with Cancel, the last requests, and thermal pressure and
  fan state, from `/v1/mtplx/snapshot` and `/health` polled every second.
- **Settings:** temperature, top p, top k, the response cap, thinking and effort (the route's auto, low, medium, high, xhigh),
  sent as only the changed keys to `POST /v1/mtplx/settings`.
- **Fans** (phase 7, section 5g): the fan tool, each fan's actual and target speed and mode,
  from `/v1/mtplx/thermal/status`, and Max and Default buttons that call
  `/v1/mtplx/thermal/fan_mode` and report a change only when it was verified.

Not yet: the metrics SSE stream (the window polls), parameter controls in Chat, launch settings
kept in the app's own file, and a fit badge per catalog model. Not in phase 6: Forge, the AIME
benchmark, Hermes, client integrations, onboarding, fan control (added in phase 7: the Fans tab).

### Contract tests

- **Fixtures** live in `rust/crates/mtplx-server/tests/fixtures/python/`.
  - They are recorded by `rust/tools/contract/record.py` from `python -m mtplx.server.openai`, which this session starts on a spare port under the MP-M5 lock. They are never recorded from production ports.
  - The recording server runs the stock arm (`stock.env`) and `--generation-mode ar`, with greedy requests and `--no-stats-footer`.
  - Each case holds the request, Python's status and body (or its SSE frames), and the raw generated text for the same prompt ids, from `/v1/completions`. The raw text keeps `</think>` and the tool markup.
- **Without a model** (`cargo test`), the server runs on the fake backend, which replays the raw text's token ids. Each case's response is compared with Python's:
  - JSON values are equal, apart from volatile fields (ids, timestamps, timings, `mtplx_stats` values), whose types are checked instead.
  - A listed set of Python-only extension keys is allowed to be missing.
  - The Responses and Messages encoders are also fed the recorded chat events directly, and their output is compared with Python's recorded Responses and Messages streams.
- **With a model**, in a lock window, `rust/tools/contract/check_live.py` sends the same requests to a live `mtplx-rs serve` (AR, greedy) and compares the texts too.
- **Prompt scoring** has fixtures of its own in `rust/crates/mtplx-server/tests/fixtures/scoring/`, recorded without a model by `rust/tools/contract/record_scoring.py`. It calls Python's `_prompt_scoring_response` with the pack's tokenizer (loaded as the runtime loads it) and a stand-in scorer that returns fixed scores. Each case holds the request, those scores in the engine's `PromptScores` shape, and Python's body, or the `detail` of its 400. The Rust test gives the fake backend the same scores and requires the same body key for key (the id and time aside), with `stream: true` and without `max_tokens` too. The cases cover one token, K 0, 3 and 5, multibyte text, U+FFFD collisions, tied values, K 129 and an 8,193-token prompt.

### Results (2026-12-12)

**Contract tests.** `rust/crates/mtplx-server/tests/contract.rs` sends each of the 85 recorded
Python cases to the Rust server on the fake backend, and all 85 pass. The fake backend
replays each logprob case's recorded values, so the shapes are checked here and the numbers in the
live window. The gap list is empty and may only stay so: a listed case that passes fails the test.

**The session bank in the chat pipeline (the merge of phase 4, f677e8b4).**
- **Planning.** `chat::start` plans each chat-shaped request (chat, Responses, Messages) with `banking::plan`, reading the body's messages, metadata, `user`, `chat_id`, `conversation_id` and token budget. The session key rides `Job.session` into the engine's `Request`.
- **Reporting.** `Relay` settles the engine's `SessionOutcome` into `Ended`. Its fields join `mtplx_stats`, and its restored tokens become `usage.prompt_tokens_details.cached_tokens`. A turn that ended at a stop or its budget commits.
- **Stop strings.** On a stop string, a banked relay sets the run's stop flag and waits for the engine's last event, which carries the outcome. An unbanked relay still drops its receiver, as before.
- **`/v1/completions` stays unbanked**, as phase 4 left it.
- **Startup.** `AppState::start_banked` (and `with_banked_backend`, which the tests use) installs a `BankAdmin` through `set_session_admin`. Each admin answer runs a `BankCommand` on the engine thread through `EngineHandle::bank`, off the async runtime (`spawn_blocking`, 30 s limit), and builds Python's JSON from the `BankAnswer`.
- **Bank commands** (`Job::Bank`) run between lanes, never inside a forward. The store's own file work runs on the caller's thread, not the engine's.
  - `Report`: the bank's limits, stats and entries (session, tokens, bytes, checkpoints, times), the last lookup's diagnosis, and the SSD tier's description.
  - `ClearSession(id)`: drops the session's RAM entries, cancels its queued SSD writes, and removes its rows and orphan blobs from the store.
  - `ClearAll`: drops every RAM entry and queued SSD write, then clears the MLX cache unless a lane is decoding (`live_decoders_active`). The store's rows stay, as Python's cache clear keeps the cold tier.
  - `ArchiveSsd`: writes the manifest, moves the store to `archive-<unix_s>` and starts an empty one. Without an SSD tier it is refused with `ssd_cache_disabled`.
  - After a commit or a command changes the bank, the engine republishes its report in `EngineStatus.bank_report`, so the snapshot, which the stream polls several times a second, reads it without a round trip.
- **The server's side.** `banking::Sessions` keeps what Python's rows carry beside the bank's entries: created and last access, last commit, revision, turn prompt lengths, hits, last miss reason and restore mode. A clear forgets the session. Capabilities list the SSD routes and say whether the SSD tier is on.
- **Shapes.** `rust/tools/contract/admin-shapes.json` lists the keys and JSON types clients read in each answer. The server's unit tests, `tests/contract.rs`'s banked test (`FakeBackend::banked`) and `check_live.py --admin` all check against it.
- **Kept simpler than Python:** `in_flight` is always false, per-prefix hits are 0, `eviction_log` is empty and `lease_nbytes` is 0. `cold_tier_flushed` is false: a clear cancels queued SSD writes but does not wait for the one in flight, as Python's 10 s flush does.
- **Live check:** skipped in this track's own window on 2026-12-12 (production on 8003 logged `pressure_trim` at 16:03 with one test copy loading, and swap was nearly full), then run on its merge into `feat/rust-dioxus-port` (`4446ed9a`'s tree, MP-M5, 20:36–20:39). On a server with the session bank on and an SSD store, `check_live.py --admin` passed 7 of 7 steps and `check_live.py` matched 30 of 30 cases. Under concurrency with the bank on every request got its solo tokens. Bank-parity was not rerun on that build; phase 4 ran it on its own branch (18 of 18).
- **Live check at dedf5542** (13:44–13:45, bank on, RAM only): `check_live.py` passes 30 of 30, as before the merge.
  - Two chat turns in one named session reported the bank's outcome in `mtplx_stats` and committed: `/admin/sessions` listed 73 tokens, and the bank held 3 entries.
  - Both turns missed, as expected.
    - The first reported `prefix_divergence_at_token`, which is Python's answer for a new named session when the bank already holds entries.
    - The second reported `no_snapshot_coverage`: §5e restores only where a cold prefill ends a forward, and turn 1's position 44 is not one.
  - Sending the same 36-token prompt three times (13:49) gave a hit on the second and third, one as JSON and one as a stream.
    - `cached_tokens` was 35 in both `usage` and `mtplx_stats`, with 1 new prefill token, `reference_lease`, and a RAM restore in 0.7 to 0.9 ms.
    - The text matched the cold answer.

**Live windows (MP-M5, 13:04–13:12 and 13:30–13:32, Quality pack, AR).**

| Route | First token, median of 5 | Whole answer of 14 tokens |
|---|---|---|
| chat | 92.0 ms | 282 ms |
| responses | 92.4 ms | 282 ms |
| messages | 92.3 ms | 283 ms |
| completions | 55.6 ms (8-token prompt) | 1,050 ms (64 tokens) |

The chat-shaped routes used a 31-token prompt. Decode ran at 63 to 68 tok/s, and the warm load took 2.8 s.

- **Cancel and CLI.** A cancel ended its stream 6 ms later and left nothing in flight. `mtplx-rs settings` (show, set, get, a range error and a restart-only key, both exit 2) and `doctor` worked against the live server.
- **`check_live.py`: 30 of 30.** 23 checks match the Python server's recordings, and the other 7 match the stock graph.
  - Six of the 23 passed only after a fix. `/v1/completions` dropped `</think>` and `<tool_call>` from its text, while Python's decode (`skip_special_tokens` false) keeps them. The completions decoder now keeps special tokens other than the stop ids (`DeltaDecoder::with_special_tokens`).
  - The other 7 are the server's numerics, not the port's. The server recorded them with `prefill_route: "contiguous_dense_decode"`, the MTP head loaded. For `"2 + 2 ="`, the stock graph's top-5 logits are 17.875, 15.8125, 15.5, 13.875 and 13.4375; Rust's gaps match them exactly, while the server's gap to `"\n\n"` is 3.1875 against 2.375. The lead traced both sides at 0 gap over every step.
  - So `check_live.py` also accepts the stock graph's answer, which `stock_reference.py` records from `rust/tools/parity/reference.py` (stock.env, AR, 26 prompts in 64 s) into `rust/tools/contract/stock-reference.json`.
  - chat-basic, chat-multi-turn and resp-basic match the stock graph's text exactly, and chat-effort-medium as a prefix of it. The three logprob rows match its top-5 logit gaps; a logprob gap is a logit gap.
- **Heap (dhat, the whole run of 24 streams of 1 and 257 tokens, load included).**
  - The route crates allocate about 47 times per generated token: `mtplx-api` 24.9, `mtplx-server` 21.9. That agrees with the fake-backend bench.
  - Building the model's graph dominates: `mtplx-qwen4` about 1,900 and `mtplx-mlx` about 950 per token, prefills included.
  - The peak live heap was 283 MB.

**The app on screen.** All five tabs were clicked through on MP-M5 against `mtplx-rs serve` of a
pack with no weights, which answers every route while its engine reports `failed`. Server shows the
failed badge with the engine's reason; Settings reads the live values, and Apply set `top_k` 40,
which `GET /v1/mtplx/settings` then returned; Metrics shows its tiles, in-flight, last requests,
memory and thermal; Chat sends, clears the draft and shows the load error. Seen there and fixed:
Settings kept its "Reading…" line beside the error, and Chat left an empty reply bubble after one.
Also seen, and left: a controlled input (`value` plus `oninput`) loses keys that arrive faster
than the round trip through Rust. Typing one key at a time came through intact, so normal typing is
probably unaffected, but that is untested; a paste is one event.

**Not run: the walk with a real model.** On 2026-12-12 the user chose to skip it, so these were never clicked through in the app and none of them counts as passed there:
- a streamed reply;
- Start and Stop on a real pack;
- Pull and cancel.
The routes behind them are covered without the app, by the live `check_live.py` (30 of 30) and the cancel timing above.
The one attempt got as far as Start. The pack field opened empty, with the default path only as placeholder text, so Start refused. Commit 6ea3aafd now fills the field with the default Quality pack when that pack is installed and complete.

**Route cost, without a model (§7).** Two benches in `rust/crates/mtplx-server/benches/` drive the
real router over the fake backend, which answers with one token repeated, so the figures are the
server's own: HTTP, the prompt's encoding, the relay, detokenizing and the SSE frames. A raw TCP
client with a preallocated buffer adds no allocations of its own.

- `route_heap` (dhat) counts allocations per streamed token as `(stream of 257 − stream of 1) / 256`.
- `routes` (Criterion) times the first token frame and whole streams of 1 and 256 tokens.

The baseline found the stream detokenizer quadratic: `Detokenizer::push` decoded every id so far on
every token, on every route. It now decodes a short window and appends what the window adds, which
is exact for Qwen's byte-level decoder (a test compares it with the full decode token by token).

| Route | Allocations per token, before → after | Bytes per token, before → after |
|---|---|---|
| chat | 306.9 → 48.2 | 17,533 → 3,897 |
| completions | 302.9 → 44.2 | 17,084 → 3,448 |
| responses | 304.9 → 46.2 | 18,287 → 4,651 |
| messages | 295.9 → 37.2 | 15,534 → 1,898 |

Before is cdb8433c with the benches added (3ff8cfc2); after is 1cf0f145. These are dhat counts at
256 tokens; before grows with the answer's length, after does not. MP-M5 (M5 Max, 128 GB), Quality
pack's tokenizer.

| Route | First token frame, before → after | Per streamed token, before → after | Stream of 256 tokens, before → after |
|---|---|---|---|
| chat | 125 → 134 µs | 9.64 → 1.69 µs | 2.61 → 0.54 ms |
| completions | 107 → 123 µs | 8.71 → 1.54 µs | 2.34 → 0.49 ms |
| responses | 166 → 174 µs | 9.20 → 1.63 µs | 2.49 → 0.59 ms |
| messages | 137 → 158 µs | 8.60 → 1.45 µs | 2.31 → 0.48 ms |

Medians of five Criterion runs of each binary, before and after interleaved (30 samples per bench).
Per streamed token is `(stream of 256 − stream of 1) / 255`. The Mac was busy with other sessions
(load average 8 to 16), so the first-token figures move by ±20 µs between runs, and before and
after do not differ beyond that. The dhat counts are exact and come from one run each.

What is left per token, about 45 allocations and 1.9 to 4.7 KB, was not broken down by call site.
Per token the server builds the chunk as a `serde_json::Value`, writes it out, frames it as SSE
and sends it over a channel. At about 1.5 µs against a decode step of milliseconds, it was left
as it is.

To run them: `cargo bench -p mtplx-server --bench routes` and
`cargo bench -p mtplx-server --bench route_heap` from `rust/`. Neither loads a model; both need the
Quality pack's tokenizer (`MTPLX_PARITY_PACK` names another pack).

### Where the build differs from this design

- **The chat page at `/`** (phase 7, `chat_ui.rs`): Python's template is embedded unchanged (`assets/chat_ui.html`, taken from `_chat_ui_html` with its escapes evaluated). It is filled by Python's eight sequential replaces, and two unit tests check it byte for byte against Python's render for the same values. The controls start from the values the settings route reports. `HEAD /` answers 200 with no body. The API-key note reads "API key required" when the gate holds a key, else "local · no API key", as Python's does.
- **Session admin:** the `/admin/sessions*` and `/admin/cache/*` routes, and the snapshot's
  `sessions` and `session_bank`, read a `SessionAdmin` trait object. Its methods return boxed
  futures, because the bank answers from the engine thread. With the bank on, `BankAdmin` gives
  Python's shapes with the simplifications listed under Results above. Without it, `NoSessionBank` gives
  Python's no-bank bodies, including `{enabled: false}` and `ssd_cache_disabled` for the SSD tier.
- **Settings body** (`settings_view.rs`, built after phase 6): the GET answers Python's 63 top-level keys in
  Python's order. The snapshot's `settings` carries the same builder's 54 keys, and `/health`'s
  `startup.model_controls` the same `model_controls`. Each value says what this server does:
  - compute mode `lossless`;
  - tool prompt mode `native`, with no hybrid tool contract, so `tool_contract_active` is false and
    the policy version is `native_template_tools:rust:v1`;
  - template profile `tokenizer`, with the hash of the pack's `chat_template.jinja` as Python's text mode
    reads it;
  - `depth_max` is the pack's `mtp_depth_max` (3 on the Qwen4 pack; Python's descriptor says 5);
  - no quantized KV and no adaptive policy;
  - the SSD tier and RAM limits come from the session bank's report;
  - `ram_session_block_prefix_restore` is false, because inexact restores are opt-in per request;
  - `ssd_session_cache_min_prefix_tokens` is 0, because no prompt is skipped for length;
  - `profile_digest` is Python's `execution_profile_digest`, the one `/health` and the text routes'
    receipts carry (`mtplx_api::compute_mode::profile_digest`);
  - `support_level` stays `rust_port`.

  The contract test checks every key's type and the key order against the recorded Python answers.
  The request gate (`gate.rs`, phase 7) is Python's two middlewares, outermost first:
  - the origin policy: no `Origin` passes, the request's own origin passes with nothing added, an
    allowlisted origin gets the CORS headers and a merged `Vary` but never the same-origin-only
    paths, every other origin is refused 403, and a preflight is answered before the key check;
  - the API key (`Bearer`, `X-API-Key` or the sign-in cookie) on every path but the dashboard bundle
    and `/mtplx/browser-auth`, then the 60-second sliding-window rate limit, keyed by the key's digest
    or the peer address.

  `/mtplx/browser-auth` (GET with the key or a one-use ticket, POST with the key in the body) sets the
  `HttpOnly` cookie, and `/mtplx/browser-auth/ticket` mints the ticket URL. Every 401 carries
  `WWW-Authenticate: Bearer realm="mtplx"`, and every 401 and 403 carries `X-MTPLX-Server: 1`. Its
  building blocks are in `security.rs`, each tested against vectors measured with Python's own
  functions. The policy is set with `AppState::set_security`, and every answer that reports it reads it
  from the gate: `/health`'s `api_key_required`, `api_key_source` and `rate_limit_per_minute` (and the
  first two in `startup`), the settings' `api_key_required` and `api_key_source`, `/v1`'s Open WebUI hint
  and the chat page's note. The key itself appears in no answer. `mtplx-rs serve` sets the policy from
  its flags (`serve_auth.rs`, in the CLI table).
- **Client controls** (`client_controls.rs`, built after phase 6): requests are gated as Python's
  `_client_controls_allowed` and `_client_thinking_controls_allowed` gate them. The client hint
  comes from `X-MTPLX-Client`, `X-Client-Name`, `metadata.client` or `metadata.client_label`, then the
  user agent or Open WebUI's `x-openwebui-*` headers, never from the launch environment. For the four
  connected clients (Pi, OpenCode, Hermes, Open WebUI), `managed_client_controls` decides: under `app` the
  request's sampler and thinking fields are ignored; under `auto` only its sampler fields; under
  `client` neither. MTPLX's other surfaces keep the server's sampler and their own effort. Anonymous
  callers are honoured unless `MTPLX_CLIENT_CONTROLS_DEFAULT=hints`, where only
  `X-MTPLX-Allow-Client-Controls` or `metadata.allow_client_controls` opts in. Under a live setting the
  policy falls back to `MTPLX_MANAGED_CLIENT_CONTROLS`; that variable and `MTPLX_CLIENT` are read once
  at start. Ignored fields are dropped unchecked, as Python drops them.
  - Chat, Responses and Messages apply both gates, completions the sampler gate,
    `/v1/messages/count_tokens` the thinking gate.
  - Chat strips the `max_tokens` that hermes-agent, OpenCode and DeepSeek Harness inject, and uses the
    served window for OpenCode's reserve.
  - `mtplx_stats` carries Python's public ownership keys: owner, allowed flag, ignored lists,
    `request_*` and `effective_*` sampler values, reasoning mode, and the resolved effort.
  - Penalties, `logit_bias`, `min_p` and `repetition_penalty` are still not applied by the engine; they
    show up only in the ignored lists.
  - The rules are tested against Python's own unit tests and measured edge cases, not yet against
    Python-recorded chat answers, which need a model run.
- **Model store:** a partial download is `<name>.part`, not Python's `.incomplete`, and the root
  flag is `--model-dir` (Python's `--cache-dir` and `--model-search-dir` are not ported).
- **Streaming detokenizer:** rewritten for cost (see the results below). It still emits text only
  once it no longer ends in a replacement character, as before.
- **CLI:** see the table above for each command's gaps.

### Not in phase 6

- retrieval models;
- fan control (ported in phase 7, section 5g);
- the Swift app's Forge, benchmark, Hermes and client-integration surfaces.

Each answers a clear error or is absent, and is listed with the phase it belongs to.

## 5g. Phase 7 tools: thermal, S-Mode, forge and benchmarks

Written 2026-12-13 by the phase 7 tools session (rust-port-phase7-tools), on
`feat/rust-port-tools`. Each piece is checked against output recorded from the
Python code, as phase 6 did (section 5f).

Benchmarks (`mtplx bench`) and forge (`mtplx forge`) each run as a session of
their own, on `feat/rust-port-bench` and the forge session's branch.

### S-Mode

S-Mode is Python's opt-in lossy compute mode: S-Mode Standard (`smode_std`) and S-Mode
Extreme (`smode_extreme`) quantize attention and KV and change the drafting lane. It
is bound at load: `--s-mode[=extreme]`, else `MTPLX_COMPUTE_MODE`, else lossless
(`_resolve_server_compute_mode`). Its kernels are Metal lanes of their own, so they
belong with the phase 5 lanes. This piece ports S-Mode's surface, so that every client
sees what the Rust server serves:

- `mtplx_api::compute_mode`: `ComputeMode`, with Python's names and parsing
  (`_parse_s_mode_flag_value` and `parse_compute_mode`, `ValueError` texts included).
  It also holds the per-request check (`_reject_per_request_compute_mode_mutation`),
  `default_smode_runtime` and the profile digest (`_compute_server_profile_digest`).
  `SERVED` is lossless.
- The check runs on the chat, completions, Messages, `count_tokens` and Responses
  routes at Python's point in each:
  - chat and Messages: after `messages must not be empty`;
  - completions: after `prompt must not be empty`;
  - Responses: after the type checks and before the unsupported-field refusal.
  A value that does not parse answers Python's 400 `invalid_compute_mode`. Another mode
  answers the 400 `compute_mode_immutable`. The loaded mode passes, with Python's
  warning on stderr.
- `/health` reports:
  - `compute_mode` (lossless) and `profile_digest`;
  - `smode_runtime`: the drafting lane loaded (`off` in AR), exact attention, no KV
    quantization, and the n-gram table on `ssd` when the pack has one;
  - `smode_pipelines_built` (0).
  The settings carry `compute_mode`, `compute_mode_immutable` and `profile_digest`.
  The capabilities say `compute_mode_immutable: true` and `s_mode_toggle: false`: the
  Rust server has no S-Mode to switch to.
- The digest uses Python's recipe with Python's inputs for a Qwen4 load. The runtime
  has no backend id, so it binds `""`, with exact attention, KV `off` and `quality`.
  The Rust server therefore reports the digest Python reports for the same pack: the
  contract test checks it against the recorded `health` fixture.
- `mtplx-rs serve --s-mode[=MODE]` (alias `--shit-mode`) and `MTPLX_COMPUTE_MODE` are
  read as Python reads them. Any S-Mode is refused at startup, with a message that
  sends the user to the Python server. `--s-mode=off` is lossless.

Checks: `rust/tools/contract/smode/record.py` records the fixture without a model (41
parse, 69 request, 9 `smode_runtime` and 15 digest cases). `smode_contract.rs` replays
it. The server contract test sends the 14 refusals a lossless load records to each of
the five text routes (70 requests), and checks the order against the empty-input
refusals and the lossless receipts.

Not in this piece: S-Mode's kernels and policy (`mtplx/smode/`, the attention and KV
quantization, the Flash-Next pipelines). They are the S-Mode kernel-lanes session's
work, and the digest's S-Mode keys come with them.

### Thermal and fan control

Python's fan control is `mtplx/thermal.py` (5,081 lines). Under it is
ThermalForge, a root daemon that holds the fans, with its CLI, plus TG Pro as a
fallback. This piece ports what the two server routes, `/health` and the CLI's
`max` command need, as the new crate `mtplx-thermal`:

- `Config`: every environment variable Python reads, collected once. Every function
  takes the `Config` instead of reading the environment, so a test points the whole
  crate at a sandbox.
- `probe`: the subprocess runner (`_run_probe`) and the live-control guard
  (`MTPLX_THERMALFORGE_FORBID_LIVE`).
- `audit`: the JSONL fan audit log, the nested-audit flag and the hardware-op fence.
- `socket`: the daemon client.
  - The framed v1 protocol: a 4-byte big-endian length, then a compact JSON body.
  - The v0.1 newline protocol, and the fallback to it when a text answer comes back
    on the framed socket.
  - The root-owned socket inode check, version parsing and v0.2 daemon detection.
- `detect` and `status`: tool detection (cached as Python's `lru_cache` caches it),
  `thermal_status`, `fan_summary` and `soc_temperature_c`.
- `control`: `set_thermal_profile`, which tries the daemon socket, then
  `sudo -n thermalforge`, then `thermalforge`. Also the fan-row checks and the
  external fan lock.
- `verified`: `set_thermal_profile_verified` and `restore_thermal_profile_verified`.
  They never trust an exit status: they read the fans before and after a command.
- `rpm`: `set_fan_rpm`. When a write is accepted but never verified, it rolls back
  to Apple's curve.
- `marker`: the max marker (`~/.mtplx/max-active.json`) and
  `check_and_recover_stale_max`.

The server:

- `GET /v1/mtplx/thermal/status` (and `/mtplx/thermal/status`) answers what
  Python's route answers.
- `POST /v1/mtplx/thermal/fan_mode` checks the body as Python's model does.
  - `max` runs the verified Max, honouring `require_actual_ramp` and `timeout_s`.
  - `default` (or `auto`) runs the verified restore.
  - `smart` hands the fans to the smart fan controller (below). From a pinned mode
    it first restores Apple's curve, verified.
  - `max`, `default` and `overdrive` fence new smart leases, detach the controller,
    and refuse the switch when an in-flight smart write will not drain.
  - `overdrive` pins the fans like `max`, then starts an Overdrive governor in
    `max` (below).
  - The answer's `verified` is the verified result's `ok`.
- `/health` reports `fan_mode`, `fan_boost_active`, Python's `thermal` object
  (`_thermal_health_payload`, which includes the launcher's `MTPLX_MAX_*` receipt)
  and the governor's `overdrive` object.
- `AppState::set_fans` points the routes at another `Fans`. The server tests use it,
  so no test runs the Mac's real `thermalforge`.

`mtplx-rs max --on|--max|--off|--status [--json] [--dry-run]` is Python's `mtplx max`.
`--status` first restores fans that a dead max session left pinned, then reports. The
app has a Fans tab: the tool, each fan's speed, and the Max and Default buttons.

Checks: `rust/tools/contract/thermal/record.py` runs Python's functions against a stub
`thermalforge`, a stub `sudo` and a fake daemon socket. It records 33 scenarios, plus
the pure functions. `mtplx-thermal/tests/contract.rs` replays every scenario against
the port, in a sandbox like the recording's, and compares four things: each call's
result, the audit log, the daemon frames and the stub's calls. All 75 recorded calls
match, and the harness fails if a recorded function is left unported. The server
contract test reads the thermal routes from a forbid-live sandbox.

Not run yet: a live fan write on this Mac. The write path (`max`, then `default`)
waits for the user's go-ahead, and the mode is put back afterwards.

### Smart fans, the max lifecycle and Overdrive

Written 2026-12-14 by the smart-fans session, on `feat/rust-port-smartfans`. Each
piece is checked against recorded Python output, as above.

Smart fans (`mtplx_thermal::smart`, Python's `SmartFanController`, `thermal.py`
3167-4419):
- Leases come from `begin_request` and `end_request`.
- A worker thread steps the fans by SoC temperature:
  - laptop and desktop thresholds, with 5 °C of hysteresis;
  - intermediate RPM levels, then Max;
  - the sensorless delay;
  - heat-soak release, with its hold cap.
- Restores are verified and retried with backoff.
- A reconciler ends stale leases, fed by an activity probe.
- `detach()` fences in-flight hardware work through the detach epoch.
- `FanModes` holds the route's switches, the smart lease fence and the boost flag.
- The server keeps the HTTP parsing, the health receipt and the fan poll
  (`serve --enable-thermal-poll`, read each second into the snapshot and the
  metrics stream).
- It also keeps the arrival leases. A generation POST takes one on arrival (Open
  WebUI tasks and title or background jobs do not) and holds it until the response
  body is sent.

The max-fan lifecycle (`marker`, `lifecycle`, `sidecar`, `max_session`):
- the overdrive fan lease and the reload handoff in the max marker;
- `MaxLifecycle::install`, which writes a lease, starts the watchdog sidecar (the
  hidden `mtplx-rs thermal-sidecar`) and joins the process-wide exit list;
- `MaxSession`, with its background re-assert thread.

`serve` ends every lease on SIGINT, SIGTERM or SIGHUP.

Overdrive (`mtplx/overdrive.py`):
- `power_mode::PowerModeController` turns macOS High Power Mode on with
  `sudo -n pmset -c|-b powermode N`.
  - Before any change it writes a journal of the prior modes
    (`~/.mtplx/overdrive-power-backup.json`).
  - It restores them on step-down, on stop, or at the next start after a crash.
  - `MTPLX_THERMALFORGE_FORBID_LIVE` refuses its writes.
- `overdrive::OverdriveGovernor` is the closed-loop state machine. Its modes are
  `off`, `balanced` and `max`, from `MTPLX_OVERDRIVE_MODE`, or `max` for the
  `overdrive` fan mode.
  - It holds the fans at max (or on the balanced curve).
  - It turns High Power Mode on only after the tachometer proves cooling.
  - It releases in an emergency: a sensor timeout, or critical thermal pressure.
  - It also covers CLTM clamp reporting, stepped pacing, marker leases and reload
    handoffs, and the `/health` payload.
  - Every reader and the fan writer can be injected (`GovernorOptions`).
  - `active_pacing_delay_ms()` is the process-wide pacing delay.
- Its default readers are Python's, read-only and unprivileged:
  - `gpu`: the P-state ladder from the `pmgr` registry node, and the `IOReport`
    GPU clock and CLTM residency sampler;
  - `energy`: `IOReport` GPU and package power;
  - `telemetry`: `AppleSMC`, `IOHID` and (outside `off`) ThermalForge
    temperatures and fans;
  - `machine`: model, chassis class, battery, fan controller, and the IOKit power
    modes and power source;
  - `thermal_pressure`: the kernel's pressure level, from a process-wide
    sampler.
  Their system calls are all in the private `iokit` module, the crate's only
  `unsafe` code. Its SMC command set can only read keys, and its sysctl calls
  always pass a null new value.
- The route follows Python's branches:
  - `overdrive` starts a new governor in `max` and hands over from the old one. If
    the new one does not start, the route stops it, puts the fans back and says why
    ("Overdrive governor failed to activate: ...").
  - While a governor holds the fans (`_overdrive_owns_fans`), Max pins and unpins a
    balanced governor's fans.
  - `overdrive` over a max governor answers "already active".
  - Every other switch is refused, with smart leases fenced off.
  - `max` with no governor holding the fans turns Overdrive off.
- The server builds its governor when it starts serving, starts it, and stops it
  with `server_shutdown`. Every governor shares one `IOReport` power reader. The
  thermal-pressure sampler starts and stops with the server, and `/health` reports
  it. It is built at serve time, not with `AppState`, because
  building one recovers an orphaned `pmset` journal, and states built only for a
  test must not.

The installers (`sudoers`, `install`; Python's `thermal.py` 1573-1910 and
4688-5081), behind `mtplx-rs max` (or `mtplx-rs fan`):
- `--grant-sudo` writes `/etc/sudoers.d/mtplx-thermalforge`, a passwordless rule for
  exactly one ThermalForge binary.
  - The rule line is validated and escaped as Python does it. `visudo` checks it
    before any privilege is asked for.
  - A privileged script, byte for byte Python's, installs it atomically, through
    `sudo` or, when `sudo` cannot ask for a password, macOS's
    `security execute-with-privileges` dialog.
- `--revoke-sudo` removes the rule through `sudo`.
- `--install` copies the app-bundled helper when there is one. Otherwise it builds
  ThermalForge from source into `~/.mtplx/bin`, or installs it with Homebrew.
  - It then installs the rule and runs a live check.
  - `--no-daemon` skips the Homebrew daemon.
  - `git`, `swift`, `brew` and `sudo` share the terminal, so their progress and
    any password prompt appear as they run.
- `probe::run_streaming` is Python's `_run_streaming`.

Where the installers differ from Python:
- Python's captured (`streaming=False`) source build passes `cwd=` to `_run_probe`
  and raises `TypeError`. The port runs the build in the directory.
- Directory and temporary-file errors become failure results instead of
  exceptions.
- `~user` in `MTPLX_BUNDLED_THERMALFORGE` is not expanded; only `~` and `~/` are.
- The copy keeps mode and times but not flags or extended attributes.
- The bundled helper's check reads its execute bits rather than `os.access`.

Where the port differs from Python:
- The governor's own atexit and signal hooks are not registered; the server stops
  it explicitly.
- The passive `/health` governor does not recover the journal, keeping the promise
  of Python's docstring ("zero-side-effect"), which Python's code breaks.
- The Rust engine does not read the pacing delay yet. Pacing is off by default.
- `discover_gpu_pstates` reads the registry in-process only. Python's
  `/usr/sbin/ioreg` fallback is not ported, so a failed read gives the empty
  table.
- ThermalForge's JSON with `NaN`, `Infinity` or `1e400` temperatures: Python skips
  the readings, serde_json fails the whole read.
- `pmset` numbers are ASCII digits within `i64`; Python's `int()` takes Unicode
  digits and big numbers.

Checks:
- The smart, route, lifecycle and installer scenarios join the thermal recorder:
  445 calls are compared, none mismatched.
- The 45 `install-*` scenarios run Python's installers against stub `sudo`,
  `visudo`, `security`, `git`, `swift` and `brew`, with a `PATH` and a sudoers path
  inside the sandbox. A guard stops the recording if any program or working
  directory falls outside it.
- What cannot be recorded safely is unit-tested instead:
  - the password-database fallback for the user name;
  - `visudo` or `security` found only at its absolute path;
  - a `sudo` timeout.
- `rust/tools/contract/governor/record.py` drives Python's governor and
  `PowerModeController` over fake hardware, with every program spawn refused and
  `pmset` answered in-process. It records 33 scenarios.
- `governor_contract.rs` replays all 33 scenarios step by step, 274 steps in all, and
  checks:
  - each step's answer, fan commands, `pmset` commands, log lines and restore hooks;
  - the pacing delay;
  - the audit log.
- `overdrive_route.rs` ports Python's route tests over real governors and the stub
  CLI.
- `rust/tools/contract/overdrive/record.py` records the readers' pure parts and
  runs the OS-facing ones over fakes. `gpu_contract.rs` and `readers_contract.rs`
  compare them, with floats compared as Python `repr` strings.
  - The pure parts: P-state parsing and tiers, residency weighting, the CLTM
    clamp, SMC decoding, the dual temperatures, ThermalForge status, `pmset` and
    IOKit decoding, chassis class, and the pressure sampler.
  - The OS-facing parts run over fakes: the `IOReport` walk and energy loop, the
    `IOHID` choice and the live power reader.
  - `live.json` holds this Mac's read-only answers (sysctls, the P-state ladder,
    the fan count, the chassis). It is compared only on the same Mac.
- The server contract compares the `/health` `overdrive` keys with Python's.

## 5h. Phase 7: image input

Written 2026-12-14 by the vision session (rust-port-vision), branch `feat/rust-port-vision`, built on
integration ef32e2d9 and merged with integration 6c7a73e4 (12a) at 4253478a. Python's path, which the port follows: `mtplx/vision/` (decode, `smart_resize`,
`preprocess_images`, the Qwen3-VL tower and merger, the digest row cache), the Qwen4 encoder's
vision segments, `_vision_rows_for_image`, `build_mrope_positions` and `_vision_chunk_cos_sin`,
the QSA indexer's `_vision_position_cos_sin`, and the bank's `vision_bank_key_ids` /
`image_safe_restore_len`.

### Shape

| Where | What changed |
|---|---|
| `mtplx-vision` (new) | `decode` (size and pixel limits, EXIF transpose, RGB; JPEG through vendored libjpeg-turbo, PNG, GIF, WebP, BMP), `resample` (a port of Pillow 13.0.0's `Resample.c` bicubic, 8-bit two-pass fixed point), `preprocess` (`smart_resize`, normalisation, patch layout), `tower` (the Qwen3-VL tower and merger in BF16, the same MLX ops as Python's ops path), `cache` (rows by image digest, least recently used past 32,768 rows, never an image of the prompt being built), `mrope` (`build_mrope_positions`: the `[3, N]` table and its delta), `keys` (the bank's keyed view: digest surrogates, image spans, the restore clamp), `spec` (the pack's vision config) |
| `mtplx-pack` encoder | An image part emits `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` as Python's `_append_content_segments` does; `EncodedPrompt.images` lists each image's URL in `_qwen4_extract_images_ordered`'s order. Video and audio parts are still refused |
| `mtplx-qwen4` | `VisionPrompt` (the rows, the pad positions, the table and delta), set on the trunk `Cache` and the `MtpCache` at lane start. `Model::run` and `mtp_forward` overwrite pad rows of the embedding by pad rank; attention rotates each row at its 3-axis position (table rows inside the table, `index + delta` on every axis past it); the QSA indexer's queries and pooled keys rotate the same way. A cache with no vision state computes what it computed before |
| `mtplx-engine` | `Request.vision: Option<Arc<VisionInput>>`, last field (`None` for every text request). The engine thread loads the tower on the first image, runs it (or reads the row cache), builds the `VisionPrompt` and the prompt's keyed view, and starts the lane through `start_lane_banked` like text. Status gains `vision_resident_bytes` (skipped when `None`) |
| Session bank | An image prompt is looked up and kept in its keyed view (`vision_bank_key_ids`: each image's pads replaced by surrogates of its digest, grid and position scheme), as the lookup prompt and `EntryInfo.tokens`; format 3 and `Identity` unchanged. Before `insert`, `key_images` drops every checkpoint inside an image, and with it its `plans` and `inexact` entries (both read from the checkpoints kept). A debug assertion after `lookup` checks that `image_safe_restore_len` would move nothing. Image prefill is cut by the same `spans::plan` as text (the splice runs inside each chunk's forward), so `Plan::ran` describes what ran. The server picks and records sessions by the same keyed view (`mtplx_engine::bank_view`, the lane's own function), as Python's server does; whether the pack rotates image rows at three-axis positions, which salts the keys, is one rule (`config::rotates_image_rows`) that `Rope::with_mrope` and the server both read. A request whose view cannot be built leaves the bank out |
| `mtplx-server` | Image parts on the chat routes, so also on `/v1/responses` (`input_image`) and `/v1/messages` (`image` blocks), which translate to chat `image_url` parts and run through `chat::start`. Bytes come from a `data:` URL (lenient base64) or an http(s) URL (10 s connect and read timeouts, 50 MB cap); anything else is refused with Python's message. Pads expand per image with Python's two error messages; a pack without `model-vision.safetensors` answers 400 "model has no vision tower". `/v1/completions` takes no images. `/health` reports `vision: {enabled, formats}` as Python does (formats png, jpeg, webp whether or not the pack has a tower) |

### Results (2026-12-14)

**Offline, against fixtures recorded from the Python runtime** (`rust/tools/vision/make_fixtures.py`,
`crates/mtplx-vision/tests/fixtures`):

| Step | Cases | Result |
|---|---|---|
| Decode | 27 files: PNG (RGB, RGBA, palette, palette with tRNS, grey, grey with alpha, 16-bit RGB and grey), JPEG (baseline, progressive, grey, CMYK, EXIF orientations 2–8), an orientation-6 PNG, still and animated GIF, lossless and lossy WebP, BMP, and two refusals (bytes no decoder reads; a PNG past the dimension limit) | same RGB bytes, same refusals |
| Bicubic resample | 9 fixtures (up, down by 2×, fractional, wide, one axis only, a single row and column) | identical |
| `smart_resize` | 516 sizes, 5 bound cases | identical |
| Preprocessed patches | 6 images (tiny, an exact multiple, clipped mean, raw, packed, packed wide) | f32 bytes identical |
| M-RoPE table and delta | 11 prompts: text only, one image, two, an image first, an image last, a start offset of 100, a large grid, extra pads, a short block, pads with no image, a video pad | identical |
| Keyed view | digest, bank keys under both schemes, spans, clamp, safe restore length, runs, unkeyed prompts | identical |
| Encoder and pad expansion | 3 encoder cases, 5 expansion cases | identical ids |
| Bank keying (`an_image_entry_keeps_no_checkpoint_inside_an_image`) | a committed image entry: checkpoints before, inside, at the end of the image and at the turn's end | the entry holds the keyed tokens; the checkpoint inside the image is gone with its `plans` and `inexact` entries, every kept checkpoint keeps its plan |
| Prompts of the 7 image requests below | `image_reference.py --encode-only` (Python's `encode_qwen4_chat`, thinking off) against `mtplx-rs encode` | 7 of 7 identical ids; expanded lengths 331, 437, 104, 101, 102, 732, 34, as the Rust server reports |

Decoders: libjpeg-turbo 3.1.0 (`turbojpeg` 1.6.0 with `turbojpeg-sys` 1.2.0, built from vendored
source); Pillow 13.0.0 bundles libjpeg-turbo 3.2.0, and the bytes still match on every fixture. PNG
`png` 0.18.1, GIF `gif` 0.14.2, WebP `image-webp` 0.2.5 (Pillow: libwebp 1.6.0), BMP `image` 0.25.10.
Resize: the Pillow port above, which takes the vertical pass first when the height shrinks more than
twice as much as the width, as Pillow does.

**On MP-M5, Quality pack** (`rust/tools/vision`), one copy at a time under the lock, Rust copies with
`MTPLX_WIRED_LIMIT_BYTES=1 MTPLX_GPU_KEEPALIVE=0`. Swap stood near 29.5 of 30.7 GB in the morning
window; two parity runs stalled 10 and 6 min outside their timed load and cases, which the
comparisons do not depend on.

1. *Tower rows.* `tower_rows_ref.py` ran Python's `decode_image` → `preprocess_images` → tower on a
   recorded image set (`make_image_set.py`: a 640×480 drawing, 300 pads; an 800×500 bar chart,
   400 pads; three 70-pad images, one EXIF-rotated and one CMYK JPEG). `tests/real_tower.rs` ran the
   Rust tower on Python's patches: **0 of 1,863,680 BF16 elements differ** across the 5 images.
   The tower loads lazily in about 0.1 s and holds 893,142,496 bytes.
2. *Text parity, stock.env*, integration's binary and the branch's, each compared with the other and
   with Python's reference: long (3 cases), short (3), MTP3 (3), block 8 (3), the QSA lanes (3), the
   six-case GDN lanes and WY-NAX only (3). **Every case identical both ways** (24 cases). After the merge with 6c7a73e4 (binary at f20e3ad0), the short, MTP3 and block 8 arms against Python's reference: **3 of 3 identical each**.
3. *Decode timing*, shipped defaults, paired ABBA boots, 3 boots per arm with a warm-up and 3 × 256
   tokens each:

   | Mode | Integration mean (tok/s) | Vision mean (tok/s) | Runs |
   |---|---|---|---|
   | One-token | 66.28 | 67.86 | 60.6–69.9 |
   | MTP3 | 64.64 | 64.18 | 56.0–76.0 |

   Every MTP3 run of both binaries drafted 390 tokens and accepted 125. The load average stood near 7
   (other sessions' processes), and both differences sit inside the spread.
4. *Image answers*, stock.env, greedy, thinking off, 64 tokens: photo, chart, small, EXIF-rotated,
   CMYK, two images in one message, and a text-only control (`image_chat.py`). Rust one-token and
   MTP3: 7 of 7 answers identical, prompt tokens 331, 437, 104, 101, 102, 732 and 34.
   The follow-up window (2026-12-14 20:21, merged binary at 86fa7d1a) scored both arms against
   Python's one-token reference — `generate_ar`, 64 tokens, through the MTP-patched runtime, which
   Python's splice needs: **7 of 7 answers identical** in each, prompt and completion token counts
   equal (`window/out-1214-2008/cmp-images-ar-vs-ref-ar.txt`, `cmp-images-mtp3-vs-ref-ar.txt`). The
   earlier window had scored 1 of 7, and had to: its reference was Python's speculative MTP3 run,
   which differs from Python's own one-token answer even on the text control.
5. *Head-of-line*: one image request sent while 3 greedy text streams decode (`hol.py`), on a fresh
   server; the longest gap between text tokens from the image's send to its first token + 0.5 s.

   | Server | Phase | Image first token (s) | Longest text gap (s) | Gaps before: median, longest (s) |
   |---|---|---|---|---|
   | Rust (shipped defaults, one-token) | cold: tower load + forward + prefill | 0.52 | 0.32 | 0.023, 0.20 |
   | | warm: new image, forward + prefill | 0.43 | 0.44 | 0.025, 0.25 |
   | | cached: rows from the cache, prefill | 0.32 | 0.32 | 0.027, 0.24 |
   | Python (its image mode: MTP depth 3, serial scheduler, latency preset; SSD session cache off) | cold: first image | 0.37 | 0.22 | 0.029, 0.63 |
   | | warm: new image | 0.50 | 0.37 | 0.034, 0.25 |
   | | cached: rows from its cache | 0.25 | 0.26 | 0.031, 0.22 |

   The cold load costs the streams no more than a warm forward does, so the tower stays on the
   engine thread. Python's server answers an image only in MTP mode, so its rows are MTP3 and Rust's one-token: they compare the shape of the stall (0.22–0.37 s for Python, 0.32–0.44 s for Rust), not the decode speed.
6. *Session bank with images* (`bank_image.py`), stock.env, greedy, 32 tokens, a RAM-only bank
   (exact restores), the same 20:22 window: **5 of 5 steps as expected for both the one-token and
   the MTP3 server** (`window/out-1214-2008/cmp-bank-ar.txt`, `cmp-bank-mtp3.txt`). The repeated
   turns restore past their images — 103 of 104 tokens cached for the small one, 330 of 331 for
   the photo — the CMYK step, whose token ids equal the rgb one's, misses with
   `prefix_divergence_at_token` (the keyed view, not the ids, tells the images apart), first turns
   miss with `new_session`, and all five answers are byte-equal to the no-bank run. Before the
   server fix, image turns never reached the bank and the same check scored 3 of 5.

The Python servers ran with `MTPLX_WIRED_LIMIT_BYTES=45900000000` and `--ssd-session-cache off`:
Python's qwen4 check refuses a wired cap below the pack's resident floor (weight files
39,395,204,875 bytes + 6 GiB = 45,837,655,819). The Python reference scripts, which load the runtime
without a server, ran with the Rust copies' 1-byte cap.

### Not in this phase

- **Memory-priced admission.** Integration's admission does not price memory yet, and the bank sizes
  its budget at load, before the tower exists. The tower's and the row cache's bytes are in engine
  status (`vision_resident_bytes`) for whichever admission or grant prices memory first (12b's).
- **Decode on a cache hit.** The server decodes and preprocesses every image before the engine looks
  up its rows; Python skips decoding on a digest hit.
- Video and audio parts.

## 6. Operating rules for the port

- Parity runs load one extra copy of a model on MP-M5 at a time, only with the user's
  yes after checking free memory; never on MP-M2 (one engine only), and the production
  engines are never stopped, restarted or reconfigured.
- Builds use `CARGO_TARGET_DIR=rust/target` (the global `~/.cargo-target` mixes crates
  of the same name), and `df -h` is checked before heavy builds.
- No AI attribution in branches, commits or PRs; Conventional Commits.

## 7. Profiling and performance work

Every phase measures, not only the last. Profiling here is never CPU sampling alone. The
forward pass runs on the GPU, and the first-token gap the study traced (section 9.3 of
`docs/plans/2026-12-11-rust-port-optimization.md`) was SSD page-ins of the n-gram table.
A CPU sampler shows that only as time inside `Ple::forward`. So a profile is at least a
CPU sample plus a Metal System Trace, with the page-in count of any step that reads the
memory-mapped table or weights.

### Tools on these Macs (macOS on Apple silicon)

| Need | Tool | On MP-M5 |
|---|---|---|
| CPU time by function, flamegraphs | `samply record` on the release binary. The release profile keeps symbols (`strip = "none"`); `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only` adds line numbers | installed |
| GPU time: command buffers, kernel durations, gaps | Instruments' Metal System Trace: `xcrun xctrace record --template 'Metal System Trace' --launch -- <binary> ...`, or `cargo instruments` | installed |
| Page faults, file I/O, peak memory | Page-ins per request, from `vm_stat` read around each request (the study's `first_touch_probe.py`). For a whole process: `/usr/bin/time -l` (page-ins, peak RSS) and xctrace's System Trace (virtual-memory faults) and File Activity templates | installed |
| Micro-benchmarks of CPU-side functions | Criterion benches in each crate's `benches/` (dev-dependencies), with no model load and synthetic inputs, except `ple_cold_gather`, which reads fresh clones of the real pack's n-gram table: `cargo bench -p mtplx-qwen4 --bench ple`, `-p mtplx-pack --bench encoder`, `-p mtplx-engine --bench sampling` and `--bench scheduler` | added |
| Whole-binary before/after timing | `hyperfine` over `mtplx-rs` subcommands | installed (2.0.0) |
| Heap allocations, peak heap | `dhat-rs` behind a `dhat-heap` cargo feature of `mtplx-cli`, off by default. The profile is written when the binary exits after SIGINT (Ctrl-C), not after SIGTERM | added |
| Stalls in the server's async lanes | `tracing` spans on the engine thread (`engine.load`, `engine.prefill`, `engine.decode`) and HTTP handlers (`http.prepare`, `http.collect`, `http.stream`), logged to stderr with their busy and idle times when `MTPLX_TRACE` holds a filter such as `debug`; `tokio-console` only if the spans show a stall | added |
| End-to-end decode and prefill against Python, and one request's slice of a profile | The study's harness, `scripts/bench/qwen4_port/`, brought from 73964ea8: `bench_port_fixes.py`, `first_touch_probe.py`, and `samply_window.py`, which totals a samply profile over one request's time window | in this branch |

The exact commands for each tool are in `scripts/profile/README.md`.

perf, Hotspot, Cachegrind, Callgrind, heaptrack, bytehound and Valgrind run only on Linux,
so they are not used. cargo-flamegraph needs dtrace and sudo on macOS; samply covers the
same profiles without them.

### The protocol for a change on a hot path

1. **Baseline:** on the current head, measure the numbers the change aims at, with the
   same pack and prompts. Every phase profiles twice, on a cold and on a warm page cache,
   because the n-gram table makes them differ by seconds. A cold run uses prompt text the
   process has not seen, as the study's first-touch probe does, so the table rows it
   needs are not yet paged in. One 49 GB model load is enough to push the table out of
   the cache.
2. **Profile after:** the same measurement, plus a samply profile, plus a Metal System
   Trace for GPU work. Trace files stay in scratch space, not the repository; their
   numbers go in the results section.
3. **Keep or revert:** the change stays only when its gain is beyond run-to-run noise
   (medians of at least five runs, interleaved with the baseline binary) and the
   exact-token checks pass: `mtplx-rs parity` against the stock-arm reference, and
   `mtplx-rs concurrency` for engine changes.
4. **Record:** the phase's results section gets one row per metric: baseline, after,
   number of runs, load average, pack and Mac.

Profiling runs are model loads and follow section 6: one copy at a time on MP-M5,
gated on free memory, and nothing on MP-M2 without the user's yes to pause production.

### The study and its harness

- **The study is finished; its outputs are fixed deliverables.** rust-port-optimize's task
  is done and pushed:
  - the report, `docs/plans/2026-12-11-rust-port-optimization.md`;
  - its ranked list (section 5) and per-Mac configurations (section 6);
  - the harness.

  It does no further runs. Later end-to-end numbers are taken by whoever needs them,
  which in practice is the port. The port also owns all profiling inside its code and
  phase 8.
- **The harness is in this branch.** `scripts/bench/qwen4_port/` came over from 73964ea8
  unchanged, then gained the Python-server arm below. Run it from the repository root with
  the runtime venv's Python; its Python arms import that checkout's `mtplx`. A typical call:

  ```bash
  python scripts/bench/qwen4_port/bench_port_fixes.py --pack ~/.mtplx/models/<pack> \
      --bin head=<bin> --bin "head_mtp3=<bin>::--mtp-depth 3" \
      --bin "head_block8=<bin>::--block-width 8" \
      --python python_stock=rust/tools/parity/stock.env --python python_default=<empty file> \
      --rounds 3 --quiet-load 18 --out <results.json>
  ```

  - **Variants:** a `--bin` is `label=binary[::args]`. After `::`, `KEY=VALUE` tokens
    become environment variables and the rest are `serve` arguments.
  - **First-token numbers:** add `--long-prompt-tokens <list> --warm-repeat
    --short-tokens 16 --long-tokens 16`.
  - **Gate:** it waits while any process matching `mtplx-rs <subcommand>`,
    `rust/tools/parity/`, `reference.py` or `qwen4_port/bench_` runs, the port's own
    included, and `python -m mtplx` servers other than launchd's production one and its
    child processes. It also needs 40% of memory free (`--mem-min`), the GPU at most 10%
    busy (`--quiet-gpu`) and the load average under `--quiet-load`, all held for
    `--quiet-hold-s` seconds (default 120) before the run starts, then for 15 s under
    `--run-load` (default 6) before each variant. Watch the driver by its PID.
  - **Port:** each variant is served on port 8095.
- **Server-to-server numbers past 2K tokens use the Python-server arm.** The `--python`
  arms run `generate_ar` in-process, not the Python server. That is fine for decode and
  for prompts up to 2K, but at 22.5K `generate_ar` took 26 s where the server took 3.9 s.
  `--python-server label=<env file>[::args]` starts `python -m mtplx.server.openai` on
  `--port` with the same pack and measures it with the same HTTP client. It runs with
  `--no-auth` and `--ssd-session-cache off`, and the rest after `::` are server arguments
  (`--generation-mode ar`). Every server request, the Rust variants' included, opens with
  its own first line, so a session cache does not serve one prompt from another and the
  `-warm` rows are page-cache warm, not prefix warm. `--warm-hit` adds a `-warm-hit` row
  that reuses its cold twin's first line, so a session cache can restore it. Each row
  records the server's cache report (`mtplx_stats` and
  `usage.prompt_tokens_details.cached_tokens`), and the summary counts the hits per prompt.
  The harness refuses ports 8000 and 8003, where production runs.
- **Model loads:** a session that loads a model on MP-M5 tells the others first and
  messages "done" once its copy is gone. On MP-M2, every production pause needs the
  user's own yes, each time.

### Baseline at ea7e34f0 (MP-M5, 2026-12-12)

The port's head before the prefill prefetch (c8a38ea7), measured with the harness above on
MP-M5 (macOS 27.2.1) and the Quality pack, `Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality`.
Production's Python engine stayed up, idle, on port 8003. The load average at each
variant's start had a median of 5.1 (range 3.9 to 9.5), and 66 to 68% of memory was free.

- **Runs:**
  - Rust: `head` (AR), `head_mtp3` (`--mtp-depth 3`) and `head_block8`
    (`--block-width 8`), 3 rounds each.
  - Python server: its default, which serves in `block-drafter` mode, and
    `--generation-mode ar`, 2 rounds each, interleaved with 2 more rounds of Rust `head`.
    Those match the Rust stage's within 5%.
  - Flags: `--long-prompt-tokens 2048,8192,22528 --warm-repeat --warm-hit --short-tokens
    256 --long-tokens 16 --quiet-load 18 --run-load 18 --quiet-hold-s 45`. The long
    prompts are 2,105, 8,249 and 22,586 tokens; the short one is 61.
  - Gate: the default 120 s hold never passed. With production idle, the GPU spiked to
    19–51% for about a second every 45–75 s, and the longest quiet stretch was 66 s, so
    the hold was 45 s. The load ceilings were 18 because other sessions' CPU work kept
    the load average between 12 and 30 at times.
  - Dropped: round 0 of `head_block8` overlapped another session's release build
    (11:38:15 to before 11:39:32), so a fourth round run afterwards replaces it.
  - Every Rust variant gave the same tokens for every prompt.
- **Time to first token, seconds (medians):** "first request" is the first prompt of
  that length in a fresh server process, after one 32-token warm-up on the short prompt.
  "Repeat" is the same text again with a new first line: its n-gram rows are paged in,
  but no session cache can serve it. "Shared prefix" is the same text with its cold
  twin's first line, so a session cache could restore it. Neither server did here: Rust
  at ea7e34f0 has no session bank and sends no cache report, and the Python server, run
  with `--ssd-session-cache off`, reported no hit (`session_cache_hit` false,
  `cached_tokens` 0).

  | Prompt | Rust AR | Rust MTP depth 3 | Rust block width 8 | Python server (default) | Python server, AR |
  |---|---:|---:|---:|---:|---:|
  | 2K, first request | 4.47 | 4.38 | 4.33 | 0.78 | 0.72 |
  | 2K, repeat | 0.69 | 0.70 | 0.68 | 0.44 | 0.45 |
  | 2K, repeat, shared prefix | 0.69 | 0.68 | 0.68 | 0.44 | 0.43 |
  | 8K, first request | 8.30 | 8.60 | 8.32 | 1.79 | 2.04 |
  | 8K, repeat | 2.59 | 2.64 | 2.55 | 1.48 | 1.50 |
  | 8K, repeat, shared prefix | 2.64 | 2.67 | 2.57 | 1.58 | 1.62 |
  | 22.5K, first request | 22.73 | 22.83 | 23.10 | 4.27 | 4.37 |
  | 22.5K, repeat | 8.01 | 8.88 | 8.24 | 4.24 | 4.30 |
  | 22.5K, repeat, shared prefix | 8.50 | 9.32 | 8.60 | 4.32 | 4.28 |

- **Decode** (short prompt, 256 tokens out, medians):

  | | Rust AR | Rust MTP depth 3 | Rust block width 8 | Python server (default) | Python server, AR |
  |---|---:|---:|---:|---:|---:|
  | ms per token | 20.0 | 21.4 | 22.3 | 9.1 | 14.0 |
  | Tokens per second | 49.9 | 46.8 | 44.9 | 109.7 | 71.6 |
  | Acceptance | – | 0.43 | 0.32 | – | – |
  | Time to first token, s | 0.126 | 0.112 | 0.111 | 0.127 | 0.142 |

  At ea7e34f0, Rust's MTP depth 3 and block width 8 decode slower than its AR.
- **The first-request rows are page-cold for the n-gram table.** `mincore` showed 0 of
  the table's 781,268 pages resident at 12:05:52, just after the rerun's server started
  and 3.5 minutes after the previous stage's last request. The rerun's prompts brought
  40% of the table in. That stayed resident after its server exited, until the next
  session's model work began, when it fell to 0.1% (between 12:08:41 and 12:09:01). So
  a model load evicts the table, and every fresh process pays its page-ins again.
  - At ea7e34f0 the first-request cost is mostly those page-ins. The first-touch probe
    shows it on a fresh `cp -c` clone of the table, with 1,579-token prompts after one
    32-token warm-up. Text B is new text of the same length, yet it still pays 2.1 s and
    82K page-ins more than its repeat: the cost follows the content, not the shape.

    | Request | Time to first token | Page-ins (16 KiB) |
    |---|---:|---:|
    | A, first | 4.50 s | 157,192 |
    | A, repeat | 0.51 s | 7,141 |
    | B, first | 2.63 s | 87,523 |
    | B, repeat | 0.51 s | 5,318 |

  - The prefill prefetch, c8a38ea7, removes most of it. In the lead's runs on fresh
    table clones (5 rounds, first request / repeat):

    | Length | Before c8a38ea7 | With c8a38ea7 |
    |---|---|---|
    | 1.5K | 2.65–3.49 / 0.50–0.52 s | 0.76–0.80 / 0.50 s |
    | 8K | 9.05–11.97 / 2.60–2.77 s | 2.94–3.36 / 2.72–3.22 s |
    | 22.5K | 20.9–32.7 / 9.9–15.5 s | 9.2–13.9 / 9.1–12.3 s |

  - What remains is a per-process first-request cost of about 1.7 s. A fresh process's
    first 2,500-token request took 3.0–3.1 s, against about 1.3 s of warm prefill plus
    prefetched rows. Metal pipeline creation and kernel JIT are the likely cause; a
    Metal System Trace of a first request against its repeat would confirm it. Phase 5
    adds a load-time warm-up for it. How much of it the harness's 32-token warm-up
    already pays is not measured.
- **Rust against the Python server:** compare the repeat rows. The Python server's
  first-request rows are table-warm: `--ngram-prewarm` defaults to `auto`, which reads
  the table during the model load, so its first and repeat rows match. On repeats, Rust's
  prefill is 1.6× slower at 2K (0.69 against 0.44 s), 1.7× at 8K (2.59 against 1.48 s)
  and 1.9× at 22.5K (8.01 against 4.24 s). That gap is phase 5's QSA lanes (item 7).
- **Raw results** are in `scripts/bench/qwen4_port/results/`, as
  `MP-M5-baseline-ea7e34f0-rust.json`, `-rust-block8-rerun.json`, `-python-server.json`
  and `-first-touch-probe.json`. Round 0 of `head_block8` in `-rust.json` is the dropped
  unit; `-rust-block8-rerun.json` replaces it.

### First-use trace at c8be05aa (MP-M5, 2026-12-12)

One model load of c8be05aa, with the prefill prefetch (c8a38ea7) and the decode prefetch,
on the Quality pack and a fresh `cp -c` clone of the table. The server ran under samply,
with a Metal System Trace attached once it was healthy. With no warm-up, it got a
2,543-token text A, A again, new text B of the same length, and B again, 3 s apart. The
values cover each request's time to first token.

| | A, first | A, repeat | B, first | B, repeat |
|---|---:|---:|---:|---:|
| Time to first token, s | 2.98 | 1.06 | 1.26 | 1.10 |
| GPU busy, s | 0.87 | 0.83 | 0.83 | 0.82 |
| Driver "Wire Memory", s | 1.73 | 0.52 | 0.55 | 0.56 |
| New Metal buffers | 715 (3.2 GiB) | 3 | 0 | 0 |
| Page-ins (16 KiB) | 94,845 | 10,477 | 39,588 | 10,452 |
| System CPU, s | 2.77 | 0.93 | 1.19 | 0.99 |
| MTLCompilerService CPU, s | 0.0 | 0.0 | 0.0 | 0.0 |

- **The first request's extra 1.9 s is not shader compilation.** MTLCompilerService used
  no CPU, so the GPU binaries came from Metal's cache, and pipeline creation took
  18 ms in samply. Most of it is the driver wiring the weights for the first time: 1.2 s
  more than a repeat. That includes faulting in weight pages the page cache did not hold:
  A's first request had 55K more page-ins than B's. The rest is cold n-gram rows (0.25 s of
  gather and prefetch CPU for the new text B, 0.51 s for A's first) and the 715 new buffers
  that fill MLX's cache. GPU compute is the same on every request. So phase 5's load
  warm-up is one real prefill at load: it wires and pages in the weights and fills the
  buffer cache.
- **Every request wires the weights again.** Wired system memory rose from about 1 to
  39 GiB inside each request and fell back to about 1 GiB in the 3 s between requests, so
  each repeat paid 0.52–0.56 s of wiring. At most 0.23 s of that was on the critical path,
  since the GPU was busy for 0.83 s of the repeat's 1.06 s. `mtplx/server/openai.py`
  documents the cause: macOS drops an idle process's Metal residency about 2.5 s after its
  last command buffer. Python's server sets MLX's wired limit and holds the residency with
  a 1 s keepalive; the Rust server does both since `42a8b40a` (phase 5 item 5).
- **Raw results** are in `scripts/bench/qwen4_port/results/MP-M5-first-use-c8be05aa.json`;
  the trace and the samply profile stay in scratch space.

### Cold n-gram gather at c8be05aa (MP-M5, 2026-12-12)

`cargo bench -p mtplx-qwen4 --bench ple -- ple_cold_gather` gathers rows from a fresh
`cp -c` clone of the real table each iteration. The row ids are the real pack's hashing of
real token ids. It compares a plain gather with one that follows the decode prefetch's
`madvise(MADV_WILLNEED)` hint. Criterion medians, 20 samples:

| Rows | Plain | After the hint |
|---|---:|---:|
| 16 (one decode step) | 3.68 ms | 0.37 ms |
| 64 (an MTP depth-3 verify) | 16.3 ms | 1.46 ms |

The hint lets the kernel read a step's page runs side by side, where the gather alone
faults them in one at a time: about 10× less time per cold step.

### Replay engine measurement (item 13, MP-M5, 2026-12-12 and 2026-12-13)

Python with its replay engine on and off, against the port, on the same workloads.
`scripts/bench/replay/replay_window.py` drives the runs and `trace_split.py` splits the
traces.

**Setup.**

- **Python:** production's runtime venv and overlay (`~/.mtplx/overlay-hol/pkg`) with
  production's server flags (`--profile turbo`, `--verify-strategy batched` and the rest:
  `PY_SERVER_ARGS`), on the Quality pack, on port 8013 with a scratch `HOME`.
  - MTP: `--speculation mtp --depth 3`. Block: `--speculation block-drafter` with
    `MTPLX_BLOCK_DRAFT_WIDTH=8`.
  - The two arms differ only in `MTPLX_NATIVE_ENGINE` (unset is on, `0` is off). Both
    report MLX's decode buffer rule lifted (`buffer_rule.lifted_now`), so the switch does
    not move it.
- **Rust:**
  - `ec5d7a3b` (the port's head when the study began) for one-token decoding;
  - row-stable `cc06420d` (unmerged, with item 6) for MTP3 (`--mtp-depth 3`) and block-8
    (`--block-width 8`).
  - All run with `--no-session-bank`.
  - MTP3 and block-8 stop at 8K. At 22.5K their free memory fell under the guard's 25%
    beside production: guard-limited, not measured.
- **Caps, from each arm's `/health`:** a memory limit of 48 GiB (51,539,607,552 bytes) and a
  wired limit of 48 GiB in every arm, with `MTPLX_GPU_KEEPALIVE=0`.
  - Python reports its wired limit clamped to its memory limit. It refuses a wired limit
    below its resident floor, the pack's weights plus 6 GiB, so its arms leave
    `MTPLX_WIRED_LIMIT_BYTES` unset.
  - The cap is 48 GiB because 44 GiB shed Python's own 22.5K block-drafter prefill.
  - An earlier round 0 ran with `MTPLX_WIRED_LIMIT_BYTES=0`, which both engines parse as
    unset: Python wired 48 GiB and Rust 82.5 GB. It is kept apart ("default wired") and not
    pooled.
- **Requests:** greedy, 256 tokens.
  - A 68-token prompt in each mode, then prompts of 1.5K, 8K and 22.5K tokens (1,599, 8,255
    and 22,592): one cold send, a warm repeat per mode, and a steady repeat per speculative
    mode.
  - Each request opens with its own line, so no prefix cache serves it.
  - Units run in ABBA order, one copy at a time beside production, gated on production
    being idle for 10 minutes.
  - A sampler logged cargo build, test, bench, clippy, run and nextest commands once a
    second. No kept request overlapped one; the one unit that did was set aside and run
    again.
  - Its check for bare compilers (rustc, clang, ld, cmake, ninja) had a regex error and saw
    none until the replicate. So builds outside cargo are not ruled out before it.
- **Rounds and load.** The phase's rule is a one-minute load average of at most 8 while
  timing; every request records its own (`load1`).
  - Round 0 for every arm, and round 1 for Rust: 2026-12-12, 21:49–22:28. Python's round 0
    ran at load 5.2–7.1; Rust's rounds at 3.6–8.6.
  - Round 1 for Python: 2026-12-13, 01:29–01:41, beside another program's reindex at about
    4.4 cores, at load 16.6–21.1. It is not used; its rows stay in the results file under
    their own `set`.
  - **The replicate** took its place: Python's four units again, 2026-12-13, 05:37–05:47, at
    load 3.5–7.97.
    - Each pair ran engine-off first; round 0 ran engine-on first. Within a unit the
      requests and their order are round 0's.
    - A first attempt at 04:24 was voided by the load gate at 13.1 (the reindex again) and
      is not used.
    - Python's numbers below are the mean of round 0 and the replicate.
  - Rust's one request over 8 (block-8, 1.5K steady, round 0, at 8.63) is dropped; its
    round 1 value stands.
  - The harness now waits for load at most 8 before a unit and voids a unit with a request
    above it (`--max-load`).
- **`py_on_mtp`'s round 1 was voided twice,** both times at its 22.5K one-token repeat (the
  13th of 14 requests).
  - First by macOS's compressor line (33.2 GiB compressed), then by the engine's own
    48 GiB cap (46.5 GiB held, with a 2.1 GiB chunk to come).
  - The engine-off copy ran the same sequence to the end. That suggests the recorded
    programs, their constants and pools take memory beside MLX's cache.
  - The second attempt's first twelve requests are kept in the results file, labelled; it
    ran at 02:04, with no load recorded.
- **Raw results:**
  - `scripts/bench/replay/results/MP-M5-replay-item13.json` has every request; `set` names
    its group. The replicate's voided first attempt is only in its log.
  - `-traces.json` has the trace splits.
  - The traces themselves stay in scratch space.

**What Python's replay buys, MTP3.** ms per token, the mean of two rounds. Round 0 ran each
pair engine-on first and the replicate engine-off first; the last two columns are each
round's own difference. "First" is the first MTP3 request at that length, which records and
checks its programs: the warm repeat, since the one-token send goes first. "Later" is the
steady repeat after it.

| MTP3 | On | Off | On − off | On first | Off first |
|---|---:|---:|---:|---:|---:|
| Short prompt (a first request) | 9.00 | 8.47 | +0.54 | +0.69 | +0.38 |
| 1.5K, first | 8.18 | 7.50 | +0.68 | +0.76 | +0.60 |
| 1.5K, later | 6.15 | 7.36 | −1.21 (16%) | −1.17 | −1.25 |
| 8K, first | 8.69 | 7.65 | +1.04 | +1.05 | +1.03 |
| 8K, later | 6.62 | 7.31 | −0.69 (9%) | −0.63 | −0.75 |
| 22.5K, first | 8.44 | 8.00 | +0.44 | +0.63 | +0.26 |
| 22.5K, later | 6.84 | 7.63 | −0.79 (10%) | −0.70 | −0.87 |

The engine replays 78–85% of a first request's rounds and 99–100% of a later one's.

**Block-8,** ms per token, the mean of the two rounds:

| Block-8 | On | Off | Saved | Saved, on first | Saved, off first |
|---|---:|---:|---:|---:|---:|
| Short prompt | 8.41 | 8.98 | 0.57 (6%) | 0.73 | 0.40 |
| 1.5K cold / warm / steady | 5.17 / 5.40 / 5.16 | 5.22 / 5.92 / 5.56 | 0.05 / 0.52 / 0.40 | 0.10 / 0.46 / 0.40 | 0.00 / 0.58 / 0.41 |
| 8K cold / warm / steady | 7.11 / 6.22 / 5.84 | 7.02 / 6.66 / 6.33 | −0.09 / 0.44 / 0.49 | 0.02 / 0.44 / 0.55 | −0.21 / 0.43 / 0.43 |
| 22.5K cold / warm / steady | 6.87 / 6.45 / 6.52 | 7.03 / 6.92 / 6.92 | 0.16 / 0.47 / 0.40 | 0.08 / 0.35 / 0.17 | 0.24 / 0.59 / 0.63 |

A cold request already replays 92–96% of its rounds, and a later one 100%.

**One-token decoding,** ms per token, the mean of the two rounds. It has no replay site.

| One-token | On | Off | On − off | On first | Off first |
|---|---:|---:|---:|---:|---:|
| Short prompt | 14.20 | 13.50 | +0.70 | +1.13 | +0.27 |
| 1.5K cold / warm | 14.09 / 14.30 | 13.89 / 13.80 | +0.21 / +0.49 | +0.40 / +1.04 | +0.02 / −0.05 |
| 8K cold / warm | 14.80 / 15.02 | 14.71 / 14.86 | +0.10 / +0.16 | +0.15 / +0.45 | +0.05 / −0.13 |
| 22.5K cold / warm | 15.74 / 15.96 | 15.48 / 15.82 | +0.26 / +0.14 | +0.38 / +0.47 | +0.15 / −0.19 |

**Findings on Python** (two rounds in opposite orders, at load 5.2–7.1 and 3.5–7.97):
- **Once a length's programs are recorded,** the replay saves 0.69–1.21 ms per token in MTP3
  (9–16%); each round alone gives 0.63–1.25.
- **In block-8** it saves 0.40–0.52 ms (6–9%) on warm and later requests at every length,
  and 0.57 ms on the short prompt. A cold request moves by 0.16 ms or less. Round 0's low
  22.5K savings (0.35 and 0.17) were not repeated (0.59 and 0.63).
- **The first MTP3 request at each length is slower with the engine on,** by 0.44–1.04 ms
  per token: 0.63–1.05 with the engine-on unit first, 0.26–1.03 with it second.
- **One-token decoding.** With the engine-on unit first, every request was slower with the
  engine on, by 0.15–1.13 ms per token (mean 0.57). With the engine-off unit first, the
  difference was −0.19 to +0.27 (mean 0.02).
  - Averaged over the two orders, the engine-on arm is 0.10–0.70 ms slower (mean 0.29). If
    order and the engine add, running first cost 0.05–0.55 ms (mean 0.28) in this pair.
    Two rounds cannot separate that from load: round 0 ran at 5.2–7.1, the replicate at
    3.5–5.4.
  - The engine installs its encoder and commit hooks the first time a site asks for it
    (`Engine::init`, `executor.mm:478`), and they stay for the life of the process.
  - `scripts/bench/replay/hook_cost.py` times a one-op `mx.eval`: 148.6 and 150.8 µs with
    the hooks, against 141.7 and 147.9 µs without. That is four processes, each the median
    of seven blocks of 2,000. The hooks cost about 5 µs per command buffer.
  - At the trace's 16.6 command buffers per one-token step, that is about 0.1 ms per token,
    a third of the mean difference.
- **Output text.** One-token and block-8 text was the same with the engine on and off in
  every pair of both rounds. MTP3 text differed in 4 of 7 requests in each round, but it is
  not repeatable with either setting: between round 0, the default-wired round and the
  replicate, 1–4 of the 7 MTP3 requests changed text with the same setting. The port's
  text was the same in both of its rounds in all three modes.
- **First token:** prefill is not replayed. Cold first-token times differ between the arms
  by up to 0.6 s, with no consistent direction.

**Rust against Python,** ms per token. Python is the mean of its two rounds. Rust is the
median of its two rounds, which differ by under 2%, apart from 22.5K one-token (18.1–19.7);
block-8 at 1.5K is round 1 alone.

| | Python off | Python on | Rust | Rust against off | Acceptance, Python / Rust |
|---|---:|---:|---:|---:|---|
| MTP3, 1.5K steady | 7.36 | 6.15 | 10.80 | +47% | 0.56 / 0.58 |
| MTP3, 8K steady | 7.31 | 6.62 | 11.59 | +59% | 0.61 / 0.62 |
| Block-8, 1.5K steady | 5.56 | 5.16 | 7.65 | +38% | 0.50 / 0.58 |
| Block-8, 8K steady | 6.33 | 5.84 | 10.89 | +72% | 0.44 / 0.43 |
| One-token, short | 13.50 | 14.20 | 16.31 | +21% | |
| One-token, 8K warm | 14.86 | 15.02 | 17.33 | +17% | |
| One-token, 22.5K warm | 15.82 | 15.96 | 18.92 | +20% | |

- **This gap is what is left after item 6.** `cc06420d` already has item 6's single-launch
  verify, which cut 18% (MTP3) and 27% (block-8) per token from `ed98b00b` on the short
  cases.
- **Row-stable's own bench** (`bench_port_fixes.py`, a 1,548-token prompt, round 1 of 5)
  gives MTP3 10.90 and block-8 7.37 ms per token, beside this harness's 10.80 and 7.65 at
  1.5K steady.

**Where a round's time goes.**

How the traces were taken:
- Each unit ran once more under a Metal System Trace (`xctrace --attach` after the
  warm-up, 8 s before the first request), with samply at 2 kHz on the Rust server.
- The requests: the short prompt and the 8K prompt, cold, warm and steady, at 128 tokens.
- Traced runs are slower: Rust's by 2–4 ms per token at 8K (samply and the trace),
  Python's by up to 1 ms. So the table takes each round's time from the untraced runs.
- Load: the 8K requests the table uses ran at 4.8–7.9 in six traces, and at 5.2–5.5 in
  Rust's MTP3 trace.
  - That trace was taken twice. The first, at 01:43, ran at 18.9–20.1 beside the reindex and
    is not used. The second, at 05:49 with the replicate, is the one used.
  - The first one's GPU busy (26.2–26.3 ms a round) was within 3% of the second's
    (25.4–25.6), with the same command buffers. Its host split and gaps were longer.

How the table is computed:
- A round's time is the untraced ms per token, times the tokens per round. Tokens per round
  comes from the server's verify-round count; both arms write the same text.
- GPU busy is the union of the server's command buffers in the trace.
- GPU idle is the round's time less GPU busy.
- Python's columns use round 0's untraced times. Averaging in the replicate moves its
  rounds by 0.41 ms or less.

Per verify round at 8K steady (one-token: per token at 8K warm), in ms:

| | Python off | Python on | Rust |
|---|---:|---:|---:|
| MTP3 round | 20.3 | 18.5 | 32.8 |
| GPU busy | 15.9 | 15.7 | 25.4 |
| GPU idle | 4.4 (22%) | 2.8 (15%) | 7.4 (23%) |
| Command buffers a round | 20.5 | 37.6 | 230 |
| Block-8 round | 25.6 | 23.4 | 43.4 |
| GPU busy | 22.3 | 22.0 | 34.3 |
| GPU idle | 3.2 (13%) | 1.3 (6%) | 9.1 (21%) |
| Command buffers a round | 29.8 | 43.9 | 249 |
| One-token step | 15.0 | 15.4 | 17.3 |
| GPU busy | 10.5 | 10.3 | 13.8 |
| GPU idle | 4.5 (30%) | 5.1 (33%) | 3.5 (20%) |
| Command buffers a step | 16.6 | 16.6 | 176 |

- **On the short prompt** the same split gives:
  - Rust's GPU idle: 3.5 ms (21%) of a one-token step and 8.6 ms (27%) of an MTP3 round.
    Its block-8 short request was traced above load 8.
  - Python's with the engine off: 4.3 ms (22%) of an MTP3 round, 4.6 ms (18%) of a block-8
    round and 3.9 ms (28%) of a one-token step.
- **Rust's engine thread per block-8 round at 8K** (samply, in a traced round of 46.8 ms, at
  load 7.9):
  - MLX's encode and commit inside `async_eval`: 22.5 ms;
  - graph build and host logic: 6.3 ms;
  - the rest of the blocking `eval`: 2.1 ms;
  - the trace's own instrumentation (`__kdebug_trace64`): 7.7 ms;
  - waiting on the GPU (`mlx::core::Event::wait`, inside `eval` or `async_eval`): 8.2 ms.
- **The same split for one-token** (load 4.8) is 12.5, 2.1, 0, 4.2 and 1.8 ms of 20.5. MTP3's
  (load 5.2) is 16.7, 5.0, 1.5, 6.6 and 5.3 ms of 35.0.

**The answer to item 13's question.**

1. **The port's gap to Python is GPU work, not host overhead.** At 8K, Rust's GPU is busy
   longer than Python's (engine off) by:
   - 12.0 ms per block-8 round: 67% of the 17.8 ms difference;
   - 3.3 ms per one-token step, more than the whole 2.3 ms difference;
   - 9.5 ms per MTP3 round: 76% of the 12.5 ms difference.

   A replay re-issues the same kernels, so it does not touch this. The kernels and fusions
   of items 7–11 do.
2. **A replay's ceiling is the GPU's idle time:** 9.1 ms (21%) of a block-8 round at 8K,
   7.4 ms (23%) of an MTP3 round and 3.5 ms (20%) of a one-token step.
   - Python's replay removes 1.6–1.9 ms of its round's idle, plus 0.2–0.3 ms of GPU time.
   - The same saving in Rust would be 5–6% of a round.
3. **Rust's host work is about as long as its GPU work.**
   - Under the trace, the engine thread spent 30.9 ms of a 46.8 ms block-8 round on host
     work (22.5 ms of it MLX's encode) and 8.2 ms waiting on the GPU, against 34.3 ms of
     GPU work. In one-token decoding: 14.6 ms of host work against 13.8 ms of GPU work.
   - With `async_eval`, most of the encode overlaps GPU work. The 9.1 ms of GPU idle per
     block-8 round is the part the GPU does not cover: mostly each round's host turn, where
     the host reads the verify result before it can build the next round (9.2 ms of gaps of
     1 ms or more per traced round).
   - As items 7–11 cut GPU work, the host's encode will set the round's length unless it
     shrinks with them. Item 10 shrinks it too: it cuts a step's launches by a third
     (3,525 to 2,393). Once the host sets the length, fewer launches or a replay would pay
     most.
4. **Rust commits eight to eleven times as many command buffers as Python with the engine
   off:** 249 per block-8 round against 29.8, 176 per one-token step against 16.6, and 230
   per MTP3 round against 20.5.
   - Python lifts MLX's 50 MiB per-buffer size rule inside decode
     (`mtplx/engine/buffer_limits.py`, `native/engine/limits.mm`); both arms here have it
     lifted.
   - The port keeps MLX's rule. MLX counts every buffer an op binds against it, a whole
     routed-expert weight tensor included, so it closes a command buffer after nearly
     every such launch (`buffer_limits.py` documents the same on Flash-Next: 389 command
     buffers a token for 828 launches).
   - This is the cheapest host lever, and it comes before any replay. What it saves here
     is not measured yet.

**Recommendation (the user decides): don't port the replay now.** In order:

1. **Port Python's decode buffer rule,** then measure it under §7 with this harness's trace:
   command buffers per round, GPU idle, and host encode.
   - The shared shim can write MLX's limit as `limits.mm` does.
   - `MLX_MAX_MB_PER_BUFFER` would do it process-wide, but it raises prefill's peak memory;
     `mtplx/mlx_process_env.py` has Python's receipts.
2. **Then items 7–11,** which cut both the GPU work and the launches the host encodes.
3. **Then rerun `replay_window.py --trace`.**
   - Build a replay only if the GPU still idles more than about 10% of a verify round.
   - If so, build shape B (below) for the MTP3 and block-8 verify and draft rounds, the
     sites Python replays.
   - Never build shape A: its commit hook would add about 5 µs to each of today's 230
     command buffers a round, about 1.2 ms.

### A Rust replay engine: the design (item 13)

Written from Python's `native/engine/`, `mtplx/engine/` and Qwen4 sites (production's
overlay) and the port at `ec5d7a3b`. Nothing here is built. Two shapes are possible; shape B is the one to build if the port ever
replays.

**What Python's engine does on the Qwen4 path.**

- Record: it swizzles the AGX driver's compute-encoder class (found from a throwaway
  command buffer's encoders, both dispatch types) with `class_replaceMethod` on eleven
  selectors: pipeline, the three buffer binds, `setBytes`, threadgroup memory, both
  dispatch forms, both memory barriers and `endEncoding` (`recorder.mm:627-699`). A
  thread-local recorder captures only the thread that opened the recording. Hooks on the
  device's three pipeline-creation calls ask for binding reflection and file each
  pipeline's per-slot read and write access (`kernels.mm:200-433`).
- Seal: every bound buffer becomes input, output, pinned (weights), const (copied into the
  program), seed (re-filled each run) or temp. `setBytes` payloads go into one constants
  buffer, temps into one pool sized by the largest program, outputs into a recycling pool
  that MLX's array deleter refills.
- Replay: on its own `MTLCommandQueue`, after a host wait for MLX's earlier command
  buffers. That wait needs a `commit` hook on every MLX command buffer
  (`recorder.mm:414-470`: a mutex, a serial, `encodeSignalEvent` and a completion block per
  buffer). The hook is installed by `Engine::init` (`executor.mm:478`) the first time a
  site asks for the engine, and stays for the life of the process, so with the engine on
  every command buffer pays it, replayed or not: about 5 µs each (measured above). `run()` spin-waits for the GPU and wraps
  the outputs as MLX arrays.
- Check: each new program runs once beside MLX's own forward and its outputs and written
  state windows are compared as integer views (NaN payloads and signed zeros count). It is
  recorded twice and both signatures must match; every Nth live call is checked again. A
  program that fails is refused and the site serves MLX's path.
- Sites on by default for Qwen4: `qwen4.verify`, `qwen4.draft`, `qwen4.mtp_advance`, and
  `block_draft.*` when the pack ships a block drafter. One-token decoding has no site.
- Size of what Qwen4 uses: about 5.0k lines of Objective-C++, 0.6k of bindings and
  4.3–5.9k of Python, plus 250–600 lines of glue per site.

**Shape A: Python's design in Rust.** A crate `crates/mtplx-replay/`:

1. Hooks with `objc2` 0.6 (already in `Cargo.lock` through Dioxus):
   `class_getInstanceMethod`, the original IMPs kept in a `static OnceLock`, `class_replaceMethod`, hooks as
   `unsafe extern "C-unwind" fn(&AnyObject, Sel, ...)` with `#[repr(C)]` `MTLSize` and
   `NSRange`. One atomic count of open recordings, so a hook with nothing recording calls
   the original at once; a `thread_local!` recorder with a re-entrancy flag. The `commit`
   hook keeps Python's ordering record with a `block2` completion block.
2. Seal in plain Rust: Python's `builder.py` and `ir.py`, the IR hashed for the
   record-twice check. Tested first, by diffing the IR of a small graph against Python's.
3. Execute with `objc2-metal` 0.3 (not yet in `Cargo.lock`): its own queue, the encode
   loop calling the original IMPs so a replay is never recorded, a host wait for MLX's
   command buffers before the commit.
4. Site: Python's lifecycle (warming, recorded, checked, live, refused), a program cache
   (96 programs, 256 MiB), the checks, and glue for `qwen4.mtp_advance`, `qwen4.draft` and
   `qwen4.verify`.

Buffer ownership, enforced by types. Command buffers are made without retained
references, as MLX's are, so the program must own what the GPU reads:

- A `Program` owns its constants, consts and seeds as `MlxBuffer`s (a shim handle over
  `mx::allocator::Buffer`, freed in `Drop`, so engine memory stays in MLX's residency set
  and cache) and `Array` clones of its pinned weights.
- `Engine::submit(&self, prog: &Arc<Program>, pool: &'p mut TempPool, inputs: &[&Array])
  -> Flight<'p>`. The `Flight` holds the program, clones of the inputs, the output buffers
  and the `&mut TempPool`, so the borrow checker refuses a second submit on a pool in
  flight (Python's one-flight rule) and nothing the GPU reads can be dropped.
- `Flight::collect(self)` waits and wraps the outputs. A `Flight` dropped uncollected waits
  for its command buffer, or parks its owners until the completion block fires.
- The table of raw `MTLBuffer` pointers for the encode loop lives in a `BoundRun<'f>`
  borrowed from the `Flight`, so no raw pointer outlives its owner.
- The output pool is `Arc<Mutex<OutputPool>>`: MLX runs an output's deleter on whatever
  thread drops the array.

**Shape B: a replay as one MLX primitive.** The replay becomes a node in MLX's graph: a
`ReplayPrimitive` in item 12's shim. It is the same pattern as Python's
`native/engine/history_rows.cpp` (`WriteHistoryRows`, `CommitKvPair`), which encode into
MLX's own command buffer.

- `eval_gpu` allocates the outputs the MLX way, declares inputs and outputs with
  `set_input_array` and `set_output_array` (MLX's hazard tracking sees them), keeps temps
  alive with `add_temporary`, puts one `barrier()` at entry, and calls back into Rust with
  the raw `MTL::ComputeCommandEncoder*`. Rust re-issues the sealed launches through the
  original IMPs and inserts the sealed barriers.
- MLX 0.32.2's `CommandEncoder` keeps no bind cache (no last pipeline, no per-slot buffer
  table; only its hazard sets, its fence and `needs_barrier_`, from `device.h`), so
  launches encoded through the raw encoder cannot leave it believing a stale bind.
- It drops from shape A: the private queue, the `commit` hook on every command buffer,
  the host wait, the spin, output wrapping and its pool, and the flight retention. MLX
  orders, retains and makes resident everything, so the type-level ownership shrinks to
  the program owning its consts and pins. Outputs stay lazy, so `async_eval` keeps
  overlapping the next step's graph build with this step's GPU work; Python's `run()`
  waits for the GPU before it returns.
- It costs Python's "hybrid" dispatch (serial passes chained by fences): MLX's one
  concurrent encoder leaves barriers as the only ordering tool, which is Python's
  "minimal" barrier mode. MLX decides where command buffers are cut.
- Recording still needs the encoder hooks, to see MLX's launches. The `commit` hook is not
  needed at all.

**MLX C++: item 12's shim, not a second one.** mlx-c 0.7.0 has no call that returns an
array's `MTLBuffer`, offset, data size, donatability or use count, none that builds an
array over an existing allocator buffer with strides and an offset, no allocator, and no
custom primitive: its `mlx_closure_custom` overrides only the transforms of a function
built from MLX ops, and gives no `eval_gpu`. A replay is not a kernel, so
`fast::MetalKernel` cannot stand in. Under item 12's rule (A first, a shim only where A
fails), the replay is a case where A fails, and it goes in the one shared shim
`crates/mtplx-mlx/shim/`:

- shape A: about 10 functions, 200–400 lines of C++: `mtplx_array_buffer`, `_offset`,
  `_data_size`, `_status`, `_is_donatable`, `_use_count`, `mtplx_array_set_data` (with a
  deleter that calls back into Rust), `mtplx_array_copy_shared_buffer`,
  `mtplx_allocator_malloc`/`_free`, `mtplx_metal_device`;
- shape B: the same buffer functions plus a `Primitive` subclass, 150–250 lines more.

`nm` on the runtime venv's prebuilt `libmlx.dylib` shows it exports everything both need:
`array::set_data` and `array::copy_shared_buffer` (both overloads each),
`metal::device(Device)`, `allocator::allocator()`, `metal::get_command_encoder(Stream)`,
`CommandEncoder::{set_buffer, set_input_array, set_output_array, dispatch_threadgroups,
barrier, add_temporary, get_command_encoder}` and `typeinfo for Primitive`. `is_donatable`
and `data_size` are inline in the headers. The shim checks `mlx::core::version()` at load
and refuses on a mismatch, as Python checks `BUILT_AGAINST_MLX`.

The decode buffer rule is a separate lever, needed with or without a replay (see the
measurement above). MLX 0.32.2 reads `MLX_MAX_MB_PER_BUFFER` from the environment only once,
when it creates the device, and for the whole process. Lifting the rule for decode alone,
as Python does, means writing MLX's limit while the process runs, as `limits.mm` does: one
more shim function.

**A model-side change comes first.** A program serves only the shapes it was recorded at.
The port's caches are mlx-lm's (`crates/mtplx-qwen4/src/attention.rs`, `KvCache`): they
grow 256 rows at a time and attention reads the first `offset` rows, so the graph's shapes
change every token and no program would serve twice. Python replays because its caches
have a fixed capacity and take the offset as a scalar input (`TensorOffsetKVCache`,
`TensorOffsetQSACache`, `FixedM4CapacityPlan` in `mtplx/graphbank.py`, about 2.5k lines).
The port needs the same, with its own parity gate, before any replay.

**The exactness gate.** A replay re-issues MLX's own pipelines with the same bindings and
grids, so its output can differ only through a bug: a stale or aliased buffer, a missing
barrier, a write past a window.

- Per program, at first use: Python's check as written. MLX's forward is the reference;
  outputs and every written state window must match as integer views (u16 for f16 and
  bf16, u32 for f32), with the tail guard past each written input. Recorded twice,
  signatures equal. Shadow checks every Nth call.
- Offline: Python's `engine/selftest.py` cases as `cargo test`, and an IR diff against
  Python's trace of the same small graph.
- Model: the parity cases give the reference token ids in one-token, MTP3 and block-8
  decoding with replay forced on, and a replayed-round counter (Python's `native_round_pct`) must
  read near 100% on those runs, so the gate cannot pass with nothing replayed.
  - The reference is never Python's MTP3 text, which changes from run to run with the
    same setting (§7). With row-stable verify the port's MTP3 and block-8 output is its
    one-token output, and its text was the same in both rounds here.
- The first version replays MLX's recorded barriers exactly; fewer barriers come after,
  each as its own measured step under §7's protocol.

**Size.**

| Piece | Python source | Rust, shape A | Rust, shape B | Risk |
|---|---:|---:|---:|---|
| Shim and FFI | — | 200–400 C++, 150 Rust | 350–650 C++, 200 Rust | low to medium |
| Hooks and recorder | 1.1k ObjC++ | 1.1–1.5k | 0.9–1.2k (no commit hook) | high |
| Pipeline reflection | 0.5k ObjC++ | 0.5–0.7k | 0.5–0.7k | medium |
| Execute: seal, bind, encode, commit, wait, outputs, pools | 3.3k ObjC++ | 3.5–4.5k | 1.5–2.5k | high |
| Builder, IR, signature | 0.85k Python | 1.0–1.4k | 1.0–1.4k | medium |
| Site lifecycle, checks, digests, pins | 3–4.5k Python | 2.5–4k | 2.5–4k | medium to high |
| Glue for three Qwen4 sites | 0.4–0.6k Python | 0.4–0.8k | 0.4–0.8k | medium |
| Fixed-capacity caches with the offset as an input | 2.5k Python | 1.5–2.5k | 1.5–2.5k | medium to high |
| **Total** | | **10.5–15.5k Rust** | **8.5–13k Rust** | |

**Risks.**

- Private driver classes: the hooks swizzle the AGX encoder class. An encode path MLX
  later uses (Metal 4's `MTL4ComputeCommandEncoder`, say) breaks recording. The engine
  refuses at install and serves MLX's path: lost speed, not wrong output.
- MLX internals: `set_data`, `copy_shared_buffer`, the `Status` enum, `CommandEncoder`'s
  methods and the `Primitive` ABI can change in any MLX minor release. Every MLX bump
  rebuilds the shim and reruns the gate.
- Ordering (shape A only): the host wait assumes every MLX command buffer passes the
  hooked `commit`. A change to MLX's queue model breaks it silently; the shadow checks
  would catch the corruption late.
- Memory: shape A's temp and output pools sit beside MLX's cache, outside its limit. In
  the measurement above, Python's engine-on copy went past its 48 GiB cap at 22.5K where
  the engine-off copy, on the same requests, did not.
- The port's graphs are not Python's: a different op order and fusion set, so Python's
  savings are not the port's. Every new fusion (items 6–11), depth or width is a new
  program to record and check.

**Order of work, if built:** the fixed-capacity caches and their parity gate; the shim and
a round trip (array to `MTLBuffer` and back); the recorder on a small mlx-rs graph, diffed
against Python's trace; seal and replay of the selftest cases with the bit check; then the
sites, smallest first: `qwen4.mtp_advance`, `qwen4.draft`, `qwen4.verify`.

### Phase 8 profiles: the workload set and the ranked hot spots (MP-M5, 2026-12-13)

Phase 8 steps 1 and 2 on the integration head `6b984dda` (mlx-rs `553f4adc`), built as
`550687ee` with `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`. No code changed before this
list. MP-M2's profiles of the same set are pending in the MP-M2 test session and will be
folded in when they arrive.

**The workload set.** `scripts/profile/phase8_workloads.py` (usage in
`scripts/profile/README.md`, "Phase 8: the workload set"). Each unit starts one
`mtplx-rs serve` copy and sends 20 requests:
- a 32-token warm-up;
- a cold send and a warm repeat at 128, 2,048, 8,192 and 22,528 tokens. Cold means text the
  process has not seen; warm repeats it with its own opening line, so no session cache
  serves it;
- one stream;
- one sampled request at production's settings (temperature 1.0, top_p 0.95, top_k 20);
- 2, 3 and 4 concurrent streams, each group released together.

Every request has 128 output tokens. The units are `ar`, `mtp` (`--mtp-depth 2`, as
production), `block` (`--block-width 8`), and `ar_buf`, which is `ar` with MLX's 50 MiB
per-command-buffer rule lifted process-wide (`MLX_MAX_MB_PER_BUFFER=1048576`). The MP-M5 trace
pass:

```bash
ML=MTPLX_MEMORY_LIMIT_BYTES=44023414784
"$PY" scripts/profile/phase8_workloads.py --profile trace --lengths 128,2048,8192 \
  --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality \
  --out "$OUT" --state "$STATE" --owner "$SESSION" --port 8096 \
  --unit "ar=$BIN::$ML" --unit "mtp=$BIN::$ML --mtp-depth 2" \
  --unit "block=$BIN::$ML --block-width 8" --unit "ar_buf=$BIN::$ML MLX_MAX_MB_PER_BUFFER=1048576"
python3 scripts/bench/replay/trace_split.py "$OUT/r0-<unit>-trace"
```

MP-M2 runs the same units with `--no-gate` on its own pack, with `--block-width 4`.

**What ran, and what did not.**
- The Quality pack, not the pack production serves. The port cannot load the
  Optimized-Speed pack (lut4 experts, §5d). The first attempt voided at load, and the driver
  sat on the failed engine for 10 minutes. Since `656228e0` it voids such a unit at once.
- The MLX memory limit was 41 GiB in every unit. At 50 GiB the guard stopped the AR unit at
  24% free memory during the 8K prefill: production held 48 GB and the system was 18 GB into
  swap. At 41 GiB, free memory bottomed at 25%. MLX's peak at ready was 37.7 GB (AR) and
  38.7 GB (MTP).
- 22.5K was left out, because a void unit drops all its rows. It needs its own pass.
- Load 4.9–7.9 across the requests, under the gate's 8. Production was idle 75–100 minutes.
- **Every number below is traced.** samply and the Metal System Trace add about 2–4 ms per
  token (§7, item 13). The untraced timing pass (`--profile none`, 5 interleaved rounds) and
  the heap pass (`--profile dhat`) have not been run yet. Shares and per-step splits come
  from these traces; keep/revert decisions will use the untraced runs.

**Per step, single stream, ms (traced).** "Step" is one token for AR and one verify round
for MTP and block. Idle is the step less GPU busy. Gaps are the step's GPU gaps of 1 ms or
more: its host turn.

| Unit, request | ms/token | step | GPU busy | GPU idle | gaps ≥1 ms | command buffers |
|---|---:|---:|---:|---:|---:|---:|
| ar, warm 2K | 16.33 | 16.33 | 12.59 | 3.74 | 3.14 | 164 |
| ar, warm 8K | 18.07 | 18.07 | 12.90 | 5.17 | 3.36 | 164 |
| ar, one stream | 17.51 | 17.51 | 11.97 | 5.54 | 3.64 | 162 |
| ar_buf, warm 2K | 16.09 | 16.09 | 12.47 | 3.62 | 3.49 | 63 |
| ar_buf, warm 8K | 16.90 | 16.90 | 12.71 | 4.19 | 3.90 | 63 |
| ar_buf, one stream | 15.25 | 15.25 | 11.65 | 3.61 | 3.52 | 55 |
| mtp, warm 8K (acceptance 0.71) | 11.60 | 27.78 | 20.13 | 7.65 | 5.74 | 199 |
| mtp, one stream (0.66) | 10.59 | 24.45 | 18.06 | 6.39 | 5.06 | 181 |
| block, warm 8K (0.27) | 15.43 | 44.54 | 33.00 | 11.54 | 9.29 | 237 |
| block, one stream (0.34) | 11.71 | 38.15 | 27.46 | 10.69 | 7.73 | 192 |

Over the eight single-stream AR requests, decode wall time was 17.45 s: GPU busy 71.9%, idle
28.1%. Lifting the buffer rule took it to 16.28 s (−6.7%), with GPU busy 75.9% and idle 24.1%.

**The engine thread in an AR step** (samply, warm 8K, 18.07 ms per step traced):
- MLX's encode and commit inside `async_eval`: 14.8 ms.
  - The trace's own `__kdebug_trace64` is 19% of the thread's samples, about 3.5 ms.
  - Command-buffer churn: `get_command_encoder` 2.09 ms, `commit` 0.79, `end_encoding` 0.63.
  - Per-launch encode: `dispatch_threads` 2.32, `dispatch_threadgroups` 1.16,
    `maybeInsertBarrier` 1.73.
  - Copy dispatches: the `copy_gpu` family, about 1.3 ms. 0.57 ms of it comes from
    `ensure_row_contiguous_matrix` in quantized matmul, plus `contiguous_copy_gpu`.
- Graph build (`forward_observed`): 2.0 ms. The layers' own `forward` frames hold 0.53 ms of
  self time; the observe closure's `format!` is under 0.13 ms.
- Reading the token (`Sampler::sample` → `array::eval` → `Event::wait`): 1.23 ms, waiting on
  the GPU.

With the rule lifted, `async_eval` falls to 12.6 ms and `get_command_encoder` to 0.85. The
token wait rises to 2.0 ms: the host now reaches the read before the GPU finishes.

The host's encode grows with context: 8.3 ms per step at 128 tokens, 9.1 at 2K and 10.7 at
8K. Over the same range GPU busy grows by only 1.0 ms. The cause is not traced yet; QSA
dispatch past 2,048 tokens, or allocator waits under the 41 GiB cap, are the candidates.

**Concurrency** (aggregate tok/s of the group; traced):

| Streams | ar | ar_buf | mtp | block |
|---:|---:|---:|---:|---:|
| 1 | 57.1 | 65.6 | 94.4 | 85.4 |
| 2 | 69.4 | 78.0 | 94.2 | 80.0 |
| 3 | 90.4 | 103.5 | 115.8 | 82.4 |
| 4 | 107.5 | 115.4 | 131.7 | 68.8 |

- **AR at 4 streams:** a step takes 31.5–35.7 ms. The GPU idles 11.6–12.1 ms of it (34–37%),
  with 9.6–10.1 ms of gaps of 1 ms or more. In `step_batch` the engine thread spends:
  - 8.6 ms in a blocking `eval`, under `forward_lanes`;
  - 2.1 ms sampling lane by lane (`sample_lane`);
  - 1.7 ms concatenating GDN state (`concatenate_gpu`).
- **MTP at 4 streams:** rounds of 56–61 ms, with 16.7–17.0 ms GPU idle.
- **Block does not batch.** At 2, 3 and 4 streams its command buffers per round are 348–380,
  513–568 and 659–747, and its GPU busy is 52–56, 80–87 and 97–116 ms: about N times one
  stream's 192 command buffers and 27.5 ms. Four streams give less throughput than two.

**Sampled requests run AR.** The port speculates only for greedy requests:

| Unit | Sampled, ms/token | Greedy one stream, same prompt size |
|---|---:|---:|
| mtp | 16.20 | 10.59 |
| block | 19.27 | 11.71 |

Production's traffic is sampled, at MTP depth 2. On the host, sampling costs 0.3–1.1 ms more
graph build per token than greedy. The Criterion bench gives 0.89 ms at production's
settings: a full-vocabulary exp, a select and a sort.

**First token.** Prefill is GPU-bound: GPU busy is 94–97% of every prefill window (warm 8K:
2,156 of 2,277 ms). A cold send costs more than its warm repeat:
- at 2K, 0.23–0.61 s more, with 55–61K page-ins;
- at 8K, 0.32–0.38 s more, with 96–154K page-ins.

The server's HTTP threads sit parked over 99% of the time; SSE and JSON are not on the
critical path.

**The ranked list** (share of single-stream decode wall time, traced, AR unless noted;
owners per the lead's rules):

| # | Hot spot | Share and evidence | Change | Exact? | Files (owner) |
|---|---|---|---|---|---|
| 1 | GPU kernel time | 72% of the decode wall; 11.9–12.9 ms per one-token step (Python: 10.5, traced, item 13). Prefill is 94–97% GPU | Kernel and fusion tracks already open: items 7, 9 and the WY recurrence for prefill; 8 and 11 for verify; 10 for decode. Phase 8 re-measures after each lands, and does not duplicate them | — | other sessions' items |
| 2 | Command-buffer churn (proposed item 14: Python's decode buffer rule) | 162 command buffers per one-token step, 181–199 per MTP round, 192–237 per block round. Lifting the rule process-wide: 55–63 per step, encode −2.2 ms per step, single-stream decode wall −6.7%, 4-stream AR +7%, traced. Untraced (window 2, item 14): −1 to −2% single-stream decode, +1% at 3–4 streams, +2.8 GiB of MLX peak, so the default stays MLX's rule | Lift MLX's per-buffer size rule inside decode and verify only, as Python's `buffer_limits.py` does; prefill keeps it for its peak memory | yes (same kernels) | `mtplx-mlx` (a limit setter), engine decode entry and exit (lead) |
| 3 | The per-step host turn: build and encode wait for the token | GPU gaps of 1 ms or more: 3.1–3.6 ms per one-token step (19–21%), 5.1–5.7 per MTP round, 7.7–9.3 per block round. Build 2.0–2.3 ms; token read 1.2–2.0 ms | Build and launch step N+1 from the lazy argmax before reading token N, with the argmax inside the step's own `async_eval`. For a stop, trim the extra position | yes, greedy | `mtplx-engine` `lane.rs` `one_token_step`, `lib.rs` `Engine::step` (lead) |
| 4 | Speculation for sampled requests | Sampled traffic decodes 53% (MTP) to 65% (block) slower per token than greedy | Speculative sampling (rejection sampling against the draft's probabilities) for MTP | no: lossless in distribution, needs a statistical gate | engine and MTP (lead); likely its own item |
| 5 | The batched step's host turn | 4-stream AR: 34–37% GPU idle; a blocking 8.6 ms `eval`, 2.1 ms of per-lane sampling and 1.7 ms of GDN concatenation per step | One argmax and one read for all lanes; no blocking eval inside `step_batch`; persistent per-lane GDN rows (zero-copy candidate 2) | yes | engine `step_batch`, `sample_lane`; `mtplx-qwen4` model lanes (lead) |
| 6 | Block rounds do not batch | GPU busy and command buffers scale N× with streams; at 4 streams the aggregate falls to 68.8 tok/s | Batched block rounds (phase 3a) | yes | engine and block (lead) |
| 7 | Copy dispatches in the decode graph | About 1.3 ms of encode per AR step, plus their GPU time. 0.57 ms is quantized matmul's row-contiguity copy | Find the producers of non-contiguous inputs and remove the copies | yes | `mtplx-mlx`, `mtplx-qwen4` (lead) |
| 8 | Encode grows with context | +2.4 ms per step from 128 to 8K tokens, against +1.0 ms of GPU | Trace it first (QSA dispatch, allocator waits) | — | — |
| 9 | Cold first touch | +0.23–0.61 s TTFT at 2K, +0.32–0.38 s at 8K | Split page-ins between the n-gram table and the weights, then decide | — | `mtplx-qwen4` `ple` (lead) |
| 10 | The host sampler | 0.3–1.1 ms per sampled token | top_k on the GPU in the step's graph, top_p over the k survivors on the host | the same distribution; bit-equal draws if the probabilities match | `mtplx-engine` `sampling.rs` (lead) |
| 11 | Per-launch encode | `dispatch_*` and barriers, about 5.2 ms per step for about 2,400 launches | Fewer launches (item 10's fusions); the replay engine (item 13) only if the GPU still idles over 10% | — | — |
| 12 | Prefill chunk width (the lead and QSA, 2026-12-14; time to first token, M2-2 included) | The port cuts every prompt at a fixed 2,048 rows (`PREFILL_CHUNK_ROWS`, `mtplx-engine` `lib.rs`; `lane.rs` and `bank.rs` use it). Production Python pins a 2,048 base (`profiles.py`: `MTPLX_PREFILL_CHUNK_SIZE=auto`, dense and repage 2048) and folds a last remainder of 1–512 rows into the chunk before it (`_build_prefill_chunk_spans`). On MP-M5 it also grants Qwen4 MoE 4,096-row chunks per request (`prefill_wide_chunk_tokens`, `settle_wide_prefill_chunk`), half the MoE weight passes on long prompts; a refused grant falls back to the merged 2,048 plan. By that rule a 2,105-token prompt would be one chunk in Python, where the port runs two; neither the merge's handling of the held-back last token nor the cost is checked yet | The same rule and switches: the per-request wide grant on GPUs with tensor units, the tail merge otherwise, both off when `MTPLX_PREFILL_CHUNK_SIZE` is a number, so `stock.env`'s 2048 keeps today's chunks. Price the 4,096-row peak; the bank's checkpoint positions move with the width | at a pinned width, yes; a new width changes prefill's grouping, so it is compared with a Python reference at the same width | `mtplx-engine` `lane.rs`, `bank.rs` (lead) |
| — | Not worth it | The observe closure's `format!` (under 0.13 ms per step); SSE and JSON (threads parked); n-gram `gather` (0.04 ms) and `advise` (0.05 ms) per step | — | — | — |

**The M2 target (MP-M2, M2 Max, ranked 2026-12-13 at the lead's ask).**

The source is the MP-M2 tests' pause 2c: 6b984dda, the Quality pack in fp16, against
Python's production overlay, 3 rounds (`m2-tests/pause2c/speed-table.txt` in the shared
notes). On M2, one-token decode is level with Python (−1.7% to +1.4%), and speculation is
what falls behind.

| Rank | Hot spot | Evidence (pause 2c) | First step |
|---|---|---|---|
| M2-1 | The multi-row verify round | Short prompt: MTP3 46.9 against Python's 65.7 tok/s, block 4 52.4 against 79.3. An MTP3 round is about 49 ms against about 35 for Python, assuming the equal acceptance pause 2c reports (Rust 0.429; 21.31 and 15.23 ms per token, times 2.29 tokens a round). The verify step alone (`verify_step_timing`, 300-token context) is 36.5 ms at 3 rows, 43.9 at 5 and 56.4 at 8, against 24 ms for a one-token step; 40.6, 51.1 and 66.0 at 8,100. | A traced verify step on MP-M2, port against Python at 4 rows (MTP3) and 8 (block 8): GPU busy against idle per round, command buffers per round. That decides between host and GPU. Traced in pause 2e: GPU work, not the host (below). |
| M2-2 | First-token time | 6–17% slower than Python at 2K–22.5K warm (2.05 against 1.76 s at 2K, 7.93 against 7.22 at 8K, 24.7 against 23.1 at 22.5K); the first cold 2K send is 2.90 against 1.77 s | Prefill trace in the same pause |
| M2-3 | One-token decode | Level; every exact glue group gives 3.4–4.9% with identical tokens (`e7c99f92` turns them on for M2 Max fp16) | Profile on a build with `e7c99f92` |

M2-1's candidates, in the order the trace can rule them out:
- **The host's turn per round.** Python records an MTP round into one command buffer
  (`mtplx/qwen4_round_program.py`), and M2's CPU makes encode weigh more than on M5. If
  idle time is a large share of the round, this is the cause.
- **Weight reads that scale with rows.** Greedy verify runs Python's row-stable `qmv` and
  `qproduct` kernels (one-row numerics for every row) and one unsorted `gather_qmm` over
  the union of the rows' experts, on a GPU with no tensor units. Item 11's forced
  pad-to-16 never wins on M2. If GPU busy grows with rows, timing the row-stable switches
  off (`MTPLX_ROW_STABLE_QPRODUCT=0`, then `MTPLX_ROW_STABLE_GREEDY_VERIFY=0`) prices
  them. Turning them off changes rounding against AR, so it could only be an M2 lane
  behind the natural-text gate.
- **Attention.** Item 8's GQA-sharing SDPA lane moved the M2 verify step by 1 ms or less
  (paired gains of −0.6 to +0.95 ms at 3–8 rows, `m2-tests/pause2c/item8-c-verify-step.log`).
  So the choice of attention kernel is not the gap, though attention's own share is
  unmeasured.

The traces need an MP-M2 production pause, which needs the user's own yes. The MP-M2
test session holds that and runs the pauses, so phase 8 sends it the commands.

**MP-M2's workload set (pause 2d, 2026-12-13 23:21 to 2026-12-14 00:23).**

Run by the MP-M2 test session; files in `m2-tests/phase8-m2/` in the shared notes.
- Setup: 6b984dda, on production's pack (`Experts5g64-FP16`), on an M2 Max (`applegpu_g14s`).
- Passes: trace (one round), untraced (3 interleaved rounds) and dhat.
- Units: ar, MTP depth 2, block width 4, and ar_buf (`MLX_MAX_MB_PER_BUFFER=1048576` from
  outside).
- Conditions: load 1.6–6.3 before each pass, free memory 94%.
- The traced MTP and block units voided on load (10.2 and 8.6, over the 8.0 ceiling, right
  after the ar unit's profiler teardown), so they rerun in pause 2e.

| | 128 | 2K | 8K | 22.5K |
|---|---|---|---|---|
| AR, ms per token (untraced, median) | 23.3 | 24.8 | 25.4 | 26.0 |
| MTP2, ms per token [acceptance] | 18.2 [0.63] | 19.7 [0.64] | 19.2 [0.71] | 19.9 [0.73] |
| Block 4, ms per token [acceptance] | 16.5 [0.65] | 20.3 [0.56] | 21.6 [0.53] | 22.7 [0.53] |
| AR step, traced: GPU busy + idle, ms | 19.6 + 3.7 | 20.8 + 4.1 | 21.4 + 4.2 | 21.9 + 4.4 |
| Command buffers per AR step: MLX's rule / lifted | 125.5 / 81.7 | 136.3 / 90.4 | 136.3 / 90.7 | 136.3 / 90.7 |

What M2 adds to the ranking:
- **One-token decode is GPU-bound on M2:** busy is 84% of the step, against 72% on M5. The
  engine thread's split per step:
  - encode and commit (`async_eval`) 10.1–12.0 ms;
  - waiting on the GPU inside it 4.8–5.3;
  - the sampler's wait 2.4–2.7;
  - build 2.1–2.6;
  - trace overhead 3.2–4.0.
- **Item 14 on M2: small gain, real memory cost.** Lifting the rule cut command buffers by a
  third and left the traced step and its idle time unchanged. Untraced it was 0.5–1.2%
  faster per token at every length, and 1.9% faster to the first token at 22.5K. MLX's run
  peak (`health_end.json`) rose from 33.01 to 35.80 GiB, the same in all 3 rounds, and the
  peak footprint from about 48 to about 51 GiB. So a default has to weigh about 2.8 GiB of
  prefill peak against about 1% on M2, and the M5 window decides M5. Keying the default on
  the GPU, as `e7c99f92` does for glue, is an option.
- **Hot spot 6 holds on M2:** block rounds do not batch. Aggregate tok/s at 2, 3 and 4
  streams is 48.5, 49.1 and 49.9 for block, against 53.4, 66.0 and 75.8 for AR and 67.6,
  74.8 and 79.6 for MTP2. With 4 AR streams the GPU idles 9.0–9.4 ms per step.
- **Hot spot 4 holds:** the sampled request runs AR in every unit (24.2 ms per token),
  against 18–20 for greedy MTP2.
- **The host heap is not a hot spot.** dhat counts 1.68 GiB (AR) and 1.74 GiB (MTP) in
  17–19M blocks over the whole set, with a 270 MiB peak.
  - The largest byte counts are the n-gram prefetch's page runs, built per prompt
    (`ple.rs` `row_runs`: 859 calls, about 155 KB each), the tokenizer's construction
    (`mtplx-pack` `encoder.rs`, 18 blocks) and the n-gram `gather`. Each is microseconds
    beside the prefill it serves.
  - The largest block count is `row_stable.rs:383`, about 2.3K blocks a second and 3.3 MiB
    in all, which is microseconds of allocator time.

**M2-1 traced: the verify round is GPU-bound (MP-M2, pause 2e, 2026-12-14 01:22–01:44).**

Run by the MP-M2 test session; files in `m2-tests/phase8-m2/verify/` in the shared notes.
- Setup: `e7c99f92` with line tables, against Python's production overlay with its default lanes,
  on the Quality pack in fp16.
- Passes: one traced round with no gate, at 128 and 2,048 tokens and 2 streams, one unit per
  call, load under 3 at each start.
- The port decodes a sampled request in AR, so its sampled rows carry no speculation.

Per step at 128 tokens, warm, port / Python. A step is an AR token or a verify round.

| | Step, ms | GPU busy | GPU idle | Command buffers |
|---|---|---|---|---|
| AR | 23.6 / 23.3 | 19.6 / 18.3 | 4.1 / 5.0 | 163 / 27 |
| MTP3 round | 45.8 / 42.7 | 38.4 / 30.1 | 7.4 / 12.6 | 192 / 182 |
| Block 8 round | 64.0 / 53.3 | 54.8 / 44.9 | 9.2 / 8.4 | 204 / 198 |

- **The host's turn is ruled out.** The port idles less per MTP3 round than Python and launches
  about as many command buffers, yet its GPU is busy 28% longer (block 8: 22%; AR: 7%). At 2K,
  warm, busy is 41.7 against 32.2 ms (MTP3) and 61.1 against 47.3 (block 8). The servers' own
  counts agree: verify 39.4 against 30.5 ms per MTP3 round and 55.0 against 44.0 per block-8
  round, drafting 7.1 against 4.7 and 9.2 against 6.4.
- **Pricing the row-stable switches.** `verify_step_timing` on item 8's tree (stock column, 300
  tokens; the defaults were 36.9, 43.9 and 57.2 ms at 3, 5 and 8 rows):
  - `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` gives 33.6, 42.1 and 50.9: 6.3 ms less at 8 rows.
  - `MTPLX_ROW_STABLE_QPRODUCT=0` gives 37.5, 51.8 and 66.3, so the row-stable qproduct is the
    faster path on M2.
  - Both change rounding, so they are timings only. With greedy verify off, a 3-row verify
    still takes 33.6 ms, against 24 for an AR step.
- **What the traces cannot say.** They split GPU time per command buffer, not per kernel, so
  which kernels carry the extra 8–10 ms per round is the next measurement for M2-1.
- **Pause 2d's reruns** (`m2-tests/phase8-m2/trace-redo/`, Experts5g64-FP16 at `6b984dda`).
  - Block width 4 is traced: rounds of 49–59 ms, with busy 41–49, idle 8–10 and 163–197 command
    buffers. At 2, 3 and 4 streams a round is 100–103, 149–155 and 173–210 ms, so hot spot 6
    (block rounds do not batch) holds there too.
  - The MTP unit's GPU split was lost: xctrace did not finish saving its 8 GB bundle. Its host
    side (samply) is intact, and pause 2e's MTP3 unit covers the GPU split.

**The study's §5 list, re-scored.**
- Rows 2 and 3 are in: helpers compiled once, one `async_eval` per step. Row 3's "next step
  started before streaming" is only half there: the next step's build waits for the token
  read, which is hot spot 3.
- Row 4 (step-grown KV) is in. Decode still climbs with context, by 2.35 ms per token from
  128 to 8K (warm). Of that, GPU busy is 1.0 ms and the rest is host encode (hot spot 8), so
  KV donation is not the suspect.
- Rows 5–8 and 11 are item 10. GPU busy per one-token step at 8K fell from 13.8 ms (item 13's
  trace, `ec5d7a3b`) to 12.9 ms here; Python's is 10.5.
- Row 10 (PLE prefetch) is item 3: `advise` shows at 0.05 ms per step. A cold send still costs
  0.2–0.6 s (hot spot 9).
- Rows 14 and 20 (pad16 qmm, row-stable verify) are items 11 and 6. Row-stable's host frames
  are 0.42–0.48 ms per token in MTP and block. Quantized matmul's contiguity copy is hot
  spot 7.
- Rows 1, 12, 13 and 15 are items 9, 1, 2 and 8: GPU kernel work, hot spot 1.
- Rows 9, 16, 17, 18 and 19 stay rejected; nothing here argues for them.

**The zero-copy candidates, re-scored.**
1. *Session restore from SSD:* not exercised. Every request opens with its own line, so the
   bank never restores. It needs a resumed-session workload before it can be scored.
2. *Batched decode, GDN stack and split:* confirmed. 1.7 ms per step of `concatenate_gpu`
   encode at 4 streams, plus its GPU time. It is part of hot spot 5.
3. *Weight load:* 2.7–4.9 s to load the Quality pack. Off the decode path. MLX's peak at
   ready (37.7–38.7 GB) matters only to the free-memory guard.
4. *N-gram gather:* 0.04 ms per step. Not worth it, as predicted.
5. *Block window concatenation:* not visible in the profile. Not worth it.

**Next, in order.**
1. Hot spot 2 (item 14), then 3 and 5, each behind the lead's agreement on the shared files.
   Each change is timed untraced, interleaved with the baseline, at least 5 rounds, with
   `mtplx-rs parity` and `mtplx-rs concurrency`.
2. The untraced, dhat and 22.5K passes.
3. MP-M2's numbers.
4. Phase 7's families once they land.
5. Python last.

**Ownership (the lead, 2026-12-13 21:50).**
- Item 14's design A is approved, placed as below.
- Hot spots 3 and 5 wait for api-gaps to land, since that branch rewrites `lane.rs` and
  changes `lib.rs`, `sampling.rs`, `policy.rs`, `mtp.rs` and `handle.rs`. Each will be
  rebased on its merge.
- Lut4 experts (the Speed pack) belong to phase 7's models track.
- Hot spot 4, speculation for sampled requests, is phase 8's after api-gaps lands.
  - Today `Handle::mode` sends a sampled request (temperature above 0, or logprobs) to
    one-token decoding.
  - The sampled lane must ask `request.policy` the way the greedy lanes do.
  - The first check is whether the port's sampler and Python's draw from MLX's random
    numbers with the same key and in the same order. If they do, a fixed seed can give
    identical tokens. If not, the gate compares distributions, and the scope has to say
    so before any code.
  - **That check ran on 2026-12-15, and its premise is wrong: neither side samples from
    MLX's RNG on the decode path.** The port draws on the host from splitmix64
    (`mtplx-engine/src/sampling.rs:79-86`, with the one 32-bit word per draw at `:90` and
    the top-p mass in host f64-over-f32 at `:143-159`); a grep for `make_prng_key`,
    `prng` or an MLX RNG in that file returns nothing. Python threads a
    `np.random.Generator` (`generation.py:11146`) into `sample_from_distribution`, which
    defaults it to `np.random.default_rng()` (`sampling.py:448-449`, again at `:470`) —
    numpy's PCG64 bit generator, an inverse-CDF draw, and a full-vocabulary softmax
    log-normaliser for the temperature/top-p pass (`generation.py:11352-11367`). Different
    algorithms, different key representations, different draw widths and different ordering,
    so `seed` is not a common handle and no seed can align them.
    **Consequence: hot spot 4 is gated distributionally, not by identical tokens.** The
    natural-text KL gate phase 5 defines (the noise-floor gate past the first chunk) is the
    acceptance mechanism, and the scope must say so before any code, as this item requires.

### Item 14: the decode buffer rule, design A (phase 8)

**What MLX does.** MLX closes its open command buffer whenever the buffers it has bound add
up to more than `MLX_MAX_MB_PER_BUFFER` MiB (50 on a Max). It reads that limit once, when it
creates its Metal device.

**Why it matters.** A decode step binds whole expert and head tensors, so the rule closes a
buffer after nearly every launch. The phase 8 profile counted 158–164 command buffers per
one-token step.

**The probe.** With the variable set from outside, the count fell to 55–63 and encode to
12.6 from 14.8 ms per step. Single-stream decode wall time dropped 6.7%.

**What Python does.** It lifts the rule for decode and keeps MLX's limit for prefill. That
is phase-scoped and needs a native shim that writes MLX's private device fields
(`native/engine/limits.mm`). The port has no C++ build step.

**Design A, the port's version: lift the rule for the whole process.**

- **Where it is decided.** `mtplx_engine::memory::plan_command_buffer` decides, and
  `apply_command_buffer_rule` sets the variable. That function is `unsafe`: `set_var` is
  sound only while one thread exists. It runs as the first statement of `mtplx-cli`'s
  `main()`, before the heap profiler, the logger and tokio start.
- **Precedence.**
  1. The operator's `MLX_MAX_MB_PER_BUFFER` stands.
  2. Then Python's `MTPLX_MLX_COMMAND_BUFFER_MB`: a number of MiB, or `mlx` / `0` / `off`
     for MLX's own limit.
  3. Then the switch `MTPLX_DECODE_BUFFER_RULE`: `mlx` (or `0`, `off`, `false`) keeps
     MLX's limit, and `lifted` (or `1`, `on`, `true`) sets 2^20 MiB, Python's
     `LIFTED_MB`.
  4. An unset switch keeps MLX's limit (`LIFT_BY_DEFAULT` is false) until the window below.
- **Receipt.** The source (`operator:…`, `override:…`, `rollback:…`, `decode_rule:lifted`,
  `default:…`, `unset`) and the MiB value go into the startup "metal memory caps" log line,
  and into `/health` as `engine.memory_caps.command_buffer`, an extra field. Python's
  receipt keys in `metal_memory_caps` are unchanged.
- **Prefill.** The lift is process-wide, so prefill runs without MLX's limit too. Python
  measured that cost on Flash-Next (`mtplx/mlx_process_env.py`, 2026-09-20): the process
  peak rose from 92.0 to 103.7 GB at 16K, and from 95.6 to 103.9 GB at 64K. Lifting is
  exact: which command buffer carries a launch changes no value (Python's class A). The
  window checks that with parity anyway.

**The window that decides the default** (MP-M5, Quality pack, one binary, the switch's two
values):
1. A traced 128-token unit with `lifted`. It proves the in-process set takes effect, with
   command buffers per step at about 60 rather than about 160.
2. `mtplx-rs parity` on the encode-ref cases, AR and MTP2, `mlx` against `lifted`, then
   `mtplx-rs compare`.
3. The live contract (30 of 30) and the admin check (7 of 7) on a `lifted` server.
4. Untraced AR against AR-lifted: 5 interleaved rounds, 128 to 8K tokens, 1–4 streams.
5. 22.5K alone, with MLX's run peak (`health_end.json`) and time to first token.

The default turns on only if decode is faster beyond noise and the prefill peak and time to
first token at 8K and 22.5K hold. If the prefill peak is bad, a phase-scoped shim like
Python's comes next, with the lead's agreement first. The results go here.

**A default keyed per machine (the lead, 2026-12-14).** MP-M2 measured about 1% for 2.8 GiB
of MLX peak. So if M5 wins clearly and M2 doesn't, the default lifts the rule only on the
machine where it was measured, and keeps MLX's rule everywhere else. The rollback
(`MTPLX_DECODE_BUFFER_RULE=mlx`) and the `/health` receipt stay. Window 2 records the
memory cost beside the speed gain: MLX's run peak (`health_end.json`), max RSS and peak
footprint (`time -l`), lifted against MLX's rule. B1's peak is the 8K peak, and B2's is
the 22.5K peak.

The key cannot come from `mtplx_mlx::gpu_architecture`: it asks MLX for device info,
which creates MLX's Metal device, and that is when MLX reads the variable. Proposed
instead, and approved by the lead (2026-12-14):
- Read `sysctlbyname("machdep.cpu.brand_string")` and `("hw.memsize")` before the
  variable is set. That needs no MLX and no Metal, starts no threads, and adds no crate.
- MP-M5 reports `Apple M5 Max`, 137,438,953,472 bytes, `Mac17,6`. The rule would be
  lifted where both match: that brand and at least 128 GiB.
- The architecture name (`applegpu_g17s`) is logged beside the key once the device exists.
- The read uses the `libc` crate's `sysctlbyname` (libc 0.2.191 is already in `Cargo.lock`,
  so this adds an edge and no download). The receipt names the brand and RAM that matched.
- A unit test on the pure key function covers an M5 Max at 128 GiB (lifted), an M5 Max at
  64 GiB, an M5 Pro and an M2 Max (MLX's rule).
- It is built only if window 2 shows M5 winning.

**Window 2, part 1: correctness (MP-M5, 2026-12-14 00:39–01:25, `3b7c095f`).** Quality pack,
one copy at a time, MLX limit 41 GiB, wired limit 1 byte, keepalive off.
- **The in-process set takes effect.** A traced 128-token AR step with
  `MTPLX_DECODE_BUFFER_RULE=lifted` ran 54.9–55.9 command buffers. MLX's rule gives 162
  (window 1), and the variable set from outside gave 54.8–55.7. `/health` shows
  `engine.memory_caps.command_buffer = {"value_mb": 1048576, "source": "decode_rule:lifted"}`,
  and `metal_memory_caps` keeps Python's keys.
- **Exact.** `mtplx-rs parity`, lifted against `mlx`, was identical in 6 of 6 cases for AR
  and 6 of 6 for MTP2. The cases are the GDN references' stock prompts, 230 to 22,577 tokens
  with 64 out, so prefill under the lifted rule is covered at 22.5K.
- **Against Python.** With `stock.env` and `gdn-recurrence.env` sourced (the six-case lane
  arm), AR lifted against `py-lanes.json` was identical in 6 of 6. GDN calls were wide 90
  and WY-NAX 630, with no fallbacks.
- **Contract.** On a lifted server with the SSD session bank, the live contract matched 30 of
  30 (23 match Python's server and 7 the stock graph) and the admin check passed 7 of 7.

**Window 2, part 2: timing and memory (MP-M5, 2026-12-14 01:53–02:37, `3b7c095f`).** Untraced
(`time -l`), Quality pack, one copy at a time, wired limit 1 byte, keepalive off. Each row is the
median of the paired per-round deltas, `lifted` against `mlx` in the same round. Five rounds
interleave the two arms, odd rounds reversed. One unit was voided (round 3 `lifted` of B1, at load
8.67 from processes outside MTPLX) and run again after B2. The concurrent groups are compared by
their mean step time and their last first token, because a stream's index is its admission order.

| Workload (MLX limit 41 GiB) | Decode ms/token | Time to first token |
|---|---|---|
| 128, cold / warm | −1.3% / −1.9% | −3.8% / −4.4% |
| 2K, cold / warm | −1.4% / −0.5% | −2.6% / −0.4% |
| 8K, cold / warm | −1.0% / −0.6% | −1.8% / +0.7% |
| 22.5K, cold / warm (B2) | −0.7% / −0.3% | −2.2% / +1.1% |
| one stream (B1 / B2) | −1.2% / −1.9% | −3.0% / −5.9% |
| sampled (B1 / B2) | −0.4% / −1.5% | −2.0% / −4.8% |
| 2 streams (B1 / B2) | −0.8% / −1.2% | −4.2% / −3.4% |
| 3 streams | +1.1% | −4.3% |
| 4 streams | +0.9% | −2.7% |

**Memory.** At the 41 GiB limit the `lifted` arm's MLX run peak sat on the limit: 41.05 GiB at
8K and 41.06 at 22.5K, against 38.50 and 39.27 for `mlx`. The limit was holding it there. Two
more rounds at a 48 GiB limit (8K and 22.5K, one stream) priced it unclamped:

| 48 GiB limit, median of 2 | `mlx` | `lifted` | change |
|---|---|---|---|
| MLX run peak | 40.55 GiB | 43.38 GiB | +2.83 GiB |
| peak footprint (`time -l`) | 45.24 GiB | 48.51 GiB | +3.27 GiB |
| max RSS | 40.09 GiB | 40.18 GiB | +0.09 GiB |
| decode, 22.5K cold / warm | | | −0.6% / −1.3% |
| first token, 22.5K cold / warm | | | −2.3% / −3.3% |

This matches MP-M2's +2.8 GiB (pause 2d). These runs don't separate how much of the extra peak
is prefill's and how much decode's.

**Decision: the default stays MLX's rule, on every machine.** The lifted rule is exact (part 1)
and a little faster on one stream: about 1–2% per decoded token and 2–6% on first token for short
prompts, with nearly every round on the same side. It is flat at 8K–22.5K and about 1% slower at
3–4 streams, and it costs 2.8 GiB of MLX peak. That is not the clear M5 win the per-machine
default needed, so the `sysctl` key is not built. `MTPLX_DECODE_BUFFER_RULE=lifted` stays as an
operator switch, and `/health` reports which rule is in force.

The traced probe's −6.7% came from the Metal System Trace, which multiplies the host cost of each
command buffer. A phase-scoped lift like Python's (decode only) would need a native shim. It would
be worth the lead's agreement only if a decode-only peak measurement shows that prefill carries the
2.8 GiB. At 1–2% it ranks below items 3, 5 and 12.

### Item 12: prefill chunk width (phase 8, agreed with the lead 2026-12-14)

**The gap.** The port cuts every prompt body into fixed 2,048-row chunks. Production Python
cuts the same 2,048-row chunks, but it folds a final remainder of 1–512 rows into the chunk
before it (`_build_prefill_chunk_spans`), when 1 GiB, or 1 MiB a row, of headroom is free. On
MP-M5 it also grants Qwen4 MoE 4,096-row chunks per request. A 2,105-token prompt is one forward
in Python and two in the port. Pause 2e's launch counts (340 in Python against 380 in the port)
are that difference.

**Two changes, one window each.** 12a is the span rule with the tail merge and Python's switches.
12b is the per-request 4,096-row grant: Python prices it with an itemized bill
(`_qwen4_wide_prefill_need`), so it is a separate change. Under 12b the request's width must be
settled before the bank lookup, because the restore grid takes the width.

**12a, the design.**
- **One rule.** `mtplx_bank::spans` holds the pure rule, so the bank's restore grid and the
  engine share one implementation. It is tested against a fixture Python generated
  (`rust/tools/parity/prefill_spans_truth.py`: 12 knob settings by 33 token counts). The engine
  reads the environment.
- **Switches, as in Python.** A numeric `MTPLX_PREFILL_CHUNK_SIZE`, or a layout width other
  than 2048, pins the width and turns the merge off, so `stock.env` keeps today's chunks
  exactly. `MTPLX_PREFILL_TAIL_COALESCE=off` turns the merge off.
- **One deliberate difference.** An unset `MTPLX_PREFILL_CHUNK_SIZE` resolves like the
  production profile's `auto` (2,048 and the merge). Python's bare environment takes a RAM-aware
  width instead, and the port has no profile layer.
- **Headroom.** A lane merges only when Python's test passes: 1 GiB, or 1 MiB per merged row,
  free between the engine's envelope (`usable_engine_bytes`, at most the RAM) and MLX's active
  memory. A refused merge records its checkpoint as unmerged.
  - The port's envelope is the 75% rule.
  - Below 128 GiB, Python also honours a user-raised `iogpu.wired_limit_mb`, which the port does
    not read. So on such a Mac the port can refuse a merge that Python grants.
- **Other users of the width.** The `kl` subcommand cuts its prefill like a lane, from the same
  variables. Under `stock.env` (pinned 2,048) its numbers are unchanged; unpinned runs now follow
  the serving plan. `/health` reports the width at `engine.prefill_width`.
- **Exactness of a restore.** Each checkpoint records how its producer chunked,
  `RanPlan { chunk, merged }`. `merged` is true only for a producer's body checkpoint whose last
  span merged. `ran_spans(position, ran)` regenerates the producer's forward ends through the
  checkpoint. A restore is exact only when the position ends the restoring request's cold plan
  and both plans' ends agree up to it. The cases:
  - A refused merge records `merged: false`.
  - An inherited checkpoint keeps its own record.
  - A 4,096-row producer (12b) never matches a 2,048-row restore.
  - Today's SSD entries carry no record and load as `(2048, unmerged)`, which is what they
    are. Their body checkpoints with tails of 1–512 rows are then never admitted as exact for a
    merged prompt of the same length.
- **Layout.** `restore_cache` lays out the KV by the producer's own ends, `ran_spans(at, ran)`.
- **Rollback.** A build from before 12a would ignore the new record, read a merged body
  checkpoint as unmerged and admit it as exact. The store's format therefore moves to 3:
  - 12a's build still opens a format-2 store, whose entries read as 2,048 rows unmerged.
  - It writes format 3, and an entry without a record keeps its id.
  - A build from before 12a reads only format 2 and archives any other on open. Rolling back
    past 12a thus moves the bank aside instead of misreading it.
- **Proof.**
  - The `stock.env` parity is unchanged.
  - A merged-2,048 arm (`auto`, dense and repage 2048, wide chunk off) against Python at the
    same settings: on MP-M5, and on MP-M2 through an m2-tests pause.
  - The MP-M2 arm includes merged tails past 32K, such as pause 2e's 65,590-token body, because
    there the merged spans reach QSA's direct tier past 2,048 rows, which has no kernel case yet.
    If that arm cannot run before 12a is ready, 12a lands with the merge on for GPUs with tensor
    units only, and widens once M2 passes.
  - `bank_parity` under both arms, and a warm restore of an SSD entry written by today's build.
  - The peak and time to first token at 8K and 22.5K. QSA's eager selection holds about 1.1,
    1.4 and 2.2 GB of scores at 64K for 2,048, 2,560 and 4,096 rows, as Python does.

**Where 12a stands (2026-12-14).** The code is in, as local commits on
`feat/rust-port-phase8-hotspots`, not yet pushed:
- `f651020b` is the span rule, `mtplx_bank::spans`, tested against a fixture that Python's own
  `_iter_prefill_chunk_spans` wrote.
- `2bded5ef` is the bank: per-checkpoint records, the grid that compares plans, store format 3.
- `543fd363` is the engine: lanes, `kl` and the restore layout follow the width, and `/health`
  reports it.

The merge is on in this build when the knobs are unset, but it is not shipped until the window
proves it: the merged arm against Python on MP-M5, and the MP-M2 arm (or the tensor-unit-only
fallback above). `stock.env` pins both sides at 2,048 rows with no merge, so the existing parity
numbers keep their meaning. `bank-parity` gains `--first-tail` so its first turn can end in a
tail that merges: at `--first-tail 256` the body of 4,351 rows runs as `[2048, 4351]`. Its
expected resume positions follow the engine's width, computed from `spans`, not from the grid
under test. Its default keeps today's prompts and expectations exactly.

**12a's window: MP-M5, 2026-12-14 03:52–04:42, on `1421958a`.** Quality pack, a 41 GiB
limit for the port. The long ledger cases have bodies of 4,130, 8,223 and 22,576 tokens, whose
tails of 34, 31 and 48 rows all merge.
- **Parity, 64 traced tokens a case.**
  - `stock.env`: Python, today's build (`3b7c095f`) and 12a are identical on 3 of 3, with a
    top-1 logit gap of 0.0000. The pinned path is unchanged.
  - `stock.env` + `prefill-merged.env`: Python and 12a are identical on 3 of 3, gap 0.0000.
  - The same with `qsa-lanes.env`: identical on 3 of 3, gap 0.0000. Here the merged chunks
    of 2,079 to 2,096 rows went through the sparse prefill lane; this arm differs from the
    oracle arm by up to 10.1 logits, so the lane did serve.
  - MTP3 at the merged width matches the port's own one-token run on 3 of 3.
  - Python's own runs at the two widths diverge at near-tied steps on the 8K and 22.5K cases.
    Both give the right codes. So the merge changes the computation, and the port reproduces
    it bit for bit.
- **`bank-parity`.** One-token decoding, both widths, today's first turn and a 256-row
  `--first-tail`, plus MTP3 at the merged width and a 256-row tail. Every check passed.
  - At the merged width with a 256-row tail, the first turn's 4,351-row body runs as
    `[2048, 4351]`. The next turn resumes at 2,048, the same prompt asked again at 4,351, the
    two diverging prompts at 2,048 and 0, and the third turn at 4,096 from SSD.
  - Pinned, the next turn resumes at 4,096 instead.
- **An SSD bank today's build wrote.** `3b7c095f` served two first turns into a format-2 store,
  with checkpoints at 2,048, 4,096 and each body. 12a opened it without archiving it.
  - Merged: the turn with a 4,292-row body (a tail of 196 rows) is asked again and resumes at
    2,048, not at its body. The other conversation's next turn resumes at 4,096 from SSD.
  - Pinned: the asked-again turn resumes at 4,292.
  - In every restore the text equals the cold run's, and the manifest reads 2, then 3.
- **Time to first token and peak, on the shipped lanes.** Merged against pinned (an explicit
  `MTPLX_PREFILL_CHUNK_SIZE=2048`), three loads per arm in ABBA order; each figure is the
  median of each load's fastest of three sends.

  | Prompt | Merged | Pinned | Change |
  |---|---|---|---|
  | 4,131 tokens | 0.993 s | 1.042 s | −4.7% |
  | 8,224 tokens | 2.086 s | 2.134 s | −2.2% |
  | 22,577 tokens | 5.844 s | 6.113 s | −4.4% |
  | MLX peak | 37.39 GiB | 37.34 GiB | +0.05 GiB |

  A single pair of loads first showed +1.5% at 22.5K. That was noise between loads: the
  pinned arm alone ran from 5.94 to 6.20 s.

The merge is exact against Python and faster on MP-M5. What remains before it ships beyond GPUs
with tensor units is the MP-M2 arm, sent to the m2-tests session (`phase8-12a` in the shared
notes): the eager parity on both widths, the direct tier at merged widths on 22.5K and on a 64K
ledger (a 65,560-row body, whose merged chunk is 2,072 rows), and the peak at 64K.
The lead's rule for the push (2026-12-14): hold the branch until MP-M2 reports. If the user
approves a push before then, a gate goes in first: it keeps the tail merge off on GPUs without
tensor units unless the knob is set, so M1–M4 do not get a default that is not yet proven there.
The gate comes out when the MP-M2 arm passes.
The direct tier's kernel at merged widths now has fixtures: phase 5 item 7's session recorded
s2049 at a start of 32,768 and s2560 at 65,536, in bf16 and fp16, from Python's
`native_extensions/qsa_kernels` on MP-M5. The port's kernel is bit-identical to Python's on all
four (`64e1ba96` on `feat/rust-port-qsa-direct-merged-cases`, not yet merged). The MP-M2 arm
still decides the default there, since it runs the whole engine end to end.

**12a's MP-M2 arm: passed (pause 2f, 2026-12-14 08:16–08:42, on `1421958a`).** M2 Max, Quality
FP16 pack. The port was built on MP-M2. Python was the 12a checkout's source (byte-identical to
production's `overlay-hol` package) with the overlay's extensions, on MLX 0.32.2.
- **Eager oracle, 64 traced tokens** (4K, 8K, 22.5K, 64K): the port matches Python in 4 of 4
  cases, top-1 gap 0.0000, under `stock.env` and under `stock.env` plus the merged plan.
- **Merged against stock, on each side:** 2 of 4 identical. 4K and 8K are identical (gaps 1.34
  and 1.33); 22.5K and 64K change, the same way on both sides, as on MP-M5.
- **Direct tier** (port `MTPLX_QWEN4_QSA_SPARSE_GQA=1`, Python `MTPLX_QSA_PREFILL=1`; 22.5K and
  64K): the port matches Python in 2 of 2 cases, gap 0.0000, unmerged and merged.
  - Both sides count 160 direct-kernel forwards at 64K in both arms.
  - Merged, that is 15 chunks of 2,048 plus the 2,072-row chunk at 63,488, so the merged chunk
    took the direct kernel on both sides.
- **Peak at 64K:**
  - the port's server: 46.11 GB stock against 46.42 GB merged (+0.31 GB);
  - Python's MLX peak, oracle: 45.37 against 45.15 GB.
- **`bank-parity`** (AR, SSD): every check passed in both arms. The merged arm resumes at 2,048
  where stock resumes at 4,096, as the restore grid intends.

So the tail merge is proven on GPUs without tensor units as well, and needs no tensor-unit gate.
Results: the shared notes' `phase8-12a/m2-results/`.

### MP-M2 at 6b984dda (M2 Max, FP16 packs, 2026-12-13/14)

The M1–M4 side of phases 5 and 8 and of item 7's stage 2, measured on MP-M2 during six short production pauses
the user allowed (15:56–16:21, 19:58–20:07, 20:43–21:17 and 21:27–23:11 on 2026-12-13; 23:21–00:23 and
00:34–02:35 into 2026-12-14; CST). The pauses are numbered 1 to 6 below.
- **Machine.** Apple M2 Max (Mac14,6), 96 GB, macOS 27.2.1. MLX reports `applegpu_g14s`: device class `s`,
  generation 14, no tensor units. So the M5-only lanes (item 1 `wide`, the NAX tiers) never engage here.
- **Builds.** The port at the integration head 6b984dda: mlx-rs `553f4adc`, MLX 0.32.2, release. Item 8 at
  `513fd180` (its d092bd77 merged with 6b984dda). e7c99f92 (`Glue::measured_on`, on 53bd7292) for the glue
  default and phase 8's verify traces, with line tables. Python is production's install: the `overlay-hol` package and
  its built extensions (`mtplx_qsa_kernels` with the GQA-8 Steel build), on the same MLX 0.32.2.
- **Packs.** The Optimized-Quality FP16 pack (`Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16`) for the
  identity lists, the Steel tier and the speed target. Production's own pack (`local--Qwen4-35B-A3B-M2-Experts5g64-FP16`,
  4-bit experts in groups of 64) for phase 8 and a second speed run. The port loads both.
- **One copy at a time.** Every model run happened while production was paused. A port copy started beside idle
  production once, and production lost residency: 15 of its 30 GB went to the compressor, and free memory fell to
  23% before the guard stopped the copy. On MP-M2, only kernel tests and builds run beside production.
- **Rust copies** ran with `MTPLX_WIRED_LIMIT_BYTES=1 MTPLX_GPU_KEEPALIVE=0`. Python's server arm ran production's
  overlay through the harness's `BENCH_PYTHON_PATH` (`scripts/profile/README.md`).

**Exact lanes on M2 FP16 (items 10 and 9).** These are the identity lists the speed comparison needs.
- At 6b984dda, `Glue::measured` picks no glue on M2 fp16; every stock run logs `exact glue: none`.
- e7c99f92 (`Glue::measured_on`) takes these lists in: fp16 on `applegpu_g14s` gets all five groups. Checked on MP-M2
  in pause 6 with no `EXACT_*` switch set. The port logs `exact glue: hc gdn attn moe-join moe-renorm` on both FP16
  packs, and its tokens equal Python's stock references:
  - Quality, AR: 10 of 10 short and 3 of 3 long, and the same tokens as the all-five run below;
  - 5g64, AR and block 4: 10 of 10 and 3 of 3 each, against references Python recorded in the same pause. 6b984dda's
    stock AR matches them too.
- The port was run against Python's stock references (`stock.env`): 10 short cases of 128 tokens, and the 4K, 8K and
  22.5K ledger prompts at 64 tokens, all traced. All 50 arms were identical:
  - stock: AR, MTP3, block 8 and block 4;
  - each of item 10's five glue groups alone (`hc`, `gdn`, `attn`, `moe-join`, `moe-renorm`), and all five
    together, in AR, MTP3 and block 8. The `exact glue:` line confirmed each group engaged;
  - item 9's causal SDPA (`MTPLX_QWEN4_CAUSAL_SDPA=1`) in MTP3, block 4 and block 8.
- Item 1 (`wide`) needs tensor units, so it is not listed: on M2 its arm runs the stock path.

**Item 7 stage 2, the Steel tier, on M1–M4.**
- **Kernel.** The nine recorded cases were re-recorded on MP-M2 against production's own extension. The port's
  kernel is bit-identical to it on all of them: 7 of 7 tests at 6b984dda, the same as at a88bb2d1.
- **Selection.** Python's Metal selector against its eager selection, on the same inputs: 409,600 of 409,600 rows
  identical (200 calls, 10 layers, histories 32,768 to 63,488). The port's dumped blocks against Python's selector
  dumps: identical on all 409,600 rows of the 200 calls both make (above, under the producer).
- **Tokens.** The ledger prompts of 40,963 and 65,539 tokens, 64 greedy tokens, traced, with `stock.env`. The tier
  arms add `MTPLX_QSA_PREFILL=1` (Python) or `MTPLX_QWEN4_QSA_SPARSE_GQA=1` (port).
  - Port oracle against Python oracle (tier off): 2 of 2 identical, top-1 gap 0.
  - Port tier against Python tier: 2 of 2 identical, top-1 gap 0 over all 64 steps.
  - Engagement: the port `{"direct_kernel": 200}`, Python `{"direct_kernel": 200, "metal_selector": 200,
    "decode_dense_mask": 1280}`, with no dense fallback. 200 is 4 chunks at 40K plus 16 at 64K, times 10 layers.
  - Tier against oracle, either side: identical at 40K. At 64K both sides leave the oracle at token 0, the same way:
    the oracle picks 9592 (margin 0.36), the tier 19639 (margin 0.16).
  - Port wall time for the parity run (prefill plus 64 tokens): 52.9 s and 99.4 s with the oracle, 48.9 s and
    76.3 s with the tier (40K and 64K).
- **First-token time against Python** (pause 6). The harness, 2 rounds, the Quality pack at 34,873 and 65,591 tokens,
  16 tokens each, cold then warm. The port's eager mask (`rs_eager`), its Steel tier (`rs_steel`) and Python's server
  with its default lanes (`py_ar`), each with an engagement file.

  | prompt | port, eager mask | port, Steel tier | Python | Steel against Python |
  |---|---|---|---|---|
  | 34.9K cold | 43.1 s | 40.7 s | 39.2 s | +4.0% |
  | 34.9K warm | 42.3 s | 40.5 s | 39.1 s | +3.6% |
  | 65.6K cold | 104.9 s | 83.2 s | 69.6 s | +19.5% |
  | 65.6K warm | 106.2 s | 79.3 s | 69.6 s | +14.0% |

  - The Steel tier takes 4–6% off the port's first token at 34.9K and 21–25% at 65.6K. Python is still ahead: 4% at
    34.9K, 14–20% at 65.6K.
  - The 16 tokens agree on every arm except the cold 65.6K send. There the Steel tier, the eager mask and Python give
    three different outputs, as the tier and the oracle part at 64K on both sides (above). Python ran its default
    lanes, so this run does not separate the tier from Python's other lanes.
  - Receipts per server: the port `{"direct_kernel": 380}`; Python `{"direct_kernel": 340, "metal_selector": 340,
    "decode_dense_mask": 6}`. The 40 extra launches come from chunk planning, not the tier's gate. Python's
    `_build_prefill_chunk_spans` folds a final remainder of 2,049–2,560 rows into one chunk (`MTPLX_PREFILL_TAIL_COALESCE`,
    on when the chunk size is `auto`, as production's profile sets it), so its last spans are 2,104 and 2,102 rows.
    The port has no such merge: its tails of 56 and 54 rows run as their own forwards, 2 sends × 2 prompts × 10
    layers. `stock.env` pins the chunk size at 2,048, which turns the merge off, so every parity run above chunked as
    the port does. The port lacks the merge; a body tail of 1 to 512 rows past 32,768 attends differently on the two
    sides when Python's chunk size is `auto`.
  - After these prompts the port decodes faster than Python: 25.6 against 32.9 ms a token at 34.9K, and 27.7 (Steel)
    against 34.9 at 65.6K.
- So on M2 the port's direct tier is exact against Python's on the two ledger prompts: the same blocks, the same
  kernel bits, the same tokens.

**Phase 5's speed target on the Quality FP16 pack** (pause 4, 21:31–23:10 CST). The harness (`bench_port_fixes.py`)
ran 16 arms, 3 rounds, one copy at a time, in rotated order. Flags: `--long-prompt-tokens 2048,8192,22528 --warm-repeat
--short-tokens 256 --long-tokens 128`. The prompts are 61, 2,105, 8,249 and 22,586 tokens. With production paused, the
load average at each start had a median of 2.2 (1.5 to 7.1), and 94 to 95% of memory was free. Every Rust arm gave the
same tokens as `rs_ar` on every prompt. Python's arms used its default lanes.

| prompt | AR Rust / Python tok/s | MTP3 | block 4 | block 8 | AR, all glue | Rust / Python first token, s |
|---|---|---|---|---|---|---|
| short | 41.5 / 42.2 (−1.7%) | 46.9 / 65.7 (−28.5%) | 52.4 / 79.3 (−33.9%) | 48.6 / 63.9 (−24.0%) | 43.6 (+3.1%) | 0.18 / 0.19 |
| 2K | 39.2 / 39.7 (−1.3%) | 47.4 / 55.3 (−14.3%) | 51.9 / 73.6 (−29.5%) | 44.7 / 54.7 (−18.3%) | 40.6 (+2.4%) | 2.90 / 1.77 |
| 2K warm | 39.2 / 39.6 (−1.0%) | 50.5 / 60.1 (−16.0%) | 46.4 / 73.4 (−36.8%) | 41.0 / 62.3 (−34.1%) | 40.7 (+2.6%) | 2.05 / 1.76 |
| 8K | 38.4 / 38.8 (−1.0%) | 46.7 / 53.7 (−13.0%) | 49.6 / 66.6 (−25.5%) | 42.7 / 57.6 (−25.9%) | 40.2 (+3.7%) | 7.97 / 7.21 |
| 8K warm | 38.5 / 38.7 (−0.4%) | 49.5 / 71.8 (−31.0%) | 55.6 / 72.7 (−23.5%) | 50.6 / 58.1 (−13.0%) | 40.2 (+3.9%) | 7.93 / 7.22 |
| 22.5K | 37.5 / 36.9 (+1.4%) | 43.4 / 56.1 (−22.6%) | 46.5 / 62.0 (−25.1%) | 39.6 / 56.9 (−30.4%) | 38.9 (+5.3%) | 24.6 / 23.2 |
| 22.5K warm | 37.6 / 37.2 (+1.2%) | 44.7 / 67.6 (−33.9%) | 42.8 / 67.3 (−36.4%) | 39.8 / 57.9 (−31.4%) | 38.9 (+4.7%) | 24.7 / 23.1 |

The "all glue" column is Rust with item 10's five groups on, against Python's AR.
- **AR meets the target only at 22.5K.** Plain AR is level with Python: from 1.7% behind (short) to 1.4% ahead (22.5K).
  With all five glue groups on, which the identity lists above show exact, the port is 2.4% to 5.3% ahead of
  Python on every prompt. Block 4 gains 4–6% from glue too. At 6b984dda `Glue::measured` leaves that on the table
  on M2; e7c99f92 takes it.
- **The speculative modes miss it by 13% to 37%** at the same acceptance. On the short prompt, MTP3 accepts 0.429
  (Rust) against 0.434 (Python), and block 4 0.543 against 0.508.
  - The gap is in the multi-row verify step. On this pack the port's verify forward takes 36–40 ms at 3 rows and
    56–66 ms at 8 rows (item 8's `verify_step_timing`), against 24 ms for an AR step.
  - At 2.3 tokens a step, Python's MTP3 costs about 35 ms a step (15.2 ms a token), and the port's about 49 ms.
    Phase 8's traces below measure it: the port's GPU is busy about 25% longer in each round.
- **First token: the port is 6% to 17% behind.** Prefill runs about 1,040 tokens/s at 2K and 8K against Python's
  1,225 and 1,153, and 920 at 22.5K against 980. The cold 2K row (2.90 s) carries the port's first-touch cost.
- **Production's 5g64 pack** (pause 6, 01:53–02:34 CST). The same harness, prompts and flags, 2 rounds, 10 arms:
  the port at 6b984dda and at e7c99f92 (`Glue::measured_on`, above), and Python's default lanes. The load average
  at each start had a median of 3.1 (2.4 to 5.5), with 95% of memory free. Every Rust arm, both builds, gave
  `rs_ar`'s tokens on every prompt. Tokens a second, Rust / Python:

  | prompt | AR | AR at e7c99f92 | MTP3 | block 4 | block 4 at e7c99f92 | block 8 |
  |---|---|---|---|---|---|---|
  | short | 43.1 / 43.7 (−1.3%) | 45.1 (+3.3%) | 48.0 / 71.4 (−32.8%) | 51.4 / 79.8 (−35.5%) | 54.5 (−31.6%) | 45.2 / 63.8 (−29.3%) |
  | 2K | 40.8 / 41.3 (−1.2%) | 42.2 (+2.3%) | 49.9 / 55.0 (−9.3%) | 52.4 / 76.1 (−31.2%) | 55.2 (−27.4%) | 44.2 / 60.3 (−26.7%) |
  | 2K warm | 40.7 / 41.1 (−0.9%) | 42.2 (+2.6%) | 51.6 / 67.2 (−23.2%) | 53.3 / 75.2 (−29.1%) | 56.1 (−25.4%) | 43.3 / 61.8 (−30.0%) |
  | 8K | 39.7 / 39.6 (+0.2%) | 41.1 (+3.8%) | 52.6 / 61.4 (−14.4%) | 52.1 / 69.9 (−25.4%) | 55.1 (−21.1%) | 48.4 / 54.9 (−11.7%) |
  | 8K warm | 39.6 / 40.0 (−1.0%) | 41.2 (+3.1%) | 48.3 / 63.8 (−24.4%) | 53.2 / 78.9 (−32.7%) | 56.4 (−28.6%) | 45.8 / 66.6 (−31.2%) |
  | 22.5K | 38.7 / 38.2 (+1.3%) | 40.0 (+4.8%) | 46.3 / 54.7 (−15.4%) | 45.7 / 68.0 (−32.8%) | 47.9 (−29.6%) | 37.8 / 55.9 (−32.4%) |
  | 22.5K warm | 38.7 / 38.2 (+1.2%) | 40.2 (+5.1%) | 43.1 / 60.3 (−28.5%) | 44.8 / 80.3 (−44.2%) | 47.0 (−41.4%) | 39.2 / 66.0 (−40.6%) |

  The e7c99f92 columns compare with Python's AR and block 4.
  - The picture matches the Quality pack. AR is level (−1.3% to +1.3%), and ahead with the glue on (+2.3% to +5.1%).
    The speculative modes are 9% to 44% behind. Acceptance is about the same on both sides: MTP3 0.42–0.62 (Rust)
    against 0.46–0.59, block 4 0.51–0.65 against 0.48–0.65, block 8 0.29–0.40 against 0.28–0.35.
  - The glue takes 4–6% off block 4's step too, which leaves it 21% to 41% behind.
  - First token, Rust / Python: 2.04 / 1.81 s at 2K warm, 7.9 / 7.3 at 8K, 24.5 / 23.2 at 22.5K.

**Lanes measured on M2.**
- **Item 8 (GQA verify SDPA)**, the same binary with the lane off and on, tokens identical:
  - kernel (`sdpa_timing`, fp16): faster than stock at 8 rows from 1,540 tokens (1.9 against 2.6 ms at 2,040).
    With masks at 8,184 tokens, the grouped path beats it at 5 and 8 rows (3.75 against 4.38 ms at 8 rows).
  - verify step (`verify_step_timing`): +0.95 ms at 8 rows and 300 tokens, falling to −0.60 ms at 8,100. 235 of 235
    natural-text rows bit-identical at four prefixes; 7,400 calls, no fallback.
  - end to end: no gain. MTP3 and block 8 are within ±1% up to 8K. Block 8 at 22.5K is 2.6% slower (25.73 against
    25.08 ms a token).
- **Item 9 (causal SDPA)**: within ±0.5% of stock in MTP3 and block 4 (neutral).
- **Item 11 (qmm pad 16)**: forced padding never wins on M2. fp16 at 6–13 rows: +0.3% to +25%, ahead in 0 of 63 shapes.
  At 5 rows: +22% to +42%. The rule stays generation-17 only.
- **Item 1 (`wide`)**: unreachable without tensor units.

**Phase 8's workload set on M2** (pause 5, production's 5g64 pack, 6b984dda, driver `1dbd8895`).
Phase 8's ranked list takes these in; this records what was run. Four units: `ar`, `mtp` (`--mtp-depth 2`), `block`
(`--block-width 4`) and `ar_buf` (`MLX_MAX_MB_PER_BUFFER=1048576`). Prompts of 128, 2,048, 8,192 and 22,528 tokens,
cold and warm, then 1 to 4 streams. Load averages at the start of each pass were 1.6, 6.3 and 2.2, with 94% of memory
free.
- **No profiler, 3 rounds** (12 of 12 units). Decode ms a token, median:

  | prompt | ar | mtp (acceptance) | block (acceptance) |
  |---|---|---|---|
  | 128 | 23.3 | 18.2 (0.63) | 16.5 (0.65) |
  | 2K | 24.8 | 19.7 (0.64) | 20.3 (0.56) |
  | 8K | 25.4 | 19.2 (0.71) | 21.6 (0.53) |
  | 22.5K | 26.0 | 19.9 (0.73) | 22.7 (0.53) |

  - `ar_buf` is within 1% of `ar`.
  - Aggregate tokens a second at 2, 3 and 4 streams: `ar` 53, 66, 76; `mtp` 68, 75, 80; `block` 49, 49, 50.
    Block drafting does not gain from more streams.
  - Peak memory: resident 29–33 GiB, footprint 48–54 GiB, MLX's peak 33.0 (`ar`) to 35.8 GiB (`ar_buf`).
- **Metal System Trace and samply** (`ar` and `ar_buf`; `mtp` and `block` were voided by the profilers' own
  teardown load and rerun in pause 6, below). Per AR decode step:
  - 23.3 ms at 128 tokens: the GPU is busy 19.6 ms and idle 3.7 ms, over 125 command buffers. At 22.5K, 26.3 ms:
    21.9 busy, 4.4 idle, 136 buffers.
  - The engine thread spends 10–12 ms of each step in MLX's encode and commit (`async_eval`), overlapping the GPU.
    It waits 4.8–5.3 ms on the GPU there and 2.4–2.7 ms in the sampler's `eval`, and builds the graph in 2.1–2.6 ms.
  - `ar_buf` cuts the command buffers to 80–91 a step, but not the step time or the GPU's idle time.
  - At 4 streams a step is 44–51 ms, with 9.0–9.4 ms of GPU idle.
- **Heap** (dhat, `ar` and `mtp` over the whole set): 1.68 and 1.74 GiB in 16.9 and 19.3 million blocks, 270 MiB at
  the peak. By bytes, the PLE row runs and gather (`ple.rs`, once per prompt) and the pack encoder lead. By count,
  the row-stable closure (`row_stable.rs:383`, 1.0 million blocks in `ar`) leads.
- **The reruns in pause 6** (load averages of 2.5 and 2.1 at the start). `block`'s round takes 49 ms at 128 tokens
  and 59 ms at 22.5K (GPU busy 41–49 ms, idle 8–10 ms, 163–197 command buffers), and 100–210 ms at 2 to 4 streams.
  `mtp`'s trace is lost: xctrace recorded 8 GB and had not saved it 300 s after the driver's SIGINT, so the driver
  stopped it. Its requests and its samply profile survive.
- **The verify step, port against Python** (pause 6, the Quality FP16 pack, at phase 8's request). The port at
  e7c99f92 with line tables, Python with its default lanes. Prompts of 128 and 2,048 tokens and 2 streams, traced,
  one unit at a time with the load under 3. Per step at 128 tokens, warm, in ms; a step is an AR token or a verify
  round:

  | unit | step | GPU busy | GPU idle | command buffers |
  |---|---|---|---|---|
  | AR, port / Python | 23.6 / 23.3 | 19.6 / 18.3 | 4.1 / 5.0 | 163 / 27 |
  | MTP3 | 45.8 / 42.7 | 38.4 / 30.1 | 7.4 / 12.6 | 192 / 182 |
  | block 8 | 64.0 / 53.3 | 54.8 / 44.9 | 9.2 / 8.4 | 204 / 198 |

  - The speculative gap is GPU work inside the round: 8 to 10 ms more GPU time a round, about 25%, against 1.3 ms
    (7%) in an AR step. Neither the host's gaps nor the command buffers account for it. At 2K warm the GPU is busy
    41.7 against 32.2 ms in MTP3 and 61.1 against 47.3 in block 8.
  - The servers' own counters agree. The verify forward takes 39.4 against 30.5 ms a round in MTP3 and 55.0
    against 44.0 in block 8. The draft takes 7.1 against 4.7 and 9.2 against 6.4.
  - The port decodes a sampled request in AR, so those rows have no rounds. Python reports `verify_calls` on every
    speculative row.
  - `verify_step_timing` with a row-stable switch off (item 8's tree, timing only, as both change rounding):
    - `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` takes a verify of 3, 5 and 8 rows at 300 tokens from 36.9, 43.9 and
      57.2 ms to 33.6, 42.1 and 50.9 ms;
    - `MTPLX_ROW_STABLE_QPRODUCT=0` makes them slower, at 37.5, 51.8 and 66.3 ms.

### Merged tip 94f97b4d on MP-M5, production's Speed pack (2026-12-15)

**What this is, and what it is not.** `scripts/bench/qwen4_port/bench_port_fixes.py` ran here: the
head-to-head decode harness of the `ea7e34f0` baseline, this time at a merged head and on the pack
production actually serves. **This is not phase 8's fixed workload set.** That set is
`scripts/profile/phase8_workloads.py`, which additionally sends a 128-token prompt, cold and warm
text cut into disjoint slices so no two requests share content, **one sampled request at
production's settings** (temperature 1.0, top_p 0.95, top_k 20), and 2, 3 and 4 concurrent streams
released by a barrier, with each unit voided if it ran above the load ceiling. None of that is
measured at a merged head yet, so phase 8's step 1 and step 4 gate both stay open. MP-M2 has not
been measured at any merged head at all.

Run: MP-M5, `Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed`, one copy at a time under the load
lock, window 09:59:22–10:54:20 (3,298 s), min free 56.9 GiB, **no guard abort**, no production event
during it. 3 rounds, order rotated per round, `--short-tokens 256 --long-tokens 16`,
`--long-prompt-tokens 2048,8192,22528 --warm-repeat --warm-hit`, quiet gates load 10 / gpu 15 / 60 s,
per-variant load ceiling 10. Port binary `mtplx-rs-a10296a4`, sha256 `57662ed2e3073446`, built at
a10296a4; trunk at 94f97b4d differs from it only in the plan doc and `scripts/bench/replay/`, no Rust.
Python arms ran production's installed overlay through `BENCH_PYTHON_PATH`. 180 rows:
`scripts/bench/qwen4_port/results/MP-M5-tip-speedpack-94f97b4d.json`.

**Decode, ms a token (median of 3 rounds).**

| arm | short | 2K | 8K | 22.5K |
|---|---:|---:|---:|---:|
| port one-token | 19.47 | 18.97 | 19.49 | 19.61 |
| port MTP3 | 13.04 | 11.74 | 14.43 | 15.32 |
| port block 8 | 11.52 | 14.32 | 14.60 | 13.99 |
| Python server, its defaults | 7.28 | 20.48 | 16.83 | 19.78 |
| Python server, `--generation-mode ar` | 13.62 | 17.59 | 16.90 | 18.70 |
| Python in-process stock `generate_ar` | 25.05 | 28.37 | 30.73 | 28.87 |

**Head to head, short prompt, tokens a second.**

| comparison | port | Python | port as % of Python |
|---|---:|---:|---:|
| one-token vs Python's AR | 51.4 | 73.4 | **69.9%** |
| block 8 vs Python's default | 86.8 | 137.5 | **63.2%** |
| MTP3 vs Python's default | 76.7 | 137.5 | 55.8% |

Acceptance on the short prompt: MTP3 0.489, block 8 0.335. Python's default arm reaches 137.5 here
against 109.7 at `ea7e34f0` on the Quality pack, so the yardstick has not moved — the port's
one-token arm is 66.28–67.86 tok/s at §5h's measurement, and this server-level run puts it at 51.4
on the Speed pack, which is the number that matters because it is the pack in service.

**Time to first token, seconds.**

| arm | 2K cold | 8K | 22.5K | 2K warm-hit |
|---|---:|---:|---:|---:|
| port one-token | 0.70 | 2.05 | 5.94 | **0.04** |
| port MTP3 | 0.72 | 2.22 | 6.94 | 0.03 |
| port block 8 | 0.70 | 2.39 | 6.53 | 0.03 |
| Python server, defaults | 0.47 | 2.12 | 5.45 | 0.52 |
| Python server, AR | 0.48 | 1.61 | 4.86 | 0.48 |

Cold prefill is 1.35–1.46× Python's at 2K and 1.13–1.35× at 22.5K. The warm-hit column favours the
port by 12–16×, **but it is not yet a like-for-like measurement**: the driver starts Python with
`--ssd-session-cache off` while the port ran its own defaults, so part of that ratio is configuration.
It needs a matched bank arm before it is recorded as a win.

**Losslessness holds at server level on this pack.** Across all 10 prompts, each of the three Rust
variants returned one identical `text_sha` per prompt — AR, MTP depth 3 and block width 8 agree on
every response, 10 of 10 prompts. §5b's condition is met end to end on `lut4_lm` experts, not only
through `reference.py`.

**The one cell I do not trust.** Python's default arm measures 20.48 ms a token at 2K against 7.28 at
short and 16.83 at 8K — non-monotonic, and the same shape appeared in the 2-round cut of this run
(25.84). Either the server switches a lane at that length or the first send of the length absorbs a
cost the others do not. It is excluded from every ratio above; the 8K and 22.5K cells are used
instead. It is worth one targeted look because it is Python, not the port.

**Consequence for the gap list.** The deficit here is 6.9 ms a token at one-token against Python's
own AR arm, and Python's advantage grows with its speculative default. Neither is explained by
drafting quality — acceptance is the port's own. The unported fused LUT4 lanes (§5d, step 6 and
"Production's chain, later") are the leading candidate for the MoE share and are inventory-graded at
~500–700 lines for PAIR and ~150–250 for OUT_H32, both claimed bit-identical to the stock chain and
therefore gateable on fixtures alone.

### Sampled traffic drafts, and the paired lane's price (MP-M5, 2026-12-19)

Driver `scripts/bench/qwen4_port/sampled_spec_arm.py`, binary sha256
`8ee68d72c2eeca2e` built at `30dfa84e`+`a15fc545`, pack
`Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed` (the pack production serves),
port `--block-width 4`, 256 output tokens, 3 rounds, order rotated per round,
`MTPLX_MEMORY_LIMIT_BYTES` 41 GiB. One `m5-model-load` window, production evicted
under the standing grant and restored after (`ok: true`, block-drafter). Load
5.8–7.1 across the requests; the user accepted this as the machine's ambient
baseline rather than a quiet window.

**Every arm was read back from `/health` before it was timed**, and all twelve
agreed with their labels: `generation_mode: block-drafter`, `block_width: 4`,
`sampled_speculation` true only for `spec_on`/`spec_pair`. `draft_temperature`
reported 1.0. That is why the table can be read as an arm effect and not a
configuration accident.

Decode, ms a token (median of 3 rounds):

| arm | greedy | sampled | drafted | accepted | tokens a round |
|---|---:|---:|---:|---:|---:|
| `ar_only` (speculation off) | 11.459 | **19.308** | — | — | — |
| `ar_pair` (`MTPLX_FUSED_GATE_UP=1`) | 10.508 | 18.202 | — | — | — |
| `spec_on` (`--sampled-speculation`) | 11.164 | **12.946** | 336 | 142 (42.3%) | 2.25 |
| `spec_pair` (both) | 10.516 | **12.287** | 336 | 142 (42.3%) | 2.25 |

- **Hot spot 4 was the largest served gap and it is now closed by half.** Sampled
  traffic — what production actually receives, at `--temperature 1.0 --top-p 0.95
  --top-k 20` — goes 19.308 → 12.287 ms a token, **+57.1%**, because
  `Handle::mode` had been sending every non-greedy request to one-token decoding.
- **The paired LUT4 lane is numerically inert and materially faster.** 11.459 →
  10.508 ms a token greedy, **+9.1%**, from one fewer launch per routed expert
  pair. That reconciles with §5d's verdict rather than contradicting it: PAIR
  changes no token (0 of 3 against the arm it replaced) and changes the clock by
  9%. `ar_pair`'s sampled row is 18.202 against `ar_only`'s 19.308, the same gain
  on the un-drafted lane.
- Both gains compose: speculation and pairing are orthogonal switches, and the
  combined arm is the fastest in every column.

**The yardstick, measured the same day against the live production serve** with
the same client and the same prompt: Python's sampled send is **6.863 ms a token**
(145.8 tok/s decoding) at 47.2% acceptance and 2.51 tokens a round, its greedy send
6.973. So the port's best arm, at 12.287 ms a token, is still **1.79× behind
Python on served traffic**.

What that rules out and what it leaves. The gap is no longer the missing lane, and
it is no longer drafting quality — the port's acceptance (42.3%) and tokens a
round (2.25) are close to Python's (47.2%, 2.51). It is now concentrated in the
per-token cost of the trunk itself: the port's one-token decode is 19.3 ms where
Python's AR is 13.5–15.8 ms (item 13). PAIR bought the MoE's gate/up launch back;
the remaining candidates from §5's list that have not been ported are the row-stable
verify in one launch per op (row 20, worth 3.5–4.5 ms a token on the drafted path)
and the decode buffer rule inside the round (item 14, worth 1–2%).

**Correction, recorded against myself.** The first version of this driver reported
`accept=None` for every arm and I nearly wrote the number off as unavailable. The
port does report the counters — under `server_timings.draft_n` and
`draft_n_accepted`, not in `mtplx_stats` where the Python arm puts them. That
asymmetry is the same one the memory on the Python server arm warns about; a driver
that reads one name silently loses the other side's evidence.

**Two bugs the window caught that no unit test could.** `Sampler::row_distributions`
called `as_slice` on the non-contiguous result of slicing an `argpartition`, which
panics inside mlx-rs and kills the engine thread — the server kept its socket and
answered every later request with "the engine dropped the request", with no exit
code and no client-visible cause. Seven chain-law tests, all green, could not see
it: the failure is in the device-to-host bridge, not the arithmetic. And the
driver's own readiness loop treated connection-refused during the pack load as
fatal, so the first window produced twelve errors and no numbers.

### The sampled lane's KL gate passes (MP-M5, 2026-12-19)

`mtplx-rs kl --gate chain`, binary sha256 `6bec2113a760ff23`, pack
`Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed`, prompts
`rust/tools/parity/encode-ref.json` (10 real conversation cases, 25–102 prompt
tokens), 48 decode steps a case, 100,000 replays a step. One `m5-model-load`
window; production evicted under the standing grant and restored after
(`ok: true`, block-drafter, turbo MTP).

The statistic is per step: the target's own processed distribution `p`
(`Sampler::row_distributions`, the served law) against the **empirical marginal of
the chain round replayed 100,000 times** — draw the draft token from the real
drafter row `q`, keep it with the port's `acceptance_probability`, otherwise draw
the port's `residual_distribution`. Pearson over the union of the two supports,
plus KL.

| pass | atoms (median) | informative steps | observed KL mean | noise expectation | ratio | smallest p |
|---|---:|---:|---:|---:|---:|---:|
| production 1.0 / 0.95 / 20 | 1 | 116 / 480 (24%) | 2.91e-5 | 3.11e-5 | 0.94 | **0.582** |
| probe 2.0 / 0.99 / 100 | 100 | 473 / 480 (99%) | 4.96e-4 | 4.93e-4 | **1.006** | **0.725** |

**The probe is the load-bearing one, and it was added because the first pass
deserved the objection.** At production's settings the target collapses to a
single token at 292 of 480 steps — median one atom, median top-1 mass 1.000. A
one-hot row passes under *any* rule, so 61% of that run carried no power. Raising
temperature and top-k puts the target's mass across ~100 tokens on 473 of 480
steps, and there the observed KL is **1.006× the pure-sampling-noise expectation**
for that atom count and trial size. There is no residual deviation left to
explain: the disagreement between the arms is exactly the noise 100,000 correct
draws must have. The reject path was genuinely exercised — 429 of 480 probe steps
had an accept ratio below 0.999.

Why this is not circular. The chain's first-token marginal is algebraically
`min(p,q) + max(p-q,0) = p`, so computing it closed-form would compare the port
against itself — the `paired == apart` mistake. The reference here is `p` itself,
which reaches the comparison without passing through the accept ratio or the
residual, and the alternative comes from actually drawing.

Why the instrument can fail at all. `kl::tests::the_statistic_fires_on_a_round_that_is_wrong`
replays two wrong lanes against the same pair — one that always keeps the draft,
one that resamples the target instead of the residual — and both are rejected at
p < 1e-12, while the correct round passes. The gate's tail is checked against
published critical values (`df 5` at 11.070 gives 0.0500) and `lgamma` against
known values.

**What it does not cover.** The reference is the port's own one-token arm, so this
gate cannot see a wrong sampling *law* — that is PR #18's golden against
`mtplx.sampling`'s job, and it is green. A head-to-head natural-text KL against
Python's served sampled lane has not been run. That, plus the 1.79× throughput gap
above, is what still stands between this lane and a default-on flip.

### The head-to-head KL against Python's sampled lane fails, and it is not the chain (MP-M5, 2026-12-19)

PR #21's gate scored the drafted lane against the port's own one-token arm, so by
construction it could not see a wrong sampling law or a logits difference. This is
the other half: the port's served distribution against **Python's served
distribution**, measured as draws.

`scripts/bench/qwen4_port/h2h_sample_kl.py` + `h2h_table.py`. Binary
`af3975bee1a6274f`, pack `…Optimized-Speed`. Four prompts × 600 draws × five arms,
`temperature 1.0 / top_p 0.95 / top_k 20`, and — after the pilot below —
`enable_thinking: false`. Position 0 of the answer.

Why position 0: both runtimes are handed the same prompt, so the first answer token
is teacher-forced without any invented shared history. It also means this test
**cannot** implicate the speculation, which begins after it — see the control.

**Pilot finding that shaped the run.** With the reasoning channel on, production's
first token is `"The"` at every seed and every temperature, and the following ten
tokens are boilerplate that repeats inside a shared prefix. A gate run there would
have compared two one-hot rows and passed for nothing — the same power problem
#21 hit from the other direction. Turning thinking off puts real mass on 6–20
distinct atoms, so that is what the run used.

Pairwise chi-square p-values, n=600 each (1.000 = the two histograms are identical):

| prompt | python ↔ py_stable | python ↔ py_nofused | python ↔ rust_ar | rust_ar ↔ rust_chain |
|---|---:|---:|---:|---:|
| guess | 1.000 | 8.3e-41 | 7.4e-55 | 1.000 |
| colour | 1.000 | 1.000 | **3.1e-113** | 1.000 |
| recommend | 1.000 | 1.000 | **1.5e-50** | 1.000 |
| opposite | 1.000 | 1.000 | **1.6e-26** | 1.000 |

**The port does not match Python's served first-token distribution**, on all four
prompts, at KL 0.19–0.93 nats (6–36× the resampling noise floor).

What the run eliminates, each by measurement rather than argument:

- **Not the speculative lane.** `rust_ar` and `rust_chain` are *exactly* identical on
  every prompt (chi² = 0.0). Position 0 is the prefill step's, so it never enters a
  draft round — the port is the same program there with the switch on or off.
- **Not the prompt.** All four prompts encode to elementwise-identical ids on both
  runtimes (27/30/32/39 ids, checked through `reference.py::_encode` against
  `mtplx-rs encode`).
- **Not Python's profile or the two fused lanes.** `python` ↔ `py_stable` is 1.000
  on every prompt, and `py_nofused` (with `MTPLX_FUSED_GATE_UP=0`,
  `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0`) is 1.000 on three of four. Python's three
  arms agree with each other; the port agrees with none of them.
- **Not the sampler law in isolation.** #18's golden still passes 143/143 against
  `apply_top_p_top_k`, ids exact.

The shape of the difference is the informative part: **every arm shares the same
argmax on every prompt** (`##`, `That`, `It`, `The` — the port puts 0.80/0.52/0.24/0.59
where Python puts 0.38/0.29/0.25/0.74), and the port is systematically **sharper**.
Same winner, less spread. That is what a small difference in the logit surface looks
like after a softmax at temperature 1.0, and it is exactly what an argmax-based parity
gate cannot see: §5d's "3 of 3 identical" compared token streams, and an argmax is
insensitive to the probabilities around it.

**Cause not identified — do not repeat a guess.** "Sharper with the same argmax" fits
a logits difference, but it also fits a shaping difference in how each runtime maps
its top-k onto the nucleus, and the two have different fixes. What separates them is
already in the repo: `mtplx-rs parity --trace` and `reference.py --trace` on the same
cases through `rust/tools/parity/compare_kl.py`, which compares the per-step
distributions rather than the emitted tokens. If that KL is nonzero, the logits
differ and the sampled gap is a downstream symptom of §5d's fused-lane numerics; if
it is zero, the divergence is in the port's sampling path and #18's golden is not
covering the code the server runs.

Limits of this run, stated: position 0 only, so it is a marginal over one row and
not a sequence-level claim. Atoms are rendered text, not ids, so two ids that
render alike read as agreement — that biases the arms *together*, which makes the
observed divergence conservative. n=600, so cells below ~1% are noise. And ambient
load was 4.2–7.2 across the phases rather than a quiet window.

### Trace-level KL: the logits differ, not the sampler — and it is not the fused lanes (MP-M5, 2026-12-19)

The test the h2h run named. `reference.py --trace` and `mtplx-rs parity --trace` on the
same prompt ids, compared by `rust/tools/parity/compare_kl.py`: each step's top-5 ids,
their float32 logits and the row's `logsumexp`, so the comparison contains no sampler at
all. Four h2h prompts, 24 greedy steps. Binary `af3975bee1a6274f`.

**The 2×2 first, because it decided most of this.**

| python | port | mean KL | identical |
|---|---|---:|---|
| stock.env | stock.env | 2.581e-07 | 4/4 |
| stock.env | bare | **2.581e-07** | 4/4 |
| bare | stock.env | 3.438e-02 | 1/4 |
| bare | bare | 3.438e-02 | 1/4 |

The KL tracks **Python's environment only**. The port's traces are identical with and
without `stock.env` sourced — it does not read those 49 variables. So §5d's protocol,
described as "stock.env sourced on both sides", is in fact one-sided: it pins Python and
leaves the port at its defaults. Worth stating plainly, because every parity figure in
this repo rests on that asymmetry, and it is a definition rather than a defect — the
port's defaults happen to be the stock program.

**Then the probe that refuted my own hypothesis.**

| python configuration | mean KL vs port | identical |
|---|---:|---|
| bare (production's own config) | 3.438e-02 | 1/4 |
| bare + only the two fused lanes off | **1.089e-01** | 0/4 |
| stock.env minus the fused pins | 4.558e-03 | 4/4 |
| stock.env (all 49) | 2.581e-07 | 4/4 |

- Turning the fused lanes off **from a bare baseline makes the divergence worse**,
  3.4e-02 → 1.1e-01. §5d's fused-lane numerics do **not** explain this gap.
- Within the stock configuration the fused pins do matter — removing them lifts
  2.581e-07 → 4.558e-03 — so they account for roughly **13%** of the total gap.
- The other **~87% comes from the remaining ~46 variables** in stock.env, i.e. from
  Python's ordinary numerics choices (compute mode, kernel routing, quantisation
  defaults), none of which is production's 7-variable list — that list was bisected
  first and moved the KL by exactly nothing (every probe returned 2.581e-07).

**Answer to the open question.** The logit surface differs, so the sampled divergence in
PR #22 is a downstream symptom, **not** a defect in the port's sampling path: with
Python pinned to stock, mean KL is 2.58e-07 and 4/4 greedy streams are identical, which
is float32 agreement. #18's golden and the server's sampling path are both exonerated.

**What the port actually is, numerically.** A faithful reproduction of MTPLX's *stock*
numerical program. Production does not run that program: it runs one whose logits differ
by 3.4e-02 nats, and that difference — not a Rust bug — is what makes the port's sampled
output differ from what :8003 answers. The cutover decision therefore is not "fix the
port's sampler"; it is deciding **which Python the port must match** — the stock reference
(already matched to 1e-7) or production's tuned lane (not reproduced, by ~90% ordinary
numerics knobs plus ~10% fused lanes).

Two dead ends worth recording so they are not retried: bisecting production's 7 variables
against a stock.env-sourced baseline is vacuous (the baseline already dominates), and the
first version of that bisect reported exactly the baseline value for all seven probes,
which is the tell that the wrong axis was being measured.

### Five lanes carry the whole gap, and row 20 was already landed (MP-M5, 2026-12-19)

The bisect the previous section left open, done. `rust/tools/parity/kl_bisect.py` probes
every name `stock.env` pins, one process per configuration, and decides "does this lane
change anything" by **exact equality of a digest over the model's numbers** -- token ids,
each step's top-5 ids/logits/logsumexp, every forward row. No threshold is chosen and no
tolerance is involved, which is the only way an attribution over 49 variables stays honest.

**One process per configuration is the measurement, not a precaution.** `MTPLX_FUSED_GATE_UP`
is consulted inside `_fuse_gate_up_sanitize` (`mtplx/models/qwen4_exp.py:5494`), which swaps
the modules themselves while the weights load. A flip after `mtplx.runtime.load` returns is
ignored, so a single-process sweep would report exactly those lanes inert.

**Why a slice.** `slice_pack.py --layers 4` gives a 3.2 GiB pack carrying every layer kind --
GDN, the PLE layer, full attention, MoE -- that loads beside production in seconds. No window,
no eviction, and a configuration costs 4 s instead of 90 s. **What that buys and what it costs:**
the same 44-lane difference measures 2.09e-07 on 4 layers against 3.438e-02 on the 40-layer pack,
so a shallow pack *detects* a lane and cannot *rank* one. That was established before any
conclusion was drawn from it, by re-running the known 2x2 on the slice and watching the bare cell
fail to reproduce.

**Two arms, because one prompt length hides lanes.** The first census ran the four h2h prompts
(~10 tokens) and found three movers. Re-run on prompts of 8,101 and 2,721 tokens -- past the
2,048 prefill-chunk width and past the QSA sparse threshold -- it found two more. `MTPLX_GDN_WIDE_RECURRENCE`
and `MTPLX_GDN_CHUNKED_WY_NAX` are bit-identical to bare on a short prompt and move the numbers
on a long one. A short-prompt-only census under-reports.

| configuration | short-arm digest | vs |
|---|---|---|
| bare Python | `f6b72d1485e9a2a9` | |
| all 49 pins | `1f95a1c14b4f585c` | |
| **only the 5 movers off** | `1f95a1c14b4f585c` | **identical to all 49** |
| **only the other 44 off** | `f6b72d1485e9a2a9` | **identical to bare** |

On the short arm the attribution is therefore complete and closed: five variables account for
100% of the difference and forty-four account for exactly nothing, in both directions, by digest
equality. `compare_kl` independently gives those five 4-of-4 identical streams and mean KL
**exactly 0.000e+00** over 96 steps against the stock arm, and **4.9e-17** against the port.

The union of movers, with where each one lives:

| variable | what it is | short | long |
|---|---|---|---|
| `MTPLX_QWEN4_MOE_COALESCED` | `moe_grouped_verify`: reads each unique active expert once across M in [2,16] rows, 1.32-1.38x on the MoE | moves | moves |
| `MTPLX_FUSED_GATE_UP` | sanitize-time gate+up fusion | moves | moves |
| `MTPLX_GDN_CHUNKED_WY_NAX` | chunked-WY GDN recurrence on NAX | inert | **moves** |
| `MTPLX_GDN_WIDE_RECURRENCE` | wide GDN recurrence kernel | inert | **moves** |
| `MTPLX_FUSED_QSA_QKV` | sanitize-time QSA q/k/v fusion | moves | inert |

**Two limits that the design cannot cross, stated rather than smoothed.** On the long arm the
5-lane union is *not* digest-identical to all 49, while the other 44 are still inert as a group:
some pin among the 44 changes numbers only in combination with a mover. It is unattributed, and
the window's `rest` probe is the instrument that tests whether it survives to the full 40 layers. And no
slice can reach the verify path at all: the block drafter's taps sit at layers 19-35, so
`check_target` refuses with "tap layers [19, 23, 27, 31, 35] exceed target layer count 4". Every
`*_VERIFY_*` pin is therefore still unexercised, which matters because production serves
block-drafted traffic.

**A correction, against a note I wrote earlier today.** The previous section lists "the row-stable
verify in one launch per op (row 20, worth 3.5-4.5 ms a token on the drafted path)" among what has
*not* been ported. That is wrong. Row 20's three parts landed on `cc06420d`, which `git
merge-base --is-ancestor` confirms is an ancestor of `origin/main`: quantized projections
(`mtplx-mlx/src/row_stable.rs`, 931 lines), dense projections (`dense_rows.rs`) and grouped verify
attention (`mtplx-qwen4/src/attention.rs`), each behind a `switch_on` helper that **defaults true**
(`mtplx-engine/src/lib.rs:505`). The guard is installed at `mtplx-engine/src/block.rs:154`, inside
`block_forward`, which since PR #19 is the function *both* the greedy and the sampled chain round
call -- so the drafted path has it. `compare_dumps`-class measurement of the round is the next step
instead of a port: `verify_class_timing` already refuses to report a timing unless the kernels
actually ran (it asserts `kernel_calls` rose and `row_fallbacks` and `proofs_failed` did not), so it
answers whether row-stable engages on the Speed pack's shapes rather than assuming it from config.

**And a trap this tool caught in itself.** The first digest covered every recorded field, and
`MTPLX_SUSTAINED_PREFILL` -- which makes the prefill forwards skip logits nothing reads -- flipped
`prefill_logit_forwards` from 1 to 0. Numerically the run was unchanged: mean KL exactly 0.0 over 96
steps, 4-of-4 identical. A single digest would have reported a bookkeeping counter as a numerics
change, which is the precise error this whole exercise exists to avoid. `fingerprints()` therefore
returns two digests and only the numbers one decides `moved`; a `mean_kl` of `None` now means "no
comparable step" rather than "no divergence", because reporting an empty comparison as a zero is how
a gate passes on degenerate data.

### The attribution closes on short prompts and does not close on the served arm (MP-M5, 2026-12-19)

`fullpack_attribution_window.sh` re-ran the census on the 40-layer Optimized-Speed pack in three
arms, production evicted once, every configuration its own process. Detection is digest equality
over the model's numbers; the reference is the port's own `parity --trace`.

| arm | 5 known lanes off == all 49 pins | other 44 off == bare | verdict |
|---|---|---|---|
| `ar-short` (4 h2h prompts, 24 steps) | **True** (`f5ad87f2e272c357`) | **True** (`c8a8ac8fc4e7c56a`) | **attribution complete** |
| `ar-long` (8,101 and 2,721 tokens, 8 steps) | False | **True** | five sufficient but not necessary: an interaction |
| `block4` (block-drafter width 4, 16 steps) | False | **False** | unresolved, and this is the served arm |

Per-arm movers at full depth:

| variable | ar-short | ar-long | block4 |
|---|---|---|---|
| `MTPLX_QWEN4_MOE_COALESCED` | 1.960e-02 | 6.448e-04 | moves |
| `MTPLX_FUSED_GATE_UP` | 1.805e-02 | 6.448e-04 | moves |
| `MTPLX_FUSED_QSA_QKV` | **5.655e-02** | inert | moves |
| `MTPLX_GDN_CHUNKED_WY_NAX` | inert | **3.885e-02** | inert |
| `MTPLX_GDN_WIDE_RECURRENCE` | inert | 7.313e-03 | inert |

The short-prompt ordering is worth stating plainly because it is the opposite of the intuition:
`MTPLX_FUSED_QSA_QKV` alone carries **5.655e-02**, more than the whole five-lane group on the long
arm. A QSA q/k/v weight fusion that nobody would guess at dominates the short-prompt logit gap,
while the two GDN recurrence lanes -- the ones the parity README calls the port's own phase 5 items
1 and 2 -- carry nothing there and 3.9e-02 at 8K. **There is no single "the" lever; the answer is a
function of prompt length and of which decoding arm runs.**

**Three corrections, two of them to text I wrote earlier the same day.**

1. *Production's environment does overlap `stock.env`.* The previous section says production sets
   seven `MTPLX_*` variables, "none of them in it". Wrong: the window captured
   `MTPLX_PLE_GPU=0` from the live serve's environment before evicting it, and that name is
   `stock.env`'s tenth line. It happens not to matter -- `MTPLX_PLE_GPU` probes inert on all three
   arms -- but the claim was false and the capture-before-eviction step is what caught it.
2. *The pack has 40 layers, not 48.* `config.json` `num_hidden_layers = 40`, attention every fourth
   layer, which is the 10 full-attention / 30 GDN split the optimization plan already carries.
3. *`num_experts = 256`, `num_experts_per_tok = 8`, `moe_intermediate_size = 512`,
   `vocab_size = 248,320`, drafter `block_size = 8`* -- read from the pack rather than from memory.

**The ~1e-7 agreement holds only on short prompts, and that is a new limit.** The window recorded
the stock cell for each arm instead of carrying a number forward:

| arm | python stock vs port |
|---|---|
| `ar-short` | 4 of 4 identical, 76 steps, mean KL **2.581e-07**, top-1 1.0000 |
| `ar-long` | 2 of 2 identical, 16 steps, mean KL **1.709e-02**, max 1.592e-01, top-1 1.0000 |

The `ar-short` cell reproduces the recorded figure exactly, which is the control that says the
instrument still works. The `ar-long` cell does not: **greedy tokens and top-1 agreement are
perfect while the distributions are 1.7e-02 nats apart.** Every parity claim of "identical at 4K,
8K and 22K" in this plan is token parity, scored on the greedy arm, and it is silent about the
sampled distribution at those lengths. Since the reason to prefer the port's sampler is that it
distributes like Python's, this is the number that bears on the cutover, and it was never measured
before. It is also consistent with the head-to-head failure in the section above it, and it is
*not* explained by the five lanes -- those are pinned off on both sides in this cell.

**The throughput comparison was not like-for-like.** The 1.79x figure pits the port at
`--block-width 4` against the live production serve. Production sets no `MTPLX_BLOCK_DRAFT_WIDTH`,
and on M5+ NAX a lossless greedy drafter stays at `M = block_size` -- which is 8 for this pack --
so the two sides were drafting different widths. Given that the port's marginal verify row appears
several times Python's, a narrower block is plausibly the port's best answer and a wider one
Python's, which means the ratio measures an arm choice as much as an engine. `width_sweep_window.sh`
sweeps the port at widths 2, 3, 4, 6 and 8 with every arm read back from `/health`, and adds a
width-8 greedy arm to separate a slow trunk row from a slow chain path.

**What was ruled out, by measurement rather than by argument.** Row-stable is not silently falling
back: `verify_class_timing` on the Speed pack's shapes reports `kernel_calls +300, row_fallbacks +0,
proofs_failed +0` at rows 4 and 8, and it errors rather than reporting a timing when the kernels do
not run. `MTPLX_QMM_PAD16` is not the missed win either -- its own source says row-stable forwards
never reach it, so it cannot affect the drafted path, and it pads only at 6 or more rows.

### Production drafts adaptively over 4 and 8, not a static M=8 (MP-M5, 2026-12-19)

The section above says production "stays at `M = block_size`, which is 8". That is wrong in its
specifics, and the correction makes the arm mismatch larger rather than smaller. Computed by
calling `mtplx.block_draft.depth.depth_policy_summary(8)` under production's own environment
(no `MTPLX_BLOCK_DRAFT_WIDTH`, no `MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH`):

```
block_size: 8,  default_linear_width: 4,  max_width: 16,
candidates: [4, 8],  mode: "adaptive",  engaged: true,
candidate_source: "default",  adaptive_width_env: false
```

`adaptive_width_env` is **false** -- `adaptive_width_enabled()` returns False when the variable is
unset (`depth.py:149-163`) -- yet the policy is still adaptive, because `_resolve_depth_candidates_with_source`
ends in the built-in branch `if cap == 8 and lo == 4: return (4, 8), "default"` (`depth.py:284-286`)
with `DEFAULT_MIN_WIDTH = 4` and `DEFAULT_MAX_WIDTH = 16`. So production **probes widths 4 and 8 and
selects per context bucket on an acceptance EMA**, and `serve_loop.py:7622` logs this summary at
startup. The consequence stands and is stronger than claimed: a port pinned at `--block-width 4` is
measured against a server that leaves 4 whenever 8 wins, so the 1.79x is partly an arm choice -- but
the right matched comparison is "port at its best width" against "production adaptive", not "port at 4"
against "production at 8". `width_sweep_window.sh` sweeps 2, 3, 4, 6 and 8 to find the port's optimum.

**The traffic production actually serves is long-context, which moves the numerics question.** The
same log window shows requests of 116,508 / 122,895 / 118,023 prompt tokens at 146.8, 120.0 and
146.0 decode tok/s (`end_to_end_tok_s` 88.1 / 59.2 / 140.1). On the census that is the *long* arm, and
the long arm is where `MTPLX_GDN_CHUNKED_WY_NAX` carries 3.885e-02 while `MTPLX_FUSED_QSA_QKV` -- the
short arm's largest single contributor at 5.655e-02 -- is inert. It is also the arm where the port and
the stock arm sit **1.709e-02** apart with identical greedy tokens. So the cutover risk concentrates on
exactly the traffic shape production serves, and the short-prompt attribution that closed cleanly is not
the arm that decides it.

### Width 6 is the port's best drafting width, and the row cost is MoE at short context and attention at long (MP-M5, 2026-12-19)

Two measurements, both on the full Optimized-Speed pack, production evicted once and restored.

**`verify_class_timing`, rows 2/4/8/16, histories 128 and 2048, 25 rounds, `test result: ok`.**
Row-stable engaged at full depth: `kernel_calls +14550, row_fallbacks +0, proofs_failed +0` in
every block, with `RowStableKernels { quantized: Qproduct, dense: true, attention: true }`. Marginal
milliseconds **per extra verify row**, taken from the per-class medians:

| class | ms/row @ h=128 | ms/row @ h=2048 | share of a 16-row round @ h=128 |
|---|---|---|---|
| `moe` | **0.861** | 0.940 | 23.194 ms (`moe_routed` alone 18.448) |
| `attention` | 0.265 | **1.224** | 5.020 ms |
| `gdn` | 0.250 | 0.268 | 6.883 ms |
| `ple_hyper` | 0.157 | 0.176 | 4.901 ms |
| `head` | 0.106 | 0.111 | 2.622 ms |
| **whole** | **1.748** | **2.536** | 45.719 ms |

Two different bottlenecks, split by context length:

- **Short context is MoE-bound.** `moe` is 11.139 ms of a 21.242 ms round at **two rows** — 52% of
  the round before any drafting happens — and 8.579 of that is `moe_routed`. It scales with rows
  because each extra row routes to experts the round has not already loaded. That is precisely what
  `MTPLX_QWEN4_MOE_COALESCED` buys in Python ("reads each unique active expert weight ONCE across M
  in [2,16] rows", 1.32-1.38x on the MoE), and it is the block-arm census's top mover.
- **Long context is attention-bound, and steeply.** `attention` goes 1.598 → 18.736 ms from 2 to 16
  rows at only 2,048 tokens of history: **1.224 ms per extra row, 4.6x its short-context slope.**
  Every verify row re-reads the whole KV. Production's served requests in the log are 116,508-122,895
  prompt tokens, so at that shape attention per row is orders above these numbers and wide drafting
  is plausibly *negative*. The port has no width policy — `--block-width` is a constant — while
  production probes [4, 8] per context bucket. **Matching production's served behaviour needs an
  adaptive width, not a faster kernel.**

**`width_sweep_window.sh`, seven arms x six rounds, sampled and greedy.** Medians, arm order rotated,
each arm's width read back from `/health`:

| width | greedy ms/token | sampled ms/token | acceptance |
|---|---|---|---|
| 2 | 14.451 | 14.621 | 0.783 |
| 3 | 11.774 | 12.452 | 0.581 |
| 4 | 10.992 | 13.095 | 0.423 |
| **6** | **10.617** | **11.696** | 0.372 |
| 8 | 12.625 | 13.396 | 0.235 |
| 8, chain off | 11.252 | **18.396** | – |

**My arm-mismatch hypothesis is refuted.** I argued the 1.79x might be port-at-4 against
production-at-8. It isn't: the port's own best width is **6**, and that buys 12.287 → 11.696 ms/token,
**4.8%**, leaving **1.70x** against Python's 6.863. The deficit is real and lives in the trunk.

Two things the table does establish:

- **Drafting sampled traffic works.** With the chain off, sampled traffic decodes at 18.396 ms/token;
  at width 6 the chain path gives 11.696 — a **36% gain** on the served class. PR #19/#20's chain
  speculation is carrying its cost.
- **The chain itself costs ~1.08 ms/token** (10.617 greedy → 11.696 sampled at width 6, 10.2%), which
  is a bounded and addressable item: the per-round `row_distributions` device-to-host reads.

**Power of the sweep, stated.** 14 of 42 rounds were voided by the driver's own load gate and 4 arms
failed (`ar-only` reports `generation_mode 'ar'`, which the driver rejects as "not a drafting mode" --
an unusable arm, not a measured result), so each figure is a median of **n=4** taken right after the
timing window and a production restart. Direction is trustworthy; the decimals are not. Re-run on a
quiet machine before quoting it as a gate.

### A live probe of production corrects three things, and the two timing instruments disagree (MP-M5, 2026-12-19)

One sampled request against the running serve (`max_tokens 96`, ~20-token prompt), read from
`mtplx_stats` -- evidence in `results/live-probe/production-sampled-stats.json`.

1. **Production does serve M=8 here, measured rather than inferred.** `block_draft_width = 8` with
   `verify_width_counts = {"8": 35, "4": 9}` -- 35 of 44 rounds drafted 8. The resolver's
   `default_linear_width: 4` describes the linear fallback, not what the adaptive probe chose, so the
   earlier reading of it as "M=4" was the wrong inference and the port's `serve --help` was right.
2. **`sampled_draft_chain_status = off`, `sampled_draft_chain_rounds = 0`.** This is not a
   not-requested case: `sampled_draft_chain` is in `launch_cuts.DEFAULT_ON` *and* in
   `ADMITTED_BEYOND_A` as class B, so `requested()` returns True by default. A routing blocker would
   have written `"declined:<blockers>"` instead, so the claim never ran. The documented fallback at
   `generation.py:19962-19964` is "the stock serial reader runs". **Unverified consequence:** if
   production is not chain-rejecting sampled drafts, its sampled stream is not drawn from the target
   distribution while the port's (PR #19) is, which would make the head-to-head divergence a
   difference of laws rather than a port defect. Naming the blocker is the next step; I am not
   claiming the conclusion.
3. **The recorded acceptance figures need a definition.** This request: 53 accepted of 272 drafted =
   **19.5%** overall, but depth-0 is 22/44 = **50.0%**. The plan's "Python 47.2%" matches the depth-0
   definition, not accepted/drafted, and the committed `sampled-spec-8ee68d72.json` carries
   `acceptance_median: null` with empty stats -- that run predates the counter fix, so 47.2% has no
   committed JSON behind it. Any future acceptance comparison has to say which ratio it means.

**And the two timing instruments do not agree, so the class shares above are ordinal only.**
`verify_class_timing` is internally consistent -- `whole` 21.242 ms at 2 rows against a class sum of
19.651 -- and it restores the cache before each item, so it is not a growing-KV artifact. But its
per-row slope (1.367 ms) implies a 1-row forward near **19.9 ms**, while the served greedy one-token
arm measures **10.508 ms** on the same pack. A ~1.9x gap. `moe` alone reads 11.139 ms there, which is
*more than the whole served forward*, so at least one of the two is wrong. Until that is settled I am
not entitled to say "MoE is 52% of the round"; the row **slopes** and the ordering stand, the
percentages do not. The quiet re-run therefore measures both in one window: a `--block-width 0` served
AR on the same binary and pack beside the rows 2/4/8/16 blocks.

**One sentence in this plan is misleading and I wrote it today.** "The port's one-token decode is
19.3 ms where Python's AR is 13.5-15.8 ms" uses `ar_only`'s **sampled** row (19.308). The port's
one-token **greedy** decode is 10.508 -- *faster* than Python's AR. The honest statement is that the
port's undrafted sampled draw costs about 8.8 ms more than its undrafted greedy draw (10.508 to
19.308), and that drafting recovers most of it (18.396 to 11.696 at width 6).

### The gap decomposes, and the ledger closes at 1.70x (MP-M5, 2026-12-19)

The ~2x instrument disagreement is resolved, and resolving it required correcting an arm label.

**`ar_only` was never autoregressive.** Its own `/health` read-back in the committed
`sampled-spec-8ee68d72.json` says `generation_mode: "block-drafter"`, `block_width: 4`,
`sampled_speculation: false`. `sampled_speculation` gates only the *sampled* class; greedy drafts
whenever a drafter is loaded (the `Handle::mode` gate). So 11.459 and 10.508 ms/token were **drafted
greedy rates at width 4**, not one-token decodes. Ironically `sampled_spec_arm.py` refuses an arm whose
health reports `generation_mode: 'ar'` as "not a drafting mode" while accepting one *named* `ar_only`
that is not AR -- the driver verifies the width but not the label.

**Three independent measurements of a genuine single forward now agree:**

| source | one-row cost |
|---|---|
| `mtplx-rs parity --block-width 0`, greedy, 4 cases | 20.8-25.0 ms/token (0.1 s quantization) |
| `verify_class_timing`, implied by the per-row slope | 19.9 ms |
| served `ar_only` **sampled** (chain off, so truly 1 row) | 19.308 ms/token |

Class timing reproduced to within 1% on the second run (21.098 vs 21.242; 45.533 vs 45.719 ms), so the
harness is stable. And `10.508 x 2.25 tokens/round = 23.64 ms/round` against class timing's 4-row round
of **24.013 ms** -- the served drafted rate and the isolated forward agree once the label is fixed.

**Python's 13.5-15.8 ms AR is a true one-row rate**, so the port's trunk forward is ~1.4x slower, not
faster as the previous section implied.

**The ledger.** Port best 11.696 ms/token sampled against Python's 6.863 is **1.70x**, and it now
factors into three measured components whose product matches the measurement:

| component | ratio | evidence |
|---|---|---|
| trunk cost per forward | **~1.4x** | 20-21 ms vs 13.5-15.8 ms for one row |
| drafting yield | **~1.11x** | 2.25 vs 2.51 tokens a round |
| sampled chain overhead | **~1.09x** | 10.617 greedy vs 11.696 sampled at width 6 |
| **product** | **1.69x** | measured 1.70x |

So the dominant term is the per-forward trunk, which is where the class table points: `moe` is 11.139 ms
of a 21.242 ms two-row forward, `moe_routed` 8.579 of it, and its per-row slope (0.861 ms) is the
largest of any class. The percentages are now defensible because an independent served measurement
agrees with the absolute, which it did not an hour ago.

**What each term implies.** The trunk term is the MoE coalescing lane (1.32-1.38x on the MoE in
Python) -- expensive but it alone is worth more than the other two combined. The drafting-yield term is
the drafter's quality, not the trunk. The chain term is bounded, ~10%, and is entirely the port's own
new code. Fixing only the chain term caps the gain at 9%; fixing the trunk term is the only route to
parity, and width tuning is already shown to be worth ~5-11%.

**Caveat that survives all of this.** Every number here is at ~10-token prompts and history <= 2,048.
Production serves 116,508-122,895-token prompts, where the measured `attention` slope is 1.224 ms a row
at only 2,048 -- 4.6x its short-context slope. The decomposition above may not hold at the served shape,
and the port has no width policy for it.

### The chain's own cost is measured: under 1 ms of the ~3 ms a round, and the counter now says so (MP-M5, 2026-12-20)

`rust/crates/mtplx-engine/tests/chain_cost.rs` times `Sampler::row_distributions` at the served
shape -- a `[1, rows, 248,320]` float32 logits tensor, the same op graph the round runs
(`divide` → `logsumexp` → `argpartition` → `take_along_axis` → three `contiguous` → one `eval`) --
with no model loaded, so it needs no window and no eviction:

| rows | min ms | mean ms | meaning |
|---|---|---|---|
| 1 | 0.311 | 0.861 | an MTP-style round |
| 4 | 0.455 | 0.517 | `--block-width 3` |
| 7 | **0.674** | 0.792 | `--block-width 6`, the port's best |
| 9 | **0.839** | 0.919 | `--block-width 8`, what production serves |

`Sampler::distribution_of_row` -- the whole-row host read -- costs **0.953 ms for a single row**, so
the device-side form PR #19 chose is already ~3x cheaper at three rows and the design keeps its
justification in a measurement rather than a comment. The 1-row mean (0.861) sits far above its min
(0.311); the small-row end is where this harness is least repeatable, and the served rows are the ones
that matter.

**So the chain's target read is under 1 ms of the ~3 ms a round implied by 1.079 ms/token at
2.9 tokens a round.** Most of the chain overhead is *not* the vocabulary read, which is what the
"trim the `row_distributions` host reads" plan assumed. To stop guessing at the remainder,
`SpecStats` gained **`chain_seconds`**, timed in `lane.rs` across `p_rows` + `accept_chain` and
deliberately excluding `block_commit` (the greedy arm pays that too, so folding it in would blame the
chain for shared work). It reaches the wire unchanged, because `mtplx_stats` already nests the whole
`SpecStats` under `speculation` -- verified by finding `chain_seconds` in the built binary the same
two times its siblings appear, and by `cargo test -p mtplx-engine` at 81 passed, clippy clean.

**Two things the live probe settled about the comparison itself.** Production's own draft phase is
**2.23-2.29 ms a round** (`mtplx_stats.draft_time_s` / `drafted_by_depth[0]`), and its
`accept_time_s` is **0.0** -- Python does not time its verify at all. So no served cross-runtime
phase comparison is possible on that side; the port's `chain_seconds` is a port-only instrument and
must not be read as Python's. The probe now normalizes both layouts, since Python reports flat
`draft_time_s` while the port nests `speculation.draft_seconds`, and reading one shape alone is what
made the port's counters first look unavailable.

**And a bench defect, now fixed.** `sampled_spec_arm.py`'s `arm_health` checked `generation_mode` and
`sampled_speculation` but never compared the served `block_width` to the arm's request, so an arm
named `ar_only` was recorded as `block-drafter, block_width 4` and its drafted rate was read as a
one-token decode -- the error that produced last night's wrong conclusion that the port's trunk was
already faster. `arm_health` now takes the requested width and refuses a mismatch, and accepts an
explicit `--block-width 0` arm as the undrafted baseline it previously rejected as "not a drafting
mode". The width sweep gains an `ar0` arm for that reason.

### The chain is not the cost: 0.67 ms a round of compute, and the sampled penalty is yield (MP-M5, 2026-12-20)

`chain_seconds` was wrong when it first ran, and being wrong is what made the finding.

**First served reading, 36-layer slice on port 8096:** `chain=21.188 ms/round` on sampled traffic,
`0.000` on greedy. The isolated benchmark says the same operations cost **0.674 ms**. A 25x
disagreement between two instruments I wrote within an hour of each other meant one of them was not
measuring its name.

**Cause:** `block_forward` (`block.rs:141-159`) returns `forward_tapped`'s logits **unevaluated**, so
the first sync after it waits for the whole trunk -- and that sync was inside the chain span. Forcing
`logits.eval()` before the timer moves the trunk wait back into `verify_seconds`, where it belongs.

**Second reading, same harness, rebuilt binary:** `chain=0.666` and `0.676` ms/round across three
requests, greedy `0.000` in every one. That agrees with the isolated `row_distributions` measurement
(0.674 ms at 7 rows) to within **0.4 %**, from a completely different path -- an offline synthetic
tensor versus a live served round. Two independent confirmations, so the number is real.

**So the item I ranked third is nearly finished and is not where the money is.** At ~2.7 tokens a
round, 0.67 ms is ~0.25 ms a token -- about **2 %**, not the ~9 % I credited it with yesterday. The
chain's arithmetic should not be optimized further; `row_distributions` already beat the whole-row
host read by ~3x, and `accept_chain` is a handful of small host walks.

**Where the sampled penalty actually is.** Same two arms, same server, same moment:

| arm | draft ms/round | verify ms/round | chain ms/round | accepted/drafted |
|---|---|---|---|---|
| greedy | 3.72 | 26.64 | 0.000 | **0.262** |
| sampled | 3.66 | 28.04 | 0.67 | **0.086** |

The compute differs by 1.4 ms a round. The **acceptance differs by 3x**, and acceptance is what
divides the round cost: 1 + 0.262·6 ≈ 2.6 tokens a round against 1 + 0.086·6 ≈ 1.5. So the sampled arm
pays for itself by drafting less successfully, not by thinking harder.

**A lead I chased and dropped, recorded because it was wrong.** Yesterday's live probe showed
`sampled_draft_chain_status = "off"`, and I raised the possibility that production was not
chain-rejecting sampled drafts at all. Reading the source kills it: that lane is an **on-device
prediction accelerator** whose contract is to reproduce the serial reader exactly -- "the host
re-derives every distribution and pick with the serial reader's own arithmetic"
(`generation.py:22812-22819`), and its blockers are described as routing answers where "the stock
serial reader runs". The real chain lives in `block_draft/serve_loop.py:7376, 8825`, which calls
`chain.py::accept_chain` -- the same `min(1, p/q)` plus residual rule the port implements, down to the
identical `len(p_rows) != len(tokens) + 1` error. **Both runtimes chain-reject**, so the acceptance
gap is not a difference of laws and needs a different explanation: candidates are the drafter's own
distribution (`q` rows get draft temperature but no nucleus, since `proposal.nucleus` is false for a
PAIRWISE head) and the shortlist width. Unmeasured; the 36-layer slice beside production is the cheap
way to pursue it, since it needs no window.

**Two instrument bugs fixed on the way, both mine from yesterday.** `probe_served_width.py` merged
only top-level stats, so the port's nested `speculation` counters read as absent -- the same failure
as the 2026-12-19 "counters unavailable" scare -- and then a `block_draft_width -> depth` fallback
printed depth 5 under a column headed "width" (width 6 verifies 7 rows; `SpecStats.depth` counts 6-1
drafts). The fallback is gone and both are reported separately. `sampled_spec_arm.py`'s `arm_health`
checked `generation_mode` but never compared the served `block_width` to the arm's request, which is
how `ar_only` recorded a width-4 drafted rate as a one-token decode; it now refuses the mismatch and
accepts an explicit `--block-width 0` arm, so the undrafted baseline is measurable at all.

### There is no yield gap; the port's proposal phase is 2x Python's and is a third of the gap (MP-M5, 2026-12-20)

Item one was tested properly and dissolved, taking a new and bigger item with it. The test: run
**both engines on the same 36-layer slice, the same width 6, the same prompt, four requests each** --
so pack depth, prompt and width are held and only the runtime differs. The 36-layer slice is what makes
this cheap: it is the smallest cut that satisfies the drafter's taps at layers 19-35, it loads beside
production, and neither run needed a window or an eviction.

My stated suspect -- that `q` gets draft temperature but no nucleus while `p` gets top-p 0.95 and
top-k 20, so `min(1, p/q)` is systematically small -- **is not a port defect, because Python does the
same thing.** Verified on both sides: `mtplx/block_draft/model.py:579` sets
`nucleus=spec.head is not ProposalHead.PAIRWISE`, which is false for this pack's PAIRWISE head, and
`walk_sampled` (`block.rs:891-923`) builds `q` with `DraftRow::from_scores(&ids, scores, temperature)`
-- temperature, no nucleus. Same law, so it cannot explain a difference between the engines.

| arm | engine | accepted/drafted | tokens/round | ms/token | **ms/round** | draft ms/rd |
|---|---|---|---|---|---|---|
| sampled | python | 0.085 | 1.427 | 15.359 | 21.92 | 1.845 |
| sampled | port | **0.134** | 1.661 | 18.410 | **30.58** | **3.667** |
| greedy | python | 0.234 | 2.169 | 10.862 | 23.57 | 1.795 |
| greedy | port | **0.277** | 2.370 | 12.445 | 29.50 | **3.657** |

**The port's acceptance is higher than Python's in both arms** -- 0.134 against 0.085 sampled, 0.277
against 0.234 greedy. The sampled arm's apparent "3x collapse" against its own greedy arm is present at
the same magnitude in Python (0.234 -> 0.085), so it is the intrinsic price of chain rejection versus
argmax matching, not a defect. **The yield item is closed: there is nothing to fix.** Two earlier
comparisons that suggested otherwise were confounded -- Python's own overall acceptance ranges 0.195 to
0.472 across prompts, and one side had been measured on the 40-layer pack against the other on a slice.

**What the same table promotes instead: the proposal phase.** The port spends **3.66 ms a round**
drafting where Python spends **1.84 ms** -- a 2x difference, stable across eight requests (3.61-3.87 and
1.79-1.89), in both arms. And because greedy and sampled are the same number (3.657 vs 3.667), the cost
is **not** the chain's `q_rows`; it is the code both arms share: `block_score`
(`model.rs:640-659`) -- `embed.forward` -> `drafter.rows(ring, embedded)` -> `self.lm_head.forward`, which
applies the **248,320-vocabulary** head to all eight block rows every round.

Expressed per token it is **1.10 ms of the 3.05 ms/token sampled gap (36%)** and 0.79 of the 1.58 greedy
gap (50%). So a single shared call in the drafter is worth more than the entire chain term I just closed
at 0.69 ms/round, and unlike `moe_grouped_verify`'s 7,854 lines it is one function with an obvious
question to ask of it: whether the block proposal needs full-vocabulary logits at all, or only the
top-`k` candidates per row -- Python takes `argpartition` of the same logits, so the win would be
computing the head against a reduced candidate space rather than the whole row.

**Caveat on the absolute numbers.** This is a 36-layer slice with a 32K context, not production's
40-layer pack with a 262K window and turbo profile: the matched end-to-end ratio here is 1.25-1.40x,
while the served paired measurement was 1.70x. The slice numbers are therefore valid **as a comparison
between engines under identical conditions** and for the draft-phase ratio specifically -- both engines
ran the same pack -- and not as the served absolute rate.

### Retraction: the "proposal phase is 2x Python's" claim above is not established (2026-12-20)

I published that the port drafts at 3.66 ms a round against Python's 1.84 ms and called it 2x, worth
36% of the gap. **The ratio is invalid and I withdraw it.** The two timers do not span the same work:

| engine | draft | verify | sum of phases | measured round | coverage |
|---|---|---|---|---|---|
| port, sampled | 3.667 | 26.834 | 31.19 | 30.58 | **102.0%** |
| port, greedy | 3.657 | 25.830 | 29.49 | 29.50 | **100.0%** |
| python, sampled | 1.845 | 0.000 | 1.85 | 21.92 | **8.4%** |
| python, greedy | 1.795 | 0.000 | 1.79 | 23.57 | **7.6%** |

The port's decomposition accounts for essentially all of its measured round, which is what makes it
trustworthy. Python's accounts for ~8% -- `accept_time_s` is **0.0**, because Python never times its
trunk forward -- so its `draft_time_s` is a span over a different amount of work. Dividing one by the
other produced a number with no referent. The right cross-runtime comparison is whole-round ms/token,
which both engines measure.

**What survives, and it is the part worth acting on.** Two facts independent of any comparison:

1. **Code, verified not inferred:** `block_score` (`model.rs:640-659`) sizes its block from
   `drafter.spec.block_size` -- the pack's `block_drafter/config.json`, which is **8** for
   Optimized-Speed -- *not* from `serve --block-width`. It embeds 8 ids, applies the 248,320-vocabulary
   head to `block_size - 1` rows, and `lane.rs` truncates the drafts afterwards. A server at width 2
   therefore pays the full proposal and keeps one draft.
2. **Measured on the port alone:** draft is 3.667 ms/round sampled against 3.657 greedy -- the same to
   within 0.3%. So the cost is in the path both arms share, not in the chain's `q_rows`.

`rust/tools/parity/proposal_rows_probe.sh` tests the one question that decides whether (1) is a real
inefficiency: **is draft ms/round flat in the served width?** Flat confirms wasted proposal work at
narrow widths (score `k + 1` rows to recover it). Rising means the spec is clamped somewhere I have not
read and the idea is wrong. It runs on the 36-layer slice beside production -- no window, no eviction --
and records load and competing jobs before every arm, because a contended round cost is void.

Also closed without needing a run: `MTPLX_QMM_PAD16` cannot help the drafter's head. `qmm_pad.rs`
already measured it -- the pad pays only at 9-12 rows, while "the block drafter's MLP and `fc` get
18-46% slower padded" and block-8 decoding got slower end to end. That is why the lane is off by default.

### The quiet sweep reproduced width 6, and its `ar0` arm lands the single-forward cost from a third instrument (MP-M5, 2026-12-20)

`width_sweep_window.sh` at 8 rounds, arm order rotated, every arm read back from `/health`. Preflight
recorded load 3.83, 40 MB swap used, 82% free, no competing jobs.

| arm | served mode/width | greedy ms/token | sampled ms/token |
|---|---|---|---|
| **ar0 (no drafting)** | `ar/0` | **22.051** | **22.461** |
| w2 | block-drafter/2 | 16.844 | 18.906 |
| w3 | block-drafter/3 | 11.882 | 13.020 |
| w4 | block-drafter/4 | 11.256 | 13.230 |
| **w6** | block-drafter/6 | **10.785** | **11.408** |
| w8 | block-drafter/8 | 12.511 | (voided late in the run) |
| w8-greedy (chain off) | block-drafter/8 | 11.600 | 22.946 |

**Width 6 reproduces.** This run: 10.785 greedy / 11.408 sampled. The contended run twelve hours
earlier: 10.617 / 11.696. Agreement to **1.6% and 2.5%** across independent server restarts, so "best
width is 6, width 8 is worse" is no longer a single-run observation.

**`ar0` is the number the label bug hid.** With the `--block-width 0` arm now accepted, the port's true
undrafted decode is **22.051 ms/token** greedy, 22.461 sampled. That triangulates a single forward from
three independent instruments: `verify_class_timing` implied **19.9**, `mtplx-rs parity --block-width 0`
measured **20.8-25.0**, and the served undrafted arm is **22.05-22.46**. Against Python's
13.5-15.8 ms AR that is **~1.5x per forward**, which is the dominant term in the throughput gap and
cannot be closed by width tuning or by the chain (both now measured at a few percent).

`w8-greedy sampled = 22.946` independently confirms it: that arm has drafting off for sampled traffic,
so it is the same 1-row path, and it lands 2% from `ar0`'s sampled figure.

**Void accounting, stated.** 33 rounds were voided, all at the tail: load climbed to 12.9 against the
driver's 12.0 ceiling from w8/w8-greedy round 3 onward, so those two arms carry n=3 and w8 sampled is
missing entirely. The surviving arms all completed at load 4.0-4.8. Production and the sweep's own server
restarts are the likely source, not this script's other work -- `preflight: my other jobs none`. Earlier
in the same window the preflight had recorded `covalence-esext` at 70% CPU and `WindowServer` at 41%,
which is this machine's normal ambient and the reason the ceiling is the gate that matters.

**Also fixed by this run, verified by it:** `ar0` only exists because `arm_health` now accepts an
explicit `--block-width 0` arm instead of refusing `generation_mode: 'ar'`, and it only reports
`ar/0` because the width is now cross-checked against the request. Both were the label bugs that made
`ar_only` read as a one-token decode.

### The proposal phase is confirmed flat in width: real waste, but only ~2% at the best width (MP-M5, 2026-12-20)

`proposal_rows_probe.sh` on the 36-layer slice, four widths x {greedy, sampled}, four requests each,
beside production -- no window, no eviction. The quiet gate held it off until load fell from 17.98 to
under 8.0, and every arm was then measured while load fell from 6.2 to 3.5.

| width | draft ms/round (sampled) | draft ms/round (greedy) | chain ms/round | accepted/drafted |
|---|---|---|---|---|
| 2 | **3.640** | 3.637 | 0.435 | 0.364 |
| 4 | **3.645** | 3.665 | 0.524 | 0.120 |
| 6 | **3.639** | 3.663 | 0.669 | 0.202 |
| 8 | 4.040 | 3.699 | 0.901 | 0.097 |

**Flat, as the code predicted: slope +0.067 ms per unit width, 10.7% spread** -- and that spread is one
outlier (w8 sampled at 4.040 against greedy's 3.699), not a trend. `block_score` scores
`drafter.spec.block_size - 1` = 7 rows whatever the served width, so a width-2 server pays the full
proposal and keeps one draft, and only at width 8 is the work all used. The chain column rises with
rows exactly as it should (0.435 -> 0.901), which is the control that the flatness of the draft column
is a real property and not a timer that failed to notice anything.

**What the fix is worth, computed rather than hoped.** Scoring `k + 1` rows instead of 7:

| width | saved ms/round | round cost | saving |
|---|---|---|---|
| 2 | ~3.1 | ~21.5 | ~15% |
| 4 | ~1.6 | ~24.2 | ~6% |
| **6 (optimum)** | **~0.52** | ~26.8 | **~2%** |
| 8 | 0 | ~32.3 | 0% |

At the width anyone would actually serve, this is **~2%** -- real, and cheap, but it does not close a
1.5x trunk gap. The dominant term remains per-forward trunk cost, now measured three independent ways
at 22 ms against Python's 13.5-15.8 ms.

**Why the fix should be bit-identical, not merely close.** `Drafter::context`
(`mtplx-qwen4/src/block.rs:680-707`) builds the intra-block mask as `sees_block = le(block_i, block_j)`
-- row *r* attends only to rows at or before it -- and `rows()` takes its row count from the array it is
given (`h.shape()[1]`), not from the spec. So dropping the trailing rows cannot change any surviving
row's output. That makes it a class-A change verifiable by digest equality on the existing parity
harness, not a class-C rounding trade.

**Two parser bugs in my own tooling, both caught by reading the output rather than the exit code.** The
verdict block ran `probe.read_text().rsplit("\n", 2)` and then parsed the last part -- which is the empty
string after the trailing newline -- so it printed `no JSON tail` for all four arms and an empty table on
a run whose data was complete and good. Fixed to take the last non-empty line; the table above was
recomputed from the artifacts already on disk, no re-measurement. Separately, the probe had no quiet
gate at all when first written; it now waits per arm with a ceiling and logs what made it wait.

### The proposal now scores only the rows a round can use: 15% off draft at the optimum width, and my class-A claim was wrong until the gate said so (MP-M5, 2026-12-20)

`Model::block_score` took no width argument and always built `spec.block_size` ids -- anchor plus 7
masks -- after which `lane.rs` ran `drafts.truncate(k)`. It now takes `drafts` and scores
`min(drafts, block_size - 1) + 1` ids, threaded through `block_propose`, `block_propose_sampled`, the
two `lane.rs` call sites (which pass the round's `k`) and `kl.rs` (which reads one draft and now asks
for one row).

**Measured draft cost before -> after, ms/round** (`proposal_rows_probe.sh`, 36-layer slice, four
requests per arm, load falling 6.2 -> 3.5):

| width | sampled | greedy | saving |
|---|---|---|---|
| 2 | 3.640 -> **2.513** | 3.637 -> **2.408** | **31-34%** |
| 4 | 3.645 -> **2.662** | 3.665 -> **2.710** | ~27% / ~26% |
| **6 (optimum)** | 3.639 -> **3.120** | 3.663 -> **3.099** | **~15%** |
| 8 | 4.040 -> 3.596 | 3.699 -> 3.642 | ~11% / ~1.5% |

The draft column now **scales** with width (+0.181 ms per unit, 36.4% spread) instead of sitting flat,
and the saving goes to ~1.5% at width 8 -- exactly where the new code scores the same 7 rows as before.
That agreement between the shape of the result and the mechanism is the reason to believe the numbers.

**My class-A argument was wrong, and the gate is what found it.** I reasoned that because
`Drafter::context` masks the block causally, dropping trailing rows cannot move a surviving row. The
first version of `proposal_rows_gate.sh` compared the output digest and reported PASS at all four
widths. **That comparison cannot decide this change**: in speculative decoding the emitted tokens are
determined by the *target*, so a round may propose different tokens, have them rejected, and still
produce an identical stream. A per-case acceptance discrepancy (w4 opposite 14.0% vs 11.3%) prompted the
look, and the gate was extended to compare `speculation.verify_inputs` -- each round's actual drafts --
and the counters. It then reported the truth:

| width | outputs | drafts | verdict |
|---|---|---|---|
| 2 | same | 1 of 4 cases same | **CLASS-C** |
| 4 | same | 0 of 4 same, 1 with different counters | **CLASS-C** |
| **6** | same | **4 of 4 same** | **CLASS-A** |
| **8** | same | **4 of 4 same** | **CLASS-A** |

**Why drafts can move at all.** `quantized_matmul` chooses its kernel by row count -- the same
row-count-dependent split-K behaviour recorded for the affine panel -- so a 7-row head and a 3-row head
round differently, and a near-tie in the top-`k` cut flips. At 5 rows (width 6) the rounding happens to
agree; at 3 it does not.

**Why that is still safe.** For greedy traffic the output is unchanged by construction and was verified
unchanged at every width. For sampled traffic a different draft changes *which* draw you get, not the
distribution you get it from: acceptance `min(1, p/q)` with replacement from the normalised
`max(p - q, 0)` is distribution-preserving for **any** `q`, which is the property PR #19's chain-law tests
assert and the 200,000-round chi-square gate holds. So width 2 and 4 are class-C in the sense the plan
already uses -- different sample, same law -- while width 6 and 8, the ones anyone would serve, are
bit-identical.

**Gate lesson kept.** An output-equality gate on a speculative-decoding change is not a change-detection
gate. `proposal_rows_gate.sh` now compares drafts and counters alongside the digest and says which class
it observed, and it exits non-zero only on a real output difference.

### The width optimum moves with context: 6 short, 4 at ~10K tokens -- so the recommended default is wrong for served traffic (MP-M5, 2026-12-20)

`proposal_rows_probe.sh` re-run with `PROMPT_WORDS=8000` (about 10K tokens) on the 36-layer slice,
four widths x {greedy, sampled}, four requests per arm, load 1.83 at preflight and no competing jobs.

| width | greedy ms/token **short** | greedy ms/token **~10K** | verify ms/rd short | verify ms/rd ~10K |
|---|---|---|---|---|
| 2 | 14.316 | 14.139 | 19.85 | 21.50 |
| **4** | 12.457 | **12.686** | 22.90 | 26.07 |
| **6** | **12.445** | 15.224 | 25.83 | 32.52 |
| 8 | 14.042 | 15.576 | 29.57 | 35.78 |

**Greedy is the reliable ordering** -- deterministic, and the arm whose output the digest gate holds
bit-identical. Sampled ms/token at n=4 swings hard with the seeded stream (w6 sampled reads 15.572
short and 26.159 long, which is not a plausible pure context effect), so no conclusion is drawn from
the sampled column here; it needs more requests before it can carry a claim.

**The optimum moves.** Short context: w4 and w6 are tied to 0.1% (12.457 vs 12.445). At ~10K tokens,
**w4 is 1.20x better than w6** (12.686 vs 15.224). So width 4 is near-optimal at *both* lengths while
width 6 -- the value the sweep recommended twelve hours ago -- is 20% off at the shape production
actually serves (116,508-122,895 tokens in its own log).

**The mechanism is visible in the same table.** Verify cost added by going from a ~40-token to a
~10K-token prompt, per width: **+1.66 ms at w2, +3.17 at w4, +6.70 at w6, +6.21 at w8** -- growth
tracking rows-per-round almost exactly, which is what per-row KV re-reads predict and what the
independent class measurement of `attention` at 1.224 ms/row @2,048 (4.6x its short-context slope)
already said.

**This is the empirical case for adaptive width, not a hypothesis.** Production probes [4, 8] per
context bucket and can afford the wide end because its per-row verify is cheaper; the port's rows cost
more, so a fixed width is wrong at one end of the range whichever value is chosen. Two readings of the
same data:

- **Cheap fix, do now:** default the port to width **4**, not 6. It ties at short context and is 20%
  better at long, so it is the better single constant.
- **Real fix:** pick the width from context length, as production does. Threshold from these points:
  wide while context is small, narrow by ~2K tokens.

Also note what this does **not** change: the port-vs-Python ratio. Both engines' per-forward costs are
unchanged by width choice, and the ~1.5x trunk term still dominates.

### `serve --adaptive-block-width`: 17% off the port's greedy rate at 10K-token prompts (MP-M5, 2026-12-20)

The finding above said one constant cannot be right at both ends. It is now a policy.

`EngineConfig::adaptive_block_width` (default off) narrows the drafted width to **4 rows** once a
prompt reaches **2,048 tokens**, decided in `EngineConfig::drafted_width(prompt_tokens)` and used where
`Handle::mode` builds `LaneMode::Block`. It only ever narrows -- `LONG_CONTEXT_ROWS` is a ceiling, not a
target, so a server set to width 2 or 3 is untouched by the flag. `Request.prompt` is already in scope at
`mode()`, so the decision needs no plumbing through the scheduler.

**Measured, 36-layer slice, four requests per arm:**

| context | fixed width 6 | adaptive (6, capped at 4) | change |
|---|---|---|---|
| ~10K tokens, greedy | 15.224 ms/token | **12.633** | **-17.0%** |
| ~10K tokens, sampled | 26.159 | **12.935** | -50.6% |
| ~40 tokens, greedy | 12.445 | 13.391 | see below |

The adaptive long-context greedy figure lands within **0.4%** of the dedicated width-4 measurement
(12.686), which is the check that the policy picks the width it claims to pick rather than merely
moving. The sampled long figure is an improvement of the same order but the earlier 26.159 was itself
a noisy n=4 reading, so the honest claim is the greedy one.

**Short context cannot regress, and that is structural rather than measured.** Below the threshold
`drafted_width` returns `block_width` unchanged, so the code path is literally the one that ran before
the flag existed -- asserted by `adaptive_capping_is_off_unless_asked` and by the boundary test. The run
above read 7.6% slower, but it did so at **load 6.56 against 1.83** for the baseline, and the same
+10% shows up in verify ms/round (28.49 vs 25.83) where no code differs; drafted depth (5) and greedy
accepted/drafted (0.277) came back **identical**, which is what you expect when the width really is the
same. Not a regression, but not a clean measurement either -- re-run quiet before quoting a short-context
number from it.

**Verified in the composed path, not the config.** `/health` now reports `adaptive_block_width`, and one
server on one port gave `depths: [[5],[5]]` for a short prompt and `depths: [[3],[3]]` for an 8,000-word
one -- depth is `width - 1`, so 5 means width 6 and 3 means width 4. That is the served lane narrowing
itself, which is the failure mode a config-only test would have passed straight through.

Five unit tests cover: inert by default; narrowing only at or above the threshold; never widening a
narrower setting; the cap staying inside `2..=block_size` for every drafter block size from 2 to 16; and
the default config leaving drafting alone. `cargo test -p mtplx-engine` **86 passed**, clippy clean
across engine/server/cli.

**What this does not do.** It is not the trunk term. The port is still ~1.5x slower per forward than
Python, which no width choice fixes -- adaptive width recovers a choice error, not a kernel gap. It
also does not match Python's mechanism: production picks between [4, 8] per bucket on an acceptance EMA
and can afford 8 because its rows are cheaper, whereas this caps on prompt length alone. A measured
per-bucket controller is the next step if the fixed threshold proves too blunt at intermediate lengths.

### Python's own adaptive controller also picks width 4 at ~10K tokens; the port-vs-Python head-to-head there is not yet decided (MP-M5, 2026-12-20)

To test whether the adaptive cap recovers real ground rather than just the port's own baseline, both
engines ran the same 8,000-word prompt on the same 36-layer slice.

**One result is solid and it independently validates the threshold.** Launched with no width override --
its own adaptive policy -- **Python chose `block_draft_width = 4` for sampled traffic at ~10K tokens**
(`sampled 4.0` in the probe), while choosing 8 for greedy. So the direction of the cap this port now
implements is the direction production's own controller takes at that length, derived from its acceptance
EMA rather than from my two measurements. Two unrelated methods agreeing on "narrow at long context" is
the reason to trust `LONG_CONTEXT_ROWS` beyond the two points that produced it.

**The head-to-head is not decided, and I am not publishing a reversal.**

| engine | arm | greedy ms/token | sampled ms/token | load at run |
|---|---|---|---|---|
| python, adaptive | 6 requests | 13.430 | 13.772 | 5.68 |
| port, adaptive | 6 requests | 13.025 | **20.770** | 7.05 |
| port, adaptive | 4 requests, earlier | 12.633 | **12.935** | 6.56 |

The port's **sampled** figure moved 12.935 -> 20.770 between two runs of the *same binary, same config,
same prompt*, while accepted/drafted moved 0.128 -> 0.216. That spread is larger than the entire
port-versus-Python difference being discussed, so the sampled column supports no conclusion at all. The
greedy column is steadier (12.633 / 13.025) but was measured at **monotonically rising load across the
sequence -- 3.35, 5.68, 6.56, 7.05** -- and the port's better-looking greedy number came from the most
loaded run. Claiming parity or a win from that ordering would be exactly the mistake this plan has now
recorded twice.

**What can be said:** at ~10K tokens the two engines are *comparable* on greedy (both ~13 ms/token),
which is materially different from the short-prompt picture where Python was clearly ahead -- so the
1.70x served deficit, measured on ~40-token prompts, is not a safe description of the served shape.
**What cannot be said:** that the port beats Python at long context. That needs a quiet back-to-back run
-- alternating arms within each round so load drift cannot order them, at n >= 8, ideally with production
idle rather than resident.

This is also the third time in two days that an apparent throughput result evaporated under repetition,
and in every case the tell was the same: the number moved more between runs than between arms.

### The trunk term is a fused-launch gap, and the 1.4x that sized it was measured across two different packs (MP-M5, 2026-12-20)

Everything in this section was read from code or measured on production's own pack. It starts by
withdrawing a number the plan has been ranking work on.

**The trunk ratio was never measured same-pack.** The 13.5-15.8 ms Python AR figure comes from item 13,
whose setup says on its own line "on the Quality pack" -- and `Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality`
is an **8-bit** pack (49 GB on disk) while the Speed pack the port is timed on is **4-bit LUT4** (36 GB).
Twice the bytes per expert per forward. Quoting one against the other is the same category of error as
the 40-layer-against-slice confound this plan recorded two days ago.

**What the same pack gives.** `94f97b4d` ran both engines' servers on the Speed pack, and
`lane_speed_window.sh` re-ran Python's AR arm there on 2026-12-20 with `--generation-mode ar` read back
from `/health` and `draft_n: 0` in every response, so nothing was drafting:

| prompt tokens | Python AR | port AR | gap |
|---|---:|---:|---:|
| 61 | 15.26 | 18.18 | +2.92 |
| 2,105 | 14.58 | 20.77 | +6.19 |
| 8,249 | 14.55 | 19.36 | +4.82 |

The gap is a few milliseconds per forward that does **not** grow with context the way attention does.
That is a per-forward overhead signature, not a bandwidth signature, and it points at dispatches.

**The two engines cannot differ in the MoE tile kernel.** `cargo test -p mtplx-mlx the_metal_text_is_pythons`
asserts the port's tile kernel body, header and FWHT32 body are Python's Metal text byte for byte, and
Python's lane admits decode: `min_rows(mode="lut4_lm")` returns **1** and `gate_up_enabled`/`down_enabled`
return **True** unconditionally for `lut4_lm` (`mtplx/kernels/prefill_moe_tiles.py:421-449`). So whatever
Python has that the port lacks is a *different lane*, not a better kernel.

**Production's own startup log names that lane.** `~/.mtplx/logs/launchd-serve-qwen4.out.log`, on the
Speed pack:

```
[mtplx] moe_grouped_verify installed: bound=40/40 down_mode=auto
[mtplx] sanitize fused gate+up: 80 modules
[mtplx] launch cut decode_widths on (class A): the verify forward's fused lanes at 1 to 8 rows ...
[mtplx] launch cut gdn_qkv_view on (class A): GDN conv-norm reads the fused projection's rows in place
```

`mtplx/runtime.py:158` installs `moe_grouped_verify` for `rows = 1..16` **unless explicitly opted out**,
so it is the AR decode lane and not only a verify lane -- which is the opposite of how the plan has been
describing it. Its docstring says the whole MoE block is **three launches a layer** at `M <= 3`
(router logits, folded route+gate+up+SwiGLU+shared, fused routed-down+shared+combine+residual), and that
it is Class A, bit-exact to MLX's own `qmv_fast`/`qmv`/`col_reduce_small`.

**What the port does instead.** `SparseMoe::switch_glu` calls three projections with the *same* router
indices (`moe.rs:306-313`), and every `Lut4Switch::forward_as` re-derives the expert permutation --
`argsort_axis(flat)`, `argsort_axis(order)` for the inverse, `take_axis`, `floor_divide`, `as_dtype` --
and then `project` re-derives the tile schedule, eight more ops (`lut4/kernels.rs:393-407`). Gate and up
are separate calls until pairing is switched on, so an unpaired block pays the permutation and the
schedule three times a layer for identical inputs. Over 40 layers that is on the order of a thousand
dispatches a token that compute nothing new.

**The switch that prices it, measured.** Round 0 of `lane_speed_window.sh` -- one env file per arm
differing by exactly one assignment, order rotated by the driver, load 2.9-4.8 across the whole run, no
errors:

| arm | 61 | 2,105 | 8,249 | delta a token vs Python default |
|---|---:|---:|---:|---|
| Python default (production's lanes on) | 15.26 | 14.58 | 14.55 | -- |
| Python `MTPLX_FUSED_GATE_UP=0` | 18.40 | 19.43 | 19.74 | **+3.14 / +4.85 / +5.19** |
| Python `MTPLX_QWEN4_MOE_COALESCED=0` | 17.75 | 18.99 | 18.99 | +2.49 / +4.41 / +4.45 |
| Python `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0` | 14.87 | 14.40 | 16.39 | -0.39 / -0.18 / +1.84 |
| port AR | 18.18 | 20.77 | 19.36 | +2.92 / +6.19 / +4.82 |

**Read the first and last rows together: turning Python's fused gate/up off moves Python onto the port's
numbers at all three lengths.** The coalesced arm is close behind it. The reason they are close is not
overlap, and the server's own startup log settles it: in `r0-pair-off.log` there is no
`sanitize fused gate+up: 80 modules` line and `moe_grouped_verify installed: bound=0/40` with
`WARNING: ... declined binding on 40/40 Qwen4 MoE layer(s)`, while `r0-coalesced-off.log` keeps
`sanitize fused gate+up: 80 modules` and simply prints no grouped line. So the two levers are one
dependency chain, confirmed in both passes of the window:

```
MTPLX_FUSED_GATE_UP=1  ->  gu_lut4_weight exists  ->  moe_grouped_verify binds 40/40
MTPLX_FUSED_GATE_UP=0  ->  no fused buffer        ->  moe_grouped_verify declines 40/40
```

`moe_grouped_verify.py:595-597` raises `lut4_lm switch_mlp lacks fused 3D gu_lut4_weight`, and
`_fuse_gate_up_sanitize` is what creates that tensor. That reorders what is worth building: the ~2.5–4.5 ms
is the **grouped 3-launch block**, and the fused gate/up launch on its own is the residual
+0.65/+0.44/+0.74 ms. Pairing in the port is therefore a prerequisite and a minority of the win, not the
win — which corrects what this section said when it was first written, an hour before these two log lines
were read. n = 1 per cell here: round 1 was lost when I killed my own monitoring shell with a pattern that
matched the driver's arguments as well, so treat these as a screen that ranked the field, not as
publishable decimals. A re-run over just these four arms at n >= 3 is the next timing job, and it is
running as this is committed.

**The arm that separates them already ran, and it says both things move bits.** The driver records each
arm's output digest, so `pair-off` (fused gate/up off, and the grouped lane therefore declined) against
`coalesced-off` (fused gate/up on, grouped lane off) isolates **pairing alone, with the grouped lane off in
both arms**:

| prompt tokens | `pair-off` vs `coalesced-off` | both vs `default` |
|---|---|---|
| 61 | **different digests** (in both passes) | both different from `default` |
| 2,105 | same digest | both different from `default` |
| 8,249 | same digest | both different from `default` |

So `MTPLX_FUSED_GATE_UP` moves Python's tokens by itself at the short prompt, and does not at 2K or 8K, and
the grouped lane moves them at all three. **This corrects the paragraph above it, which I wrote minutes
earlier and which claimed the 2026-12-19 gate "was measuring the grouped lane and calling it pairing" -- the
digest comparison says that was too strong.** What survives is the dependency itself (`FUSED_GATE_UP=0`
makes the grouped lane decline, so the two arms are not independent knobs) and the observation that the
2026-12-19 verdict conflated two lanes rather than isolating one.

Also from the same digests: `all-off` equals `pair-off` at every length, so of the eight additional levers
in `all-off` none changes the output beyond what removing pairing already does; and `stock` differs from
both `default` and `all-off` at every length, which is the served-arm attribution still not closing, seen
from the other side.

The mechanism of the short-prompt pairing-only change is still open. `mx.quantized_matmul` is excluded
(bit-identical halves at rows 1, 2 and 8), so the remaining candidates are the path `_FusedGateUpMLP`
actually dispatches for the shared expert -- which may be the row-stable `qproduct`/`qmv` lane rather than
plain `quantized_matmul`, and so is not the call I tested -- and the paired `ND`/`UOFF` addressing in the
tile kernel.

`n = 1 per cell` still applies to the millisecond column: round 1 of the first pass was lost when I killed
my own monitoring shell with a pattern that matched the driver's arguments as well. The digest column does
not depend on repetition, which is why the two runs agreeing on it is what I lean on.

**One negative result worth keeping.** `MTPLX_QWEN4_QPRODUCT=0` made Python *faster*, by 2.41 ms at the
short prompt and 0.4-0.7 ms at 2K/8K, while moving no output digest. A lane production stamps on is costing
it time for nothing at these shapes. That is a Python finding, not the port's, and it is one arm at n = 1,
but the second pass can settle it.

**The second pass finished, and the table promoted.** `results/lane-speed-20261220-091612`: 42 runs, 0 errors,
0 sleep events in the window, load 2.35-6.1, greedy AR, `/health`-pinned with `draft_n: 0` on every row.
Median ms a token, with each cell's own spread:

| arm | 61 | 2,105 | 8,249 |
|---|---:|---:|---:|
| Python default (lanes on) | 12.81 n2 ±0.83 | 13.54 n2 ±0.64 | 14.01 n2 ±0.38 |
| Python `pair-off` | **17.89** n3 ±0.36 | **19.06** n3 ±0.19 | **19.55** n3 ±0.40 |
| Python `coalesced-off` | 17.87 n3 ±1.90 | 18.92 n3 ±1.26 | 18.97 n3 ±0.60 |
| Python `all-off` (nine levers) | 18.24 n2 ±0.43 | 19.57 n2 ±0.01 | 19.36 n2 ±0.28 |
| port AR | 18.48 n2 ±1.34 | 19.79 n2 ±0.24 | 19.12 n2 ±0.71 |
| Python `stock.env` (all 49 pins) | 22.73 n2 ±0.52 | 24.23 n2 ±0.52 | 25.43 n2 ±1.98 |

Delta versus `default`: pair-off **+5.09 / +5.52 / +5.54**, coalesced-off +5.06 / +5.38 / +4.96, `all-off`
+5.44 / +6.03 / +5.35, `stock` +9.92 / +10.69 / +11.43. **Those are 13-29x each cell's own spread**, so unlike
the round-0 screen they are publishable.

What the higher n settles:

1. **The two arms are indistinguishable, exactly as the dependency chain predicts.** Pairing off differs from
   coalescing off by 0.03 / 0.14 / 0.59 ms -- inside the arms' own spreads, and the coalesced arm is the noisier
   of the two (±1.90 at the short prompt). Turning `MTPLX_FUSED_GATE_UP` off also declines
   `moe_grouped_verify` (`bound=0/40` in its startup log), so one switch removes the same thing on both sides of
   the comparison. There is no separate paired-launch residue to report, and the round-0 +0.65/+0.44/+0.74 I
   claimed for it was noise.
2. **The port sits on Python's fused-off baseline at every length** -- +0.59 / +0.73 / −0.43 ms against
   `pair-off`. The whole ~5.5 ms trunk deficit is the MoE block's launch structure; everywhere else the two
   engines are the same speed. The short-prompt figure is inside the port's own ±1.34 spread, so read it as
   "about equal", not as a 0.6 ms lead.
3. **`all-off` differs from `pair-off` by only +0.35 / +0.51 / −0.19**, so the other eight levers switched off
   together are worth well under a millisecond. The grouped MoE block is not one cost among several; it is
   essentially the only one, which is what makes it the port's remaining trunk work rather than a candidate.
4. **`stock` runs 9.9-11.4 ms slower than Python's production arm.** Which Python the port is measured against
   is not a caveat but the decisive variable, and this table is the evidence for saying so.

**Why the port cannot simply switch pairing on, what I tested and rejected, and the arm that settles it.**
The fused-arm verdict in `rust/tools/parity/README.md` records `MTPLX_FUSED_GATE_UP=1` as 0 of 3 identical
against Python's stock arm, with the mechanism unidentified, and says the switch must stay off until a run
reproduces Python's *fused* bits. Reading the epilogue explains why the *port* moves no numbers:
`lut4_tiles.metal:361-363` rounds each accumulator to the activation dtype before the product --

```metal
const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
```

so pairing changes dispatches and not arithmetic, in both engines, since they share that text.

I then tested two explanations for Python moving numbers, and the first is dead. (a) Widening the shared
expert's affine panel -- `_fuse_gate_up_sanitize` also concatenates `shared_expert` gate/up, and production's
"80 modules" is 40 routed plus 40 shared -- because my own notes record `select_split_k` moving on output
width in the affine panel. Measured directly: `mx.quantized_matmul` at 8-bit, group 64, `H=2048`, `I=512`,
rows 1, 2 and 8, each half of one N=1024 call against the two N=512 calls, **bit-identical at every row
count**. Dead at decode shapes.

(b) Is now the leading account and it falls straight out of the dependency chain above:
`MTPLX_FUSED_GATE_UP=1` does not merely pair two launches, it is what lets `moe_grouped_verify` bind at all,
so the arm that "turned on pairing" in the 2026-12-19 gate also swapped the entire MoE block onto
`folded_route_glu_shared` / `fused_routed_down_shared` -- an inline softmax+top-k+renorm, a fused shared
expert, and a stride-8 combine. Those are different kernels, so different bits are expected from that lane
regardless of what pairing does to the routed product. `MTPLX_FUSED_GATE_UP` is one switch over two
changes, and the 2026-12-19 gate could not separate them.

**The arm that separates them, and it is cheap:** Python with `MTPLX_FUSED_GATE_UP=1` **and**
`MTPLX_QWEN4_MOE_COALESCED=0` -- the fused buffer exists, `moe_grouped_verify` declines. If that arm equals
stock, Python's pairing alone moves no bits either, the port's PAIR is equivalent to Python's as built, and
the remaining divergence is entirely the grouped lane. That turns "PAIR must reproduce Python's fused bits"
from a blocker into a question about a lane the port has not attempted yet.

**What this section establishes and what it does not.** Established, from the servers' own logs: the trunk
term is a launch-count gap in the MoE block worth ~3-5 ms a token; it is carried mostly by
`moe_grouped_verify` (the 3-launch block) rather than by the fused gate/up launch; and
`MTPLX_FUSED_GATE_UP` is the prerequisite that lets that lane bind at all. The port sits at Python's
*fused-off* speed, so the gap is closable without touching the tile kernel, which both engines already share
byte for byte. Not established: the milliseconds at n >= 3, and which change carries Python's short-prompt
bit movement. The digests say pairing alone moves the 61-token output and not the 2K or 8K ones, so **both**
lanes can move bits and neither explanation is finished; the port's PAIR therefore cannot be defaulted on as
a pure speed change until that is settled.

**A separate, unmeasured bug found while reading.** `Lut4Switch::project` asks for its tiling with
`kernels::plan(rows, experts, false, 4, None)` (`lut4.rs:501`) -- `paired` hardcoded false -- while Python
passes `paired=True` from `gate_up` (`prefill_moe_tiles.py:2562`). Below 12,288 routed rows both return
`Plan(2,2,2,db,32)` so decode is unaffected, but a 2,048-token prefill chunk is 16,384 routes, where
Python takes its paired plan and the port takes the unpaired one. That is a prefill-tiling difference in
the port's own code, not a numerics one, and it should be measured against `bench_prefill.py` before it
is changed.

### The MoE tile kernel runs at 27 GiB a second at 8 routes and 256 at 512, and pairing recovers 11-16% of it (MP-M5, 2026-12-20)

`cargo test --release -p mtplx-mlx --test lut4_pairing -- --ignored --exact
pairing_prices_the_fused_launch --nocapture` builds a synthetic gate/up pair at the pack's geometry
(256 experts, `out` 512, `in` 2048, group 32, Hadamard block 32) and times the apart spelling against the
fused one, loading no pack. Signs are drawn once and shared, because `Lut4Switch::paired_from` refuses a
pair whose `hadamard_in_signs` differ -- the same requirement Python's `_assert_lut4_signs_equal` enforces,
and the pack's own `"shared_gate_up_signs": true`. That refusal is the first thing the test hit, which is
worth saying: the check is live, not decorative.

| tokens | routes | distinct experts | apart ms | paired ms | saved | weight GiB/s (apart) |
|---|---|---|---:|---:|---:|---:|
| 1 | 8 | 8 | 0.330 | 0.283 | 14.2% | 26.7 |
| 2 | 16 | 16 | 0.345 | 0.289 | 16.3% | 50.9 |
| 4 | 32 | 32 | 0.399 | 0.347 | 13.1% | 88.0 |
| 8 | 64 | 64 | 0.514 | 0.459 | 10.8% | 136.7 |
| 16 | 128 | 128 | 0.727 | 0.717 | 1.3% | 193.6 |
| 64 | 512 | 256 | 1.099 | 1.047 | 4.8% | 255.9 |
| 256 | 2,048 | 256 | 1.154 | 1.099 | 4.8% | 243.7 |

**The occupancy claim, now measured on the kernel itself rather than inferred from a model run.** One code
path, one plan (`tm=2 tn=2 rg=2 tx=32` at every count, because `per_expert = routes / 256` stays under 48
all the way to 2,048 routes), and effective weight bandwidth that climbs **9.6x** from 8 routes to 512. A
kernel that is nine times off its own throughput at decode row counts is not bandwidth-limited there; it is
waiting. The grid column says why pairing helps and little more: apart launches `4096x72x1` and paired
`4096x288x1` -- one kernel over both halves at four times the column groups -- but neither adds a
threadgroup along the reduction, so neither can raise the concurrency that the 8-route case is short of.

**What pairing is worth.** 10-16% of the gate/up projection at the row counts a decode step and a narrow
draft run at (tokens 1-8), falling to 1-5% from 16 tokens up. At ~0.05 ms saved per layer that is on the
order of 2 ms per forward over 40 layers. That is **larger** than the ~0.5-0.7 ms the server window
attributed to pairing, and the two are not in conflict: the server number is what pairing changes in
*Python* relative to a Python arm that also lost the grouped lane, this one is what it would change in *the
port*, where the grouped lane does not exist to be lost. Neither is the other's ceiling.

**Caveats on the absolutes.** `apart_ms` at 8 routes (0.330) exceeds what the model's `moe_routed` class
implies per projection, because each timed call here carries its own permutation and schedule work with
nothing to share it with -- which is the duplication this section is about, not a reason to trust the
millisecond against a served forward. Use the ratios and the bandwidth climb. One process per
configuration; `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN*` forces a tiling if a future run wants to test whether a
different plan buys the decode rows.

**The measured cost of the gates I had to accept.** `cargo fmt --all -- --check` and
`cargo clippy -p mtplx-mlx --all-targets -D warnings` both fail on this branch -- but on files it does not
touch. `git diff --name-only origin/main...HEAD` is five paths, none of them `src/`, and the 38 clippy
findings are `src/lut4/kernels.rs` plus siblings (18 `too_long_first_doc_paragraph`, 9 `redundant_clone`,
3 each of `redundant_pub_crate`, `option_if_let_else`, `missing_const_for_fn`) with **zero** attributed to
`tests/lut4_pairing.rs`, which compiles, passes, and is rustfmt-clean under the same
`rustfmt 1.9.0-nightly (cb40c25f6a 2026-05-04)`. That toolchain being a nightly is also why the workspace
format gate disagrees with committed files. Both are pre-existing conditions of the repo, recorded rather
than quietly skipped, and not fixed here because reformatting or re-inking unrelated `src/` files is a
different change than this one.

### The port asked every LUT4 tile launch for the down product's plan, and the served chunk is the case where that cost 13% (MP-M5, 2026-12-20)

The last section deferred one thing: `Lut4Switch::project` computed its tiling with
`kernels::plan(rows, experts, false, 4, None)` -- `paired` hardcoded -- while Python's `switch_gate_up`
calls `plan(rows, experts, paired=True, bits=4)` and only `down_proj` passes `False`
(`prefill_moe_tiles.py:2566, 2668`). Two consequences, and the second is the one that mattered:

1. **A paired call at 48 or more rows per expert got the down plan.** On this machine (40 cores, one die)
   that is `Plan(2, 4, 4, db, 32)` instead of Python's `Plan(2, 2, 3, db, 0)`.
2. **`MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP` had no reader at all.** `_forced_plan` consults the gate+up
   name only when the call reports pairing, so with a constant `false` in the caller that branch was dead
   code and the wide-plan switch silently steered gate/up through the *down* variable instead.

It stayed invisible for as long as pairing was default-off, because then every call really was unpaired and
the constant was accidentally right. Turning pairing on by default made the constant wrong, and this is the
change that section said should follow.

**The fix is `Lut4Switch::plan_for(rows, gpu_cores)`, which passes `self.paired`, and `project` calls it.**
`plan_env_name(paired)` came out of `forced_plan` as a function so the name mapping is assertable without
touching the process environment.

**Measured, and the first measurement was wrong.** My first A/B ran while a `cargo clippy` was on the CPU.
It printed the paired plan as *slower* at 12,288 routes (2.477 ms) than at 16,384 (1.874 ms) -- more work in
less time, which is impossible and is the tell to trust. Re-run interleaved (A B B A x 3, 15 rounds each,
6 samples per point, load ~5, production up):

| routes | paired plan (fixed) | down plan (old behavior) | delta | within-arm spread |
|---|---:|---:|---:|---:|
| 12,288 | **1.618** | 1.917 | **−0.299 (−15.6%)** | 0.103 / 0.088 |
| 16,384 | **1.810** | 2.078 | **−0.268 (−12.9%)** | 0.079 / 0.060 |
| 32,768 | 3.244 | **2.958** | **+0.286 (+9.7%)** | 0.074 / 0.075 |

Every delta is 3-4x the run-to-run spread of the arm it came from, so the signs are real. **The forced
column is exactly the old code path**: `plan(rows, experts, false, 4, None)` at these widths returns
`tm=2 tn=4 rg=4 tx=32`, which is what the switch was given.

**Why this is worth shipping and where it hurts.** `stock.env:60` pins `MTPLX_PREFILL_CHUNK_SIZE=2048`, and
2,048 tokens x top-8 is 16,384 routes -- the single point where the fix helps most. So at the shape the
served box actually prefills at, matching Python is also faster. At 32,768 routes (a 4,096-token chunk)
Python's one-die paired plan is ~10% *slower* than the down plan. Python's comment on those wide plans says
they were measured as "80c dual-die gate/up winners", so the one-die paired arm may simply never have been
tuned at that size; this is a finding about Python's table on a 40-core part, not a reason to keep the
mismatched constant.

**What the tests assert.** `a_module_asks_for_its_own_pairing_at_the_boundary` builds a paired and an
unpaired module and checks they agree below 48 rows per expert and diverge above it into Python's two plans
-- the agreement half is what makes the pairing default inert at decode widths, now asserted rather than
argued. `a_paired_call_reads_the_gate_up_plan_switch` pins the name mapping.
`the_tile_plan_moves_work_and_not_arithmetic` asserts the vendored tile source contains no `atomic` and no
`interlock`, and still accumulates over a compile-time `K_IT`, so changing a plan moves work between
threadgroups and cannot reorder an addition -- that is the guard which makes the bit-inertness claim
falsifiable if someone later adds a split-K.

Suite: `cargo test --release -p mtplx-mlx --lib` = **72 passed, 0 failed, 1 ignored** (69 before). Clippy on
the lines I added: two `redundant_clone` findings, both fixed by moving the halves instead of cloning them;
the crate's pre-existing findings elsewhere are untouched.

**Served gate, taken after #45 merged.** The pre-#45 binary and the trunk build each served a 2,400-word
prompt (~19,376 routes, past the 12,288 boundary where the two plans diverge) on the Speed pack, greedy, and
every response was byte-identical: `cda2170fc7ce…`, 210 characters, in all four runs. **The plumbing change
moves no served tokens at the shape that exercises it.**

The served *timing* half of that run does not support a claim and is recorded as unusable rather than quoted:
TTFT measured 0.5815 / 0.624 (before) against 0.6512 / 1.1644 (after), so the within-arm spread of 0.51 s is
larger than the 0.30 s between-arm difference, at load 9.0-11.2. The interleaved kernel measurement above
stands; a served TTFT number needs a quiet window.

Two defects in that instrument are worth keeping in the record, because the second nearly produced a false
pass: `"model"` was hardcoded to `qwen4` rather than the pack directory name `/health` reports, and the parser
read only `delta.content` when this model streams `delta.reasoning_content`. Together they made both arms
return zero characters, and the digest comparison then showed the SHA-256 of the empty string on both sides --
`e3b0c44298fc` -- which reads exactly like "outputs identical, gate passed". The tell was `chars: 0` beside it,
not the digest: an identity check needs a size column, and an empty side is a failed measurement, not a tie.

## Port plan: Python's grouped MoE verify lane, and the reference-arm decision it forces first (planned 2026-12-20, no kernel code written)

**Scope.** Everything below is read from source or measured on this machine. The `mgv` citations are
`mtplx/kernels/moe_grouped_verify.py`, spot-checked in the tree at `2322e5e9` rather than taken from a summary.
No Rust code for this lane exists, and none was written to produce this plan.

### The prize, measured rather than estimated

Turning Python's lane off costs **+5.09 / +5.52 / +5.54 ms a token** at 61 / 2,105 / 8,249 prompt tokens, n=3
with per-cell spreads of 0.36 / 0.19 / 0.40 (`results/lane-speed-20261220-091612`). The port sits **+0.59 /
+0.73 / −0.43 ms from that switched-off Python** — on Python's un-fused baseline. So the trunk deficit is this
block, worth ~5.5 ms at AR, of which #44's pairing default and #46's buffer-rule lift already recovered about 2.0
and 0.9. **~3.9 ms remains and it is all in this lane.**

The mechanism is dispatch structure. Python's lane is **3 Metal launches per MoE layer at M ≤ 3, 4 at M = 4..10,
5 at M = 11..16**, machine-proved on the Python side by `tests/test_moe_grouped_verify.py:1000`, which asserts
`len(tr.exported()["steps"]) == want_launches` over `((1,3),(2,3),(3,3),(4,4),(8,4),(12,5),(16,5))`. The port's
`SparseMoe::forward_observed` (`moe.rs:268-296`) has **no host syncs** — routing is all device ops — but each
`Lut4Switch` call re-derives its own permutation and schedule: `flatten`, two `argsort_axis`, `take_axis`, a
`uint32` cast, the row-map `floor_divide` pair, then `fwht32`, then `kernels::schedule` (scatter-add, zeros,
`cumsum`, concatenate, add, floor-divide, `cumsum`, concatenate), then the tile launch, then `take_axis`. On the
order of **15-17 device ops per projection**, so ~55-75 per MoE layer with the router, shared expert and
hyper-connection, and ~2,000-3,000 per token over 40 layers. Being explicit about the evidence class: that count
is **read from code, not counted on the GPU**. It is not the number to quote as the prize — the +5.5 ms A/B is.
The count only explains why a win is there.

### The decision that has to be made before any kernel is written

**This lane changes which Python the port matches, and the port's parity record is pinned to the other one.**
The 10-of-10 token parity score and every `stock.env` attribution in this plan were taken against Python's
**stock** arm, because on a `lut4_lm` pack production runs the fused/coalesced arm — the very switch that makes
`moe_grouped_verify` bind. And `results/lane-speed-*` shows Python's fused arm produces *different tokens* from
its stock arm at the short prompt even with the grouped lane off, for a mechanism still unnamed.

| reference the port is graded against | expected consequence of this port |
|---|---|
| Python's **stock** arm (today's record) | served digests **move**; existing gates redden and the change reads as a regression |
| Python's **fused** arm (what production computes) | digests should **match**, since both sides then run the same three kernels over the same Metal source |

**Recommendation:** re-pin to Python's fused arm and keep stock as a secondary record — the live service computes
the fused arm, and the port exists to replace that service. This is a scope decision about what "parity" means,
not a technical detail, so it is raised here instead of being taken inside a kernel PR. One cheap measurement
settles most of it first: run Python's **fused** arm through the same traced reference the token gate uses and
record how far its tokens diverge from its stock arm at served shapes. The digests already localize the
divergence to the 61-token case (2,105 and 8,249 agree), so if fused-vs-stock differ only at short prompts the
re-pin is nearly free.

### Gates, defined before the kernels

Each states its negative control, because a gate that cannot fail is not a gate.

- **G1 — the lookup tables are byte contracts.** `silu_table` and `gate_table` cover all 65,536 finite bf16
  patterns (`mgv:322, 346`) and encode MLX's exact rounding including signed zero. Build them in the port and
  compare to a Python dump *before* trusting anything that indexes them. Negative control: perturb one entry and
  confirm the gate fails.
- **G2 — segment byte-exactness on the affine arm.** Router (`qmv_fast` at M=1, always non-fast for
  `shared_expert_gate`; `qmv_wide` at M≥2), the stride-8 `col_reduce_small` combine (`mgv:5693-5702`, whose
  `+0.0` initialization is what makes `-0.0` survive), and the shared down. These have stock MLX templates, so
  the test is bytes-equal, exactly as Python's install self-check at `mgv:7666-7669`. Negative control: replace
  the two-level stride-8 combine with a plain sum and watch it redden.
- **G3 — the `lut4_lm` dot is tolerance-gated, and saying so is the point.** For `has_lut4`, Python itself
  degrades the whole-block self-check from bytes to cosine ≥ 0.9995 / relative L2 ≤ 0.03 against an independent
  float32 reference (`mgv:7513-7514`), because the Lloyd-Max nibble dot has no stock template. The port must not
  claim byte-exactness for this lane on the Speed pack, and a test asserting it would be testing the wrong thing.
  The sharp edge: on a mixed pack the *affine* segments inside the block are individually Class A, yet the
  installed check tolerates the whole block — so copying Python's structure means copying that weakening, on
  purpose rather than by inheritance.
- **G4 — a launch-count proof on the Rust side.** Dispatch count is the entire reason to do this, so the port
  needs its own equivalent of `test_moe_grouped_verify.py:1000`. `mlx-rs` exposes `eval` and streams but not a
  step counter, so this requires a device-context interposer or a counted-launch harness. **It is the first
  technical unknown in the plan and belongs before the kernels: without it the headline claim is untestable.**
- **G5 — served digests against both arms, recorded per arm.** `proposal_rows_gate.sh` already proved that
  comparing outputs alone cannot see a drafter change; the same discipline applies. Report matched/mismatched
  against `fused` and against `stock` separately — never one blended score.
- **G6 — timing measured against its own floor.** `port_flag_window.sh` now carries a duplicate baseline arm
  (`ar-again`) and reports per-cell n; reuse both. The null control already measured this machine's floor: the
  short-prompt cell reads ±9%, the long cells ±1%.

### Stages

- **Stage 0 (no kernels): settle the reference arm, and build G1 + G4.** Both are prerequisites with real
  unknowns — the tables are trivially checkable, the launch counter is the thing that could make the whole
  program unverifiable.
- **Stage A — the M = 1..3 folded path** (route logits; folded route+gate/up+SwiGLU+shared; fused
  down+shared+combine+residual). Covers AR decode (M=1) and drafted width ≤ 2.
- **Stage B — M = 4..10, four launches. This is where the served win lives:** width 4 verifies 5 rows and width 6
  verifies 7, so nothing the box actually serves is in Stage A. If only one stage can be funded, fund B, and do
  not carry Stage A's timing numbers over to it.
- **Stage C — M = 11..16, five launches,** including the `fused_down_max_m` crossover at 10 and the E-bound
  `e % 128 == 0 and 128 <= e <= 512` that disables folding at any M (`mgv:382-386`).

### Hazards to carry into the code

1. **The `id()`-keyed `[:1]` view priming** (`mgv:276-316`) exists only to game MLX's command-buffer byte
   accounting. ~~Rust has no equivalent, so it drops away~~ (wrong, 2026-12-25: the byte
   limit is MLX's, in both languages; the port binds the same one-expert views) — but the pinned full-weight replay behavior it protects
   must be preserved deliberately, not inherited.
2. **Three code shapes per kernel, not one.** M=1 vs M≥2 forks the router body (`mgv:1861` vs `1982`), the shared
   TG count (`si//4` vs `si//8`), and the shared-down emulation (`qmv` vs `qmv_wide`). A single-templated port is
   wrong at one of them.
3. **Environment knobs are part of the arithmetic contract.** `MTPLX_MOE_GROUPED_FUSED_MAX_M`,
   `MTPLX_MOE_FUSED_DOWN_ROUTED_SGS` and the single-pass-GU switch change launch counts or slot assignment. Pin
   Python's defaults (10 / `min(top_k,4)` / non-single-pass) rather than inventing variants.
4. **FP16 is a textual derivation.** Python's `specialize()` regex-replaces `bfloat`→`half`
   (`qwen4_stream_dtype.py:44-50`), so either transcribe one template and derive the other the same way, or
   declare bf16-only support and decline at install — which is what the tile kernel already does.
5. **Do not copy `MIN_ROWS = 2` from `mtplx/backends/fences.py:183-190`.** That is a copy-window planning
   constant; the kernel, `install`, `serves` and `qwen4_exp` all admit M=1. It is exactly the kind of discrepancy
   an AR-only port would get wrong.

### Explicit non-goals

No prefill-width work — `prefill_moe_tiles` owns M > 16 and the port already shares that Metal source byte for
byte with Python (`the_metal_text_is_pythons`). No persistent-M27 or staged-NAX paths (env-gated, default off,
affine-only). And no attempt to explain the fused-arm divergence inside this program: it is a smaller, separate
investigation that gates the reference decision, not the kernels.

### The plan fix (#45) costs ~5% of served TTFT, and my prediction of a gain was wrong for one specific reason (MP-M5, 2026-12-20)

`ttft_plan_window.sh` measured the pre- and post-#45 builds, A B B A, three reps, two prompt sizes, production
evicted, 0 sleep events, 24 cells all usable (`results/ttft-plan-20261220-162713`):

| prompt tokens | routed rows in the merged forward | before | after | delta | within-arm spread | call |
|---:|---:|---:|---:|---:|---:|---|
| 2,422 | **19,376** | 0.5838 | 0.6119 | **+4.8%** | 0.0091 s | **RESOLVED** |
| 8,022 | ≥64,176 | 1.9736 | 2.0631 | +4.5% | 1.1722 s | inside the noise floor |

Served text was identical in every cell (`3812c1b1a97c`), so this is purely speed: **the paired tiling #45
adopted is slower on the shape the engine actually serves.** The tight 0.0091 s spread at 2,422 is the warm-up
fix from #52 doing its job — before it the same arm measured 4.36 s and then 0.64 s, because every cell starts
its own server and the first request pays per-process work.

**Why the prediction failed, precisely.** I argued: `MTPLX_PREFILL_CHUNK_SIZE=2048` × top-k 8 = 16,384 routed
rows, the width where the kernel A/B showed paired winning 12.9%, so every served chunk lands on the winning
side. The arithmetic was right and my model of the pipeline was wrong. The port **merges the tail into the last
chunk** unless the knob is explicitly falsified (`PrefillWidth::from_vars`,
`crates/mtplx-bank/src/spans.rs:111-114`, Python's `_prefill_tail_coalesce_enabled`), so a 2,422-token prompt is
not `2048 + 374` but **one forward of 2,422 rows = 19,376 routes** — a width the kernel A/B never measured. It
sits between 16,384 (paired better by 12.9%) and 32,768 (paired worse by 9.7%), and I treated that interval as
interpolable. It is not: all 256 experts are already in use from ~1,024 rows, and the paired times ran
1.06 / 1.10 / 1.15 ms at 1,024 / 2,048 / 4,096 tokens against 1.62 / 1.81 ms at 12,288 / 16,384 rows.

**What follows, and what does not.** Do not revert #45 on this evidence alone. #45 was justified as matching
Python's `plan(..., paired=True)`; the served regression is a statement about an unmeasured width, not about the
match. The decisive measurement is the same instrument at the widths the engine generates — 2,422 and the
tail-merged 8K composition. If paired loses at 19,376 then the choice is explicit: keep Python's plan and accept
a served cost, or pick the faster tiling per width and depart from Python deliberately. The latter is now cheap
to test, because #45 is what made `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP` reachable at all — the flag this
fix added is the knob for measuring the alternative.

**The same run retires a claim I recorded today.** This window's driver stayed alive **2 h 14 m** without being
killed, so the "SIGKILL 84-94 s after start" pattern I wrote up as the only reproducible fact about these deaths
is not a property of long-lived drivers. This stall was mine: the quiet gate treats any non-production process
whose command line matches `rust/tools/parity/` or `qwen4_port/bench_` as a competing job (`FOREIGN`,
`bench_port_fixes.py:94`, used at `:132-156`), and my own monitoring commands embedded exactly those paths in
their arguments. **I watched the sweep, and it waited for me to stop watching it.** The gate's deadline is 12
hours (`--quiet-deadline-s`, `:516`), so the block is silent rather than fatal and reads as a hang; it needs a
shorter default or a distinct "blocked by my own observer" message.

### The paired plan is now declined by default: 9.6% of served TTFT, and the kernel bench says the opposite (MP-M5, 2026-12-20)

**The knob test, which is the tightest control available.** One binary (post-#45), one environment difference
(`MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP` forced to the down product's `tm=2,tn=4,rg=4,tx=32`), interleaved,
served greedy AR, 2,422-token prompt:

| arm | median TTFT | spread | n |
|---|---:|---:|---:|
| down-style tiling | **0.5750** | 0.0020 | 2 |
| Python's paired tiling | 0.6340 | 0.0033 | 2 |

−9.3%, against a largest spread of 0.0033 — resolved, and it rules out any "the two builds differ in some other
way" explanation, because there was only one build. Output text identical in every cell (`3812c1b1a97c`), so
this is speed alone.

**The isolated kernel disagrees at the same nominal width.** Same binary family, `lut4_pairing`, uniform
synthetic routing, 19,376 routed rows: the down-style tiling measured 2.272 ms and Python's paired tiling
**2.078 ms** — 8.5% in the *opposite* direction. At 64,176 rows they agree on the sign (5.504 down vs 5.932
paired). The bench differs from the served path in the way that matters for a tiling decision: it distributes
routes uniformly over all 256 experts (~76 rows each), while real routing is skewed, and `tn`/`rg`/`tx` divide
skewed work completely differently from even work. **So the mechanism behind the sign flip is an open question,
and the fix below is justified by the served number, not by an explanation.**

**What shipped:** `Lut4Switch::tiling()` passes `self.paired && paired_plan_enabled()`, where
`MTPLX_QWEN4_PREFILL_PAIRED_PLAN` is **off unless explicitly truthy**. Deliberate divergence from Python, for a
measured 9.3-9.6%. `plan_for()` keeps the pure pairing semantics, so the pairing fix (#44) and the tiling
choice (#45) are now separate, individually reversible things — which is exactly what this episode showed was
missing. After the build, served TTFT re-measured at **0.5729 s median, n=3, spread 0.0071**: −9.6% against the
post-#45 default and marginally better than the pre-#45 build's 0.5838.

**Three tests carry the wiring, because the bug here was a constant and the risk is a constant again:**
`a_launch_declines_the_paired_plan_unless_the_switch_arms_it` asserts the default equals an unpaired module's
tiling, that arming equals Python's plan, that the two *differ* (a test that cannot fail is the failure mode
this session keeps hitting), and that the switch cannot arm a down-product launch;
`the_paired_plan_switch_needs_an_explicit_yes` pins the spellings, including that a typo does **not** arm it;
and the kernels doc now says a paired launch does not imply a paired plan. `cargo test -p mtplx-mlx --lib` =
**74 passed, 0 failed**; clippy back to the crate's 38 pre-existing findings, with the two I introduced (one
`unnested_or_patterns`, one `redundant_clone`) fixed at cause.

**And a measurement bug this exposed in my own tooling.** The nightly chain's step 1 compared `apart_ms` against
`paired_ms` and was labelled as measuring #45. It was not: with the gate off both arms take the down plan, so
that column measures **pairing** (#44). Fixed to three arms — unpaired launch, paired launch at the default
tiling, paired launch with Python's tiling armed — so the served question finally has a kernel-level axis.

## Every guard I added today was audited for being unable to fail (done 2026-12-20)

`rust/tools/parity/guard_audit.sh` feeds each window guard an input that must trip it and prints what the guard
says. Nine of its cases were inert when written; the audit itself had two inert cases of its own, which is the
point of the exercise. Blocks are **extracted from the shipped scripts** rather than paraphrased, so a fix
cannot pass the audit by drifting away from the code that runs overnight.

What could not fail, and what it would have cost:

- **Both sweep ledgers raised on real data.** `arms["ar"]` maps a column to a *list*, and the reference line
  read `statistics.median(v[c])` / `if v.get(c)` — `AttributeError: 'list' object has no attribute 'get'`. It
  fired for real at 09:08 in the lane attribution run, between the header and the first arm. Consequence: the
  two windows that produced today's promotion-to-n=3 claim **never printed a delta table**; every number I
  quoted came from the per-row JSON via an ad-hoc command. Fixed and verified against the committed
  `port-flags-20261220-100625` and `lane-speed-20261220-085256` artifacts, which now print
  `ar-pair … -1.85 ms vs ar` and `pair-off … +4.85 ms`.
- **The adaptive-arm refusal was skippable by spelling.** `if [[ -n "$want" ]] && (( want <= cap ))` meant an
  empty extraction — `--block-width=8`, or no width at all — walked past the guard that exists to refuse
  degenerate arms. The extraction now accepts `[= ]`, and an unreadable width aborts.
- **`swap_used_gib` answered 0.0 when it could not read.** That is the only gate that sees a swap storm
  (`memory_pressure` stayed at 93% free while swap was 96% full), so a clean-looking failure made it unable to
  fire. Unreadable now reads `-1.0` and `room()` refuses a negative.
- **`sleep_markers` produced `0\n0` on a machine that never slept** — `grep -c` prints `0` *and* exits 1, so
  the `|| echo 0` fallback appended a second line, and the validity block consumes it with `int()`. Proved with
  a stubbed `pmset`; on this machine the real log has 607 entries so the path never fired in anger.
- **The TTFT verdict priced noise from a fabricated zero.** One cell per arm gives `max-min = 0`, so a
  **0.0001 s** delta was printed as `RESOLVED` — in the window that exists because a 0.30 s delta lost to a
  0.51 s spread. Both windows now require n≥2 per arm and say so otherwise.
- **`digest_ok` used `all()` over an empty sequence**, which is `True`: a run with no comparable prompt size
  reported "served text identical across the two builds at every prompt size". Now `None` plus a named reason.
- **The nightly chain reported `step 1 done` over an empty table.** Now `kernels.json` carries `step1_missing`
  and `rows_written`, the aggregator exits 1, and a width whose armed pass produced nothing is printed rather
  than skipped. Fixture-proven: the classifier answers **both** directions on opposite-sign data, which is the
  only form of test that shows it is not a constant.
- **`machine_quiet: True` was a literal** in the lane validity file — a boolean nobody measured. It now records
  the gate's actual per-row `load1`/`gpu` maxima and a real `void_timings`.
- **The bench driver raised `StopIteration`** from `next(iter(rows))` when every arm errored, hiding the cause
  (on 2026-12-20 100625: `port 8096 is already in use`, a server a SIGKILLed cell left bound). Reproduced by
  holding a port, and the cell now prints `NO ROWS short: … first error: RuntimeError('port 8099 is already in
  use')`, plus `CELL INCOMPLETE: 0 runs landed`, and returns 1 instead of 0. Also `rust_outputs_identical` was
  `len(empty) == 1` → **false** for a cell with no Rust arm, which reads as "the port changed bits"; it is
  `None` when unmeasured.

The rule this generalizes: **a guard is only proven by the input that must trip it.** Today I wrote four such
gates and each one passed the thing it existed to refuse; the only reason I found any of them is that I executed
the shipped line against a hostile input instead of reading it. `guard_audit.sh` is now the standing form of
that execution — run it after touching any window script.

## The routing-skew hypothesis is wrong (measured 2026-12-20, `rust/tools/parity/skew_plan_ab.sh`)

PR #56 ended with an open question — *why uniform routing inverts the comparison, and that it has to be
answered before anyone re-defaults this switch*. I tested it, and **routing skew does not invert it.** The
hypothesis was that the bench spread rows evenly over 256 experts while served routing is skewed, and that
`tn`/`rg`/`tx` partition skewed work differently. So I added a concentration axis to the bench
(`MTPLX_LUT4_SKEW`) and re-ran the same two tilings of the same paired launch.

Ten profiles, from perfectly even to 2,283 rows on one expert, three alternating passes each, at the served
width:

At 19,376 routed rows, 5 alternating passes, 40 rounds (`results/skew-plan-20261220-205412`):

| profile | experts touched | rows min–max | default ms | armed ms | delta | within-pass spread |
|---|---|---|---|---|---|---|
| `even` (round-robin) | 256 | 75–76 | 2.381 | 2.169 | −8.9% | 0.126 → **ARMED faster** |
| `uniform` (i.i.d.) | 256 | 51–101 | 2.460 | 2.229 | −9.4% | 0.742 → inside spread |
| `zipf0.5` | 256 | 27–564 | 2.632 | 2.365 | −10.1% | 0.531 → inside spread |
| `zipf1.0` | 256 | 3–1,762 | 2.695 | 2.583 | −4.2% | 0.392 → inside spread |
| `zipf1.5` | 256 | 4–2,283 | 2.694 | 2.592 | −3.8% | 0.399 → inside spread |
| `hot8` | 256 | 1–1,998 | 2.735 | 2.606 | −4.7% | 0.336 → inside spread |
| `hot16` | 256 | 2–1,082 | 2.759 | 2.581 | −6.5% | 0.298 → inside spread |
| `hot64` | 256 | 3–301 | 2.763 | 2.600 | −5.9% | 0.346 → inside spread |
| `pinned8` | 8 | 2,422 | 2.061 | 2.019 | −2.0% | 0.341 → inside spread |
| `pinned16` | 16 | 1,211 | 2.051 | 1.980 | −3.5% | 0.225 → inside spread |

**All ten deltas are negative and one clears its own spread: nothing flips the sign.** Then a second run at the
*true* served width and its neighbors (`results/skew-plan-20261220-210013`, production evicted) put 19,368 rows
at −0.4% / −2.8% / −7.2% for `even` / `uniform` / `zipf1.0`, with 19,328 through 19,392 all negative too. The
row count is the axis that moves the sign — at 64,176 the same tool reports deltas of −0.8% to +8.6% against
spreads of 1.5–3.5 ms, which is to say **unresolvable, not confirmatory**: today's earlier claim that the two
plans agree on the sign at 64,176 was read from a single pass and does not survive its own noise floor.

Two measurements came out of building this that matter on their own:

**Every weighted profile still touches all 256 experts.** I had assumed skew would reduce the number of
experts a layer streams, and that this was the mechanism. It is not reachable: a token must pick `TOP_K`
*distinct* experts out of 256, so even a profile with 90% of its mass on 8 experts leaves the cold tail
selected often enough that `unique` stays 256 and weight traffic is flat. Only a `pinned` profile — which no
weighted draw can produce — gets it down to 8. **The consequence for the grouped-MoE port is direct: nothing
at this width gets to assume a small active expert set.** My first version of the generator claimed `hot8`
would "leave most experts untouched" and the self-test caught it failing at 256, which is the only reason I
noticed.

**Below ~1,024 rows the two plans are identical**, and the tool now says `plans identical: comparison
vacuous` instead of printing a delta. The switch only exists above that, so the served widths are the only
place the question lives.

**What is left standing.** The served regression is still real — two independent measurements of it agreed on
direction (+4.8% in the warm-up-corrected window, +9.3% in the single-binary knob test), and the default
stays declined. But skew is eliminated as the reconciliation, and the arithmetic now contradicts the
attribution outright: `timings.prompt_ms` for a served 2,422-token prefill is **602.5 ms**, while 40 layers of
the gate/up difference is **9.3 ms — 1.5% of the prefill**. A 28–59 ms served move cannot come from this
launch alone. So one of two things is true and I have not yet separated them: either the plan changes
something much larger than the isolated gate/up launch, or the served attribution is confounded. `stats_subset`
was empty in every served cell because the keys I asked for (`prefill_logit_forwards`, `logit_forwards`,
`draft_n`) do not exist on this server's response — the real field is `timings.prompt_ms` — so no served
artifact ever recorded the structure it was claiming. That is the instrument being fixed next.

## The served cost is real under an interleaved design, and 6x larger than the kernel can explain (measured 2026-12-20)

`rust/tools/parity/results/served-plan-iab-20261220-204542/`. One binary (sha `33b8073dfa42fb1a`), four
server restarts per arm in strict O-A-O order, six non-stream requests each, reading `timings.prompt_ms` —
the field the earlier cells never captured, because they asked `mtplx_stats` for `prefill_logit_forwards`,
`logit_forwards` and `draft_n`, none of which exist on this server's response. `stats_subset` was `{}` in all
24 cells: no served artifact had ever recorded the structure being blamed.

| pair | off ms | armed ms | delta | off spread |
|---|---|---|---|---|
| 1 | 550.0 | 607.2 | **+57.2 (+10.4%)** | 6.3 |
| 2 | 549.5 | 610.1 | **+60.6 (+11.0%)** | 5.8 |
| 3 | 560.8 | 624.7 | **+63.9 (+11.4%)** | 21.9 |
| 4 | 584.7 | 630.5 | **+45.8 (+7.8%)** | 17.3 |

All four pairs agree in sign and the served text digest is identical across every arm
(`f111ceb757`), so the switch changes speed and not numbers. **Why interleaving was necessary:** the first
attempt at this, in O-A-O order without repetition, gave off medians of **611.0 and 559.7 ms** — a 51 ms gap
*between two runs of the same arm*, which is as large as the effect. Absolute prefill time on this machine
moves with process and thermal state (pair 4's off arm started at 92% GPU utilization from something else), so
only same-position pairings are evidence. Reporting a single-process spread of 2.1 ms as the noise floor, as the
knob test did with n=2, described the request stream and not the machine.

**What is now unresolved, and it is the interesting part.** The served penalty is ~60 ms at 2,422 prompt tokens.
The tile-plan difference priced at the kernel, at exactly that width and under every routing profile, is
0.23 ms per layer — **9.5 ms across the 41 MoE layers, about one sixth of what served pays**. The skew test
above closed the gap between the two *signs* only by refuting the explanation: the kernel says the armed plan
is faster at 19,376 routes regardless of how the rows are distributed, and served says the switch costs 10%.
So one of these is still missing:

- the switch changes something beyond the isolated fused gate/up launch (another consumer of `tiling()`, a
  different chunk width than the 2,422-row single forward I derived from `PrefillWidth::from_vars`, or a
  downstream effect of the grid shape on the launches that follow it); or
- the isolated bench does not model the served allocation state, and the 2.1 ms/6.3 ms kernel numbers are from
  a residency the server never has.

**The instrument that would separate them is the one the grouped-MoE port plan already needs: a Rust-side count
of Metal launches and their grids for one served forward, under both settings** (gate plan item G4 — there is
no mlx-rs step counter to read, so it has to be added). It is now doing double duty: it is both the port's
correctness gate and the only way to see where the 50 ms goes. Building it is the next step, and until it
exists the honest statement about #56 is: *the default is declined because the served measurement is
consistent across four independent restart pairs, and the mechanism is not understood.*

## The tile trace: what a served prefill actually asks the kernel for (measured 2026-12-20, `MTPLX_QWEN4_TILE_PLAN_TRACE`)

`rust/tools/parity/results/served-trace-20261220-205926/`. One binary (`b80e2687e32b5bcc`), one
2,422-token request per arm, the engine's own stderr:

| rows | paired module | off plan | armed plan | launches |
|---|---|---|---|---|
| 19,368 | yes (gate+up) | `tm=2 tn=4 rg=4 tx=32` | `tm=2 tn=2 rg=3 tx=0` | 40 |
| 19,368 | no (down) | `tm=2 tn=2 rg=2 tx=32` | identical | 21 |
| 40 | yes / no | `tm=2 tn=2 rg=2 tx=32` | identical | 40 / 21 |
| 8 | yes / no | `tm=2 tn=2 rg=2 tx=32` | identical | 680 / 357 |

Four things this settled:

1. **The served prefill is 19,368 routed rows, not 19,376.** 2,421 tokens get routed, not 2,422. #53 and #56
   both quoted 19,376, derived from `prompt_tokens` rather than from the engine; the derivation was off by one
   token and I had used it to argue the bench and the served path were comparing the same width. They nearly
   were, so the conclusion survives — but the number was mine and it was wrong, and the two widths factor
   differently (19,368 = 2³·3²·269 against 19,376 = 2⁴·7·173), which is exactly the kind of thing a row-group
   plan could care about. It does not: at 19,368 the ladder still does not flip (−0.4% `even`, −2.8%
   `uniform`, −7.2% `zipf1.0`), and neither does any neighbor from 19,328 to 19,392.
2. **The switch changes exactly the 40 paired launches and nothing else** — every other line in the two arms
   is byte-identical, including the down projections. That is the served-side confirmation of the unit test's
   negative control, on the real pack.
3. **The instrument is not free of cost but is not the cause**: after adding the tally and trace, the served
   effect reproduced at +64.5 and +50.2 ms with 1.5–2.2 ms spreads (`results/served-plan-iab2-20261220-210146`,
   binary `b80e2687e32b5bcc`), against +57.2/+60.6/+63.9/+45.8 on the uninstrumented `33b8073dfa42fb1a`.
4. **Open, and I am not going to explain it away:** only **21** down-projection launches appear at rows=19,368
   where 40 are expected, and the same 40/21 split shows at rows=40. **Resolved on re-read: 21 is correct, not
   a leak.** The trace's second pass carries module geometry (`out=1024 in=2048` is the fused gate/up,
   `out=2048 in=512` is `down_proj`), and `moe.rs:17-19` already said why — the Optimized-Speed pack *"mixes
   them in one block: `lut4_lm` gate and up, and a `down_proj` that is `lut4_lm` in **21 of the 40 layers** and
   affine in the rest."* The other 19 run through `gather_qmm`, which this tally neither sees nor should. The
   ratio holds at every width (rows=8 gives 680 gate/up against 357 down = 17 × 40 and 17 × 21), which is what
   a structural fact looks like rather than a dropped launch. **G4's requirement stands but is bigger than I
   wrote:** a per-layer launch count has to add the lut4 tile tally, the affine lane and
   `row_stable::KERNEL_CALLS`; none of the three is the whole number on its own. My first instinct was
   "missing launches," and the answer was in a doc comment I had written earlier in this same port — worth
   remembering as a check-order lesson: count what the model is, before suspecting what the instrument lost.

**And the reason the two instruments disagreed is now mundane: precision, not mechanism.** With production
evicted the served harness resolves to 0.3% within a process, while the isolated tile loop at the same width
carries a 0.42–0.60 ms spread on a ~2.5 ms launch — 17–20%. Its earlier "+8.5% for Python's plan" was never
outside its own run-to-run variation; re-running the same configuration an hour later gave −0.4% for the same
width. The served number is the one that reproduces. **The microbench is a plan-shape probe, not a timing
authority** — which is worth writing down because I built a whole hypothesis on top of the weaker instrument.

What remains genuinely unexplained is the magnitude: 57 ms across 40 launches is ~1.4 ms per launch, and
nothing measured in isolation has reproduced a difference that large in either direction. The live candidate
is allocation rather than arithmetic — a 25-round loop reuses one warm output buffer while 40 distinct layers
each allocate their own, and the two plans differ in `tx` (32 against 0), which is a grid/split dimension. That
is testable, and it was tested and **came back negative**: `MTPLX_LUT4_HOLD_OUTPUTS=1` keeps
every round's output array alive so MLX cannot reuse one buffer, and instead of making the paired plan slower
it made it look *better* — at rows=19,368, `even` went from −4.5% to −10.8% and `zipf1.0` from −7.6% to −13.3%,
with spreads tightening to 0.057–0.063 ms. **Allocation reuse is not the mechanism.**

Which leaves the honest state: the served penalty is reproducible to 0.3% (+64.5 and +50.2 ms, six interleaved
pairs across two binaries, identical digests), and the isolated launch has now refused to reproduce it under
every variation I could think to try — ten routing profiles, six widths around the served one, and two
allocation regimes. The remaining difference I have not controlled is the **weights themselves**: the bench
draws random nibbles with no biases, while the pack's `switch_mlp` carries `gu_biases`, so the served launch
may not be the same kernel invocation the bench times. That is the next thing to check, and if it is not that
either, then the microbench is measuring a launch the engine does not run, and the served number is the only
one that means anything.

## The mechanism: the microbench was timing a different kernel specialization than the engine runs (found 2026-12-20, `MTPLX_LUT4_SERVED_SHAPE`)

This closes the gap the last three sections kept calling unexplained, and it means I was wrong a third time
today — in the useful direction.

**The bias candidate died on inspection.** `Lut4Switch` has no `biases` field at all, because
`Lut4SwitchLinear` rejects biases for `lut4_lm` (`qwen4_exp.py:3291-3297`: *"NO `biases` (`biases = None`)"*),
and `prefill_moe_tiles.py:1402,1409,1802,1809` bind `b_buf = _no_bias(x.dtype) if lut4 else biases` — Python
itself passes a placeholder that the shader never reads, which `kernels.rs:746-750` mirrors. The pack confirms
it from the manifest: across all 40 layers `switch_mlp` has **no `gate_proj.biases` and no `up_proj.biases`**;
the only 19 bias tensors are `down_proj.biases`, and the census is exactly `gate_proj.lut4_weight` 40,
`up_proj.lut4_weight` 40, `down_proj.lut4_weight` **21**, `down_proj.weight` (affine) **19** — which is also the
independent confirmation of the 21-vs-40 down-launch question from the pack rather than from my crate comment.

**What actually differed was the call.** `tile_template_args` binds `flag("MAPPED", row_map.is_some())`:

- The bench called `forward(&x, &indices, false)` over `tokens` rows, so `lut4.rs:545-566` builds a row map and
  the launch compiles **`MAPPED=true`**, reading 2,421 activation rows (10 MB) through an index.
- A served prefill gathers first — `moe.rs:326-329`: `sorted_x = take_axis(rows, order/per_row, 0)`, then
  `forward(&sorted_x, &sorted_idx, true)` — so `rows == pairs`, `lut4.rs:523-535` passes `row_map = None`, and
  the launch compiles **`MAPPED=false`** over 19,368 contiguous per-route rows (79 MB).

Same source file (test `the_metal_text_is_pythons`), same plan, same row count, same weights, same bias
placeholder — **different compiled specialization.** Matched pair, one binary, one quiet session, 5 alternating
passes, 40 rounds, `rows=19,368`:

| call shape | `even` | `uniform` | `zipf1.0` | spread | control |
|---|---|---|---|---|---|
| `MAPPED=true` — what the bench had been timing | −9.5% | −9.9% | −10.1% | 0.061–0.215 ms | ±0.5% |
| `MAPPED=false` — **the served call** | **+66.8%** | +64.7% | +61.8% | 0.069–0.129 ms | ±0.6% |

All six rows clear their own spread. Negative means Python's paired plan is faster.

**And the arithmetic now closes.** At the served shape the paired launch costs 4.006 ms against 2.402 ms, so
**+1.604 ms per layer × 40 layers = +64.2 ms** — against the served measurements of +64.5, +50.2, +57.2, +60.6,
+63.9 and +45.8 ms. The prediction lands inside the observed range and matches one pair exactly. The
`#56`/`#59` statement that *"nothing measured in isolation reproduces the served penalty"* was false: isolation
reproduces it with room to spare once it asks the kernel the question the engine asks.

**What this changes for the switch.** The default stays declined, now on an explained mechanism rather than a
correlation. The suspect dimension is visible in the recorded plans — Python's paired plan at this width is
`tm=2 tn=2 rg=3 tx=0` against the shipped `tm=2 tn=4 rg=4 tx=32`, and `tx=0` on a contiguous per-route layout
is the kind of choice that under-splits the grid when there is no row map distributing experts. Note also that
this cannot be turned into a width-conditional adoption of Python's plan: below ~1,024 routes the two plans are
identical, so the only widths where the choice exists are exactly the ones where the down-style plan wins.

**The general lesson, which is the one to carry into the grouped-MoE port:** *a microbench has to call the
projection the way the engine does, not merely with the same shapes.* Same plan, same rows and same tensors is
not the same launch if a template flag differs. Any future "the harness says X and the server says Y" is a call
shape to check before it is a mechanism to explain — and `MAPPED` is not the only such flag in
`tile_template_args` (`PAIR`, `LUT4`, `OUT_H32`, `HAS_OUT_SIGNS`, `DB`), so the port's launch-count gate should
record the full argument list alongside the count.

## Grouped-MoE Stage 0: G1 and G4 are built, and both are proved able to fail (done 2026-12-20, PR #62)

The section above named Stage 0 as *"no kernels: settle the reference arm, and build G1 + G4."* G1 and G4 are
done. No grouped-lane kernel code was written, and none is claimed. The reference arm is measured in a separate
window (`ref_arm_window.sh`, recorded below this section when it lands).

### G1 — the tables are byte contracts, and the port matches them

`rust/tools/parity/moe_table_ref.py` dumps `mgv.silu_table` / `mgv.gate_table` **from the module itself** — not a
reimplementation, because matching a local rewrite would certify nothing about the code production runs.
`crates/mtplx-mlx/src/moe_tables.rs` builds the same tables through the port's shapeless-compiled spellings and
`tests/moe_tables.rs` compares **all 65,536 entries** of each. All three match byte for byte.

Three facts came out of building the dump. None were assumed, and the first two change what the gate has to
record:

1. **The table is per-backend.** The identical expression on CPU differs from Metal on **1,215 of 65,536**
   patterns, starting at `0x0002`. Metal is the contract — it is the only device the lane runs on — but a dump
   taken off-backend would otherwise look like a perfectly valid reference. So the file records the CPU digest
   too, and the first test asserts the recorded table is *not* the CPU one. The mistake becomes self-announcing
   instead of a silent wrong reference.
2. **`silu` compiled and eager are the same table** (0 differing patterns), which is *why* Python's
   `_tables_for_context` can take the compiled table regardless of context. The branch that follows the call
   context is unreachable here. That is a fact about this MLX build, not a general property, so it is recorded
   per-dump rather than hardcoded.
3. **The two gate spellings are different tables.** `mx.sigmoid(x) * 1` and `mx.sigmoid(x)` differ at pattern
   `0xc0db` (-6.84375): fused `0x3a8c`, plain `0x3a8b`. **It is not a tie.** The exact sigmoid is
   `0.00106496267` against a midpoint of `0.00106430054`, so round-to-nearest gives `0x3a8c` and the plain arm
   is a ulp low. Multiplying by exactly `1.0` is not a no-op through MLX's compiled path. The port reproduces
   both arms, and `the_two_gate_spellings_stay_distinct` fails if anyone collapses them into one table — the
   natural cleanup, since they differ on one pattern in 65,536.

G1's controls: flipping **one bit in one of 65,536 entries** must change the digest *and* make the bucket locator
name the right bucket — and the locator must say `none` for the clean table. It did not. The first version
compared a full 64-char digest against the dump's 16-char truncation, so **every** bucket "mismatched" and it
blamed bucket 0 whatever was actually wrong. Only the two-sided control caught it. Corrupting the recorded
reference reddens 3 of 6 tests; the fixture is restored byte-identical. A missing reference is a panic, not a
skip, and a test that re-ran the dump and overwrote the tracked file was removed during development — a unit
test must not mutate the repo.

### G4 — the launch census, and the answer to the plan's technical unknown

The unknown resolved as written: nothing in the stack can count launches. `mlx-rs` has no step counter, and
`mlx-c`'s entire Metal surface is `is_available`, the metallib path and GPU capture — capture writes a
`.gputrace` bundle, not a number. Python has the real thing (`Trace.exported()["steps"]`, which is what
`tests/test_moe_grouped_verify.py:1000` asserts with), so the port would have been landing its dispatch-count
claim against an instrument that exists only on the side being replaced.

`crates/mtplx-mlx/src/launches.rs` is the port's own. MLX is lazy — one graph node per op call, one kernel per
node at eval — so counting steps at the call site measures the same quantity Python's counter does. It does not
count Metal encoders or command buffers, which MLX batches. Saying which of the two you are counting is the
difference between a launch claim and a queue claim.

Wired at every dispatch site in the block: tile kernel, FWHT32, `gather_qmm`, `quantized_matmul`, dense
`matmul`, row-stable, and the stock elementwise/reduction ops in `SparseMoe::forward_observed` and `switch_glu`.
**The stock ops are the load-bearing part.** A census of custom kernels alone would report a dozen steps where
the block runs several times that, understating the baseline and inflating any future reduction — the one error
a launch counter must not make, because it fails in the direction that flatters the project.

Per #60, the tile site encodes the compiled specialization (`PAIR × MAPPED × OUT_H32 × HAS_OUT_SIGNS`, twelve
named variants) instead of counting "a tile launch".

Coverage is proved, not asserted. Injection tests show the census is *sensitive*, but injection cannot show that
production reaches `note` — a lane wired to a counter no dispatch site calls injects perfectly and reports zero
for real work. So `the_real_kernel_lanes_reach_the_census` runs a real fused projection and additionally
**cross-checks against `take_tile_calls()`**, #59's tally incremented at a different site. Two counters from two
places agreeing is stronger evidence than either alone, and if they ever disagree one is lying.

Evidence that the instrumentation changed no arithmetic: `cargo test -p mtplx-qwen4` → **185 passed, 0 failed**.
The existing MoE and parity tests are the oracle for that claim, not my say-so.

### The bug Stage 0's own gate found in #58

`token_experts` subtracted a weight *before* testing whether the draw had fallen inside it. When the draw lands
in the first expert's share — which is exactly what a concentrated profile does often — it underflows:

- **debug** (overflow checks on): panics. `cargo test -p mtplx-mlx --test lut4_pairing` has been **red on trunk
  since #58 landed**, because every gate this session ran used `--release`.
- **release**: wraps to ~2⁶⁴, fails the next comparison, walks straight past the hottest experts. The profiles
  drew *less* concentrated than their labels claimed, while the ordering assertions still passed — ordering is
  insensitive to magnitude.

Proven load-bearing by re-installing the old scan with overflow checks off (#58's exact conditions): the printed
census reproduces #58's recorded table **exactly** — `zipf1.0` 3–1,762, `zipf1.5` 4–2,283, `hot8` 1–1,998,
`hot16` 2–1,082, `hot64` 3–301. Fixed: 6–1,897, 5–2,401, 6–2,025, 2–1,104, 3–309.

**What this does not undo.** #58's claim was that no profile flips the *sign*; the corrected distributions are
the same order of magnitude, `even`/`uniform`/`pinned` never touched that code path, and #60 identified the
actual mechanism (`MAPPED`), which a sampling bias cannot have caused. So the falsification stands. What it does
mean is that #58's table was generated by profiles whose labels overstated themselves — which is why the census
is now **printed** under `--nocapture` rather than being implicit in the names, and why the ladder assertion was
never sufficient on its own.

### Two process lessons, both from code written the same day

`ref_arm_window.sh` failed `bash -n` and looked correct while its quiet gate was **completely inert**: BSD awk
has no "read the program from stdin" mode, so a heredoc-fed gate prints "no program given" and evaluates
nothing. Separately, its swap ceiling (8 GiB absolute) was invented; this machine sits at **7.43 GiB used, flat
across four samples** with production's model resident, so the gate would have starved forever on ordinary
drift while claiming to guard against storms. Both fixed — program passed as an argument, and the gate moved to
swap *movement* (>0.5 GiB growth between two samples), which is what actually invalidates a window.

`GUARD_SELFTEST=1` now executes the shipped file's own `room()` and `swap_used_gib` against the live machine and
six forced-hostile inputs. It exists because the earlier verification of that gate extracted the awk text and
ran it separately — which tested my extraction, not the script. A guard tested only against an idle machine has
never been tested.

## The reference arm: the cheap measurement came back the opposite way round (measured 2026-12-20, `results/ref-arm-20261220-223452`)

The Stage 0 section above quoted the plan's own settling measurement: *"run Python's fused arm through the same
traced reference the token gate uses and record how far its tokens diverge from its stock arm at served shapes,"*
with the prediction that *"the digests already localize the divergence to the 61-token case (2,105 and 8,249
agree), so if fused-vs-stock differ only at short prompts the re-pin is nearly free."*

Done via `ref_arm_window.sh` → `kl_bisect.py --mode bare`, full Optimized-Speed pack, 16 steps, three served
shapes, bit-identity decided (no threshold chosen). The base arm is production's default — fused on — and each
probe pins one lane off.

| case | `MTPLX_FUSED_GATE_UP` off | `MTPLX_QWEN4_MOE_COALESCED` off |
|---|---|---|
| `ledger-61` | **identical** | **identical** |
| `ledger-2105` | **identical** | **identical** |
| `ledger-8249` | diverges at step 6 (10 of 16 tokens) | diverges at step 6 (10 of 16 tokens) |

`mean_kl` 4.622e-03 / 5.690e-03, `max_kl` 0.080 / 0.105.

**The prediction was backwards.** The divergence is not confined to the short prompt — the short prompt and the
2,105-token prompt are *bit-identical*, and the only case that moves is the 8,249-token one. Both lanes move the
same case at the same step, which is the bit-identity signature of what `results/lane-speed-*` saw as timing
indistinguishability: turning pairing off also declines `moe_grouped_verify`, so the two levers are coupled
rather than separately expensive.

**What that does to the decision.** It does not reverse the recommendation — grading the grouped-lane port against
Python's **fused** arm is still the arm the live service computes, and matching it should *remove* the
long-prompt mismatch rather than create one. What it kills is the "nearly free" qualifier, and it moves the cost
to the worst possible place:

- The re-pin must **re-baseline the long-prompt gates**, not the short one. The 2,105 and 8,249 shapes are where
  served volume and the existing parity record live, so this is a real change to what parity means, not
  bookkeeping.
- The earlier "2,105 and 8,249 agree" localization was a **port-vs-Python** observation. It does not transfer to
  **fused-vs-stock**, and it was quoted here as if it would. That is the same error class this session kept
  hitting: reusing a number from one comparison as evidence in another.
- These are two single-lane pins, not the full stock arm. `stock.env` turns off more than these lanes (it runs
  9.9–11.4 ms slower than production), so full fused-vs-stock divergence is **at least** what is measured here.
  A three-token-generation probe on 16 steps is a floor, not a bound.

**Decision, stated so a kernel PR does not have to relitigate it:** re-pin the grouped-lane port to Python's
fused arm and keep the stock arm as a secondary record — but land the re-baselining of the long-prompt gates
*in the same PR as the reference switch*, not after it, because an unexplained long-prompt digest change is
exactly what reads as a regression in the record. Stage A/B/C can now start without carrying this question.

### One more inert guard, in code written the same hour

The first version of this window's verdict printed *"diverge ONLY on the short case (0 probe(s))"* — a confident
conclusion from an empty evidence set. It classified by searching the probe **label** for case names; labels are
configuration names and `kl_bisect` aggregates cases away, so both sets were empty and `not long_` was
trivially true. Fixed to read per-case `output_ids` from the traces, and to refuse classification below two
observed cases. The "(0 probe(s))" in its own output is what made it visible. Same for `restore()`, which slept
5 s and then warned that production had not come back when it was merely still loading the pack.


## The per-layer launch baseline: 39.9 counted steps a layer against Python's 3 (measured 2026-12-21, `results/class-timing-20261221-084227`)

G4's census exists to produce this number, so it is now measured on a full pack rather than read from code. The
section above this one estimated *"on the order of 15-17 device ops per projection, so ~55-75 per MoE layer"*,
and was explicit that *"that count is read from code, not counted on the GPU. It is not the number to quote as
the prize — the +5.5 ms A/B is."* Both halves of that caution turned out to matter.

**`Class::Moe` = 1595 graph steps per round over 40 layers = 39.88 per layer.** Python's `moe_grouped_verify`
collapses the same block to **3** at M≤3, **4** at M=4..10, **5** at M=11..16
(`tests/test_moe_grouped_verify.py:1000`, asserted on `len(tr.exported()["steps"])`).

| verify rows | port per layer | Python per layer | ratio |
|---|---|---|---|
| 2 | **39.88** | 3 | 13.3× |
| 4 | **39.88** | 4 | 10.0× |
| 8 | **39.88** | 4 | 10.0× |
| 16 | **39.88** | 5 | 8.0× |

Identical in **all eight blocks** (rows 2/4/8/16 × histories 128/2048) and across all 25 rounds of each — the
run errors if a class's per-round count varies, so the stability is asserted, not eyeballed.

### My first reading of this number was wrong by half, and the direction was the dangerous one

The initial run reported **18.53 per layer**, and I nearly shipped it. It was an undercount: the census counted
the tile *launch* but not `kernels::schedule()` (a `scatter_add`, two `cumsum`s, two `concatenate`s and the
zeros around them — **610 steps, 15.25 per layer**) nor the arrays bound to template flags the kernel never
reads (**244 more, 6.10 per layer**). Both run once per projection, 61 times per round.

That is the undercount direction, which is the one that matters: a baseline too small makes the grouped lane's
future reduction look larger than it is. The census's own coverage test caught it — I strengthened it to assert
`lut4.schedule >= 10` per tile launch precisely so this cannot regress silently, and the same test is what
forced the site renaming (`lut4.bind.*` separate from `lut4.tiles.*`) after adding the new sites broke the
cross-check against `take_tile_calls()`. An instrument that only ever agreed with itself would have passed both
times.

### Where the 39.88 actually goes

| family | per layer | what it is |
|---|---|---|
| `lut4.schedule.*` | **15.25** | row/tile index built from scratch per projection — pure dispatch, no kernel |
| `stock.*` (9 kinds) | **10.00** | router softmax, argpartition, renorm, `expand_dims`, `squeeze`, `swiglu`, `multiply`×2, `add`, `sigmoid`, `sum` |
| `lut4.bind.*` | **6.10** | 4.58 zeros binding flags the kernel never reads (`_no_bias`, `_no_map`, `_no_signs`) + 1.53 reshape **views** |
| `row_stable.kernel` | **5.00** | the five quantized projections: router, shared gate/up, shared down, shared-expert gate |
| `lut4.fwht32` | **1.53** | rotation kernel: 40 gate/up + 21 down |
| `lut4.tiles.*` | **1.53** | the actual tile launches: 40 paired gate+up, 21 unpaired down |
| `affine.gather_qmm` | **0.48** | the 19 affine down projections |

**Only 3.05 of the 39.88 are tile and rotation kernel launches.** The remaining 36.8 are index construction,
placeholder arrays and elementwise glue. Subtract the 1.53 that are views rather than dispatches and the honest
"steps that reach Metal" figure is ~38.3. This is the quantitative form of the plan's mechanism claim: Python's
lane wins not by having a faster kernel but by not building any of that per projection.

The 23 sites sum to exactly 1595, and the five disjoint classes sum to exactly `whole` (1686), so the census is
internally closed. **`moe` is 94.6% of the port's counted verify forward.**

### What this does and does not settle

- **The prize stands, and is larger in dispatch terms than the plan's estimate implied** — but the plan was
  right that the dispatch count is not the value. The value figure remains the **+5.09/+5.52/+5.54 ms a token**
  A/B; 39.88 vs 3 explains *why* a win exists, per that section's own warning.
- **The count is row-invariant, and that is a finding.** 1595 at 2 rows and at 16 rows means the marginal drafted
  row costs **no additional dispatches** — its 1.4-2.8 ms is the same steps doing more work, not more steps.
  The invariance is *not* the plan ladder being flat: `RowStable::active()` forces the unsorted path at every
  width here, so `argsort`/`take_axis` never enter. The served prefill remains width-dependent (#58/#60).
- **The 21 lut4 / 19 affine down split now has a machine count**, matching the manifest and `moe.rs` reading from
  #59 — 21 `tiles.apart.mapped` + 19 `gather_qmm` = 40.
- **The verify path launches `MAPPED=true` tiles** where #60 established the served prefill gate/up is
  `MAPPED=false`. Same kernel source, different specialization per path — which is why the site names encode it.
- `moe_routed` alone is 1075 (26.9/layer), so the shared expert + router + combine is 520 of the 1595 (33%). The
  grouped lane must fold all of it to reach 3.

### Two limits on the figure, stated rather than buried

1. **Unit.** This counts **graph nodes created at counted call sites**, not verified Metal kernels. Nodes that are
   views (`reshape`) are named separately so they can be excluded; conversely MLX may fuse or batch some
   dispatches, so the count is a step count in the same sense as Python's `exported()["steps"]`, not a queue
   depth. A strict apples-to-apples ratio against Python would also count Python's *stock* block under the same
   definition — not yet done; 39.88 vs 3 is port-steps vs Python-fused-launches.
2. **Coverage.** `ple_hyper` reports **no counters on this path — unmeasured, not zero**: its PLE and
   hyper-connection work reaches Metal through `hc_q8` dispatch, which is not wired. `gdn`, `attention` and
   `head` show one site each (their linear/row-stable lane). So 1686 is a lower bound for the whole forward,
   while 1595 for `Class::Moe` is complete for the block — every site inside `SparseMoe::forward_observed`,
   `Lut4Switch` and `kernels::tiles` is counted.

**Timings from this run are void.** Load reached 35-40 from an unrelated `ln2_logger perf --events 10000000`
process at 53-69% CPU; the ms columns in the artifact must not be quoted. Step counts are deterministic code
paths and are unaffected. The authoritative timing figures remain the 2026-12-19 class-timing run and last
night's sweep.

## Python's remaining kernel lanes are in the port; their milliseconds are not measured (built 2026-12-25)

The grouped three-launch expert block above is built, and so are the lanes that decide a drafted round and the
first token. `rust/tools/parity/README.md`, "The rest of Python's lanes in the port", lists each with its switch
and what its bits were held to.

- **Decode and verify:** the expert block at any row count for the trunk and the MTP head, stream reads in three
  launches, the GDN step in one, the cut draft vocabulary, and drafts launched depth by depth.
- **Sampled requests can draft with the MTP head**, Python's fallback. Production's flags name that mode
  (`--generation-mode mtp --depth 2`), but `MTPLX_SPECULATION_MODE=auto` loads the block drafter for this pack, so
  the arm that stands for production is `--block-width N --sampled-speculation`, as the sections above have it.
- **Block-drafted rounds, production's own mode:** the drafter's layers by Python's kernels, its drafts scored on
  the same 65,536-row 4-bit head, and sampled verifies computed with their rows together. Production's log shows that
  head installed at every start. At width 4 a whole proposal is Python's bit for bit.
- **The rows' ranks in two launches.** The port's first version took four to nine times Python's time on the same
  rows, which had cancelled what the drafter's kernels won.
- **Prompt chunks:** the GDN's work around its recurrence, the wide stream read, the expert block's last steps,
  dense multiplies for wide projections, launches inside a chunk, and the narrow tile plan.
- **Forwards launch layer by layer** (`MTPLX_QWEN4_LAUNCH_AHEAD`, now 1): on 12 layers of the pack that took about
  0.6 to 0.7 ms off a token and off a verify of 4 rows, and 0.27 ms off a block draft. On the slice the round
  is then bound by the GPU, which argues against item 13's replay engine; the full pack decides.
- **Two bugs found on the way**, on `main` since 71e8e9e1: sampled one-token requests were decoded greedily, and
  a lane that left a batch could repeat a stale token.

Not ported:

1. Python's tiled affine `down` of the prompt experts, on 19 of the 40 layers.
2. The QSA launch cuts: the epilogue, `rows_attend`, the select widths, the pooled update and the block top-k.
3. Python's 4,096-row prompt chunks. `MTPLX_PREFILL_CHUNK_SIZE=4096` gives the port the same spans, so that one
   is an arm to time, not code to write.
4. Python's own 4-bit multiply for blocks of 5 or more rows (`nax_q4_matmul`), which serves widths 6 and 8.
5. Python's deferred commit (`gdn_deferred_verify`): the kept rows' recurrence inside the next verify's launch.

**What decides it:** one quiet window with block-drafted arms, greedy and sampled, beside the one-token ones, and
each lane switched off by itself. Until then this section claims bits and launch counts, and no speed.
