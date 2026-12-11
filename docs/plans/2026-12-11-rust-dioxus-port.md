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
| Linking the wheel's `libmlx.dylib` | **Default.** `rust/.cargo/config.toml` sets `MLX_SYS_PREBUILT` to the runtime venv's `mlx` and an rpath to its `lib/`: 16 s builds instead of about 3 min, the identical dylib and metallib Python runs, and release MLX in debug builds. A shipped app must bundle `libmlx.dylib`, `libjaccl.dylib` and `mlx.metallib`. A source build of the same tag gave bit-identical results in the mlx-rs audit. |

The workspace pins `pittengermdp/mlx-rs` at `341da145` (branch `mtplx/0.34-fixes`):
tag `v0.34.0` plus five audited changes. Compiled closures retrace per scoped stream
(0.34.0 replays the first stream's graph under `with_stream`), compiled activations
are reused instead of retraced per call, `save_numpy` reports MLX errors,
`Device::info` is wrapped, and MLX can be linked prebuilt. The crate versions stay
0.34.0 / 0.7.0. The audit also found two defaults that differ from Python's and must
be set at every call site: `QuantizedMatmulOptions { transpose: true }` and
`MetalKernelOptions { ensure_row_contiguous: true }` (unless the Python site passes
False). `MLX_ENABLE_TF32` changes f32 matmul results on M5, so both runtimes must see
the same value in a parity run.

C++ primitives and anything else mlx-c cannot express go in a small C++ shim
(`crates/mtplx-mlx/shim/`) compiled with `cc` against the MLX headers mlx-sys builds,
and linked into the same static libmlx. Phase 1 needs none.

### Server: axum 0.8 + tokio

axum (the user's dashboard already uses 0.8.9) with `axum::response::sse`. The model
lives on one dedicated engine thread, mirroring the Python owner thread; HTTP handlers
send it typed work items over a channel and receive tokens over a bounded channel. Phase 3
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
    mtplx-mlx/               mlx-rs re-export, QuantLinear, shard loader, metal_kernel wrapper (+ C++ shim later)
    mtplx-pack/              typed pack config (config.json, mtplx_runtime.json, quantization map), tokenizer, Qwen4 encoder, reasoning split
    mtplx-qwen4/             Qwen4 text model: embeddings + n-gram PLE, hyper-connections, GDN, attention + QSA indexer, MoE, head; caches
    mtplx-engine/            engine thread, prefill/decode loop, sampler, stops (later: MTP, block draft, V3 scheduler, session bank)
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
(`block_drafter/`: 5-layer drafter over taps from target layers 19–35, block 8, pairwise
selector) with multi-width verify and adaptive depth. Parity: greedy output identical
to phase 1 AR (speculation is lossless at temperature 0); acceptance rate within 2
points of Python on the same prompts; tok/s reported next to Python's.

### Phase 3 — V3 scheduler and concurrency

Continuous batching up to 16 lanes, chunked prefill with SRPT + DRR fairness, short
prefill fast track, decode micro-batches, cancel, priorities. Includes both head-of-line
fixes now on `fix/qwen4-concurrent-head-of-line`: a long prefill yields to the
scheduler after every chunk (`MTPLX_PREFILL_V3_YIELD_STEPS`, default 8), and a stream
whose session the client did not name closes without waiting behind another request's
generation for its end-of-turn save (`MTPLX_STREAM_COMMIT_WAIT_BUSY_S`, 0.5 s). Parity:
each request's greedy tokens under concurrency equal its solo run; the latency tests
from that branch (small request during a 22K prefill and during decode) meet the
fixed Python numbers on the same machine.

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
f-strings to Rust; MLX 0.32.2 headers are vendored. The C++ primitives go in the shim;
`ple_ssd.mm` is rewritten in Rust; the replay engine is reconsidered last (it is speed
only). Parity: each kernel bit-identical to the Python kernel on recorded fixtures; end
to end tokens identical with every lane on; tok/s at or above Python on M5 (BF16 pack)
and M2 (FP16 pack).

The Qwen4-35B-A3B items, in the order the measurements in
`docs/plans/2026-12-11-rust-port-optimization.md` (sections 4–5) put them. Each gets its
own switch.

1. **GDN `wide` recurrence** (Python's `gdn_recurrence_wide`). Prefill +3–7% per chunk,
   and −0.15 ms per 8-row verify on M5, −0.45 ms on M2 fp16. No gain at 1-row decode on
   either Mac. rms_rel 2e-5 against the stock recurrence.
2. **Chunked-WY GDN recurrence on NAX**, for prefill chunks of 512 rows or more, M5 only.
   +7–10% per chunk, and it makes a 4,096-row chunk worth it. rms_rel 1.2e-3. It needs
   NAX intrinsics, so it goes in the C++ shim rather than `fast::MetalKernel`.
3. **PLE prefetch.** One `madvise(MADV_WILLNEED)` per prefill chunk, issued a chunk
   ahead, plus a one-step-ahead prefetch at decode. Cold rows go from 0.33 to 0.06 ms per
   token on M5, and from 4.0 to 0.18 ms on M2.
   - It changes no math, so it can land before this phase.
   - A resident 12.8 GB table is the alternative. It would also let the PLE gather run on
     the GPU, so the decode loop could build step N+1 from a lazy token, which Python
     cannot do either.
4. **QSA lanes**: the indexer and sparse attention past 2,048 tokens, with phase 3's QSA
   cache.
5. **GQA-sharing decode SDPA for verify rows**: load each K/V block once for all query
   rows of its KV group. Estimated −1 ms per 8-row verify at the 2K budget on M5, and
   −2.5 ms on M2. Python has no such kernel; it changes the reduction order.
6. **`mask="causal"` SDPA**, plus Python's pad16 rule for 5–15 verify rows on NAX. This is
   MLX's NAX attention kernel: prefill attention 1.5–2.6× faster on M5, rms_rel 4e-3.
   - Python's Qwen4 path also uses a mask array, so this changes both runtimes.
   - It is a switch in `attention.rs`, not a kernel to port.
   - On M2 `causal` is bit-identical. It was faster at 3 rows, and slower at 8 rows and
     at prefill widths.

Items 5 and 6 have no Python kernel to match. Their gate is the KL and greedy check
against the stock arm on the parity cases.

### Phase 6 — full UI and API breadth

The Dioxus app replaces `apps/MTPLXApp` and `dashboard/`: model catalog and pull,
start/stop, chat, settings, metrics, thermal. Remaining routes: `/v1/completions`,
`/v1/responses`, `/v1/messages` (+ `count_tokens`), embeddings, rerank, admin, settings,
`/v1/mtplx/*`, metrics stream; tool-call parsers (Qwen XML, Pythonic), reasoning effort,
logprobs; the `mtplx` CLI commands people use (serve, pull, list, settings, doctor).
Parity: route-by-route contract tests against recorded Python responses.

### Phase 7 — the rest, then retiring Python

Other model families (Qwen3.5/3.6 A3B, Laguna, DeepSeek-V4, Inkling, Gemma4 pair),
vision, forge (pack building), benchmarks, thermal/fan control, S-Mode. Python is
removed only when every family the user serves has passed its parity phase.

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
  phase 3 with the scheduler.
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
  (`queued_requests` in `/health`). Concurrency is phase 3.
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

## 6. Operating rules for the port

- Parity runs load one extra copy of a model on MP-M5 at a time, only with the user's
  yes after checking free memory; never on MP-M2 (one engine only), and the production
  engines are never stopped, restarted or reconfigured.
- Builds use `CARGO_TARGET_DIR=rust/target` (the global `~/.cargo-target` mixes crates
  of the same name), and `df -h` is checked before heavy builds.
- No AI attribution in branches, commits or PRs; Conventional Commits.
