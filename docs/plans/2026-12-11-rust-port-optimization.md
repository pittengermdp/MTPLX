# Qwen4-35B-A3B forward pass: what to change in the Rust port, and how to tune it per Mac

Date: 2026-12-11. Inputs: the port plan (`docs/plans/2026-12-11-rust-dioxus-port.md` on the
port's branch), its phase 1 model (`rust/crates/mtplx-qwen4`, `rust/crates/mtplx-mlx`) and the
Python fork (`mtplx/models/qwen4_exp.py`, `mtplx/kernels/*`). Benchmarks:
`scripts/bench/qwen4_port/`, results JSON in `scripts/bench/qwen4_port/results/`.

Everything below was measured on synthetic tensors of the real shapes, with MLX 0.32.2 from the
MTPLX runtime venv: the same MLX release that mlx-rs 0.34 / mlx-sys 0.7 build. MLX dispatches
the same Metal kernels for the same op, dtype and shape from Python or from mlx-c. So a
spelling that is bit-identical here is bit-identical from Rust. The one exception is the
`mx.compile` boundaries; see section 3. No second model copy was loaded on either Mac.

## 0. The short version

1. **At decode and verify widths, the step is bound by launches, not by memory bandwidth.**
   - A rows=1 step reads 3.94 GB of weights. At the measured copy bandwidth that takes
     8.6 ms on MP-M5 (~460 GB/s) and 11.6 ms on MP-M2 (~340 GB/s). The stock graph takes
     14.2 ms and 22.7 ms.
   - The stock graph has 3,525 kernel launches per token. A dependent launch costs
     2–5 µs (measured).
   - Every decode recommendation below therefore cuts launches. None of them cuts bytes.
2. **Plain mlx-rs rewrites, with no custom kernel, cut launches by 32% (3,525 → 2,393).**
   - MP-M5 bf16: step **14.2 → 12.9 ms** at ctx 1024 (70.4 → 77.4 tok/s, +10%) and
     15.6 → 13.6 ms at ctx 8192 (+15%); verify rows 3 and 8: −8% and −5%. Logits
     bit-identical at rows 1, 3 and 8 in every run.
   - MP-M2 bf16: step **22.7 → 19.9 ms** (+14%) at ctx 1024, and 24.3 → 21.4 ms (+14%)
     at ctx 8192, with `all` (`all+` is 0.2–0.3 ms slower on M2).
     - Bit-identical at rows 1.
     - At rows 3 it is bit-identical at ctx 1024 only. At rows 8 it is not: the in_proj
       concat crosses the qmv/qmm switch (point 3).
   - MP-M2 FP16 pack: 22.0 → 19.3 ms at ctx 1024. That variant uses fold4 and fused
     sigmoids, which are not exact in fp16, so the fp16 identity list of section 3 applies.
   - The rewrites are: a hyper-connection read and write fused with `compile`, a RoPE
     table, a preallocated KV cache, fused GDN glue, a compiled router, and concatenated
     projections.
3. **Bit-identity depends on the GPU, the dtype and the row count, so each fusion needs an
   identity gate per (GPU, dtype, rows).** Three mechanisms break it, all measured:
   - **JIT sigmoid differs from MLX's precompiled sigmoid** by 1 f32 ulp in 24–31% of
     inputs, on both GPUs (exp, softplus and arithmetic do not differ). Any fusion that
     pulls a standalone `sigmoid` into a compiled kernel can therefore flip a bf16 bit. In
     bf16 this happens only at boundary inputs such as −6.84375; in fp16 it happens far more
     often.
   - **`quantized_matmul` switches from qmv to qmm at a row count that depends on the
     output width N and on the GPU.** So concatenating projections changes the kernel at
     some row counts. On M2 that is rows 6–32 for the GDN in_proj; on M5 nothing in the
     rows tested.
   - **Power-of-two weight folds are exact in bf16 but not in fp16** (subnormals).
4. **The MoE sort threshold is already right on M5.** Sorted and unsorted `gather_qmm`
   give identical bits up to 64 tokens on both GPUs, so the threshold is a free choice.
   The stock code sorts from 8 tokens (64 routes).
   - MP-M5 (v2): sorted is no faster at 1–4 tokens. Keep 64 routes. An earlier v1 run
     said otherwise; section 1 explains why that run was biased.
   - MP-M2 (v2): sorted is within ±4% of unsorted at 2, 4 and 6 tokens, and slower at 3
     (and at 1 in bf16). Keep 64 routes there too.
5. **Prefill.**
   - Measured throughput (synthetic trunk, bf16, chunk 2,048):

     | Mac | stock | with the best recurrence lane |
     |---|---|---|
     | MP-M5 | 3,204 tok/s | 3,641 at chunk 4,096 (+14%) |
     | MP-M2 | 894 tok/s | — |
     | MP-M2 on the FP16 pack | 1,192 tok/s | 1,255 |

   - The recurrence lanes change numerics:
     - Python's `gdn_recurrence_wide`: y rms_rel 2e-5, rounding level.
     - The chunked-WY NAX kernel (M5): y rms_rel 1.2e-3, so it needs a KL gate.
     - In isolation, at 2,048 tokens, they cut the recurrence 2.1× (`wide`) and 3.2×
       (WY-NAX) on M5, 1.2× on M2 bf16 and 2.0× on M2 fp16. In a sustained chunk the
       recurrence is a smaller share, and they add +3–10% per chunk.
     - At decode (1 row) `wide` gains nothing on either Mac (section 4.5).
   - Exact levers:
     - Dequantize-then-GEMM for the dense projections at 512 rows or more: bit-identical
       on both GPUs. On those GEMMs it is 1.37× on M2 bf16, but only 1.1–1.15× on the M2
       FP16 pack and on M5, where q8 `qmm` already runs at 50+ TFLOPS.
     - A compiled router: bit-identical; at 2,048 rows 1.06× on M5, noisy on M2.
     - A preallocated KV cache.
   - Chunk 2,048 is the knee on M2 in both dtypes. On M5, 4,096 pays (+7%) only with the
     WY-NAX recurrence.
6. **MP-M2 should keep the FP16 pack.** It decodes 3% faster than the 8-bit bf16 pack,
   verifies 9% faster at 8 rows, and prefills 1.33× faster. M2 has no native bf16
   arithmetic: the stock GDN recurrence is 1.2× faster in fp16 at 2,048 tokens. Its tuned spellings must use the fp16
   identity list in section 3, which is shorter than the bf16 one.
   The port cannot load an FP16 pack yet: its PLE loader accepts only BF16 n-gram scales
   (section 9.2, row 21 of section 5).
7. **Long context.**
   - The concatenating KV cache copies the whole cache every token, whatever QSA selects.
     A step-grown cache is exact. In the full step it saves 1.1 ms at 8K on M5 and 0.8 ms
     on M2 (bf16). The per-layer bench puts it at 5–8 ms per step at 64K.
   - Past 2,048 tokens the pack's QSA indexer limits each attention layer to a
     2,048-key budget, so dense SDPA cost stops growing there.
   - At 8 verify rows MLX's vector SDPA re-reads K/V for every query row (2,048 keys on
     M2: 3.8 vs 1.2 ms for 10 layers). Folding the rows into the head axis does not help:
     MLX already does that for 3 rows. Fixing it needs a GQA-sharing kernel (phase 5).
8. **PLE n-gram rows are an SSD problem at prefill.** 16 cold rows cost 6.3 ms per token
   (48 page faults in series) against 9 µs warm. One `madvise(WILLNEED)` over a whole
   chunk's pages first brings that to 0.18 ms per token on M2, 22× faster than serial and
   2× faster than threaded `pread`. Keeping the 12.8 GB table resident also fits on both
   Macs (section 4.7).
9. **Where the port is slower than Python today, and what closes the gap.** The baseline
   in this report is the port's phase 1 graph, not Python's production path. The port
   must at least match Python. Of four suspected gaps, two were real after checking
   Python's source; both are fixed on the branch `feat/rust-port-python-parity`:
   1. **Attention mask: no gap.** Python's Qwen4 dense attention also builds a boolean
      `tpos <= qpos` array (`qwen4_exp.py`, the dense mask path). Its pad16 rule applies
      only to `mask="causal"` calls, so it never fires there, and the port's mask array
      matches Python. `mask="causal"` would make M5 prefill attention 1.5–2.6× faster in
      both runtimes, but it changes the numerics on M5 (rms_rel 4e-3). That makes it a
      phase 5 option behind a KL gate (section 4.2), not a fix.
   2. **Recompiles: already fixed.** The port caches each compiled helper per thread and
      stream (commit 581177b0, `cached_compile!`).
   3. **KV cache: fixed.** The concatenating cache becomes mlx-lm's step-grown `KVCache`
      (the class Python's `QSAKVCache` extends). That saves 1.1 ms per step at 8K on M5,
      and about 5 ms at 64K (section 4.3).
   4. **Eval: fixed.** The port made three synchronous evals per step: logits, then cache,
      then the sampler's argmax. It now makes one `async_eval` of logits and cache, like
      Python's `mx.async_eval(logits)`, and starts step N+1 before it streams token N.
      Neither runtime can build step N+1 before token N reaches the host, because the PLE
      hashes token ids on the CPU (section 4.9).
   With fixes 3 and 4 (and mlx-lm's `trim` for phase 2), the port still matches Python's
   stock arm bit for bit on MP-M5. The full model gave 3 of 3 cases identical with a
   0.0000 top-1 logit gap at every step. The 4-layer slice gave the same, and all 27 dumped
   arrays of the first 4 forwards were exact. The binary was built from `fb89255d` in its
   own target dir during the run. This Mac's cargo builds to a shared `~/.cargo-target`, so
   `rust/target/release/mtplx-rs` can be a stale binary from another commit.
   5. **Python's custom kernels**: `gdn_recurrence_wide`, the WY-NAX recurrence, the PLE
      prefetch, the fused QSA lanes and the row-stable verify `quantized_matmul`. These are
      planned as phase 5 items in `docs/plans/2026-12-11-rust-dioxus-port.md` (sections
      4.5–4.7 and row 20 here).

   Measured since on the real model (section 9). On MP-M5 the port decodes as fast as
   Python's in-process AR loop or faster: 18.5 against 18.7–18.9 ms per token after a
   56-token prompt, and 17.4 against 18.9–19.0 ms after 1,543 prompt tokens. It writes the
   same text as Python's stock arm on both prompts. Fix 4 is worth 1–2% per token. Fix 3 is
   below the noise at these context lengths, as section 4.3 predicts.
   - **That Python arm is not the served path.** It is `bench_python_ar.py`'s in-process
     `generate_ar`, which applies no runtime profile. Python's server applies one at start
     (`apply_profile_env`, `mtplx/server/openai.py`).
   - (Corrected 2026-12-12; figures from item 13's record, 2026-12-13.) Phase 5 item 13
     ran Python's server, with production's flags and runtime profile, against the port
     under matched 48 GiB caps (`docs/plans/2026-12-11-rust-dioxus-port.md` section 7,
     "Replay engine measurement"). One-token decoding, from a 68-token prompt to 22.5K
     tokens: Rust (`ec5d7a3b`) at 16.31–18.92 ms per token, Python at 13.50–15.82 with its
     replay engine off and 14.20–15.96 with it on. On the served path the port is 2.5–3.1
     ms per token (17–21%) slower than Python with the engine off. With drafting the gap
     is wider: row-stable `cc06420d` (item 6) is 38–72% slower per token in MTP3 and
     block-8. This study did not re-measure that run.
10. **Full-model benchmark (section 9).**
   - MP-M5, Quality pack, greedy:
     - Phase 2's speculative modes reproduce the AR text exactly. On the long prompt, MTP
       depth 3 is 14% faster than phase 2's own AR and block width 8 is 32% faster. On the
       short prompt both gain under 2%.
     - Row-stable verify is what keeps them exact, and it costs 3.5 ms per token at MTP
       depth 3 and 4.5 ms at block width 8 on the long prompt (15.3 vs 11.8 and 13.2 vs
       8.6 ms). Without it the text drifts from AR. Doing it in one launch per op (row 20)
       is the largest exact lever this benchmark found.
     - The slow first token (3.5–3.8 s on 1,543 tokens, against 0.43–0.72 s for Python's
       in-process `generate_ar`) is the PLE n-gram table read from the SSD on first touch,
       not prefill compute (section 9.3). On text it has already seen, the port's head
       prefills 1,588 tokens in 0.50 s, against 0.57 s for Python's in-process defaults,
       which apply no runtime profile. On 1,579 tokens of new text the
       first send takes 2.1–3.9 s longer, as the gather faults the table's pages in one at
       a time.
       Row 10's prefetch is the fix, and the port's plan has it as phase 5 item 3.
   - MP-M2: the port cannot load an FP16 pack. `ple.rs` accepts only BF16 n-gram scales,
     and both MP-M2 packs store F16 (section 9.2). Measured in one pause, Python's stock
     arm decodes MP-M2's 5-bit production pack at 27.0 ms per token and its default arm
     at 33.4 ms: on MP-M2 the default kernel lanes cost 24% in AR, while on MP-M5 they
     gain 1%. Both arms ran in-process without the server's runtime profile, so the
     served numbers may differ.

## 1. Method

- **Shapes.**
  - Hidden 2048 with 4 hyper-connection streams (8192). 40 layers, attention every 4th.
  - Attention: 16 query and 2 KV heads of 256, partial RoPE 64 of 256.
  - GDN: 16 key and 32 value heads of 128, conv kernel 4.
  - MoE: 256 experts, top-8, width 512, shared expert 512. Vocab 248,320.
  - Weights: 8-bit affine group 64; HC and PLE projections dense.
  - The synthetic trunk (`qwen4_synth.py`) builds 2–6 distinct copies of each layer kind
    and one expert set. Per-step weight bytes match the real model, since each layer still
    reads its weights from DRAM; the copies bound memory.
- **Real tensors** were read only where the values matter: a few hyper-connection
  mixers from the pack and the n-gram table, through mmap.
- **Identity.** Every rewrite is compared bit for bit (`uint16` views) with the stock
  spelling on identical inputs and caches. Where the stock spelling is not available,
  the comparison is with the Python fork's kernel.
- **Timing.**
  - Only `mx.eval` is timed; the graph is built outside the timed region.
  - Variants run round-robin. Each round waits for the GPU to be under 15–40% busy
    (`ioreg` "Device Utilization %"), because both Macs run production engines.
  - Min and p25 are reported. Decode-step numbers are p25.
  - **Timing protocol v2.** The first protocol (v1) ran the first variant of each round
    straight after the quiet check, while the GPU was clocked down from idling. On MP-M5
    that inflated the first variant, usually `stock`, by up to 7 ms per decode step:
    - the first M5 decode result, 19.4 → 13.5 ms, was 14.2 → 12.9 ms under v2;
    - it also made sorted MoE look faster than unsorted, which v2 does not confirm.
  - v2 (`common.TIMING_PROTOCOL`, recorded in each results file) runs a 6 ms matmul burst
    after the quiet check and rotates which variant goes first.
  - Every interleaved comparison in this report is v2 unless marked v1; section 7 lists
    the runs still on v1. The isolated single-variant timings (`bench`, the probes) were
    never order-biased.
  - The final MP-M5 runs used a window the top session reserved, with the quiet gate off
    (`BENCH_QUIET_THRESHOLD=101`). The gate otherwise reads the benchmark's own GPU work as
    busy. Load average was 8–25 from other sessions' CPU builds.
- **Machines.**
  - MP-M5: M5 Max 128 GB, `applegpu_g17s`, NAX; max working set 107.5 GiB.
  - MP-M2: M2 Max 96 GB, `applegpu_g14s`; max working set 77.8 GiB.
  - Both run MLX 0.32.2.

Two settings to keep equal between the runtimes:
- **TF32.** These runs use the venv default, `MLX_ENABLE_TF32` = 1 on M5. The mlx-rs audit
  found it changes every f32 matmul, so Rust and Python must see the same value.
- **MLX build.** With the audit's `MLX_SYS_PREBUILT` setup, Rust links the venv's own
  `libmlx.dylib` and `mlx.metallib`. Every kernel-identity result here then carries over
  to Rust unchanged.

Caveat. The synthetic weights are random; real activations differ. Bit-identity results are
exact for the inputs tested. Section 3 lists the mechanisms that can still flip bits on real
data, and the Rust port's parity gate on real prompts stays the authority.

## 2. Where a decode step goes

| | MP-M5 bf16 | MP-M2 bf16 | MP-M2 fp16 |
|---|---|---|---|
| weight bytes per step, rows=1 | 3.94 GB | 3.94 GB | 3.94 GB |
| copy bandwidth (2 GiB copy) | ~460 GB/s | 339–346 GB/s | same |
| bandwidth floor | 8.6 ms | 11.6 ms | 11.6 ms |
| dependent-launch cost (chain of 1000–3000) | 2.1–3.0 µs | 2.5–2.7 µs | — |
| stock step (3,525 launches), ctx 1024 | 14.2 ms | 22.7 ms | 22.0 ms |
| tuned step (2,393–2,574 launches), ctx 1024 | 12.9 ms (`all+`) | 19.9 ms (`all`) | 19.3 ms (`all`) |
| stock / tuned, ctx 8192 | 15.6 / 13.6 ms | 24.3 / 21.4 ms | 23.4 / 20.3 ms |

Hyper-connections alone are 81 reads and 80 writes per token, about 400 launches. Their dense
bf16 weights are 0.66 GB per token, 17% of the bytes. The stock graph is 6,605 nodes; the
python graph build takes 3.0–3.8 ms per step (Rust will be lower, but it is still serial
unless pipelined; see 4.9).

## 3. Identity rules found (these decide what is "Class A" on each Mac)

| Mechanism | Evidence | Rule for the port |
|---|---|---|
| JIT `sigmoid` ≠ AOT `sigmoid` | f32: 255,998 / 1,048,576 (M5) and 319,871 / 1,048,576 (M2) elements differ by ≤ 1 ulp; `exp` 0 differ. bf16 `y*sigmoid(z)` fused: flips only at z = −6.84375 (0 flips at \|z\| ≤ 1σ, 0.1% of elements at σ ≥ 4). fp16 flips more often (gated-RMSNorm fused: 14 / 262,144). | Never move a standalone `sigmoid` into a `compile` or `MetalKernel` that stock runs as its own op. A fusion around it is fine if the sigmoid stays an AOT launch. Likely cause: MLX's JIT compiles with fast math (reciprocal), its metallib without. A custom kernel that must match should use `metal::precise::divide` and be probed. |
| One-op `compile` | A compiled single `sigmoid`/`exp`/`softplus` is bit-identical: MLX does not JIT a one-node graph | Do not read single-op identity tests as proof that fusion is safe. |
| `silu` | Stock `nn.silu` is itself `compile(shapeless=True)`. Fused into a larger compiled graph, it was identical in every test | Keep `silu`/`swiglu` compiled, as the port already does. |
| qmv→qmm switch moves with N | The largest M at which `quantized_matmul` still equals M single-row calls: M2 N ≤ 2048 → 12, N = 4096 → 8, N ≥ 8192 → 5. M5: N ≤ 512 → 12–32, N ≥ 1280 → 1 (`results/probes-2026-12-11.md`) | Concatenating projections is exact only where both sides pick the same kernel. GDN in_proj concat on M2: exact at rows ≤ 5, not at 6–32, mixed at 64–256. On M5 it was exact at rows 1, 3 and 8. Gate concatenation per (GPU, rows). |
| Power-of-two folds | `/4` folded into the HC down weights, `×0.25` folded into quantized scales and biases: exact in bf16 on both GPUs. fp16: 1 element flips at rows 8 (subnormal) | Fold only in bf16 packs. |
| `argpartition` ties | 6.8% of router rows have a bf16 tie at the top-8 boundary | Use MLX's `argpartition` on the same array (gates, not logits). Any other top-k changes which expert wins a tie. |
| sorted vs unsorted `gather_qmm` | Identical up to 64 tokens, different from 128 tokens up (both GPUs, bf16) | Any threshold under 64 tokens is exact. The stock rule (sort at ≥ 64 routes) must hold above that. |

**Measured identity of the full decode step** (logits, `bench_decode_step.py`; each cell is
ctx 1024 / ctx 8192, which use different data):

| variant | M5 bf16 rows 1, 3, 8 | M2 bf16 rows 1, 3, 8 | M2 fp16 rows 1, 3, 8 |
|---|---|---|---|
| kv_step, attn+kv_step, moe | yes everywhere | yes everywhere | yes everywhere |
| hc (compiled read with fold4, compiled write) | yes | yes | no |
| gdn (in_proj concat, compiled prep and post) | yes | yes; rows 3: yes/**no**; rows 8: **no** | no |
| all / all+ | yes | as gdn | no |

Isolation on M2 (`probe_gdn_pieces.py`, `probe_m2_identity.py`):
- **bf16, rows 8:** the in_proj concat is the cause (the qmv/qmm switch).
- **bf16, rows 3 at ctx 8192:** the concat is exact at rows ≤ 5, so the compiled glue's
  fused sigmoid is the cause. It flipped on one dataset and not on the other, which is
  what Class B means.
- **fp16:** only the compiled gated-RMSNorm, which fuses the f32 sigmoid, breaks identity.
  The concat and the compiled prep are exact at rows 1 and 3.
- **fp16 HC:** the fold4 (subnormal) breaks it.

The fp16 Class A list is therefore: the HC concat and compiled read *without* fold4, the
compiled write, the GDN concat (rows ≤ 5) and prep, the gated norm with the sigmoid kept as
its own launch, and everything in the first row of the table.

## 4. Findings by area

Classes:
- **A**: bit-identical, measured.
- **B**: bit-identical on synthetic data, with a known rare flip mechanism from section 3;
  verify on real prompts.
- **C**: changes numerics; a KL or greedy-token gate is needed.

### 4.1 Hyper-connections (81 reads, 80 writes per token)

**Read.** Stock per read: grouped RMSNorm → down [256, 8192] → /4 → silu → up [8192, 256] →
sigmoid → ×streams → mean over 4; plus inject = 2·sigmoid(block_inject/4).

| spelling | change | class | evidence |
|---|---|---|---|
| concat | down ‖ block_inject as one [257…, 8192] matmul, split after | A (bf16 and fp16 at decode widths). M2 rows 2048: not exact (GEMM tiling) | M2 bf16 rows 1: 117 → 100 µs per read+write |
| fold4 | /4 folded into the down weights (exact power of two) | A bf16; fp16 not | |
| compiled | norm-output → silu → up → sigmoid → product → mean as one `compile` | B: it fuses the stock-AOT sigmoid (section 3) | identical in all decode-step runs |
| q8 | 8-bit HC weights (stock qmv) | C: mixed rms_rel 1.5e-2, and *slower* (qmv with K=256) | M2: 213 vs 117 µs |
| Python `hyper_connection_v3` | 8-bit fused read, rows=1 only | C: rms_rel 1.4e-2 (KLD 0.0003 per its docstring) | M2: 8.3 ms per token for all reads and writes vs 6.5 ms for the compiled bf16 version |

**Write.** `streams + (block[...,None,:] * inject[...,:,None]).reshape` as one compiled
broadcast-multiply-add: A on both GPUs and dtypes, 34 → 30 µs per write on M2.

**Whole token, all HC work** (protocol v1; the decode-step runs of section 5 are v2):
- M2 bf16: 7.5 ms stock, 6.5 ms with the concat+fold4+compiled read and compiled write.
- M2 fp16: 7.1 → 6.0 ms.
- M5 bf16: 4.99 ms stock, 5.64 ms tuned at p25 (min 4.88 for both). There is no gain in
  isolation on M5: each read is 100–150 µs either way, near the eval floor. The step-level
  gain on M5 comes from the other rewrites.
- M5 q8 HC weights: 12.9 ms; Python `hyper_connection_v3`: 5.5 ms. Neither pays.

At prefill widths on M5 (512 and 2,048 rows) the compiled read's inject output flips
bits: `2·sigmoid(block_inject/4)` runs through the JIT sigmoid. The concat and fold4 stay
exact there, and on M5 the concat is exact even at 2,048 rows.

**Stream mean fold (`mean_fold`).** The `mean` over 4 streams becomes a `sum`, and the
×0.25 moves into the consumers' quantized scales and biases. Exact in bf16; part of `all+`.
It is worth about 1 launch per read, and sits within noise on the step.

**Mapping.** `mtplx-mlx` gets a `compile`d `hc_read(x, norm, cat4, up)` and `hc_write`. The
fold and concat happen once at load time in `mtplx-pack` / `mtplx-qwen4::hyper`. To make the
read Class A, keep `sigmoid(up_out)` as its own op and compile the rest. That costs one more
launch per read. Measure that version with the parity gate before choosing the B version.

### 4.2 Attention (10 layers)

**Gated output fold.** The gate is input dependent, so it cannot fold into `o_proj`. What can
be done: fuse the transpose/reshape with `out * sigmoid(gate)` in one compiled epilogue. That
is B: it fuses a stock-AOT sigmoid, and flips are possible where the gate equals −6.84375. The
exact form compiles only the transpose and multiply, with the sigmoid as its own launch.

**q/k RMSNorm + partial RoPE.**
- A RoPE cos/sin table computed once, in the stock op order, then sliced per step: A
  (positions 5, 1,000 and 65,000 checked). It removes the per-call arange, outer product,
  concat, cos and sin.
- Compiling norm, rope and transpose together: A.

**q ‖ k ‖ v concat** (one [9216, 2048] qmm):
- A at rows 1/3/8 on both GPUs in the decode step.
- In isolation, M2 qmm at 8–64 rows is in the N-dependent band of section 3. Gate per GPU.

**SDPA at decode** (ms for 10 layers, p25; protocol v2, except M2 fp16, which is v1):

| context | M2 bf16 rows 1 | rows 3 | rows 8 | M2 fp16 rows 1 | rows 8 | M5 bf16 rows 1 | rows 3 | rows 8 |
|---|---|---|---|---|---|---|---|---|
| 1K | 1.02 | 1.47 | 2.82 | 0.96 | 1.45 | 0.33 | 0.48 | 0.76 |
| 2K (the QSA budget) | 1.31 | 2.13 | 5.77 | — | — | 0.43 | 0.72 | 1.25 |
| 8K | 2.06 | 4.06 | 10.45 | 1.95 | 9.75 | 0.70 | 1.32 | 2.82 |
| 32K | 4.81 | 13.11 | 41.19 | — | — | 2.28 | 4.63 | 11.67 |
| 64K | 6.82 | 23.62 | 90.99 | 6.41 | 79.47 | 3.67 | 9.86 | 24.75 |

Below 8K the M5 rows-1 figures are launch-bound (63–98 GB/s). From 16K they reach 290–370
GB/s.

**Scope of the long-context rows.** Past 2,048 tokens the pack's QSA indexer
(`indexer_budget` 2048, compress ratio 4, 4 heads of 128) limits each layer to about 2,048
selected keys. The model's real SDPA cost therefore stops at about the 2K row; the 32K and
64K rows describe a dense fallback only. The indexer's own scoring over T/4 compressed
keys was not studied here.

**Verify rows.**
- On M2 bf16, rows 8 reads keys at 7–16 GB/s, against 80–200 GB/s for rows 1 from 8K
  up. At the 2,048-key budget that is 5.8 ms against 1.3 ms per step for 10 layers.
- The cause: MLX's vector kernel serves each of the 16·T query vectors separately, so a
  KV head's keys are read 8·T times.
- Folding the verify rows into the head axis (`rowsN_fold`: `[1, 16·T, 1, 256]` with a
  per-head causal mask) gave:
  - rows 3: **bit-identical and the same speed** on both GPUs, so MLX already does this;
  - rows 8: not identical (rms_rel 3e-5 to 3e-4). On M2 no faster (up to 16% slower at
    64K); on M5 up to 2× slower.
- The fix is a decode kernel that loads each K/V block once for all 8·T query vectors of
  its group. That is phase 5 (`fast::MetalKernel`), Class C at reduction-order level.
  Estimated gain at the 2K budget on M2: about 2.5 ms per 8-row verify step.

**`mask="causal"`: a speed option on M5, not a parity gap** (`probe_sdpa_causal.py`).
- The port (`attention.rs`) builds a boolean `tpos <= qpos` array for every call with
  more than one row.
- Python's Qwen4 dense attention does the same: `mask = (tpos[None, :] <= qpos[:, None])`
  (`qwen4_exp.py`). The port therefore matches Python here.
- `mask="causal"` is the same mask, which MLX aligns lower-right: row r sees keys
  ≤ kv_len − q_len + r.
- Python's pad16 rule (`_sdpa_causal_maybe_pad16`) applies only to `mask="causal"` calls.
  On NAX Macs it left-pads the queries to 16 rows: always for 5–15 rows, and for 2–4 rows
  when kv_len ≤ 4,096.

Per attention layer, min / p25 (M5 bf16, M2 fp16):

| rows | offset | M5 mask array | M5 `causal` | M5 `causal` pad16 | M2 fp16 mask array | M2 `causal` |
|---|---|---|---|---|---|---|
| 3 | 1,021 | 42 / 42 µs | 51 / 53 µs, = | 60 / 93 µs, rms 4.9e-3 | 185 / 187 µs | 123 / 130 µs, = |
| 8 | 2,040 | 86 / 106 µs | 89 / 109 µs, = | 58 / 78 µs, rms 7.5e-5 | 387 / 441 µs | 422 / 486 µs, = |
| 8 | 8,184 | 276 / 280 µs | 307 / 436 µs, = | 156 / 189 µs, rms 2.6e-5 | 963 / 1,115 µs | 1,183 / 1,212 µs, = |
| 2,048 | 0 | 2.43 / 2.98 ms | 1.15 / 1.69 ms, rms 3.9e-3 | — | 8.06 / 8.11 ms | 8.58 / 8.86 ms, = |
| 2,048 | 8,192 | 11.1 / 11.2 ms | 7.38 / 7.66 ms, rms 4.7e-3 | — | 37.4 / 38.0 ms | 37.7 / 38.2 ms, = |
| 4,096 | 0 | 8.76 / 8.79 ms | 3.32 / 3.38 ms, rms 4.0e-3 | — | 29.6 / 30.5 ms | 30.4 / 30.8 ms, = |

"=" means bit-identical to the mask array. On M2 the mask array and `causal` give the same
bits at every shape. On M5, at prefill widths, `causal` runs MLX's NAX attention kernel,
which differs from the mask-array kernel by rms_rel 4e-3 and is 1.5–2.6× faster.

The mask array is thus the exact spelling on both Macs, in Python and in the port. On M5,
`causal` buys:
- prefill SDPA −13 ms per 2,048 chunk at offset 0, and −35 ms at offset 8,192, over 10
  layers;
- with pad16, 8-row verify −0.3 to −0.9 ms per step.

Both change bits on M5: rms_rel 4e-3 at prefill widths, and 3e-5 to 5e-3 at verify
widths. They would change Python's output just as much.

On M2 `causal` gives the same bits at every shape. It is faster at 3 rows (187 → 130 µs
p25 per layer) and slower at 8 rows and at prefill widths.

**Recommendation:**
- Keep the mask array in phase 1. It is exact and matches Python.
- Phase 5, M5: `ScaledDotProductAttentionMask::Causal` for plain causal masks (plus pad16
  for 5–15 verify rows), behind the KL and greedy gate. Offer it to Python too.
- M2: `Causal` at 2–4 rows only, which is exact. Only 3 rows was timed.
- Keep a mask array for masks that are not plain causal (QSA selection, trees).

**Unfused SDPA** is 1.3× slower than fused on M2; do not use it.

**Mapping.** `mlx_rs::fast::scaled_dot_product_attention` with `Causal` covers the option;
the RoPE table lives in `mtplx-qwen4::attention`.

### 4.3 KV cache layout and growth

The port's `KvCache` concatenates every step, so it copies the whole cache each token. A
cache grown in 256-row steps and written with a slice update (mlx-lm's layout,
`try_index_mut`/`slice_update` in mlx-rs) is A (logits identical in every decode-step run).
Per layer per token, bf16:

| context | M2 concat | M2 step | saved over 10 layers | M5 concat | M5 step | saved |
|---|---|---|---|---|---|---|
| 1K | 642 µs | 624 µs | 0.18 ms | 158 µs | 134 µs | 0.24 ms |
| 8K | 759 µs | 594 µs | 1.65 ms | 221 µs | 142 µs | 0.79 ms |
| 64K | 1,446 µs | 664 µs | 7.8 ms | 656 µs | 147 µs | 5.1 ms |

These per-layer times include one eval round trip each, so read the difference, not the
absolute value. In the full step (rows 1):

| | ctx 1024 | ctx 8192 |
|---|---|---|
| M2 bf16 | 22.69 → 22.54 ms | 24.29 → 23.45 ms |
| M2 fp16 | 21.95 → 21.34 ms | 23.43 → 22.88 ms |
| M5 bf16 | 14.21 → 14.11 ms | 15.62 → 14.55 ms |

The concat copies the full cache even past the QSA budget, so this gain keeps growing
with context.

Size per token: 10 layers × K+V × 2 heads × 256 × 2 B = 20 KiB, so 1.25 GiB per 64K sequence.
An int8 KV cache (Python's lane) halves that, at a numeric cost; phase 5.

### 4.4 MoE (40 layers)

**Router** (softmax precise → argpartition top-8 → gather → renorm):

| spelling | class | M2 rows 1 / 2048 (p25) | M5 rows 1 / 2048 (p25) |
|---|---|---|---|
| stock | — | 25.9 / 423 µs | 14.2 / 471 µs |
| one `compile` of take + renorm (softmax and argpartition stay primitives) | A on both: indices equal, scores bit-equal | 24.0 / 443 µs | 13.6 / 443 µs |
| top-k on logits, softmax over 8 | C: same expert set in 99.90% of rows, scores bit-equal in 4% | 24.6 / 421 µs | 12.4 / 420 µs |

bf16, protocol v2. The compiled router is exact.
- At decode its gain is within noise on both Macs (0.6–2 µs per layer).
- At 2,048 rows it is 1.06× on M5.
- M2 is noisy there (min and p25 differ up to 2×): bf16 423 → 443 µs, fp16 426 → 195 µs.

Take it for exactness and fewer launches, not for time.

**Expert sort threshold.** `SORT_MIN_ROUTES = 64` sorts from 8 tokens. Sorted equals
unsorted for every T ≤ 64 tested, on both GPUs. Per layer, p25:

| tokens | M2 unsorted | M2 sorted | M5 unsorted | M5 sorted |
|---|---|---|---|---|
| 1 | 183 µs | 210 µs | 124 µs | 181 µs |
| 2 | 254 | 257 | 236 | 258 |
| 3 | 309 | 318 | 208 | 217 |
| 4 | 387 | 376 | 273 | 296 |
| 6 | 530 | 508 | 418 | 397 |
| 8 | 641 | 570 | 472 | 433 |

Above 64 routes (8 tokens), sorted is much faster: at 2,048 tokens, 136.0 → 21.2 ms on M2
and 91.0 → 5.5 ms on M5. There it is no longer identical to unsorted, and the stock rule
already sorts. **Recommendation**, A on both:
- M5: keep the stock threshold (64 routes). Under protocol v2, sorting below it is slower
  at 1–4 tokens and only 5% faster at 6. The v1 "always sort" advice came from the order
  bias of section 1.
- M2: keep it too. Sorted is slower at 3 tokens (and at 1 in bf16) and within 4% at 2, 4
  and 6 (fp16: 146/135, 216/208, 256/305, 375/375, 561/543 µs). The v1 advice to
  sort from 16 routes was the same order bias.

**Expert GEMMs at prefill.** `gather_mm` on bf16-dequantized experts against sorted
`gather_qmm` (dense_vs_q8 rms_rel = 0, bit-identical):

| tokens | M2 qmm sorted | M2 dense (experts held dequantized) | M5 qmm sorted | M5 dense |
|---|---|---|---|---|
| 512 | 9.1 ms | 9.2 ms | 3.8 ms | 6.8 ms |
| 2,048 | 21.5 ms | 15.9 ms | 5.7 ms | 8.4 ms |
| 4,096 | 38.5 ms | 26.9 ms | 7.6 ms | 12.2 ms |

These dense numbers are a bound: holding all 40 layers' experts in bf16 is 64 GB. The
deployable lane dequantizes one layer's experts inside the call (`gather_mm_dequant_per_call`):

| tokens | M2 bf16 qmm sorted | per-call | M2 fp16 qmm sorted | per-call |
|---|---|---|---|---|
| 512 | 9.3 ms | 17.6 ms | 7.2 ms | 16.2 ms |
| 2,048 | 21.8 ms | 24.1 ms | 15.6 ms | 21.7 ms |
| 4,096 | 38.9 ms | 35.3 ms | 28.0 ms | 31.1 ms |

It wins only on M2 bf16 at 4,096 tokens (−9%). On M5 even the held-dequantized bound
loses to `gather_qmm` at every width (per-call: 12.4, 14.5, 17.0 ms), and on M2 fp16
`gather_qmm` is already faster. **Keep sorted `gather_qmm` for experts at every width.**

**Shared expert and router concat (`moe_cat`).** Router ‖ shared gate ‖ shared up as one
[1280, 2048] qmm: A in the decode step; −60 launches per step. The gain is within noise at
rows 1 and 3 on both GPUs.

**Mapping.** `mlx_rs::ops::gather_qmm` already takes `sorted_indices`; the threshold is a
constant in `mtplx-qwen4::moe`. The router compile uses `transforms::compile`.

### 4.5 GDN (30 layers)

**Glue** (`bench_gdn.py` identity, both GPUs):

| piece | class |
|---|---|
| in_proj: qkv ‖ z ‖ b ‖ a as one [12352, 2048] qmm | M5: A at rows 1, 3 and 8, not at 64. M2: A at rows ≤ 5 only |
| conv1d + silu + split + l2norm + q scale + beta + g in one `compile` | A in bf16 and fp16 on both, but it pulls `sigmoid(b)` into the JIT (section 3). Treat as B |
| depthwise conv as an f32 weighted sum of the 4 rows, in order | A (both GPUs, bf16; M2 fp16). In reverse order: not exact in fp16 |
| gated RMSNorm (`rms_norm`, f32 sigmoid(z) × normed, cast) in one `compile` | bf16: A at decode widths, rare flips at 6+ rows. fp16: **not exact**. Keep the sigmoid as its own launch |

**Recurrence** (per 30 layers, p25, protocol v2):

| T | M2 bf16 stock | M2 bf16 `wide` | M2 fp16 stock | M2 fp16 `wide` | M5 bf16 stock | M5 `wide` | M5 WY-NAX |
|---|---|---|---|---|---|---|---|
| 1 | 1.67 ms | 1.90 | 1.65 | 1.71 | 0.63 | 0.61 | 2.61 |
| 3 | 1.12 | 0.88 | 1.98 | 2.24 | 0.72 | 0.65 | 2.44 |
| 8 | 2.25 | 2.23 | 2.46 | 2.01 | 0.86 | 0.71 | 2.33 |
| 64 | 8.57 | 6.86 | 7.32 | 4.64 | 2.48 | 1.56 | 2.10 |
| 128 | — | — | — | — | 10.2 | 8.0 | 8.6 |
| 256 | — | — | — | — | 20.6 | 12.1 | 9.5 |
| 512 | 76.5 | 63.5 | 69.2 | 30.0 | 34.7 | 18.6 | 13.6 |
| 1,024 | — | — | — | — | 40.2 | 20.7 | 13.9 |
| 2,048 | 224 | 184 | 180 | 88.9 | 74.0 | 35.1 | 23.4 |
| 4,096 | 327 | 292 | 280 | 156 | 141 | 64 | 41.8 |

The v1 table had M5 stock at 1.80 ms for T = 1 and 298 ms for T = 2,048: 3–4× these
figures. Isolated recurrence calls are short bursts, so the clock-down bias of section 1
hit them hardest.

**Do not read these as prefill gains.** Inside a sustained prefill the clocks stay up and
the recurrence is a smaller share of the chunk. On M5 the whole-chunk gain of WY-NAX over stock glue is +7% at 2,048 and
+10% at 4,096; on M2 `wide` adds +3–5% (section 4.6). The ranking between lanes still holds:
- on M5, WY-NAX wins from 256 tokens and `wide` from 3 to 128; at 1 token all are equal
  except WY-NAX, which is 4× slower;
- on M2, `wide` wins from 64 tokens in both dtypes, and at 3 (bf16) or 8 (fp16). At
  1 token it is slower in both.

Errors against stock:
- `wide`: y rms_rel 1e-5 to 2.4e-5 and state rms_rel ~2e-8. It is bit-identical in y at
  T=1, but not in state.
- WY-NAX: y rms_rel 1.2e-3, state 3.2e-4.
- My plain-MLX chunked WY (`mlx_chunked`): never faster than stock on M2 and 4–20× slower
  at small T. Drop it.

Takeaways:
- **The recurrence needs a custom kernel.** That is phase 5, through
  `mlx_rs::fast::MetalKernel`, like the stock kernel in `gdn.rs` today.
- **On M2 the stock kernel is 1.2× faster in fp16 than in bf16** at 2,048 tokens.
- `wide` is C at rounding level. **It is not a decode win:** at 1 token it is equal on M5
  and slower on M2. (v1 had shown −0.45 ms on M5 and −0.9 ms on M2 bf16; both were the
  order bias.) It saves 0.15 ms at 8-row verify on M5 and 0.45 ms on M2 fp16, and
  1.2–2.1× on the recurrence at prefill. It must still pass the greedy gate, because the
  state drifts by ~1e-8 per step.

**State layout.**
- The f32 state is [B, 32, 128, 128], 2 MiB per layer and 60 MiB per sequence. Each step
  reads and writes it: 120 MiB per token, about 0.3 ms at 400 GB/s.
- Keep it in f32: the error tables above show the state is where errors accumulate.

### 4.6 Prefill chunk size and whole-chunk throughput

Synthetic trunk, offset 0, tok/s (p25), M2. The prefill sweeps are protocol v1; whole
chunks run long enough that the clock-down bias is small, but the tuned-vs-stock gaps of
1–2% are within it:

| chunk | bf16 stock | bf16 tuned | bf16 tuned+wide | fp16 stock | fp16 tuned+wide |
|---|---|---|---|---|---|
| 256 | 583 | 590 | 596 | 791 | 818 |
| 512 | 744 | 754 | 766 | 1,007 | 1,052 |
| 1,024 | 844 | 834 | 853 | 1,140 | 1,214 |
| 2,048 | 894 | 906 | 920 | 1,192 | 1,255 |
| 4,096 | 893 | 912 | 923 | 1,168 | 1,249 |

fp16 is 1.33× bf16 at chunk 2,048 on M2, and both curves level off at 2,048.

M5 bf16, tok/s (p25):

| chunk | stock | tuned | tuned+wide | tuned+WY-NAX |
|---|---|---|---|---|
| 256 | 1,383 | 1,501 | 1,497 | 1,542 |
| 512 | 2,085 | 2,280 | 2,318 | 2,293 |
| 1,024 | 2,864 | 2,829 | 2,852 | 2,923 |
| 2,048 | 3,204 | 3,148 | 3,327 | 3,405 |
| 4,096 | 3,247 | 3,304 | 3,541 | 3,641 |

M5 is 3.6× M2 bf16 at chunk 2,048. Stock gains only 1.3% from 2,048 to 4,096, but with
the NAX recurrence 4,096 is 7% faster than 2,048. So 4,096 is the M5 chunk once WY-NAX
lands; Python's auto setting is also 4,096 on Macs with ≥ 48 GiB. The tuned glue is worth
8–9% at chunks of 512 tokens or fewer and nothing past 1,024.

Peak memory is 5.2 GiB for the synthetic trunk at every chunk, so the activations of a
4,096-token chunk are small next to the weights.

The tuned prefill is not bit-identical on M2 at any chunk: the qmm concat (section 3) and the
compiled glue. Its gain is 1–2%, so at prefill the port can keep the stock spelling and take
the larger exact gains below.

**Where a 2,048-token chunk goes on M2 bf16** (micro numbers, summed per layer kind; they
add up to about 110% of the measured 2.29 s):

| part | share |
|---|---|
| routed experts | ~39% |
| GDN projections | ~26% |
| GDN recurrence | ~15% |
| hyper-connections | ~14% |
| attention projections and SDPA | ~11% |
| router and shared expert | ~6% |

**Exact prefill lever: dequantize, then dense GEMM, for the dense projections.**
`dense_bits_equal_q8` is true at M ≥ 512 for every projection shape except the router (N=256).
On M2, q8 → dense at 2,048 rows (protocol v2):

| shape | bf16 | fp16 |
|---|---|---|
| in_qkv | 9.54 → 6.93 ms | 6.87 → 6.17 ms |
| in_cat | 14.12 → 10.24 ms | 10.18 → 9.03 ms |
| attn_qkv_cat | 10.63 → 7.74 ms | 7.87 → 6.86 ms |
| attn_o | 4.99 → 3.71 ms | 3.89 → 3.39 ms |

In bf16 dense is 1.37× faster. In fp16 it is only 1.11–1.15× faster, because q8 `qmm`
already runs 1.4× faster in fp16 than in bf16.

On M5 bf16 (protocol v2), q8 → dense, bit-identical at every width listed:

| shape | 512 rows | 2,048 rows | 4,096 rows |
|---|---|---|---|
| in_qkv | 397 → 346 µs | 1.29 → 1.15 ms | 2.47 → 2.25 ms |
| in_cat | 664 → 526 µs | 1.89 → 1.71 ms | 3.71 → 3.32 ms |
| attn_qkv_cat | 437 → 384 µs | 1.45 → 1.34 ms | 2.80 → 2.52 ms |
| attn_o | 260 → 212 µs | 705 → 612 µs | 1.30 → 1.18 ms |
| gdn_out | 655 → 763 µs | 694 → 614 µs | 1.29 → 1.16 ms |

On M5, q8 `qmm` already runs at 50–57 TFLOPS on these shapes and dense reaches 56–61, so
dense gains only 1.08–1.15×. That is about 12 ms per 2,048 chunk, 2%. It would need the
5.5 GiB of resident dense copies, since dequantizing per call costs more than it saves.
**Not worth it on M5.** (A v1 run showed 1.1–3×; the order bias of section 1 caused that.)

Dequantizing in_cat costs about 0.25 ms per layer per chunk. Alternatively, keep the dense
copies resident: about 5.5 GiB in bf16 for the "other" group. On M2 bf16 that saves about
250 ms per 2,048 chunk (−11%); on the M2 FP16 pack about a third of that (−4%). This is A,
plain mlx-rs (`dequantize` + `matmul`), gated on M ≥ 512.

### 4.7 PLE (layer 1 only)

- **The n-gram table.** 160,003,584 rows × 128 dims, 4-bit group 32: 64 B of weights plus
  8 B of scales plus 8 B of biases per row, in three separate tensors. A token needs 16 rows
  at hashed ids, so up to 48 random 16 KiB pages.
- **On M2, read through mmap** (`bench_ple_io.py`, 8-bit pack, not resident):

| case | p50 per token |
|---|---|
| cold | 6.3 ms (p99 7.9 ms) |
| warm | 9 µs |
| next token's pages prefetched with `madvise(WILLNEED)` one token ahead | 189 µs |

For a prefill chunk of 512 tokens (8,192 rows, fresh ids):

| method | total | per token |
|---|---|---|
| serial gather | 2,050 ms | 4.0 ms |
| `madvise(WILLNEED)` on every page, then gather | 94 ms | 0.18 ms |
| `pread` from 8, 32 or 64 threads | 178–181 ms | 0.35 ms |

**Decode.** Issue the next token's `madvise` as soon as its id is known, while the GPU runs
the rest of the current step. The ids depend on the token, so prefetch at most one step
ahead; with MTP, prefetch the drafted tokens' rows too.

**Prefill.**
- A cold 2,048-token chunk costs about 8 s in series and about 0.38 s with one
  `madvise` over the chunk's pages. Issue that `madvise` one chunk ahead so it overlaps
  the previous chunk's GPU work (1.7 s on M2 fp16).
- Or keep the table resident: 12.8 GB fits on both Macs next to 36 GB of weights.

**GPU dequant of 16 rows.** 11 µs inside a chain. A single eval round trip measured
530 µs, which is all overhead, so keep the dequant in the layer's graph.

**Mapping.** A Rust reader with `memmap2` + `libc::madvise` or `pread` threads, in
`mtplx-qwen4` or a small `mtplx-ple` module. This replaces `ple_ssd.mm` (phase 5 already
plans the rewrite).

### 4.8 lm_head

248,320 × 2048, 8-bit: 509 MB, 13% of a decode step's bytes. On M2 bf16:

| rows | time |
|---|---|
| 1 | 1.91 ms (283 GB/s) |
| 3 | 3.06 ms |
| 8 | 4.88 ms |

On M5 bf16 (protocol v2, p25): 1 row 0.73 ms, 3 rows 1.09 ms, 8 rows 2.87 ms, 16 rows
1.43 ms.

At 6–12 rows, M5 runs a slow batched-qmv path (`probe_qmv_rows.py`, plain vs padded to
16 rows, min / p25):

| rows | plain | padded to 16 |
|---|---|---|
| 5 | 1.22 / 1.27 ms | 1.43 / 1.44 ms |
| 6 | 1.74 / 1.77 ms | 1.40 / 1.45 ms |
| 8 | 1.88 / 1.95 ms | 1.40 / 1.47 ms |
| 11 | 3.28 / 3.52 ms | 1.56 / 1.58 ms |
| 12 | 3.33 / 3.58 ms | 1.52 / 1.55 ms |
| 13 | 1.51 / 1.52 ms | 1.45 / 1.46 ms (same bits) |

- Padding changes the kernel (qmv → qmm), so it changes bits: Class C.
- It would save 0.5 ms on an 8-row verify step and 2 ms at 11–12 rows.
- The GDN `in_proj` concat (N = 12,352) has the same band: 7 and 9–12 rows are 40–115 µs
  slower than padded.
- `o_proj` (N = 2,048) has no band, and padding only costs there.
- M2 has no such band.
  - Its plain call already switches to qmm at 6 rows: the padded bits are equal from 6
    rows on, in both dtypes.
  - The one exception is 5 rows for fp16 lm_head: 4.46 → 3.50 ms padded, with other bits.
  - The router ‖ shared concat is slower padded.

The phase 1 forward already skips logits for cache-only prefill (`logits_keep`).

### 4.9 Graph build and eval

- Python builds a stock step's graph in 2.3–3.8 ms, and a tuned one in 1.5–2.5 ms.
- Python's AR loop (`generation.py`, `mx.async_eval(logits_next)`) builds step N+1 only
  after token N is on the host, then evaluates without waiting. The port must do the same:
  its PLE hashes the token-id history on the CPU (`ple.rs`), so it cannot build step N+1
  from a lazy argmax as mlx-lm's generate loop does.
- What is left to overlap is the host work after sampling.
  - The port made three synchronous evals per step: logits, then cache, then the
    sampler's argmax.
  - The parity branch makes one `async_eval` of logits and cache per step, and starts
    step N+1 before it calls `on_token` for token N.
  - A cancel then costs one extra step.
  - Tokens stay identical to Python's stock arm (full-model parity, 3 of 3).
  - Full model on MP-M5 (section 9): 18.71 → 18.50 ms per token after the short prompt
    (+1.1%) and 17.61 → 17.30 ms after the long one (+1.8%), five rounds each.
- The build itself stays serial with the GPU in both runtimes. Overlapping it would need
  the PLE hashing and gather on the GPU, so the 12.8 GB table would have to be resident
  (section 4.7). That is a phase 5 item.
- **Create each compiled function once and reuse it.**
  - The mlx-rs audit (`mlx-rs-audit.md`, finding 2) measured mlx-rs 0.34's compiled
    activations rebuilding their closure on every call: 7.2 µs per call in release, against
    0.4 µs reused. Its fork caches them per thread and stream.
  - A step makes about 150 such calls (81 HC reads, 40 SwiGLUs, 30 GDN layers), so the
    rebuilds cost roughly 1 ms per step.
  - The port already caches its helpers (`silu`, `swiglu`, `softplus`, `gated_delta_g`)
    in a thread-local per stream: commit 581177b0, `cached_compile!`.
  - Every fused function proposed in this report needs the same treatment.

## 5. Ranked changes

Decode gains are per step at rows 1, as stock → tuned step time, so a smaller second number
is faster. All decode, MoE, GDN, attention and qmm figures are protocol v2; the prefill
sweeps and PLE are v1 (section 7). Effort: S = hours, M = days, L = a kernel lane.

| # | change | M5 | M2 | class | effort | crate / API |
|---|---|---|---|---|---|---|
| 1 | `Causal` SDPA mask, plus pad16 for 5–15 verify rows on NAX: an option for both runtimes | prefill SDPA 1.5–2.6× faster (−13 ms per 2,048 chunk at offset 0, −35 ms at 8,192); 8-row verify −0.3 to −0.9 ms | exact; faster at 3 rows only (187 → 130 µs per layer) | C on M5 (rms 4e-3); A on M2 | S | `ScaledDotProductAttentionMask::Causal` in `mtplx-qwen4::attention` |
| 2 | Compile each fused function once (thread-local per stream), including `silu`/`swiglu`/`softplus`/`gated_delta_g` | ~1 ms per step (≈150 calls × 7 µs, from the mlx-rs audit) | same | A | S | **done** in the port (581177b0) |
| 3 | One `async_eval` per decode step, as Python does; next step started before streaming | removes two of three synchronous waits per step; full model −0.21 / −0.31 ms per token (+1.1% / +1.8%, section 9) | not measured (FP16 packs do not load, section 9.2) | A | S | **done** on `feat/rust-port-python-parity` (`mtplx-engine`, `Cache::async_eval_with`) |
| 4 | Step-grown KV cache (mlx-lm `KVCache`, as Python uses it) | ctx 1K 14.21 → 14.11 ms; 8K 15.62 → 14.55 ms; ~5 ms at 64K; full model at ≤ 2K context: no change (section 9) | 8K 24.29 → 23.45 ms; ~7.8 ms at 64K | A | S | **done** on `feat/rust-port-python-parity` (`KvCache::update_and_fetch`) |
| 5 | HC: concat (+fold4 in bf16) + compiled read; compiled write | 14.21 → 13.83 ms alone | 22.69 → 21.77 ms alone | A bf16 (B if sigmoid fused); fp16: no fold4 | S | `transforms::compile`; fold and concat at load in `mtplx-qwen4::hyper` |
| 6 | GDN glue: in_proj concat, compiled prep, gated norm with an AOT sigmoid | 14.21 → 13.70 ms alone | 22.69 → 21.48 ms alone | A/B; concat only at rows ≤ 5 on M2 | S | `compile`; concat at load |
| 7 | Attention: RoPE table, compiled q/k prep, gate epilogue | 14.21 → 14.04 ms (with step KV) | 22.69 → 21.87 ms (with step KV) | A (epilogue B) | S | `mtplx-qwen4::attention` |
| 8 | **4–7 together (`all+`)** | **ctx 1K 14.21 → 12.92 ms (+10% tok/s); 8K 15.62 → 13.63 ms (+15%)**; rows 3 −8%, rows 8 −5% | ctx 1K 22.69 → 19.93 ms (`all`, +14%); 8K 24.29 → 21.39 ms; fp16 21.95 → 19.27 ms | A on M5 bf16 (every row tested); M2 bf16: A at rows 1; fp16: needs its identity list | — | — |
| 9 | Prefill: dequantize → dense GEMM for projections at M ≥ 512 | 1.08–1.15× on those GEMMs, ~2% per chunk, needs 5.5 GiB resident: not worth it | bf16 1.37× on those GEMMs, −11% per 2,048 chunk; fp16 1.11–1.15×, about −4% | A | S | `ops::dequantize` + `matmul` |
| 10 | PLE: one `madvise` per prefill chunk, issued a chunk ahead; one-step-ahead prefetch at decode (or a resident table) | 0.33 → 0.06 ms per token cold; full model: 2.1–3.9 s of first-token time on 1,579 tokens of new text, the port's whole first-token gap to Python below 2K (section 9.3) | 4.0 → 0.18 ms per token cold | A | M | `memmap2`, `libc::madvise` |
| 11 | Compiled router | within noise at decode; prefill 1.06× | within noise at decode; prefill noisy | A | S | `compile` |
| 12 | GDN recurrence: `wide` kernel (decode and prefill) | decode none; 8-row verify −0.15 ms; prefill +4–7% per chunk | decode none (slower); verify −0.24 ms at 3 rows (bf16), −0.45 ms at 8 rows (fp16); prefill +3–5% | C (rms 2e-5) | L | `fast::MetalKernel` |
| 13 | GDN recurrence: chunked WY on NAX (prefill ≥ 512) | prefill +7–10% per chunk; makes chunk 4,096 worth it | n/a | C (rms 1.2e-3) | L | `fast::MetalKernel` (corrected 2026-12-12: Python's two `metal_kernel` calls carry the MPP header, so no shim is needed) |
| 14 | `quantized_matmul` at 6–12 rows padded to 16 (M5 runs a slow batched-qmv path there) | lm_head at 8 rows 1.95 → 1.47 ms; in_cat at 9–12 rows −40 to −70 µs | no band; fp16 lm_head at 5 rows only (4.46 → 3.50 ms) | C (qmm vs qmv rounding) | S | pad rows before `quantized_matmul` |
| 15 | GQA-sharing decode SDPA for verify rows | *estimate*: −1 ms per 8-row verify at the 2K budget | *estimate*: −2.5 ms | C (reduction order) | L | `MetalKernel` |
| 16 | MoE sort threshold below 64 routes | none (v2) | none (v2) | A | S | constant in `mtplx-qwen4::moe` |
| 17 | MoE prefill on dequantized experts | loses at every width | loses except bf16 at 4,096 (−9%) | A | M | rejected |
| 18 | SDPA verify rows folded into heads | rows 3: MLX already does it; rows 8: up to 2× slower | rows 3: same; rows 8: no gain | — | S | rejected |
| 19 | 8-bit HC weights (`hyper_connection_v3`) | slower (12.9 vs 5.0 ms per token) | slower | C (rms 1.4e-2) | L | rejected |
| 20 | Row-stable greedy verify in one launch per op: the quantized projections (Python's `mtplx_row_stable_affine_qmv`, `mtplx/row_stable_verify.py`), then attention and the expert stack, which phase 2 also runs row by row | phase 2's per-row loops cost 3.5 ms per token at MTP depth 3 (15.25 vs 11.78 ms) and 4.5 ms at block width 8 (13.16 vs 8.64 ms), full model, long prompt (section 9) | not measured | A against 1-row calls | L | `fast::MetalKernel` |
| 21 | PLE loader: accept F16 n-gram scales (or convert them at load) | n/a | needed before the port loads any MP-M2 pack (section 9.2) | A | S | `mtplx-qwen4::ple` |

Rows 4–7 overlap; row 8 is their measured total. Rows 2 and 3 come on top of row 8 and
were not measured together with it. Rows 2–4 bring the port to Python's level. Row 1 and
rows 12–15 change numerics, so they wait for the phase 5 gate.

Row 20 comes from phase 2. MLX 0.32.2 runs `quantized_matmul` at 2–24 rows on
`qmv_wide`, which sums K in a different order from the 1-row `qmv` and drifts by
0.01–0.06 in bf16 per projection (Python's issue #700). Greedy MTP verify therefore has
to compute each row as a 1-row `qmv` would, to follow the AR output. Phase 2's `RowStable`
does that with one call per row, for the quantized and dense projections
(`mtplx-mlx::linear`), attention (`mtplx-qwen4::attention`) and the experts
(`mtplx-qwen4::moe`). Python's kernel replays the 1-row `qmv` and `qmv_fast` lane
arithmetic for every row in one dispatch. It covers 4- and 8-bit affine, groups 32/64/128
and bf16/fp16/f32 scales, falls back to row-by-row for anything else, and checks bit
exactness on first use. It covers only the projections, so attention and the experts would
need their own kernels. The full-model benchmark (section 9) puts the whole per-row cost at
3.5–4.5 ms per token on the long prompt: 23% of the MTP step and 34% of the block step.

## 6. Recommended configurations

### MP-M5 (M5 Max 128 GB, NAX), Optimized-Quality pack (8-bit, bf16)

- **Match Python first** (section 5, rows 2–4; all exact). Each helper is compiled once
  (done in the port). The parity branch adds one `async_eval` per step and the step-grown
  KV cache. The attention mask already matches Python.
- **Spellings.**
  - Decode and verify: `all+` from section 5 (HC concat + fold4 + compiled read and write,
    RoPE table, compiled q/k prep, q‖k‖v concat, step KV, GDN concat + compiled glue,
    compiled router, router‖shared concat, mean fold): 70.4 → 77.4 tok/s at ctx 1K.
  - Keep the stock MoE sort threshold (64 routes).
  - For strict parity, keep the three standalone sigmoids (HC mix, attention gate, GDN z
    gate) as their own launches and run the parity gate. Then measure the B versions on
    real prompts; adopt them if the tokens hold.
- **Prefill.**
  - Chunk 2,048 in phase 1, the port's default (`PREFILL_CHUNK_ROWS`): stock gains only
    1.3% at 4,096 (3,204 → 3,247 tok/s).
  - Chunk 4,096 once the WY-NAX recurrence lands: 3,405 → 3,641 tok/s (+7%). This matches
    Python's auto chunk on ≥ 48 GiB Macs.
  - The activations of a 4,096-token chunk are small next to the weights (5.2 GiB peak in
    the synthetic trunk).
  - Keep `quantized_matmul` for the projections: dense gains only 2% per chunk on M5.
  - Stock GDN recurrence in phase 1. The WY-NAX recurrence in phase 5, behind a KL gate.
- **NAX lanes worth porting, in order:**
  1. attention: nothing to port, since MLX's own NAX attention kernel runs once the mask
     is `Causal`. It changes numerics (section 4.2), so it is a gated option for both
     runtimes;
  2. chunked-WY GDN recurrence (prefill);
  3. the QSA indexer (past 2,048 tokens, not studied here).
  The MoE staged-NAX and affine-panel lanes change numerics; measure them only after the
  exact list is done.
- **Memory.**
  - Trunk 35.8 GiB; MTP head 0.93 GB; vision 0.89 GB (lazy); KV 20 KiB per token (1.25 GiB
    per 64K sequence); GDN state 60 MiB per sequence.
  - The PLE table is 12.8 GB, memory-mapped.
  - `memory::set_wired_limit` should be weights + 16 GiB, about 52 GiB, rather than the
    107 GiB maximum. This Mac runs a second engine (:8013) and was 21.8 of 23.5 GB into swap
    during this study.
  - `memory::set_cache_limit` to 4–8 GiB, so MLX's buffer cache cannot grow into swap.

### MP-M2 (M2 Max 96 GB, no NAX), FP16 pack (8-bit weights, fp16 floats)

- **Pack.**
  - Keep the FP16 pack. It runs 1.35× faster at prefill (synthetic trunk, chunk 1,024:
    1,140 vs 844 tok/s), 9% faster at 8-row verify (53.6 vs 58.8 ms), and 3% faster at
    rows 1 (22.0 vs 22.7 ms).
  - On quality the manifests cannot be compared: the FP16 pack has mean KL 0.0211 against
    bf16 over a 12k prefill; the bf16 pack has 0.0154 over 256 positions. Comparing them
    needs a KL run on the same protocol, which needs the model loaded, and that is not
    allowed on M2 while the engine serves.
- **Spellings (fp16 identity list).**
  - HC: concat + compiled read *without* fold4, with the sigmoid as its own launch;
    compiled write.
  - RoPE table, compiled q/k prep, step KV, compiled router; keep the stock sort
    threshold (64 routes).
  - GDN: concat only at rows ≤ 5; compiled prep; gated norm with an AOT sigmoid.
  - No mean fold.
- **Decode kernels.**
  - Keep `quantized_matmul` (qmv) for every projection at rows ≤ 8. Dense fp16 is slower
    there: half the bytes are saved by 8-bit.
  - The decode is bandwidth plus launches: 11.6 ms floor, 19.3 ms tuned.
  - The rest of that gap has to come from cutting launches with custom kernels (phase 5).
    The `wide` GDN kernel does not help at 1 row; it saves 0.45 ms per 8-row verify in
    fp16.
- **Prefill.**
  - Chunk 2,048: both curves are flat past it (fp16 1,192 vs 1,168 tok/s at 4,096).
  - Dense-GEMM projections at M ≥ 512 (A): only about −4% per chunk on the FP16 pack,
    for 5.5 GiB of resident dense copies. Take it only if that memory is free.
  - The `wide` GDN recurrence in phase 5 (+5% per fp16 chunk: 1,192 → 1,255 tok/s with the
    tuned glue).
- **Memory.**
  - Weights 35.8 GiB; PLE 12.8 GB mapped.
  - `set_wired_limit` about 48 GiB; cache limit 4 GiB.
  - The max working set is 77.8 GiB, so 16 lanes × 64K of KV (20 GiB) still fits.

## 7. What the protocol v2 reruns changed

Protocol v2 (section 1) reran the decode step at ctx 1K and 8K, MoE, GDN, attention and
KV, and the qmm shapes, on both Macs. It overturned four v1 claims:

| claim | v1 | v2 |
|---|---|---|
| M5 decode gain of the plain rewrites | 19.4 → 13.5 ms (+44%) | 14.2 → 12.9 ms (+10%); +15% at 8K |
| MoE sort threshold | sort from 8 routes (M5) or 16 (M2) | keep the stock 64 routes on both |
| GDN `wide` at decode | −0.45 ms (M5), −0.9 ms (M2 bf16) | no gain at 1 row on either Mac |
| M5 dense-GEMM prefill projections | 1.1–3× | 1.08–1.15×, not worth it |

The M2 decode gain barely moved: 22.8 → 19.8 ms in v1, 22.7 → 19.9 ms in v2. All
bit-identity results held: identity checks do not depend on timing.

Still v1: the HC isolation runs, the prefill sweeps, PLE I/O, the bandwidth probe, the SDPA
fold variants, M2 fp16 attention/KV and the M2 MoE per-call dequant lane. Their findings
are ratios between long or warm runs, so the bias matters less there. Read their small
gaps (under about 3%) as noise.

## 8. Reproduce

```bash
cd scripts/bench/qwen4_port
MTPLX_SRC=/path/to/MTPLX DTYPES="bfloat16 float16" ./run_all.sh
python3 summarize.py results/<host>-*.json
```

Each script takes `--dtype`, `--iters` and `--out`. `BENCH_QUIET_THRESHOLD` and
`BENCH_QUIET_MAX_WAIT_S` set the per-round wait for a quiet GPU. The probes behind section 3
are in `scripts/bench/qwen4_port/probes/`.

The full-model benchmark of section 9 loads one model copy at a time beside production. Run
it from the repository root with the runtime venv's Python, so the Python arms import this
checkout's `mtplx`:

```bash
python scripts/bench/qwen4_port/bench_port_fixes.py --pack ~/.mtplx/models/<pack> \
  --bin before=<old mtplx-rs> --bin after=<new mtplx-rs> \
  --bin "mtp3=<new mtplx-rs>::--mtp-depth 3" \
  --bin "mtp3_rs_off=<new mtplx-rs>::MTPLX_ROW_STABLE_GREEDY_VERIFY=0 --mtp-depth 3" \
  --python python_stock=rust/tools/parity/stock.env --python python_default=/dev/null \
  --rounds 5 --quiet-load 18 --out scripts/bench/qwen4_port/results/<host>-port-fixes.json
```

A `--bin` spec is `label=binary[::args]`: tokens of the form `KEY=VALUE` after `::` become
environment variables, and the rest are `serve` arguments. `--python` takes a file of
`KEY=VALUE` lines. The driver waits for the GPU to be under `--quiet-gpu` percent, the
1-minute load under `--quiet-load`, at least `--mem-min` percent of memory free, and no other
model copy or benchmark; then it rotates the variant order each round. A watcher whose own
command line contains `qwen4_port/bench_` or `mtplx-rs serve` counts as such a process,
and the driver waits until it exits: watch the driver by its PID instead.

The first-token sweep of section 9.3 adds a comma-separated `--long-prompt-tokens`, with
`--warm-repeat` to send each prompt twice and `--short-tokens 16 --long-tokens 16`. A build
that refuses a prompt, for example one past its context, has the refusal recorded under
`errors` and goes on with its other prompts. The probe needs a server started alone:

```bash
samply record --save-only --unstable-presymbolicate -o prof.json.gz -- \
  <mtplx-rs> serve --pack ~/.mtplx/models/<pack> --port 8096 &
python scripts/bench/qwen4_port/first_touch_probe.py ~/.mtplx/models/<pack> 8096 <server pid> 1536
kill -INT <server pid>
python3 scripts/bench/qwen4_port/samply_window.py prof.json.gz prof.json.syms.json <start> <end>
```

The probe prints each request's start and end in epoch seconds, for the last command's
window.

## 9. Full-model benchmark

Each variant is one model copy, loaded beside the production engine, one at a time, by
`scripts/bench/qwen4_port/bench_port_fixes.py` (section 8).

- **Gate.** Before each load the driver waits for the GPU under 15% busy, at least 40% of
  memory free, no other model copy or benchmark, and a 1-minute load under 18 on MP-M5
  (under 8 on MP-M2). The variant order rotates every round.
- **Prompts.** Both runtimes encode the same chat with their default chat template, so the
  model thinks first.
  - Short: a 56-token question, 512 greedy tokens.
  - Long: `README.md` cut to 1,500 tokens plus a question, 1,543 tokens in all, then 384
    greedy tokens. The prompt hashes the same on both Macs.
- **Timing.** Decode is (last token − first token) / (tokens − 1). Rust variants run
  `mtplx-rs serve` and are timed over the streaming OpenAI API. Python variants run
  `bench_python_ar.py`: in-process `generate_ar`, with the stock arm (`stock.env`) or the
  defaults. The first token time includes HTTP for Rust only, a few milliseconds.
  - These Python arms apply no runtime profile. Python's server applies one at start
    (`apply_profile_env`, `mtplx/server/openai.py`), so none of this section's Python
    numbers is the served path. Compare Python and Rust on the served path, with the
    server's profile applied.
- **Builds.**
  - `48b8cc75` (phase 1), `c8ded1d5` (+ step-grown KV) and `c1203f07` (+ one `async_eval`)
    come from `feat/rust-port-python-parity`, linked against MLX built by `mlx-sys`.
  - `ca452205` (phase 2) links the runtime venv's MLX 0.32.2, as the port's
    `.cargo/config.toml` sets up.
  - "rs off" runs the same binary with `MTPLX_ROW_STABLE_GREEDY_VERIFY=0`.
- **Not covered.** Python's own MTP and block modes; the port session's sweep covers them.

### 9.1 MP-M5, Optimized-Quality pack (8-bit, bf16)

Five rounds, 2026-12-12 04:17–05:15 UTC. The load was 3.2–9.8 (median 4.8) before and after
every run, and no run started above 10. Medians in ms per token, tok/s in brackets.

| variant | build and mode | short | long | long first token | acceptance short / long | text = AR |
|---|---|---|---|---|---|---|
| before | `48b8cc75`, AR | 18.71 (53.4) | 17.61 (56.8) | 3.74 s | — | reference |
| kv_step | `c8ded1d5`, AR | 18.71 (53.4) | 17.64 (56.7) | 3.63 s | — | yes |
| async_eval | `c1203f07`, AR | 18.50 (54.1) | 17.30 (57.8) | 3.65 s | — | yes |
| p2_ar | `ca452205`, AR | 18.46 (54.2) | 17.43 (57.4) | 3.72 s | — | yes |
| p2_mtp3 | MTP depth 3 | 18.16 (55.1) | 15.25 (65.6) | 3.55 s | 0.50 / 0.60 | yes |
| p2_mtp3_rs_off | MTP depth 3, rs off | 17.69 (56.5) | 11.78 (84.9) | 3.46 s | 0.38 / 0.59 | no |
| p2_block8 | block width 8 | 18.22 (54.9) | 13.16 (76.0) | 3.56 s | 0.39 / 0.55 | yes |
| p2_block8_rs_off | block width 8, rs off | 14.97 (66.8) | 8.64 (115.8) | 3.47 s | 0.32 / 0.57 | no |
| python_stock | Python AR, stock arm | 18.89 (52.9) | 19.04 (52.5) | 0.72 s | — | yes |
| python_default | Python AR, defaults | 18.69 (53.5) | 18.87 (53.0) | 0.43 s | — | no |

Within a variant the five rounds spread by 1–2%, except one `p2_ar` long run at 19.38 ms.

- **The fixes.** The step-grown KV cache changes nothing measurable at these lengths
  (section 4.3 predicts 0.1 ms at 1K). One `async_eval` per step saves 0.21 ms per token on
  the short prompt and 0.31 ms on the long one. Phase 2 with the wheel's MLX matches the
  source-built `async_eval` binary within 0.8%.
- **Against Python.** The port's AR is 1–2% faster than Python's AR after the short prompt
  and 8–9% faster after the long one.
  - That Python arm is `bench_python_ar.py`'s in-process `generate_ar`, which applies no
    runtime profile. Python's server applies one at start (`apply_profile_env`,
    `mtplx/server/openai.py`), so this is not the served comparison.
  - (Corrected 2026-12-12; figures from item 13's record, 2026-12-13, in
    `docs/plans/2026-12-11-rust-dioxus-port.md` section 7, "Replay engine measurement".)
    Against Python's server with production's flags and runtime profile, under matched
    48 GiB caps, one-token decoding from a 68-token prompt to 22.5K tokens: Rust
    (`ec5d7a3b`) at 16.31–18.92 ms per token, Python at 13.50–15.82 with its replay engine
    off. On the served path the port is 2.5–3.1 ms per token (17–21%) slower. Item 13's
    traces put the drafting gap in GPU work, which items 7–11 target, and its first step
    is to lift MLX's 50 MiB per-buffer rule in decode, as Python does.
  - Every Rust variant that should match AR writes byte-identical text, and so does
    Python's stock arm: the same hash on both prompts, over all 512 and 384 tokens.
  - Python's default arm writes different text, as in the parity run.
- **Speculative decoding.** Against phase 2's own AR:
  - MTP depth 3 is 14% faster on the long prompt and 2% faster on the short one;
  - block width 8 is 32% and 1% faster.
  - The short prompt's thinking text is accepted less often (0.50 and 0.39).
- **Row-stable verify.** On the long prompt it costs 3.5 ms per token at MTP depth 3 and
  4.5 ms at block width 8. With it off, the text drifts from AR on both prompts, and the
  short prompt's acceptance falls (0.50 → 0.38 at MTP depth 3, 0.39 → 0.32 at block width 8).
  Row 20 of section 5 is the exact way to recover that time.
- **First token on the long prompt.** Every Rust build here took 3.5–3.8 s, in every
  round, against 0.43 s for Python's defaults and 0.72 s for its stock arm. Section 9.3
  traces it to the PLE n-gram table's page faults, not to prefill compute. Each round
  loaded ten model copies, which pushed the table out of the page cache, so every round's
  long prompt met it cold.
- **Decode against the synthetic step.** The full model decodes in 18.5–18.9 ms on the
  short prompt. The synthetic stock step takes 14.2 ms with the graph built outside the
  timed region (section 2), and Python builds a stock graph in 2.3–3.8 ms (section 4.9),
  which accounts for most of the difference.

### 9.2 MP-M2, M2-Experts5g64 production pack (5-bit experts, 8-bit elsewhere, fp16)

Three rounds, 2026-12-12 05:17–05:29 UTC, with MP-M2's production engine stopped for the run
(12 minutes, with the user's approval). The load was 1.8–4.1.

- **No Rust variant loaded.** Each failed at once with `ngram.scales: dtype F16`.
  - The PLE loader (`mtplx-qwen4::ple`, lines 105–108 in phase 2, unchanged on the port's
    branch head) accepts the n-gram table's scales only as BF16, and the FP16 packs store
    them as F16.
  - Every MP-M2 pack is an FP16 pack, so the port cannot run on MP-M2 until the loader
    accepts F16 (row 21 of section 5).
  - The loader does read this pack's per-module 5-bit settings (`Config::quantization_for`),
    but nothing past the PLE ran.
- **Python's stock arm:** 26.15 ms per token after the short prompt (38.2 tok/s) and
  26.51 ms after the long one (37.7 tok/s). First token in 0.17 s and 1.89 s (329 and 818
  prompt tokens per second). The three rounds spread by under 1%.
- **Python's default arm did not run in that pause.** The staged checkout lacked
  `native/kernels/v3/`, which its v3 MoE kernels compile from: a staging error, not a
  runtime fault.
- **Default arm rerun,** 2026-12-12 13:01–13:05 UTC, production stopped 4.5 minutes, three
  rounds: 33.25 ms per token after the short prompt and 33.42 ms after the long one, within
  1.5% across rounds.
- **Both Python arms in one pause,** 13:06–13:13 UTC, production stopped 7 minutes, three
  rounds with the order rotating, so that a difference between days cannot explain the gap.
  Medians in ms per token, tok/s in brackets:

| arm | short | long | first token short / long |
|---|---|---|---|
| stock | 27.03 (37.0) | 27.12 (36.9) | 0.18 / 1.99 s |
| default | 33.41 (29.9) | 33.41 (29.9) | 0.18 / 1.99 s |

  - The default arm's kernel lanes cost 24% per token in AR on this pack and Mac. On
    MP-M5's Quality pack they gain 1% (section 9.1). Which lane costs it was not isolated:
    `bench_python_ar.py` with the default arm and one `stock.env` switch at a time would
    find it.
  - The stock arm ran 3% slower than in the first pause (27.0 against 26.2 ms), so compare
    arms within one run.
  - Production served again after each pause; `/health` reported `ok` with the 5-bit model
    and block-drafter mode.

### 9.3 First token: the PLE table on first touch

Two runs on MP-M5, 2026-12-12, Quality pack, greedy AR, one server at a time beside
production.

**Sweep.** `bench_port_fixes.py` with `--warm-repeat` and `--long-prompt-tokens` at 128,
512, 1024, 1536, 1984, 2112, 3072, 4096, 8192 and 22528; two rounds, 13:08–13:52 UTC, load
5.6–15.7 before each variant.
- Each length is its own prompt: a line naming the length, then the same documentation text
  cut to that length, then the question. 16 greedy tokens each.
- `--warm-repeat` sends each prompt a second time straight after the first. Neither side
  keeps a prefix cache (the Rust server builds a fresh cache for every request), so the
  repeat recomputes the whole prompt.
- Builds: the port's branch head `46346464` and `ca452205`, both AR. Python's default arm
  calls `generate_ar` in-process, not the Python server.

First send / repeat, seconds to the first token, median of the two rounds:

| prompt tokens | head `46346464` | `ca452205` | Python default |
|---|---|---|---|
| 179 | 0.77 / 0.17 | 0.98 / 0.18 | 0.20 / 0.18 |
| 563 | 1.70 / 0.26 | 1.94 / 0.29 | 0.32 / 0.30 |
| 1,076 | 1.49 / 0.37 | 2.14 / 0.50 | 0.48 / 0.45 |
| 1,588 | 1.43 / 0.50 | 2.18 / 0.78 | 0.63 / 0.57 |
| 2,036 | 1.08 / 0.61 | 1.66 / 1.07 | 0.77 / 0.72 |
| 2,164 | 0.85 / 0.75 | refused (2,048 context) | 0.84 / 0.78 |
| 3,123 | 2.54 / 0.97 | refused | 1.80 / 0.97 |
| 4,148 | 2.46 / 1.37 | refused | 2.86 / 1.70 |
| 8,244 | 5.32 / 2.73 | refused | 8.07 / 3.89 |
| 22,581 | 23.3 / 9.5 | refused | 34.9 / 26.3 |

The head's repeats agree across rounds within 7% up to 8K, and `ca452205`'s within 14%.
The first sends do not: `ca452205` took 0.73–1.61 s in one round and 1.22–2.86 s in the
other. Python's repeats past 2K spread
widely too (1.15–2.24 s at 4,148 tokens, 21.7–30.9 s at 22,581).

**Probe.** `first_touch_probe.py` against the head's server, started alone under
`samply record`, 13:52 UTC. Text A and text B are two disjoint 1,579-token cuts of the
repository's Python sources, text the sweep never sent; each is sent twice. Page-ins are
system-wide 16 KiB pages from `vm_stat`. "PLE samples" are the engine thread's samples with
`mtplx_qwen4::ple::Ple::forward` as the leaf frame.

| request | first token | page-ins | server system CPU | Metal compiler CPU | PLE samples |
|---|---|---|---|---|---|
| A, first send | 4.37 s | 116,931 | 1.37 s | 0 | 3,748 of 4,477 (84%) |
| A, repeat | 0.50 s | 4,784 | 0.09 s | 0 | 1 |
| B, first send | 2.56 s | 74,693 | 1.15 s | 0 | 1,867 of 2,494 (75%) |
| B, repeat | 0.50 s | 4,233 | 0.10 s | 0 | 1 |

- **The cost follows the text, not the length.** Text B is as long as text A and paid the
  cost again; neither repeat paid it. A per-shape cost, such as building a kernel, would
  be paid once per length, and the Metal compiler used no CPU at all.
- **It is the PLE gather reading the n-gram table from the SSD.** During a first send,
  75–84% of the engine thread's samples sit in `Ple::forward`, where the gather reads the
  memory-mapped rows. Page-ins rise by 75,000–117,000 pages (1.1–1.8 GiB) against about
  4,500 in a repeat, and the server's system time rises with them. Section 4.7 measured
  the same fault cost alone: 6.3 ms per cold token against 9 µs warm on M2.
- **It explains the sweep's shape.** Every sweep prompt starts with the same document
  text, so a first send pays only for the rows of the text the server has not yet seen:
  2,164 tokens after 2,036 cost 0.10 s more than the repeat, 3,123 after 2,164 cost
  1.6 s more. The first sends vary from round to round because the model loads between
  rounds evict a varying share of the table from the page cache. The 3.5–3.8 s of
  section 9.1 is this cost on a cold cache.
- **Steady prefill is at the speed of Python's in-process `generate_ar` or better.** That
  arm applies no runtime profile, so this is not the served comparison. On a repeat, the
  head prefills 2,900–3,400 tokens per second from 1K to 8K tokens: 0.50 s against
  Python's 0.57 s at 1,588 tokens, and 2.73 s against 3.89 s at 8,244. It is also
  1.5–1.8× faster than `ca452205` at 1.5–2K tokens.
- **Python hides most of the cost below 2K.** Its default arm's first sends cost at most
  0.08 s more than its repeats up to 2,164 tokens; how its PLE path avoids the serial
  faults was not traced here. Past 2K it pays a first-send cost as well, varying by round
  (0.3–8.0 s at 8,244 tokens).
- **Past 8K this is not the server comparison.** `generate_ar` takes 26.3 s on the
  22,581-token repeat. The port session measures the Python server at 3.9 s there and the
  head at 7.2 s; the head's repeats here took 8.5–10.4 s, at load up to 15.7.
- **The fix is row 10.** One `madvise(WILLNEED)` over each prefill chunk's rows, issued a
  chunk ahead, or a resident 12.8 GB table. It changes no math. The port's plan has it as
  phase 5 item 3, which notes it can land before phase 5. Until then, any conversation's
  first message, and every new document in it, pays this cost.
