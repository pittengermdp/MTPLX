# Long-context prefill / QSA lane divergence scope (Rust port vs Python 3.0 production)

Worktree examined read-only: `/Users/pittengermdp/development/MTPLX/.claude/worktrees/rust-beat-python`
Live Python overlay examined: `~/.mtplx/overlay-hol/pkg/mtplx` (Python 3.0; repo tree is 3.1.0).
Production server on port 8003 (`/health`, request log `~/.mtplx/logs/request-log-18077.jsonl`), probe receipt
for the 3,523-token prompt captured at 2026-12-29 10:14:30.

## 0. Headline findings

1. **Python production did not prefill the 3,523-token prompt in 2,048-row chunks.** The production profile stamps
   `MTPLX_QWEN4_PREFILL_WIDE_CHUNK=4096`; the server admitted a 4,096-token wide chunk for this request
   (`prefill_wide_chunk.granted_chunk_tokens=4096`, `decided_by=prefill_admission`, `growth_bytes=3,145,728,000`),
   and the block-drafter prefill loop ran **one** adapter chunk, i.e. **one forward of all 3,523 rows**
   (`prefill_total_steps=1`, `prefill_native_steps=1`, `prefill_native_pct=100`). The base profile `auto` width is
   2,048; it alone would have produced `[2048, 1475]`, but the per-request wide grant overrode it.
2. **Rust turbo default does three prefill forwards for the same prompt**: 2,048 rows, then 1,474 rows, then a
   one-row finish for the last prompt token (`MTPLX_RS_BLOCK_PREFILL_ALL` is off by default). It has no wide-chunk
   rung/grant and does not read `MTPLX_QWEN4_PREFILL_WIDE_CHUNK`. Setting Rust chunk width 4,096 **and**
   `MTPLX_RS_BLOCK_PREFILL_ALL=1` makes the block prefill geometry one 3,523-row forward, matching Python's.
3. **The QSA sparse prefill lane is not active for this prompt on either side**: Python's wide-forward gate needs
   `rows >= 2,048` **and** `total >= 4,096` (or history >= 32,768); at 3,523 rows/total it is dense masked
   attention after QSA block selection. This becomes a live lane at 4,096+ prompts: for a 4,096-token prompt
   Rust's default 2,048 chunking plus the last-token split keeps both chunks below 4,096 (rows 2,048/total 2,048
   and rows 2,047/total 4,095), so its sparse lane never starts; at 8,192 it would start only from the second
   chunk.
4. **Rows-gather verify/decode is active in Python production at context >= 2,048, but Rust's port uses a 4,096
   floor** (`qsa_rows::MIN_CONTEXT = 4096`). At the 3,523-token prompt Python's width-8 verify takes the
   rows-gather lane; Rust's Turbo `MTPLX_RS_QSA_ROWS_ATTEND=1` is below its floor and remains on the dense mask.
   This cannot change the first generated token (it is a verify lane), but it can diverge from token ~2 onward even
   if prefill is aligned. Rust's dense-verify fused lane also stops at 256 live keys vs Python's split-K support.
5. **Python production's default V3 QSA indexer (`MTPLX_V3_QSA_INDEX=1`) is an unported Class-C selection lane**
   for 2,052..4,095-token blocks (dense-mask mode), and it produces the token lists for production's rows-gather
   verify (`mode="row_tokens"`). Rust has no V3 QSA selector; it runs the eager-oracle chain
   (`qsa_select` fused score + radix/ordered top-k + mask). Its block-set parity claim is strong, so this is a
   medium-confidence hypothesis, but it must be toggled off in Python to compare apples to apples.
6. **The 35-token autumn divergence is not a long-context QSA issue.** At 35 tokens: wide chunk min is 2,048,
   QSA selection needs >2,052, rows-gather floor is 2,048, sparse prefill off. Python runs one 35-row prefill
   forward; Rust's default runs 34 rows plus a one-row finish, so the prefill geometry differs here too, but no
   long-context QSA lane is involved. Its leading candidates are (a) Python's `MTPLX_FUSED_GATE_UP=1` changing
   prefill numerics for bodies >32 rows while the port's pairing is bit-inert (explicitly recorded in README),
   (b) Rust's prompt-minus-last prefill split / one-row finish, and (c) the block-drafter width-8 path, including
   Python's unported `nax_q4_matmul` 4-bit draft scoring above width 4. Treat those separately from the
   3,523-token prompt.

## 1. Python production prefill planning (exact, overlay)

### 1.1 Width resolution

- `mtplx/generation.py:2764` RAM-aware unset resolution would pick 4,096 on this 128 GB Mac, but it is **not** the
  production path: `MTPLX_PREFILL_CHUNK_SIZE=auto` resolves through `_sustained_prefill_layout`
  (`generation.py:3128`) to `MTPLX_PREFILL_CHUNK_SIZE_DENSE=2048` (or `_REPAGE=2048`) in `_prefill_chunk_size`
  (`generation.py:2919-2937`).
- `mtplx/profiles.py:750-774` (`SUSTAINED_PREFILL_ENV`) stamps `auto` + `DENSE/REPAGE=2048`.
- `mtplx/backends/family_settings.py:285-307` stamps `MTPLX_QWEN4_PREFILL_WIDE_CHUNK=4096` on tensor-unit GPUs
  (`MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=4096` at `family_settings.py:340`; gather floor lowered to `2048` at
  `family_settings.py:909`; dense verify fused, NAX half2, M4 fused gather at `family_settings.py:887-909`).
- Short direct introspection (no model load) with the production width env:
  - `_prefill_chunk_size(n)` = **2048** for n = 30, 35, 39, 2048, 2049, 2105, 3523, 4096, 4097, 8192.
  - `qwen4_wide_prefill_rungs(None, prompt_tokens=n)` = `[]` for n <= 2048, `[4096]` for n > 2048.
  - With `MTPLX_PREFILL_CHUNK_SIZE` unset (bare env), `_prefill_chunk_size(30)` = 4096. That is where the
    earlier "resolved chunk for n=30 was 4096" observation comes from; live production has `auto` stamped, so
    the base is 2,048 and 4,096 only arrives per request through the wide-chunk grant.
- Server wide-chunk admission: `mtplx/server/openai.py:47581-47644` computes
  `qwen4_wide_prefill_rungs(state.runtime, prompt_tokens=len(prompt_ids))` only when no chunk was forced, then
  `settle_wide_prefill_chunk` (`mtplx/server/prefill_safety.py:362-409`) picks the widest priced rung from the
  prefill admission or the live-memory gate. `openai.py:47831` installs the resulting per-request
  `prefill_chunk_size_override(prefill_chunk_tokens)` for the whole generation.
- `qwen4_wide_prefill_rungs` (`generation.py:1396-1418`) returns empty when the env width is <=2048, the single
  knob is pinned, or prompt <=2048; otherwise rungs widened from the stamped width down to 4,096.
- `mtplx/block_draft/serve_loop.py:528-537` `_resolve_prefill_chunk_size` calls `generation._prefill_chunk_size`
  (so the per-request override wins), and `serve_loop.py:3407-3411` cuts **plain slices**:
  `[(start, min(total, start + chunk_size)) for start in range(start_pos, total, chunk_size)]`.
  Note: the block-drafter path does **not** use `_build_prefill_chunk_spans` and has no tail coalescing.
  The receipt's `prefill_total_steps` is `adapter.prefill_chunks_total`, incremented once per span
  (`serve_loop.py:3587`, reported at `generation.py:15415-15440`).

### 1.2 Recorded receipt for the 3,523-token probe request

From `~/.mtplx/logs/request-log-18077.jsonl` (3,523 prompt tokens, 24 completion tokens, finish length):

```json
"prefill_admission_shed": {"action":"prefill_admission_idle_temporaries","prompt_tokens":3523,
  "prefill_chunk_requested":4096,"prefill_chunk_tokens":4096,"reclamation_steps":["engine_idle_temporaries"]}
"prefill_wide_chunk": {"wide_chunk_tokens":4096,"candidate_chunk_tokens":[4096],"granted":true,
  "granted_chunk_tokens":4096,"growth_bytes":3145728000,"decided_by":"prefill_admission"}
"prefill_width_steps": {"granted_chunk_tokens":4096,"rungs":[4096,2048],"chunks_by_width":{},"step_downs":[]}
"prefill_total_steps": 1, "prefill_native_steps": 1, "prefill_native_pct": 100.0
"block_draft_width": 8, "verify_width_counts": {"8": 11}, "drafted_tokens": 77, "accepted_drafts": 12
```

For comparison, the same log's 35-token autumn and 39-token arithmetic requests had `prefill_wide_chunk` absent,
`prefill_admission_shed.prefill_chunk_tokens=2048`, and `prefill_total_steps=1`. A forced `prefill_chunk_tokens=29`
run on the 35-token prompt reported `prefill_total_steps=2` and `prefill_native_steps=2`, confirming that
`prefill_total_steps` counts spans/forwards. A 512-token prompt at chunk 256 reported 2/2.

Caveat: `prefill_native_steps` is resolved/clamped by `_resolve_prefill_native_steps` (`generation.py:11981-12015`)
and is not an independent forward counter; use `prefill_total_steps` plus the observed token outputs. Also the
3,523 receipt reports `prefill_routes.gdn_wide_recurrence.calls=60` (2 x 30 recurrent layers) while some
non-wide single-chunk requests report 30, so that counter reflects GDN-internal/extra prefill work rather than
adapter chunk count; do not use it as a forward count. The geometry-match ablation below settles the effective
forward geometry empirically.

### 1.3 Consequence for 3,523 tokens

- `n=3523`, `rungs=[4096]`, granted 4096 -> block-drafter override width 4096 -> spans `[(0,3523)]` -> **one
  3,523-row forward**, as recorded (`prefill_total_steps=1`).
- Base fallback without the grant (or with `--prefill-chunk-tokens 2048` / wide disabled): spans `[2048, 1475]`
  (two forwards; 1,475 is too large to coalesce; the block path never coalesces anyway).
- `n=2049..2560`: wide grant 4096 produces one forward of `n`; without it Python block-drafter produces
  `[2048, n-2048]` (no merge).
- `n=4097..8192`: wide 4096 produces `[4096, n-4096]` (e.g. 4097 -> `[4096,1]`; 8192 -> `[4096,4096]`).

## 2. Python QSA selection / attention / gather lane thresholds (production env)

Production `/health` `profile_env` observed: `MTPLX_QSA_GATHER=1`, `MTPLX_QSA_GATHER_MIN_CONTEXT=2048`,
`MTPLX_QSA_GATHER_MAX_ROWS=32`, `MTPLX_QSA_M4_FUSED_KV_GATHER=1`, `MTPLX_QSA_NAX_HALF2=1`,
`MTPLX_QSA_DENSE_VERIFY_FUSED=1`, `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=4096`, `MTPLX_HC_PREFILL_NAX=1`,
`MTPLX_FUSED_GATE_UP=1`, `MTPLX_QWEN4_PREFILL_WIDE_CHUNK=4096`, `MTPLX_GQA_PACKED_SDPA=1`,
`MTPLX_GQA_PACKED_SDPA_THRESHOLD=8192`, `MTPLX_SUSTAINED_PREFILL=1`, `MTPLX_PREFILL_CHUNK_SIZE=auto`,
`DENSE/REPAGE=2048`. `MTPLX_QSA_PREFILL` is absent (auto), `MTPLX_V3_QSA_INDEX` is absent (defaults on),
`MTPLX_QSA_DENSE_BAND_SDPA` is absent (default off), `MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE` is absent (auto; off
on this 128 GB Mac beside the loaded model per `kernels/prefill_dense_rows.py`), and the seven operator exports
(`MTPLX_PLE_GPU=0`, etc.) are present.

| Lane | Gate / threshold | At 3,523-token prefill | At 3,523 verify/decode |
| --- | --- | --- | --- |
| Sparse prefill (matrix selector + block-sparse attention) | `qwen4_exp.py:5160-5205`: prefill phase, `rows >= 32`, and (`total-rows >= floor(rows)` or `rows >= 2048 and total >= 4096`); `floor(rows)=4096` for wide rows when `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=4096`, else 32,768. Auto-enabled on NAX (`qwen4_exp.py:4904-4930`), master switch `MTPLX_QSA_PREFILL`. | **Off**: one row set `rows=total=3523`, history 0 < floor. (With base 2048 chunks also off: 2048/3523 and 1475/3523.) | N/A |
| Sparse prefill consumer | flash (NAX half2 dsplit4 for rows >=64; rows 32..63 use a different Python kernel) -> Steel direct -> gather -> dense; `qwen4_exp.py:5190-5205`, `10300-10470` | Not reached | N/A |
| QSA block selection for dense prefill | Past 2,052 tokens (`total/4 > block_topk=512`), selector runs. Production has `MTPLX_V3_QSA_INDEX` default on (`qwen4_exp.py:740-742`, path `9100-9320`) and `MTPLX_QWEN4_QSA_POOLED_DIRECT` default on (`qwen4_exp.py:643-651`) but pooled-direct only from 4,096 blocks = 16,384 tokens (`_QSA_POOLED_DIRECT_MIN_BLOCKS=4096`). | **Active at 3,523**: V3 `qsa_index_select(mode="dense_mask")` (or `mode="row_tokens"` for verify when S<=32); Rust uses the eager selector chain. `MTPLX_QSA_PREFILL` auto-on does not change this because large-prefill gate is false. | Verify S=8, total>=2048: V3 path returns `mode="row_tokens"` (`qwen4_exp.py:9285-9320`) feeding rows-gather. |
| Rows-gather verify/decode | `_qsa_gather_enabled()` (`qwen4_exp.py:4336`), `S <= _qsa_gather_max_rows()` (32 production), `total >= _qsa_gather_min_context()` (2048 production; default 16,384). `MTPLX_QSA_GATHER_DECODE` is off by default. | Not applicable (S=3,523 > 32). | **Active at context >= 2,048** for width-8 verify; at 3,523 Python verify takes rows-gather. |
| Dense QSA verify fused | `_qsa_dense_verify_fused_enabled()` (`qwen4_exp.py:4289`); `qsa_dense_verify_supported` (`kernels/qsa_dense_verify_fused.py:657`) rows 1..16; single pass when static kv_len <= 256, split-K/large-cap path above (`DEFAULT_SHORT_KV_THRESHOLD=256`, `choose_n_splits`). | Not applicable. | Active for short contexts (e.g. 35-token autumn); replaced by rows-gather at >=2,048 when S>1. |
| GQA packed SDPA | `MTPLX_GQA_PACKED_SDPA=1`, threshold 8192 (`attention_split.py:47,397-450`). | Not active (<8192). | Not active at 3,523. |
| Pooled-direct selector | `_qsa_pooled_direct_enabled()` default on; needs nb_total >= 4,096 blocks (16,384 tokens). | Not active at 3,523. | Not active. |
| Dense-band SDPA | `MTPLX_QSA_DENSE_BAND_SDPA` default 0 (`qwen4_exp.py:4539-4560`). | Off (default). | Off. |
| Dense prefill row slicing | Auto on only when memory is short (<64 GiB beside MLX); off on 128 GB (`kernels/prefill_dense_rows.py`). | Off. | Off. |

Why V3 matters at 3,523: it is the selector for the dense prefill mask, and it is also what produces the
rows-gather token lists (`mode="row_tokens"`) in production, because any `S>1` call is `_call_prefill`/`decode=False`
(`qwen4_exp.py:9488-9504`). Rust has no V3 selector; its `qsa.rs` runs the eager-oracle/GQA chain
(`qsa.rs:1147-1420`), with `qsa_select` fused scores and radix/ordered top-k. V3's `qsa_block_set_parity` claims
exact top-k set equality against the FP32 oracle, so the dense-mask set may match, but block ordering for
`row_tokens` and the score arithmetic are Class C; it must be disabled in a parity arm to decide whether it
moves bits.

## 3. Rust paths and lane-by-lane comparison

### 3.1 Rust prefill width / block prefill geometry

- `rust/crates/mtplx-bank/src/spans.rs:21-55`: `DEFAULT_CHUNK_ROWS=2048`, coalesce constants, env names
  `MTPLX_PREFILL_CHUNK_SIZE`, `_DENSE`, `_REPAGE`, `MTPLX_PREFILL_TAIL_COALESCE`.
- `spans.rs:88-145` `PrefillWidth::from_vars`: unset/`auto` single knob takes `DENSE` (default 2048); a numeric
  single knob or non-2048 layout width sets `pinned=true`; coalesce on unless falsy.
- `rust/crates/mtplx-engine/src/lib.rs:87-107` `prefill_width_from_env()` reads only those four knobs;
  `mtplx-engine/src/lib.rs:554-568` `prefill_chunk` runs one cache-only forward per span.
- `rust/crates/mtplx-engine/src/lane.rs:772-820`: `block_all = matches!(path, Block) && prefilled==0 &&
  block::prefill_all()`; `body = if block_all { total } else { total - 1 }`; spans are `next_end(...)` from
  `mtplx-bank::spans` (tail merge active when width unpinned and remainder is in `(chunk, min(cap, 1.25*chunk)]`).
- `rust/crates/mtplx-engine/src/block.rs:195-199`: `prefill_all()` is `MTPLX_RS_BLOCK_PREFILL_ALL`, default **false**.
  `block.rs:80-97` captures taps per chunk; `block.rs:99-130` one-row `block_prefill_finish` (with
  `HcV3Suspend`) runs the last prompt token separately; `lane.rs:1082-1095` takes first token from the kept
  last-chunk logits only when `prefill_all` is on.
- `rust/crates/mtplx-cli/src/production_flags.rs:461-476`: `--profile turbo` sets
  `MTPLX_RS_FREE_QPRODUCT=1`, `MTPLX_RS_QSA_ROWS_ATTEND=1`, `MTPLX_RS_QSA_DENSE_VERIFY=1`,
  `MTPLX_RS_PRODUCTION_VERIFY=1`, `MTPLX_FUSED_HC_V3=1`, `MTPLX_QWEN4_HC_VERIFY_READ=1`,
  `MTPLX_PLE_FAST_DECODE=1`, `MTPLX_RS_PLE_PRODUCTION=1` (unless operator-set), and **does not** set any
  prefill width or wide-chunk switch. `--prefill-chunk-tokens` maps to `MTPLX_PREFILL_CHUNK_SIZE`
  (`production_flags.rs:130-131,456`). The test at production_flags.rs:600-670 pins block prefill all off.
- There is **no Rust reader of `MTPLX_QWEN4_PREFILL_WIDE_CHUNK`**, no prompt>2048 rung selection, and no
  per-request prefill admission/wide grant.

Concrete span counts for n=3523 (and neighbors):

| Config | n=3523 spans (followed by one-row finish where applicable) | n=2049 / 2105 / 2560 / 2561 | n=4096 / 4097 |
| --- | --- | --- | --- |
| Python prod (wide 4096 granted, block spans) | `[3523]` (1 forward) | `[n]` / `[n]` / `[n]` / `[n]` (1) | `[4096]` / `[4096,1]` |
| Python `--prefill-chunk-tokens 2048` (or wide refused) | `[2048,1475]` (2) | `[2048,1]` / `[2048,57]` / `[2048,512]` / `[2048,513]` | `[2048,2048]` / `[2048,2048,1]` |
| Rust turbo default (chunk 2048, prefill_all=0) | `[2048,1474]` + `[1]` = 3 forwards | `[2048]+[1]`; `[2104]+[1]`; `[2559]+[1]`; `[2560]+[1]` = 2 | `[2048,2047]+[1]` = 3; `[2048,2048]+[1]` = 3 |
| Rust `--prefill-chunk-tokens 4096` + all=0 | `[3522]+[1]` = 2 | `[n-1]+[1]` = 2 | `[4095]+[1]`; `[4096]+[1]` = 2 |
| Rust `--prefill-chunk-tokens 4096` + all=1 | `[3523]` = 1 (match) | `[n]` = 1 | `[4096]`; `[4096,1]` (match) |
| Rust `--prefill-chunk-tokens 2048` + all=1 | `[2048,1475]` = 2 (match Python 2048 arm) | `[2049]` / `[2105]` / `[2560]` / `[2561]` (Rust merges tiny tails; Python block path does not) | `[2048,2048]`; `[2048,2049]` (Python 2048 arm: `[2048,2048,1]`) |

Thus the cheapest exact geometry match to Python production is Rust turbo + `--prefill-chunk-tokens 4096` +
`MTPLX_RS_BLOCK_PREFILL_ALL=1` (one 3,523-row forward; last row included). Even at 30 tokens Rust's default
29+1 split differs from Python's 30-row forward; it happened to match ocean/arithmetic, but that is not a
general guarantee.

### 3.2 Rust QSA lane selection and thresholds

- `mtplx-qwen4/src/qsa.rs:924-985` `sparse_blocks`: a prefill chunk takes the sparse lane only if
  `block_topk==512 && ratio==4 && half-width dtype && qsa_lanes::takes_sparse_lane(rows,total)`; attention tier
  flash if `attention_serves(rows)` (rows >= 64; `qsa_lanes.rs:231`) and ready, else Steel/direct (off on
  tensor-unit GPUs because `Gate::from_env` disables it, `qsa_sparse.rs:121-132`). Selector: Metal/sparse selector
  when `selector_serves(blocks)` (512 <= blocks <= 8191; `qsa_lanes.rs:237`) and dtype fits, else eager block
  selection (`flash_blocks`, `qsa.rs:964-983`).
- `qsa_lanes.rs:47-62`: `MIN_ROWS=32`, `MIN_CONTEXT=32,768`, `WIDE_ROWS=2,048`, `WIDE_MIN_CONTEXT=4,096`,
  `DSPLIT4_MIN_ROWS=64`, `SIMD_MAX_BLOCKS=8191`; `takes_sparse_lane` at `qsa_lanes.rs:215-225` matches Python's
  production wide gate for wide rows (>=2048) and general 32,768 floor. Constants are compiled in, not read from
  env.
- Rust default eager mask selection (`qsa.rs:1147-1205`) uses `qsa_select::scores` (fused relu/head-sum/div/mask/
  tie-break kernel, documented as bit-identical to the eager chain) + `radix_topk`/`mask_chunked`; fallback is
  `argpartition` + mask kernel. `eager_top` at `qsa.rs:1383-1405`. This mirrors Python's `_select_eager` when V3
  is off, not Python production's default V3 path.
- `qsa_rows.rs:46-56`: `MIN_CONTEXT=4096`, `MAX_ROWS=32`, switch `MTPLX_RS_QSA_ROWS_ATTEND` (turbo sets 1).
  `attention.rs:772-800` asks for token lists/rows-gather when `!RowStable::active()`, `start+rows >= 4096`, and
  geometry serves. Under production verify scope, greedy `VerifyRows::OneRow` enters `QuantizedRowStable` +
  `FreeRows` (`mtp.rs:562-600`), not full `RowStable`, so rows-attend is eligible — but only from context 4,096.
  `qsa_rows.rs:94-100` geometry: bf16, rows 2..=32, heads/kv heads compatible, selected = topk*ratio+ratio.
- `qsa_dense.rs:47-55`: dense verify fused serves rows 1..=16 only while live `kv_len <= 256`
  (`MAX_KEYS = FIXED_DENSE_KEYS = 256`, `mtplx-qwen4/src/lib.rs:65`). Python's fused dense verify supports split
  capacities above 256 (`choose_n_splits`, threshold 256), so contexts 257..2,047 (when S=1..16 verify does not
  take gather) are a Rust fallback window.
- Rust sparse prefill 32..63-row kernel: Python has a half2 consumer for rows 32..63 with >=32,768 history; Rust
  `attention_serves(rows)` requires >=64 and direct Steel is disabled on tensor units, so those rows fall to the
  dense mask (README notes this at `rust/tools/parity/README.md:1641-1646`). At >=8,192 blocks (>32,764 tokens)
  Python uses its kept-keys selector while Rust falls back to eager block selection (`SIMD_MAX_BLOCKS=8191`).

### 3.3 Lane-by-lane status summary

| Python production lane | Rust status / equivalent | Difference that matters |
| --- | --- | --- |
| Prefill base auto 2048 + per-request wide 4096 grant | base 2048 only; no wide chunk reader/grant | **Main 3,523 geometry gap** |
| Block prompt prefill includes last token in last chunk | default excludes last token, one-row finish + `HcV3Suspend`; all=1 opt-in | 1-row vs wide last-row regime; changed for every prompt size |
| Full-prompt block prefill with 2048 chunking / tail coalescing (`_build_prefill_chunk_spans` style only in generation) | `next_end` tail merge in `spans.rs`; block path uses it for body | For 2049..2560 Rust merges a tail Python's block path does not; hidden under wide grant |
| QSA selector: V3 `qsa_index_select` (V3_QSA_INDEX default 1) | eager chain (`qsa_select` fused score + radix/ordered top-k + mask) | Unported Class-C selector; active at 2,052..4,095 prefill / rows-gather token lists >=2,048 |
| QSA sparse prefill (reuse score + SIMD top-k + dsplit4 pair, rows>=64) | ports `qsa_lanes` four kernels + `qsa_sparse` Steel; `MTPLX_QWEN4_QSA_PREFILL_ATTENTION/SELECTOR` | Not active at 3,523; at 4,096+ Rust default chunking keeps first chunk below wide floor; 32..63-row half2 and >8191-block kept-keys selector unported |
| Rows-gather verify (`MTPLX_QSA_GATHER=1`, floor 2,048, rows<=32, all S>1 incl. greedy) | `qsa_rows` GEMV port, `MIN_CONTEXT=4096`, enabled by turbo; eligible under production verify scope | Floor mismatch 2,048 vs 4,096; 3,523 verify differs; production greedy rows are gathered in Python, dense in Rust at 3,523 |
| Dense verify fused (`MTPLX_QSA_DENSE_VERIFY_FUSED=1`) | `qsa_dense` port, turbo sets 1 | Rust caps at 256 live keys; Python handles >256 via split-K |
| GQA packed SDPA >=8192 | not read/ported | Only prompts/keys >=8192 |
| Dense-band SDPA / prefill row slices | not ported | Off by default in production / 128 GB; bit-identical claims, low priority |
| Pooled-direct >=4096 blocks (16K) | not ported | >=16K contexts |
| Fused gate-up prefill >32 rows | pairing exists and is bit-inert; Python fused prefill differs at >32 rows | **Explains >32-row prefill divergence (autumn 35, long 3,523)**; not ported |
| Native engine prefill/verify, compiled GDN, native v3 routes | not ported (README 4413-4414) | Only if all explicit-lane ablations fail |

## 4. Short autumn (35 tokens) vs long prompt (3,523 tokens)

**Autumn 35 tokens is outside every long-context QSA threshold**:
- QSA selection starts at `total/4 > 512` (about 2,052 tokens); at 35 the dense causal mask is used.
- Wide chunk needs prompt >2,048; no wide grant; Python runs one 35-row prefill forward. Rust default runs
  34 rows + a one-row finish, so prefill forward geometry already differs here (unlike ocean/arithmetic, which
  happened to match despite the same split).
- Rows-gather needs total >=2,048 and S<=32; not active at 35.
- Sparse prefill needs rows>=32 and total>=4,096 or history>=32,768; off.
- Dense verify fused is active for both sides at width<=256 live keys (Rust `qsa_dense` supports 256) — ocean/arithmetic also use it and match.

So the first divergence at "revealing ... underlying" is most likely:
1. **`MTPLX_FUSED_GATE_UP=1` prefill change at >32 rows.** `rust/tools/parity/README.md:468-472` records that
   Python's fused gate/up alone changes a prefill body of 33+ rows (unchanged at 32), while the port's pairing
   (`mtplx-qwen4/src/moe.rs:561-595`) is bit-inert. This is consistent with 30-token ocean matching while 35-token
   autumn can diverge, and also affects the 3,523-token prompt. Arithmetic 39 tokens matches on its short answer
   `391`, which does not prove the prefill logits match.
2. **Rust prompt-minus-last prefill split / one-row finish** (34+1 vs Python's 35-row forward), including the
   `HcV3Suspend` in the one-row finish. Test Rust `--prefill-chunk-tokens 4096` + `MTPLX_RS_BLOCK_PREFILL_ALL=1`
   on autumn before attributing the divergence to a verify/draft lane.
3. **Block-drafter width-8 path**: Python widths >4 route 4-bit draft scoring through `nax_q4_matmul`, which the
   port does not have (`README:4409-4416`); draft proposals differ, and production greedy verify runs wide lanes
   (dense QSA SDPA + grouped MoE) whose row outputs can depend on the round's row set even when acceptance is
   target-driven. Test width 4 vs 8 and block vs AR.
4. Other already-known model-lane gaps (coalesced MoE, qproduct, dense QSA verify, HC verify read, etc.) remain
   candidates but ocean exactness with the final scope makes them less likely as sole cause.

Recommended autumn discriminator (cheap): run autumn with Python/Rust **AR** (`--generation-mode ar`) and with
block width 4 vs 8; toggle `MTPLX_FUSED_GATE_UP=0`. If AR matches through the same prefix while block diverges,
it is a verify/draft lane; if AR also diverges, prefill numerics (gate-up/MoE/prefill split) are implicated.

## 5. Prioritized hypotheses for the 3,523-token first-token divergence

Ordered by evidence strength and ease of falsification:

- **H1 (High): Python one 3,523-row prefill forward vs Rust default 2048+1474+1.** Confirmed chunk plans and
  receipts. Moving Rust to chunk 4096 + block all=1 should reproduce Python's first-token prefill geometry.
- **H2 (High, confounded with H1): Rust excludes the last prompt token from the prefill chunk** (default
  prompt-minus-last + one-row finish with `HcV3Suspend`) while Python includes it in the wide forward.
  `MTPLX_RS_BLOCK_PREFILL_ALL=1` removes this. Test alone against Python chunk-2048 arm / Rust R3.
- **H3 (High): `MTPLX_FUSED_GATE_UP=1` paired prefill >32 rows is numerically different in Python and not ported
  to Rust.** Toggle in Python; affects both 3,523 and 35. README evidence is explicit.
- **H4 (Medium-High): Python's default V3 QSA indexer path (`MTPLX_V3_QSA_INDEX=1`) at 2,052..4,095 tokens and
  V3-generated rows-gather token lists vs Rust eager oracle.** Rust has no V3 port. Toggle
  `MTPLX_V3_QSA_INDEX=0` (and `MTPLX_QWEN4_QSA_POOLED_DIRECT=0`), compare first-token/top-k and continuation.
- **H5 (High for post-first-token): Rows-gather threshold mismatch 2,048 (Python) vs 4,096 (Rust)**. At 3,523
  Python verify is gathered, Rust dense; Rust also lacks Python's >256-key split dense verify. First token is
  prefill-only, so H5 cannot explain token 1, but it will explain divergence from token 2 unless prefill matches
  and gather is aligned. Test Python `MTPLX_QSA_GATHER=0` or `MTPLX_QSA_GATHER_MIN_CONTEXT=4096`; fix Rust
  `qsa_rows::MIN_CONTEXT` to read/use 2,048.
- **H6 (Medium, prompts >=4096): Sparse prefill lane engagement and geometry.** At a 4,096-token prompt Python's
  single wide chunk takes the sparse lane; Rust default 2,048 chunking keeps both chunks below 4,096 (2,048 and
  2,047/4,095) so the lane never starts. At 8,192 Python wide produces `[4096,4096]` both sparse; Rust R1 matches,
  while default R0 starts the sparse lane only from its second 2,048 chunk at different boundaries. Test prompt
  ladder 4096/8192 with R1 vs P0 and `MTPLX_QSA_PREFILL=0` on Python.
- **H7 (Low for 3,523, Medium for 2049..2560 without wide): tail-merge mismatch** (`next_end` merges tails
  Python's block-drafter plain slices don't). Hidden under granted 4,096; test with wide refused/forced 2048.
- **H8 (Low, fallback):** unported native engine/compiled GDN/other prefill lanes or QSA cuts; test Python
  `MTPLX_NATIVE_ENGINE=0` and compare `mlx_recorded_dispatches` / first-token top-k.
- **Not at 3,523:** sparse prefill, GQA packed SDPA, pooled-direct, kept-keys selector, 32..63-row half2,
  dense-band SDPA, row-slice prefill (all gated off by context/geometry/defaults).

## 6. Trace / ablation plan (minimal, no benchmarks)

Use short-lived probe servers on free ports (as the 2026-12-29 broad probe did), never port 8003; take the
shared model-load lock; greedy (`temperature=0`), thinking off, `max_tokens` small; fresh request/session each
prompt so `cached_tokens=0` (the recorded probe had 0). A server restart is needed per env arm; send the prompt
ladder to each server rather than restarting per prompt.

Prompts:
- `L3523`: the exact repeated prompt from broad_probe (`The ocean is deep and old. ` repeated), 3,523 tokens.
  Run `max_tokens=1`/`8` for first-token isolation and `24` for continuation.
- `A35`: the 35-token autumn prompt.
- `O30` / `R39`: ocean and (optionally) arithmetic sanity, expecting exact match.
- Boundary ladder (same repeated text trimmed): 2,048, 2,049, 2,105, 2,560, 2,561, 4,096, 4,097 tokens.
- Optional longer: 8,192 (wide 4096 -> two 4,096 chunks) and 16,384 for pooled-direct/GQA thresholds.

Note on overrides: `/health profile_env` reports many production lanes with `override_allowed=false` (for example
`MTPLX_QSA_DENSE_VERIFY_FUSED`, `MTPLX_FUSED_GATE_UP`, `MTPLX_QWEN4_PREFILL_WIDE_CHUNK`), yet the 2026-12-29
lane ablation showed operator env exports did reach the Python process and changed outputs for such keys. Launch
each Python arm with the export and check `/health profile_env.<key>.observed` before trusting the arm.

Python server arms (all `PYTHONPATH=~/.mtplx/overlay-hol/pkg`, `--profile turbo`, the seven operator exports):
- `P0` production baseline (do not pass `--prefill-chunk-tokens`; verify `prefill_wide_chunk.granted=true` in
  the new record).
- `P1` `--prefill-chunk-tokens 2048` (deterministic base plan; equals wide-off).
- `P2` `P0` + `MTPLX_FUSED_GATE_UP=0`.
- `P3` `P0` + `MTPLX_V3_QSA_INDEX=0` + `MTPLX_QWEN4_QSA_POOLED_DIRECT=0`.
- `P4` `P0` + `MTPLX_QSA_GATHER=0` (or `MTPLX_QSA_GATHER_MIN_CONTEXT=4096`) for continuation/verify isolation.
- `P5` optional `P0` + `MTPLX_QSA_PREFILL=0` for the 4,096 ladder (sparse lane engagement control).
- `P6` optional `P0` + `MTPLX_NATIVE_ENGINE=0` only if all else fails.

Rust server arms (same pack, `--profile turbo`, `--block-width 8`, production verify scope auto-set):
- `R0` turbo default: chunk 2048, `MTPLX_RS_BLOCK_PREFILL_ALL` unset (3 forwards at 3,523).
- `R1` `--prefill-chunk-tokens 4096` + `MTPLX_RS_BLOCK_PREFILL_ALL=1` (single 3,523-row block forward;
  exact Python geometry). This is the highest-value first arm.
- `R2` `--prefill-chunk-tokens 4096` only (width match, last-token one-row finish).
- `R3` `MTPLX_RS_BLOCK_PREFILL_ALL=1` only (last token in chunk, width 2048).
- `R4` optional with `MTPLX_RS_QSA_ROWS_ATTEND=0` for continuation if R1 first token matches but later tokens
  differ; also compare Python `P4`.

Decision tree / expected run budget:
1. **Stage 1 (highest information, 3 server starts, ~10 requests):** `P0`, `R0`, `R1` on `L3523` (max_tokens 8
   and 24), `A35`, `O30`. If `R1` output equals `P0` for the full 24 tokens, H1+H2 explain the divergence and
   no QSA selector/gather hypothesis is needed. If first token matches but later tokens differ, go to Stage 3.
   If first token still differs, H3/H4/H8 remain.
2. **Stage 2 (geometry vs lanes, 4 server starts, ~12 requests):** `P1`, `R3`, `P2`, `P3` on `L3523` (max_tokens
   8 or 24) and `A35`. `R3` vs `P1` isolates width 2048 geometry (expect only differences from FUSED_GATE_UP/V3/
   native lanes). `P2` vs `P0` isolates FUSED_GATE_UP >32 rows; `P3` vs `P0` isolates V3 QSA index.
3. **Stage 3 (verify/QSA continuation, 2-4 server starts, ~10 requests):** `P4` vs `R1`/`R0` on `L3523`
   max_tokens 24; boundary ladder `2048,2049,2105,2560,2561,4096,4097` on `P0` and `R1` (max_tokens 8) to map
   prefill chunk transitions and 2,048/4,096 QSA floors. If `R1` matches `P0` at 3,523 through token 24 but
   Python gather is active, the gather floor difference is either numerically inert on this text or already
   matched; still test `4096` and `2048` boundaries.
4. **Stage 4 (optional long lanes, 2 server starts, ~4 requests):** `4096`/`8192` prompts on `P0`, `P5`, `R1`;
   `MTPLX_QSA_PREFILL=0`/Rust switches isolate sparse prefill; `MTPLX_GQA_PACKED_SDPA=0` if 8,192 keys.
Total: ~8-10 server launches and ~30-40 requests, no timing claims, no heavy benchmark. Reuse one load per arm.

Metrics to capture per request:
- **Python receipt** (`~/.mtplx/logs/request-log-<port>.jsonl`, newest record):
  `prompt_tokens`, `completion_tokens`, `finish_reason`, full response text (client), `context_len`,
  `prefill_admission_shed.prefill_chunk_requested/tokens` (and `action`), `prefill_wide_chunk` (`granted`,
  `granted_chunk_tokens`, `candidate_chunk_tokens`, `growth_bytes`, `decided_by`), `prefill_width_steps`
  (`granted_chunk_tokens`, `rungs`, `chunks_by_width`, `step_downs`), `prefill_total_steps`,
  `prefill_native_steps`, `prefill_forwards`, `prefill_routes.gdn_wide_recurrence` and
  `moe_prefill_combine`, `prompt_eval_time_s`, `prefill_tok_s`, `block_draft_width`, `verify_width_counts`,
  `verify_calls`, `drafted_tokens`, `accepted_drafts`, `draft_native_rounds/draft_total_rounds`,
  `verify_native_rounds/verify_total_rounds`, `runtime_receipt.decline_counters`,
  `native_site_dispatches`, `cached_tokens`/`session_cache_hit` (must be 0/fresh). `/health` `profile_env`
  observed values (`MTPLX_FUSED_GATE_UP`, `MTPLX_V3_QSA_INDEX` if stamped, `QWEN4_PREFILL_WIDE_CHUNK`,
  `QSA_GATHER*`, `QSA_DENSE_VERIFY_FUSED`) plus `qwen4_install_reports`.
  For QSA lane engagement not currently logged: `mtplx.models.qwen4_exp.v3_route_counters()`,
  `mtplx.kernels.v3_qsa_index.route_counters()`, `_qsa_prefill_engagement()` (or set
  `MTPLX_QSA_PREFILL_DEBUG=1` / `MTPLX_QSA_PREFILL_ENGAGEMENT_FILE`), and `selection_dump_ref.py` for sparse
  prefill block dumps. Add these to `/health`/log if a deeper trace is needed.
- **Rust receipt**: `/health` `engine.prefill_width` (`chunk`, `pinned`, `coalesce`), `scheduler.prefill_chunks`
  (take before/after; cumulative), `engine.block_width`, `engine.generation_mode`, `engine.state`; response
  `timings` (`prompt_n`, `predicted_n`, `prompt_ms`, `predicted_ms`, `draft_n`, `draft_n_accepted`);
  `mtplx_stats.server`, `mtplx_stats.finish_reason`, `mtplx_stats.speculation` (`drafted_tokens`,
  `accepted_drafts`, `verify_calls`, `verify_width_counts`, `drafted_by_depth`, `accepted_by_depth`,
  `draft_seconds`, `verify_seconds`, etc.); first-token top-k/logprobs if requested; full response text.
  Rust currently exposes no per-request prefill forward count or QSA lane counters; `scheduler.prefill_chunks`
  delta plus `engine.prefill_width` is the available proxy. For exact lane tracing, add counters analogous to
  `qsa_lanes::counts()` / rows-attend engagement into `/health` or `mtplx_stats`.

## 7. What would be needed to port missing lanes, and test fixtures

Existing fixtures/tools that already cover parts of this:
- `rust/tools/parity/qsa_lanes_ref.py` -> `qsa-lanes-ref.json`: Python's four sparse prefill kernels (reuse score,
  SIMD top-k, dsplit4 merge/pair); Rust `cargo test -p mtplx-qwen4 qsa_lanes`. Covers sparse prefill for rows>=64,
  512..8191 blocks.
- `qsa_rot8_ref.py` -> `qsa-rot8-ref.json`: S-Mode rotated QSA scores; `qsa_kv_int8_ref.py` -> `qsa-kv-int8-ref.json`:
  INT8 KV lane (not active in lossless production).
- `selection_dump_ref.py` + `compare_selection.py`: sparse prefill block-for-block dumps via
  `MTPLX_QWEN4_PREFILL_SELECT_STATS` / Rust `qsa_dump.rs`. Covers the sparse-lane selector, not V3's dense-mask
  or row_tokens paths.
- `long_cases.py`: ledger 4K/8K/22K prompts; stock-style parity recorded `ledger-8192` 1/1 identical, 32 tokens
  (`README:965-968`). Proves eager selector + dense 2048 chunk path, not production lanes.
- `prefill_spans_truth.py` + `spans_cases.json`: `_build_prefill_chunk_spans` for 12 knob settings and 33 counts;
  covers Rust `mtplx_bank::spans`, chunk 4096 cases, but not block-drafter's plain-slice/override path or the
  per-request wide grant.
- `block_draft_ref.py` / `block-draft-ref.json`, `moe_grouped_ref.py`, `lut4_*_ref.py`, `hc_v3_ref.py`: verify/kernel
  fixtures; no fixture for Python's paired prefill >32 rows, V3 QSA select, or wide-chunk grant.

Gaps / port work:
1. **Wide prefill chunk grant (highest priority).** Port `qwen4_wide_prefill_rungs`/`qwen4_wide_prefill_chunk_tokens`
   semantics (prompt>2048, not pinned, rungs widened from stamped 4096, per-request memory admission and fallback),
   and a request-scoped width override into `Engine::prefill_width`/lane spans. Until then, parity runs can set
   Rust `--prefill-chunk-tokens 4096` and Python `--prefill-chunk-tokens 2048`/wide-off to isolate. Fixture:
   spans_cases already has chunk=4096; add unit cases for rung filtering (n<=2048 -> [], n=2049.. -> [4096]) and
   admission fallback (no new GPU fixture needed).
2. **Block-drafter prompt split / last-token inclusion.** Decide whether to align Rust's default to Python's
   full-prompt prefill (like `MTPLX_RS_BLOCK_PREFILL_ALL=1`) or keep the prompt-minus-last workaround; for
   production parity at long prompts it must match the wide forward's last row. Fixture needed: forward-count and
   first-token/top-k fixture for prompts 30/35/2048/2049/3523 under wide on/off; no such fixture exists today
   (`block-draft-ref.json` is drafter-only). `MTPLX_RS_BLOCK_PREFILL_ALL=1` can be tested immediately.
3. **Fused gate-up prefill >32 rows.** Either port Python's paired/fused prefill arithmetic/numerics or document
   that production parity requires `MTPLX_FUSED_GATE_UP=0` on Python (or a port of the paired prefill). Existing
   `lut4_kernel_ref.json`, `lut4_mm_ref.json`, `lut4_layer_ref.json`, `lut4_token_gate.py` cover kernels/verify;
   a new seeded/reference fixture at prefill row counts 32/33/35/2048+ is needed to prove the >32-row divergence
   and pin the port. Note `README:468-472` already records the phenomenon; `moe.rs` explicitly says the port's
   pairing is bit-inert.
4. **V3 QSA index selector.** Either port `mtplx/kernels/v3_qsa_index.py` (tiled MPP/SIMD score + hierarchical
   top-k; Class C) or require `MTPLX_V3_QSA_INDEX=0` for exact-parity runs. Fixture missing: add `qsa_v3_ref.py`
   recording `qsa_score_v3`/`qsa_topk_v3` digests and block sets / `row_tokens` order at 880 blocks (3,523 tokens),
   2,048 blocks (8,192), etc.; extend `selection_dump_ref.py` to dump V3 dense-mask and row-tokens outputs, since
   current dump only covers sparse `flash_prefill`. First cheap test: `MTPLX_V3_QSA_INDEX=0`.
5. **Rows-gather floor.** Change `qsa_rows::MIN_CONTEXT` from compiled 4096 to production's 2048 (prefer
   `MTPLX_QSA_GATHER_MIN_CONTEXT` env read, default 2048) and add tests at history 2,047/2,048/2,049 and
   continuation parity at 2,048/3,523/4,096. Existing `qsa_rows.rs` tests compare to stock gathered chain at 2,4,8
   and 2052 width; Python `qsa_rows_attend` probe covers its stock chain; a server-level fixture at width-8 verify
   across the 2,048 boundary is needed (no standalone JSON today, but small).
6. **Dense verify fused >256 keys.** Port Python `choose_n_splits` / capacity handling or use Python
   `MTPLX_QSA_DENSE_VERIFY_FUSED=0` for 257..2,047 contexts. No dense-verify-fused fixture currently in
   `rust/tools/parity` (qsa-dense kernel tests are in-process). Add `qsa_dense_verify_fused_ref.py` with rows
   1..16, capacities 256/512/2048, live lengths across thresholds.
7. **Longer-context/QSA coverage gaps** (for prompts >=4,096, >=8,192, >=16K, >=32K): sparse prefill is ported and
   has qsa-lanes fixtures, but first ensure wide chunk + full-prompt split so Rust actually enters it. Missing:
   32..63-row half2 kernel (needs 32,768 history; add fixture or document), kept-keys selector >8,191 blocks
   (`README:819-826`, no fixture), pooled-direct >=4,096 blocks (`README` says not ported; add fixture or keep
   parity env `MTPLX_QWEN4_QSA_POOLED_DIRECT=0`), GQA packed SDPA >=8192 (unported; toggle
   `MTPLX_GQA_PACKED_SDPA=0` for parity).
8. **Diagnostics gap.** Python logs prefill chunk/wide receipts but not QSA route counts; Rust `/health` shows
   `engine.prefill_width` and cumulative `scheduler.prefill_chunks` but not per-request forward count or QSA lane
   counts. For a clean trace, add per-request `prefill_forwards`/QSA counters to `mtplx_stats` (Rust) and
   V3/QSA engagement counters to Python `/health` (or a small diagnostic endpoint), then the ablation can be run
   with the same fields on both sides.

## 8. Recommended next actions (in order)

1. **Run the geometry arm first**: Rust turbo + `--prefill-chunk-tokens 4096` + `MTPLX_RS_BLOCK_PREFILL_ALL=1`
   versus Python production baseline on the 3,523-token prompt (`max_tokens=8` and `24`), capturing the Python
   receipt and Rust `engine.prefill_width`/`scheduler.prefill_chunks`. This tests H1+H2 with one Rust restart.
2. If first token matches but continuation differs, test Python `P4` (`MTPLX_QSA_GATHER=0` or
   `MTPLX_QSA_GATHER_MIN_CONTEXT=4096`) and plan the `qsa_rows` 2,048 floor port (H5).
3. If first token still differs, run `P2` (`MTPLX_FUSED_GATE_UP=0`) and `P3` (`MTPLX_V3_QSA_INDEX=0` +
   `MTPLX_QWEN4_QSA_POOLED_DIRECT=0`) against `R1`; use first-token logprobs/top-k to identify the lane that
   closes the gap (H3/H4). Run the same toggles on autumn 35 to separate the short case.
4. Then run the boundary ladder 2048/2049/2105/2560/2561/4096/4097 and 4096/8192 sparse-lane control arms to
   validate chunk-plan transitions and to decide the port order: wide chunk/admission, full-prompt block prefill,
   rows-gather floor, V3 selector (or kill-switch), fused gate-up prefill >32 rows.
5. Only after the 3,523 case is exact, port longer-context gaps (32..63-row half2, kept-keys >8191 blocks,
   pooled-direct, GQA packed) and add the missing fixtures listed in section 7.
