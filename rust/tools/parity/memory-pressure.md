# Memory pressure, admission and the guard loop: Python parity ledger for the Rust port

This is the implementation ledger for Python MTPLX's memory-pressure stack:
what the installed Python does, in what order, with which exact thresholds,
and where the Rust port stands. It complements
[`README.md`](README.md) and the machine-readable vectors in
[`memory-guard-vectors.json`](memory-guard-vectors.json).

**Sources (read from the installed runtime, not the worktree copy).**
`$HOME/Library/Application Support/MTPLX/runtime-venv/lib/python3.14/site-packages/mtplx`
(`mtplx 3.0.0`, CPython 3.14.5):

| File | SHA-256 |
|---|---|
| `system_memory.py` | `14d0209002de691572c60b52daea0cfbab888e1f26d20df3533cfe66f5321ae1` |
| `os_memory.py` | `0cd877069da774366f3984455ba047af44f9519a3a252939ee6d93df1361b967` |
| `server/openai.py` | `4e7727bf5433d515db3d4f3343268bb18406399b6a9dd2d3ebb396ade73265d5` |
| `session_bank.py` | `06c11db118c325eb5192797bbe6725ab4135a84b1b5215dd1bce111939b9be01` |
| `server/prefill_safety.py` | `4d406e46286a235fd8eee9297462ded056bc227da349ba57ebfe06b702868f78` |
| `engine_session.py` | `fc64a9af20dc3752cc8a8f4adc9b50e54069c8d9cd7389a0d3bf343fea0d62a0` |
| `errors.py` | `7eb4a073c5d42eb71c68df75723f36a7fd80a6600422a61b7b04c17b5936cbea` |

Line references below are to those installed files. `server/openai.py` is
64,500 lines; `system_memory.py` is 974. The worktree's `mtplx/server/openai.py`
and `mtplx/session_bank.py` differ from the installed copies and are **not**
the target of this ledger.

**Rust state snapshot.** The worktree branch is `feat/native-telemetry` as of
2026-12-28. Several files have uncommitted, concurrently edited work from
other agents. Status below is a snapshot of what was present when this audit
was written (uncommitted `mtplx-thermal/src/system_memory.rs`,
`mtplx-thermal/src/os_memory.rs`, `mtplx-server/src/memory_footprint.rs`,
`mtplx-server/src/memory_guard.rs`, bank trim additions in
`mtplx-bank/src/index.rs`, `mtplx-engine/src/bank.rs`,
`mtplx-engine/src/handle.rs`, plus small wiring). Treat line numbers in those
files as approximate; the symbol names are the stable reference. This audit
did not edit any Rust file, the parity README, or anything outside the two
files named at the top.

**Post-audit status (batch 9).** The in-progress modules above are now
integrated: `mtplx-thermal` carries the full `system_memory.rs` and
`os_memory.rs` ports, the server runs the guard loop and publishes its
readings and health through `/health` and the JSON snapshot, the allocator
probe uses the host allowance and footprint floor, and the engine's bank trim
protects in-flight sessions and cancels queued SSD persistence. The guard
tests replay the 19 Python decision sequences in the vectors file. Where the
sections below say those pieces are "not yet wired", read that as the state
when the audit was taken; the remaining gaps after batch 9 are the dynamic
bank ceiling, the sustained-critical abort (tracker and request checks),
allocation/resource-count sheds, prefill admission, the per-chunk guard,
memory-priced refusal, `MTPLX_MEMORY_BUDGET`, the plan-shaped default context
window, and native telemetry/dashboard support for the pressure fields.

**Post-audit status (batch 10).** The plan-shaped default context window,
`MTPLX_MEMORY_BUDGET`/`--memory-budget`, the `--allow-swap` window and plan
semantics, native telemetry schema 3 (pressure, guard events/health, memory
attribution) and the fixture-driven system-memory vector tests have landed
too. Dashboard schema-3 consumption is still pending. What remains of this
ledger is the dynamic bank ceiling, sustained-critical abort, the
allocation/resource-count sheds, prefill admission and its reclamation
ladder, the per-chunk guard and memory-priced refusal, the `allow_swap`
admission bypass, and the retrieval/prefill-safety policies.

**Post-audit status (batch 11).** The dynamic bank ceiling's plan math and
guard-tick trim/event are now ported: `transient_reserve_bytes` and
`bank_dynamic_ceiling` in `mtplx-engine` feed a per-tick bank trim with the
`dynamic_ceiling` reason and Python's event shape. Still open within the
ceiling are put-time `effective_max_bytes` enforcement and the per-session
activity-pin touch; the Rust engine hard-protects running sessions already.

## 0. Vector file and schema

[`memory-guard-vectors.json`](memory-guard-vectors.json) is generated from the
installed Python package. It uses only synthetic readings and inputs; it
contains no model weights, prompt data, or host memory capacity. The one
host-derived constant used is the kernel free-page target
`starved_free_bytes() = 65,536,000` (`4,000` pages × `16 KiB`, which is also
Python's documented fallback). That value is recorded under
`generated_from.starved_free_bytes`; any vector depending on it is only valid
for that value.

**How the vectors were produced (exact method).** A throwaway script under
`/tmp` ran under the runtime venv and imported the installed package directly:

* `mtplx.system_memory` — direct import; all floor, detector, credit and
  shortfall vectors call the installed functions. No real kernel read was used
  for any synthetic vector. Only `read_system_memory` vectors injected
  `system_memory._reader` with a synthetic reader, then restored it; that is
  recorded in the JSON.
* `mtplx.server.openai` — direct import (about 2.5 s; no model load, no
  network). `_MemoryPressureGuard` vectors instantiate the actual class and
  call `decide(level, now, busy)` and `deferred_for_s(now)`.
  `_note_critical_pressure_tick` / `_pressure_abort_requested` vectors call
  the installed functions with a stub state; `ts` is stripped from expected
  event payloads.
* Host-allowance, footprint-floor and allocator-level vectors call the
  installed `openai` functions with stub states. `openai.phys_footprint_bytes`
  and/or `openai._mlx_memory_stats_live` were replaced with synthetic returns
  for those vectors and restored afterwards. That is recorded in the JSON.
* `mtplx.errors` — direct calls to `is_allocation_failure` /
  `is_resource_count_failure`.

The generator clears a fixed list of `MTPLX_*` variables before every vector
(recorded as `generated_from.controlled_env`); each vector's `env` object names
only the variables it sets. Every expected output is the value Python returned
at generation time.

**Schema (`mtplx.memory-guard-vectors/v1`).**

```
{
  "schema": "mtplx.memory-guard-vectors/v1",
  "generated_from": {
    "mtplx_version", "python_version", "python_implementation",
    "system_memory_py_sha256", "server_openai_py_sha256",
    "extraction": { ... what was imported vs injected ... },
    "starved_free_bytes": {"value_used": 65536000, "note": ...},
    "controlled_env": [...], "env_baseline", "synthetic_inputs_only": true,
    "host_machine_note"
  },
  "conventions": {
    "bytes", "seconds", "optional_fields", "reading_fields",
    "previous_index", "env"
  },
  "constants": {
    "system_memory": {...}, "guard_loop": {...},
    "prefill_admission": {...}, "host_allowance": {...},
    "prefill_cache_clear": {...}
  },
  "guard_decide": {
    "class": "_MemoryPressureGuard",
    "constructor": {"min_retrim_s":120.0,"warning_defer_max_s":60.0,"min_edge_spacing_s":30.0},
    "state_fields": ["prev_level","last_action_ts","action_owed","defer_since"],
    "decide_signature": "decide(level: int, now: float, busy: bool) -> bool",
    "vectors": [{
      "name", "edge", "params", "note"?,
      "steps": [{
        "call": {"level": int, "now": float, "busy": bool},
        "trim": bool,
        "deferred_for_s_before": float,
        "state_after": {"prev_level", "last_action_ts", "action_owed",
                        "defer_since", "deferred_for_s_at_now"}
      }],
      "deferred_for_s_probes"?: [{"now": float, "deferred_for_s": float}]
    }]
  },
  "critical_pressure_tracker": {
    "functions": [...], "constants": {"PRESSURE_ABORT_TICKS": 3},
    "events": "...", "vectors": [{
      "name", "prearmed_event", "note"?,
      "steps": [{
        "call": {"level": int, "busy": bool},
        "streak_before", "streak_after",
        "abort_requested_before", "abort_requested_after",
        "new_events": [{"action","level","streak"?}]
      }]
    }]
  },
  "system_memory": {
    "system_memory_floors": {"formula", "vectors": [...]},
    "crash_guard_floors": {...},
    "reading_floors": {...},
    "admission_floors": {...},
    "system_pressure_level": {...},
    "thrashing_base": {...},
    "compressor_full": {...},
    "compressor_byte_thresholds": {...},
    "compressor_runaway": {...},
    "compressor_episode": {...},
    "reading_window": {...},
    "reclaimable_inactive_credit_bytes": {...},
    "effective_admission_available_bytes": {...},
    "admission_shortfall_bytes": {...},
    "parse_bytes": {...},
    "system_memory_guard_enabled": {...},
    "read_system_memory_rehearsal": {...},
    "to_dict": {...},
    "host_memory_allowance_bytes": {...},
    "footprint_floor": {...},
    "allocator_pressure_level": {...},
    "env_gates": {...},
    "error_classification": {...}
  }
}
```

**Reading object.** Every `reading` / `previous[i]` is a full `SystemMemory`
serialization with these 13 fields, in Python's field order:
`available_bytes:int, total_bytes:int, level_percent:int, free_bytes:int|null,
file_backed_bytes:int|null, wired_bytes:int|null, compressor_bytes:int|null,
swap_used_bytes:int|null, monotonic_s:float, inactive_bytes:int|null,
purgeable_bytes:int|null, speculative_bytes:int|null, internal_bytes:int|null`.
`wired_bytes` defaults to `0` in Python, so it is serialized as `0`, not
`null`, for the default. `env` values are strings or absent; per-vector env is
set with the rest of the controlled variables cleared.

**Vector counts in this file.** 19 guard decision sequences (124 `decide`
calls), 4 sustained-critical tracker sequences, 101 `system_memory_floors`
vectors, 18 `crash_guard_floors`, 12 `reading_floors`, 12 `admission_floors`,
17 `system_pressure_level`, 22 `thrashing_base`/`memory_thrashing`, 12
`compressor_full`, 13 threshold vectors, 8 `compressor_runaway`, 5
`CompressorEpisode`, 2 `ReadingWindow`, 26 inactive-credit vectors, 6
effective-available, 16 admission-shortfall, 20 `_parse_bytes`, 12 guard-enable,
7 rehearsal reads, 5 `to_dict`, 19 host-allowance, 8 footprint-floor, 9
allocator-pressure, 44 env-gate and 8 error-classification vectors.

**Using the vectors from Rust tests.** Deserialize `SystemMemory` readings into
the Rust struct (all 13 fields). For functions that read the environment,
pass the vector's `env` map (or drive the same env-gated constructor) rather
than the process environment; for the `starved_free_bytes`-dependent vectors,
inject `65,536,000` or run only where `starved_free_bytes()` is known to be
that value. `previous_list_includes_self_skipped` requires the same reading
object/reference in the previous list and current argument (Python's `is`
check); with by-value Rust use `ptr::eq` on the same reference or special-case
the vector as a documented identity test.

---

## 1. Executive findings the port must account for

1. **A suppressed rising edge is consumed.** `decide` sets `prev_level = level`
   in a `finally` on every call. A 1→2 rise blocked by `min_edge_spacing_s`
   does not retry when the spacing later elapses if the level is still 2; only
   a fresh rise or `min_retrim_s` re-arm fires. Vector
   `suppressed_rising_edge_is_consumed` pins this. It contradicts the naive
   reading of "re-arm after 30 s".
2. **Boundaries are exact and asymmetric.** `free >= guard_abort` is not
   thrashing; `available < abort_floor` is CRITICAL and `==` is WARNING;
   `available < shed_floor` is WARNING and `==` is normal; `compressor >=`
   quarter; `growth >=` minimum and rate; `elapsed > 0` for starved swap;
   `>=` for defer (`now - defer_since >= warning_defer_max_s`). Vectors pin
   each side.
3. **Two floor ladders are deliberate.** `system_memory_floors` eases the
   sub-48 GiB admission floor to `512 MiB + wired//64` (and shed to
   `max(2*abort, wired//8)`), while `crash_guard_floors` keeps
   `max(1 GiB, 2.5% RAM, wired//16)` for `thrashing_base` and
   `compressor_full`. `system_pressure_level` uses the eased floors for the
   supply test and the crash floors for the detectors, then takes the worst.
4. **The inactive credit is admission-only.** It never enters
   `system_pressure_level`, `thrashing_base`, `compressor_full`,
   `compressor_runaway` or the floors. It is at most 25% of strictly disjoint
   inactive bytes, 4 GiB, and half the compressor headroom, and only on
   ≥96 GiB Macs with calm free pages/compressor/swap. Vectors cover each gate.
5. **Source selection has a quirk at level 0.** The guard loop computes
   macOS level, allocator level, then system level. System level is always
   ≥1, and the rule is `if system_level > level: level, source =
   system_level, "system_available"`. A macOS/allocator result of 0 (unknown)
   is therefore raised to 1 with source `system_available` even when the
   system guard is disabled or the machine is normal. `combine_pressure(0, 1,
   0.0, 1) == (1, "system_available")` is pinned in both Python and the
   in-progress Rust unit test.
6. **Ties at WARNING+ blame the allocator; system only claims strict >.**
   If allocator level ≥2 and ≥ macOS level, allocator wins (including ties).
   If macOS ≥2 with a zero allocator fraction (probe bailed), source is
   `unknown`. System only replaces the source when strictly higher.
7. **Abort tracker softens only system-only CRITICAL.** The sustained tracker
   sees `abort_level = max(level, system_abort_level)`, where a system-only
   CRITICAL (no thrash, no compressor_full) becomes 2 if
   `available + allocator_pool >= abort_floor`. The trim guard still sees the
   full level 4. An armed event is cleared on any sub-critical or idle tick,
   and `pressure_abort_cleared` records that tick's `level`.
8. **Cadence follows only the system level.** Sleep is 2 s when
   `system_level >= 2`, otherwise 10 s. Allocator/macOS WARNING alone keeps a
   10 s tick. Exceptions inside a tick are swallowed, set `system_level = 1`
   for the next sleep, and leave dashboard readings untouched.
9. **The pressure guard's trim target is not the dynamic ceiling.**
   WARNING trims to `min(bank.total_nbytes, bank.max_bytes)//2`; CRITICAL to 0.
   The dynamic ceiling runs independently every tick and trims to
   `effective_max_bytes()` only when `total_nbytes > ceiling + 256 MiB`.
10. **Only the pressure loop clears the allocator cache conditionally.**
    `mx.clear_cache()` runs in `pressure_trim` only when entries were evicted
    or level ≥ 4. Dynamic ceiling never clears it. Allocation failure and
    resource-count shed always clear it. Prefill admission clears it through
    `_release_allocator_pool`.
11. **The admission is fail-open and the per-chunk guard is the backstop.**
    An exception in `_prefill_admission_shed` records
    `prefill_admission_shed_error` + `guard_degraded`, admits (returns a
    receipt with `admitted_unchecked: true`) and leaves the runtime backstops
    active. `_PrefillSystemGuard` throttles to 0.2 s, reserves the costliest
    forward, and sheds once before aborting.
12. **Python floats show up in two comparisons.** `8.7 - 3.7` is
    `4.999999999999999`, so the `min_retrim_s=5.0` re-arm does not fire at
    8.7. Separately, Python's `round(x, 1)` is not the naive
    scale/half-even rule: `round(0.05, 1) == 0.1`, `round(0.35, 1) == 0.3`,
    `round(0.25, 1) == 0.2`. The in-progress Rust `round_tenth` currently
    gives 0.0 and 0.4 for 0.05 and 0.35 (vector
    `deferred_for_s_rounding_and_clearing` probes expose this). Fix before
    relying on the receipt's `deferred_s`.
13. **Two byte parsers with different contracts.** `_parse_byte_limit`
    (server budgets, host allowance) accepts `b/k/kb/kib/.../t`, strips `_`,
    and **raises `ValueError` on unparseable input**; `_parse_bytes` in
    `system_memory.py` accepts `K/M/G` only, does not strip `_`, and returns
    `None` for unparseable input so the floor falls back to the formula.
    `_host_memory_allowance_bytes("bogus")` raises; the in-progress Rust
    footprint port deliberately falls back instead (documented divergence to
    decide). The two parsers differ in detail: `system_memory._parse_bytes`
    checks, for each of `K`, `M`, `G` in that order, `KIB`/`KB`/`K` (etc.),
    has no `T` suffix, and does `int(float(text) * scale)`, returning `None`
    on `ValueError`; `_parse_byte_limit` strips `_`, accepts `B` and `T`,
    sorts suffixes longest-first, and raises.
14. **The host allowance is capped by an explicit memory limit.** On
    `memory_limit_source == "env"`, allowance is
    `min(allowance, max(4 GiB, limit//12))`. Planning RAM for this formula is
    `min(total_ram, --memory-budget/MTPLX_MEMORY_BUDGET)`.
15. **`MTPLX_MEMORY_BUDGET` shapes the context-window default.** The startup
    plan is built with planning RAM, then `context_window_fit` drives
    `_select_backend_context_window` (explicit request > machine fit > model
    max, floor 4,096). `--allow-swap` removes the fit clamp and admits past
    it. Rust's server currently defaults to `MTPLX_CONTEXT_LIMIT` or 32,768 and
    has no `--memory-budget` / `--allow-swap` server flags; this is a
    high-priority gap.
16. **Errors are classified before HTTP.** `is_resource_count_failure`
    requires an allocation-failure marker *and* both `"resource limit"` and
    `"exceeded"` in the lowercased message. It must be checked before the
    generic allocation shed. Resource-count failure releases idle
    conversations, not bank bytes alone.
17. **A per-chunk abort is checked during decode only by some lanes.**
    `abort_check` is called at every prefill span, in the block-drafter decode
    loop (`block_draft/serve_loop.py` lines ~8462, ~9000), and in postcommit
    checks. The AR/MTP non-block decode loops do not call it; the pressure
    loop's sustained event is observed there via prefill/postcommit/batch
    checks (or thermal pacing if any). Because production Qwen4 uses the
    block-drafter serve loop, the latter matters.
18. **The bank's pressure trim is not yet enough for admission.** The
    in-progress `BankCommand::Trim` covers `shrink_to_bytes`-style LRU +
    in-flight session protection + SSD queue cancellation. Python's admission
    also needs `protect_keys` (restore sources and kept same-conversation
    entries), whole-session release with `durable_only` / `write_out`, durable
    entry moves, queued-persistence cancellation with receipts, and the
    two-phase `shrink_for_admission` chain walk. The current index trim has
    no active-pin ordering or pinned-boundary priority either.

---

## 2. Constants, thresholds and environment variables

### 2.1 `system_memory.py` constants

| Name | Value | Meaning (source) |
|---|---|---|
| `GIB`, `MIB` | `1024**3`, `1024**2` | units (`system_memory.py:54-55`) |
| `_ABORT_FLOOR_FRACTION` | `0.025` | 2.5% of RAM term (`:72`) |
| `_ABORT_FLOOR_MIN_BYTES` | `1 GiB` | minimum abort floor (`:73`) |
| `_ABORT_FLOOR_WIRED_DIVISOR` | `16` | wired/16 term (`:74`) |
| `_SMALL_MAC_RAM_FLOOR_BYTES` | `16 GiB` | small-Mac flat segment (`:75`) |
| `_SMALL_MAC_RAM_CUTOFF_BYTES` | `48 GiB` | large-Mac cutoff (`:76`) |
| `_SMALL_MAC_ABORT_FLOOR_MIN_BYTES` | `512 MiB` | small-Mac base abort (`:77`) |
| `_SMALL_MAC_WIRED_DIVISOR` | `64` | small-Mac wired term (`:78`) |
| `_SHED_FLOOR_MULTIPLE` | `2` | shed = 2× abort (`:79`) |
| `_THRASH_COMPRESSOR_BYTES_PER_S` | `256 MiB` | fast compressor growth (`:92`) |
| `_THRASH_SWAP_BYTES_PER_S` | `64 MiB` | fast swap growth (`:93`) |
| `_THRASH_MIN_GROWTH_BYTES` | `256 MiB` | minimum growth for `_grew_fast` (`:94`) |
| `_KERNEL_FREE_TARGET_FALLBACK_PAGES` | `4000` | `vm_page_free_target` fallback (`:111`) |
| `_KERNEL_PAGE_SIZE_FALLBACK_BYTES` | `16 KiB` | page size fallback (`:112`) |
| `_RUNAWAY_COMPRESSOR_RAM_DIVISOR` | `8` | runaway = total/8 (`:125`) |
| `_RUNAWAY_COMPRESSOR_MIN_BYTES` | `4 GiB` | runaway minimum (`:126`) |
| `_RUNAWAY_EPISODE_QUIET_S` | `300.0` | episode quiet break (`:138`) |
| `_FULL_COMPRESSOR_RAM_DIVISOR` | `4` | full = total/4 (`:150`) |
| `_FULL_COMPRESSOR_MIN_BYTES` | `8 GiB` | full minimum (`:151`) |
| `_STARVED_SWAP_MIN_GROWTH_BYTES` | `64 MiB` | swap growth when free < kernel target (`:157`) |
| `_THRASH_WINDOW_S` | `10.0` | reading window (`:163`) |
| `_INACTIVE_CREDIT_MIN_RAM_BYTES` | `96 GiB` | credit only at/above (`:176`) |
| `_INACTIVE_CREDIT_DIVISOR` | `4` | 25% of disjoint inactive (`:177`) |
| `_INACTIVE_CREDIT_MAX_BYTES` | `4 GiB` | credit cap (`:178`) |
| `_INACTIVE_CREDIT_MAX_SWAP_BYTES` | `8 GiB` | credit zero at/above (`:179`) |
| `_INACTIVE_CREDIT_ENV` | `MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT` | (`:180`) |

### 2.2 Guard-loop and admission constants in `server/openai.py`

| Name | Value | Source |
|---|---|---|
| `_PREFILL_SYSTEM_CHECK_INTERVAL_S` | `0.2` s | `:26147-26148` |
| `_PREFILL_GROWTH_OVER_PRICE_BYTES` | `2 GiB` | `:26150-26155` |
| `_RELEASE_SETTLE_MAX_S` | `0.25` s | `:26172` |
| `_RELEASE_SETTLE_POLL_S` | `0.01` s | `:26173` |
| `_RELEASE_SETTLE_SLACK_BYTES` | `128 MiB` | `:26174` |
| `_PRESSURE_ABORT_TICKS` | `3` | `:30682` |
| `_SYSTEM_SHORT_INTERVAL_S` | `2.0` s | `:30684` |
| `_MemoryPressureGuard` defaults | `min_retrim_s=120.0`, `warning_defer_max_s=60.0`, `min_edge_spacing_s=30.0` | `:30742-30748` |
| guard loop default interval | `10.0` s | `:30830` |
| `_HOST_MEMORY_ALLOWANCE_CAP_BYTES` | `8 GiB` | `:27342` |
| `_HOST_MEMORY_ALLOWANCE_MIN_BYTES` | `4 GiB` | `:27343` |
| `_HOST_MEMORY_ALLOWANCE_RAM_DIVISOR` | `16` | `:27344` |
| `_ALLOWANCE_LIMIT_DIVISOR` | `12` | `:2318` |
| `_PREFILL_ADMISSION_PRESSURE_FRACTION` | `0.97` | `:27471-27473` |
| `_ADMISSION_FLAT_TRANSIENT_ROWS` | `2048` | `:27500` |
| `_ADMISSION_PLANNER_TRANSIENT_ROWS` | `2048` | `:27503` |
| `_ADMISSION_LIVE_LAYERS` | `4` | `:27759` |
| `_ADMISSION_FIXED_FLOOR_BYTES` | `1 GiB` | `:27763` |
| `_DENSE_PREFILL_SHORT_FIXED_BYTES` / `_DENSE_PREFILL_SHORT_MLP_ROWS` | `256 MiB` / `36` | `:27786-27787` |
| `_DENSE_PREFILL_FIXED_BYTES` / `_DENSE_PREFILL_MLP_ROWS` | `768 MiB` / `10` | `:27788-27789` |
| `_ADMISSION_NARROW_PREFILL_WIDTHS` | `(1024, 512)` | `:27801` |
| `_DENSE_PREFILL_FLAT_WIDTH` | `1024` | `:27802` |
| `_NARROW_CHUNK_MIN_SAVING_BYTES` | `128 MiB` | `:27805` |
| `_ANSWER_ROOM_FLOOR_TOKENS` | `1024` | `:28096` |
| `_PREFILL_SKIP_CACHE_CLEAR_MIN_RAM_BYTES` | `192 GiB` | `prefill_safety.py:150` |
| `_PREFILL_SKIP_CACHE_CLEAR_MIN_HEADROOM_BYTES` | `32 GiB` | `prefill_safety.py:153` |
| `_PREFILL_SKIP_CACHE_CLEAR_MAX_CACHE_BYTES` | `64 GiB` | `prefill_safety.py:156` |
| `_WIDE_CHUNK_ADMISSION_REFUSED_REASON` | static text | `prefill_safety.py:104-109` |

### 2.3 Environment variables

| Variable | Default / parser | Effect | Source |
|---|---|---|---|
| `MTPLX_SYSTEM_MEMORY_GUARD` | default on; off words `0/off/false/no` | `read_system_memory` returns `None` when off | `system_memory.py:242-244,459` |
| `MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES` | unset; `system_memory._parse_bytes` | replaces supply with `max(0,min(rehearsal,total))`, recomputes `level_percent`, caps `free`, drops optional breakdown | `system_memory.py:450-484` |
| `MTPLX_SYSTEM_MEMORY_ABORT_FLOOR_BYTES` | unset; `_parse_bytes`; only >0 overrides | overrides abort floor | `system_memory.py:487-526` |
| `MTPLX_SYSTEM_MEMORY_SHED_FLOOR_BYTES` | unset; `_parse_bytes`; only >0 overrides | overrides shed floor (still returned as `max(shed,abort)`) | `system_memory.py:516-526` |
| `MTPLX_SYSTEM_MEMORY_INACTIVE_CREDIT` | default on; off words | disables inactive credit | `system_memory.py:180,868-870` |
| `MTPLX_MEMORY_PRESSURE_GUARD` | default on; off words | starts/does not start the background loop **at server startup only** | `openai.py:25554-25560,53967-53968` |
| `MTPLX_PREFILL_ADMISSION_SHED` | default on | disables the whole admission when off | `openai.py:27453-27456,29140` |
| `MTPLX_PREFILL_ADMISSION_LIVE_PREFIX` | default on | disables live-session prefix credit | `openai.py:27459-27462,29652` |
| `MTPLX_PREFILL_ADMISSION_CHAIN_SHED` | default on | disables admission chain walk step 5 | `openai.py:27465-27468,30250` |
| `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` | unset; `_parse_byte_limit`; `>=0` wins; **raises ValueError on unparseable** | overrides host allowance | `openai.py:27393-27397` |
| `MTPLX_MEMORY_BUDGET` / `--memory-budget` | unset; `_parse_byte_limit` | planning RAM = min(RAM, budget); shapes plan, context fit, bank budget, host allowance | `openai.py:2305-2312,5533-5540,27347-27364`; `memory_plan.py:1587-1614,1677` |
| `MTPLX_MEMORY_LIMIT_BYTES` / `--memory-limit` | unset or `max`/`all`; `_parse_metal_memory_size_bytes` | engine allocation budget; `"max"` resolves to `memory_plan.max_engine_bytes` and writes back to env; `source="env"` clamps host allowance | `openai.py:2324-2381,4698-4734,27411-27424` |
| `MTPLX_WIRED_LIMIT_BYTES` | unset | wired cap; default 60% capped 160 GiB | `openai.py:4675-4676,4699` |
| `MTPLX_ALLOW_SWAP` / `--allow-swap` | default off | skips admission refusal and plan-fit clamps | `openai.py:5014-5024,6006-6007` |
| `MTPLX_RELEASE_WRITE_OUT_BEFORE_RELEASE` | unset; truthy/falsy | forces/denies synchronous spill before release | `openai.py:26286-26288`; `session_bank.py` `_release_write_out_max_s` |
| `MTPLX_PREFILL_SKIP_CACHE_CLEAR` | `auto` or `1`/`0` | skip per-chunk pool clear on ≥192 GiB with headroom | `prefill_safety.py:147-206` |
| `MTPLX_PREFILL_GUARD_TRACE` | `1` | emits per-check trace JSON | `openai.py:26798-26820` |
| `MTPLX_QWEN4_PREFILL_WIDTH_STEPS` | default on | enables per-chunk width re-selection | `prefill_safety.py:119-124` |
| `MTPLX_QWEN4_PREFILL_WIDE_CHUNK` | unset/0 | wide rung stamp (4096 etc.) | `generation.py:1396-1449` |
| `MTPLX_SESSION_STORE_ON_PREFILL` / `_MIN_SUFFIX` | default on / `1024` | whether admission charges prompt publish for a store-on-prefill snapshot | `generation.py:9565-9578` |
| `MTPLX_DYNAMIC_PAGED_KV_MAX_INITIAL_NEW_TOKENS` | `16384` | caps `output_tokens` priced by admission | `openai.py:37651-37666` |
| `MTPLX_PREFILL_ADMISSION_*` | see above | admission gates | `openai.py:27453-27468` |
| `MTPLX_SSD_WRITER_BACKLOG_BYTES` | mentioned in allowance comment | staged writer memory rationale | `openai.py:27331` |

`_MemoryPressureGuard` and admission env gates read via
`_memory_pressure_guard_enabled`, `_prefill_admission_shed_enabled`,
`_prefill_admission_live_prefix_enabled`, `_prefill_admission_chain_shed_enabled`;
vectors for those are in `system_memory.env_gates`.

---

## 3. The kernel probe and system-memory model (`system_memory.py`, `os_memory.py`)

### 3.1 Reading

`_read_kernel()` (`system_memory.py:397-421`) reads:

* `hw.memsize` (sysctl, 8-byte) → `total_bytes`; unreadable → `None`.
* `host_statistics64(HOST_VM_INFO64)` (`_read_vm_statistics`, `:351-369`)
  and `host_page_size` (cached `mach_host_self`, `:254-267`).
* `_supply_from_statistics(info, page)` (`:383-394`):
  `free = (free_count + purgeable_count) * page`;
  `file_backed = max(0, external_page_count - speculative_count) * page`.
  Speculative pages are in both `free_count` and `external_page_count`, so
  they are counted once; `free_bytes` includes purgeable; `available_bytes =
  min(total, free + file_backed)`.
* `kern.memorystatus_level` (4-byte sysctl) → `level_percent` if `0..=100`,
  else `-1`; reported only.
* `wired_bytes = wire_count * page`, `compressor_bytes =
  compressor_page_count * page`; `swap_used_bytes` from `vm.swapusage`
  (`_read_swap_used_bytes`, `:372-380`); `monotonic_s = time.monotonic()`;
  `inactive_bytes`, `purgeable_bytes`, `speculative_bytes`, `internal_bytes`.
* `starved_free_bytes()` (`:279-297`): `vm.vm_page_free_target *
  hw.pagesize`, read once, fallback `4000 * 16 KiB = 65,536,000`.
* Every failure degrades to `None`, never a refusal (`:450-484`). The
  rehearsal env replaces only supply (and caps free), drops the optional
  breakdown fields, and recomputes level; see vectors
  `read_system_memory_rehearsal`.

`os_memory.phys_footprint_bytes(pid=None)` (`os_memory.py:119-139`) reads
`RUSAGE_INFO_V4`'s `ri_phys_footprint` via `proc_pid_rusage`; returns `None`
on any failure. `_RUsageInfoV4` is checked to be exactly 296 bytes before use
(`:34-50,95-116`). Callers combine it as a floor, never a replacement:
`_footprint_floor` raises allocator bytes by the overhang past the host
allowance.

### 3.2 Floors and detectors (exact formulas)

* `system_memory_floors(total, wired=0)` (`:487-526`) returns `(shed, abort)`:
  * `wired = max(0, wired or 0)`.
  * `abort` env override if `_parse_bytes` parses and `> 0`; else:
    * `large_abort = max(1 GiB, int(total * 0.025), wired // 16)`;
    * `total >= 48 GiB` → `abort = large_abort`;
    * `total <= 16 GiB` → `abort = 512 MiB + wired // 64`;
    * otherwise quadratic ease:
      `abort = small_abort + (large_abort - small_abort) * offset² // (32 GiB)²`,
      where `small_abort = 512 MiB + wired//64`, `offset = total - 16 GiB`.
  * `shed` env override if >0; else `max(abort * 2, wired // 8)`.
  * returns `(max(shed, abort), abort)`.
  * Note `int(total * 0.025)` is a float multiply then truncate, not integer
    division; Rust's in-progress `abort_fraction` mirrors this.
* `crash_guard_floors(total, wired=0)` (`:529-549`): calls
  `system_memory_floors`; `guard_abort = max(abort, 1 GiB, int(total*0.025),
  wired//16)`; `guard_shed = max(shed, guard_abort*2)`. Used only by
  `thrashing_base` and `compressor_full`.
* `reading_floors(reading)` = `system_memory_floors(reading.total_bytes,
  reading.wired_bytes)` (`:552-555`).
* `admission_floors(reading, growth)` = `system_memory_floors(total,
  max(0, wired or 0) + max(0, growth))` (`:558-577`). The request's own
  growth is charged as wired, so the floor grows while the prefill wires it.
* `thrashing_base(reading, previous)` (`:587-647`):
  * `None` if reading/previous None, `free_bytes` None;
  * compute `(guard_shed, guard_abort) = crash_guard_floors(...)`;
  * `None` if `free >= guard_abort`;
  * `starved = free < starved_free_bytes()`;
  * `compression_counts = available < guard_shed or starved`;
  * iterate `previous` (single reading or sequence), skipping `None` and
    identity-equal reading:
    * elapsed = `reading.monotonic_s - base.monotonic_s`;
    * if `compression_counts` and `_grew_fast(compressor, ...)` at
      `256 MiB/s`/`256 MiB` minimum → return base;
    * if `_grew_fast(swap, ...)` at `64 MiB/s`/`256 MiB` minimum → return base;
    * if `starved and elapsed > 0` and swap growth `>= 64 MiB` (any rate) →
      return base.
  * `_grew_fast` (`:580-584`): false if either None or elapsed<=0; growth =
    now-then; true iff growth `>= 256 MiB` and `growth/elapsed >= rate`.
  * `memory_thrashing` is `thrashing_base(...) is not None` (`:787-793`).
* `compressor_runaway_bytes(total) = max(4 GiB, total//8)` (`:650-656`).
* `compressor_runaway(reading, baseline)` (`:659-671`): false if missing
  reading/baseline/compressor or same object; else growth `>=
  compressor_runaway_bytes(reading.total_bytes)`.
* `CompressorEpisode` (`:674-723`): `note` tracks the lowest compressor
  reading of the current run; starts a new run when base is None, last_s is
  None, `now - last_s > quiet_s` (strict), or compressor decreased; `last_s`
  only moves forward; missing counters return the existing base; `restart`
  sets base at a reading with compressor present, keeping last_s forward.
* `compressor_full_bytes(total) = max(8 GiB, total//4)` (`:726-733`).
* `compressor_full(reading, previous=None)` (`:736-784`):
  false if reading/free/compressor missing; compute crash floors; false if
  `free >= guard_abort` or compressor `< compressor_full_bytes(total)`;
  true if `free < starved_free_bytes()`; else (if previous):
  for each base with `reading.monotonic_s > base.monotonic_s`, true if
  compressor growth `>= 256 MiB` or swap growth `>= 64 MiB` (any rates).
* `system_pressure_level(reading, previous=None)` (`:822-837`):
  `None → 1`; `memory_thrashing or compressor_full → 4`;
  `available < abort_floor → 4`; `available < shed_floor → 2`; else 1,
  where floors are `reading_floors` (eased) and detectors use crash floors.
* `reclaimable_inactive_credit_bytes(reading)` (`:840-904`): 0 unless all:
  env enabled; `total >= 96 GiB`; inactive/free/compressor present;
  `inactive > 0`; `free >= starved_free_bytes()`; swap (if present)
  `< 8 GiB`; `compressor < compressor_full_bytes(total)//2`;
  `inactive_anon_min = max(0, inactive - file_backed - purgeable) > 0`;
  then `min(inactive_anon_min//4, 4 GiB, (safe_ceiling - compressor)//2)`.
* `effective_admission_available_bytes(reading)` (`:907-917`):
  `None → 0`; `min(total, max(0, available) + credit)`.
* `admission_shortfall_bytes(reading, growth_bytes, floor)` (`:920-950`):
  `floor` must be `"shed"`/`"abort"` (else `ValueError`); `None → 0`;
  growth clamped ≥0; `line = shed_floor or abort_floor` from
  `admission_floors(reading, growth)`; result
  `max(0, growth + line - effective_admission_available_bytes(reading))`.
  `to_dict` (`:211-239`) always emits `available_bytes`, `free_bytes`,
  `file_backed_bytes`, `wired_bytes`, `compressor_bytes`, `swap_used_bytes`,
  `total_bytes`, `memorystatus_level`; adds optional breakdown only when not
  `None`; adds `reclaimable_inactive_credit_bytes` only when >0.

### 3.3 Mapping ledger — system memory stack

| Python symbol | Python lines | Intended Rust location | Status |
|---|---|---|---|
| `GIB`, `MIB`, floor/thrash/credit constants | `system_memory.py:54-180` | `mtplx-thermal/src/system_memory.rs` constants | **in progress** — present in uncommitted `system_memory.rs` |
| `SystemMemory` fields + `to_dict` | `:183-239` | `mtplx-thermal::system_memory::SystemMemory::to_json` | **in progress** — struct + `to_json` present; vectors cover shape |
| `system_memory_guard_enabled` | `:242-244` | `system_memory::system_memory_guard_enabled` | **in progress** — present |
| kernel read (`_read_kernel`, `_supply_from_statistics`, `_read_swap_used_bytes`, `starved_free_bytes`, `_parse_bytes`, `read_system_memory`) | `:270-484` | `system_memory::{read_system_memory, pressure_level, starved_free_bytes, parse_bytes, platform}` | **in progress** — probe present; rehearsal and env parser present; `pressure_level` present |
| `system_memory_floors` | `:487-526` | `system_memory::system_memory_floors` | **in progress** — present; 101 vectors |
| `crash_guard_floors` | `:529-549` | `system_memory::crash_guard_floors` | **in progress** — present |
| `reading_floors` | `:552-555` | `system_memory::reading_floors` | **in progress** — present |
| `admission_floors` | `:558-577` | `system_memory::admission_floors` | **in progress** — present |
| `_grew_fast`, `thrashing_base`, `memory_thrashing` | `:580-647,787-793` | `system_memory::{grew_fast, thrashing_base, memory_thrashing}` | **in progress** — present; identity check via `ptr::eq` |
| `compressor_runaway_bytes`, `compressor_runaway`, `CompressorEpisode` | `:650-723` | `system_memory::{compressor_runaway_bytes, compressor_runaway, CompressorEpisode}` | **in progress** — present |
| `compressor_full_bytes`, `compressor_full` | `:726-784` | `system_memory::{compressor_full_bytes, compressor_full}` | **in progress** — present |
| `ReadingWindow` | `:796-819` | `system_memory::ReadingWindow` | **in progress** — present |
| `system_pressure_level` | `:822-837` | `system_memory::system_pressure_level` | **in progress** — present |
| `reclaimable_inactive_credit_bytes`, `effective_admission_available_bytes`, `admission_shortfall_bytes` | `:840-950` | `system_memory::{reclaimable_inactive_credit_bytes, effective_admission_available_bytes, admission_shortfall_bytes}` | **in progress** — present; `Floor` enum replaces string; 48 vectors |
| `phys_footprint_bytes` + `RUSAGE_INFO_V4` probe | `os_memory.py:1-139` | `mtplx-thermal/src/os_memory.rs` | **in progress** — present; size check + `None` degradation; no tests observed yet |
| `_memory_pressure_level` (macOS sysctl) | `openai.py:25532-25551` | `mtplx_thermal::system_memory::pressure_level` | **in progress** — present; not yet wired into a loop |
| `_host_memory_allowance_bytes`, `_footprint_floor`, `_memory_attribution`, `_parse_byte_limit` | `openai.py:2251-2282,27347-27450,23271-23320` | `mtplx-server/src/memory_footprint.rs` | **in progress** — present (uncommitted); `memory_attribution` not yet wired into `/v1/mtplx/snapshot` `mem`; invalid allowance env falls back rather than raising |
| `_planning_ram_bytes` | `openai.py:27347-27364` | `memory_footprint` caller / `memory_guard` | **missing** — no `--memory-budget` server flag; caller must pass `min(RAM, budget)` |
| `_allocator_pressure_level` | `openai.py:30611-30656` | `mtplx-server/src/memory_guard.rs` | **missing** — vectors generated; function not yet in Rust |
| `_engine_busy_signal` | `openai.py:30659-30672` | `memory_guard.rs` / server state | **missing** |
| `_in_flight_session_ids` | `openai.py:28741-28755` | `memory_guard.rs` / server dashboard | **missing** — needed for trim protection and `touch_sessions` |
| `_pressure_abort_requested`, `_note_critical_pressure_tick` | `openai.py:30687-30728` | `memory_guard.rs` (`PressureState` / abort tracker) | **missing** — vectors generated; `PressureState` has events/health only |

---

## 4. The guard loop and decision core (`openai.py:30611-31130`)

### 4.1 `_MemoryPressureGuard` — exact pure decision core (`:30731-30792`)

State: `prev_level=1`, `last_action_ts=None`, `action_owed=False`,
`defer_since=None`, plus three constructor limits (defaults 120/60/30 s).
`decide(level, now, busy)`:

1. If `level >= 2`:
   * `spacing = 0.0 if level >= 4 else min_edge_spacing_s`;
   * `rising = level > prev_level and (last_action_ts is None or now -
     last_action_ts >= spacing)`;
   * `rearmed = last_action_ts is None or now - last_action_ts >=
     min_retrim_s`;
   * if `rising or rearmed`: `action_owed = True`.
   Else (`level < 2`): `action_owed = False`, `defer_since = None`.
2. If not `action_owed`: return False (`prev_level` still updated in finally).
3. If `level < 4 and busy`:
   * if `defer_since is None`: `defer_since = now`;
   * if `now - defer_since < warning_defer_max_s`: return False.
4. Clear `action_owed` and `defer_since`; set `last_action_ts = now`;
   return True.
5. `finally`: `prev_level = level` on every return, including the early
   False. This is what consumes a suppressed rising edge.

`deferred_for_s(now)` = `round(max(0.0, now - defer_since), 1)`, or 0.0 when
`defer_since` is None. The loop reads `deferred_s` **before** `decide` and puts
it in the receipt, so an action tick reports the pre-action deferral
(e.g. 60.0) while the guard state afterwards is cleared. Vectors record both
`deferred_for_s_before` and `state_after`.

The 19 sequences cover: idle rising edge, suppressed edge consumption,
CRITICAL-after-WARNING spacing 0, CRITICAL interrupting a busy WARNING
deferral, busy deferral until 60 s, idle ending a deferral, CRITICAL never
deferring and re-arming, synthetic level 3, 1↔2 flapping, re-arm at 120 s,
drop-to-1 disarm (custom params and before any action), sub-second deferral,
zero parameters, level 0, custom short windows (including the 8.7/8.8 float
edge), clock going backwards, and `deferred_for_s` rounding probes.

**Rust status:** `mtplx-server/src/memory_guard.rs` (uncommitted) has the core
and `PressureState`/health/events. Two notes:

* `round_tenth` (`memory_guard.rs:168-181`) does not match Python's
  `round(x,1)` at 0.05 and 0.35; see finding 12 and the probes. Replace with a
  correct round-to-one-decimal matching Python (or format via Python-like
  shortest-decimal rounding) before locking receipts.
* Its `decide` is otherwise equivalent to Python; the in-progress tests cover
  rising/rearm/defer/CRITICAL/flap but not the suppressed-edge-consumed
  sequence or the float re-arm edge. The JSON vectors are the exhaustive
  gate.

### 4.2 Loop algorithm, in order (`_memory_pressure_loop`, `:30829-31130`)

The task is started only once at lifespan startup:
`if _memory_pressure_guard_enabled(): create_task(_memory_pressure_loop(state))`
(`:53967-53968`). `interval_s` defaults to 10 s (`:30830`).

Per tick:

1. **macOS level**: `level = await asyncio.to_thread(_memory_pressure_level)`
   (`:30879`); `level_source = "macos"`. Sysctl
   `kern.memorystatus_vm_pressure_level`; 0 on failure (`:25532-25551`).
2. **Allocator level**: `allocator_level, allocator_fraction =
   _allocator_pressure_level(state)` (`:30881`; formula below).
   * if `allocator_level >= 2 and allocator_level >= level`: allocator wins
     (ties at WARNING+ blame allocator), `level = allocator_level`,
     `source = "allocator"`;
   * elif `level >= 2 and allocator_fraction <= 0.0`: source `"unknown"`
     (macOS pressure with no allocator attestation).
3. **Whole-Mac reading**: `system_memory = _read_system_memory()`;
   `earlier = system_window.readings()`;
   `system_level = _system_pressure_level(system_memory, earlier)`;
   `system_thrashing = _system_memory_thrashing(...)`;
   `system_compressor_full = _system_compressor_full(...)`;
   `system_window.add(system_memory)` (`:30901-30912`). The window keeps the
   last ten seconds plus the newest reading before them, so a 10 s tick has
   one earlier reading.
4. **Abort level softening** (`:30925-30942`):
   `abort_level = level; system_abort_level = system_level`. If
   `system_level >= 4` and reading present and not thrashing and not
   compressor_full: read allocator pool (`_mlx_memory_stats_live`, pool 0 on
   failure); compute `_system_reading_floors(system_memory)`;
   if `available + pool >= abort_floor`: `system_abort_level = 2`.
   Then `abort_level = max(abort_level, system_abort_level)`.
5. **System raises the reported level**: only if `system_level > level`:
   `level = system_level`, `source = "system_available"` (`:30943-30945`).
   (This also turns a macOS 0 into 1/system_available; see finding 5.)
6. **Publish readings**: `dashboard.last_system_available_bytes` (int or
   None), `last_memory_pressure_level` (int), `last_memory_pressure_source`
   (str), `last_allocator_fraction` (float) (`:30946-30953`).
7. **Dynamic ceiling** (`:30960-31001`): if `state.sessions.bank` exists and
   has `dynamic_ceiling_fn`:
   * `touch_sessions(in_flight.session_ids())` (re-stamps active pins;
     otherwise a >600 s turn loses `protect_active`);
   * `ceiling = bank.effective_max_bytes()`;
   * if `bank.total_nbytes > ceiling + 256 MiB`:
     `bank.shrink_to_bytes(ceiling, reason="dynamic_ceiling",
     protect_active=True)`; if evicted >0 record event
     `{"action":"dynamic_ceiling","ceiling_bytes":int,"bank_entries_evicted":int,"bank_bytes_after":int}`;
   * `_note_guard_health(where="dynamic_ceiling", error=None)` on success or
     `error=exc` on failure. All exceptions swallowed after recording.
   * `effective_max_bytes` = `max(1, min(max_bytes, dynamic_ceiling_fn()))`
     (`session_bank.py:2387-2405`); dynamic ceiling function:
     `active = mx.get_active_memory(); working = active - model_weights_bytes
     - bank.total_nbytes; reserve = transient_reserve_bytes(get_peak_memory,
     active, play_bytes=usable - weights);
     bank_dynamic_ceiling(plan, max(0, working), transient_bytes=reserve)`
     (`engine_session.py:2237-2265`; `memory_plan.py:2009-2042` gives
     `max(bank_floor, min(bank_idle_max_bytes, usable - weights -
     block_drafter - reserve - working_set))`; `transient_reserve_bytes`
     `:2002-2006` caps at `min(TRANSIENT_RESERVE_CAP_BYTES,
     max(3 GiB, play//2))` and floors at 3 GiB).
8. **Busy signals** (`:31002-31011`):
   * `busy = await _engine_busy_signal(state)` only when `2 <= level < 4`;
   * `critical_busy = await _engine_busy_signal(state)` when `abort_level >=
     4`; always False otherwise.
   `_engine_busy_signal` (`:30659-30672`): true if
   `dashboard.in_flight.count() > 0` or `state.foreground_count() > 0`; its
   exceptions are swallowed.
9. **Abort tracker**: `abort_streak = _note_critical_pressure_tick(state,
   abort_level, critical_busy, abort_streak)` (`:31012-31014`).
   `_note_critical_pressure_tick` (`:30693-30728`):
   * if `level >= 4 and busy`: increment streak; if `streak >= 3` and event
     not already set: create/set `state.pressure_abort_event` and record
     `{"action":"pressure_abort_armed","level":int,"streak":int}`; return
     streak.
   * else: if event is set, clear it and record
     `{"action":"pressure_abort_cleared","level":int}`; return 0.
   An armed event stays set while critical+busy continues; the streak keeps
   incrementing. Vectors in `critical_pressure_tracker` pin 1/2/3 ticks,
   reset by idle/sub-critical, pre-armed clear, and level >4.
10. **Guard decision**: `deferred_s = guard.deferred_for_s(time.monotonic())`
    then `if guard.decide(level, time.monotonic(), busy):` (`:31015-31016`).
    Note two separate monotonic reads per tick; `now` in decide can be a few
    microseconds after the `deferred_s` read.
11. **Trim action** (`:31017-31114`):
    * `bank = state.sessions.bank`; `evicted = 0`;
    * if bank exists: target = `0` if `level >= 4` else
      `min(bank.total_nbytes, bank.max_bytes)//2`;
      `bank.shrink_to_bytes(target, reason=("memory_pressure_critical" if
      >=4 else "memory_pressure_warning"), protect_session_ids=
      _in_flight_session_ids(state))`.
      Exceptions are caught: `trim_error=exc`, `evicted =
      exc.receipt` if int else 0; `_note_guard_health(where="pressure_trim",
      error=trim_error)`.
    * If `level >= 4`: retrieval (if enabled) `await
      retrieval.unload_idle(0)` — threshold 0 means every unpinned model;
      in-flight pins are never taken. Logs released models; exceptions only
      warned.
    * If `evicted or level >= 4`: `mx.clear_cache()` (errors swallowed).
    * Receipt fields (exact): `action="pressure_trim"`, `level` int,
      `level_source` str, `allocator_fraction` rounded to 3 decimals,
      `system_available_bytes` int|null, `system_thrashing` bool,
      `system_compressor_full` bool, `system_memory` reading.to_dict()|null,
      `phys_footprint_bytes` int|null, `bank_entries_evicted` int,
      `bank_bytes_after` int, `deferred_s` float; plus `trim_error` str and
      `guard_degraded=true` when the trim raised.
    * `_record_guard_event(state, action_receipt)` and console line
      `[mtplx] memory pressure guard ...` (`:31110-31114`).
12. **Exceptions**: any non-`CancelledError` exception in the tick is caught
    at `:31117-31118` and sets `system_level = 1`; no event/log is recorded.
    The next sleep uses the full interval.
13. **Cadence**: `await asyncio.sleep(min(interval_s,
    _SYSTEM_SHORT_INTERVAL_S) if system_level >= 2 else interval_s)`
    (`:31119-31128`), i.e. 2 s if the whole-Mac system level was WARNING or
    CRITICAL, else 10 s. `system_level` is set to 1 by an exception.

`_in_flight_session_ids` (`:28741-28755`) unions
`state.dashboard.in_flight.session_ids()` and
`state.sessions.in_flight_session_ids()`; all exceptions swallowed. It is used
for pressure trim protection, allocation-failure shed, per-chunk shed, and
admission steps.

`_allocator_pressure_level(state)` (`:30611-30656`): requires a positive
`metal_memory_caps.memory_limit_bytes`; reads `_mlx_memory_stats_live`; if
`active == 0` (or None) returns `(1, 0.0)`; computes `live, _ =
_footprint_floor(state, limit, allocator_bytes=active+cache)`;
`fraction = live / limit`; `>= 1.02 → 4`, `>= 0.97 → 2`, else `1`. Both
thresholds inclusive (vectors `allocator_pressure_level` pin 0.97, 1.01, 1.02,
footprint charging at a 100 GiB limit).

`_footprint_floor` (`:27428-27450`): `footprint = phys_footprint_bytes()`;
`fields = {"phys_footprint_bytes": footprint}`; if not footprint return
`(allocator_bytes, fields)`; else `overhang = max(0, footprint -
allocator_bytes)`, `allowance = _host_memory_allowance_bytes(state)`,
`charged = max(0, overhang - allowance)`, fields gain
`host_overhang_bytes`, `host_allowance_bytes`, `host_overhang_charged_bytes`;
return `(allocator_bytes + charged, fields)`. Because it runs on every tick,
a process footprint beyond its allowance can raise allocator pressure even
when MLX's active+cache is below 0.97.

`_host_memory_allowance_bytes` (`:27367-27425`): env
`MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` parsed by `_parse_byte_limit`; if parsed
and >=0, return it (this call raises ValueError for unparseable text; no
try/except here). Else `allowance = 8 GiB` if planning RAM unknown/0, else
`clamp(planning_ram // 16, 4 GiB, 8 GiB)`. If
`metal_memory_caps.memory_limit_source == "env"` and limit > 0:
`allowance = min(allowance, max(4 GiB, limit // 12))`. `_planning_ram_bytes`
uses `metal_memory_caps.total_ram_bytes` if positive (else
`memory_plan.detect_total_ram_bytes()`), then `min(ram, memory_budget_bytes)`
when a budget is set.

**Why the source labels matter:** the dashboard/app banner uses
`memory_pressure_source` to say whether the engine (`allocator`), the desktop
(`macos`), the whole-Mac supply (`system_available`), or an unattested macOS
signal (`unknown`) is responsible; `/health` itself carries the guard's
`memory_guard` health plus `memory_plan` and `metal_memory_caps`, while the
snapshot carries the live pressure readings and event ring.

### 4.3 Mapping ledger — guard loop

| Python symbol | Python lines | Intended Rust location | Status |
|---|---|---|---|
| `_memory_pressure_guard_enabled` | `openai.py:25554-25560` | `memory_guard::memory_pressure_guard_enabled` | **in progress** — present |
| `_memory_pressure_level` | `:25532-25551` | `mtplx_thermal::system_memory::pressure_level` | **in progress** — present; loop wiring missing |
| `_MemoryPressureGuard` (class, `decide`, `deferred_for_s`) | `:30731-30792` | `memory_guard::MemoryPressureGuard` | **in progress** — present, vectors generated; fix `round_tenth` |
| `_note_critical_pressure_tick`, `_pressure_abort_requested` | `:30687-30728` | `memory_guard` abort tracker / `PressureState` | **missing** — vectors generated |
| `_allocator_pressure_level` | `:30611-30656` | `memory_guard::allocator_pressure_level` | **missing** — vectors generated |
| `_engine_busy_signal` | `:30659-30672` | `memory_guard` + server in-flight count | **missing** |
| `_in_flight_session_ids` | `:28741-28755` | `memory_guard` / session registry | **missing** — needed by trim, abstain, admission |
| `_host_memory_allowance_bytes` | `:27367-27425` | `memory_footprint::host_memory_allowance_bytes` | **in progress** — present; invalid env behavior differs; `_planning_ram_bytes` missing |
| `_footprint_floor` | `:27428-27450` | `memory_footprint::footprint_floor` | **in progress** — present; not yet called by guard loop |
| `_memory_attribution` | `:23271-23320` | `memory_footprint::memory_attribution` | **in progress** — present; snapshot `mem` not yet enriched with weights/bank/generation/footprint |
| `_record_guard_event` | `:25624-25634` | `memory_guard::PressureState::record_event` | **in progress** — present; ring 16, snapshot 8 |
| `_note_guard_health`, `_memory_guard_health` | `:25658-25703` | `memory_guard::PressureState::{note_ok,note_error,health}` | **in progress** — present; field shape pinned by tests |
| `_memory_pressure_loop` | `:30829-31130` | `memory_guard::run` / server background task | **missing** — no tick loop, trim, dynamic ceiling, retrieval unload, busy/abort tracker, cadence |
| `_retrieval_idle_loop` | `:30795-30827` | `mtplx-server/src/retrieval.rs` idle watcher (retrieval is placeholder in Rust) | **missing / out of scope for Qwen4** — Rust snapshot hardcodes retrieval disabled |
| dynamic ceiling (`bank_dynamic_ceiling`, `transient_reserve_bytes`, `_dynamic_ceiling`) | `memory_plan.py:2002-2042`; `engine_session.py:2237-2265` | `mtplx-engine::memory_plan` + engine/bank | **missing** — plan has `bank_steady_bytes` only; no dynamic ceiling; bank trim exists |
| `_return_mlx_pool_when_owner_idle` | `:38049-38078` | engine owner-idle hook | **missing** (relevant only if cache/keepalive policy is ported) |

---

## 5. Prefill admission (`_prefill_admission_shed` / `_run_prefill_admission`)

Entry: every generation path calls `_prefill_admission_shed` before prefill:
main `_run_generation` (`openai.py:47560-47582`), native cohort
`_native_cohort_prefill` (`:44866-44922`), prompt scoring
`score_prompt_with_memory_policy` (`prefill_safety.py:486-501`). It is forked
on the model owner thread, holds the generation lock (`:47504-47507` or
caller), and always prices before prefill.

### 5.1 Gate and fail-open (`:29050-29182`)

* If `_prefill_admission_shed_enabled()` is off: return `None` (no receipt,
  no guard health change) (`:29140-29141`).
* Calls `_run_prefill_admission(...)`; on success
  `_note_guard_health(where="prefill_admission", error=None)` and return the
  receipt (or None).
* Any exception: `_note_guard_health(where="prefill_admission", error=exc)`,
  record event `{"action":"prefill_admission_shed_error","error":repr,
  "admitted_unchecked":true,"guard_degraded":true}`, print console line, and
  return that receipt (the request proceeds; per-chunk guard and runtime
  backstops remain). `_run_prefill_admission` itself catches many
  step/allocator errors and reports them in the receipt/guard health before
  reaching this outer catch.

### 5.2 Measurement (`measure`, `:29290-29327`)

* `limit = state.metal_memory_caps["memory_limit_bytes"]`; if absent/≤0,
  return `None` (admission off).
* `allow_swap = state.allow_swap`.
* `stats = _mlx_memory_stats_live()`; if allocator reading failed, raise
  `_AllocatorReadingError` (outer fail-open) — the admission needs allocator
  active/cache to price engine line.
* `active`, `cache`; `live, fields = _footprint_floor(state, limit,
  allocator_bytes=active+cache)`.
* `reserved = _stream_reserved_bytes(state) + _stream_own_growth_bytes(state,
  prompt_tokens, max_new_tokens)` (0 when no Inkling stream hub).
* snapshot: `{active, cache, live: live + reserved, engine: live + reserved
  - cache, fields, system: _read_system_memory(),
  reserved_for_streams: reserved}`. The engine line omits the allocator pool
  (MLX releases pooled buffers before its own limit; growth reuses them).
* Before first measure, if engine idle temporaries > 0: release them; then
  unless `should_skip_prefill_cache_clear` says skip, release allocator pool
  (`:29329-29349`). `early_temps_reclaimed` is kept for the receipt.
* `now = measure()`; if `now["active"] <= 0`: return `None` (`:29350-29352`).

### 5.3 Geometry and pricing

* `geometry = _admission_geometry(state)` (`:29353`; `:27626-27708`):
  * fields: `live_bytes_per_token = kv_live + aux`;
    `paged_bytes_per_token = kv_paged + aux`; `kv_live =
    max(kv_paged, plan.kv_bytes_per_token)`;
    `aux = plan.aux_bytes_per_token + plan.mtp_history_bytes_per_token`;
    `flat_transient_bytes = plan.runtime_transients_bytes or 3 GiB`;
    `context_transient_bytes_per_token =
    plan.prefill_transient_bytes_per_token`; `weights_bytes =
    plan.model_weights_bytes`; `attention_kv_copy_bytes_per_token`;
    `kv_quantization`; `attention_shape` from runtime text args;
    `resident_bytes_per_token = runtime.resident_kv_bytes_per_token() + aux`
    (if callable); `resident_fixed_bytes = runtime.window_cache_bytes()`
    (or with prefill_width); `prefill_row = runtime.prefill_kv_bytes_per_token()`
    replaces `kv_live`; `prefill_fixed_bytes = fixed`; optional
    `prefill_windows` closure with `leased`/`leased_ring_bytes` capabilities.
    * For Qwen4 plan (lossless): `kv_paged = kv_effective = dense
      kv_bytes_per_token`; `aux = qsa_aux + mtp_history`; no fixed cache.
* `threshold = int(limit * 0.97)` (`:29354`).
* `layout = prefill_cache_layout(runtime, prompt_tokens)`:
  `contiguous_dense_decode` or `contiguous_then_repage` (`generation.py:3114-3142,3175-3183`).
* Width ladder (`:29357-29376`):
  * `widths = _admission_prefill_widths(runtime, prompt_tokens,
    prefill_chunk_tokens)` → `generation.prefill_forward_widths`
    (`generation.py:3145-3172`): runtime's own hook, else if sustained
    prefill off `[None]`, else `[requested or default]` plus `[default]` when
    default is narrower; `None` means forward the uncached prompt whole.
  * If `prompt_scoring`: use `prompt_scoring_forward_widths` (`prefill_safety.py:11-28`).
  * Else if `wide_prefill_rungs` and no `None`: merge rungs +
    widths, sorted descending, unique.
  * `narrow_rungs = []` for prompt scoring, else `_admission_narrow_widths`
    (`:29208-29237`): `()` for Qwen4/QSA (runtime has its own ladder or
    `prefill_forward_widths`), else `(1024,512)` filtered below widths[-1];
    routed-expert families keep only 1024 unless they implement
    `prefill_working_bytes`. Appended to widths.
  * `output_tokens = _dynamic_paged_kv_initial_new_token_budget(max_new_tokens)[0]
    + max(0, mtp_depth)` (`:29377-29379`): `max_new_tokens` capped by
    `MTPLX_DYNAMIC_PAGED_KV_MAX_INITIAL_NEW_TOKENS=16384`, plus mtp depth.
* `publishes(miss)` (`:29397-29428`): whether this request pays a copy for a
  banked prompt snapshot: `own_snapshot` (runtime keeps prompt snapshot with
  bank) → `session_bank is not None`; else `store_on_prefill and miss >=
  store_min_suffix` or `commit_prompt_prefix and session_id and miss > 0`;
  `one_copy` always true; non-one-copy per-session cap rejects if
  `prompt_tokens * width > per_session_cap` (width full KV for dense or
  quantized, else paged).
* `_prefill_forward_bill` (`:27050-27101`): prices rows `full = max(1,
  new_tokens)` when width is None else `max(1, min(new_tokens, width))`,
  coalesced rows from
  `prefill_max_coalesced_chunk_rows`; `effective_full = max(full,
  coalesced)`; prices it; if no coalescing, also prices the narrower last
  chunk `body % width` (if body > width) and takes the larger chunk cost.
  For dense families under 1024 width, scratch adds
  `prompt_tokens * live_bytes_per_token` with source suffix `+context`.
* `_admission_scratch_bytes` (`:27931-28017`) chooses:
  * QSA hybrid (`runtime_has_qsa_indexer`): `_qwen4_wide_prefill_need(...)`
    itemized or flat; source `qsa_itemized` / `qsa_flat_bill`;
  * runtime `prefill_working_bytes` → `runtime_measured`;
  * otherwise `_forward_row_bytes` geometry: `per_row = 4 *
    forward_row_bytes`; fixed = `max(1 GiB, flat - per_row*2048)`; dense
    measured bill (`_dense_prefill_bill`: min of `0.25 GiB + 36*mlp_row*rows`
    and `0.75 GiB + 10*mlp_row*rows`; `mlp_row=2*(hidden+3*intermediate)`)
    → `geometry_measured`; calibrated → `geometry_calibrated`; fallback
    `max(fixed+per_row*rows, flat_share)` → `geometry`; optional
    `prefill_attention_bytes` adds attention and suffix;
    `_admission_context_transient_per_token` scales context transient by
    rows/2048 (0 for `qsa_itemized`).
* `_admission_growth` (`:28400-28670`): computes three non-overlapping
  moments and takes the max:
  1. **prefill end** = `live_prefill + context_transient + kv_copy + scratch
     + lease_transient`;
  2. **repage** = `live_prefill + paged_copy` (only `layout ==
     "contiguous_then_repage"` and not leased paged);
  3. **decode start** = `live_decode + publish_copy + decode_kv_copy`.
  Details:
  * `restore_rows = reused_tokens if restore_copies_prefix else 0`;
    `new_rows = restore_rows + miss`.
  * `lease` used only if reused >0 and restore does not copy; `leased_paged`
    from lease shape or source layout; `repages`/`paged_live` determine
    output rows and decode width.
  * Leased paged growth uses `paged_lease_capacity_after`; growth charges
    `capacity_after * page_w // paged_layers` transient; `live_prefill =
    grown*page_w + (miss+out_rows)*aux_w`.
  * Contiguous: resident row width for restored prefix, live width for new
    tokens, fixed windows from `prefill_windows` / restore windows, ring
    pricing for leased, `slack_rows` added to live width when miss >0.
  * Other layouts: `live_prefill = (new_rows + out_rows) * paged_w`.
  * `context_transient = prompt_tokens * transient_per_token` when miss >0;
    `kv_copy = prompt_tokens * attention_kv_copy_bytes_per_token` when miss
    >0.
  * Quantized KV (`q4`/`q8`) adds `_admission_quant_working` (route latch,
    q4 head-major bank / q8 bf16 mirror; `:28262-28378`); quantized snapshots
    force `live_total = prompt_tokens * live_width`; publish copy is
    `publish_bytes` (one-copy anchor) or `live_total`.
  * Growth is used to price admission and is stashed in
    `pricing["growth"]` for the per-chunk guard (`chunk_bytes` is the
    per-forward reserve).
* `price()` prices every candidate width with the restore plan; `cheapest`
  returns widest width within `128 MiB` of least growth (or last width when
  no narrow rungs); `same_cost_wider` may pick a wider rung after reclamation
  if growth stays within 128 MiB of least, refusal deficit >0? no (must fit),
  and per-forward extra reserve <=128 MiB or prefill alone clears shed lines.

### 5.4 Cheap worst-case first, restore plan, deficits

* `cheap = growth(0, copies=True, source_layout=None, widths[0])` — full
  prompt new, a copy banked, at the widest width; bounds every split
  (`:29560`).
* If `now.system` present and `system_short(now, cheap.growth, "shed") > 0`:
  wait for MLX-released memory to leave footprint via
  `_settle_released_memory(_STEADY_OVERHANG["bytes"])` (up to 0.25 s,
  polling every 10 ms; steady overhang global updated by successful waits
  and prefill checks, `:26177-26235,26316-26353`), then re-measure.
* `shed_deficit(snapshot, model) = max(0, engine + growth - threshold,
  system_short(snapshot, growth, "shed"))` (`:29534-29542`);
  `system_short` adds `reserved_for_streams` to growth (`:29527-29532`).
* If `shed_deficit(now, cheap) <= 0`: admit with `settle(cheap)` and return
  `None`, except if `early_temps_reclaimed > 0`, then return
  `prefill_admission_idle_temporaries` receipt (steps
  `["engine_idle_temporaries"]`, `idle_temporaries_released_bytes`) and
  settle cheap.
* Otherwise probe the bank (`plan_restore`, `:29591-29687`):
  * `session_bank.restore_plan(probe_ids, near_prefix=True, **identity)`
    returns `keys`, `reuse_tokens`, `mode`, `source`; fallback
    `longest_prefix` + `_block_restorable_prefix_tokens`
    (`longest_shared_prefix_tokens` rounded to block floor, zero under
    `DEFAULT_BLOCK_PREFIX_MIN_MATCH_TOKENS`), and live-session prefix credit
    from `_live_session_prefix_tokens` (if `MTPLX_PREFILL_ADMISSION_LIVE_PREFIX`
    on; exact/near/block/common prefix; `session_coverage_tokens` unless a
    pending postcommit).
  * `copies = _admission_restore_copies_prefix(source_entry, restore_mode if
    exact else "reference", session_id)` unless mode not exact/near; then
    `_lease_continuation_copies` may force copies.
  * `_admission_restore_copies_prefix` (`:28058-28093`): non-reference or
    no `cache_ref` → True; `live_ref_only` → not owned by another session;
    not `lazy_kv` → False; lazy snapshot without `snapshot_settled_at` →
    True.
  * `lease = _lease_cache_shape(source_entry)` when reused and not copying;
    `source_layout = prefill_cache_layout(runtime, reused_tokens)` if reused
    and not copying.
* `identity` comes from caller: model path, mtp_enabled, template_hash,
  mtp_history_policy, draft_head_identity, policy_fingerprint
  (`:47548-47559`; native cohort `:44872-44876`).
* `refusal_deficit(snapshot, model)` (`:29544-29554`): 0 if allow_swap; else
  `max(0, engine + growth - limit, system_short(snapshot, growth, "abort"))`.

### 5.5 Width narrowing and early reclamation before full reclamation

After initial price (`:29768-29937`):

* `chosen = widest_fit(now, models)` (first width with `shed_deficit <= 0`).
* If `chosen` exists and is not `widths[0]`, and `now.cache > 0`, and the
  widest width is system-shed short:
  * `_release_allocator_pool()` (clear + await footprint settle) → re-measure
    → `chosen = widest_fit`; receipt `early_pool_clear` with cache before/after
    or error; note guard health failures recorded under reclamation.
* If still narrowed:
  * `_admission_move_own_durable_entries(...)`: only if cold tier
    `restorable`; this session's RAM entries not in restore keys and not in
    the one kept same-conversation entry; `move_durable_entries_to_ssd(keys,
    reason="prefill_admission_own_session_to_ssd")`; if moved, clear pool,
    re-measure, rechoose.
* If still narrowed and idle sessions on SSD can go:
  * `release_idle_sessions(deficit, keep=in_flight|own, protect_tokens,
    restore_identity, reason="prefill_admission_idle_on_ssd",
    durable_only=True, max_session_bytes=widths[0] live_prefill_bytes)`; note
    guard health `prefill_admission_idle_on_ssd`; if entries moved: clear
    cache, re-measure, re-plan restore and reprice all widths, rechoose.
* If the widest width now fits (`chosen == widths[0]`): settle and return:
  * `None` if no early action;
  * else receipt action priority:
    `prefill_admission_pool_clear` if pool cleared, else
    `prefill_admission_own_session_to_ssd`, else
    `prefill_admission_idle_on_ssd`, else
    `prefill_admission_idle_temporaries`; fields include
    `prompt_tokens`, `prefill_chunk_requested`, `prefill_chunk_tokens`,
    `reclamation_steps` (subset in order: engine_idle_temporaries,
    allocator_pool, own_session_to_ssd, idle_sessions_to_ssd), plus
    applicable `early_pool_clear`, `own_session_moved_to_ssd`,
    `idle_sessions_moved_to_ssd`, `idle_temporaries_released_bytes`.
  * These early-return receipts are **not** action
    `prefill_admission_shed` and have no `refused` field.

### 5.6 Full reclamation ladder (`:29938-30516`)

On entering full reclamation, `current = models[narrow if no fit else
chosen]`. Receipt preliminary fields (`:29940-29974`): `action`, `prompt_tokens`,
`reusable_prefix_tokens`, `reusable_prefix_mode`,
`restore_copies_prefix` (bool or null if no reuse), `miss_tokens`,
`active_bytes`, `cache_bytes`, footprint fields, optional
`reserved_for_streams_bytes`, `prefill_chunk_requested`,
`growth_by_chunk` map string→growth, `growth` (widths[0] at this point),
`projected_bytes`, `threshold_bytes`, `limit_bytes`; when system reading
exists also `system_available_bytes`, `system_shed_floor_bytes`,
`system_abort_floor_bytes`, `system_shortfall_bytes`,
`system_memory` (to_dict).

Chunk cap when no fit (`:30088-30106`): if not already capped and no explicit
chunk or wide rungs: `flags["cap_chunk"] = True`; reprice all widths;
`cheapest`; current; receipt `prefill_chunk_capped=true`; update
`growth_by_chunk`, `growth` (widths[0]), `projected_bytes`.

Steps, in order (each step re-measures allocator + system and re-plans restore
when something was evicted; `clear_pool` always runs `_release_allocator_pool`
and records `cache_cleared`/`cache_clear_error`):

0. **Early no-cost steps** (before full ladder; see 5.5): idle temporaries,
   allocator pool if system shed short, own durable entries to SSD, idle
   sessions held whole on SSD; narrower width. Narrower width is appended as
   `"narrower_prefill_chunk"`.
1. **Allocator pool**: if not already cleared, `now.cache > 0`, and
   `system_short(now, current.growth, "shed") > 0` → `clear_pool()`,
   re-measure; `steps += "allocator_pool"`;
   `receipt["projected_bytes_after_cache_clear"]`.
1b. **Own durable entries**: if `deficit(now) > 0`: move this session's
    durable entries not in restore keys / kept rows to SSD;
    `own_session_to_ssd`; clear pool; re-measure; `replan`.
2. **Prompt publish skip**: if not one-copy and `deficit > 0` and
   `current["publish_copy_bytes"] > 0`: set `flags["skip_publish"]=True`,
   reprice; if the cheapest unpublished growth is less than current, adopt
   and set `prompt_publish_skipped`; `steps += "prompt_publish"`; else revert
   flag.
2b. **Queued persistence**: if `deficit > 0` and `queued_persistence_bytes >
    0`: `cancel_queued_persistence(deficit, keep_session_ids=(in_flight |
    {session_id}) if kept_rows else in_flight, reason=
    "prefill_admission_queued_persistence")`; on
    `QueuedPersistenceCancelError` record receipt/error and still clear pool
    and re-measure; `steps += "queued_persistence"`.
3. **Removed superseded-session clear** (documented removed 2026-09-30);
   same-conversation entries are protected in every later step and their SSD
   writes never cancelled. If session_id and (reused >0 or kept_rows):
   `session_bank.touch_sessions([session_id])`.
4. **LRU idle entries**: while `deficit > 0` and bank bytes >0:
   `shrink_to_bytes(max(0, bank_bytes_now - remaining),
   reason="prefill_admission", protect_active=True,
   protect_keys=set(restore.keys)|kept_keys,
   protect_session_ids=in_flight_ids)`; on `QueuedPersistenceCancelError`
   record partial receipt; clear pool; re-measure; `steps +=
   "lru_idle_entries"`; `replan(..., evicted)`.
5. **Chain walk** (if enabled): `shrink_for_admission(max(0,
   bank_bytes_now - remaining), protect_tokens=probe_ids,
   reason="prefill_admission_chain",
   protect_keys=set(restore.keys)|kept_keys,
   protect_session_ids=in_flight_ids)`; returns `(non_terminal,
   terminal)`; on cancel error take partial tuple; receipt
   `chain_entries_evicted`, `terminal_entries_evicted`; clear pool;
   re-measure; `steps += "chain_walk"`; `replan`.
6. **Whole idle conversations**: only when `chosen is NO_FIT` and release fn
   exists and `deficit > 0`: up to two rounds, first target `deficit(now)`,
   second `None` (all); `release_idle_sessions(target,
   keep=in_flight|own, protect_tokens=probe_ids,
   restore_identity=identity, reason="prefill_admission_idle_release",
   write_out_before_release=_should_write_out_before_release(state,
   reading=now.system, urgent=False))`; clear pool; re-measure; `replan`;
   stop when deficit <=0 or round evicted nothing; receipt
   `idle_release` merged (sessions capped at 16). `_should_write_out_before_release`
   (`:26272-26313`): env override; `urgent` → false; plan.tight_machine →
   false; effective RAM <=36 GiB (budget or reading/plan total) → false;
   reading available < shed floor → false; else true.
7. **Own unusable siblings**: only when NO_FIT, session_id, and
   `refusal_deficit > 0`: `release_sessions(None, only_session_ids={sid},
   protect_tokens=probe_ids, restore_identity=identity,
   reason="prefill_admission_own_session",
   write_out_before_release=_should_write_out_before_release(...,
   urgent=False), protect_keys=kept_keys if any)`; clear pool; re-measure;
   `steps += "own_session_siblings"`; replan.
8. **Same-conversation durable entries to SSD**: if NO_FIT, kept_keys, and
   `refusal_deficit > 0`: `move_durable_entries_to_ssd(kept_keys,
   reason="prefill_admission_moved_to_ssd")`; receipt
   `kept_session_entries_moved_to_ssd`; if moved, clear pool; re-measure;
   `same_conversation_to_ssd`; replan.
9. **Same-conversation entries no disk can take**: if still refused:
   `release_entries_no_disk_can_take(kept_keys,
   reason="prefill_admission_released_no_ssd")`; receipt
   `kept_session_entries_released_no_ssd`; if entries released, clear pool;
   re-measure; `same_conversation_released_no_ssd`; replan. (This only
   releases entries not durable and with no pending write.)
10. **Idle vision tower**: if still refused and runtime has
    `release_idle_vision`: call; if bytes >0 receipt
    `vision_tower_released_bytes`; clear pool; re-measure;
    `steps += "idle_vision_tower"`.
11. **Restore source last resort**: if NO_FIT, restore keys exist,
    `entries_held_bytes` and `release_entries_by_keys` exist, and refusal
    deficit >0: price cold models (`growth(0, copies=True, None, width)`);
    take cheapest cold model, `cold_growth`, `extra_cold_growth = max(0,
    cold_growth - current.growth)`; evictable restore bytes excluding other
    in-flight sessions; project system reading with `available +=
    evictable`, `wired -= evictable` (if wired present), engine -=
    evictable; check `cold_clears_refusal = refusal_deficit(projected_now,
    cold_model) <= 0`; only if `evictable_restore_bytes >
    extra_cold_growth and cold_clears_refusal`: release restore keys with
    `keep_session_ids=other_in_flight`, reason
    `prefill_admission_restore_source`, `write_out_before_release=True`;
    receipt `restore_source_released`; if released, clear pool; re-measure;
    `restore_source_before_refusal`; replan.

After the ladder:

* Rechoose width: `widest_fit(now, models)`; if still no fit,
  `same_cost_wider(now, narrow)`; if it picks a different width, record
  `same_cost_wider_chunk={"instead_of", "growth_bytes",
  "instead_growth_bytes", "chunk_bytes", "instead_chunk_bytes"}`.
* `current = models[chosen]`; `settle(current)` (writes pricing["growth"]);
  receipt `prefill_chunk_tokens=chosen`, `growth=current`,
  `reclamation_steps=steps`, `bank_bytes_after` (if bank).
* Final fields: `active_bytes_after`, `cache_bytes_after`,
  `phys_footprint_bytes_after`, `host_overhang_charged_bytes_after`,
  `growth_bytes_after`, `projected_bytes_after`,
  `system_available_bytes_after`, `system_free_bytes_after`,
  `system_shed_floor_bytes_after`, `system_abort_floor_bytes_after`,
  `system_shortfall_bytes_after` (abort-floor shortfall after growth).
* Refusal (`:30549-30595`): unless allow_swap:
  * `projected_after > limit` → `refusal_reason =
    "projected_over_limit_after_reclamation"`;
  * else `short_after > 0` → `refusal_reason =
    "system_memory_short_after_reclamation"`.
  If refused: `refused=true`, `refusal_reason`, `holders`, retry verdict,
  optional kept-conversation retry adjustment, `retry_can_succeed` bool,
  `retry_when` string. The request is then converted to a structured 507 by
  `_prefill_admission_refusal`.
* Guard health `prefill_admission_reclamation` is noted with the last step
  error (or None); `guard_degraded=true` if any step errors. The receipt is
  always recorded in guard events and printed; it is also attached to the
  request's `request_observability["prefill_admission_shed"]` and the
  request log/stats (see §7).

### 5.7 Refusal, holders, retry verdict, kept rows

* `_admission_holders` (`:28799-28850`): fields `weights_bytes`,
  `allocator_active_bytes`, `allocator_pool_bytes`, `host_overhang_bytes`,
  `host_allowance_bytes`, `host_overhang_charged_bytes`, `bank_bytes`,
  `sessions` (first 8; each `held_by_session` row plus `held_because`:
  `this_request`, `in_flight`, `restore_source_or_not_reached`),
  `in_flight_bytes`, `queued_persistence_bytes`; optional `bank_error`.
* `_admission_retry_verdict` (`:28853-28894`): engine refusal reason:
  * `weights + growth > limit` → `(False, "never_at_this_limit")`;
  * `in_flight >= over` → `(True, "after_in_flight_requests_finish")`;
  * `queued > 0 and in_flight+queued >= over` →
    `(True, "after_background_work_finishes")`;
  * `charged > 0 and later+charged >= over` →
    `(False, "after_host_memory_returns")`;
  * else `(False, "not_without_a_shorter_prompt")`.
  system refusal: `in_flight >= short >0` → after_in_flight; queued and
  later >= short >0 → after_background_work_finishes; else
  `(True, "after_other_apps_free_memory")`.
* `_kept_conversation_retry_verdict` (`:29010-29047`): if kept resident bytes
  exist and generic verdict is `not_without_a_shorter_prompt` and resident >=
  over: pending SSD write → `(True, "after_the_conversation_cache_reaches_ssd")`;
  otherwise `(False, "not_while_the_conversation_stays_in_memory")`. Records
  `kept_session_entries_resident_after` `{entries, held_bytes,
  longest_shared_prefix_tokens, ssd_write_pending}`.
* `_admission_kept_rows` (`:28897-28921`): the one same-conversation entry
  that shares more tokens than the restore reuses (max shared, then fewer
  tokens, then resident). Its key joins `kept_keys`; never deleted, its SSD
  write never cancelled; only published entries may leave RAM as step 8.
* `_admission_holders_text` / `_admission_released_text` /
  `_admission_kept_text` (`:25936-25999`) and `_RETRY_SENTENCES`
  (`:25885-25926`) build the 507 message. `_prefill_admission_refusal`
  (`:26002-26128`) returns status 507 with `detail = {message, code:
  "insufficient_memory", memory: {...}}`; the `memory` object carries
  `refusal_reason`, `retry_can_succeed`, `retry_when`, `limit_bytes`,
  `projected_bytes_after`, `growth_bytes_after`, `prompt_tokens`,
  `miss_tokens`, `reusable_prefix_tokens`, `reusable_prefix_mode`,
  `system_available_bytes_after`, `system_shortfall_bytes_after`,
  `system_abort_floor_bytes_after`, `system_shed_floor_bytes_after`,
  `holders`, `reclamation_steps`, kept fields (`kept_session_entries`,
  `kept_session_entries_resident_after`, `kept_session_entries_moved_to_ssd`),
  `idle_release` subset and `queued_persistence_release` subset, when present.
  It formats the `system_memory_short_after_reclamation` message differently
  from the engine-limit one.
* `_answer_room` (`:28101-28201`) for one-copy fixed-M4 runtimes: after the
  admission, prices the requested answer (`requested + mtp_depth`, capped by
  served window - prompt) against `0.97*limit` after prefill + decode start
  and bank reclaimable bytes; returns a receipt with `answer_token_cap` when
  a shorter answer fits or `refused: true` when below
  `_ANSWER_ROOM_FLOOR_TOKENS=1024`; `_answer_room_refusal` makes the 507.
  Request path calls it at `:47623-47641`; if capped, `response_max` is
  reduced; `memory_stop` / `answer_memory_stop` eventual event at
  `:48355-48386`. Whether this applies depends on `one_copy_runtime(runtime)`
  (`one_copy.py:43-61`), i.e. fixed-M4 compiled verify; if the Qwen4
  production lane is not fixed-M4, it is inert.
* `_prefill_admission_refusal` is raised after the admission in
  `_run_generation` (`:47579-47582`) and native cohort (`:44885-44888`);
  stream has a company wait path (`_stream_admission_wait`) for Inkling
  streams (`:47580-47581`, `:47635-47638`); normal path returns 507.

### 5.8 Mapping ledger — admission

| Python symbol | Python lines | Intended Rust location | Status |
|---|---|---|---|
| `_prefill_admission_shed`, `_run_prefill_admission` | `openai.py:29050-30608` | `mtplx-server/src/admission.rs` (new; policy) + engine counters + bank trim | **missing** |
| `_admission_prefill_widths`, `_admission_narrow_widths`, `_prefill_forward_bill`, `_prefill_chunk_reserve_bytes`, `_prefill_after_forward_plan` | `:27029-27184,29188-29237` | same module; needs engine `PrefillWidth` and runtime width hooks | **missing** |
| `_AdmissionGeometry`, `_admission_geometry`, `_admission_scratch_bytes`, `_dense_prefill_bill`, `_forward_row_bytes`, `_admission_context_transient_per_token`, `_admission_growth`, `_admission_quant_working`, `_admission_chunk_bytes`, `_admission_restore_copies_prefix`, `_lease_continuation_copies`, `_lease_cache_shape` | `:27029-27033,27506-28093,28262-28670` | `mtplx-server/src/admission.rs` + `mtplx-engine::memory_plan` inputs (lossless Qwen4 subset; quant/one-copy hooks likely inert) | **missing** |
| `_prefill_forward_bill` / `_admission_prefill_widths` runtime hooks (`prefill_forward_widths`, `qwen4_wide_prefill_rungs`, `prefill_cache_layout`, `prefill_max_coalesced_chunk_rows`, `_qwen4_wide_prefill_need`) | `generation.py:1396-1470,3145-3183`; `prefill_safety.py` | `mtplx-engine` prefill width/plan primitives; Rust already has `PrefillWidth` (coalesce/width) in `mtplx-engine::lane`/bank, but not admission pricing | **partial/missing** |
| `_admission_holders`, `_admission_retry_verdict`, `_admission_kept_rows`, `_admission_move_own_durable_entries`, `_release_own_unusable_entries`, `_kept_conversation_retry_verdict` | `:28799-29047` | `mtplx-server/src/admission.rs` + session-bank commands | **missing** |
| `_prefill_admission_refusal`, holder/retry text, `_reject_memory_short_before_stream`, `_reject_prompt_over_context` | `:25885-26128,43106-43322` | `mtplx-server/src/admission.rs` + route error mapping | **missing** |
| `_answer_room`, `_answer_room_refusal` | `:28101-28224` | admission (only if one-copy lane is served) | **missing / conditional** |
| `_engine_idle_temporaries_bytes`, `_release_engine_idle_temporaries`, `_release_idle_vision` hooks | `:26238-26269,27012` | engine runtime hooks | **missing / out of scope for current Qwen4 port** |
| `_settle_released_memory`, `_release_allocator_pool`, `_STEADY_OVERHANG`, `_footprint_overhang_now` | `:26177-26235,26316-26353,26196-26201` | `mtplx-server/src/memory_footprint.rs` / admission | **missing** (footprint helpers present, settle/clear hooks not) |
| `_should_write_out_before_release` | `:26272-26313` | admission / session bank | **missing** |
| `_in_flight_session_ids` | `:28741-28755` | server state / bank | **missing**; needed by admission protections |
| `_merge_release_receipts` | `:28758-28796` | session-bank release receipt | **missing** |

---

## 6. Per-chunk prefill guard and sustained-critical abort

### 6.1 `_PrefillSystemGuard` (`openai.py:26399-27026`)

Construction (`make_prefill_system_guard`, `prefill_safety.py:414-468`):
computes `reserve = _prefill_chunk_reserve_bytes(...)` and
`after_forward = _prefill_after_forward_plan(...)`; on pricing failure falls
back to `RUNTIME_TRANSIENTS_BYTES`, notes guard health
`prefill_chunk_reserve`, records `prefill_chunk_reserve_error` event; passes
`priced_growth_bytes = pricing["growth"]["growth_bytes"]` if available and
`own_session_shed` callback. `_prefill_chunk_reserve_bytes` uses the
admission's `chunk_bytes` when priced, else prices the widest forward the
prompt allows with `_prefill_forward_bill` (never less than admission).
`_prefill_after_forward_plan`: after prefill, reserves `max(0, max(repage,
decode_start) - live_prefill)` and `forward_rows_bytes`/`restore_bytes` only
for a one-forward runtime (`widths[0] is None` and runtime has
`prefill_forward_widths`).

State: `chunk_reserve_bytes`, `after_prefill_reserve_bytes`,
`forward_rows_bytes`, `restore_bytes`, `priced_growth_bytes`, `grew_max`,
`grew_past_price`, `tokens_done`, `engine_margin_min`, `own_session_shed`,
`prefill_done_by`, `window = ReadingWindow()`, `baseline_reading`,
`episode = compressor_episode(state)` (server-wide), `_last_reading`,
`_free_min`, `_rate_5s_max`, `_episode_growth_max`, `last_read_s`,
`tripped`, `shed`, `checks`, `limit` (from
`metal_memory_caps["memory_limit_bytes"]`), `allow_swap`, `base_held`,
`steady_overhang`, `settles`, `settle_s`, `settle_last`.

`__call__` (`:26568-26637`):
1. If `self.tripped is not None`: return True (sticky).
2. If `allow_swap`: return False (all lines skipped).
3. Throttle: if `last_read_s` set and `now - last_read_s < 0.2 s`: return
   False; else update `last_read_s`, `checks += 1`.
4. `verdict = self._settled(self._evaluate())`.
5. If a reason is named and `self.shed is None` (only once per request):
   `self.shed = self._shed_reusable_memory(verdict)`;
   if `released_bytes or pool_bytes`: `verdict =
   self._settled(self._evaluate())`;
   `shed["request_continued"] = verdict.reason is None`;
   `shed["reason_before"] = shed.pop("_reason_before")`;
   record guard event and console log for the shed receipt.
6. If `verdict.reason is None`: return False.
7. If reason `compressor_runaway`: `self.episode.restart(reading)`.
8. Build `tripped` payload (`action="prefill_system_abort"`; fields
   `reason`, `chunk_reserve_bytes`, `reserve_after_prefill`,
   `prefill_done_by`, `engine_bytes`, `limit_bytes`,
   `**verdict.fields` (footprint fields), `allocator_pool_bytes`,
   `system_available_bytes`, `system_free_bytes`, `abort_floor_bytes`,
   `system_memory`, `previous_system_memory`, `interval_s`, `checks`,
   `footprint_settles`, `footprint_settle_last`, `shed_before_abort`,
   `request_grew_bytes`, `priced_growth_bytes`); return True.

`_evaluate` (`:26679-26753`), order:
* `reserve = chunk_reserve_bytes`; read allocator stats; note guard health
  `prefill_system_check` (error `_AllocatorReadingError` if failed); failure
  leaves active/pool 0 and skips engine line but continues Mac lines.
* If allocator readable and `base_held` set: `grown = _request_held(stats) -
  base_held`; `_note_growth` (records max, and if grown exceeds
  `priced_growth_bytes + 2 GiB` records `prefill_grew_past_price` once).
  `_request_held = active_memory - (bank.total_nbytes - bank.lease_nbytes +
  queued_persistence_bytes)`.
* If `prefill_done_by is None` and `forward_rows_bytes` and grown is not
  None and `grown >= restore_bytes + forward_rows_bytes // 2`:
  `prefill_done_by = "forward_rows_resident"`.
* If `prefill_done_by` set: `reserve = after_prefill_reserve_bytes`.
* Engine line: if `limit > 0 and active > 0`: `live, fields =
  _footprint_floor(state, limit, active+pool)`; `engine = live - pool`;
  if `engine + reserve > limit`: reason `"engine_limit"`; update
  `steady_overhang`/global steady if fields overhang lower.
* Mac lines only if allocator didn't already name engine_limit:
  read `_read_system_memory`; add to window; `episode_base =
  self.episode.note(reading)`; update trajectory; `abort_floor =
  reading_floors(reading).abort`; then precedence:
  1. `thrashing_base(reading, earlier)` → `"death_signature"`, base=that;
  2. `compressor_runaway(reading, episode_base)` → `"compressor_runaway"`,
     base=episode_base;
  3. `compressor_full(reading, earlier)` → `"compressor_full"`;
  4. `available + pool - reserve < abort_floor` → `"under_abort_floor"`.
* `_settled` (`:26639-26661`): only for `under_abort_floor`, calls
  `_settle_released_memory(steady_overhang)`; if waited and timed out with a
  still-high overhang, raises `steady_overhang` to that value; re-evaluates;
  records `reason_after`, `settles`, `settle_s`, `settle_last`.
* `_note_engine_margin` (`:26789-26834`): records the smallest
  `limit - engine - reserve` seen (with engine, reserve, pool, tokens_done,
  after_prefill, check, generation callsite); optional trace when
  `MTPLX_PREFILL_GUARD_TRACE=1`.

`_shed_reusable_memory` (`:26901-27026`), once per request when a line is
crossed:
1. `_release_engine_idle_temporaries` (receipt
   `idle_temporaries_released_bytes`/error);
2. `_release_allocator_pool` (receipt `pool_settle_s`/error);
3. compute `target`:
   * engine_limit: `max(0, engine + reserve - limit)`;
   * under_abort_floor: `max(0, abort_floor + reserve - available - pool)`;
   * else `None` (compression/death signature: release every idle
     conversation).
4. `release_idle_sessions(target, keep_session_ids=_in_flight_session_ids,
   reason="prefill_shed_before_abort",
   write_out_before_release=_should_write_out_before_release(..., urgent=True))`;
   receipt `released_bytes`, `released_sessions`, `written_out_entries`,
   `write_out_s`; on error record `release_error`, guard health
   `prefill_shed_before_abort`; after release try `_release_allocator_pool`
   again.
5. If target is None or released < target: call `own_session_shed(
   "prefill_shed_before_abort_own_session")`; add its bytes; receipt
   `own_session_released_bytes`, `own_session_released_entries`,
   `own_session_written_out_entries`, errors; if bytes >0 clear pool again.
6. If still short: `runtime.release_idle_vision()`; add bytes; receipt
   `vision_tower_released_bytes`; errors `vision_tower_error`; clear pool if
   >0.
7. Returns receipt (base fields `action="prefill_shed_before_abort"`,
   `_reason_before`, `pool_bytes`, `released_bytes`,
   `released_sessions`, `target_bytes`).

`trajectory()` (`:26861-26899`) fields: `checks`, `interval_s`,
`compressor_start_bytes`, `compressor_end_bytes`,
`compressor_growth_bytes`, `compressor_growth_5s_max_bytes_per_s`,
`episode_growth_max_bytes`, `free_min_bytes`, `swap_growth_bytes`,
`engine_margin_min`, `request_grew_max`, `priced_growth_bytes`,
`grew_past_price`, `footprint_settles`, `footprint_settle_s`,
`footprint_settle_last`. `note_prefill_progress` (`:26550-26566`) tracks
`tokens_done` on `phase=="chunk"`, and marks forwards done on
`phase=="completed"` or `chunk` with `done >= total`; once done it never
clears.

Abort conversion:
* `_prefill_system_abort_exception` (`:27187-27307`) calls
  `_shed_after_allocation_failure(state)`, records the tripped payload in
  guard events, prints it, then builds a 507 with
  `detail={message, code:"insufficient_memory", memory:{...tripped,
  retry_can_succeed:true, retry_when: ("after_background_work_finishes" if
  engine_limit else "after_other_apps_free_memory")}}`. Messages differ per
  reason (`engine_limit`, `compressor_runaway`, `compressor_full`,
  `death_signature`, else `under_abort_floor`).
* `_critical_prefill_pressure_exception` (`:25845-25850`) uses the
  dashboard's last source to say either "the Mac ran out of free memory during
  prefill (other apps hold the rest)" or "sustained critical memory pressure
  during prefill"; then `_allocation_failure_http_exception` (sheds and 507).
* `_pressure_abort_requested` is checked in request paths:
  * main prefill abort check `_prefill_abort_check`: cancel event or pressure
    abort or guard (`:47667-47672`); PostcommitAbort mapping prioritizes guard
    tripped (`prefill_system_abort`), then pressure abort
    (`_critical_prefill_pressure_exception`), else client cancelled
    (`:47946-47968`);
  * native cohort `should_abort` (`:44901-44909`);
  * prompt scoring abort check (`prefill_safety.py:510-533`);
  * native cohort decode growth / admission (`:43893-43894,43958-43959`);
  * Inkling batch PostcommitAbort (`:44117-44124`);
  * postcommit abort reasons/checks (`:42830-42859`);
  * block-drafter decode loop calls `abort_check` between rounds
    (`block_draft/serve_loop.py` ~8462, ~9000, ~9758, ~9832);
  * `_generation_params` rejects over-context prompts (`:43337`) and
    `_reject_memory_short_before_stream` runs before chat/stream and
    completions (`:57846`, `:61829`); `_reject_prompt_over_context` runs at
    chat/completions entry and in `_generation_params` (`:56696`, `:61812`,
    `:43337`).
* `_reject_memory_short_before_stream` (`:43198-43322`) is a pre-stream 507
  check: only when admission enabled, not allow_swap, limit >0, no busy
  engine/lock, system reading present, allocator readable/active>0; computes
  reclaimable = allocator pool + bank total + queued persistence + idle vision
  + idle temporaries; if `available + reclaimable < abort_floor`, may release
  idle temporaries and settle, then if still short records event
  `memory_refused_before_stream` and returns 507 (`code
  "insufficient_memory"`). This is separate from the admission and must be
  ported for the refusal to reach clients before a stream opens.
* `_reject_prompt_over_context` (`:43132-43195`): 400 for
  `prompt >= context_window`; 507 for a prompt ≥ `context_window_fit` when
  the plan is `context_overcommitted` and not allow_swap. It is a plan-shaped
  request-side check, distinct from admission.

**Rust status:** nothing for `_PrefillSystemGuard`, admission or these
request-side checks yet. The engine currently has no `abort_check` equivalent
for prefill/decode rounds (its `Request.cancelled` is closure-based and checked
per scheduler step); sustained abort needs an engine-side abort/cancel
channel or per-step check; note that the existing engine `scheduler.rs` and
`lane.rs` prefill loop have chunk boundaries where Python's check runs.
**Bank trim is in progress** for the shed step, but no engine-side guard
loop yet.

---

## 7. Allocation-failure and resource-count sheds; 507/messaging

* `errors.py:is_allocation_failure` (`errors.py:84-106`): true for
  `MemoryError`, or `RuntimeError`/`OSError` whose lowercased message
  contains any of `insufficient memory`, `out of memory`, `failed to
  allocate`, `kiogpucommandbuffercallbackerroroutofmemory`, `metal::malloc`,
  `maximum allowed buffer size`.
* `is_resource_count_failure` (`:109-127`): allocation failure AND
  `"resource limit"` in text AND `"exceeded"` in text. Vectors in
  `error_classification`.
* `_shed_after_allocation_failure` (`:25706-25742`), after an allocation
  error:
  * receipt `{"action":"allocation_failure_shed"}`;
  * if bank: `bank.shrink_to_bytes(int(bank.effective_max_bytes())//2,
    reason="allocation_failure", protect_session_ids=_in_flight_session_ids)`;
    record `bank_entries_evicted`, `bank_bytes_after`; on exception
    `bank_error`, `guard_degraded=true`, note health
    `allocation_failure_shed`; on success note health None;
  * `mx.clear_cache()`; record `cache_cleared` bool (failure not a guard
    health record);
  * record event and print `[mtplx] memory guard ...`; never raises.
* `_shed_after_resource_count_failure` (`:25745-25810`), for Metal live-buffer
  limit:
  * receipt `{"action":"resource_count_shed","released_sessions":[],
    "released_entries":0,"released_bytes":0}`;
  * `release_idle_sessions(None, keep_session_ids=in_flight,
    reason="resource_count_failure")` if available; if it raises
    `QueuedPersistenceCancelError`, take `exc.receipt`, record
    `release_error` and note health error; record sorted `released_sessions`,
    `released_entries`, `released_bytes` from release; if no `release` callable
    but bank exists: `bank.shrink_to_bytes(0, reason=
    "resource_count_failure", protect_session_ids=keep)`; if bank exists
    record `bank_entries_after`, `bank_bytes_after`; if no release error note
    health success;
  * always `mx.clear_cache()`, record `cache_cleared`; record event and print;
    never raises.
* `_resource_count_failure_http_exception` (`:25813-25842`): runs count shed;
  if `released_entries > 0`, message says it released saved state of N idle
  conversations (SSD ones restore); else says no idle conversation held saved
  state and restart is needed. 507 detail is a plain string mentioning live
  buffer objects limit, not memory shortage.
* `_allocation_failure_http_exception` (`:25853-25882`): if resource-count
  failure, dispatches to count handler; else runs allocation shed, then
  builds 507 with message `"insufficient memory: the request exceeded
  available GPU memory (...). The engine shed its caches and stays up; this
  request failed. <advice>"`; advice uses plan context overcommit / allow_swap
  wording if applicable, else `"Reduce --context-window, close other apps, or
  try q8 KV quantization."`.
* `_critical_prefill_pressure_exception` (`:25845-25850`) calls
  `_allocation_failure_http_exception(state, RuntimeError(detail))`, which
  runs the allocation-failure shed and 507.
* Entry points: streaming chat/completions `error_chunk` handlers map
  `_is_allocation_failure` to `_allocation_failure_http_exception`
  (`:59094-59098`, `:62058-62062`); non-streaming unhandled exception handler
  (`:62717-62738`) maps allocation failures to `_allocation_failure_http_exception`
  with code `insufficient_memory`; 507 `error.detail` may be a dict (message,
  code, memory) or a string (count failure) — `_http_exception_message` /
  `_http_exception_detail_payload` handle both (`:26131-26144`).
* `_non_finite_logits_failure` (`:25567-25621`) is a separate 500 path that
  drops the session's bank entries and records event `non_finite_logits`; it
  shares the event ring but not the memory guard. Mention for event-ring
  completeness.

**Rust status:** Engine `Error` (`mtplx-engine/src/lib.rs:116-134`) has
`Mlx(mtplx_mlx::mlx_rs::error::Exception)` and `Request(String)`; no
allocation/resource-count classification and no HTTP mapping. Server
`submit_with` maps backend errors to 503 (`generate.rs:79-110`). No
`_shed_after_*` equivalents. The in-progress `BankTrimReason` already has
`AllocationFailure` and `ResourceCountFailure`; `BankCommand::Trim` can carry
them. Needed: classify MLX errors from the engine error chain, issue trim
commands, clear cache, and map to the exact 507 payloads/messages in all four
routes (chat/completions/Responses/Messages; streaming error frames and
non-streaming exception handler).

---

## 8. `/health`, snapshot and telemetry datapoints

### 8.1 Python `/health` (`server/openai.py:54227-...`)

Relevant memory keys (top-level):

| Key | Type / shape | Source |
|---|---|---|
| `memory_guard` | `{guard_degraded: bool, degraded: [{where:str, error:str, ts:float}], errors: int, last_error: {where,error,ts}\|null}` | `_memory_guard_health`, `:54362`; `_note_guard_health` records `repr(error)` and `time.time()` |
| `memory_plan` | `MemoryPlan.to_dict()` or `null` | `:?`; plan fields include `available`, `context_window_fit`, `context_window_resolved`, `context_overcommitted`, `model_fits`, `context_machine_bound`, `bank_idle_max_bytes`, `bank_steady_bytes`, `runtime_transients_bytes`, `tight_machine`, `notes`, etc. |
| `metal_memory_caps` | dict from `_apply_metal_memory_caps`: `applied`, `total_ram_bytes`, `memory_limit_bytes`, `memory_limit_source` (`"env"`/`"default"`/`"resident_floor"`), `wired_limit_bytes`, optional `wired_limit_requested_bytes`, `system_wired_limit_bytes`, `minimum_resident_bytes`, errors | `:?` health insertion; `_apply_metal_memory_caps :4653-4809` |
| `session_bank` | `SessionBank.to_dict()` sanitized: `max_entries`, `max_bytes`, `effective_max_bytes`, `dynamic_ceiling_bytes`, `dynamic_ceiling_errors`, `per_session_max_bytes`, `idle_ttl_s`, `entries`, `total_nbytes`, `held_nbytes`, `hits`, `cumulative_hits`, `ram_hits`, `ssd_hits`, `lease_entries`, `lease_nbytes`, `last_miss_reason`, `last_ram_miss_reason`, `last_oversized_skip`, `last_restore_source`, `last_ssd_restore_s`, `last_prefix_diagnostic`, `active_pin_ttl_s`, `active_sessions`, `recent_evictions` (last 8), `cold_tier`, `prefixes` (each with `session_id`, `prefix_len`, `token_hash`, `model_path`, `mtp_enabled`, `hidden_variant`, `template_hash`, `mtp_history_policy`, `draft_head_identity`, `policy_fingerprint`, `trunk_fingerprint`, `bank_schema_version`, `execution_profile_digest`, `kv_layout`, `compute_mode`, `hits`, `cumulative_hits`, `nbytes`, `snapshot_nbytes`, `held_nbytes`, `created_at_s`, `last_access_s`, `has_live_ref`, `has_mtp_history_live_ref`, `live_ref_only`, `snapshot_epoch`, `mtp_snapshot_epoch`, `lazy_kv`, ...), `eviction_log` etc. | `session_bank.py:5412-...`; health at `:54373-54378` |
| `ssd_session_cache` | cold tier `stats()` or `{"enabled": false}` | `:54379-54383` |
| `engine` | engine status incl. `mlx_active_bytes`, `mlx_cache_bytes`? (Python engine status fields; `mlx_*` fields in Rust port), etc. | `:?` |
| `warmup`, `gpu_keepalive`, `startup`, `thermal_pressure`, etc. | adjacent, not memory-pressure except warmup may release memory | |

`/health` **does not include** `memory_pressure_level`,
`memory_pressure_source`, `allocator_fraction`, `system_available_bytes` or
`memory_guard_events`; those are snapshot/SSE datapoints. It does include
`memory_guard` health.

### 8.2 Python snapshot (`_mtplx_dashboard_snapshot`, `:25447-25529`)

Memory/guard keys (top-level, exact):

| Key | Type / shape | Source |
|---|---|---|
| `mem` | `{ok: bool, active_memory_bytes: int\|null, cache_memory_bytes: int\|null, peak_memory_bytes: int\|null, model_weights_bytes:int, session_bank_bytes:int, generation_working_bytes:int\|null, phys_footprint_bytes:int\|null, host_overhang_bytes:int\|null, error:str\|null}` (merge `_mlx_memory_stats_live` + `_memory_attribution`, so keys present depend on probe success; `error` only present on failure; `model_weights_bytes`/`session_bank_bytes` always) | `:25494`, `_mlx_memory_stats_live :23245-23268`, `_memory_attribution :23271-23320` |
| `memory_pressure_level` | int, `0` unknown or last tick's combined level (1/2/4) | `:25497-25499`; dashboard field `dashboard_state.py:719-721` default 0 |
| `memory_pressure_source` | str: `"macos"`, `"allocator"`, `"system_available"`, `"unknown"`; default `"macos"` | `:25500-25502`; `dashboard_state.py:722-728` |
| `allocator_fraction` | float, `(active+cache+charged)/limit` from last tick; default 0.0 | `:25503-25505`; `dashboard_state.py:729-730` |
| `system_available_bytes` | int\|null; default null | `:25506-25508`; `dashboard_state.py:731-733` |
| `memory_guard_events` | array of event objects, **last 8** of a ring of **maxlen=16**; each event `{"ts": float, ...payload}` | `:25518-25520`; `_record_guard_event :25624-25634` |
| `memory_guard` | same health object as `/health` | `:25521`, `_memory_guard_health :25688-25703` |
| `memory_plan` | `MemoryPlan.to_dict()` or null | `:25512-25516` |
| `allow_swap` | bool | `:25517` |
| `session_bank` | as `/health` (from sessions listing) | `:25493` |
| `mlx_command_buffer_mb` | value applied before MLX init | `:25511` |
| `thermal`, `thermal_when_s`, `machine` | machine info includes `unified_memory_bytes` etc. | `:25495-25496,25524` |

`/v1/mtplx/snapshot` is this payload; SSE `snapshot` events use the same
builder. Event ring length 16; snapshot/health exposure of events is last 8.
`/health` only exposes health, not events.

### 8.3 Guard events catalog (all `_record_guard_event` payloads)

Each gets `ts` prepended by `_record_guard_event`. Action and key fields:

| Action | Where | Fields |
|---|---|---|
| `pressure_trim` | `:31085-31110` | `level`, `level_source`, `allocator_fraction` (3dp), `system_available_bytes`, `system_thrashing`, `system_compressor_full`, `system_memory` (dict/null), `phys_footprint_bytes`, `bank_entries_evicted`, `bank_bytes_after`, `deferred_s`; optional `trim_error`, `guard_degraded` |
| `pressure_abort_armed` | `:30714-30721` | `level`, `streak` |
| `pressure_abort_cleared` | `:30725-30727` | `level` |
| `dynamic_ceiling` | `:30988-30996` | `ceiling_bytes`, `bank_entries_evicted`, `bank_bytes_after` |
| `allocation_failure_shed` | `:25712-25742` | `action`, `bank_entries_evicted`, `bank_bytes_after`, optional `bank_error`, `guard_degraded`, `cache_cleared` |
| `resource_count_shed` | `:25756-25810` | `action`, `released_sessions` (sorted ids), `released_entries`, `released_bytes`, optional `release_error`, `release_error` partial receipt fields, `guard_degraded`, `bank_entries_after`, `bank_bytes_after`, `cache_cleared` |
| `prefill_admission_shed_error` | `:29171-29181` | `action`, `error`, `admitted_unchecked`, `guard_degraded` |
| `prefill_admission_shed` | `:29940-30607` | full admission receipt (see §5.6; includes `refused`, `refusal_reason`, `holders`, `retry_*`, `system_*`, `reclamation_steps`, etc.) |
| `prefill_admission_idle_temporaries` / `prefill_admission_pool_clear` / `prefill_admission_own_session_to_ssd` / `prefill_admission_idle_on_ssd` | `:29778-29936` | early-return receipts (`prompt_tokens`, `prefill_chunk_requested`, `prefill_chunk_tokens`, `reclamation_steps`, relevant step receipts) |
| `prefill_shed_before_abort` | `:26585-26598` | `action`, `pool_bytes`, `released_bytes`, `released_sessions`, `idle_temporaries_released_bytes`?, `pool_settle_s`?, `target_bytes`, `written_out_entries`, `write_out_s`, `own_session_released_bytes`, `own_session_released_entries`, `own_session_written_out_entries`, `vision_tower_released_bytes`, errors; `request_continued`, `reason_before` |
| `prefill_system_abort` | `:27193-27200` | full `tripped` payload (§6.1) |
| `prefill_grew_past_price` | `:26778-26787` | `action`, `grew_bytes`, `priced_growth_bytes`, `over_bytes`, `tokens_done`, `check` |
| `prefill_chunk_reserve_error` | `prefill_safety.py:447-456` | `action`, `error`, `guard_degraded` |
| `memory_refused_before_stream` | `:43290-43303` | `action`, `refusal_reason` (`system_memory_short_before_request`), `prompt_tokens`, `system_available_bytes`, `system_abort_floor_bytes`, engine breakdown (`allocator_pool_bytes`, `session_bank_bytes`, `queued_persistence_bytes`, `idle_vision_tower_bytes`, `idle_temporaries_bytes`), `system_memory` |
| `non_finite_logits` | `:25606-25616` | `action`, `request_id`, `session_id`, `detail`, `kv_attention`, `bank_entries_dropped` (non-memory path) |
| `answer_memory_stop` | `:48374-48381` | `action`, `request_id`, `reason` (`answer_capped_for_memory`), `requested_tokens`, `cap_tokens`, `completion_tokens` (conditional one-copy answer cap) |

Guard health `where` locations (cleared on a later clean run of that same
step): `allocation_failure_shed`, `resource_count_shed`, `prefill_system_check`,
`prefill_shed_before_abort`, `prefill_admission`,
`prefill_admission_idle_on_ssd`, `prefill_admission_reclamation`,
`prefill_chunk_reserve`, `dynamic_ceiling`, `pressure_trim`. Each error record
is `{where, error: repr(exc), ts: time.time()}`; `errors` increments
cumulatively and never resets; `last_error` stays after recovery; `degraded`
is sorted by `ts`; `degraded` entries are removed by key when that step next
succeeds. A failed `cache_cleared` in allocation/resource sheds or retrieval
unload failure does not set guard health.

### 8.4 Request observability / telemetry

`request_observability` (becomes `mtplx_stats`/log row; copied by
`_public_mtplx_stats` etc.) carries these memory keys when present:

| Key | Shape | Source |
|---|---|---|
| `prefill_admission_shed` | admission receipt (or early-return receipt) | `:47577-47578`, `:44886` |
| `prefill_wide_chunk` | `{wide_chunk_tokens, candidate_chunk_tokens, granted, granted_chunk_tokens, growth_bytes, decided_by}` or live-memory-gate receipt with `decided_by:"live_memory_gate"` | `prefill_safety.py:362-411`; `:47594-47595` |
| `prefill_width_steps` | `PrefillWidthSteps.receipt`: `{granted_chunk_tokens, rungs, chunks_by_width, step_downs, pool_empties, pool_empty_skips, pool_emptied_bytes, no_rung_fits}` | `prefill_safety.py:236-288`; `:47685-47687` |
| `answer_room` | receipt (`action:"answer_room"`, prompt/requested/window/answer rows, need/room/reclaimable/engine/after_prefill/line/limit bytes, optional `answer_token_cap` or `refused`) | `:28181-28201`; `:47633-47634` |
| `prefill_system_abort` | `tripped` payload | `:47958-47965`; `:44904-44906` |
| `prefill_shed_before_abort` | shed receipt | `:48045-48049` |
| `prefill_system_memory` | `_PrefillSystemGuard.trajectory()` | `:48050-48052` |
| `memory_stop` | `{reason:"answer_capped_for_memory", requested_tokens, cap_tokens, completion_tokens}` when answer capped | `:48355-48369` |
| `prefill_admission_shed_error` / `prefill_chunk_reserve_error` | error receipts via guard events (not necessarily observability) | `:29171`, `prefill_safety.py:447` |

Guard events also appear in the dashboard snapshot and, per
`commands/trace_record.py:28`, in trace records. `request_observability`
itself is merged into request stats; exact log schema is outside this slice.
Rust's native telemetry schema (`mtplx-telemetry`) currently has
`memory: {active_bytes, peak_bytes, vision_resident_bytes, caps}` and
`memory_plan`, plus `session_bank`; it has **no** cache bytes,
pressure/guard fields, events, `memory_guard` health, or per-request
observability fields like `prefill_admission_shed` / `prefill_system_abort` /
`prefill_system_memory`. If "telemetry" is required for parity, the native
schema needs version bump/extension; the README currently calls schema
version 2.

---

## 9. Plan-shaped default context window and `MTPLX_MEMORY_BUDGET`

* `--memory-budget` / `MTPLX_MEMORY_BUDGET` is parsed by `_parse_byte_limit`
  (`openai.py:2305-2312`); if set, `state.memory_budget_bytes` is stored and
  written back as plain bytes to `MTPLX_MEMORY_BUDGET` (`:5533-5540`). It is
  passed to `plan_memory(memory_budget_bytes=...)` and caps planning RAM:
  `planning_ram = min(total_ram, budget)`; a tighter budget also zeroes
  `effective_wired` for the plan (`memory_plan.py:1587-1690`). It scales the
  plan, context fit, bank budget, MLX cache limit default, host allowance
  planning RAM, and `_effective_prefill_ram_bytes` / prefill skip-clear RAM.
* Startup plan (`openai.py:6020-6227`): builds `_plan_inputs` from real RAM,
  weights, KV, QSA/MTP/block drafter, n-gram, etc.; runs `_fit_plan =
  _plan_memory(**_plan_inputs)` with no requested context; computes
  `_machine_fit = _machine_fit_for_default_window(_fit_plan)` = 0 unless plan
  available, else `max(0, plan.context_window_fit)` (a not-model-fitting plan
  carries the 4,096 floor). If plan unavailable, fit 0.
* `_select_backend_context_window` (`:5027-5058`):
  * default = backend's policy default (`laguna_ar`) else `model_max`;
  * if no explicit `requested > 0` and `fit > 0`:
    `default = min(default, fit)`;
  * result = `max(4096, min(model_max, requested if requested>0 else default))`.
  So order: explicit request > machine fit > backend default/model max;
  floor 4,096; model max clamps.
* `allow_swap` (`--allow-swap` or `MTPLX_ALLOW_SWAP=1`, `:5014-5024`) passes
  `machine_fit=0`, disabling the fit clamp; final plan still reports
  `context_overcommitted` and startup warns. A model that does not fit and
  `allow_swap=False` gets the floor (`context_window_fit = 4096`).
* After selecting the window, it writes `MTPLX_CONTEXT_WINDOW_TOKENS`; then
  re-runs the plan with `requested_context = resolved` when explicit or
  allow_swap (else None), so `context_overcommitted` and machine-bound notes
  describe the served window (`:6214-6227`).
* `_validate_backend_context_memory_budget` is Laguna-only (`:4946-4972`);
  out of scope for Qwen4.
* `_default_mlx_cache_limit_bytes` (`:2384-2439`): RAM tiers and
  memory-budget tiers; e.g. ≤16 GiB → 128 MiB, ≤24 → 256 MiB, ≤36 → 512 MiB;
  otherwise budget/8 clamped [1 GiB, 8 GiB], or RAM tiers 4/6/8 GiB at
  ≤72/≤100/>100 GiB; bounded by explicit limit//12 with 128 MiB floor.
  This is cache policy rather than admission, but belongs to the same budget
  picture.
* Plan's `context_window_fit` formula (`memory_plan.py:1750-1790`):
  `per_token = lanes*(kv_effective + aux + mtp_fit) + transient + kv_copy`;
  `kv_budget = usable - shared_resident - fixed_slot_costs - runtime_transients
  - BANK_FLOOR_BYTES`; `fit_raw = align_down(max(0,kv_budget)//per_token)`;
  optional turn-reserve fit; tight-machine rule can raise fit; if
  `fit_raw < 4096`, `model_fits=False` and fit_raw=4096;
  `context_fit = min(fit_raw, model_cap)`; `machine_bound = fit_raw <
  model_cap`; resolved = requested if given else context_fit; overcommitted =
  requested > fit_raw.
* `MTPLX_MEMORY_LIMIT_BYTES` and `"max"`: `_resolve_memory_limit_env` resolves
  `max` to `memory_plan.max_engine_bytes(total)` and writes the byte count
  back; `_apply_metal_memory_caps` chooses `memory_limit_source = "env"` vs
  `"default"` vs `"resident_floor"`, with resident-floor family lifting
  (`:4737-4764`). The plan receives `usable_bytes_override` (actual limit) and
  `usable_bytes_explicit` so an explicit limit is the budget both ways, while
  a tighter `--memory-budget` still uses the planning-RAM formula
  (`memory_plan.py:1700-1735`). Host allowance's limit clamp depends on
  `memory_limit_source == "env"`.
* **Rust gaps:** `mtplx-engine/src/memory_plan.rs` already mirrors the plan
  arithmetic and `context_window_fit`/`resolved` fields, but the server's
  context window is `MTPLX_CONTEXT_LIMIT` or `DEFAULT_CONTEXT_LIMIT = 32768`
  (`mtplx-engine/src/lib.rs:236-259`, `server/info.rs:55-70`), not selected
  from the plan fit. There is no `--memory-budget`, no `--allow-swap` (server
  snapshot/health hardcode `allow_swap: false`), and no `MTPLX_MEMORY_LIMIT_BYTES`
  "max" resolution in the Rust server (engine `memory.rs` reads limit/env for
  caps; verify exact parity when adding the server flags). This is a
  first-order gap for plan parity; the memory_plan README section itself
  notes admission and `MTPLX_MEMORY_BUDGET` as a server flag remain separate.

---

## 10. Session-bank shrink, eviction and persistence cancellation

Used by the guard loop, admission, per-chunk shed and allocation/resource
sheds. Python implementation: `session_bank.py`, `engine_session.py:2888-2978`.

### 10.1 Budget and dynamic ceiling

* `total_nbytes` sums `held_nbytes` (not `nbytes`) over entries; a live-ref
  lease counts its held bytes (fix #456) (`:2276-2290`).
* `effective_max_bytes()` (`:2387-2405`): `min(max_bytes,
  dynamic_ceiling_fn())`, floor 1; a failing ceiling read increments
  `dynamic_ceiling_errors` and returns static `max_bytes`;
  `last_dynamic_ceiling_bytes` stores the last successful ceiling. These two
  fields ride `to_dict()` (`:5415-5416`).
* Dynamic ceiling function (`engine_session.py:2237-2265`): active memory -
  weights - bank bytes = working set; `transient_reserve_bytes(peak, active,
  play)`; `bank_dynamic_ceiling(plan, max(0, working), transient_bytes=reserve)`.
* `touch_sessions` stamps the active pin (TTL default 600 s,
  `MTPLX_SESSION_BANK_ACTIVE_PIN_TTL_S`); `_active_session_ids` returns sessions
  touched within TTL. `protect_active=True` excludes these sessions from
  candidates; without it they sort last (real pressure takes last, not never).

### 10.2 `shrink_to_bytes` (`:6847-6947`)

Signature: `(target_bytes, reason="memory_pressure", protect_active=False,
protect_keys=None, protect_session_ids=None, cancel_queued_persistence=True)
-> int evicted`. Behavior:
* `target = max(0, target)`;
* loop while entries and `total_nbytes > target`:
  * candidates exclude keys in `protect_keys`, sessions in
    `protect_session_ids`, and (if `protect_active`) active sessions;
  * victim = min by `(session_id in active, *_entry_pinned_priority(entry,
    refcounts), last_access_s, -held_nbytes, created_at_s)`; pinned boundary
    priority protects pinned system+tools boundaries while unpinned entries
    exist; active sessions last;
  * `_evict_entry(victim, reason=reason,
    cancel_queued_persistence=cancel_queued_persistence)`;
  * if evicted count didn't shrink, stop defensively.
* A cancel failure (`QueuedPersistenceCancelError`) does not stop giving
  memory back; it is re-raised at the end with `receipt = evicted`.
* `protect_active=True` leaves active sessions' entries (may stay above
  target); use for dynamic ceiling; pressure trims protect in-flight sessions
  via `protect_session_ids` (so real pressure never takes a generating
  session's state) and use take-anything order otherwise.
* `_evict_entry` (`:8506-8570`): sets `eviction_reason`, syncs hits, captures
  `held_nbytes` before releasing, removes from entries, releases live refs
  unless an SSD writer is active (deferred release), cancels queued
  persistence for this entry if requested, releases evicted payload (unless
  cancel failed), appends an eviction_log record with reason, session_id,
  prefix_len, token_hash, nbytes, held_nbytes, live_ref_only, last_access_s,
  persistence_cancelled, session_active, optional cancel error; raises
  `QueuedPersistenceCancelError` after logging if cancel failed.
* `clear(session_id)` (`:5374-5401`) drops entries/live refs and session hits;
  `clear()` all entries; not a memory-pressure trim.

### 10.3 Whole-session release (`release_sessions`, `:8045-8364`)

Signature includes `target_bytes`, `keep_session_ids`, `only_session_ids`,
`protect_tokens`, `restore_identity`, `hold_session` callback,
`reason="idle_session_release"`, `protect_keys`, `write_out_before_release`,
`write_out_max_s`, `durable_only=False`, `max_session_bytes=None`.
* Computes restore plan `protected_keys` from `protect_tokens` + identity,
  plus `protect_keys`.
* Groups entries by session (or `anon:token_hash`), excluding kept sessions
  and (if only) sessions outside `only`. Adds queued holders for entries out
  of RAM whose arrays are still held by queued jobs (not in protected_keys).
* `durable` per entry = cold tier `is_published(entry)`.
* Order groups by `(not all_durable, last_access_s)`: wholly published
  sessions first (LRU), then unpublished; a group with queued holders is
  treated as not durable. `durable_only=True` stops before the first session
  with anything not published (nothing is dropped).
* For each group until target bytes:
  * optionally `hold_session(session_id)`: `EngineSessionManager.release_idle_sessions`
    takes the session's generation slot (`begin_release_hold`) without
    waiting; busy → skip. In `EngineSessionManager.release_idle_sessions`
    (`engine_session.py:2888-2978`): adds current in-flight session ids to
    kept; if `durable_only` and pending postcommit, skip; else if pending
    postcommit, abort it (records `postcommits_aborted`); receipt includes
    `postcommits_aborted`, `kept_sessions`.
  * If `max_session_bytes` and session held bytes exceed it, skip.
  * If `write_out_before_release`: for entries awaiting a queued write, calls
    `_write_out_before_release` synchronously on caller thread, bounded by
    `RELEASE_WRITE_OUT_MAX_S` deadline (one deadline per release); successful
    spill marks durable and counts `written_out_entries`/`write_out_s`.
  * Evicts every RAM entry of the group and drops/cancels queued jobs; keeps
    track of `on_ssd_entries`, `dropped_entries`, `leases`, `live_cache_refs`,
    `longest_prefix_tokens`, `kept_restore_sources`, `queued_persistence_*`.
  * If the group had entries not on SSD, their state is lost unless
    write-out succeeded; cancellation of queued persistence is counted, and
    failures collected as `QueuedPersistenceCancelError` (receipt includes
    what left and `persistence_cancel_failures`; re-raised at end).
* Post-pass re-files queued writes for kept same-session entries whose jobs
  were coalesced away (`persistence_redispatched`), clears activity pins for
  released sessions with no remaining entries.
* Receipt fields: `sessions` (sorted by held bytes desc; rows with
  session_id, entries, held_bytes, on_ssd_entries, dropped_entries, leases,
  live_cache_refs, longest_prefix_tokens, kept_restore_sources,
  queued_persistence_entries/bytes, written_out_entries, etc.), `entries`,
  `queued_persistence_entries`, `queued_persistence_bytes`, `held_bytes`
  (released minus still-held queued), `queued_persistence_still_held_bytes`,
  `dropped_entries`, `written_out_entries`, `write_out_s`,
  `persistence_cancelled`, `persistence_redispatched`,
  `protected_restore_source_tokens`, `protected_restore_sources`,
  `skipped_busy_sessions`, `kept_sessions`, optional
  `persistence_cancel_failures`.
* `EngineSessionManager.release_idle_sessions` wraps it with generation-slot
  holds and postcommit aborts; `durable_only` and `max_session_bytes` are
  passed through.

### 10.4 Admission-specific moves and releases

* `same_conversation_entries(session_id, prompt_tokens)` (`:7204-7257`):
  session's entries in RAM or queued-holders, with `shared_prefix_len >
  0` and `2*shared >= length` (at least half of the entry's tokens);
  rows `{key, tokens, shared_tokens, held_bytes, resident, durable,
  ssd_write_pending}`.
* `move_durable_entries_to_ssd(keys, reason)` (`:7419-7437`): for each key,
  only if `entry_is_durable`; evict with `cancel_queued_persistence=False`;
  returns `{entries, held_bytes, longest_prefix_tokens}`. A non-durable entry
  stays and its write is not cancelled.
* `release_entries_no_disk_can_take(keys, reason)` (`:7439-7463`): for each
  key, if not durable and not persistence-pending, evict with no cancel;
  returns same shape.
* `release_entries_by_keys(keys, keep_session_ids, reason,
  write_out_before_release=False)` (`:7486-7540`): last-resort restore-source
  release; excludes kept sessions; optionally writes out entries awaiting a
  queued write within `RELEASE_WRITE_OUT_MAX_S` common deadline; then evicts
  with cancel; returns `{entries, held_bytes, written_out,
  longest_prefix_tokens}`.
* `queued_persistence_bytes` (`:7946-7948`) sums `queued_persistence()` rows
  (entries out of RAM held by queued jobs, using held/oversized/nbytes).
* `cancel_queued_persistence(target_bytes=None, keep_session_ids=(),
  reason)` (`:7950-8029`): chooses queued holders not in kept sessions, LRU
  first, until `target_bytes` planned (all for None); cancels via
  `_cancel_queued_persistence`; entries whose job could not be cancelled stay
  counted; frees payloads of let-go entries; result `{entries, held_bytes,
  persistence_cancelled, keys, sessions[:16], optional
  persistence_cancel_failures}`; raises `QueuedPersistenceCancelError` with
  receipt on failure.
* `_write_out_before_release` (`:7325-7417`): streams via
  `cold_tier.spill_entry` one tensor at a time, bounded by deadline; handles
  live-ref-only leases (derives lazy COW snapshot and replaces entry), marks
  durable; records eviction_log `reason:"release_write_out"` with outcome
  written/deadline/error/refused; returns stored bool.
* `shrink_for_admission(target_bytes, protect_tokens, reason,
  protect_keys, protect_session_ids)` (`:8366-8504`):
  * phase 1 walks non-terminal entries (not the highest `prefix_len` per
    session), excluding protected keys, busy sessions, entries with
    `cache_ref` or `live_ref_only`; victim order pinned priority, LRU,
    larger bytes, older created.
  * phase 2 only if still above target: takes remaining evictable entries
    (including `live_ref_only` leases — leases of idle sessions pin caches no
    running request reads), excluding busy sessions/protected keys; active
    sessions last. Both phases cancel queued persistence; returns
    `(non_terminal_evicted, terminal_evicted)`; raises
    `QueuedPersistenceCancelError` with tuple receipt if any cancellation
    failed.
* `held_by_session()` (`:7542-7567`): rows per session (or anon) with
  `session_id`, `entries`, `held_bytes`, `leases`, `live_cache_refs`,
  `longest_prefix_tokens`, sorted by held bytes desc; feeds 507 holders and
  receipt `held_because`.
* `restore_plan` (`:6949-7109`): restore lanes exact prefix, near-prefix
  block/continuation with identity gates and recurrent boundaries; returns
  `keys` (at most two protected entries), `reuse_tokens`, `source`, `mode`.
  `reclaimable_nbytes` (`:7126-7148`) sums held bytes excluding kept sessions
  and restore-protected keys.
* `_session_bank_held_bytes_for_session` (`openai.py:25300-25316`) sums
  `held_by_session` rows for one session; used for observability/usage.
* Persistence cancellation failure class: `QueuedPersistenceCancelError` in
  `session_bank.py` (receipt attached; callers keep partial receipts and
  report guard degraded).

### 10.5 Mapping ledger — bank semantics

| Python symbol | Python lines | Intended Rust location | Status |
|---|---|---|---|
| `SessionBank.shrink_to_bytes` | `session_bank.py:6847-6947` | `mtplx-bank::Index::trim_to_bytes` + `mtplx-engine::Bank::trim_to_bytes` | **in progress** — LRU target trim + in-flight protect + SSD queue cancel present; missing active-pin ordering, pinned-boundary priority, `protect_keys`, cause receipts/log |
| `SessionBank._evict_entry` | `:8506-8570` | bank index/engine eviction | **partial** — drops payload + cancels cold queue; no eviction log/return receipt by reason; no live-ref/lease handling |
| `SessionBank.effective_max_bytes`, dynamic ceiling, `touch_sessions` | `:2387-2417`, `engine_session.py:2237-2265`, `memory_plan.py:2002-2042` | engine bank budget + memory plan | **missing** — no `dynamic_ceiling_fn`, no active pins, no dynamic ceiling |
| `SessionBank.release_sessions` + `EngineSessionManager.release_idle_sessions` | `session_bank.py:8045-8364`, `engine_session.py:2888-2978` | engine `BankCommand::ReleaseSessions` / engine_session equivalent | **missing** — no whole-session release, durable-only/max-session/write-out/postcommit abort ownership |
| `move_durable_entries_to_ssd`, `release_entries_no_disk_can_take`, `release_entries_by_keys` | `:7419-7540` | bank commands | **missing** |
| `cancel_queued_persistence`, queued bytes, `_queued_holders` | `:7896-8029` | bank/SSD tier | **missing** (SSD cancel for evicted entries exists inside trim; no dedicated command/receipt) |
| `same_conversation_entries`, `session_entry_keys`, `reclaimable_nbytes`, `entries_held_bytes` | `:7126-7257,7465-7484` | engine bank/tests + admission | **missing** |
| `shrink_for_admission` two-phase chain walk | `:8366-8504` | bank index/engine + bank command | **missing** |
| `restore_plan`, `restore_source_keys`, `held_by_session`, `total_nbytes`/`lease_nbytes` | `:6949-7116,7542-7567,2276-2303` | engine bank report + restore planner | **partial** — Rust bank has `lookup`/`restore` and a report; no restore_plan/protection or lease accounting; `admin.rs` hardcodes `lease_nbytes: 0`, `effective_max_bytes: report.limits.max_bytes` |
| `SessionBank.to_dict`, dynamic fields, eviction log | `:5412-...` | `server/admin.rs` `session_bank()` | **partial** — admin builds keys but `effective_max_bytes` uses static max, `lease_nbytes=0`, `eviction_log: []`; no dynamic_ceiling fields/queued persistence rows |

**Interface needed from the bank trim work** (for later admission/guard
rounds):
* A command to trim to a target with `protect_sessions`, plus
  `protect_keys` (restore source keys and kept same-conversation keys), and a
  reason enum covering at least `memory_pressure_warning`,
  `memory_pressure_critical`, `allocation_failure`, `resource_count_failure`,
  `dynamic_ceiling`, `prefill_admission`, `prefill_admission_chain`,
  `prefill_shed_before_abort`, `prefill_admission_restore_source`,
  `prefill_admission_own_session_to_ssd`, `prefill_admission_moved_to_ssd`,
  `prefill_admission_released_no_ssd`.
* Whole-session release with `only_session_ids`, `protect_tokens`,
  `protect_keys`, `durable_only`, `max_session_bytes`,
  `write_out_before_release`, `reason`, and ownership/postcommit hooks;
  receipts must carry per-session rows and persistence cancellation counts.
* Durable move / no-disk release / queued persistence cancel commands and
  receipts; queued-holder accounting in bank report/health.
* `effective_max_bytes` (dynamic ceiling) and active-pin protection/ordering;
  expose in `BankReport`/`effective_max_bytes` rather than static
  `max_bytes`.
* A receipt/eviction log so guard events and `/health` can mirror Python's
  fields; the current `Trim` receipt covers entries/bytes/protected/SSD
  cancels, which is a good base.

---

## 11. Prioritized, dependency-aware porting checklist

Order matters: the guard loop and admission both depend on the probe, floors
and footprint helpers; the admission depends on bank commands; the guard loop
depends on the bank trim and an abort channel to the engine.

**P0 — foundations (mostly present, wire and verify):**
1. `mtplx-thermal/src/system_memory.rs`: finish tests against
   `memory-guard-vectors.json`; make `starved_free_bytes` injectable for tests
   or verify on hosts where it equals `65,536,000`; audit `parse_bytes`
   /`read_system_memory` edge cases (total=0 vs Python divide-by-zero); keep
   `*_with(env)` helpers for tests.
2. `mtplx-thermal/src/os_memory.rs`: add tests for `phys_footprint_bytes`
   failure/None paths; verify 296-byte ABI check under `libc`.
3. `mtplx-server/src/memory_footprint.rs`: decide the invalid-env contract
   (raise/guard-degrade vs fallback); add `planning_ram_bytes` helper taking
   `min(RAM, memory_budget)` and `memory_limit_source`; wire
   `memory_attribution` into `/v1/mtplx/snapshot` `mem` and add cache bytes.
4. Wire `memory_guard::PressureState` fields into snapshot/health/native
   telemetry with exact Python names and nullability; keep `allow_swap` false
   until implemented or omit if matching Python when false.

**P1 — guard loop (needs P0 + bank trim + engine hooks):**
5. Add `_memory_pressure_loop` equivalent: a background task on the server's
   async runtime (or dedicated thread) that ticks every 10 s/2 s, reads
   macOS + allocator + system levels, selects source using `combine_pressure`,
   publishes readings, computes `abort_level` via `system_abort_level`,
   runs `touch_sessions` and dynamic ceiling trim, reads busy signals,
   updates the sustained abort tracker, calls `MemoryPressureGuard.decide`,
   issues pressure trim (`memory_pressure_warning` target
   `min(total, max_bytes)//2`, `memory_pressure_critical` target 0, protect
   in-flight), unloads retrieval at CRITICAL, clears cache only if evicted or
   CRITICAL, records `pressure_trim`, and sleeps according to system level.
   Swallow tick errors and reset the next interval as Python does.
6. Implement `allocator_pressure_level` (0.97/1.02 with footprint floor) and
   `engine_busy_signal` / `in_flight_session_ids` from server telemetry and
   engine state; add tests with injected stats/footprint (vectors).
7. Implement `_note_critical_pressure_tick` state/event with a shared abort
   flag; verify against tracker vectors. Wire the flag to the engine
   scheduler/lane cancel check (prefill chunks + block-drafter decode rounds
   + postcommit/queued paths) with Python's exception priorities.
8. Fix `round_tenth` to match Python `round(x, 1)` (probes in vectors).

**P2 — bank semantics for pressure and admission (bank-trim work):**
9. Extend `Index::trim_to_bytes`/`Bank::trim_to_bytes` with `protect_keys`,
   active-pin ordering, pinned-boundary priority, eviction log and full
   receipts; add `effective_max_bytes`/dynamic ceiling.
10. Add `ReleaseSessions`, `MoveDurableEntriesToSsd`,
    `ReleaseEntriesNoDiskCanTake`, `ReleaseEntriesByKeys`,
    `CancelQueuedPersistence`, `ShrinkForAdmission`-like commands (or a
    single staged bank command) with protection sets and receipts; implement
    `same_conversation_entries`/restore-plan protection data the admission can
    query. Surface `queued_persistence_bytes`, `lease_nbytes`, held-by-session
    rows and eviction log in bank report.
11. Define the bank↔admission interface: admission needs before/after
    measures, per-step evictions, restore keys and protected rows; each step
    re-measures allocator + system reading and re-plans restore.

**P3 — prefill admission and per-chunk guard:**
12. Port the lossless Qwen4 subset first: `_admission_geometry`
    (plus dense/QSA scratch and forward bill), `_prefill_forward_bill`,
    layout, width ladder (`prefill_forward_widths` / wide rungs), restore
    copy predicate, `_admission_growth` (three moments), cheap worst case,
    `shed_deficit` / `refusal_deficit`, widths/narrowing/capping, cheapest
    and same-cost-wider. Quantized KV / one-copy / rented-leased paths can
    stay guarded as unsupported if the port does not serve them.
13. Port the reclamation ladder in exact order (steps 0/1/1b/2/2b/4/5/6/7/8/9/10/11),
    with pool clears, restore re-planning, keep/same-conversation
    protections, receipts and guard health; add `_prefill_admission_refusal`
    507 shape.
14. Port `_reject_memory_short_before_stream` (pre-stream 507) and
    `_reject_prompt_over_context` (400/507 plan-fit checks); wire into all
    request routes before a stream opens.
15. Port `_PrefillSystemGuard` (throttle 0.2 s, reserve/after-forward,
    engine line with footprint floor, death signature/runaway/full/abort
    lines, settle wait, shed-once ladder, trajectory, tripped payload) and
    call it from the engine's prefill chunk boundary (and block-drafter decode
    rounds). Use the admission's `pricing.growth` reserve; fall back to widest
    forward if admission is off/failed. Map aborts to the exact 507.
16. Port per-chunk width steps (`PrefillWidthSteps`) and wide-chunk settlement
    if the Qwen4 wide lane is served; otherwise document as inactive.
17. `_answer_room` only if the one-copy fixed-M4 lane is served; otherwise
    keep it documented and inert.

**P4 — 507, failure sheds, context window and env surface:**
18. Error classification (`is_allocation_failure` / resource count) in engine
    error path; `allocation_failure_shed` (halve `effective_max_bytes`, protect
    in-flight, clear cache) and `resource_count_shed` (release idle sessions
    first; fallback trim to 0); exact 507 messages/detail/memory payloads for
    streaming and non-streaming handlers; guard health entries.
19. Implement `MTPLX_MEMORY_BUDGET` / `--memory-budget`, `allow_swap` /
    `--allow-swap` / `MTPLX_ALLOW_SWAP`, `MTPLX_MEMORY_LIMIT_BYTES` "max"
    resolution and context-window selection from plan `context_window_fit`
    (explicit > fit > model max, ≥4096); re-plan against resolved window;
    expose `context_window_resolved`, `context_overcommitted`,
    `context_machine_bound`, `allow_swap` and notes.
20. Add `MTPLX_MEMORY_PRESSURE_GUARD`, admission env gates, `MTPLX_MEMORY_BUDGET`,
    etc. tests; make guard loop start toggled only at startup as Python.
21. Add native telemetry/snapshot fields for pressure, guard events/health,
    allocator/system/footprint and admission observability; bump schema if
    the typed snapshot shape changes.

### Test strategy

* **Pure vector gates:** load `memory-guard-vectors.json` in
  `cargo test` unit suites for `system_memory`, `memory_guard`,
  `memory_footprint` and bank trim. The guard sequence vectors are exact
  (bool + full state after every call); the system vectors cover every
  boundary and env override. Start with the 124 guard decisions, 101 floor
  vectors, 17 pressure-level vectors and 26 credit vectors.
* **Property checks against Python:** for random synthetic readings, compare
  Rust floor/level/detector/credit/shortfall outputs to a small Python oracle
  over a fixed seeded corpus; especially test sub-48 GiB quadratic floors,
  48 GiB cut, wired growth, and all strict inequalities.
* **Guard-loop integration:** with injected macOS/allocator/system readings
  and synthetic bank, verify source selection, 2 s/10 s cadence, dynamic
  ceiling threshold `+256 MiB`, warning target `min(total, max_bytes)//2`,
  critical target 0, event order/ring, health clearing, and exception reset.
  Use the tracker vectors for arm/clear.
* **Admission tests:** synthetic geometry/widths/prices; mock bank commands
  recording call order; assert ladder order, protections (in-flight, restore
  keys, kept conversation rows), no-op cheap path skips bank probing, width
  narrowing/capping, same-cost-wider conditions, refusal reason/retry verdict
  and 507 payload. Re-run with `allow_swap` and admission disabled.
* **Per-chunk guard tests:** synthetic stats/system readings/window; assert
  precedence, 0.2 s throttle, reserve switching after prefill done, one-shot
  shed and re-evaluation, episode restart on runaway, footprint settle
  timeout behavior, `prefill_grew_past_price` threshold >2 GiB, and 507
  messages. Test engine-limit vs Mac-line paths and the `allow_swap` bypass.
* **Request-path tests:** pre-stream refusal before stream opens (event +
  507), plan overcommit 400/507, allocation/resource-count 507 in all
  routes, sustained abort during prefill and block-drafter decode, postcommit
  checks, and no 500 leaking internal tracebacks.
* **Bank tests:** trim order/tie-breaks/protection/receipts; queued write
  cancellation; durable move/no-disk release; whole-session release ordering,
  ownership holds, postcommit abort, write-out; dynamic ceiling; active pins.
* **End-to-end regression:** on a synthetic/mock runtime or a rehearsal
  (`MTPLX_SYSTEM_MEMORY_REHEARSAL_AVAILABLE_BYTES`) verify `/health`,
  `/v1/mtplx/snapshot`, SSE snapshot, guard events and request stats match
  Python's key names/types; run the existing parity windows without loading a
  second model (one model at a time, lock discipline as README says).

### Open questions for the lead

1. **Scope of the Rust port's memory stack:** the current port serves the
   lossless Qwen4 path. Are Inkling 2 Mini–specific paths (one-copy answer
   room, streams reservation, idle vision tower, per-session write-out,
   prompt scoring) in scope, or documented inert? For Qwen4, `one_copy_store`
   may be inactive unless fixed-M4 verifier is served; verify before porting
   `_answer_room` / one-copy pricing.
2. **Invalid `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES`:** Python raises
   `ValueError` from `_parse_byte_limit` inside `_host_memory_allowance_bytes`,
   which on the guard loop is swallowed and resets the tick interval; on
   admission it triggers fail-open `guard_degraded`. The in-progress Rust
   footprint port falls back to the seat formula. Should Rust match Python's
   raise (so degraded health/events match) or intentionally improve? This
   needs a decision and a test.
3. **`round_tenth`:** fix to Python `round(x,1)` semantics; confirm whether
   receipts should replicate Python's float formatting exactly or use a
   documented equivalent.
4. **`starved_free_bytes` injection:** current Rust detector/credit functions
   call the cached host value; vectors assume 65,536,000. Do we add a test
   injection hook (preferred) or make tests pin the host value?
5. **Context default / budget flags:** should `MTPLX_MEMORY_BUDGET`,
   `--memory-budget`, `--allow-swap` and plan-shaped context be included in
   this round? Current Rust `DEFAULT_CONTEXT_LIMIT=32768` and no allow-swap
   diverges from Python; memory_plan is already ported and exposes the fit.
6. **`MemoryMetadata`/native telemetry schema:** adding pressure/guard fields
   changes the schema; confirm the version bump and consumer (dashboard)
   compatibility. The README notes schema 2 and a dashboard branch.
7. **Unparseable/invalid `_parse_bytes` vs `_parse_byte_limit`:** audit any
   other env parsers in the port (`memory.rs::parse_size` vs Python
   `memory_plan.parse_memory_limit_bytes` vs `_parse_byte_limit` vs
   `system_memory._parse_bytes`) and pin which one each variable uses.
8. **Engine abort channel for sustained critical:** what is the cleanest
   path for the guard loop's shared abort event to reach engine scheduler
   steps and block-drafter decode rounds without killing the daemon or
   cancelling unrelated requests? Python cancels the current prefill via
   `PostcommitAbort` and the request error path; the Rust engine currently
   exposes `Request.cancelled` and has no global abort hook. This is a
   prerequisite for step 7/15.
9. **Bank command ownership and ordering:** admission runs under the
   generation lock in Python; Rust bank commands execute on the engine thread
   (`handle.rs` bank_command). If admission runs on a request worker, the
   bank-trim/move/release commands and re-measures need a consistent
   snapshot/ordering contract (and protection of the incoming request's own
   restore source) to avoid evicting state the request is about to restore.
   The in-progress trim takes a snapshot of running sessions' ids; confirm
   that includes a request currently in admission/queued but not yet in
   `running`.
10. **`MTPLX_MEMORY_LIMIT_BYTES=max`:** Python resolves and writes back the
    env before any reader; Rust engine cap code should resolve before
    planning, and host allowance should see `source="env"`.
11. **Telemetry event ring length:** `/v1/mtplx/snapshot` and SSE use last 8
    of 16; `/health` only health. Confirm whether the Rust dashboard expects
    the same 8 vs 16 split; the in-progress `memory_guard.rs` implements it.
12. **`_memory_pressure_loop` exception logging:** Python swallows tick
    exceptions silently and only resets cadence; should Rust mirror exactly
    (no console/log) or log at debug? For parity of observable state, mirror
    Python; logging is an additive decision.

---

## 12. Source map (line references used throughout)

**`system_memory.py`:** constants `54-180`; `SystemMemory` `183-239`;
`system_memory_guard_enabled` `242-244`; host port `254-267`; `_sysctl_int`
`270-276`; `starved_free_bytes` `279-297`; vm statistics struct/read
`300-369`; swap `372-380`; supply `383-394`; `_read_kernel` `397-421`;
`_parse_bytes` `429-447`; `read_system_memory` `450-484`;
`system_memory_floors` `487-526`; `crash_guard_floors` `529-549`;
`reading_floors` `552-555`; `admission_floors` `558-577`; `_grew_fast`
`580-584`; `thrashing_base` `587-647`; runaway thresholds/functions
`650-671`; `CompressorEpisode` `674-723`; `compressor_full_bytes`/`full`
`726-784`; `memory_thrashing` `787-793`; `ReadingWindow` `796-819`;
`system_pressure_level` `822-837`; `reclaimable_inactive_credit_bytes`
`840-904`; `effective_admission_available_bytes` `907-917`;
`admission_shortfall_bytes` `920-950`.

**`os_memory.py`:** module doc `1-23`; `RUSAGE_INFO_V4` struct `34-90`;
`_load_libproc` `95-116`; `phys_footprint_bytes` `119-139`.

**`server/openai.py`:** imports/system memory aliases `199-212`;
`_parse_byte_limit` `2251-2282`; `_total_ram_bytes` `2288-2302`;
`_memory_budget_bytes` `2305-2312`; `_resolve_memory_limit_env` `2324-2346`;
`_default_mlx_cache_limit_bytes` `2384-2439`; `_mlx_memory_stats_live`
`23245-23268`; `_memory_attribution` `23271-23320`; `_apply_metal_memory_caps`
`4653-4809`; `_allow_swap_enabled` `5014-5024`;
`_select_backend_context_window` `5027-5058`;
`_machine_fit_for_default_window` `5061-5075`; state init plan/context
`6020-6250`; startup guard tasks `53945-53990`; `/health` `54227-...`;
snapshot `25447-25529`; pressure level/guard toggle `25532-25560`;
`_non_finite_logits_failure` `25567-25621`; `_record_guard_event`
`25624-25634`; allocator reading failure/health `25637-25703`;
allocation/resource sheds `25706-25810`; 507 helpers `25813-25882`; retry
sentences/text helpers `25885-25999`; refusal `26002-26128`; prefill guard
constants/release settle/helpers `26147-26396`; `_PrefillSystemGuard`
`26399-27026`; forward bill/reserve/after-plan `27029-27184`; abort exception
`27187-27307`; host allowance/footprint `27339-27450`; admission toggles/
pressure `27453-27473`; geometry/scratch/growth `27500-28670`; live prefix/
in-flight/merge/holders/retry/kept/move/release/kept-retry `28673-29047`;
`_prefill_admission_shed` `29050-29182`; widths/run admission `29185-30608`;
allocator pressure/busy/abort/guard/loop `30611-31130`; plan-fit request
checks `43106-43322`; allocator/batch admission checks `43876-44006`; native
cohort `44866-44922`; request path admission/guard/abort/observability
`47546-48052`; memory stop `48355-48386`; streaming error mapping
`59094-59098`; completions mapping `62058-62062`; unhandled exception mapping
`62717-62738`.

**`server/prefill_safety.py`:** prompt scoring widths/growth `11-101`; width
steps `104-144`; skip cache clear `147-206`; `PrefillWidthSteps` `209-317`;
make width steps `320-359`; settle wide chunk `362-411`;
`make_prefill_system_guard` `414-468`; `score_prompt_with_memory_policy`
`471-533`.

**`session_bank.py`:** totals/leases/config `2273-2303`; effective max/
touch `2387-2417`; `put` `2486-...`; `clear` `5374-5401`; `to_dict`
`5412-...`; `shrink_to_bytes` `6847-6947`; `restore_plan` `6949-7109`;
`reclaimable_nbytes` `7126-7148`; `session_entry_keys` `7159-7168`;
`session_coverage_tokens` `7170-7202`; `same_conversation_entries`
`7204-7257`; `_release_evicted_entry_payload` `7279-7304`;
`_write_out_before_release` `7325-7417`; `move_durable_entries_to_ssd`
`7419-7437`; `release_entries_no_disk_can_take` `7439-7463`;
`entries_held_bytes` `7465-7484`; `release_entries_by_keys` `7486-7540`;
`held_by_session` `7542-7567`; queued/pending/cancel `7896-8029`;
`release_sessions` `8045-8364`; `shrink_for_admission` `8366-8504`;
`_evict_entry` `8506-8570`.

**`engine_session.py`:** dynamic ceiling wiring `2218-2265`;
`release_idle_sessions` `2888-2978`; `evict_stale`/`clear_*`/`quiesce`
`2980-3100`.

**`errors.py`:** allocation markers `71-82`; `is_allocation_failure`
`84-106`; `is_resource_count_failure` `109-127`.

**`generation.py`:** `qwen4_wide_prefill_rungs` `1396-1417`;
`prefill_forward_widths` `3145-3172`; `prefill_cache_layout` `3175-3183`;
`_memory_budget_env_bytes` `3189-3207`; store-on-prefill helpers
`9565-9578`; `_check_postcommit_abort` `6676-6678`; prefill loop abort
checks `13117, 13279, 13426, 13459, 13470, 14077, 14164`; decode checks in
`block_draft/serve_loop.py` ~`8462`, ~`9000`.

**Rust snapshot symbols:** `mtplx-engine/src/memory_plan.rs` (plan
`327`, `plan_pack` `346`, `MemoryPlan` fields `61-141`, bank budgets
`577-622`); `mtplx-engine/src/memory.rs` (`usable_engine_bytes` `56`,
`MemoryCaps` `146`, `apply` `393`); `mtplx-bank/src/index.rs` (`IndexConfig`
`268`, `from_vars_with_memory_plan` `322`, `insert` `624`, `trim_to_bytes`
uncommitted ~`735`); `mtplx-engine/src/bank.rs` (`BankStats` `163`,
`BankTrimReason` ~`187`, `Bank::trim_to_bytes` ~`603`, `Bank::commit` `481`);
`mtplx-engine/src/handle.rs` (`EngineStatus` ~`130-225`, `BankCommand`
`229-252`, `BankAnswer` `257-322`, bank command handling ~`1231-1335`);
`mtplx-server/src/memory_guard.rs` (uncommitted: `MemoryPressureGuard` `58-163`,
`combine_pressure` `193`, `guard_interval_s` `217`, `system_abort_level` `236`,
`PressureState` `354-466`); `mtplx-server/src/memory_footprint.rs`
(uncommitted: allowance `68`, parser `115`, footprint `173`, attribution
`238`); `mtplx-thermal/src/system_memory.rs` (uncommitted: `SystemMemory`
`118`, `to_json` `205`, `read_system_memory` `557`, `pressure_level` `608`,
`starved_free_bytes` `623`, floors `651-778`, detectors `782-1190`,
`ReadingWindow` `1086`, credit/shortfall `1189-1300`);
`mtplx-thermal/src/os_memory.rs` (uncommitted); `mtplx-server/src/info.rs`
(`memory` `654`, `memory_plan_typed` `670`, health `703`, snapshot `1070`);
`mtplx-server/src/admin.rs` (bank/session JSON); `mtplx-server/src/backend.rs`
(fake bank trim); `mtplx-server/src/lib.rs` (`mod memory_guard`,
`mod memory_footprint`, `AppState.pressure`); `mtplx-telemetry/src/lib.rs`
(`TelemetrySnapshot`, `MemoryTelemetry`); `mtplx-server/src/info/native.rs`
(native snapshot memory/caps/plan).

**Post-audit batch 12 (allocation and resource-count 507s).** The
allocation-failure and live-buffer classifiers and their 507 messages are
now ported (`mtplx-server/src/failure.rs`): an allocation failure trims the
bank to half its effective budget (static maximum capped by the live dynamic
ceiling) and clears the allocator pool; a resource-count failure drops all
unprotected saved state and clears the pool. Both record Python's guard
events, and streamed chat/completions failures use Python's error-frame
envelope. Engine trims protect named sessions waiting for a lane as well as
running ones. Still open from this part of the audit: a Python-faithful
`release_idle_sessions` (the server currently reports released bank entries
as the released conversations), put-time effective-max enforcement,
activity-pin touches, the sustained-critical abort, prefill admission and
the per-chunk guard.

**Post-audit batch 13 (prompt context refusals).**
`_reject_prompt_over_context` is ported as `generate::context_fits`: the 400
at `prompt >= context_window` with `context_length_exceeded` and Python's
advice cases, and the 507 at `prompt >= context_window_fit` for an
overcommitted plan unless `allow_swap`. Both carry Python's structured
`detail` (`message`, `code`). The pre-stream memory-short refusal,
`_reject_memory_short_before_stream`, is still distinct and open.

**Post-audit batch 14 (sustained-critical abort).** The guard tracker arms a
shared flag after three consecutive CRITICAL busy ticks, clears it on any
idle or subcritical tick, applies Python's system-only softening with the
allocator pool, and records `pressure_abort_armed` / `pressure_abort_cleared`;
the four tracker vectors match. Requests carry the flag to the engine, which
fails prefilling and block-drafter decode lanes with a sentinel at a
step boundary (one-token and MTP decode keep running). The server maps the
sentinel through Python's `_critical_prefill_pressure_exception` to a shed and
the 507 with the allocator or system-available detail. Python's separate
queued/postcommit abort checks remain: the Rust port has no postcommit lane,
and a queued request aborts only once it reaches prefill.

**Post-audit batch 15 (put-time ceiling and activity pins).** The dynamic
ceiling now also runs at every bank put: `IndexConfig` records the auto-sized
budget, `Index::insert_with_limit` caps the global eviction budget at the
effective maximum (the new entry protected; static oversized and per-session
limits kept), and `Bank::commit` computes the plan/active/peak ceiling from
the post-put bytes. Session activity pins are touched at restore, put and
every scheduler step for running and named waiting sessions; global eviction
prefers idle sessions over touched ones. Not surfaced: Python's
`dynamic_ceiling_errors` / `last_dynamic_ceiling_bytes`; admission, per-chunk
guard, pre-stream refusal and queued abort paths remain open.

**Post-audit batch 17 (pre-stream refusal).**
`_reject_memory_short_before_stream` is ported in `mtplx-server/src/admission.rs`
and runs in chat preparation and completions after prompt validation, before
any response opens. With no request running, it compares the Mac's available
memory plus the allocator pool and bank bytes against the admission abort
floor; a shortfall answers Python's structured 507 with the `memory` detail
and records `memory_refused_before_stream`. Qwen4's idle-vision, queued
persistence and idle-temporary terms are zero in this runtime. The
in-generation prefill admission, its reclamation ladder and the per-chunk
guard remain open.

**Post-audit batch 18 (ceiling and bank diagnostics).** The bank now tracks
`dynamic_ceiling_bytes`, `dynamic_ceiling_errors` and `active_pin_ttl_s`;
it refreshes the live ceiling at creation, on puts and when a report is
built. Admin `session_bank` reports the effective maximum as the minimum of
the static budget and the last ceiling, plus the ceiling fields, and `/health`
now carries the same `session_bank` object. The in-generation prefill
admission, per-chunk guard and broader diagnostics remain open.
