# Python session-bank SSD migration and coexistence

This note covers the Python-format SSD reader/importer in `mtplx-bank` and
the short-prompt prompt-prefix-commit admission rule added to the bank/engine
SSD path. It implements the open items in `/tmp/readiness_audit.md` §3.6.

## What the two stores are

| | Python | Rust |
|---|---|---|
| Directory | `~/.mtplx/session-bank` (live, 101 GB) | `~/.mtplx/rust-session-bank` (default) |
| Manifest | `manifest.sqlite`, table `entries`, `format_version` 3 | `manifest.json`, `format` 3 |
| Entry payload | `entries/<xx>/<entry_id>/payload.json` | rows in the manifest |
| Tensors | `tensor` / `tensor_blocks` leaves in a `TreeCodec` tree, blobs `blobs/<xx>/<sha256>.bin` (optionally zlib) | named tensors split along a token axis into content-addressed blocks |
| Identity | `model_path`, `mtp_enabled`, `hidden_variant`, `template_hash`, `mtp_history_policy`, `draft_head_identity`, `policy_fingerprint`, `trunk_fingerprint` | `model`, `schema`, `template` (plus any `SessionKey::identity` keys) |

Rust still refuses to open Python's store for writing (`Store::open` returns
`InvalidInput` for `.../.mtplx/session-bank`; the `open_refuses_the_python_store`
test pins that). The Python store is only read here; it stays the Python
server's write target, so rolling back from Rust to Python needs no restore.

## Reader and validator (`mtplx-bank` `python` module)

`PythonStore::open` opens `manifest.sqlite` read-only (`SQLITE_OPEN_READ_ONLY`)
and checks the format-3 `entries` schema. `PythonStore::load_entry(id)` then
validates:

- manifest integrity: `prefix_len == len(token_ids)`, `token_hash` (SHA-256 of
  each token as 8-byte little-endian), Python's `entry_id` (token hash +
  compact sorted identity JSON + snapshot epochs), the `block_hashes` chain,
  and a relative `entries/...` path with no traversal;
- `format_version == 3` (other versions are reported as incompatible, not
  corrupt), `payload.json`'s `format_version`, `metadata`,
  `payload_spec.codec_version` and `tensor_names`/`tensor_blobs` agreement;
- payload metadata equals the manifest row (`entry_id`, `token_hash`,
  `token_ids`, identity fields, epochs, capabilities, block size/hashes,
  nbytes/logical/physical/deduped bytes, `has_recurrent`, boundary count);
- every `tensor`/`tensor_blocks` leaf in `payload_spec` names blobs that exist
  with declared lengths; shapes, dtype widths, block spans and byte totals are
  consistent, and blocks cover their axis contiguously;
- every blob file exists at its declared length (compressed length for
  `encoding: "zlib"`, uncompressed otherwise). Bytes are digest-checked when
  read: file length, SHA-256 against `sha256` (the stored bytes' digest), zlib
  decode where declared, and decoded length against `nbytes`.

`PythonStore::validate_all(&options)` is the dry-run scan;
`PythonStore::verify_blob_digests` hashes every blob when explicitly asked
(`--verify-digests`; a full live scan reads 101 GB, so it is off by default).

## Conversion into Rust's layout

`layout::convert_entry` maps the Qwen4 hybrid `CacheSnapshot` layout:

| Python | Rust |
|---|---|
| `cache_snapshot.states[i]` for linear layers: `[gdn_conv, gdn_state]` or `[gdn_conv, gdn_state, ple_conv, ple_history]` (`meta_states[i]` a string) | checkpoints `C<pos>.L<i>.gdn_conv`, `.gdn_state`, `.ple_conv`, `.ple_history` |
| `cache_snapshot.states[i]` for QSA layers: `(keys, values, qsa_raw, qsa_pooled)` (`meta_states[i]` `none`) | `P.L<i>.keys`, `.values`, `.qsa_raw`, `.qsa_pooled` (token axes 2, 2, 1, 1) |
| `gdn_boundaries[].tokens` + recurrent-only `states` + `hidden_last` | additional checkpoints `C<pos>.L<i>.*` (and `C<pos>.hidden` when present) |
| top-level `hidden` | `C<prefix_len>.hidden` |
| `mtp_history_snapshot.states[0]` (one QSA head layer) | `H.L0.keys`, `.values`, `.qsa_raw`, `.qsa_pooled` (`prefix_len - 1` rows) |
| `boundary_aux_state[<pos>].block_draft_ring` (a full `0..end` ring) | `D.R<i>.keys`, `.values` (trimmed to `prefix_len` rows) |
| `logits`, `reply_fold_snapshots`, `pinned_preamble`, `pinned_boundary_positions` | not stored by Rust; ignored |

Each entry's `EntryMeta` takes the Python prompt tokens, `prompt_len`,
checkpoints, `session_id`, and the configured Rust identity (`model`,
`schema`, `template` plus `--target` keys). Checkpoints are marked exact and
recorded with the importer's prefill plan (`--prefill-chunk`, default 2,048,
unmerged): exact restores therefore need a restoring request whose cold
prefill grid ends the same forwards; with production's inexact restore
(`--session-bank-restore inexact`) imported checkpoints restore inexactly
where the grid differs, as Python's own sub-prefix boundaries do.

### Compatibility limits (live evidence)

- **Codec/layout:** only `codec_version` 4's Qwen4 hybrid layout (at least one
  linear-attention layer, one QSA layer per `meta_states` `none`) converts.
  `--layers`, `--indexer-ratio` (default 4), `--ring-layers` check shapes.
- **MTP head window:** Python's MTP attention keeps the last 8,192 rows once
  the context passes 128K (`_MTP_ATTN_WINDOW`), while Rust's `MtpCache` has no
  per-snapshot position base. Such rows are `head_windowed`: skipped by
  default; `--allow-windowed-head` imports the entry without `H.*` (trunk /
  ring still usable; MTP lanes miss or fall back). Live survey: 14 of 16
  `mtp_full` entries have full head history; entries at 159,015 and 205,305
  tokens are windowed and are the only 2 of 108 live rows skipped by a default
  dry run.
- **Block-drafter ring window:** Python's `ContextRing` keeps the last 2,048
  positions (`start = end - window`). Rust's `DraftRing` stores rows `0..end`
  with no base, so a windowed ring is dropped with a
  `ring_windowed_skipped:start=…,end=…,rows=…` note; `--require-ring` refuses
  such entries instead. Entries up to 2,048 tokens keep a full ring; longer
  entries import trunk/head only and block-drafter lanes start cold until
  Rust-native writes fill the store. Adding a ring position base to
  `mtplx-qwen4::DraftRing` would lift this.
- **Hidden rows:** only checkpoints whose payload has `hidden`/`hidden_last`
  carry `C<pos>.hidden`. MTP-lane restores at a boundary without a hidden row
  fail closed (Rust reports the restore error and misses), as Python's
  `missing_boundary_hidden` does.
- **Identity:** Python's `policy_fingerprint` includes per-request components
  (`thinking`, tool contract, ...) that Rust's current `template=qwen4-chat`
  identity does not. The importer accepts rows only if `--acceptance` matches
  (`--model` is checked by default; use `--trunk-fingerprint` for the
  decode-invariant fingerprint to accept thinking-mode variants, or
  `--policy-fingerprint` for an exact subset; `--template-hash`,
  `--hidden-variant`, `--draft-head`, `--mtp-history-policy`,
  `--mtp-enabled` and `--require-capability` narrow it further). The CLI warns
  when neither policy nor trunk fingerprint is given. Pass the absolute pack
  path as `--model`: `Bank::identity` inserts `pack.display().to_string()` as
  `model`, so the Rust lookup must see the same string. The live store has
  three `trunk_fingerprint` variants (thinking/effort/tool-contract
  combinations); importing rows whose Python policy differs into the same
  Rust identity lets Rust restore across modes Python kept apart — choose the
  filter deliberately (for example `--template-hash cc5863be073b0194
  --hidden-variant post_norm --draft-head dc350fd786120c26
  --mtp-history-policy committed --require-capability ar_insert` plus one
  `--trunk-fingerprint`), or extend `SessionKey::identity`/the server with the
  policy fingerprint before mixing policies in one store.
- **Runtime parity is unverified here:** the importer emits the same tensor
  names and shapes as Rust-native entries (`C*`, `P.*`, `H.*`, `D.*`), and its
  entries round-trip through `Store::load` and `lookup`; a model-backed
  restore test needs the loaded Qwen4 pack (not run in this task). Numerical
  layout mapping is per the Python snapshot contract above.

## Short-prompt prompt-prefix-commit admission

Python's `_commit_prompt_prefix_for_request` (`mtplx/server/openai.py`):

- tools-active request → always commit;
- empty prompt → never commit;
- SSD tier enabled → `len(prompt_ids) >= max(512, min_prefix_tokens)`;
- SSD tier off → only a one-copy store, and only from 512 tokens.

`mtplx_bank::admission::prompt_prefix_commit_admitted` implements this rule
with tests, and `mtplx_engine::ssd` exposes it as
`SsdOptions::prompt_prefix_commit_admitted`, the free
`ssd::prompt_prefix_commit_admitted(prompt_tokens, tools_active, Option<&SsdOptions>)`,
and `Cold::admit_prompt_prefix`. The engine's `Cold` already enforces the
separate write-time `min_prefix_tokens` (`skipped_too_short`); this rule is the
request-level gate that runs before prefill checkpoints are retained.

**Wiring hook (not changed here, outside task write scope):**
`handle.rs::bank_lookup` currently returns `Banking { keep: true, .. }`. The
hook is:

```rust
// handle.rs (pseudocode): `ssd` is BankOptions.ssd.as_ref() and
// `tools_active` must be plumbed from the request body (tools / tool_choice /
// functions) into Request/SessionKey or passed to the bank.
let keep = crate::ssd::prompt_prefix_commit_admitted(
    prompt.len(),
    tools_active,
    ssd_options.as_ref(),
);
Banking { restore, keep, inexact }
```

`tools_active` is not on `SessionKey`/`Request` today; the server knows it
from the request body. While unwired, the helper and tests are in place but
the request-level rule does not yet change when prompt-prefix checkpoints are
retained. Note that Rust's bank commits once at lane finish rather than
Python's separate prefill-prefix and final commits, so the closest equivalent
is skipping prefill checkpoint retention (and thus the commit) for plain
chats below the threshold; a full parity port would add a prefill-boundary
commit. The existing `Cold` write-time `min_prefix_tokens` (`skipped_too_short`)
is separate and already enforced.

## Operations: dry run, import, coexistence, rollback

The importer is the `mtplx-python-import` binary in `mtplx-bank`:

```sh
# 1. Read-only validation of the live store (metadata + tensor layout).
cargo run -p mtplx-bank --bin mtplx-python-import -- --dry-run \
  --model ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed \
  --trunk-fingerprint '<live trunk fingerprint>' --min-prefix 512

# 2. Hash every blob too (slow: reads the whole store).
#    ... add --verify-digests

# 3. Import into Rust's sibling store, with room for the entries selected.
cargo run -p mtplx-bank --bin mtplx-python-import -- \
  --model ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed \
  --trunk-fingerprint '<live trunk fingerprint>' --min-prefix 512 \
  --to ~/.mtplx/rust-session-bank --max-bytes 200G --floor-bytes 10G

# Useful selectors: --only ID[,ID...], --limit N, --allow-windowed-head,
# --require-ring, --prefill-chunk N, --layers N, --indexer-ratio N.
```

- Defaults map the production layout: source `~/.mtplx/session-bank`, target
  `~/.mtplx/rust-session-bank`. The paths are exposed as
  `SsdOptions::python_store_dir()` / `python::default_python_store_dir()` (the
  Python production store, read-only import source) and
  `SsdOptions::default_dir()` / `StoreConfig::default_dir()` (Rust's write
  target); `--from`/`--to` override either. Rust's `serve` uses the target
  default (or `--session-bank-dir`); the Python store is never written.
  Keeping both means two directories and disk for both until one is
  pruned/rolled back.
- The import is read-only against Python's SQLite manifest (WAL/journal
  readers may see rows whose blobs are being evicted by a live Python server;
  those entries report invalid and a rerun picks up the current rows). It is
  idempotent: an entry already in the Rust store is reported `already stored`.
- Conversion reads one entry's blobs into memory at a time (tensors plus
  `Store::put`'s block staging). The 725-token live entry (347 MB logical)
  imported in ~29 s and occupied 205 MB in the Rust store; a full 106-entry
  (~100+ GB) import is an offline, hour-scale operation — select entries with
  `--min-prefix`/`--only`/`--limit` or run it before cutover, not while
  serving.
- `--dry-run`/import report per-entry `valid`/`skipped`/`INVALID` and notes
  like `ring_windowed_skipped:...` or `head_windowed_skipped:...`, then a
  summary (`scanned 108: compatible 106, ...` on the live store at audit time).
- Rollback: the Python store is untouched; stop Rust, restart Python. To reset
  Rust, archive or remove `~/.mtplx/rust-session-bank` (Rust's own
  `archive_now`/`/admin/cache/ssd` archive APIs apply).
- `settings_view.rs` still reports `~/.mtplx/rust-session-bank` for Rust and
  Python reports `~/.mtplx/session-bank`; that is intentional coexistence, not
  a claim that the same directory is shared. A cutover launch line must pass
  `--ssd-session-cache on` (the Rust default is off) and may pass
  `--session-bank-dir`.
