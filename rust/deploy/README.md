# Running MTPLX Rust as a service

This directory carries the launchd template for a production-style Rust
service. It is a **cutover rehearsal** artifact: do not replace the live Python
launchd job until the readiness blockers in
[`../tools/parity/results/production-readiness-audit-20261229.md`](../tools/parity/results/production-readiness-audit-20261229.md)
are closed and the served A/B has been recorded.

## Why the old plist is not enough

The live `com.pittengermdp.mtplx-qwen4-serve.plist` invokes the Python wrapper
(`~/.mtplx/bin/mtplx`) with a short argument list. The Python wrapper fills in
the production defaults: MTP depth 2, block drafter width 8, turbo profile,
verify strategy/core, draft-head flags, sampler settings, scheduler, SSD cache,
tool-prompt mode, reasoning parser and effort. Replacing only the executable in
that plist with `mtplx-rs` would silently drop all of those and listen on the
Rust default port 8091 instead of 8003. The Rust service must pass the full
resolved line.

## Template

[`com.mtplx.rust-serve.plist.template`](com.mtplx.rust-serve.plist.template)
contains the full line and stderr/stdout paths:

- `@RUST_BIN@` — the installed release binary (for a local build:
  `$HOME/.cargo-target-beat/release/mtplx-rs`).
- `@PACK@` — the model pack directory.
- `@HOME@` — the user home directory.

Render it into a separate LaunchAgent label so it can run beside the live
Python service during a rehearsal (use another port for the rehearsal, or stop
the Python job for a scheduled cutover):

```sh
sed \
  -e "s|@RUST_BIN@|$HOME/.cargo-target-beat/release/mtplx-rs|g" \
  -e "s|@PACK@|$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed|g" \
  -e "s|@HOME@|$HOME|g" \
  rust/deploy/com.mtplx.rust-serve.plist.template \
  > "$HOME/Library/LaunchAgents/com.mtplx.rust-serve.plist"
```

The template listens on 8003 because that is the live production port. For a
parallel rehearsal, change the port and the SSDs/log paths first; do not run
both services on 8003.

## Rehearsal checklist

1. Build the release binary from `rust/` with the pinned toolchain and
   `CARGO_TARGET_DIR` (the linked MLX dylibs come from the runtime venv through
   the build's rpath; verify with `otool -L "$BIN"`).
2. Confirm the pack paths and that the live Python service is healthy; leave
   the Python plist and its 101 GB session-bank store untouched.
3. Render the plist and load it with a rehearsal label/port, or after the
   scheduled stop, with the production label. Check:

   ```sh
   curl -fsS http://127.0.0.1:8003/health | python3 -m json.tool | head
   ```

   Confirm `engine.generation_mode == "block-drafter"`, `engine.mtp_depth == 2`,
   `engine.block_width == 8`, `context_window == 262144`, and that `profile` is
   `turbo`. `/health`/`/v1/mtplx/settings` should report the production
   tool/sampler/session settings.
4. Send a short smoke prompt and a long-context smoke prompt; record `timings`
   and `mtplx_stats`. Do not declare the cutover done from a single short
   prompt.
5. `mtplx-rs status` and `mtplx-rs stop` now probe port 8003 in addition to
   8091/8000/18083/18085; check both with `--json`. `mtplx-rs stop` without a
   port can stop the live production service once 8003 is the only MTPLX
   server it finds, so prefer an explicit `--port` during a rehearsal.
6. Confirm the Rust session bank directory and whether Python's
   `~/.mtplx/session-bank` entries are being imported/reused. Until the
   session-bank migration lands, a Rust start is cold relative to Python's
   live cache; keep both stores on disk for rollback.

## Rollback

```sh
launchctl bootout "gui/$(id -u)/com.mtplx.rust-serve"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.pittengermdp.mtplx-qwen4-serve.plist"
curl -fsS http://127.0.0.1:8003/health
```

The live Python plist and store are not modified by the Rust rehearsal.

## Remaining cutover blockers

The operational launchd template is only one part. Before switching production,
the readiness audit's blockers must be closed: in-generation memory admission,
262,144-token validation, production answer parity, agent contracts and
constrained decoding, draft-width/receipt parity, the remaining turbo lanes,
session-bank migration, and AIME/diagnostics. See
[`production-readiness-audit-20261229.md`](../tools/parity/results/production-readiness-audit-20261229.md).
