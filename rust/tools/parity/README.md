# Parity tools for the Rust port

The Rust port is checked against the Python MTPLX runtime at temperature 0: same
pack, same prompts, same MLX release (0.32.2). The tools here record what Python
does and compare the Rust port with it.

| File | What it is |
|---|---|
| `cases.json` | The chat cases. All ten are encoded; the three marked `"model": true` are also decoded. |
| `long_cases.py` | Writes long-prompt cases (4K, 8K and 22K tokens), the schema of `cases.json`, for the QSA checks. |
| `encode-ref.json` | Prompt ids from Python's `encode_qwen4_chat` for every case, used by `cargo test -p mtplx-pack`. |
| `reference.py` | Runs the Python runtime on the cases: prompt ids, greedy tokens, and optionally a top-5 logit trace and per-layer dumps. |
| `stock.env` | Turns off the Python runtime's kernel lanes, so it runs the plain MLX graph the Rust port mirrors (the *stock arm*). |
| `stock-mtp.env` | Sourced after `stock.env` for `reference.py --mtp-depth`: every round drafts with the MTP head, plain verify and capture-commit rollback. |
| `stock-block.env` | Sourced after `stock.env` for `reference.py --block-width`: the block drafter's non-fused round on plain ops, one fixed width. |
| `moe_grouped_ref.py` | Runs Python's fused expert launches (`moe_grouped_verify`) on seeded inputs at 1 to 10 rows and both down packings. Writes the Metal templates the port compiles (`crates/mtplx-mlx/src/kernels/moe_grouped/`) and `moe-grouped-ref.json`; `--check` compares without writing. Needs a tensor-unit GPU, no model. |
| `moe-grouped-ref.json` | What `moe_grouped_ref.py` recorded on MP-M5: each launch's name, source digests, inputs, grid and threadgroup, and each output's digest, for `cargo test -p mtplx-mlx moe_grouped`. |
| `block_draft_ref.py` | Runs Python's block drafter kernels (`mtplx/block_draft/kernels.py`) on seeded inputs at blocks of 4, 6 and 8 rows. Writes the Metal files the port compiles (`crates/mtplx-qwen4/src/block_kernels/`), Python's text but for the changes it names, and `block-draft-ref.json`; `--check` compares without writing. Needs a tensor-unit GPU, no model. |
| `block-draft-ref.json` | What `block_draft_ref.py` recorded on MP-M5: each launch's output digest, for `cargo test -p mtplx-qwen4 block_kernels`. |
| `slice_pack.py` | Cuts a pack to its first N decoder layers, for runs that fit beside a production engine. |
| `compare_dumps.py` | Compares per-forward layer dumps of the two runtimes, array by array. |
| `compare_rounds.py` | Lines up the verify rounds of two traced speculative runs and measures each against the one-token rows. |
| `compare_verify_rows.py` | Compares each row of one verify forward's dump with the one-token forward of the same token, probe by probe. |
| `qsa_lanes_ref.py` | Runs Python's sparse prefill lane (four Metal kernels) on seeded inputs and writes `qsa-lanes-ref.json`: each kernel's source digests and each stage's output digests, for `cargo test -p mtplx-qwen4 qsa_lanes`. Needs a tensor-unit GPU (M5), no model. |
| `qsa-lanes-ref.json` | What `qsa_lanes_ref.py` recorded on MP-M5. |
| `bank_reasons.py` | Runs a scripted multi-turn conversation against a server and records what its session bank did each turn (hit, miss reason, session source); `--compare` lines the Python server's record up with the Rust port's. |
| `gdn_recurrence_ref.py` | Records Python's GDN recurrence lanes (chunked-WY on NAX and `wide`) on seeded inputs: kernel source digests and input, gate and output digests, written to `gdn-recurrence-ref.json` for `cargo test -p mtplx-qwen4 recurrence`. Needs an M5; loads no model. |
| `gdn-recurrence.env` | Sourced after `stock.env`: turns on the GDN recurrence lanes on both sides (Python's production lanes and the port's). |
| `prefill-merged.env` | Sourced after `stock.env`: production's prefill width on both sides, 2,048-row chunks with a final remainder of 1 to 512 rows merged into the chunk before it, the 4,096-row grant off. |
| `prefill_spans_truth.py` | Writes the spans Python's `_build_prefill_chunk_spans` cuts for 12 settings of the width knobs and 33 token counts, the fixture of `cargo test -p mtplx-bank spans`. |
| `compare_kl.py` | KL divergence (a lower bound over the shared top five plus the rest) and top-1 agreement between two traced Rust runs of the same cases, over the steps where both still share their context: the gate of a lane that changes rounding. |
| `kl_bisect.py` | Attributes a port-vs-Python logit gap to the individual `MTPLX_*` lanes `stock.env` pins, one process per configuration. A numbers digest (token ids, traced rows, forward rows) says whether a pin changes anything at all, with no threshold involved; `--against` ranks the ones that do against the port's own trace; `--group LABEL:v1,v2` probes a set at once, with `*` for every pin and `!NAME` to drop one. Reads `stock.env` itself, so a name that only the port mentions is reported as such rather than scored as inert. Loads a model per configuration, so a sliced pack makes the sweep cheap; on 4 layers it detects a lane but cannot rank one. |
| `fullpack_attribution_window.sh` | The MP-M5 window that confirms a slice's mover list on the 48-layer pack in three arms (short AR, long AR, block-drafter width 4, which no slice can run), takes a greedy verify round apart with `verify_class_timing`, and restores production in an EXIT trap. Takes its probe list from a census file, so it re-loads the pack only for lanes that moved plus two group probes. A stop (TERM or INT) ends the window at once: the step in hand goes, with whatever it started, before the lock is given back and production restored. It takes the lock in the pass of its queue that found the lock free, the priority flag down and room for the pack: it used to take it in a second loop that waited on the lock alone, so a window that lost the lock to another took it the moment that one finished, with the flag and the memory unread. |
| `results/kl-bisect-slice/summary.json` | What the census recorded on a 4-layer slice of the Optimized-Speed pack: 5 of 49 pins move the model's numbers, the other 44 are digest-identical to bare on both a ~10-token and an 8,101-token prompt, and on the short arm the 5 alone reach the stock arm exactly. |
| `class_timing_window.sh` | Runs `verify_class_timing` on a full pack inside its own MP-M5 window (rows 1-16, two histories, 25 rounds) to price a verify round's marginal row per class. Takes the model-load lock, evicts production, restores it in an EXIT trap. Runs cargo from `rust/`, which is where the prebuilt-MLX config lives. Since 2026-12-24 it defaults WORKTREE to the tree its own script lives in and logs `tree … at <commit>` with the cargo target directory, because it used to default to a checkout 98 commits behind: the same pack and settings read 21.892 / 31.001 ms for a 2-row forward there and 19.800 / 20.063 ms on trunk, so a breakdown from an unnamed engine is not a measurement. A stop (TERM or INT) ends the window at once: `cargo test` goes, with the test binary it started, before the lock is given back and production restored. It takes the lock in the pass of its queue that found the lock free, the priority flag down and room for the pack: it used to take it in a second loop that waited on the lock alone, so a window that lost the lock to another took it the moment that one finished, with the flag and the memory unread. |
| `width_sweep_window.sh` | Sweeps `mtplx-rs serve` sampled traffic across block widths 2, 3, 4, 6 and 8 plus a width-8 greedy and an undrafted arm, through `sampled_spec_arm.py`, and prints the driver's own summary next to each arm's `/health` read-back so a label cannot disagree with what was served. Queues on the model-load lock rather than contending. A stop (TERM or INT) ends the sweep at once: the driver is stopped, and it stops its server and gives back the lock it took. |
| `proposal_rows_probe.sh` | Asks whether the port's proposal phase is flat in `--block-width`, and reads its draft milliseconds per round across several widths on a slice. `block_score` sized its block from the pack's `block_drafter` `block_size`, not from the serve flag, and `lane.rs` truncated drafts afterwards -- so if draft ms/round did not move with width, narrow widths were paying for drafts they throw away; the fix is confirmed when the column starts scaling. Runs the port and, when asked, Python on the 36-layer slice beside production: no model-load window, no eviction. Records load, swap, pressure and competing jobs before each arm because a contended round cost is void, and reports slope plus spread with a verdict instead of a bare table. |
| `proposal_rows_gate.sh` | Compares two binaries at several widths on the same prompt ids across three things -- the output digest, `speculation.verify_inputs` (each round's actual drafts), and the counters -- and reports CLASS-A or CLASS-C. The drafts comparison is mandatory rather than optional: an output-equality check cannot detect a drafter change at all, because speculative decoding emits target-determined tokens even when the proposal differs. That false PASS happened on 2026-12-20 and this gate is the correction. Greedy only; both digests are asserted non-empty before comparing. |
| `lane_speed_window.sh` | Prices Python's fast lanes in milliseconds on the pack production serves, so a trunk claim names a lane the clock can see rather than a kernel by its reputation. One env file per arm differing by exactly one assignment, run through `bench_port_fixes.py`, which rotates the variant order every round and gates each arm on load; `--generation-mode ar` keeps every drafting lane out of the measurement, `all-off` is the positive control and `stock` the whole pin. Added because the 13.5-15.8 ms Python AR figure that sized the trunk term was taken on the 8-bit Optimized-Quality pack while the port's 20.8-25.0 ms figure is the 4-bit Optimized-Speed pack, so the two never compared the same bytes per forward. It waits for the driver's quiet gate before it takes the model-load lock, and gives the driver's own wait inside the lock a deadline (`QUIET_DEADLINE`, 900 s), since the 2026-12-22 window took the lock on memory alone and held it for over ten hours at a load over 100 without measuring. A stop (TERM or INT) ends the window whatever it is doing: it stops the server or driver it has up, restores production, and gives the lock back. The gate takes ten seconds and more to answer, so the priority flag is read again once it has, before the lock. |
| `port_flag_window.sh` | The mirror image on the port: one binary, one pack, one environment difference per arm (`MTPLX_FUSED_GATE_UP`, `MTPLX_PREFILL_MOE_FUSED_OUT_H32`, `MTPLX_DECODE_BUFFER_RULE`), undrafted and drafted widths, greedy and sampled. It health-verifies the AR arm as undrafted before timing anything -- an arm named AR that reports `block-drafter` is what made an earlier throughput claim wrong -- and prints each arm's output digest, so an arm that changes bits shows up in the table instead of hiding behind its name. It waits in the queue until there is room and the driver's own quiet gate admits, with the limits each cell is given (load 5.0, GPU 12%, 35% free), and only then takes the lock and evicts production: it used to admit itself at a load of 8, and on 2026-12-23 took the lock at 7.9 and held it for five hours with production down while the driver waited for 5.0. It leaves before it queues if the gate cannot be asked at all (no interpreter, or a driver that does not import), since a failed ask reads as a busy machine, and it looks at the priority flag again once the gate has answered. A cell whose driver finds the machine busy past `QUIET_DEADLINE` (the driver's exit code 75) gives production and the lock back: the window waits in its queue again, with production up, takes both again once the machine is quiet, and goes on from the cell that was refused. It does that up to `MAX_RESUMES` times (3), and all its waiting together is bounded by `QUEUE_BUDGET_S` (six hours). It ends the sweep instead, with the cells that landed reported and the reason in `validity.json` as `end_reason`, when the resumes or the waiting are used (`ended_not_quiet`), when production does not answer once it is asked back (the lock is then kept to the end), when the stop file turns up while it waits, or when the binary or the checkout is no longer what the first hold ran. `validity.json` also records `resumes`, and counts a sleep against the timings only if it fell while the lock was held. Timings are judged cell by cell, in `validity.json` under `cells`: a cell is void if a load reading over `MAX_LOAD` was taken while its driver was up or within `LOAD_LAG_S` (60 s) after, since the 1-minute average lags, or if the machine slept during the hold it ran in. The readings are the 60 s sampler's, which runs only while the lock is held, one more taken as the report begins so that the last cell has a reading after its end, the window's own at each end of every try (`cell-times.txt`), and the driver's after each row; each hold's sleeps are in `hold-sleeps.txt`. Unknown is not quiet: a cell is void too with no whole line on record for its last try, or one that says the try was refused, with a reading that does not parse, in a hold whose sleeps were not counted, or with no sampler reading at all, and a reading with no time to place it by counts against every cell. One busy minute used to void all 72 cells; now it voids the cells it touched, which is usually the busy cell and the one on either side of it, and a sleep voids the cells of its hold, which without a resume is every cell. `void_timings` is true if any timed cell is void, and with no timed cell it is the run's own answer as before. The ledger leaves void cells out of its ms columns and names them above the table, keeps their digests and draft counts, prints the whole table under `TIMINGS VOID` when every cell is void, and calls a delta undetermined when the reference or the null control is down to one cell in its column, or the null control has none. A cell that fails any other way still costs that cell alone. A stop (TERM or INT) ends the sweep whatever it is doing: it stops the cell in hand, restores production and gives the lock back, and writes no report. The stop file is the way to stop between cells and still get one, with `end_reason` saying where the sweep stopped. The lock and its owner line are taken as one step that a stop cannot split, and a lock whose owner line cannot be written is given straight back. |
| `results/lane-speed-*/lane-speed.json` | What the levers cost, at n=2/n=3 with per-cell spreads (`lane-speed-20261220-091612`, 42 runs, 0 errors, 0 sleep events). Against Python's production defaults (12.81/13.54/14.01 ms a token at 61/2,105/8,249 prompt tokens): `MTPLX_FUSED_GATE_UP=0` **+5.09/+5.52/+5.54** (spreads 0.36/0.19/0.40) and `MTPLX_QWEN4_MOE_COALESCED=0` +5.06/+5.38/+4.96 -- indistinguishable from each other, because switching pairing off also declines `moe_grouped_verify` (`bound=0/40` in that arm's startup log). The port's own AR arm sits **+0.59/+0.73/-0.43 from Python with both lanes off**, which is the whole trunk deficit: the MoE block's launch structure, not a kernel difference. `MTPLX_QWEN4_QPRODUCT=0` gains Python 2.4 ms for no change in bits, and `stock.env` runs 9.9-11.4 ms slower than the production arm. |
| `ttft_plan_window.sh` | Answers whether a tiling change (#45) is visible in served time to first token, and refuses to answer if it is not. Builds two binaries from named commits into one shared target dir under the model-load lock, then measures each arm with its own short-lived process (`ttft_one.py`) so the 84-94 s kill that has been taking long-lived drivers costs one cell rather than the window. Arms run A B B A within each round. The ledger prints each arm's own spread beside every delta and labels a delta smaller than it `inside the noise floor` instead of calling it a gain; it also reports refused cells separately and checks the served text is identical across the builds. A stop (TERM or INT) ends the window: at once in the queue or in a cell, and when the build in hand ends during a build, because cargo does not pass a TERM on to its compilers. The checkout goes back to `origin/main` only if this window moved it. |
| `ttft_one.py` | One TTFT measurement against one build, then exit. Reads the served model name from `/health` (hardcoding a label makes every request return no text, and two empty arms then hash identically -- a passing gate that measured nothing), times to the first chunk carrying text rather than the first line (the port emits a role-only chunk ~3 ms in), accepts `content` **or** `reasoning_content`, and marks a cell unusable unless it produced both. On a TERM it stops the server it started before it exits. |
| `plan_gate_nightly.sh` | The two measurements this session could not finish on a busy machine, sequenced for one quiet slot so they do not fight over the model-load lock: step 1 A/Bs the three tile-plan arms (unpaired launch, paired at the shipped tiling, paired with `MTPLX_QWEN4_PREFILL_PAIRED_PLAN=1`) at the widths the engine actually prefills, step 2 runs the full port sweep with `EVICT=1`, then a combined `summary.json` names both. It gives the sweep no quiet deadline of its own: it used to give it an hour, which on 2026-12-23 was five cells each waiting an hour with the lock held and production down. A `QUIET_DEADLINE` in the chain's environment still reaches the sweep. Armed by `com.pittengermdp.mtplx-plan-gate`. |
| `census_check.sh` | Counts the graph a one-row decode forward builds and asserts the sharing lanes are still running: steps per forward, `lut4.schedule.*` sites, and `lut4.route_plan.*` sites. No timing claim, so no quiet gate -- the counts are exact, which is the whole point. Bounds come from `results/moe-share-20261224` (1,617 / 268 / 160 with both lanes, 2,044 / 676 without the schedule lane) and the route-plan floor is the regression test for the blind census: if those nodes stop being emitted at the site that builds them, every before/after total this tool prints stops meaning anything, which is how 1,884 came to be read as a null result on 2026-12-24. Proven to bite, not just to pass: with `MTPLX_LUT4_SCHEDULE_SHARE=0` it exits 1 naming both breached ceilings. Refuses to run without a binary or a pack, and reports a census that did not run as a failure rather than an empty table. |
| `guard_audit.sh` | Feeds every window guard an input that **must** trip it and prints what the guard answered, extracting each Python block from the shipped script so a fix cannot pass by drifting from the code that runs. Exit code is the count of inert guards. Added 2026-12-20 after nine guards were found unable to fail -- two sweep ledgers that raised on real results, an adaptive-arm refusal skippable by spelling, a swap read that answered 0.0 when unreadable, a TTFT verdict that priced noise from a fabricated zero at n=1, an `all()` over an empty sequence reporting digests identical, and a driver that raised `StopIteration` instead of naming a held port. On 2026-12-22 four of its own verdicts turned out to be stuck at inert, because the scripts had moved and its inputs had not: the nightly aggregator had begun refusing rows without `"mapped":false`, which every fixture row lacked, and the port-flag ledger had stopped printing the string its case searched for. Fixtures now carry what the scripts require, and a check whose fixture never reaches the code under test says that, rather than reporting the guard's own failure. On 2026-12-23 each guard was broken on purpose, one line at a time, to see whether its verdict noticed. In G2, G3, G5 and G7 it did not always: the swap case put its reading through a copy of `room()` written inside the audit, the sleep-marker case never met a log that held a sleep entry, the TTFT verdict and digest gate passed on a word being absent (so a ledger that raised passed too) and had no case that must resolve or must match, and the failed-cell case took the run count with the cause gone. Five stop cases in G9 to G11 passed when the window never reached the state they stop it in. Each now looks for the answer it expects, and says so when that state was never reached. G13 was added the same day: the driver's quiet gate counted the window's own load sampler as a competing benchmark, so under `port_flag_window.sh` it could not pass at any load. It showed in a night whose minute reports named that sampler 291 times in 295; the load was over its ceiling that night as well. G14 covers what that night's load showed: `port_flag_window.sh` asks the driver's quiet gate before it takes the lock, with the limits a cell is given, and ends its sweep on the driver's exit code for a gate that ran out, and on no other; a window that cannot ask the gate leaves, and a priority flag raised while it asks is seen before the lock. It also covers the resume: what the window holds while it waits (nothing), that it goes on from the refused cell, each case that ends the sweep instead, that a sleep between two holds voids nothing, and that neither a stop landing as the lock is taken or given back nor an owner line that cannot be written leaves a lock behind. G15 runs the nightly chain on stand-ins and reads the quiet deadline its sweep was started with. G16 raises the priority flag in the gap four windows had between reading it and taking the lock (`lane_speed`, `block_census`, `class_timing`, `fullpack_attribution`). The flag directory is there and empty in every case, as it is on the machine, so a window that took the directory itself for a raised flag never starts. G17 covers the sweep's timings cell by cell: it runs the sweep's own merge, validity and ledger blocks on the files of 49 prepared sweeps, with the ceiling and the lag the sweep itself defaults to (each place a load reading comes from and how far it reaches, each thing that is not known about a cell, a sleep in one hold of two, the table with void cells left out, and the run with every cell void, none timed, or a record from before), and then runs the shipped sweep once on the stand-ins, two rounds with a stand-in load, to see that it writes what those cases were given. The sampler's 60 s interval is not exercised. G18 covers the fused gate's provenance lines, its refusal of a target directory with no binary in it, the classifier's eight verdict classes, and the quiet-gap and class-timing windows each serving the build from the tree they name. G19 scans the shipped scripts and fails on a `WORKTREE` default naming a checkout, an `RS` default pointing at `~/.cargo-target`, or an `RS` default that expands `$WORKTREE` above the line setting it -- and it runs those same checks over one fixture per shape, because a static guard that cannot fail is the defect it is watching for. Run it after touching any window script, and on its own: a window running beside it fails the driver checks. |
| `skew_plan_ab.sh` | Tests whether the routing distribution decides which LUT4 tile plan wins, by A/B-ing the two tilings of the same paired gate/up launch across a concentration ladder (`even`, `uniform`, `zipf0.5/1.0/1.5`, `hot8/16/64`, `pinned8/16`) at the widths the engine prefills. Prints each profile's *measured* occupancy beside its verdict, an `apart_ms` null control (that arm never sees the switch, so its gap is drift), and calls a comparison `plans identical: comparison vacuous` rather than quoting a delta when the switch changes nothing. Falsified the skew hypothesis on 2026-12-20: five resolved rows at 19,376 routes all favored the armed plan. Runs no server, so it takes no model-load lock, but it refuses to start on a contended GPU. Per-pass files are `.jsonl`, which this repo ignores; `summary.json` is the artifact. |
| `serve --adaptive-block-width` | Not a parity tool, recorded here because its gate is this directory's probe: caps the drafted width to 4 rows once a prompt reaches 2,048 tokens, off by default, and never widens a narrower setting. `probe_served_width.py` proves it engages by reading `speculation.depth` back from a live response -- 5 for a short prompt and 3 for an 8,000-word one on the same server -- and `/health` publishes `adaptive_block_width` so an arm cannot claim a policy it did not load. |
| `quiet_gap_window.sh` | One quiet window that reconciles the two timers: times the served greedy path with `mtplx-rs parity` at block widths 0/4/6/8, re-runs `verify_class_timing` in the same machine state, sweeps widths through the real server, and prints the ledger side by side -- because the harness implied a 1-row forward near 19.9 ms where the served arm measured 10.508 ms, so its class shares were ordinal until that is settled -- the 10.508 ms figure is from an older build; the 2026-12-24 run from trunk's own tree fits 16.5 ms + 1.80 ms/row against the served 19.8 ms + 1.88 ms/row, which agrees once per-token work outside the forward is counted, and it also exposed that the window defaulted WORKTREE to a checkout 98 commits behind. Greedy only: `parity` exposes no sampling flags. A stop (TERM or INT) ends the window at once, whichever step it is in, the width sweep it starts included. |
| `block_census_window.sh` | Probes every `stock.env` pin on the block-drafter arm of the full pack, into the directory the attribution window used, so traces already measured are reused and only the missing variables load the pack. This is the arm production serves and the one no slice can reach. A stop (TERM or INT) ends the census at once: it goes, with the reference it has running, before the lock is given back and production restored. It takes the lock in the pass of its queue that found the lock free, the priority flag down and room for the pack: it used to take it in a second loop that waited on the lock alone, so a window that lost the lock to another took it the moment that one finished, with the flag and the memory unread. |
| `results/fullpack-20261219/summary.json` | The same census on 40 layers: `ar-short` closes the attribution (the 5 alone equal all 49, the other 44 equal bare), `ar-long` keeps the 44 inert but not the 5 sufficient, and the `block4` arm fails both -- plus the stock cell per arm, which shows the port's ~1e-7 agreement holding on short prompts and 1.709e-02 at 8K. |
| `lut4_mm_ref.py` | Runs Python's float32 `lut4_lm` reference (`_lut4_indexed_mm_ref`) on seeded inputs and writes `lut4-mm-ref.json`: input digests and every output's bf16 bits, for `cargo test -p mtplx-mlx lut4`. Loads no model and reads no pack. |
| `lut4-mm-ref.json` | What `lut4_mm_ref.py` recorded. |
| `lut4_kernel_ref.py` | Runs Python's `lut4_lm` kernels (the FWHT32 and NAX tile kernels of `prefill_moe_tiles`, through `Lut4SwitchLinear`) on seeded inputs and writes `lut4-kernel-ref.json`: input digests, the tile plan, the SHA-256 of the Metal text and of every case's output bits, for `cargo test -p mtplx-mlx lut4`. Needs a GPU with tensor units. Loads no model and reads no pack. |
| `lut4-kernel-ref.json` | What `lut4_kernel_ref.py` recorded. |
| `lut4_layer_ref.py` | Runs Python's `lut4_lm` kernels and float32 reference on one layer's experts from the Optimized-Speed pack (layer 1, 453 MB, read in an MP-M5 window) and writes `lut4-layer-ref.json`: the tensors' and inputs' digests, each call's tile plan and output bits, and the canary measures. For `cargo test --release -p mtplx-qwen4 --test lut4_layer -- --ignored`. |
| `lut4-layer-ref.json` | What `lut4_layer_ref.py` recorded. |
| `lut4_token_gate.py` | Step 5's token-gate runner: serves the parity prompts past Python's stock arm and `mtplx-rs serve` in turn (one model copy at a time) and records both sides' exact outputs in one JSON file. Needs `MTPLX_LUT4_PACK` and an explicit free port, never 8000 or 8003, takes no lock; `--dry-run` prints the plan. Loads the model, in an MP-M5 window. Three arms (`stock`, `paired`, `paired_h32`) run by default because **the stock arm is the control, not a repeat**: a fused arm's `0 of N` cannot otherwise say whether the port's fused kernel disagrees with Python's or whether Python's lane moved bits while the port's bit-inert pairing did not. Each prompt is served **twice per side** (a server that will not repeat its own greedy answer makes exact-text equality unreachable, and the record then reads `unreproducible` rather than naming a cause), and Python's **in-process** arm is run beside the served ones (`reference.py`; `--no-inprocess-reference` to skip) because that is the arm the port's parity record was written against. The record carries `provenance` (tree commit, binary sha256/mtime, the `mtplx` package the interpreter actually imports -- Rust dirtiness and gate dirtiness apart) and `attribution`, with `summary.unexplained_pairs` as the number to act on and `summary.arms_that_collapsed` naming redundant arms. |

The Rust side is `mtplx-rs parity` (run the cases, write results) and
`mtplx-rs compare` (report identical tokens, the first divergence and its logit
margin).

## Memory

A run loads one extra copy of the model. On MP-M5 check free memory first
(`memory_pressure`, `vm_stat`) and load one copy at a time: the Python stock arm,
then the Python default arm, then the Rust port, each process ending before the
next starts. Qwen4-35B-A3B's trunk is about 35 GB; its 12 GB n-gram table is
memory-mapped. Never run a second engine on MP-M2, and never stop, restart or
reconfigure the production engines.

## Tokenizer parity

```bash
MTPLX_PARITY_PACK=<pack> cargo test -p mtplx-pack --test encoder_parity -- --nocapture
```

Without `MTPLX_PARITY_PACK` the test uses the Optimized-Quality pack under
`~/.mtplx/models`, and passes with a "skipped" line when there is none. To
re-record `encode-ref.json` after an encoder change on the Python side:

```bash
PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
    rust/tools/parity/reference.py --pack <pack> --cases rust/tools/parity/cases.json \
    --out rust/tools/parity/encode-ref.json --encode-only
```

## Model parity

From the repository root, with the runtime venv's Python. `P` is the pack and
`O` an output directory.

1. The Python stock arm, the gate:

   ```bash
   set -a; . rust/tools/parity/stock.env; set +a
   PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
       rust/tools/parity/reference.py --pack "$P" --cases rust/tools/parity/cases.json \
       --out "$O/py-stock.json" --max-tokens 128 --trace --only-model-cases
   ```

2. The Python default arm, reported (a fresh shell, without `stock.env`): the same
   command with `--out "$O/py-default.json"`.

3. The Rust port, against the stock arm's file (it reuses that file's prompt ids
   and stop ids):

   ```bash
   # Build from rust/: cargo reads rust/.cargo/config.toml (the prebuilt MLX) from
   # the working directory. Take the binary from cargo's own target directory: a
   # global or CARGO_TARGET_DIR setting moves it, and a binary left in
   # rust/target/release would then be a stale build. In a target directory that
   # several worktrees share, release/mtplx-rs is whichever built last, so build
   # right before a run, as this line does.
   B="$(cd rust && cargo build --release -p mtplx-cli >&2 &&
       cargo metadata --format-version 1 --no-deps |
       python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/mtplx-rs"
   # The port's default runs Python's fused expert launches, which round differently.
   MTPLX_QWEN4_MOE_COALESCED=0 "$B" parity --pack "$P" --reference "$O/py-stock.json" \
       --out "$O/rs.json" --max-tokens 128 --trace
   "$B" compare --reference "$O/py-stock.json" --candidate "$O/rs.json"
   "$B" compare --reference "$O/py-default.json" --candidate "$O/rs.json"
   ```

   The later sections use the same `$B`.

`compare` prints, per case, whether the token ids are identical and, if not, the
first divergent step, both runtimes' picks and the reference's top-1/top-2 margin
there. A divergence at a near-tie (a margin well under 0.1) points at accumulated
rounding; one at a wide margin points at a defect.

Both processes must see the same `MLX_ENABLE_TF32` (unset in both is fine): it
changes every f32 matmul, quantized matmul and SDPA result on M5.

### The ten-case arm (2026-12-24)

Everything above runs `reference.py --only-model-cases`, which is three cases. The file holds ten,
and seven of them exercise things the three do not: a second reasoning turn, `reasoning_content`
carried on an assistant message, non-ASCII and CRLF input, literal control sequences
(`\u003c\|im_end\|\u003e` and friends) inside user text, `enable_thinking: false`,
`reasoning_effort: low`, and a `developer` role. Dropping that flag is the whole change to the
procedure; the summaries and the run log are in `results/triangle10-20261224/`. The three trace
files themselves (~800 KB of per-step top-5 logits) stayed out of the tree, in keeping with how the
other windows commit summaries rather than dumps: re-running the three commands above without
`--only-model-cases` regenerates them.

| arm against the stock reference | identical | steps | mean KL | max KL | top-1 |
| --- | --- | --- | --- | --- | --- |
| **the port** (`parity --trace`) | **10 of 10** | 941 | **1.451e-07** | 3.757e-05 | **1.0000** |
| production's own default arm | 0 of 10 | 191 | 1.086e-02 | 5.651e-01 | 0.9476 |

The step column is `compare_kl.py`'s compared prefix, `min(len(stock), len(candidate), agreeing + 1)`:
for a case that diverges it stops at the first differing step, so production's 191 is how far the two
engines agreed, not how much it generated. The port's 941 is the full length of all ten cases
(128+51+128+85+128+128+128+10+27+128), because nothing diverged. Mean and max KL are therefore taken
over the agreed prefix on the diverging arm -- the same rule on both rows, and the reason a `top-1` of
0.9476 is a statement about agreement rather than about a longer stream.

`compare` reports top-1 logit gap `0.0000` on every traced step of all ten port cases, so there is no
near-tie in the set that a rounding difference could have flipped. Production's arm diverges as early
as step 0 on `thinking-off` (top-1 0.0000 there) and at step 2 on three more. So on the axis the plan
calls quality, measured per step against the arm the parity record is written against, the port is the
faithful engine and the served production lanes are the ones that move bits -- now over ten cases
rather than three.

**Why the served-vs-served gate reads worse, and what that is worth.** The same day's
`lut4_token_gate.py --all-cases --arm stock` run (`results/quality-wide-20261224.json`) prints
`2 of 10 ... attributed: 2 agree, 3 python_served_runtime, 5 unexplained_numerics`. Those two
harnesses are not in conflict; they measure different programs. The gate puts a chat request through
two *servers*, and a server route is a third body of code on each side -- template application,
reasoning split, sampler, session state -- so its exact-text verdict over 128 tokens says something
about the served paths, not about parity. Two checks were run before writing that down rather than
excusing it:

- It is not a reasoning-placement artifact. Splitting both sides at the template's close-thinking
  marker equalises none of the five (`after_thinking` is equal on no case), even though
  `developer-role` looks like placement at a glance: Python answers 413 characters where the port
  answers 45.
- It is not sampling noise. All ten rows on both sides repeated their own answer at
  `temperature=0`, which is what the gate's repeat control exists to establish.

Treat a served-vs-served disagreement as a prompt to run the per-step comparison above, and the
per-step comparison as the parity claim.

## Where a decode forward's time goes (2026-12-24)

`verify_class_timing` on trunk's own tree, rows 2/4/8/16, histories 128 and 2048, 25 rounds
(`results/class-timing-trunk-20261224/class-timing.log`). Medians at 2 rows, the shape a one-token
decode step takes:

| item | ms | share of the 20.06 ms forward | marginal cost per added row |
| --- | --- | --- | --- |
| MoE block | 8.711 | 43.4% | 0.95 ms |
| -- of which routed experts | 5.862 | (part of MoE) | 0.85 ms |
| GDN recurrence | 3.566 | 17.8% | 0.25 ms |
| PLE / hyper-connection | 2.802 | 14.0% | 0.16 ms |
| Attention | 1.390 | 6.9% | 0.34 ms |
| Head | 1.201 | 6.0% | 0.11 ms |
| graph build (host, not GPU) | 3.261 | 16.3% of the round | +0.93 ms across 14 rows |
| sum of the five classes | 17.670 | 88.1% | -- |
| whole forward | 20.063 | 100% | 1.80 ms |

Three things follow, and the row about the earlier tree is what makes the first one worth stating.

**The two timers agree.** Fitting these: 1.80 ms/row with a 16.5 ms intercept. The served harness
fitted 19.8 ms + 1.88 ms/row the same day (`results/pyslope4-20261224-092200/fit.txt`). The slopes match to
4%, and the ~3.3 ms difference in intercept is per-token work outside the timed forward -- sampler,
argmax, cache append, response assembly. The README's standing caveat that "the harness implies ~19.9
ms where the served arm measured 10.508 ms, so class shares are ordinal" was comparing against a
number from an older build; the served AR figure today is 18.2 ms/token, so **the class shares above
are absolutes, not ordinals**. `quiet_gap_window.sh` remains the tool that measures both in one machine
state; it was not run for this, because its pinned input
(`results/fullpack-20261219/ar-short/py-bare.json`) exists only in the `perf` checkout, and generating
it from trunk's Python would have compared trunk's reference against a 98-commit-old engine.

**The 3.3 ms has an owner now, and it is two owners.** `launch-census --phases` times the host spans
inside the engine's own decode loop and drains them in the same callback that measures the round, so
the columns add up instead of merely sitting side by side
(`results/phase-split-20261224/run.log`, lanes pinned off, 24 steps, prompt 64/2,048/8,192):

Spans marked `>` nest inside the one above them and are excluded from the sum, which is why the
sum can be trusted against the wall.

| span | at 64 | at 2,048 | at 8,192 | what it is |
| --- | --- | --- | --- | --- |
| `engine.cache_eval` | 13.363 | 14.685 | 14.483 | waiting for the kernels the forward enqueued |
| `engine.forward` | 2.305 | 2.666 | 2.447 | building the graph, host only |
| `engine.sample` | 1.873 | 1.970 | 1.858 | picking the token |
| > `engine.argmax_eval` | 1.869 | 1.966 | 1.850 | **a second launch-and-wait**, nearly all of it |
| > `engine.argmax_build` / `argmax_read` | 0.003 / 0.001 | 0.003 / 0.001 | 0.003 / 0.001 | node and scalar |
| `engine.on_token` | 0.004 | 0.005 | 0.005 | the caller callback |
| `engine.pacing`, `engine.steer`, `engine.logprobs` | 0.000 | 0.000 | 0.000 | not engaged here |
| round wall | 17.443 | 19.392 | 18.827 | one emitted token |
| sum of top-level spans | 17.435 | 19.381 | 18.820 | |
| **unattributed** | **0.009** | **0.012** | **0.008** | host work outside every span |

Four conclusions, in the order they matter.

- **Nothing is missing.** Top-level spans account for 99.95% of the round, so the subtraction that had
  been carried as "3.3 ms outside the forward" is closed: there is no fourth bucket of hidden work.
- **~4.2-4.6 ms/token is host time that does not scale with prompt length** -- graph build ~2.3-2.7 ms
  and the sampler ~1.9 ms, together ~24% of a token. Against production's ~9.5 ms fixed, this is the
  first place to look.
- **The sampler is not doing host work: the round waits for the GPU twice.** Of `engine.sample`'s
  1.97 ms, 1.966 is `chosen.eval()` and 0.004 is everything else. `Engine::step` already evaluated the
  logits, then `greedy` builds an `argmax` node and evaluates *it*, which costs another command-buffer
  launch and sync. Folding the argmax into the forward's own evaluation -- returning the id alongside
  the logits -- is a small, contained change worth ~1.9 ms/token, and it is measurable with the parity
  gate because the id must not change.
- **The thermal pacing hook costs nothing, measured not assumed**: production publishes no governor
  delay (`/health` shows `max_requested: false`, pressure `nominal`) and the span reads 0.000 ms.

**The port is not slower than Python's generator.** The same run that produced the parity table timed
each side's wall clock, and the port beat Python's in-process greedy decode on **10 of 10 cases** —
41.2-53.9 tok/s against 30.3-41.0, a ratio of 1.17-1.69 (`compare-port-vs-stock.json`). Read this
against the server-vs-server numbers, where the port is 80-85% of production, and the two are not in
conflict: production's *served* AR path is faster than Python's own in-process path, because it carries
compiled-program replay and drafting that `reference.py` never touches. So the deficit is not raw
kernel speed on the GPU -- it is per-token host work on the port's serve path, which the numbers above
put at ~3.3 ms/token outside the forward plus 3.3 ms of graph build inside it.

**This is not the phase-8 speed gate.** In-process figures have misled this port before: a tok/s taken
against `generate_ar` is not the server-vs-server number the plan asks for, and the phase-8 claim must
stay measured through the two servers (`bench_port_fixes.py`, `port_flag_window.sh`). What the
in-process pair buys is a direction, not a verdict.

**The tree mattered more than the difference being sought.** The same tool run from `perf`
(`results/class-timing-20261221-084227`) reports 2 rows at 21.892 / **31.001** ms with build 5.886 --
a median 41% above its own minimum, and nearly twice the host-side build cost. Trunk reports
19.800 / 20.063 with build 3.261. That is why `class_timing_window.sh` and `quiet_gap_window.sh` now
default to the tree they were run from and log it: a per-forward cost model fitted to an unnamed
engine is not a measurement.

**What the deficit is made of.** Two measured served fits, same machine, same pack, 2026-12-24
(`results/pyslope4-20261224-092200/fit.txt`): the port is
**19.8 ms + 1.88 ms/row** at short prompts where production is **9.5 ms + 1.70 ms/row** -- a ~10 ms
fixed gap with comparable slopes, wider at length (20.8 vs 14.8 fixed at 2,048; 21.1 vs 13.2 at
8,192). Inside the port's own forward the fixed part breaks down, in order of size, as:

- the MoE block, 8.7 ms of the 20.1 ms round. The launch census says this is not launch count -- the
  port dispatches ~43% *fewer* graph steps than qwen4 and pays ~2.3x per dispatch -- so it is work per
  dispatch in the LUT4/affine dequant path;
- graph build, 3.3 ms of host time inside the round, which grows only to 5.2 ms across fourteen added
  rows. Production replays compiled programs and does not pay it per forward;
- ~3.3 ms per token outside the timed forward entirely (the served intercept 19.8 less the harness's
  16.5): sampler, argmax, cache append, response assembly.

Halving the MoE block and dropping the graph build accounts for most of the 10 ms. None of it is a
fused-lane port, and the fused lanes measured inert.

## The MoE block is bytes per launch, not dispatch count -- and the lane that fixes it is stamped on (2026-12-24)

The class breakdown puts **8.711 ms of a ~19 ms token in the MoE block** (43.4% of the round). Priced
against the pack's own geometry (`config.json`: hidden 2048, `moe_intermediate` 512, 256 experts,
`top_k` 8, 40 layers, group 32, `lut4_lm` 4-bit, with `mtplx_recipe.dn8_layers` where down is 8-bit):

- **641 MB of expert weights are read per token** (16.02 MB per layer across the 8 routed experts).
- At the 478 GB/s this same log measures, that is a **1.34 ms floor**.
- The measured 8.711 ms is **~74 GB/s achieved, 6.5x off the roofline** -- ~218 us per layer for three
  projections over eight experts, ~9 us per ~668 KB expert-matrix.

This contradicts a conclusion this file recorded and acted on. When the launch census showed the port
issuing ~43% **fewer** graph steps than Python while still being slower, the plan to "port the coalesced
LUT4 lane for speed" was retired. That inference was wrong: fewer launches does not imply better bytes
per launch, and a 6.5x roofline gap is a statement about how reads are arranged, not how often they
start.

**What production ran that the port did not** (until 2026-12-25, see "Python's fused expert block in the
port"). `MTPLX_QWEN4_MOE_COALESCED` is Python's
`mtplx/kernels/moe_grouped_verify.py` -- "Class-A bit-exact expert-coalesced + shared-fused MoE verify
kernels", fusing the routed experts, the shared expert, the weighted combine and the optional
hyper-connection write across widths M=1..16. Two facts about it were missing until today:

1. **Production arms it without anyone exporting it.** `qwen4_moe_coalesced_enabled()` defaults to
   `False`, but the server stamps its own lanes: `mtplx/server/openai.py` calls
   `fast_lane_env_stamp(family, capabilities=...)` and applies each key only where the operator exported
   nothing (`if not str(os.environ.get(key) or "").strip()`). For `qwen4_exp` and `qwen4_moe` that stamp
   sets `MTPLX_QWEN4_MOE_COALESCED=1` along with `MTPLX_QWEN4_QPRODUCT`, `MTPLX_ROW_STABLE_QPRODUCT`,
   `MTPLX_PLE_FAST_DECODE` and `MTPLX_QWEN4_DEFERRED_GDN_COMMIT`. None of them appears in the recorded
   `production.env`, which holds seven operator exports. Resolved view:
   `results/lane-speed-20261224-125728/effective-env.json`.
2. **It is worth about 40%.** `results/lane-speed-20261220-091612`: Python's default arm 13.54 ms/token
   at 2,048 versus `coalesced-off` 18.92 (+39.8%), and `pair-off` 19.06 (+40.8%). The same table already
   placed the port inside that picture: **`port-ar` 19.79 ms/token against `all-off` 19.57** -- the port
   sits essentially at *Python with the lanes off*. Its gap to production is not a general trunk tax; it
   is specifically the lanes the stamp turns on.

**Re-measured from trunk the same evening, with the effective view armed.**
`results/lane-speed-20261224-125728` (one tree, one binary `96dcb457f9a851d4`, 12 arms, two rounds, greedy,
`rust_outputs_identical: true`). The window died at 13:19:05 in its own ledger print -- its file had been
swapped under it mid-run, and bash reads scripts by byte offset -- but the driver had already returned
`rc=0` with a complete JSON, so the table below is that file, tabulated after the fact.

| arm | ms/token @61 | @2,048 | @8,192 | vs Python default |
| --- | --- | --- | --- | --- |
| Python default (stamp armed) | 12.78 | 13.91 | 14.30 | -- |
| Python `coalesced-off` | 17.35 | 18.60 | 18.72 | **+30.9% … +35.8%** |
| Python `pair-off` (`FUSED_GATE_UP=0`) | 18.36 | 19.51 | 19.72 | +37.9% … +43.7% |
| Python `all-off` | 18.08 | 19.24 | 19.45 | +36.0% … +41.5% |
| Python `stock` (nothing stamped) | 22.53 | 24.11 | 24.23 | +69.4% … +76.3% |
| **port AR** | **16.78** | **17.61** | **18.02** | **+26.0% … +31.3%** |

The port is *faster* than Python with coalescing unarmed (−0.57 to −1.00 ms/token) and slower than Python
with it armed by +3.72 to +4.00 ms/token, while coalescing is itself worth +4.42 to +4.57 ms/token to
Python. Read together: the port's served deficit sits inside that one lane, and the port already recovers
about a millisecond of it elsewhere.

**Four of the stamped lanes cost time at decode, which the stamp cannot know.** Turning each off made
Python *faster*: `rowstable-off` −4.3%, `qproduct-off` −3.8%, `gdn-defer-off` −3.5%, `h32-off` −2.0% at
2,048 (`ple-fast-off` −2.5% there and +0.2% at 8,192; `qsa-qkv-off` −2.8% / +0.7%). A
`fast_lane_env_stamp` is a static table keyed on family and capabilities, so these decode-shaped
regressions are armed regardless of row count. That is a production question rather than a port one, but
it is why "match production's configuration" and "beat production" are different targets.

**Tractability, with the cost named.** The port already launches Metal kernels through
`mx.fast.metal_kernel` (`lut4/kernels.rs` caches `FWHT32_KERNEL` and `TILES_KERNEL` per thread), so this
is kernel-source work rather than new plumbing. Python's file is 7,854 lines with siblings
`moe_staged_nax.py` (3,979) and `moe_persistent_m27.py` (2,756); the decode-relevant subset is much
smaller -- M=1..8, routed plus shared fused.

**Corrected: that subset is not gated bit-exact on *this* pack's weights.** This section previously said
"because the lane is Class-A bit-exact the gate is pass/fail, not a tolerance". The module is registered
Class A (`launch_cuts.register(CUT, "A", …)`, `moe_grouped_verify.py:7803`) and its *construction* is
bit-exact for affine packs, whose install self-check compares against a compiled stock forward with
`bits_equal` (`:7671`). But for `lut4_lm` -- the served pack -- the self-check compares against
`_lut4_block_reference`, an independent float32 dequant, under `_lut4_outputs_close`: **`cos >= 0.9995`
and `rel_l2 <= 0.03` in bf16** (`:7496-7517`, `:7637-7677`). So Python itself accepts a tolerance here.
A port that reproduces the kernels exactly still has to clear the port's own harder bar -- `compare` at
10 of 10 identical token ids -- which the fused kernels are not promised to do, because reproducing MLX's
`argpartition` slot order and its `silu`/sigmoid rounding inside a custom kernel is where identity is won
or lost. Two ways that could be settled rather than argued: read the packed nibbles through MLX's own
dequant and let the fused kernel only arrange work, or accept Python's tolerance and report the port as
*differently-rounded but closer-to-f32* than production -- a claim that must not be written as parity.

**Ordering that follows from the measurements:** MoE coalescing first (5.4 ms of headroom above a 1.34 ms
floor), compiled-step replay second (~2.4 ms, and it needs the cache restructure below), the sampler
residual last -- after PR #81's fusion that span is GPU time surfacing at the first read, so reordering
further cannot help, and it belongs with the kernel work.

`lane_env_contrast.py` is the tool that found this. It resolves the stamp from the same code the server
runs, merges it with the operator exports under the server's own precedence, and reports per arm whether
an assignment is a contrast at all. It returns **unknown** rather than **null** for
`MTPLX_FUSED_GATE_UP`, `MTPLX_PREFILL_MOE_FUSED_OUT_H32` and `MTPLX_FUSED_QSA_QKV`, which are read
"on unless explicitly falsy" by rules outside the stamp -- calling those null would have refused three
genuine contrasts, and a checker that reddens correct work is its own defect.

## Cutting 427 dispatched nodes out of a forward bought nothing measurable, and the census had been blind to 480 more (2026-12-24)

Three findings, in the order they were forced out of the instruments.

**1. The launch census cannot see un-counted work, and the route plan was un-counted.**
`launches::Census::total()` is the *sum of the sites it was told about* (`launches.rs` says so in its own
doc comment: "the total is the sum of the sites rather than a separately incremented number").
`RoutePlan::build` called `flatten`, two `argsort_axis` and a `take_axis` bare -- no `stock_step!`, no
`launches::note` -- so PR #83's sharing was invisible to the one instrument used to judge it. Two censuses
of the same arm therefore read 1,884 steps apiece and looked like a null result. They were not a null
result; they were a blind instrument. The true one-row AR decode baseline, with those four nodes counted at
the site that builds them, is **2,044**.

**2. The test that "proved" #83 compared a cold arm with a warm one.** It ran the unshared block first and
the shared block second, and the six sites that vanished -- `lut4.bind.placeholder` ×3,
`lut4.schedule.ones` ×1, `lut4.schedule.zeros` ×2 -- are precisely the per-thread constants `reused()`
caches for the life of the process. The second arm would have looked cheaper had it shared nothing at all.
The rewritten test warms every arm before measuring it, splits into three arms so each lane is charged only
for its own sites, and asserts identical output elements: **42 → 34 → 20 steps per block** (nothing /
ordering shared / ordering + schedule shared), with `lut4.route_plan.argsort` and
`lut4.schedule.cumsum` counted separately so a saving cannot come from somewhere unaccounted.

**3. A new lane, and the honest verdict on it.** `MTPLX_LUT4_SCHEDULE_SHARE` (on unless exported falsy)
lets a block's three tile launches share the `schedule()` result -- a scatter, two prefix sums, two
concatenations, an add and a floor divide, seven nodes per launch over identical routes, which was 676 of
2,044 counted steps a token. Per block: gate and up have the same tile-row count and down does not, so the
lane builds one schedule per distinct `bm` instead of one per launch.

| measure | off | on | |
| --- | --- | --- | --- |
| counted steps / one-row AR forward | 2,044 | **1,617** | −427 |
| `lut4.schedule.*` sites / forward | 676 | 268 | −408 |
| `engine.cache_eval` ms, 2 paired rounds @2,048 | 13.82, 13.61 | 13.02, 13.78 | unresolved: within-arm spread 0.77 ms |
| `engine.forward` ms (host build) | 2.60, 2.44 | 2.52, 2.44 | none |
| in-process tok/s, mean of 10 cases | 55.1, 54.4 | **55.7, 55.5** | **+1.1%, +2.0%** |
| token ids, 10 cases vs the Python trace | -- | **10 of 10 identical, top-1 gap 0.0000** | -- |

The two instruments disagree only in resolution, not in direction: the census's per-round timer cannot
separate the arms at 2,048 tokens, while the paired in-process run favors the lane in **17 of 20**
case-pairs across two rounds. Read the tok/s row with its flaw attached, though -- the sweep wrote
`sp-<round>-<arm>` for an arm sequence of on,off,off,on, so the third cell overwrote the second and the
fourth overwrote the first: what survived is one value per arm per round, and *within* each round the on
arm always ran last. A +1.1%/+2.0% drift that always benefits the later cell is exactly what this
repository's own rule refuses to call a result. **The lane ships for the demonstrated graph reduction;
the speed claim waits for a served window that alternates and does not collide on filenames.**

**Dispatch count is not this port's cost** -- and that conclusion does not depend on the contested row. It
comes from three independent directions: the census (the port issues ~43% fewer dispatches than Python and
is still slower), the roofline (74 GB/s achieved against 478 available), and a controlled removal of 427
dispatches that moves nothing the decode timer can resolve. The fused-kernel work therefore stands first in
the ordering, and the schedule lane is kept for what it demonstrably is -- less graph to build, less
allocator churn -- rather than sold as the millisecond it has not yet been shown to earn.

Also settled: the port had never read `MTPLX_QWEN4_MOE_COALESCED` (it does since 2026-12-25). It was not in
the port's environment surface at all. The lane is unimplemented in the port, not armed-and-inert, which is what makes it the
right next target rather than a configuration question.

## Python's fused expert block in the port (2026-12-25)

`crates/mtplx-mlx/src/moe_grouped.rs` launches the kernels of `mtplx/kernels/moe_grouped_verify.py`: routing,
the routed and shared experts, their weighted sum and the hyper-connection write in three launches at 1 to 3
rows and four at 4 to 10. It serves the Optimized-Speed pack's trunk and its MTP head (affine experts, by two
routes of their own) on a tensor-unit GPU. The Quality pack and a plain call of more than 10 rows keep the stock
block. On unless
`MTPLX_QWEN4_MOE_COALESCED` says off, as on Python's server; `FusedExperts::force` picks an arm per thread.

**The kernels are Python's text.** `moe_grouped_ref.py` runs Python's own launch functions and records the text
they compile. The text varies with the row count in a few integers only, so eleven templates give back Python's
bytes at every width from 1 to 10, and the tests require that, the grids, and the bits of every output.

**The gate is Python with only this lane on.** Bits move (the router's logits by about 1/256 of their size), so
the stock arm no longer grades the default port. On the 4-layer slice, ten prompts of 26 to 33 tokens, 128
tokens each, `stock.env` plus `MTPLX_QWEN4_MOE_COALESCED=1 MTPLX_FUSED_GATE_UP=1` on both sides:

| port arm | against | identical |
| --- | --- | --- |
| lane on | Python, only this lane on | 10 of 10 cases, 1,280 of 1,280 steps (top 5 logits and logsumexp) |
| lane off | the same file | 0 of 10, from step 0: the control |
| lane off | Python's stock arm, `cases.json`, 48 tokens | 10 of 10 |

**Keep the prompts at 33 tokens or fewer.** Python's `MTPLX_FUSED_GATE_UP=1` alone changes the prefill of a body
of more than 32 rows (unchanged at 32, changed at 33) while the port's pairing is bit-inert, so on longer
prompts the two sides differ from the first token whatever the expert lane does. That is the "mechanism still
unnamed" of the pairing section below, narrowed to the paired prefill; it is not ported.

**A verify takes three launches at any width.** Python's wide kernels do not give a row its one-row bits: the
routed experts do, the router's logits and the shared gate and up do not. A greedy verify has to equal the
one-row steps it stands for, so under `RowStable` the one-row text runs once for every row inside the same three
launches, 17-row drafts included. The tests hold every width to the one-row launches bit for bit.

**Starting the GPU during the build.** `MTPLX_QWEN4_LAUNCH_AHEAD=N` hands MLX a decode forward (one token, a
drafted verify, a few lanes) every `N` layers while the host builds the rest
(`crates/mtplx-qwen4/src/launch_ahead.rs`); the block drafter's own layers go the same way. MLX descends into
unscheduled inputs only, so nothing is computed twice, and the same 1,280 steps are identical at `N=1`. It was off
until 2026-12-26 and is now 1, by the table in "Where a block-drafted round's time goes" below. `0` turns it off.

`cargo run --release -p mtplx-engine --example decode_arms -- PACK PROMPT_TOKENS ROUNDS none experts all all+10`
times arms in one process, in rotated blocks of one generation: `none`, `experts`, `reads`, `steps` or `all`,
joined by commas, with `+N` for a launch every `N` layers.

## The rest of Python's lanes in the port (2026-12-25)

Each is on by default, has the switch Python's lane has, and can be forced on or off for one thread
(`Fused::force`), so that one process runs both arms. "Same bits" means as the port's launch-by-launch chain,
which matches Python's stock arm; a lane that claims it proves it on this GPU at first use or in its test.

| lane | switch | what it replaces | bits |
| --- | --- | --- | --- |
| stream reads, 1 to 17 rows (`stream_read.rs`) | `MTPLX_QWEN4_HC_VERIFY_READ` | a hyper-connection read and the write before it, in three launches | same |
| GDN step, 1 to 16 rows (`gdn_step.rs`) | `MTPLX_FUSED_GDN_STEP` | everything between a GDN layer's projections, in one launch; a commit of the first rows is one more | same |
| draft vocabulary (`draft_vocab.rs`) | `MTPLX_FRSPEC_DRAFT` | the MTP head's drafts read a 4-bit head cut to the tokens Python keeps | drafts only: the verify decides every token |
| draft pipeline (`mtp.rs`) | `MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE` | each depth launches as soon as it is built | same |
| prompt GDN rows (`gdn_prefill.rs`) | `MTPLX_QWEN4_GDN_PREFILL_PREWORK` | conv, silu, split and norms before the recurrence in one launch, the gated norm after it in another | same |
| prompt stream reads (`wide_read.rs`) | `MTPLX_HC_PREFILL_NAX` | the read of 32 or more rows in three launches | Python's own wide read's, not the stock arm's |
| prompt experts (`moe_combine.rs`) | `MTPLX_QWEN4_MOE_PREFILL_COMBINE` | token rows rotated once and read through the sort's map; unsort, weights, sum and shared expert in one launch | same |
| prompt projections (`mtplx-mlx/src/wide_rows.rs`) | `MTPLX_QWEN4_PREFILL_DQ_GEMM` | dequantize once, then a dense multiply | same, from 512 rows and 2,048 outputs |
| launches inside a chunk | `MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL` | a chunk of 1,024 or more rows starts every 4 layers while it is built | same |
| block drafter (`block_kernels.rs`) | `MTPLX_BLOCK_DRAFTER_FUSED_KERNELS` | a drafter layer's split, norms and rotation, its attention and its gated convolutions, one launch each; the ring is read in place | Python's kernels': drafts only |
| block drafts' vocabulary (`draft_vocab.rs`) | `MTPLX_BLOCK_DRAFTER_COMPACT_HEAD` | block drafts read the 65,536-row 4-bit head the MTP head's drafts read, not the 248,320-row 8-bit one | drafts only |
| sampled verifies (`FreeRows`) | `MTPLX_ROW_STABLE_SAMPLED_VERIFY=1` turns it off | a sampled round's rows are computed together, not each as its one-token step | not one-token decode's, as in Python |

**On the 4-layer slice.** Long prompts of 99, 381, 1,109 and 2,715 tokens, 24 tokens each: with every same-bits
lane on, the port equals Python's stock arm in 4 of 4; with the wide read on both sides, 4 of 4 again, where
Python's wide read differs from its own stock arm in all four. The ten short prompts stay at 10 of 10 in both
expert arms.

**The dense multiply needs a bound Python's rule does not state.** `_prefill_dq_gemm_applies` asks for 512 rows.
MLX splits a small product along its inner dimension and adds the parts, by one rule for a dense call and another
for a quantized one, and where only one of them splits the two round differently: at 1,024 rows and 2,048 inputs,
97,949 of a 256-output projection's 262,144 values. From 2,048 outputs neither splits, so the port's lane starts
there. The first version, with the rows alone, moved the 1,109- and 2,715-token prompts.

**The narrow tile plan serves prompt chunks too.** `portwide-20261224` had already measured it: 42 and 50 ms off
the first token at 8,249 prompt tokens, 10 and 11 ms at 2,105, same text. It is now the default for unfolded
launches below 128 routed rows an expert (a 2,048-row chunk has 80). A 4,096-row chunk has 160 and keeps Python's
plan until one is timed.

**Sampled requests can draft with the MTP head.** `serve --mtp-depth N --sampled-speculation` drafts from the
head's own distribution and accepts by chain rejection, as Python's MTP mode does. Production does not use that
mode: with `MTPLX_SPECULATION_MODE=auto` it serves this pack with the block drafter, at widths 4 and 8, and
falls back to the head. Its counterpart in the port is `--block-width N --sampled-speculation`.

**The rows' laws come from two launches (`ranked.rs`)**, Python's `metal_topk_logprobs`: the first keeps the best
entry and the mass of every 128 entries, the second ranks the best 64 or fewer from the runs that can hold them.
The port's first version ranked a row in one threadgroup, which read the row again for every rank: 2.0 to 5.1 ms
where Python's took 0.4 to 0.7, on the same rows. The launch also draws; the host repeats the draw in float64 and
cuts the chain where the two differ. Both sampled rounds launch these reads with the verify itself.

**A block of drafts is Python's, bit for bit, at width 4.** Given the same taps, anchors and ring (5, 300, 2,047
and 2,600 positions), the port and Python's own drafter gave the same 16 candidates a row in the same order and
the same proposal law to 4e-16, in 12 of 12 cases, with the 4-bit head production installs and again with the
whole one. At widths 6 and 8 they agree on most tokens and not on bits: from 5 rows Python multiplies by its own
4-bit kernel (`nax_q4_matmul`), which the port does not have. In production's log, 97% of
the rounds of 234 answers ran at width 4.

The taps are Python's too. On a six-layer slice of the pack, with the drafter tapping layers 1 to 5, the port's taps
of 10 prompts equal Python's bit for bit when both run the last prompt token as its own step, and from Python's own
taps the port drafts Python's own tokens. Python's block-drafted run computes that last token with the rest of the
prompt, which rounds differently, so whole answers of the two part where its own answers leave its plain decode. The
layer before the n-gram table's (layer 0 here) is no tap to test with: Python reads its stream before the table's rows
are added, the port after. Production taps layers 19 to 35.

**What a sampled verify gives up.** On the slice, against one-token decode over 240 positions, rows computed
together are off by a mean KL of 1.0e-4, with every lane on and with none, so it is the cost of several rows and
not of the kernels. A row does not change with the drafts after it
(`a_free_row_does_not_read_the_drafts_after_it`).

**The law tests hold the rows to one-token decode's.** With free rows, 4,000 draws a side gave a chi-square of 182
over 27 degrees, and one prefix was all of it: a near tie at the edge of the test's top 3, which rounding turned
over, so one survivor stood in for another. The stock multi-row forward turns the same tie over. With the rows
held, the same draws give 35 over 26. The committed tests run 500, for the MTP head and for the block drafter. No
draft is accepted on the 4-layer slice, so it tests rejections only. On 6 layers some are, and the law holds with
them: 25.3 over 26 for the block drafter (6 accepted), 26.1 over 26 for the MTP head (97 accepted).

**Two bugs these tests found, on `main` since 71e8e9e1 (2026-12-24).** A sampled request on the solo one-token
path took the step's argmax, so it was greedy whatever its temperature. And a lane that left a batch could emit
the argmax its last solo step had left behind. Both are fixed; sampled one-token timings of the port from that
commit on measured greedy decoding.

**None of these milliseconds are measured on a quiet machine yet.** Three examples rotate arms in one process on one
loaded pack, so their paired differences hold up better than their totals: `decode_arms` (a one-token step),
`verify_arms` (a drafted verify, rows held or free) and `draft_arms` (a block of drafts; the 4-layer slice is enough
for it, because a slice holds the whole drafter). Under other sessions' load, 100 rounds of `draft_arms` at width 4
had a draft at 6.9 ms with neither drafter lane and 3.8 with both, faster in 91 of them.

## Where a block-drafted round's time goes (2026-12-26)

Slices of the served pack (its first 6 or 12 trunk layers and the whole drafter), beside production, load 5 to 9.
Paired arms of one process are good; totals are not, and nothing here is a full-pack figure.

**The GPU waited for the host.** A round reads its drafts on the host before it can build the verify, and the verify
was built whole before it was launched. Launching each layer as it is built, 12 layers, median ms:

| launch every | one token | verify, 4 rows | block draft of 3 |
| --- | --- | --- | --- |
| whole | 4.57 | 6.15 | 1.54 |
| 1 layer | 3.98 | 5.43 (60 of 60 rounds faster) | 1.27 (80 of 80) |
| 2 layers | 4.10 | 5.58 | 1.41 |
| 3 layers | 4.26 | 5.61 | 1.45 |
| 5 layers | 4.27 | 5.73 | |

So one layer is the default. Three other ideas gained nothing, in paired arms too:

- launching the first layers one by one and the rest in pairs;
- launching a commit as soon as it is decided;
- raising the engine thread's scheduling class, as Python does (`MTPLX_GENERATION_QOS`): at load 18 to 28 the two raised
  classes beat the default one in 78 of 160 blocks of rounds.

**What Python still has.** Production's overlay carries the compiled replay engine; a checkout without it runs its
rounds unreplayed, so time the port against `BENCH_PYTHON_PATH=$HOME/.mtplx/overlay-hol/pkg` only. The engine's own
report for 12 layers: a verify of 4 rows is 255 launches, 4.77 ms of GPU and 5.12 ms in all; a draft is 123 launches,
1.14 and 1.28 ms. The port's verify is about 275 steps and 4.96 ms of GPU. With every layer launched as it is built
the port is bound by the GPU, so what is left is launches, not the host:

- Python commits a GDN layer's kept rows inside the next verify's own launch (`gdn_deferred_verify`); the port runs
  one launch a layer for them.
- Its sparse attention takes fewer launches (the QSA cuts named as not ported).

**Reading a served comparison.** Python ends an answer 35 to 50 ms after its last token, and the driver's
`decode_ms_per_token` holds that: 0.2 ms a token over 256 tokens, 2 ms over 26. `server_timings` in each run has the
server's own decode time, without it.

## Drafting from the prompt when the answer repeats it (2026-12-26)

A block-drafted lane looks for its last 10 generated tokens in the prompt before each round. On a match the prompt's
continuation is verified in place of the drafter's block (`mtplx-engine/src/copy.rs`, Python's `_PromptCopy` and
`PromptIndex`). A lane of 4 rows goes to 8 after a copy that held in full, on a GPU with tensor units.
`MTPLX_CONTEXT_COPY=0` or `MTPLX_CONTEXT_COPY_BATCHED=0` turns it off; `MTPLX_CONTEXT_COPY_BATCHED=shadow` counts the
matches and copies nothing. The counts are in a response's speculation statistics under `context_copy`.

**One stream, greedy, copying on and off.** Speed pack, 512 tokens, 5 pairs a row in alternating order, one process,
`MTPLX_GPU_KEEPALIVE=0 MTPLX_WIRED_LIMIT_BYTES=1`. "Repeats" asks for the file in the prompt again with a small edit;
"other" asks a question about the same file.

| prompt | rows | on, tok/s | off, tok/s | on / off, median (lowest to highest) | on faster | verifies, on / off |
| --- | --- | --- | --- | --- | --- | --- |
| repeats, 3,189 tokens | 4 | 279 | 169 | **1.69** (1.44 to 1.76) | 5 of 5 | 72 / 139 |
| repeats, 3,189 tokens | 8 | 186 | 121 | **1.59** (1.10 to 1.70) | 5 of 5 | 67 / 97 |
| repeats, 12,872 tokens | 4 | 223 | 129 | **1.70** (1.42 to 1.83) | 5 of 5 | 74 / 156 |
| repeats, 12,872 tokens | 8 | 175 | 95 | **1.86** (1.72 to 2.13) | 5 of 5 | 73 / 120 |
| other, 3,205 tokens | 4 | 80 | 74 | 0.93 (0.79 to 1.10) | 2 of 5 | 255 / 255 |
| other, 3,205 tokens | 8 | 59 | 56 | 1.06 (0.96 to 1.09) | 4 of 5 | 241 / 241 |
| other, 12,890 tokens | 4 | 51 | 66 | 0.81 (0.60 to 1.02) | 1 of 5 | 236 / 236 |
| other, 12,890 tokens | 8 | 49 | 48 | 0.94 (0.78 to 1.07) | 1 of 5 | 222 / 222 |

- **Tokens.** All 80 runs gave the one-token lane's tokens. `a_copying_block_lane_gives_the_one_token_tokens` passes on
  the Speed and the Quality pack, at 4 and 8 rows.
- **The repeating rows** hold beyond the noise: on was faster in 20 of 20 pairs, and the verify counts say why. In a
  second run, at load up to 96, it was faster in 12 of 12.
- **The other rows are not a cost of copying.** No probe matched, so both arms ran the same rounds, and what the code
  adds there is the lookup: 22 us once for 12,890 tokens and 10 ns a round, timed alone, against verifies of 17 to 64
  ms. Switched on and off between the rounds of one answer, copying costs nothing that shows (below).
- **The speeds are not a quiet machine's.** Load was 11 to 27, beside production and other sessions' builds, and the
  verify alone moved up to twofold between runs of one row. Rows of different widths ran minutes apart: with the widths
  interleaved, 8-row verifies took the same time in a 4-row lane as in an 8-row one.
- **Not measured:** a sampled stream, more than one stream. Python is timed on the same prompts below.

To repeat it, with the model-load lock held (`src/copy/timing.rs` has the switches):

```text
MTPLX_COPY_TIMING_PACK=<pack> MTPLX_COPY_TIMING_PROMPTS=<file> cargo test --release -p mtplx-engine context_copy_timing -- --ignored --nocapture
```

**Against Python on the same prompts: the port copies as Python 3.1.0 does, and does not match its speed.** Both servers
behind one HTTP client, one greedy stream, 512 tokens, copying on, 9 rounds of 2 requests with the order of the servers
rotated. Tokens a second from the first text to the last, so prefill is left out; medians, and each ratio pairs requests
of one round. A line of its own opens every prompt, which is why they are 5 tokens longer than above.

| prompt | rows | port | Python 3.1.0 | port / Python, median (lowest to highest) | port faster |
| --- | --- | --- | --- | --- | --- |
| repeats, 3,194 tokens | 4 | 219 | 226 | 0.96 (0.39 to 1.29) | 6 of 16 |
| repeats, 12,877 tokens | 4 | 201 | 241 | 0.85 (0.67 to 1.26) | 2 of 16 |
| other, 3,210 tokens | 4 | 75 | 118 | **0.63** (0.51 to 0.94) | 0 of 16 |
| other, 12,895 tokens | 4 | 76 | 122 | **0.61** (0.46 to 1.10) | 1 of 16 |
| repeats, 3,194 tokens | 8 | 258 | 319 | **0.82** (0.46 to 0.95) | 0 of 18 |
| repeats, 12,877 tokens | 8 | 239 | 327 | **0.72** (0.48 to 0.92) | 0 of 18 |
| other, 3,210 tokens | 8 | 71 | 93 | **0.77** (0.46 to 0.93) | 0 of 18 |
| other, 12,895 tokens | 8 | 69 | 88 | **0.75** (0.45 to 0.98) | 0 of 18 |

Eight rows is Python's default for a greedy stream; 4 is `MTPLX_BLOCK_DRAFT_WIDTH=4`. Production still serves Python
3.0.0, whose block lane does not copy. Against it, the port at 4 rows:

| prompt | port, 4 rows | Python 3.0.0, 8 rows | port / Python, median (lowest to highest) | port faster |
| --- | --- | --- | --- | --- |
| repeats, 3,194 tokens | 219 | 225 | 0.92 (0.41 to 1.28) | 8 of 18 |
| repeats, 12,877 tokens | 201 | 179 | **1.13** (0.92 to 1.46) | 14 of 18 |
| other, 3,210 tokens | 75 | 95 | 0.82 (0.65 to 0.99) | 0 of 18 |
| other, 12,895 tokens | 76 | 90 | 0.84 (0.65 to 1.23) | 3 of 18 |

- **The copying is the same, the verify is not.** At 8 rows the repeating answers took 67 to 71 verifies in the port and
  68 to 72 in Python, and every answer to a repeating prompt had the same text on every server. A round of the other
  prompts, at a load of 12 or less, took 23.7 ms in the port and 16.2 in Python at 4 rows, 28.9 and 23.0 at 8.
- **At 4 rows the port widens and Python does not.** After a full copy the port verifies 8 rows, so a repeating answer
  took it 72 to 74 verifies against Python's 132 or 133. That is what keeps those two rows close.
- **The machine never stayed quiet.** Load was 8 to 55, half of the requests between 12 and 27, beside production and
  other builds. Load slows the port more than Python: from 12 or less to over 30, a 4-row round went from 23.7 to
  36.7 ms in the port and from 16.2 to 19.7 in Python. The table therefore probably overstates the gap. At a
  load of 12 or less, 3 to 8 requests a cell, the port at 4 rows ran the four prompts at 276, 230, 86 and 89 tokens a
  second (in the order of the second table), Python 3.1.0 at 8 rows at 337, 330, 97 and 89, and Python 3.0.0 at 231,
  182, 99 and 93.
- **Copying on and off, again.** In the same rounds, at 4 rows, on was faster in 34 of 36 pairs on the repeating prompts
  (medians 1.46 and 1.74). On the others it was faster in 15 of 36 (medians 0.95 and 0.98), and in 2 of the 14 pairs
  with both loads under 18, median 0.84.
- **Where nothing matches, a round costs the same with copying on.** Switched between the rounds of one answer at 4
  rows, in blocks of four (on off off on, then the reverse), on ran at 1.008 of off's speed (95% interval 0.995 to
  1.023, 976 blocks, 16 answers of 512 tokens): 1.012 (0.988 to 1.031) at 3,205 tokens and 1.005 (0.986 to 1.028) at
  12,890. The same blocks with copying off throughout gave 0.993 (0.980 to 1.007). The text was the same every time.
  Load was 55 at the start and 60 at the end, which such close pairs share. The test that switched it ran in process
  with a wired limit of 1 and is not in the tree: it calls `with_context_copy` before every `lane_step`.
- **Whole answers cannot show it on this machine.** 48 pairs in one process, the order swapped, gave 0.96 (0.91 to
  1.01), and 8 rounds of separate servers in a balanced order 0.92 (0.80 to 1.11), at loads up to 71; neighbouring runs
  of one setting differed as much. Why on was slower in the 14 calm pairs is not known. The 8-row rounds that its server
  had also run do not seem to be the reason: with the repeating prompts mixed in, on against off was 1.02 (0.88 to
  1.17).
- **Settings.** All: Speed pack, MLX 0.32.2, `MTPLX_GPU_KEEPALIVE=0 MTPLX_WIRED_LIMIT_BYTES=45900000000`, one model copy
  at a time, every prompt sent once untimed first. Port: `serve --block-width 4` or `8`. Both Pythons: production's own
  arguments and environment, less its port, with `--fan-mode default --ssd-session-cache off --no-auth`. 3.1.0 ran from
  this tree with its native engine (0.7.0) built from it; without that module it does not copy at all. One 3.1.0 run at
  4 rows is missing: its memory guard cancelled the first request, so nothing was timed.

**Upstream `1296652a` (tighter 4-bit tile schedules for wide verifies): no, do not port it.** It starts at 136 routed
pairs, 17 rows at 8 experts a row, and nothing in the port verifies that many:

- a block lane's copies stop at 8 rows, 64 pairs;
- greedy copies on Python's MTP lane stop at 8 rows too while row-stable verify is on, its default (`generation.py`,
  the `min(_cb_klen, 7)` cap), because wider attention leaves the kernel whose rows equal one-token decode's;
- and the port's row-stable mode never takes the sorted experts path the commit speeds up (`SparseMoe::switch_glu`), at
  any width.

Only sampled copies on the MTP lane, which go up to 25 rows in Python, would reach it. The port does not copy there.

**Update (2026-12-27): the acceptance guard.** The lane now carries Python's MTP-copy
acceptance feedback: an EMA of each copied block's accepted fraction, a suspension for 64
generated tokens after three poor rounds (doubling to 4,096, reset on a paying round),
and `CopyStats.suspensions`. The recorded-run widening rule (`continue_at`) is unchanged.
A wide-first rule was tried and reverted: it widened from a first match before acceptance
was known, and in the short-prompt isolation the copy-on arm was about 3% behind copy-off.

## Rows-gather attention, copy guard and replay on the served port (2026-12-27)

**Rows-gather attention, off by default.** `rust/crates/mtplx-qwen4/src/qsa_rows.rs` ports
Python's `qsa_rows_attend` scores and values launches over the selector's token lists,
with MLX 0.32.2's GEMV templates vendored in `qsa_rows/gemv.metal`. The module's
`rows_attend_matches_the_gathered_chain` test proves the output bit-identical to the
stock gathered chain at 2, 4 and 8 rows, and at the serving 2,052-token width. It serves
only a verify whose rows are free of `RowStable`: greedy verify rows are the one-row
steps' bits, which the gathered SDPA does not preserve. Turn it on with
`MTPLX_RS_QSA_ROWS_ATTEND=1`; it is **off by default**. In the served A/B it was not
faster than the port's dense mask at block width 4 (about 1% slower cold and warm), and at
block width 8 it saved 3.3% of a long sampled verify while width 8 with rows-attend stayed 13%
slower than width 4. The port's dense path is already at Python's rows-gather speed;
Python's custom-attention lead does not transfer as a served win here. The Python 3.1.0
worktree's other QSA cuts (`qsa_block_topk`, `qsa_idx_f32`, `qsa_q_heads`) are not ported;
its long-context lead over the port remains.

**Copy guard.** The lane keeps the recorded-run widening and adds the acceptance guard
above; the wide-first experiment is not in the tree. In the final three-round served run,
copy-on against copy-off was mixed: copy on was faster on short-sampled (6.106 against
6.417 ms/token) and long-8192-sampled (6.305 against 6.411), slower on long-8192 greedy
(6.547 against 6.241), and its outputs matched copy-off. The copy lane remains on by
default.

**Replay.** The two recorded-launch commits are kept and their bit test still passes
(870 kinds proven, 27,110 runs). On the final code with the block drafter, three rounds
of the 128-token short prompt gave replay-on 167.7 against replay-off 182.1 tok/s
(medians over six requests each, load 2-3). The lane is **off by default**;
`MTPLX_RS_LAUNCH_REPLAY=1` opts in.

**Final served comparison.** Speed pack, port `--block-width 4 --sampled-speculation`
with replay and rows-attend at their defaults (off) and the copy guard on, against
Python 3.0.0 production (the overlay) with production's own arguments; 3 rounds,
server `ms/token`, 256/128-token answers, no session cache. Lower is faster; the ratio is
production/port, so above 1 is the port faster.

| prompt | port | production | production/port |
| --- | ---: | ---: | ---: |
| short, greedy | 6.461 | 6.797 | 1.052 |
| long-2048, greedy | 6.010 | 6.905 | 1.149 |
| long-8192, greedy | 6.547 | 6.595 | 1.007 |
| short, sampled | 6.106 | 6.132 | 1.004 |
| long-2048, sampled | 5.824 | 5.894 | 1.012 |
| long-8192, sampled | 6.305 | 5.859 | **0.929** |

The port is ahead in five of the six decode columns; production is ahead in all three
rounds of the 8K sampled column (median 5.859 against 6.305 ms/token). The port's 8K TTFT
was also behind in this run (2.028 against 1.673 s; short 0.075 against 0.158, long-2048
0.493 against 0.460), so the 8K sampled / long-prompt case is not closed. The 6-round
waiting-window baseline had the port ahead on 8K TTFT and five of six decode columns
without copying; this run's long-prompt prefill is not stable on the shared machine.
The driver used a quiet gate of load 8 / GPU 100% and a run-load ceiling of 16; port
loads were 1.5-2.8 and production's were 19-21. These are not quiet-window numbers.

**What did not close the 8K sampled gap (2026-12-27).** A sampled-only two-round
A/B first put the draft temperature at 0.8 ahead at 8K: acceptance 0.694 against
0.607 and 5.379 against 5.842 ms/token. A full three-round run with 0.8 as the
server default did not reproduce it: the default arm accepted 0.583 against the
explicit 1.0 control's 0.587 at 8K sampled, and at short sampled it was 0.428
against 0.507 (6.313 against 5.733 ms/token). The default stays 1.0 and the
change is reverted. The phase diagnostic
(`crates/mtplx-engine/examples/sampled_stats.rs`; `sampled_stats` with
`block`/`mtp`) reads the sampled lane's spans on one run: at 8K a 4-row block
round spends about 14.6 ms in the trunk verify, 1.3 ms drafting and 0.01 ms in
the host's chain/sampling work; a 3-row MTP round spends about 13.0 ms verifying
and 1.6 ms drafting. Acceptance across six seeds of one synthetic prompt ranged
from 0.286 to 0.781, so the sampled column's round count is dominated by the
draft proposal, not the sampling code. Giving the pairwise block drafter's
16-candidate proposal the request's top-p/top-k nucleus did not help: on the
same six seeds mean acceptance was 0.504 without it and 0.480 with it, so that
change is also reverted. The full run measured production's 8K sampled at
4.959 ms/token, in line with the 6-round baseline's 4.99; the 8K sampled gap is
the stable part of this result, while the other columns move more with machine
state. The remaining work is the 4-row verify's per-round cost and the remaining
Python QSA cuts; the production target's native/compiled verify is the next
architectural gap.

**The production target and the remaining lane (2026-12-27).** Production's
live `/health` reports `generation_mode: block-drafter`, `block_size: 8`,
`active_block_width: 4`, `draft_native_pct: 99.97`, the native engine active
and compiled verify on. The like-for-like configuration is therefore the
port's block4, not an MTP or wider draft. MTP depth 3 served slower than block4
in every measured column (8K sampled 6.518 against 5.891 ms/token, acceptance
0.583 against 0.587), so MTP remains off in the best port configuration. The
rows-gather lane now keeps the selector's block order (the INT8 lane stays
ascending); on six paired seeds at 8K its 4-row verify was still about 1.6%
slower than the dense mask. Replay's first 8K block round recorded in 21.47 ms
against 14.62 ms replay-off, and later rounds were 14.35-16.56 ms; it gives no
steady-state win and remains off. The 8K sampled gap is therefore the
native/compiled verify and the port's eager per-round verify (about 14.6 ms for
four rows), not MTP depth, draft temperature, the block-drafter nucleus, the
rows-attend order, or replay.

**The prefill top-k is not a drop-in for `qsa_block_topk` (2026-12-27).** The
port's simd top-k kernel (`qsa_lanes::top_blocks`, the sparse prefill selector)
selects the same 512-block set as the stock argpartition, including the tie
cutoff (`the_simd_top_k_takes_the_argpartitions_blocks`). Using it in
`eager_top` was not a win: at 8K a 4-row block verify took about 14.80 ms a
round against 14.64 ms with the stock argpartition (the same six seeds, with
identical draft and acceptance counts), so that integration is reverted.
Python's `qsa_block_topk` is a different algorithm: its block sort and rank
need a width that is a multiple of 2,048 blocks, while the port selects at the
QSA bank's actual block count. The port's actual-width argpartition is
therefore the faster path here; the remaining 8K gap is the native/compiled
verify, not this selector.

**Compiled rope transposes do not fuse (2026-12-27).** Moving the main q/k
transposes into `glue::rope_pair` kept the rotation bit-identical, but the 8K
four-row block verify was about 14.86 ms a round against 14.64 ms before:
MLX's compiled rope does not fuse the layout change into the elementwise
rotation. The Python `qsa_q_heads` cut is a custom one-dispatch Metal kernel,
not an extra transpose inside the compiled MLX function. That change is
reverted. The remaining QSA prep cuts (`qsa_q_heads`, `qsa_idx_f32`) need the
Python kernels ported, not glue rearrangement.

**Fused QSA indexer preparation (2026-12-27).** The port now runs Python's
`qsa_idx_f32` and `qsa_pooled_inplace` cuts as their own Metal kernels
(`qsa_prepare/queries.metal` and `qsa_prepare/pool.metal`, wrapped by
`qsa_prepare.rs`). The query kernel does bf16 RMSNorm and partial RoPE, rounds
to the query dtype and stores float32 for the score product. The pool kernel
does the float32 block mean, rounds to bf16, then RMSNorm and partial RoPE.
Both are bit-identical to their eager chains (`fused_query_prepare_matches_the_eager_one`
and `fused_pool_prepare_matches_the_eager_one`).

The query kernel serves text rows up to 16 without S-Mode's rot8 mirror or
launch replay. Larger rows keep the eager bf16 preparation because the sparse
prefill selector's geometry is bf16. The pool kernel serves text caches with no
recorded vision positions and no replay; vision M-RoPE and replay use eager.
On the 8K block4 phase diagnostic over the same six seeds, the combined prep
took a mean **14.43 ms** a verify round (14.46, 14.17, 14.48, 14.54, 14.61,
14.32) against **14.64 ms** before; query fusion alone took 14.585 ms. The
draft and acceptance counts were identical (148/78, 114/89, 206/59, 166/72,
189/65, 129/84 for drafted/accepted), and every decode column fell: 6.203,
4.637, 8.542, 6.972, 7.873 and 5.285 ms/token against 6.427, 4.687, 8.705,
7.015, 7.962 and 5.315, a mean of 6.585 against 6.685 ms/token. That is about
1.5%; it does not close the 8K gap to production's native/compiled verify.

**The served window after the prep (2026-12-27).** A fresh three-round run
(`/private/tmp/mtplx-rust-beat/final-window/final-r5.json`) kept the same
arguments and still put the port ahead in five of six decode columns: short
greedy 5.997 against 6.467 ms/token, long-2048 5.191 against 6.491, long-8192
6.090 against 6.242, short sampled 5.697 against 6.224 and long-2048 sampled
4.961 against 5.473. Production again won the 8K sampled column, 5.316 against
5.825 (production/port **0.913**); the port's 8K sampled acceptance was 0.587.
Both engines were faster than in the previous window, so the absolute times
moved with machine state: the port's 8K sampled median fell from 6.305 to
5.825 ms/token while production's fell from 6.230 to 5.316. The stable result
is that the port wins the other five columns and loses 8K sampled; the gap is
still production's native/compiled verify against the port's eager verify.

**The verify selector's fused score and token lists (2026-12-28).** Production's
own served log shows its 4-row verify taking the rows-gather lane inside a
compiled verify trace, with two dispatches around the score GEMM and
argpartition. The port's default 8K lane still used the eager score chain.
`qsa_select.rs` now ports `qsa_verify_select`'s `_SCORES_SOURCE` and
`_TOKENS_SOURCE`: the score kernel does relu, the ordered head sum, division,
visibility and the tie-break in one launch; the token-list kernel emits the
rows-gather ids and validity in one launch. The score kernel uses one grid
thread per block. A first prototype with 256 threads per row and a stride loop
was neutral; with Python's grid the selector at 8K fell from about 0.175 to
0.164 ms a layer. On the same six block4 seeds the verify mean fell from
14.43 to **14.30 ms** a round and decode from 6.585 to **6.546 ms/token**.
Both kernels match the eager chains bit for bit
(`block_scores_kernel_matches_the_eager_chain`,
`token_lists_kernel_matches_the_eager_chain`).

The token-list kernel serves only the opt-in rows-gather lane. With it, that
lane measured 14.68 ms against the dense lane's 14.30 ms and changed the
acceptance counts, so rows-gather remains off. The fused score kernel is in
the default eager QSA selector in every mode; the six-mode parity gate is
still 10 of 10 cases in all six modes with the same acceptance rates, the six
sampled-law tests keep their chi-square results, and the replay bit test still
passes.

**Order-controlled selector A/B (2026-12-28).** The pre-selector binary was
kept for a same-window A/B. A first window with the old arm first and the new
arm second put the new arm ahead in all six columns, including short greedy
where the selector is not reached; that uniform 9-12% shift is an
arm-order/cache effect and is excluded. In the reversed window, with the new
arm first, it was ahead in five columns by 0.5-1.8% and tied in short sampled;
8K sampled was **6.019 against 6.130 ms/token** for the new and old binaries,
with identical outputs. This agrees in scale with the direct diagnostic. A
final three-round window against production
(`served-selector-prod.json`) put the port ahead in five columns again: short
5.941 against 6.485, long-2048 5.297 against 6.761, long-8192 6.140 against
6.507, short sampled 5.624 against 6.337 and long-2048 sampled 5.078 against
5.704. Production still won 8K sampled, **5.508 against 5.861** (ratio 0.94,
6.4% faster), with every port output identical. The goal is therefore not
achieved: the selector closes about 1%, not the native/compiled verify gap.

**Other measured negatives (2026-12-28).** A six-seed 8K block-width sweep
(`sampled_stats 8249 1.0 6 block W`) gave mean decode ms/token of 8.12 at
width 2, 7.42 at width 3, **6.88 at width 4**, 10.50 at width 5 and 12.00 at
width 6; width 4 remains the best setting, so fewer rounds at a narrower
verify do not pay. In the interleaved verify arms, launch-ahead 1 measured
14.810 ms against 17.218 for launch-ahead 0, and adding replay to launch-ahead
1 gave 14.745 ms (0.4%, within noise). Replay proved 60 kinds and cut host
build from 7.1 to 3.0 ms, but the GPU floor stayed at about 14.7 ms; replay
remains off. The fused expert lane is the large verify component: it saves
3.96 ms of a 16.55 ms verify, while the reads and steps lanes save under
0.65 ms and the draft lanes do nothing at four rows. A custom one-dispatch
head-major q/k rotation was bit-identical but measured 14.34 against 14.30 ms
and was reverted.

**The first fixed-seed 8K window looked acceptance-led (2026-12-28).** Production's
read-only `/health` reports its native verify site at a p50 of 15.13 ms
(engine wall), its propose site at 1.47 ms, and 810.89 launches in 7.56
command buffers per verify. The port's sampled diagnostic is about 14.3 ms
verify and 1.3 ms draft. The raw served runs in
`served-selector-prod.json` make the difference explicit. On the same 8K
sampled prompt and seed the port drafted 138, accepted 81 (0.587) in 47
rounds, 2.72 tokens a round; production drafted 134, accepted 86 (0.642) in
42 rounds, 3.05 tokens a round. The port's predicted decode divided by its
rounds is 15.84-15.88 ms a round, against production's 15.50-15.67; the
per-round speed differs by about 2%, while the tokens a round differ by about
11%. Most of the 6.4% per-token loss in that window is therefore fewer
accepted tokens a round, not a 6% verify gap.

The acceptance difference is not the drafter being uniformly worse. At short
sampled the port accepts 0.507 against production's 0.379, and at long-2048
sampled 0.719 against 0.615; the port wins both columns. At 8K production's
acceptance varies with the same request seed across rounds and windows
(0.458-0.642), while the port's is deterministic at 0.587. The port's
pairwise drafter proposal law matches production at width 4, but the port
draws drafts from the request sampler's RNG; production's block draft uses its
own substream. Measuring expected acceptance across independent seeds, and
reconciling the draft RNG with production, is the next acceptance experiment.
An independent draft substream was tried and reverted: on the same six seeds
it changed the accepted count to 422 of 1029 drafts and decode to 7.07
ms/token against 447 of 952 and 6.56 ms/token before. The target's own draw
sequence moved as well, because its coins no longer followed the draft draws,
so the comparison is about a different realization rather than a better
proposal law.

This fixed-seed reading was superseded: the eight-seed sweep and the matched
phase capture below show equal expected acceptance and locate the remaining
per-round gap in the target verify.

**Checks around the acceptance result (2026-12-28).** A `long_cases.py`
`ledger-8192` case, run through the same stock-style Python reference used by
the parity window, gave **1 of 1 cases identical for 32 tokens with a 0.0000
top-1 logit gap**; the gate is not showing a top-1 quality divergence at 8K.
Acceptance can still differ from low bits in the target distribution. The
`qsa_epilogue` kernel was bit-exact but measured 14.47 against 14.30 ms and
was reverted. A drafter-only launch-ahead of 0 raised the draft from 1.30 to
1.55 ms, and higher draft temperatures of 1.2 and 1.5 raised mean decode to
8.42 and 7.60 ms/token against 6.56 at 1.0, so both are rejected. The
`verify_class_timing` instrument at an 8192 history refused its whole-forward
against-capture check, so it produced no 8K per-class split. A block-scan
bitmap mask kernel was bit-exact but measured 0.166 ms a layer against 0.164
for the stock mask chain, also reverted.

**The eight-seed served sweep (2026-12-28).** A temporary copy of the driver
varied the request seed once per round and ran the 8K sampled arm eight times
for the port and production, each round with a fresh server. The port's
acceptance across seeds was median **0.613** (mean 0.598) against production's
median **0.6095** (mean 0.587); the fixed-seed 0.587-against-0.642 deficit was
a realization, not a systematic proposal gap. The port's decode median was
5.644 ms/token (4.959-6.269) against production's 5.526 (4.742-7.278), so
production's median was 2.1% faster; the paired per-seed mean difference was
0.055 ms/token (sample standard deviation 1.04), with the port faster on three
of eight seeds. This does not establish a stable speed lead either way. The
seed sweep and the earlier fixed-seed window together show the product-level
8K column is dominated by acceptance sample, while the port's expected
acceptance now matches production's. A larger seed sample is needed to prove
the remaining order, or a real per-round improvement must be found.

**The remaining 8K gap is the core verify (2026-12-28).** A one-round matching
window kept both servers' own phase clocks for the same 8K sampled request
(seed 1234, 128 tokens; `phase-capture.json`). The port ran 45 rounds and made
135 drafts, accepting 83 (0.615). Its clocks were 0.0582 s drafting
(1.292 ms a round), 0.6563 s verifying (14.586 ms a round) and 0.000239 s
(5 us) of host chain work; its request decode was 714.87 ms. Production ran
46 verify calls and made 170 drafts, accepting 84 (0.494); its clocks were
0.0677 s drafting (1.471 ms a round), 0.6431 s verify (13.981 ms), 0.037 ms
commit, 0.132 ms unattributed, a 15.621 ms round and a 718.58 ms decode.
Subtracting the drafts from each round, production's target work was 14.150 ms
against the port's 14.591 ms, so production was about 0.44 ms a round faster
at the target work, and its 0.18 ms slower draft time leaves it about 0.26 ms
(1.7%) faster a round. The port won the request because it finished 128 tokens
in 45 rounds while production took 46. The port's draft is the faster phase;
the target verify is the remaining gap.

The driver's `predicted_n - accepted` estimate of rounds is not the engine's
count when a last round runs past the token budget: production's own
`verify_calls` was 46 where the driver's estimate was 44. Phase comparisons
should use the engine's own counters, the port's `verify_calls` and
production's `/metrics`, not the derived rounds.

Production's adaptive depth controller used width 8 for 8 of those 46 rounds
(38 at width 4, 8 at width 8, hence its 170 drafts). Its own telemetry put the
clean cost at 14.108 ms for width 4 and 18.756 ms for width 8, and scored
width 8 lower, 0.1916 against 0.2006 tokens/ms. Widening is not a missing win:
the port's width-8 arm measured acceptance 0.407 and 6.827 ms/token against
width 4's 0.607 and 5.832 at 8K, and production's exploration scored worse in
this request too. Those clean-cost values are the controller's model
estimates, not measured width-4 verify times: a pinned-width-4 arm below
measured 12.897 ms at 8K, well under the port's 14.452.

The host chain is not the gap. A timing-only bypass of `row_laws` (reverted)
left the 8K width-4 verify at 14.24-14.40 ms against 14.03-14.50 ms normal.
`tests/chain_cost.rs` measures the standalone rank launches at 0.316 ms
minimum for 4 rows (0.418 ms mean, with run-to-run spread), but that figure
includes building and syncing the row-read graph; inside the verify those
launches hide behind the trunk's work. The served `SpecStats::chain_seconds`
is 5 us a round on this request. The ranked row read is needed for the served
law and is not a target for further verification tuning.

**The sampled decode does not use the LUT4 schedule (2026-12-28).** A launch
census of an 8K request showed 160 `lut4.tiles`/`lut4.schedule` launches, the
four 2,048-row prefill chunks over 40 layers, while its 50 sampled decode
rounds issued about 2,040 `moe_grouped.down`, 2,040
`moe_grouped.route_logits`, 1,960 `moe_grouped.glu` and 1,960
`moe_grouped.route_tail` launches. A fused one-launch LUT4 schedule (atomic
expert counts and both prefix sums in a 256-thread group, with the old
scatter/cumsum/concatenate chain kept as fallback) was built and checked
bit-exact against that chain for experts 2, 16, 256 and 1024, route counts 1,
7, 32 and 257, and tile widths 1, 2, 3, 4 and 8. It left the sampled verify
unchanged, as it must when that lane is prefill-only, and moved greedy verify
only from a 15.14 to 15.05 ms mean, within noise. It was reverted.

`verify_class_timing` at 8192 with the exactness assertion bypassed for timing
only, 4 rows, measured the greedy row-stable verify at 14.772 ms whole, with
isolated classes MoE 10.191 ms, attention 4.624, GDN 2.921, PLE/hyper 2.907
and head 1.182 (the isolated classes overlap and do not add up). Attention
grew from 2.583 ms at 2K to 4.624 at 8K; MoE from 9.346 to 10.191. That is the
row-stable path, not the sampled free-row verify with its coalesced MoE, so
it is not a decomposition of the sampled 14.3 ms.

**Launch-ahead and fused lanes on the full pack (2026-12-28).** The free-row
verify with all lanes (`verify_arms`, 8192 history, 4 rows, 12 rounds) measured
median 14.303 ms at launch-ahead 1, 14.524 at 2, 14.629 at 4 and 14.783 at 8;
interval 1 was faster in 12 of 12 rounds, so the default 1 stays. In an earlier
8-round run at launch-ahead 0, turning the fused lanes off was much slower:
all 16.446 ms, no lanes 22.441, experts only 17.403, reads only 22.422, steps
only 21.650. The shipped configuration already has the reads and steps lanes
on; the 6/12-layer finding that interval 1 beats wider intervals also holds
on the full 40-layer pack.

**Production's fixed width-4 verify is faster; its adaptive width hides it
(2026-12-28).** A three-arm window ran the port's fixed width 4, production's
default, and production pinned to width 4 (`MTPLX_BLOCK_DRAFT_WIDTH=4`) for
the same 2K and 8K sampled requests (seed 1234, 128 tokens;
`phase-capture-w4.json`). The phase clocks, per round except for the last two
columns:

| arm | rounds | drafted / accepted | widths | draft ms | verify ms | round ms | server ms/token | client ms/token |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8K port width 4 | 46 | 135 / 82 | 4 only | 1.270 | 14.452 | 15.728 | 5.697 | 5.696 |
| 8K production default | 46 | 202 / 84 | 4:30, 8:16 | 1.684 | 15.007 | 16.883 | 6.115 | 6.452 |
| 8K production width 4 | 47 | 141 / 83 | 4 only | 1.247 | **12.897** | 14.328 | 5.303 | 5.638 |
| 2K port width 4 | 43 | 127 / 85 | 4 only | 1.251 | 13.803 | 15.060 | 5.099 | 5.099 |
| 2K production default | 37 | 151 / 91 | 4:27, 8:10 | 1.605 | 14.547 | 16.357 | 4.767 | 5.086 |
| 2K production width 4 | 46 | 138 / 81 | 4 only | 1.257 | **12.880** | 14.301 | 5.181 | 5.483 |

Production's fixed-width-4 verify is 12.88 ms at 2K and 12.90 ms at 8K, flat
in context. The port's is 13.80 at 2K and 14.45 at 8K, 0.92 and 1.55 ms
slower; the port's target verify grows 0.65 ms with context while
production's does not. The port's draft is essentially equal at 2K (1.251
against 1.257 ms) and 0.023 ms slower at 8K (1.270 against 1.247). Fixed
width 4 is the right width for the port's own kernels, but its core verify is
behind production's width-4 engine by most at 8K.

Production's controller used width 8 for 10 of 37 rounds at 2K and 16 of 46
at 8K. Its default verify was therefore slower than its own fixed width 4
(14.547 against 12.880 at 2K, 15.007 against 12.897 at 8K) and slower than the
port's fixed-width-4 verify (13.803, 14.452) in these two requests. The
controller can still win on tokens a round: at 2K its default emitted 128
tokens in 37 rounds against the port's 43, and its server decode was faster
(4.767 against 5.099 ms/token); at 8K the port's server decode was faster
(5.697 against 6.115). Its width-8 exploration is a large
request-to-request variance, not a fixed cost. The controller's `clean_cost_ms`
values in the previous section (14.108 width 4, 18.756 width 8) are its model
estimates, not measured width-4 verify times; the pinned arm measures 12.897
at 8K.

The client clock matters. In both production arms and at both lengths, the
driver's client decode was 0.30-0.34 ms/token longer than production's own
server `predicted_ms`; the port's client decode matched its server clock to
0.001 ms/token (5.696 against 5.697 at 8K, 5.099 against 5.099 at 2K). At 8K,
production pinned to width 4 had a 1.55 ms/round faster verify, yet its client
decode was only 0.058 ms/token faster (5.638 against 5.696). The benchmark's
speed column is the client clock, so an engine-only verify comparison
overstates the served gap (about 7.4% on the engine clock against 1.0% on the
client clock here). The eight-seed median (production 2.1% faster served)
sits between the port's lower client-side cost and production's faster
width-4 engine; it is not evidence that the port's verify matches production's
fixed-width-4 verify.

The context growth is the clearest part to attack: production's fixed-width-4
verify is flat from 2K to 8K while the port's grows 0.65 ms, which points at
attention/QSA rather than the context-invariant MoE/GDN/PLE/head work. The
0.92 ms gap already present at 2K is the other part. The existing 8K class
timing is greedy row-stable and forces the stock MoE, not the sampled free-row
verify, so it cannot apportion this gap; a free-row class timing is the next
measurement.

**The free-row verify split, and the production v3 kernels behind it
(2026-12-28).** `verify_class_timing` now has a `MTPLX_CLASS_TIMING_FREE=1`
mode. It holds `FreeRows` and `FusedExperts::force(false)` for the capture,
exactness check, whole forward and class replays, so the whole and the classes
time the same stock-MoE free-row path. The free mode's exactness check passes
at 2K and 8K; the row-stable mode's whole-forward mismatch is pre-existing
(the pre-change tree fails the same 2K check). Medians over 8 rounds, 4 rows,
stock experts, in ms:

| history | whole | build | moe | moe_routed | attention | gdn | ple_hyper | head | sum of classes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 17.152 | 13.641 | 8.309 | 6.442 | 2.108 | 2.605 | 2.738 | 1.150 | 16.911 |
| 8192 | 18.345 | 14.643 | 8.690 | 6.837 | 2.531 | 2.610 | 2.730 | 1.155 | 17.715 |

With the fused experts lane on (`verify_arms`, 4 rows, 12 rounds, launch-ahead
1), the whole free verify is 13.649 ms at 2K and 14.396 at 8K; with experts
off it is 18.252 and 18.772, so the fused experts lane saves 4.60 and 4.38 ms.
The fused MoE is therefore roughly the stock MoE class less that saving
(about 4.3 ms at 8K), still the largest single class; GDN, PLE/hyper and
attention are each 2.5-2.7 ms and the head 1.15 ms. Free attention is much
faster than the row-stable attention at 8K (2.531 against 4.624 ms); the
earlier row-stable split was not the sampled lane. The stock free whole grows
1.193 ms from 2K to 8K, attention +0.423 and MoE +0.381 with GDN/PLE/head
flat. The actual free verify grows 0.747 ms (13.649 to 14.396; the matched
served capture measured 13.803 and 14.452, so the harnesses differ by about
0.1-0.2 ms), while production's fixed width 4 grows 0.017 ms (12.880 to
12.897). The port's free verify is 0.77 ms behind production's pinned width 4
at 2K and 1.50 ms behind at 8K in this harness.

Production's native engine `serves` list includes `v3_affine_moe_panel`,
`v3_gdn_tree`, `v3_hc_decode`, `v3_gqa_paged_attend` and `v3_qsa_index`.
The port's MoE, GDN, stream and QSA paths have older equivalents, but no v3
kernels. The 3.1.0 worktree contains the pure-Metal `v3_affine_panel` (fused
affine gate/up/down and routed reduction) and `v3_gdn_tree` (single-dispatch
GDN verify and exact path commit) wrappers, and its native engine's
long-context lead over the port is already recorded. The remaining width-4 gap
is most likely in these v3 kernels, with the fused MoE the largest class and
the context-growing attention the other part; the next port target is one of
them, not more tuning of the host chain or the existing fused lanes.

**Which production lanes move the native verify (2026-12-28).** A one-round
8K sampled window ran the port and production with individual production lane
switches disabled (`lane-window.json`, `qsa-window.json`; `/health` captured
with each request). The per-verify medians, ms, and the width counts:

| arm | verify | widths | drafts / accepted | client ms/token |
| --- | ---: | --- | ---: | ---: |
| port | 14.546 | 4 only | 135 / 83 | 5.617 |
| production default | 13.944 | 4:38, 8:8 | 170 / 84 | 5.982 |
| production, coalesced MoE off | 18.249 | 4:38, 8:8 | 170 / 82 | 7.608 |
| production pinned width 4 | 12.958 | 4 only | 144 / 82 | 5.748 |
| pinned, QSA dense verify fusion off | 13.007 | 4 only | 144 / 82 | 5.795 |
| pinned, QSA gather off | 13.729 | 4 only | 120 / 88 | 5.136 |
| pinned, QSA M4 fused KV gather off | 12.919 | 4 only | 144 / 82 | 5.760 |
| pinned, QSA NAX half2 off (override not applied) | 12.885 | 4 only | 138 / 82 | 5.507 |

The coalesced MoE is the one Python lane switch that clearly moves the native
verify: turning it off costs **4.305 ms a round**, matching the port's fused
experts lane, which saves 4.60 ms at 2K and 4.38 ms at 8K in `verify_arms`. The
port has that lane. Turning off QSA gather costs 0.771 ms a round (12.958 to
13.729), though that request also accepted 88 of 120 drafts against 82 of 144
and took 40 rounds against 48, so the attention arithmetic and route content
differed; the figure is suggestive, not a clean lane cost. Turning off QSA
dense verify fusion costs 0.049 ms and turning off the M4 fused KV gather
costs nothing measurable. The QSA NAX-half2 override did not reach the server
(`profile_env` still showed expected and observed `1`), so its cost is not
measured. The unpinned run of "QSA dense verify fusion off" stayed at width 4
and read 12.967 ms while the default widened to width 8 and read 13.944; that
is the adaptive width controller, not the fusion, and is why lane ablations
must pin production's width.

The other Python switches are inert on the block-drafter verify: NAX verify,
paged attention, GDN step, deferred GDN commit and compiled verify. The
`MTPLX_COMPILED_VERIFY=0` override did take effect (observed `0`) while the
verify still ran 46 native and zero compiled rounds, so the block-drafter
verify uses the native engine's internal kernels regardless. Production's
profile env does enable the attention lanes: `MTPLX_QSA_GATHER=1`,
`MTPLX_QSA_GATHER_MAX_ROWS=32`, `MTPLX_QSA_GATHER_MIN_CONTEXT=2048`,
`MTPLX_QSA_M4_FUSED_KV_GATHER=1`, `MTPLX_QSA_NAX_HALF2=1` and
`MTPLX_QSA_DENSE_VERIFY_FUSED=1`.

The port's rows-gather attention (`qsa_rows.rs`) is the older GEMV form and is
off because it measured about 1% slower than the dense mask at width 4.
Production's profile also lists the FP16 half2 NAX QSA attention
(`qsa_nax_half2.py`) and the split-K verify, but its own proof declines the
split lane for bf16 and fp16 on this GPU (the next section), so the lossless
verify uses the exact 4-launch GEMV rows-gather. The port's `qsa_rows` is
that lane's port. The remaining production attention lead is the native
engine's `v3_gqa_paged_attend`, not the Python split-K lane.

**The split-K NAX verify is Class C; production declines it (2026-12-28).**
Before pitching the QSA gather target at the native engine, the port ported
production 3.0.0's `qsa_nax_split_verify` token path: its Pass 1 and merge
Metal sources verbatim, the NDH 2/4 capacity choice, nontemporal KV loads
above 16K capacity and the 32/16/8 split schedule for 2-16 rows. A bit-exact
test compared the split output with both the gathered stock chain and the
port's GEMV rows-gather across rows 2, 4 and 8 with selected 12 and capacity
64, and rows 4 with selected 2052 at capacities 4096, 8192 and 16384. Every
geometry differed by one bf16 ULP on 3,536-14,024 output elements (about
43-61% of each output); the largest absolute difference was
0.000488-0.001953. The 3.1.0 source differs from 3.0.0 only by
`const device float*` to `auto` in the merge, with no arithmetic change.

Production's own `qsa_rows_attend._probe()` settles the question: it logs
that it declines split-K NAX verify for Class A bf16 and fp16
("attention output differs (4 rows at position 4089, seed 0, compiled)"),
and `nax_split_proved(mx.bfloat16)` is false. Forced checks at both GQA 12
(heads 24) and the pack's GQA 8 (heads 16), for rows 2, 4, 7 and 8, all
report the same difference. The production verify therefore keeps the exact
4-launch GEMV rows-gather; its profile's `MTPLX_QSA_NAX_HALF2=1` does not
admit the split lane. The port's split-verify port was reverted and must not
be enabled in lossless mode. The 0.771 ms verify difference with QSA gather
off in the previous section is therefore not the Python split-K NAX kernel.
The next attention target is the native engine's `v3_gqa_paged_attend` (and
the native v3 kernels generally), which production serves and the port
lacks; the exact GEMV rows-gather the port already has is the fallback
production uses after its proof rejects split-K.

**Quality with the final binary.** Against the fixed Python 3.1.0-fused reference, all
six modes still give 10 of 10 cases identical: one-token, whole-launch, MTP depth 2 and
3, block width 4 and 8, with acceptances 59.5%, 41.5%, 52.3% and 27.8% for the drafting
arms. The six sampled-law tests pass (chi-square 31.8 over 23 with 277 accepted drafts,
36.9 over 23 with 217), and the replay bit test passes.

## The tile plan is not what caps the MoE block at decode (2026-12-24)

The suspect named in `port-served-gap-is-pythons-unimplemented-moe-coalesced-lane` was the plan itself:
`kernels::plan` branches on `per_expert = rows / experts`, which is `8 / 256 = 0` at decode, so **every
decode launch of every layer takes `tm=2,tn=2,rg=2,tx=32`** -- a 64-row threadgroup tile carrying 8 routed
pairs on 128 threads, a shape chosen for prefill widths. Ten legal alternatives were forced through
`MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN` and priced by `lut4_pairing`'s `pairing_prices_the_fused_launch`, two
routing profiles, tokens 1..128 (`/tmp/mtplx-night/plans`, summarized below; the sweep checks that each
forced plan was actually applied rather than silently ignored).

apart GiB/s, uniform routing:

| plan | tok1 | tok2 | tok4 | tok8 | tok16 | tok128 |
| --- | --- | --- | --- | --- | --- | --- |
| tm=2 tn=2 rg=2 tx=32 (today) | **27.1** | 49.8 | 82.5 | 126.6 | 172.0 | 249.8 |
| tm=2 tn=2 rg=2 tx=0 | 12.4 | 53.2 | 85.2 | **131.0** | **186.6** | 237.8 |
| tm=2 tn=2 rg=1 tx=32 | 13.9 | 50.2 | 83.3 | 119.2 | 147.6 | 237.5 |
| tm=4 tn=2 rg=1 tx=32 | 22.9 | 47.1 | 79.8 | 116.5 | 143.1 | 229.9 |
| tm=2 tn=4 rg=4 tx=32 | 13.0 | 45.1 | 74.4 | 115.0 | 152.7 | 225.0 |
| tm=2 tn=2 rg=8 tx=32 | 12.1 | 46.9 | 70.2 | 111.7 | 139.5 | 201.9 |

Nine plans, including the smaller tiles the row-count mismatch suggested (`rg=1`, `tn=4`): at the row counts
that matter -- 1 through 8 -- every alternative lands within about 3% of today's, and the one that wins at
tok8/tok16 (`tx=0`) loses by half at tok1. Zipf routing agrees. **Re-tiling is not the lever.**

**What the table does establish.** The same kernel on the same weights reaches **250-260 GiB/s at 128
tokens** and **27 GiB/s at 1** -- a 9x collapse with a plan-independent shape. So the nibble-decode loop is
not slow per byte; at one token there is simply too little concurrent work to fill the device, and no
threadgroup geometry creates work that isn't there. Two consequences for the MoE port:

1. A fused launch is worth exactly what fusion buys here: **more independent bytes in flight per launch**
   (gate+up+shared+down together, routing inline), not fewer launches for their own sake. That is also why
   this does not contradict the schedule-lane null -- those 427 deleted nodes were 8- and 256-element host
   ops the GPU overlaps, whereas a weight-streaming kernel at 27 GiB/s is latency-bound on the device.
2. ~~The port launches `lut4.fwht32` as its own kernel per projection -- 101 a forward.~~ **Priced, and it is
   not worth a kernel change on its own.** `tests/lut4_fwht_price.rs` measures it three ways. Serialized with a
   wait per call it reads 165-178 us/launch, which would be 17-18 ms/token of rotation *inside an 8.711 ms
   block* -- self-refuting, and the null control proves why: a trivial `add(x, 0)` over the same traffic costs
   158-162 us serialized, so that reading is the queue's round-trip latency, not the lane. Pipelined
   (505 launches, one wait) the rotation is **1.8-1.9 us/launch against 0.53-0.57 us for the null op**, so
   the marginal cost of the separate dispatch is ~1.3 us and **all 101 rotations together are worth at most
   0.18 ms/token** -- 2% of the MoE block. Fusing the Hadamard into the tile launch is therefore not the
   cheap win this section claimed when it was written; the fused design's value remains the tile kernel's
   byte arrangement at one row (27 GiB/s), not the preprocessing around it.

**Honest limits of this sweep.** It prices one launch with a sync per iteration, so its absolute
milliseconds are latency, not the pipelined cost inside a forward, and they cannot be summed into the
8.711 ms block. The *relative* GiB/s readings are what the conclusion rests on. Archived with its sweep and
reader in `results/tile-plan-20261224/`: re-run `bash plan_sweep.sh` (it writes `plans/` beside itself) and
read it with `python3 plan_report.py plans`.

## What raises threadgroups is what moves wall time — found at Python's kernel, then corrected the same evening (2026-12-24)

**Correction first, because the text below was written before the check.** This section argued that threadgroup
*count* is the lever and that the port's route to it was column tiling, since "the port cannot distribute
pairs." Reading Python's own grid arithmetic showed that claim wrong in its detail: `col_tiles = ni // 4` =
**128** for this pack and the grid is `(col_tiles * 128, routed_y + shared_y, 1)`, so Python runs roughly **384**
live threadgroups per folded launch, and `row_threads = e // 4` means its threads are partitioned **across
experts** -- one threadgroup is *expert-coalesced*, carrying `slots_per_tg = 4` pairs. The port runs 128 (BN 64)
to 256 (BN 32) live threadgroups, and at decode each of its tiles holds exactly **one** pair
(`tiles = ceil(rows/bm) + experts`; 8 pairs over at most 8 experts). So the port is not short of threadgroups and
has no pair axis left to split. Its tiles are **sparse**: one live row inside a `16 * tm` = 32-row fragment, so
most of the issued matrix work is wasted.

What survives: `BN=32` measured -5.5% served *and* did double the column tiles, so the direction held. What does
not survive is the mechanism, and with it the plan derived from it -- a pair-split cannot help a kernel that
already carries one pair per threadgroup. The candidate the corrected reading points at is **expert coalescing
inside the tile** (several experts' pairs sharing a threadgroup's row axis, which is what Python's
`row_threads = e // 4` does): a fragment-mapping rewrite, not a switch.

The arithmetic that motivated the search is still worth keeping, since any count-based theory has to explain it.
Python's `splits` comes from **`tk = int(top_k)`**, not a K-tile count, so at M=1 each threadgroup gets half the
routed pairs (4 of 8) and `grid.y` doubles -- and it is order-preserving, because every output element is still
computed end to end inside one threadgroup. The same quantity these three nulls never changed:

| change | raised concurrent threadgroups at 8 pairs? | measured |
| --- | --- | --- |
| ten tile plans (`results/tile-plan-20261224`) | no -- the row tile bottoms out at `16·tm·rg` = 32 rows ≥ 8 pairs, so always one tile | all within ~3% |
| one schedule per block, −427 nodes (`results/moe-share-20261224`) | no | unresolved at best |
| staging depth 1 → 3 → 4 | no, and 4 cannot be allocated | worse, then refused |
| **BN=32 on the unpaired down launch** (`results/portlanes-20261224`) | **yes** -- `OUTC / BN` doubles | **−4.3% served** |

The port cannot copy Python's pair split, because its tiles are coarse along the row axis: 32 rows minimum
against a decode forward's 8 pairs, so pairs cannot be distributed. Its route to the same lever is the
**column** axis, and halving `BN` is barred in exactly one place -- a paired launch carrying the fold, whose
epilogue needs `BN / 2 >= 32` for the block-32 Hadamard.

**Which brings the two together, and both halves are cheap.** The fold is not load-bearing for the port:
`MTPLX_PREFILL_MOE_FUSED_OUT_H32=0` measured **10 of 10 identical tokens** against fold-on on one binary. That
run was un-traced -- `c2-wide.cmp` reads `top-1 logit gap n/a over 0 traced steps` -- so the logit-gap claim
belongs to the earlier traced comparison, not here, and the archived cells are kept so nobody has to take the
distinction on faith. Fold-off is also **time-neutral**: +0.15% with overlapping arms, inside the ≤0.18 ms/token
bound #87 put on the FWHT launches it brings back. Two independent instruments agreeing to 0.15 ms is rarer
here than a result, so that cross-check is part of why this arm is believed.

So fold off unlocks `BN=32` for the paired gate/up too, and the combined arm was measured on one binary
`225c8887…`, 12 cells, order base/wide/h32off/h32off/wide/base repeated (`results/wide-tile-20261224`):

| arm | in-process tok/s | vs base | overlap | `cache_eval` | steps | tokens |
| --- | --- | --- | --- | --- | --- | --- |
| base (fold on, BN 64) | 55.11 | -- | -- | 12.676 ms | 1,497 | 10/10 ×4 |
| h32off alone | 55.19 | +0.15% | yes | 12.610 | 1,497 | 10/10 ×4 |
| **wide (fold off + BN 32, both products)** | **58.25** | **+5.71%** | **no** | **11.741 (−7.37%)** | 1,497 | 10/10 ×4 |

Larger than either product alone, and identical step counts, so per-launch cost again rather than dispatch
count. **It still misses the 10% bar, and the bar is not moving**: a served window (`portwide_ab.sh`, queued,
72 cells with an identical-arm pair to establish this instrument's noise floor) resolves a few percent, so that
decides whether `plan()` grows a narrow decode branch. Until then this is a switch, not a default.

The predictive value of all this, stated at the strength the evidence supports: **a change that only removes
work the device overlaps (graph nodes, dispatch slots) has now failed three times here, while the one change that
altered per-threadgroup shape and memory moved 5.5%.** So screen candidates by whether they change what a
threadgroup does per unit time -- fill, streams in flight, coalesced experts -- not by how many of them exist or
how many nodes precede them. The earlier, stronger form of this rule ("must raise concurrent threadgroups") was a
mechanism claim and is wrong in its detail; three nulls still lined up with it, which is why it looked confirmed
for most of a day.

## What a per-launch microbench on this machine can resolve, which is not ±5% (2026-12-24)

Two experiments on the same kernel, an hour apart, disagreed **in sign**.

The question was whether the tile launch's double buffer (`Plan.db`, staged at 9,216 B of threadgroup memory
per K block) helps at decode shapes. `STAGES` was parameterized to test pipeline depth; both
`STAGES=1` and `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN=...,db=0,...` select the same single-buffer branch of the
Metal body, so the two sessions measured the identical thing.

| rows | session A: single | session A: double | session B: single | session B: double |
| --- | --- | --- | --- | --- |
| 8 (tok1) | **27.0** | 25.9 | 27.9 | **30.4** |
| 64 (tok8) | **135.2** | 123.9 | 124.9 | **129.4** |
| 128 (tok16) | **175.1** | 168.4 | 165.7 | **176.2** |
| 1,024 (tok128) | 245.4 | 244.8 | 244.8 | 259.9 |

Session A said single-buffer wins by 4–9% at decode; session B said double-buffer wins by 3–6% at the same
row counts. A *third* instrument -- a paired in-process engine run, four balanced cells per arm, order
rotated -- reported **+5.2% tok/s** and `cache_eval` 11.89 vs 12.61 ms with non-overlapping arms, favoring
single buffering. Every one of these effects is under 10%, and the machine's session-to-session drift is
about that size with a desktop session running.

**What the three readings do establish.** Deeper staging is not a lever: 3 stages measured worse than 2 at
every row count tested (23.3/113.4 against 27.0/135.2 GiB/s at rows 8/64), and 4 stages cannot be allocated
at all -- 4 × 9,216 B exceeds the 32 KB a Metal threadgroup may hold, which the driver refused rather than
degrading silently. That falsified the "more bytes in flight per threadgroup" model, and it is the one
conclusion here that survives the drift, because its effect size is ~20% and its sign never moved.

**The rule this section exists to record.** On MP-M5, a per-launch GiB/s figure and a short in-process
tok/s run **cannot resolve an effect below roughly 10%**, and two runs of them agreeing is not evidence --
they share a mechanism. Do not ship a kernel-schedule change on microbench numbers of this size, and do not
cite the sub-10% figures elsewhere in this file (the schedule lane's +1.1%/+2.0%, this +5.2%) as speed wins.
The instrument that can settle them is a served window: `bench_port_fixes.py` rotates arm order per round,
voids a cell whose machine got busy, and prints the voids. That is what
`/tmp/mtplx-night/db_ab.sh` now queues, parked behind the model-load lock; the `db` bit ships as Python's
table has it until that returns.


## Why the graph build is not yet replayed (2026-12-24)

**Status 2026-12-27:** a recorded-launch replay lane now exists in the port
(`MTPLX_RS_LAUNCH_REPLAY=1`) and is bit-exact under its integration test (870 kinds
proven, 27,110 runs). It is off by default: on the final code the short-prompt A/B put
replay-on at 167.7 against 182.1 tok/s replay-off. It records MLX launches around the
custom kernels rather than compiling the graph, so the custom-kernel obstacle this note
records still bounds what can be replayed. See "Rows-gather attention, copy guard and
replay on the served port" above.

The phase instrument prices host graph construction at **2.4-2.7 ms of a ~19 ms token** (the class
harness's own `build` column agrees at 3.26 ms at 2 rows), and production pays close to none of it per
forward. The obvious fix is to build the decode step once and replay it. Three things stand in the way,
each in this tree, so this is recorded as a design note rather than attempted blind.

**Updated 2026-12-25: the first two items below are no longer the reason.** A probe
(`crates/mtplx-mlx/tests/compile_bit_identity.rs`, `results/replay-probe-20261225/`) measured the two things that
mattered and found the third by accident:

- **Bits are not the obstacle.** Compiled vs eager is exact -- 0 differing elements for an elementwise chain, for a
  dense matmul, between shapeless and shaped traces, and when one cached trace is reused across four different
  inputs. The `lib.rs` warning about a compiled `silu` compares a compiled activation against a *different* op
  sequence, so it does not generalize to replaying the same one.
- **MLX cannot trace a custom kernel, and that is decisive.** `mx.fast.metal_kernel` under `compile` fails with
  `[Primitive::output_shapes] CustomKernel cannot infer output shapes`, in MLX core (the Rust binding does declare
  shapes -- `mlx-sys`'s `fast.cpp` passes `config.output_shapes`). Every expert tile, rotation and `gather_qmm`
  launch in the port is one, so a replayed step could not contain the operations that dominate the build cost.
  Replay's remaining prize is the ~830 cheap nodes at 0.15-0.34 us -- a few tenths of a millisecond -- which does
  not pay for a `Cache` restructure. That makes this item closed rather than deferred, and by a different argument
  than the two below.

What follows stays as the record of why it looked hard before the measurement.

1. **The step is not a function of arrays.** `Model::forward_observed` takes `&mut Cache` and mutates it
   in place across the stack -- `model.rs:786-790` iterates `cache.layers.iter_mut()` and calls
   `gdn.commit(&mut layer_cache.gdn, keep)` and `layer_cache.kv.trim(verified - keep)`. A replay needs
   the state as input and output. `mlx-rs` (the fork at `553f4adc`) does expose
   `transforms::compile::compile_with_state`, so the mechanism exists; the *forward* does not, and
   expressing 48 layers' KV and GDN state as pure in/out arrays is a restructure of the model module, not
   a flag.
2. **A compiled step would freeze a decision that is currently shape-dependent.** `mtplx-mlx/src/lib.rs`
   states it in the imperative: *never compile a projection*, because `RowStable` is read while the graph
   is built. The trunk's projections are exactly that, and the row-stable dispatch is what makes a
   verify row of 8 cost what it costs. A replayed step is a per-shape artifact -- which is fine for
   `rows == 1` AR decode and wrong for everything else, so the win would have to be scoped to one shape
   and keyed by it.
3. **Compiled is not bit-identical on this build.** Same file, lines 10-12: `mlx.nn` activations are
   `mx.compile(shapeless=True)` functions and on this MLX build a compiled `silu` is *not* bit-identical
   to `x * sigmoid(x)` run as two kernels. Bit-identity to the Python reference is the port's central
   quality claim (10 of 10 cases identical, mean KL 1.45e-07 today), so a replay must be gated on
   re-proving it per op class, not assumed.

**The bounded next experiment, if this is pursued:** compile *one* layer's trunk at `rows == 1` behind a
switch, run `mtplx-rs parity --trace` over the ten cases and require identical ids before any timing is
quoted, then measure the round wall through `launch-census --phases` -- the instrument that produced the
2.5 ms figure is the one that should show it shrink. Expected ceiling is that 2.5 ms, about 13% of a
token; the MoE block at 8.7 ms is larger and needs no rearchitecture, so it comes first.

## Speculative decoding (phase 2)

Both drafters emit only trunk argmaxes, but of rows from a multi-row verify
forward, which MLX computes with other kernels than a one-row decode step; a
near-tie can flip (Python's own speculative runs leave its AR output that way).
The Rust port computes greedy verify rows row-stable (`mtplx_mlx::RowStable`):
every row of a projection or an attention call with the one-row arithmetic and
the experts unsorted, so each verify row is bit-identical to the one-token row
and the output is the one-token output. Each piece runs all rows in one launch
where it can, and one call per row otherwise: the quantized projections through
Python's row-stable `qmv` and `qproduct` Metal kernels, the dense ones as one
batched gemv (both proven against one-row calls per shape at first use), and
attention in groups of query rows that MLX's vector kernel computes as it
computes each row alone. `MTPLX_ROW_STABLE_QMV=0`, `MTPLX_ROW_STABLE_QPRODUCT=0`,
`MTPLX_ROW_STABLE_DENSE_GEMV=0` and `MTPLX_ROW_STABLE_ATTENTION_GROUPS=0` turn
one piece back to one call per row (`QPRODUCT=0` keeps `qmv`);
`MTPLX_ROW_STABLE_GREEDY_VERIFY=0` turns the whole mode off, as it turns off
Python's row-stable quantized projections. `MTPLX_QWEN4_GQA_VERIFY_SDPA=1` (phase 5 item 8, off
by default) serves the attention groups in one or two launches that read each
key and value block once per KV group, still with MLX's one-row arithmetic and
proven bit-identical to the one-row calls per shape at first use. The Rust runs
read the stock arm's AR file for prompts and stop ids, so `compare` against it
shows where a run leaves the one-token output, and against the Python
speculative file it also reports acceptance and tokens per second side by side.

```bash
# Python: the MTP head (depth 3) and the block drafter (width 8 on M5-class Macs, 4 on others)
set -a; . rust/tools/parity/stock.env; . rust/tools/parity/stock-mtp.env; set +a
... reference.py ... --out "$O/py-mtp3.json" --max-tokens 128 --only-model-cases --mtp-depth 3
set -a; . rust/tools/parity/stock.env; . rust/tools/parity/stock-block.env; set +a   # a fresh shell
... reference.py ... --out "$O/py-block8.json" --max-tokens 128 --only-model-cases --block-width 8
# Rust
"$B" parity --pack "$P" --reference "$O/py-stock.json" \
    --out "$O/rs-mtp3.json" --max-tokens 128 --mtp-depth 3
"$B" parity --pack "$P" --reference "$O/py-stock.json" \
    --out "$O/rs-block8.json" --max-tokens 128 --block-width 8
"$B" compare --reference "$O/py-stock.json" --candidate "$O/rs-mtp3.json"
"$B" compare --reference "$O/py-mtp3.json" --candidate "$O/rs-mtp3.json"
```

To see why two runs part, trace both: `--trace` on `reference.py` records every
trunk forward of a speculative run (its input ids and the top 5 of every row),
and on `mtplx-rs parity` each emitted token's verify row and each round's verify
input. `compare_rounds.py` lines the rounds up and measures each run against
the one-token rows (the traced stock AR file):

```bash
... reference.py ... --out "$O/py-mtp3-trace.json" --only-model-cases --mtp-depth 3 --trace
"$B" parity --pack "$P" --reference "$O/py-stock.json" \
    --out "$O/rs-mtp3-trace.json" --mtp-depth 3 --trace
python rust/tools/parity/compare_rounds.py --ar "$O/py-stock.json" \
    --python "$O/py-mtp3-trace.json" --rust "$O/rs-mtp3-trace.json"
```

The Python block-drafter lane verifies through the text model directly, which
the recorder does not wrap yet, so its traced run has no forwards.

`mtplx-rs serve --mtp-depth 3` or `--block-width 8` puts greedy requests on the
drafter; sampled requests keep the one-token path. `/health` reports the drafter
and the last request's acceptance.

### Verify rows against one-token rows

Dumps work on the MTP path too (`--dump-dir` with `--mtp-depth`, on both sides):
the trunk's forwards are dumped, prefill and verify, not the head's. A verify
forward's dump also holds every row's logits as `logits_rows`. Compare its rows
with the one-token forwards of the same tokens, from a one-token run dumped far
enough (the forward after the prompt's last token picks the first token; each
later one consumes the token before):

```bash
"$B" parity ... --mtp-depth 3 --case single-user --max-tokens 8 \
    --dump-dir "$O/rs-mtp" --dump-case single-user --dump-forwards 4
"$B" parity ... --case single-user --max-tokens 8 \
    --dump-dir "$O/rs-ar" --dump-case single-user --dump-forwards 6
# forward_002 is the first verify: [first token, 3 drafts]; the one-token run
# fed those tokens in forwards 2 to 5 (while the drafts held)
python rust/tools/parity/compare_verify_rows.py "$O/rs-mtp/forward_002.safetensors" \
    "$O/rs-ar"/forward_00{2,3,4,5}.safetensors
```

Python's stock-arm verify is not row-stable past its quantized projections:
its hyper-connection reads run one multi-row GEMM, and its eager verify
computes their inject and mix gates as the compiled verifier does (MLX's fused
sigmoid, fast exp), not as its one-token forward does (the standalone sigmoid).
`reference.py --eager-verify-gates` puts those gates in the one-token form. With
it, the only difference left between the two verify forwards is that GEMM: on
the single-user case's first verify, `compare_dumps.py` finds everything exact
up to row 2's `layer_33.mixer_in`, a hyper-connection read.

## Concurrency (phase 3a)

`mtplx-rs concurrency` loads the pack once, serves a results file's prompts
through the engine thread one at a time, then all together, and fails if any
request's tokens under concurrency differ from its solo tokens. It prints both
runs' time to first token, total time and decode rate per request, and the
scheduler's counts. `--copies N` serves each prompt N times in the concurrent
run; `--stagger-ms M` submits the concurrent requests M ms apart, so later ones
arrive while earlier ones prefill or decode. It loads one model, so the memory
rules above apply.

```bash
"$B" concurrency --pack "$P" --prompts "$O/py-stock.json" --max-tokens 128 \
    --copies 2 --json-out "$O/rs-concurrency.json"
"$B" concurrency --pack "$P" --prompts "$O/py-stock.json" --max-tokens 128 \
    --mtp-depth 3 --stagger-ms 50
```

A decode round runs its one-token lanes as one batched forward (phase 3a stage
2a) and its MTP lanes' drafts and verify as shared forwards (stage 2b), built
under row-stable so that each request's tokens stay its solo tokens; block
lanes step alone.
`--batching interleave` steps them one at a time as stage 1 did, and
`--batching stock` runs the batch on MLX's multi-row kernels, which read each
weight once for every lane but can round a row otherwise than alone; that run
is expected to report mismatches. `serve` reads the same choice from
`MTPLX_BATCHED_DECODE=0` (interleave) and `MTPLX_ROW_STABLE_BATCHED_DECODE=0`
(stock). The run prints how many batched forwards and batched MTP rounds ran
and the largest batch; pass `--mtp-depth 3` to check the MTP rounds.

```bash
for mode in interleave row-stable stock; do
    "$B" concurrency --pack "$P" --prompts "$O/py-stock.json" --max-tokens 128 \
        --copies 4 --batching "$mode" --json-out "$O/rs-batch-$mode.json"
done
```

`latency.py` times a short request that arrives while another runs, over HTTP,
so the Rust and Python servers are measured the same way on the same prompts:
alone, during a long prompt's prefill (about 1,500 tokens by default; 22K with
`--long-repeats 900`; each opens with a run-unique line, so Python's prefix cache
cannot skip a repeat's prefill), and during another request's decode, where it
also reports the longest gap in the running request's stream. Its `stream`
scenario turns the question around: the long prompt arrives while another
request streams (`--stream-tokens`, 1,024 by default), and it reports the long
prompt's first token, how many tokens the stream got until then and the longest
gap between them. Greedy throughout; medians of `--repeats` runs.

```bash
"$B" serve --pack "$P" --port 8091 &                  # or Python: mtplx serve ... --port 8092
python rust/tools/parity/latency.py --url http://127.0.0.1:8091 --label rust \
    --out "$O/latency-rust.json"
```

`serve --decode-per-prefill R` (default 0.5) lets decoding requests run between
a long prompt's prefill chunks: after each chunk, decode rounds run for `R` times
the chunk's time before the next chunk. 0 is Python V3's policy, one decode
round a chunk; ratios past 2 act as 2.

## Long prompts (phase 3b)

Past `T // 4 > 512` (2,052 tokens) a full-attention layer (the trunk's ten and
the MTP head's) attends to the 512 key blocks its QSA indexer scores best, plus
its open tail. The port runs
Python's eager selector (`_select_eager`); `stock.env` keeps the Python side on
it (no pooled-direct scorer, no sparse prefill lane) and has it prefill the
prompt body in the port's 2,048-row chunks (unset, Python runs the whole body
in one forward). The port reads the same four width knobs
(`mtplx_engine::prefill_width_from_env`), so `stock.env` pins both sides at
2,048 rows with no tail merge, and `prefill-merged.env` moves both to
production's plan; `/health` shows the port's width as `engine.prefill_width`. `stock-mtp.env` turns that chunking off again for Python's MTP
lane, which then refuses prompts of 16,384 tokens or more, so the long MTP
check compares the port's MTP run with its own one-token run. `long_cases.py` writes
seeded ledger prompts of 4K, 8K and 22K tokens, each asking for three codes from
its start, middle and end; it needs no model, only the pack's tokenizer.

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
"$PY" -I rust/tools/parity/long_cases.py --pack "$P" --out "$O/long-cases.json"
set -a; . rust/tools/parity/stock.env; set +a
PYTHONPATH=$PWD "$PY" rust/tools/parity/reference.py --pack "$P" \
    --cases "$O/long-cases.json" --out "$O/py-long.json" --max-tokens 64
"$B" parity --pack "$P" --reference "$O/py-long.json" --out "$O/rs-long.json" --max-tokens 64
"$B" compare --reference "$O/py-long.json" --candidate "$O/rs-long.json"
"$B" parity --pack "$P" --reference "$O/py-long.json" --out "$O/rs-long-mtp.json" \
    --max-tokens 64 --mtp-depth 3
"$B" compare --reference "$O/rs-long.json" --candidate "$O/rs-long-mtp.json"
```

`parity` prints what the load found: how many full-attention layers have a QSA
indexer (10 of 10 on the Qwen4-35B-A3B packs, and the MTP head's with
`--mtp-depth`) and the tensors it left unread (none). The engine serves contexts
up to `MTPLX_CONTEXT_LIMIT` tokens (default 32,768, never past the pack's
`max_position_embeddings`). The 22K case holds about 5,600
blocks per layer, so each query's mask reads under a tenth of the context.

### The sparse prefill lane (phase 5)

On a tensor-unit GPU (M5, macOS 26.2 or later) the port runs Python's sparse prefill
lane for prefill chunks past its crossover (2,048 rows or more reaching 4,096 tokens, or
64 rows or more with 32,768 tokens of history), the four kernels production runs.
Python's own lane also takes 32 to 63 rows past that history with a kernel the port
does not have; there the port keeps the oracle's mask.
`MTPLX_QWEN4_QSA_PREFILL_ATTENTION=0` turns the lane off, and
`MTPLX_QWEN4_QSA_PREFILL_SELECTOR=0` keeps its attention but feeds it the eager
selection. The lane is class C against the oracle, so for the exact gate pick one pair:

- the oracle on both sides: Python with `stock.env`, and the port with both switches
  at 0 (`stock.env` sets them; the port's commands above do not source it, so source it
  for the port's run too, or set the two switches on its command line);
- the lane on both sides: `stock.env` then `qsa-lanes.env` for `reference.py`, against
  the port with its default switches.

The kernels are checked against Python's without a model:

```bash
PYTHONPATH=$PWD "$PY" rust/tools/parity/qsa_lanes_ref.py   # rewrites qsa-lanes-ref.json
(cd rust && cargo test -p mtplx-qwen4 qsa_lanes)
```

#### Block selection, block for block

Both sides can write the blocks each sparse prefill chunk selected, one file per attention layer,
in the same form. `MTPLX_QWEN4_QSA_SELECTION_DUMP=<dir>` arms the port
(`crates/mtplx-qwen4/src/qsa_dump.rs`). `selection_dump_ref.py` arms Python: it runs
`reference.py` through the hook behind `MTPLX_QWEN4_PREFILL_SELECT_STATS`, which sees every
selection before a tier consumes it.

Python selects blocks only where its sparse lane is on. Without tensor units that means
`MTPLX_QSA_PREFILL=1`, which `stock.env` turns off. The port writes whatever a forward attends
over: a tier's blocks, or the eager selection behind the oracle's mask. Give each run its own
directory, run one case per run, and use the same settings on both sides:

```bash
set -a; . rust/tools/parity/stock.env; set +a
MTPLX_QSA_PREFILL=1 MTPLX_QWEN4_QSA_SELECTION_DUMP=$O/sel-py PYTHONPATH=$PWD \
  "$PY" rust/tools/parity/selection_dump_ref.py --pack "$P" --cases "$O/case.json" --out "$O/py.json"
MTPLX_QWEN4_QSA_SPARSE_GQA=1 MTPLX_QWEN4_QSA_SELECTION_DUMP=$O/sel-rs \
  "$B" parity --pack "$P" --reference "$O/py.json" --out "$O/rs.json"
"$PY" rust/tools/parity/compare_selection.py "$O/sel-py" "$O/sel-rs" --json "$O/selection.json"
```

`compare_selection.py` prints, per chunk, the share of rows whose selected blocks are the same
set and the rows' mean and lowest overlap. It also lists any call only one side made, which means
the two sides' sparse-lane gates disagreed there. Each call brings the selection to the host
mid-forward, so a dump run is not a speed measurement.

## GDN recurrence lanes (phase 5 items 1 and 2)

Python's production runs two recurrence kernels on a prefill chunk with no
mask: the chunked-WY recurrence on NAX from 256 rows and the 32-column `wide`
recurrence from 128 to 255 rows; a decode step, a verify forward and anything
shorter run mlx-lm's stock kernel. The port launches the same Metal source
(`crates/mtplx-qwen4/src/recurrence/`) with Python's grids and template
arguments. `stock.env` turns both sides' lanes off (`MTPLX_GDN_WIDE_RECURRENCE`
and `MTPLX_GDN_CHUNKED_WY_NAX` for Python, `MTPLX_QWEN4_GDN_WY_NAX` and
`MTPLX_QWEN4_GDN_WIDE` for the port); `gdn-recurrence.env` turns them on again.
The port's switches are independent of each other, where Python's `wide`
switch also turns WY-NAX off. The port's `wide` is off by default, where
Python serves it: it has not passed the noise-floor gate past the first chunk
(plan, phase 5 items 1 and 2), so the port's default runs WY-NAX alone and
`gdn-recurrence.env` sets `MTPLX_QWEN4_GDN_WIDE=1` for Python's lanes arm.

Kernel level: the port's outputs are Python's bits on recorded inputs. Record
them on an M5 (no model, no lock; not during another holder's timing run),
then run the tests:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
PYTHONPATH=$PWD "$PY" rust/tools/parity/gdn_recurrence_ref.py
(cd rust && cargo test -p mtplx-qwen4 recurrence)
```

The precompute kernel never writes the top-right 32x32 block of each 64x64
`m_out` and `t_out` tile, so that block holds the buffer's earlier contents and
both sides zero it before hashing. The scan never reads it: the tests fill it
with NaN, both infinities and float16's largest value, and `y` and the state
stay Python's bits.

Model level: both lanes differ from the stock kernel by rounding (WY-NAX by
about 1.2e-3 rms on its outputs, `wide` by about 2e-5), so the port's lanes arm
is gated against its stock arm by KL and greedy agreement, and against
Python's lanes arm (`stock.env` then `gdn-recurrence.env`) by token equality.
Both sides' one-token traces carry each row's logsumexp, which `compare_kl.py`
needs, so it also measures Python's own drift (`reference.py --trace` on each
arm) and the two sides' traces can be compared logit for logit:

```bash
"$B" parity --pack "$P" --reference "$O/py-long.json" --out "$O/rs-stock.json" --trace
set -a; . rust/tools/parity/gdn-recurrence.env; set +a
"$B" parity --pack "$P" --reference "$O/py-long.json" --out "$O/rs-lanes.json" --trace
python3 rust/tools/parity/compare_kl.py --stock "$O/rs-stock.json" --candidate "$O/rs-lanes.json"
# Python's own drift, on the same cases
... reference.py ... --trace --out "$O/py-stock-tr.json"        # stock.env
... reference.py ... --trace --out "$O/py-lanes-tr.json"        # then gdn-recurrence.env
python3 rust/tools/parity/compare_kl.py --stock "$O/py-stock-tr.json" --candidate "$O/py-lanes-tr.json"
```

No standard case reaches `wide` with 2,048-row chunks (the short cases have
bodies under 128 rows, and the long cases end in tails of 35, 32 and 49 rows):
the gate adds cases whose body or last chunk has 128 to 255 rows. Each lane's
first-use check is logged in Python's words (WY-NAX's at load, `wide`'s on its
first forward), for example
`[gdn-chunked-wy-nax] on for ('mlx.core.bfloat16', ...): first 128 rows within
1.2e-03 RMS (outputs) and 3.5e-04 (state) of the stock kernel`.

The port's shipped default (`stock.env`, then `MTPLX_QWEN4_GDN_WY_NAX=1` with
`wide` left at 0) has no Python arm of its own, because Python's
`MTPLX_GDN_WIDE_RECURRENCE=0` turns off its whole dispatch, WY-NAX included.
So it is compared with Python's lanes arm on the three long ledger cases only
(ledger-4096, ledger-8192 and ledger-22528). There `wide` never serves: WY-NAX
runs their 2,048-row chunks and stock runs their short tails, on both sides.
So Python's lanes arm on those cases is exactly the WY-NAX-only arm.
The cases with a 128–255-row chunk are compared with Python only with both
lanes on.

## `causal` SDPA against the mask array (phase 5 item 9)

`MTPLX_QWEN4_CAUSAL_SDPA=1` lets dense attention of several rows use MLX's
`mask="causal"` (and Python's pad16 rule) instead of the boolean array, where
`mtplx_qwen4::causal` takes it for this GPU. On M5 that changes bits, so its
gate is a KL and greedy check against the stock arm, not identity.
`mtplx-rs kl` runs both arms on one loaded model. Each prompt is prefilled
twice in the engine's chunks, once per arm, each into its own cache. The stock
arm then decodes greedily, and the causal arm is fed the stock arm's tokens.
It reports KL(stock ‖ causal) per step over the whole vocabulary, argmax
agreement, and the first step where the argmaxes differ, which is where a free
causal run would leave the stock tokens. `--time-repeats N` adds each arm's
first-token time, alternating which arm runs first. `kl` wires nothing (it sets
MLX's wired limit to 0) and takes `MTPLX_MEMORY_LIMIT_BYTES` when it is set,
the same for both arms; a test copy run through the engine's own caps needs
`MTPLX_WIRED_LIMIT_BYTES=1`, since both engines read `0` as unset and wire
their default. The greedy check for MTP and block drafting is `parity` with
the switch on, compared against the stock references.

```bash
"$B" kl --pack "$P" --prompts "$O/py-stock.json" --max-tokens 64 --time-repeats 3 \
    --json-out "$O/kl.json"
MTPLX_QWEN4_CAUSAL_SDPA=1 "$B" parity --pack "$P" --reference "$O/py-stock.json" \
    --out "$O/rs-causal.json" --max-tokens 128
"$B" compare --reference "$O/py-stock.json" --candidate "$O/rs-causal.json"
```

## The LUT4 experts' float32 reference (Optimized-Speed pack)

The Optimized-Speed pack's routed experts are `lut4_lm`: 4-bit Lloyd-Max codes
over inputs rotated by a 32-wide Hadamard transform. `mtplx_mlx::lut4` holds
the port's float32 reference of one such projection over routed pairs
(`Lut4Switch::reference`), op for op as Python's `_lut4_indexed_mm_ref`: the
oracle the port's LUT4 kernels are checked against. Python's outputs on seeded
inputs are recorded in `lut4-mm-ref.json`. The test requires Python's bits at
every output while both sides run the MLX release the file records (0.32.2), and
allows one bf16 step on another release; failing there means re-recording on
that release. On an M5 both references' matmuls of two or more rows run at the
GPU's reduced float32 precision (up to 3e-4 of the sum of the terms'
magnitudes, against 1e-7 on the CPU), so neither is float32 throughout there;
the port's is on the CPU (`mlx_rs::with_device`).
Re-record them (no model, no lock; not during another holder's timing
run), then run the test:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
PYTHONPATH=$PWD "$PY" rust/tools/parity/lut4_mm_ref.py   # rewrites lut4-mm-ref.json
(cd rust && cargo test -p mtplx-mlx lut4 -- --nocapture)
```

`--nocapture` prints, per case, how many outputs are Python's bits and the worst
distance.

## The LUT4 experts' kernels (Optimized-Speed pack)

On a GPU with tensor units (M5), `Lut4Switch::forward` runs Python's stock arm
of `Lut4SwitchLinear`: the FWHT32 kernel rotates the rows, then the NAX tile
kernel of `prefill_moe_tiles` multiplies them by the routed experts' codes
(`mtplx_mlx::lut4::kernels`). The Metal text is Python's byte for byte: both
kernel bodies, `_LUT4_HEADER`, and MLX's headers as `_mlx_headers` assembles
them (seven more of them are vendored for this). Unaligned projections, and
work off the GPU, take the float32 reference, as in Python. On a GPU without
tensor units the forward refuses: Python's simdgroup kernel is not ported.
This is Python's arm under `stock.env` (`MTPLX_FUSED_GATE_UP=0`,
`MTPLX_PREFILL_MOE_FUSED_OUT_H32=0`). For a `lut4_lm` pack, production instead
fuses gate and up into one paired launch and the down rotation into the launch
before it. **As of 2026-12-20 the port pairs by default too** (`MTPLX_FUSED_GATE_UP`
read as Python's `_fuse_gate_up_sanitize` reads a `lut4_lm` pack: on unless the value
explicitly says off), because pairing is bit-inert in this kernel -- the epilogue
rounds each accumulator to the activation dtype before the product, and
`a_paired_module_writes_and_shapes_the_product` asserts the fused arm equals the
two-projection arm -- and served AR measured it worth 1.6-2.0 ms a token
(`results/port-flags-*`). The fold stays **off by default**: it is inert on bits but
cost 0.4-0.8 ms a token on top of pairing, and it is the lane that does not match
Python. The fused-arm verdict below is therefore now a statement about the port's
*non-default* fold plus Python's fused arm, not about pairing being unreachable:

| configuration (`stock.env` base, both sides) | result |
| --- | --- |
| both lanes off — the stock arm | **3 of 3 identical**, prompts identical |
| `MTPLX_PREFILL_MOE_FUSED_OUT_H32=1` alone | **3 of 3 identical** — the fold is bit-inert, as its docstring claims |
| `MTPLX_FUSED_GATE_UP=1` | **0 of 3** — diverges at tokens 52, 8, 39 |
| both lanes on | 0 of 3, at those same tokens |

The server-vs-server gate above (`lut4_token_gate.py --arm paired --arm paired_h32`,
`generation_mode=ar` read back from both servers' `/health`) reached the same verdict
independently: 0 of 3 in `paired` and 0 of 3 in `paired_h32`. Two harnesses agreeing —
one that imports Python's generation functions in-process, one that talks to two running
servers over HTTP — rules out a harness artifact as the explanation for the pairing
divergence, and their agreement that the fold changes nothing is the stronger form of
that claim.

**What that 0 of 6 was, and was not (2026-12-24, re-run attributed).** The nightly's
`0 of 6 arm-prompt pairs agree` was read for a day as a possible trunk numerics
regression, partly excused by the window having built a second worktree. Both halves of
that framing were wrong. The probe tree was detached at trunk, clean and two commits
behind, so it *was* a trunk measurement; and the two arms it ran differed only in a fold
that moves no bits, so six rows were three measurements (`summary.arms_that_collapsed`
says so now). Re-running with the stock control, the repeat control and the in-process
leg (`results/fused-gate-20261224-attributed.json`, binary `fad5075bb84d4a46`, tree
`df351bf0`, Rust sources unmodified) leaves **no unexplained pair out of nine**:

| arm | identical | attribution |
| --- | --- | --- |
| `stock` | 0 of 3 | 3 `python_served_runtime` |
| `paired` | 0 of 3 | 2 `python_lane_only`, 1 `python_served_runtime` |
| `paired_h32` | 0 of 3 | 2 `python_lane_only`, 1 `python_served_runtime` |

`python_served_runtime` is the finding that had nowhere to be written before: the port's
served text **is** Python's in-process greedy text (the `stock` arm's answer part, split
where the template closes thinking), and Python's *served* text is not. That is, the two
sides disagree because `mtplx.server.openai` does not reproduce Python's own `generate_ar`
— the gate had been scoring that against the port. The port's served AR answers match the
reference on 3 of 3 prompts; the fused arms add the lane difference already tabulated
above. Both servers also repeat their own answer at `temperature=0`, in-process and across
processes, so none of this is sampling noise — which is what the twice-served control is
for, since a text-equality gate cannot assume it.

The four-way breakdown locates the disagreement but not its cause. Port stock equals
port paired, so the port's pairing changes no numbers; Python stock does *not* equal
Python paired, so Python's fused lane genuinely changes them; prompts match in every
arm, so this is not encoding. The port pairs by concatenating `[gate | up]` and taking
the product in the tile kernel's epilogue, which reproduces the two-kernel arithmetic.
Python's fused lane does not, and the mechanism is **not yet identified** — these cases
run at decode widths through `switch_gate_up`, since `_FusedGateUpSwitchGLU._gu` refuses
the affine `gather_qmm` route for `lut4_lm`, so the wider-`N` `gather_qmm` explanation
that applies to affine packs does not explain this one. Candidates worth checking first:
tile scheduling for a 1,024-row buffer versus two 512-row launches, and rounding order in
the vendored `PAIR` epilogue.

Consequence as written on 2026-12-19: `MTPLX_FUSED_GATE_UP=1` must stay off until a
run reproduces Python's *fused* bits, and a test asserting `paired == apart` proves
nothing about parity with Python. **That instruction is superseded as of 2026-12-20
and the port now pairs by default.** The second sentence stands and was always
correct: `paired == apart` says nothing about Python. The error was the first
sentence's inference. If the port's pairing moves no bits of its own, then the port
with pairing on matches exactly the Python arm it matched with pairing off -- its
stock arm. Python's fused arm differs from Python's stock arm, so port-paired is no
further from Python-fused than port-stock already was; keeping the switch off bought
no parity, it only declined 1.6-2.0 ms a token. What the flip does *not* do is close
the fused-arm gap, and it does not touch `OUT_H32`, which stays off because it is
measured to cost time as well as being unmatched.
Two follow-ups the digests do settle: with `MTPLX_QWEN4_MOE_COALESCED=0` on both
sides, `pair-off` and `coalesced-off` give the same tokens at 2,105 and 8,249 prompt
tokens and different ones at 61, so Python's single switch moves bits at short
prompts through something other than the grouped lane, and that mechanism is still
unnamed. Compare against Python's fused arm when the goal is fused parity; compare
against Python's stock arm when the goal is the port's existing parity record.
`lut4-kernel-ref.json` records the outputs of Python's kernels on 20 seeded
cases. Fourteen use 64 experts at narrowed widths: gate and up width and down's,
one token, MTP3, block-8, 3,064 and 3,072 pairs (either side of where `plan`
widens the tiles), unsorted and sorted, no signs, no rotation, groups of 64, and
f16 rows. Six use the pack's shapes: 256 experts, 2,048 to 512 and 512 to
2,048, from one token to 16,384 pairs. The test requires Python's bits at every
output. The Metal text is vendored, so another MLX release changes none of it.
A failure on another release means re-recording on that release; the test fails
rather than skips. Re-record on an M5 (no model, no lock; not during another
holder's timing run), then run the tests:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
PYTHONPATH=$PWD "$PY" rust/tools/parity/lut4_kernel_ref.py   # rewrites lut4-kernel-ref.json
(cd rust && cargo test -p mtplx-mlx lut4 -- --nocapture)
```

The other kernel tests need no recording. The FWHT32 kernel gives the float32
rotation rounded once. A pair's bits do not depend on its call (alone or among
3,072 pairs, under either tile plan, sorted or not). Each output is the kernel's
bf16 operands' products, summed in float64 and rounded once, within float32
accumulation's error. The outputs also meet Python's first-use canary against
the float32 reference.

## The LUT4 kernels on a layer of the pack (Optimized-Speed pack)

The kernel gate of the port plan's LUT4 step 4 runs the kernels on real codes:
layer 1's three `lut4_lm` projections (gate and up, 2,048 inputs; down, 512),
256 experts each, read from the pack. `lut4_layer_ref.py` records Python's
`Lut4SwitchLinear` there, under `stock.env`'s arm, with seeded rows and router
choices (each token's 8 experts distinct, as a router's are). Each projection
is called at 1, 4, 8, 9, 64, 1,535, 1,536 and 2,048 tokens (8 to 16,384 pairs,
either side of 12,288, where `plan` widens the tiles), unsorted as `SwitchGLU`
calls it and sorted with the rows copied in expert order. Every call takes the
first tokens of one draw. Python's float32 reference also runs on the CPU at 1,
4 and 9 tokens. On the M5 GPU a float32 matmul of two or more rows is not
float32, so the gate's reference runs on the CPU, the port's too.

`crates/mtplx-qwen4/tests/lut4_layer.rs` reads the layer through
`Weights::load_matching` (only the shards that hold one of its tensors, and
only its tensors) and `Weights::switch`. It requires:

- the nine tensors and the inputs to be the ones recorded (SHA-256);
- Python's tile plan and bits at every call, all finite;
- a pair's output to be the same at every width, sorted or not;
- Python's bits from the CPU reference, and the kernel within the
  thresholds of Python's first-use canary against it (cosine at least
  0.9995, relative L2 at most 0.03), over every output rather than the
  canary's sample;
- MLX's peak memory under 1 GiB: the layer (453 MB) and the calls' arrays,
  with no room for a second layer's experts or a whole shard.

The recorder holds Python's own outputs to the same finiteness, call
independence and canary. When they fail, it writes the file and then fails,
so a failure there is Python's, not the port's.

On another MLX release it fails, asking for a re-recording. It is ignored by
default, because it reads the pack. With `--ignored` and no `MTPLX_LUT4_PACK`
it says so and passes, unless `MTPLX_KERNEL_FIXTURES_REQUIRED` is true (`1`,
`true`, `yes` or `on`).

Run both in one MP-M5 window, as for any model load: queue the window in
`~/.mtplx/locks/m5-window-queued/`, and wait outside the lock until the
5-minute load average is under 8 and production has been idle for 10 minutes.
Then take `~/.mtplx/locks/m5-model-load`. Build the test binary beforehand,
while the lock is free. The window takes about a minute, and nothing runs on
MP-M2.

```bash
P=~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
PYTHONPATH=$PWD "$PY" rust/tools/parity/lut4_layer_ref.py --pack "$P"   # rewrites lut4-layer-ref.json
(cd rust && MTPLX_LUT4_PACK="$P" MTPLX_KERNEL_FIXTURES_REQUIRED=1 \
    cargo test --release -p mtplx-qwen4 --test lut4_layer -- --ignored --nocapture)
```

## The LUT4 token gate (step 5's window)

`lut4_token_gate.py` runs the pack's token gate in one window: the parity
prompts past Python's stock arm (`stock.env`, whose `MTPLX_FUSED_GATE_UP`,
`MTPLX_QWEN4_MOE_COALESCED` and `MTPLX_PREFILL_MOE_FUSED_OUT_H32` are the
plan's three), then past `mtplx-rs serve`, one model copy at a time, both
sides' exact outputs recorded in one JSON file. It refuses to run unless
`MTPLX_LUT4_PACK` names the pack and `--port` gives an explicit free port,
never touches 8000 or 8003, and takes no lock — the window's lock is the
coordinator's, taken as above.

Two things it pins, because both sides' defaults disagree. **The lane arm**:
`--arm stock|paired|paired_h32` writes the three LUT4 lane values *after*
`stock.env`, and every arm names every lane. Python's fused gates are on unless
explicitly falsy; the port now reads `MTPLX_FUSED_GATE_UP` the same way for a
`lut4_lm` pack (since 2026-12-20, `moe.rs:fused_gate_up_enabled`), but
`MTPLX_PREFILL_MOE_FUSED_OUT_H32` is on by default for Python and off by default
here — so an unnamed lane would compare the two engines' defaults rather than the
lane. `MTPLX_QWEN4_MOE_COALESCED` stays 0 in every arm: both engines have the lane, but
a prompt of more than 32 rows is prefilled differently by Python's paired gate and up, so
an arm with it on would disagree from the first token for a reason that is not the lane.
**The generation arm**: `--generation-mode` (default `ar`) is passed to both
servers, because Python's server defaults to `mtp` and `mtplx-rs serve` defaults
to one token at a time — an unpinned gate compares speculative against AR and
scores the difference as a numerics failure, which is what the first run of this
gate did. Each side's `/health` `generation_mode` is read back and the run refuses
if it is not what was pinned, so the record proves the arm rather than asserting it.

Passing `--block-width` alongside `--mtp-depth` is a clap conflict even at 0, so the
gate names only `--mtp-depth`. The prompts are the three `"model": true`
cases of `cases.json`; `--case NAME` runs any case, `--dry-run` checks every
refusal and prints the plan. Build `mtplx-rs` first, then, in the window:

```bash
P=~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
B="$(cd rust && cargo build --release -p mtplx-cli >&2 && cargo metadata --format-version 1 --no-deps | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/mtplx-rs"
MTPLX_LUT4_PACK="$P" "$PY" rust/tools/parity/lut4_token_gate.py --dry-run --port 8123
MTPLX_LUT4_PACK="$P" "$PY" rust/tools/parity/lut4_token_gate.py --port 8123 --rust-bin "$B" --out "$O/lut4-token-gate.json"
```

`results[*].identical` in the record is the gate's reading: the plan wants
it on every prompt. Read `summary.unexplained_pairs` before opening an issue on it:
`0` with a nonzero `identical` gap means the disagreement landed on a lane or on
Python's own served runtime, and `null` means no stock control ran, so the record
does not know. `attribution.per_prompt` names which, per prompt. The whole-model forward itself is
`crates/mtplx-qwen4/tests/lut4_speed_all.rs` (ignored by default, same
variable), and the 40 layers' headers with the sidecar's are checked without
loading by `the_speed_pack_headers_agree_with_its_config` (`weights.rs`).

## `quantized_matmul` padded to 16 rows (phase 5 item 11)

`MTPLX_QMM_PAD16=1` pads a stock `quantized_matmul` of 6 to 12 rows with zero
rows to 16 where MLX would run `qmv_wide` and 16 rows reach its `qmm`
(`mtplx_mlx::qmm_pad`): on a tensor-unit GPU, projections whose K or N is past
4,096. `stock.env` sets it to `0`. Python never pads. The lane never reaches a
row-stable forward, so greedy verify keeps its one-row bits; with the default
settings it serves the block drafter's head, MLP and tap projection, and
prefill forwards of 6 to 12 rows. None of the parity cases has such a prefill
forward, so parity with the switch on must give the stock references' tokens in
every mode. Block-8's acceptance can move, because the drafts change. The class C
gate is the natural-text KL check of "The KL gate past the first chunk" in the
port plan, on prefixes whose last chunk has 6 to 12 rows. Measured on M5 it slows
block-8 decoding and stays off by default; the port plan's item 11 has the
results.

```bash
MTPLX_QMM_PAD16=1 "$B" parity --pack "$P" --reference "$O/py-stock.json" \
    --out "$O/rs-pad16-block8.json" --max-tokens 128 --block-width 8
"$B" compare --reference "$O/py-stock.json" --candidate "$O/rs-pad16-block8.json"
```

## Finding where two runs part

Record per-layer dumps of the first forwards of one case on both sides, then
compare them:

```bash
# Python (stock arm)
... reference.py ... --dump-dir "$O/py-dump" --dump-case single-user --dump-forwards 4
# Rust
"$B" parity ... --dump-dir "$O/rs-dump" --dump-case single-user --dump-forwards 4
python rust/tools/parity/compare_dumps.py "$O/py-dump" "$O/rs-dump"
```

Each `forward_NNN.safetensors` holds `input_ids`, `layer_in_0`, every
`layer_NN` output (`[B, S, hc * hidden]`) and the last row of the logits, and
inside each layer its probes: the token mixer's input and output
(`layer_NN.mixer_in`, `.mixer`), the expert block's (`.moe_in`, `.moe`), and in
it the router logits (`.router`), the chosen experts (`.inds`), every expert's
output before weighting (`.routed`), the shared expert's output (`.shared_mlp`)
and its gate logit (`.shared_gate`). The first array that is not `exact` is the
layer, and the probe, to read.

A full-model dump needs the full model loaded twice over the session. To dump
layer by layer on less memory, slice the pack and run the same steps on the slice:

```bash
python rust/tools/parity/slice_pack.py --pack "$P" --layers 4 --out "$O/pack-l4"
```

## S-Mode prefill W4A8 (lossy, off by default)

`crates/mtplx-qwen4/src/prefill_w4a8.rs` ports Python's dense prefill W8A8/W4A8
lane (`mtplx/smode/prefill_w4a8.py`, served by `prefill_w4a8_scope` in
`mtplx/generation.py`): each row's activations quantized to INT8, an int8 GEMM
against the pack's own 8-bit codes, and a split-K reduction where the tiles
alone do not fill the GPU. The three Metal kernels are Python's source byte for
byte (`src/prefill_w4a8/`). It serves `linear_attn.in_proj_qkv`, `in_proj_z`
and `out_proj` and `self_attn.o_proj`, on prefill chunks only, from 16 rows to
511 (Python's dequantize-and-GEMM lane takes 512 and up on an M5). It is on only
for `MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX=1` on a tensor-unit GPU, for prompts of
at least `MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN` tokens (default 2,048);
`MTPLX_QWEN4_PREFILL_DQ_GEMM=0` lifts the 512-row ceiling, as it does in Python.

`prefill_w4a8_ref.py` records Python's lane on seeded inputs (an M5, no model)
into `prefill-w4a8-ref.json`: the kernels' source and header digests, each
case's launches and the digest of every stage (the served shapes at 16, 22,
100, 511 and 2,048 rows, 4-bit packs at groups 64 and 32, float16 and float32
inputs, and NaN and zero rows through both epilogues), and Python's split-K
choice over 1,456 shapes. The tests require those bits, measure the lane
against stock `quantized_matmul` (both against a float32 oracle on the CPU),
and check that with the lane off every projection is the stock call's bits:

```bash
PYTHONPATH=$PWD "$PY" rust/tools/parity/prefill_w4a8_ref.py
(cd rust && cargo test -p mtplx-qwen4 prefill_w4a8 -- --nocapture)
(cd rust && cargo test --release -p mtplx-qwen4 w4a8_timing -- --ignored --nocapture)
```

Measured on the M5 Max: the lane is within about 0.85% rms of the float32
oracle where the stock call is within 0.17 to 0.30%; through a GDN block that
is 3.0% rms of the stock block's output, and 1.35% through an attention layer.
It is also about ten times slower than the stock call at every served shape,
100 to 2,048 rows, and Python's own lane, timed the same way, is as slow. The
model-level KL gate has not been run.

## S-Mode's 8-bit hyper-connection verify read

`MTPLX_QWEN4_HC_VERIFY_Q8=1` (also `true`, `yes`, `on`; anything else is off)
gives every trunk hyper-connection and the final mixer an 8-bit pack at load
(`mtplx_qwen4::hc_q8`, Python's `mtplx/kernels/hc_verify_read_q8.py`), and
verify forwards of 2 to 16 rows read through it, the attention block's write
folded into the expert read. The MTP head, one-token and batched one-token
decode, and prefill keep the bf16 read. The lane is lossy, so it gives up
`RowStable`'s verify-row-equals-decode-row bits; the gate for a model run is
a KL and greedy check, not identity. Without a model, the kernels are held to
Python's: `hc_verify_q8_ref.py` records the pack and every route's launches
and outputs on seeded Qwen4-35B-A3B-shaped weights (rows 2 to 16, read and
final mix, with and without the pending write, and rows 7 to 16 again on the
portable kernels a GPU without tensor units takes), and `cargo test -p
mtplx-qwen4 hc_q8` checks the Rust pack, kernel sources, grids and every
output bit for bit. `hyper::tests` check the switch-off identity, that the
lane writes the stock write's bits, and the lane's error against a float32
read on the CPU beside the bf16 read's (`--nocapture` prints the table).

```bash
PYTHONPATH=. "<runtime-venv>/bin/python" rust/tools/parity/hc_verify_q8_ref.py
cargo test -p mtplx-qwen4 hc_q8
cargo test -p mtplx-qwen4 the_lane_read_is_close -- --nocapture
cargo test --release -p mtplx-qwen4 hc_q8_read_timing -- --ignored --nocapture
```

## S-Mode's INT8 KV cache (`MTPLX_QSA_KV_INT8`)

`qsa_kv_int8_ref.py` records Python's symmetric INT8 KV lane
(`mtplx/kernels/kv_int8_nax_attend.py`) on seeded inputs into
`qsa-kv-int8-ref.json`: the 16 kernels Python builds (names, inputs, outputs,
row-contiguity, source and header hashes), the split tables, and every launch
(grid, threadgroup, output shapes, `params` words) and output digest of the
quantizer, the dense reader (one split and split with the combine, 1 to 16
rows, with and without the fused gate) and the token reader over
`_select_eager`'s rows-gather lists. With `--write-sources` it also writes the
14 source pieces the port vendors in `crates/mtplx-qwen4/src/kv_int8/`.

```bash
PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
    rust/tools/parity/qsa_kv_int8_ref.py --write-sources rust/crates/mtplx-qwen4/src/kv_int8
cd rust && cargo test -p mtplx-qwen4 kv_int8
cargo test --release -p mtplx-qwen4 kv_int8_timing -- --ignored --nocapture
```

The port passes offsets as integers, as Python's eager calls do. The recorder's
`dynamic_checks` also run Python's serving form (offsets as arrays): it gives
the same bits for token calls, but splits a dense call by the cache's capacity.
The port's results equal the integer form.

## The v3 routes are not the block-drafter verify; hyper rows batch (2026-12-28)

**Production's native v3 routes do not move the block-drafter verify.** A
pinned-width-4 production profile (`MTPLX_NATIVE_ENGINE_PROFILE=1` with
`MTPLX_NATIVE_ENGINE_DUMP`) and a lane ablation turning off
`MTPLX_V3_MOE_PANEL`, `MTPLX_V3_GDN_TREE`, `MTPLX_V3_HC_DECODE`,
`MTPLX_V3_GQA_PAGED_ATTEND`, `MTPLX_V3_QSA_INDEX`,
`MTPLX_V3_PLE_SEGMENTED` and `MTPLX_V3_DENSE_MLP` each left the verify's
launch count at 770.55-771 per run, its GPU time at 12.04-12.11 ms and its
acceptances unchanged. The verify is the native engine's replay of MLX
launches; the v3 operations are not on it. Porting `v3_gdn_tree`,
`v3_hc_decode`, `v3_gqa_paged_attend` or `v3_affine_moe_panel` would not close
the verify gap. Do not port them for this target.

**Production's fixed-width-4 verify is 12.04 ms of GPU and 12.9 ms including
encode and CPU**, and its profile names the kernels that matter:
`moe_grouped_glu_fast` (40 launches, 3.476 ms of profile GPU time),
`affine_qmv_wide` (80, 3.456), `hc_verify_down_split` (80, 1.138),
`hc_verify_up` (81, 1.016), `qwen4_qproduct` (1, 0.920),
`moe_fused_down_blk` (33, 1.554), `gdn_deferred_verify` (30, 0.744),
`qsa_rows_values` (10, 0.451), `moe_grouped_route_tailbm` (40, 0.391),
`moe_grouped_rlog` (40, 0.366), `hc_verify_norm` (81, 0.356),
`qsa_rows_scores` (10, 0.174) and the QSA selector kernels. The profile's
first three layers run at a lower clock and inflate these totals; the served
health of the same program measured 12.04 ms. The port's matching kernels are
its fused MoE, its `DenseLinear` projections, its stream read, its GDN step,
its dense attention and its head. The QSA gather and selector lead is real in
production but is not a port win, below.

**The QSA rows-gather regresses the port at 8K.** With
`MTPLX_RS_QSA_ROWS_ATTEND=1`, free-row class timing at history 8,192 raised
the attention class from 2.534 to 3.060 ms (+0.526); the other classes changed
by -0.016 to +0.121 ms and the whole from 18.100 to 18.410 ms. A three-round
served 8K sampled A/B measured 5.914 against 5.590 ms/token median (-5.5%)
and changed the outputs. Production's gather wins because its dense path is
slower; the port's dense path is MLX's SDPA. The gather remains off by
default; its earlier small win at block width 8 does not transfer to the
served width 4.

**Production's pooled selector scores are not a port win.** The port ported
production 3.0.0's lossless `qsa_verify_select._pooled_scores_kernel`: one
launch for the pooled-bank cast, the score product, ReLU, the ordered head
sum, divide, visibility mask and tie-break. Its selection-level test matched
the stock matmul-plus-`qsa_verify_scores` chain on production's probe shapes
(256, 549, 2,112 blocks; the 549-block case with ReLU ties) and the real
2,050-block verify geometry. The fused kernel was still slower: class timing
at 8K raised the attention class from 2.534 to 2.808 ms (+0.274) and the
whole from 18.100 to 18.064 (the other classes moved by +0.7-2%, within the
window's variation). The port's compiled f32 matmul plus its score kernel is
faster on MLX 0.32.2 at 4 rows. The kernel was reverted.

**The hyper read batches its rows.** `stream_read`'s down and up launches now
compute all rows together (`gemv_rows.metal`): each weight element is loaded
once and multiplied against every row, while each row's accumulation keeps
the one-row order and bits. `three_launches_equal_the_chain` passed at batch
1 rows 1, 3, 4, 8 and 16 and batch 2 rows 4. The six-mode parity gate stayed
10 of 10 cases identical in all six modes (acceptances 59.5%, 41.5%, 52.3%
and 27.8%), the six sampled-law tests passed and the replay bit test passed.
A same-window 8K sampled A/B measured 5.661 against 5.712 ms/token median
(+0.9%; ranges 5.367-6.205 against 5.333-6.309), with identical outputs and
acceptance. Production pinned width 4 measured 5.309 ms/token in that window.

**Joining the indexer's qk projection with q/k/v is neutral.** Production's
`_QSA_QKV_PROJS` is `("q_proj", "k_proj", "v_proj",
"indexer.index_qk_proj")`, and the profile shows 20 `affine_qmv_wide`
launches per verify for the ten full-attention layers. The port's attention
class reports 30 `affine.quantized_matmul` launches (the joined q/k/v, the
indexer's qk and o). Adding the indexer's qk weight to the port's `Projections` join cut
the round from 1,608 to 1,598 launches, but free-row class timing moved the
attention class from 2.534 to 2.600 ms and the whole from 18.100 to 18.089:
the join is neutral at rows 4 because the wider MLX quantized matmul does not
recover the launch saving. The join was reverted. The port's remaining
attention deficit is therefore in the selector/attention work, not the
projection launch count.

**The QSA selection mask fuses, and the token-list kernel now runs on uint32
(2026-12-28).** MLX's argpartition returns uint32; `qsa_select::tokens`
accepted only int32, so the opt-in rows-gather lane was rebuilding its token
lists through `kv_int8::token_lists`'s eager chain. It now accepts both integer
dtypes and keys its kernel cache by the index dtype; the test matches both
int32 and uint32 lists against the eager chain. The rows-gather lane is still
slower than the dense path: after the fix, 8K free-row class timing gave
3.041 ms attention for rows-gather against 2.667 ms for the dense path, so
`MTPLX_RS_QSA_ROWS_ATTEND` remains off by default.

The port now uses production 3.0.0's `qsa_verify_select._MASK_SOURCE` for the
verify selection mask above the top-k. The kernel takes the full uint32
argpartition output, marks the selected blocks and the open tail, and the
port appends the small causal tail when the total is not a multiple of the
ratio. A Rust test matches it to the eager mask chain at four geometries,
including a non-divisible total. In a ten-layer MLX graph the eager mask chain
measured 0.365 ms, the fused mask 0.156 ms, chain plus SDPA 1.202 ms and
fused-mask plus SDPA 0.951 ms. A five-round same-window 8K sampled A/B moved
5.612 to 5.449 ms/token median (+3.0%) with identical outputs and acceptance;
production pinned width 4 measured 5.638 ms/token. The short-prompt arm, which
does not take the mask kernel, also read 5.730 to 5.515 ms/token (+3.9%), so
the served medians carry a roughly four-percent order/noise band; the
controlled ten-layer graph is the kernel's evidence. The long-context
`ledger-8192` parity stayed identical (32 tokens, 0.0000 top-1 logit gap), and
the six-mode parity (10 of 10 identical in all six modes, same acceptances),
the six sampled-law tests and the replay bit test all passed.

The eight-seed sweep after the mask fusion measured the port at 5.580
ms/token at 8K against production's 5.577 (production 0.1% ahead), improving
from 5.644 against 5.526 (production 2.1% ahead) before the mask; the short
arm was 5.578 against 6.079 (the port 8.2% ahead).

**The dense selector now uses production's radix top-k and chunked mask
(2026-12-28).** MLX's `argpartition` is a full stable merge sort.
Production's dense selector takes the top-k with its single-launch four-pass
MSB radix kernel (`qsa_verify_select.block_topk_select`) and masks the compact
set with `dense_mask_for_context`'s chunked mask. The port now follows that
path for the geometries the kernels serve (rows <= 16, blocks <= 32768,
topk <= 512), keeping the full argpartition and simple mask as the fallback.
The radix top-k selects the same block set as argpartition's last `topk`
columns in a test with exact duplicate scores; its order is the radix rank
order, not argpartition's, so only the order-independent dense mask path uses
it and the token/gather path stays on argpartition (production's gather path
uses `qsa_block_topk.last_k`, whose order matches the sort's). A second test
matches the chunked mask to the eager mask at four geometries, including a
non-divisible total. In a ten-layer MLX graph the port's argpartition plus
simple-mask selector measured 0.534 ms against production's radix plus
chunked 0.236 ms. Free-row class timing moved attention from 2.667 to
2.488 ms and the whole from 18.036 to 17.959 ms. A five-round same-window A/B
moved 5.492 to 5.423 ms/token (+1.3%) with identical outputs and acceptance;
the short-prompt arm, which does not use the radix selector, also read 5.594
to 5.551 (+0.8%), so the served delta includes order/noise. The 8K
`ledger-8192` parity stayed identical (0.0000 top-1 logit gap), and the
six-mode parity (10 of 10 identical in all six modes, same acceptances), the
six sampled-law tests and the replay bit test passed.

With the radix selector, an eight-seed sweep measured the port at 5.481
ms/token at 8K against production's 5.615 (the port 2.4% faster); the short
arm was 5.550 against 5.871. A confirmatory eight-seed sweep measured 5.511
against 5.515 (the port 0.1% faster); the short arm was 5.524 against 5.861.
In the first sweep the paired per-round differences were mixed (the port was
faster in 3 of 8 rounds; mean production-minus-port 0.0125 ms), so the 8K
lead is small and noisy: the port's median was below production's in both
sweeps, but the second confirms only a tie. The short arm is consistently
ahead by 5.5-5.7%. The port's remaining 8K gap is small; the gather/token
path and the remaining selector work are the next targets.

**The mask path skips visibility arrays; the final sweep (2026-12-28).** The
dense mask path built `valid`, `nb_q` and `blk` even though the fused score
kernel, the radix top-k and the chunked mask do not read them. The mask path
now computes only the masked scores and `qpos`; the eager and token paths
still build the arrays. Free-row class timing moved attention from 2.488 to
2.445 ms and the whole from 17.959 to 17.909 ms. (A Python measurement of the
unused arrays, 0.204 ms when explicitly evaluated, overestimated the saving
because MLX's lazy graph did not evaluate the dead nodes; the measured
attention drop is the 0.043 ms above.) A speed-only experiment that put the
radix top-k in the opt-in gather token path (ignoring its different order)
moved the gather attention class from 3.041 to 2.932 ms, still 0.444 ms slower
than the dense 2.488 ms; the gather lane stays off, and a real gather port
would need production's order-preserving `qsa_block_topk.last_k`. The final
eight-seed sweep with the visibility skip measured the port at 5.471 ms/token
at 8K against production's 5.609 (the port 2.5% faster), with the short arm
at 5.575 against 5.883 (the port 5.2% faster). Across the three radix sweeps
the port's 8K medians were 5.481, 5.511 and 5.471 against production's 5.615,
5.515 and 5.609; the port's median was lower in every sweep. The per-round
paired differences remain content-dependent (different accepted token streams
per arm and round), so the median over eight seeds is the comparison. With
the six-mode parity, the six law tests, the replay test and the 8K ledger
parity green, the port now matches production's quality and beats it on the
served speed of this pack.

## Python 3.1.0 production is the current target (2026-12-28)

The served production compared above is the 3.0.0 overlay on port 8003. The
only 3.1.0 install on this machine is the Python source worktree
`hopeful-ritchie-52cbea`; its live 8003 server was still 3.0.0. The 3.1
worktree has no built `_engine`, and the 3.1 server requires it: without the
native engine it logs `Native Metal engine UNAVAILABLE ... serving via slower
MLX fallback` and its first engine-less samples were 7.9-9.3 ms/token on the
short prompt and 6.6-8.6 at 8K. The native engine built from the same 3.1
sources (`/private/tmp/mtplx-rust-beat/native-stage/.../_engine.cpython-314-darwin.so`)
was loaded through `MTPLX_NATIVE_ENGINE_MODULE` for the comparison. With it
`/health` reports `native_engine.replay: true`, verify native share 90.8%,
draft native share 87.4%, and its `block_draft.verify` site records 765.76
launches per run at a GPU p50 of 13.72 ms.

An eight-seed sweep with the same driver, prompts and production arguments as
the 3.0 sweeps measured the port at **6.251 ms/token on the short prompt
against Python 3.1.0's 6.506** (port 3.9% faster), but **6.172 at 8K against
Python 3.1.0's 5.950** (Python 3.1.0 3.7% faster). The port was faster in 7 of
8 paired short rounds and only 2 of 8 paired 8K rounds, so the 8K result is
the consistent part. The 3.1 server's own predicted decode was a median
5.516 ms/token at 8K against the port's 6.125 (client 5.950 against 6.172).
Its reported block-draft width was 4, as was the port's; the Python arm's
reported acceptance median was 0.639 against the port's 0.613 and its
reported tokens per round 3.24 against 2.64. These are the driver's fields
over different stats layouts, so they are directional, not a clean
acceptance comparison. The port's earlier 2.5% 8K lead over 3.0.0 is
therefore superseded.

The served path's launch count is lower than production's: `launch-census
--block-width 4` at 8K counted **551 launches per verify** with the fused
experts lane on, against the 3.1 engine's recorded verify program at 765.98
launches. The class-timing harness's 1,608/1,242 figures are the stock-MoE
exactness path (`MTPLX_CLASS_TIMING_FREE=1` forces `FusedExperts` off) and
are not the served path; they must not be used for launch-count comparisons.
A direct `verify_arms free:all+1` measurement at 8K measured 14.173 ms per
verify (min 13.917) with 5.657 ms host-only, against Python 3.1's native
verify at 14.074 ms engine wall, 13.714 ms GPU p50 and 14.584 ms whole. The
port's GPU verify is therefore close to Python's default adaptive-width engine
wall (about 0.7% behind; 3.3% behind its GPU p50); the larger server `verify_seconds` gap
(16.013 against 14.584 ms) is host/other overhead. The port's recorded-launch
replay is off: it cuts graph-build time but not the GPU floor, and its
short-prompt A/B was slower (167.7 against 182.1 tok/s). The v3 decomposition
above shows those routes are not on the block-drafter verify and should not be
ported for it. The next targets are the draft token yield (round count) and
the per-dispatch kernel/host work, not launch-count fusion. The six-mode
parity, six law tests, replay bit test and 8K ledger parity remain green.

### Stage comparison (same eight-seed sweep)

All figures below are medians over the eight 8K samples. The port's verify and
draft clocks are its server's `speculation.verify_seconds` and
`draft_seconds` divided by `verify_calls`; Python's are its native-engine
site p50s from `/health`. They are the engines' own stage clocks, not an
identical instrument.

| stage | Rust port | Python 3.1 | better |
| --- | ---: | ---: | --- |
| prefill `prompt_ms` | 1558.64 | 1561.54 | port (0.2%) |
| TTFT | 1.5637 s | 1.6057 s | port (2.6%) |
| draft proposal, whole/verify | 1.468 ms | 1.347 ms | Python (8.2%) |
| draft engine wall/GPU | — | 1.141 / 1.155 ms | — |
| target verify, server clock/verify | 16.013 ms | 14.584 ms | Python (8.9%) |
| target verify, `verify_arms` all lanes | 14.173 ms (min 13.917) | 14.074 engine wall / 13.714 GPU (default adaptive) | Python (0.7% vs wall; 3.3% vs GPU) |
| host graph build, measured separately | 5.657 ms | ~0.5 ms native engine host/site overhead | Python, but mostly hidden by launch-ahead |
| verify launches/run | 551 | 765.98 | port |
| server predicted decode | 6.125 ms/token | 5.516 ms/token | Python (9.9%) |
| client decode | 6.172 ms/token | 5.950 ms/token | Python (3.7%) |
| client overhead (client - server predicted) | 0.047 ms/token | 0.434 ms/token | port |

At the short prompt the same pattern holds more sharply: the port's server
predicted decode was 6.202 against Python's 6.134 ms/token (Python faster),
while its client decode was 6.251 against 6.506 ms/token (port faster). The
port's overall short win is therefore the token-delivery/transport path, not
a faster model. Its client overhead was 0.049 against Python's 0.372
ms/token, and its prompt/TTFT stage was ahead (78.66 against 80.86 ms;
0.0793 against 0.1208 s).

Python's health counters give the actual verify rounds: differencing the
short-request and long-request `block_draft.verify.calls` per seed gives a
median of 39.0 rounds, against the port's 45.5 `verify_calls`. With both
producing 128 tokens, the port averaged about 2.81 tokens/verify (2.92
drafts, 1.70 accepted) against Python's 3.28 (3.31 drafts, 2.29 accepted).
Python's block drafter therefore drafts more per verify and accepts more per
draft in this window; its `speculation` reports `bonus_tokens` and
`correction_tokens`, which the port does not expose. The driver's Python
`tokens_per_round` (3.24) uses `predicted - accepted` as the round count and
is approximate when those extra tokens exist; the health delta is the exact
round count. The acceptance difference was not present in the earlier 3.0
eight-seed sweeps, so it should be rechecked over more seeds before being
treated as a permanent law; the round and draft-yield difference in this
window is measured.

The benchmark also uses a different port configuration: `--no-session-bank`,
while Python production keeps its in-memory session cache on (its SSD session
cache is off in these sweeps). These fresh requests have no cache hits, so
that difference is not in the numbers above; repeated prompts could favor
Python. The stage-level verdict is therefore not that the port is ahead
everywhere: prefill/TTFT, host processing and token delivery are port wins,
while draft proposal, draft token yield and target verify are Python 3.1
wins. Matching Python's verify whole (14.584 ms) at the current transport
would save about 0.51 ms/token at 8K, moving the port from 6.172 to roughly
5.66 and flipping the 8K result to about a 5% lead; matching its engine wall
(14.074 ms) would save about 0.69 ms/token, about an 8% lead. That is the
margin available from fixing the core verify, and the reason the current
2-5% overall edge is not the ceiling.

The draft-yield comparison is not like-for-like in one respect. The port pins
block width 4 (the last token and three drafts); Python's production default
runs its adaptive width controller. Its reported `block_draft_width` was 4 for
all eight long runs, yet its health-derived rounds and drafted/accepted counts
show more drafts and accepted tokens per verify than the port's fixed width 4.
The earlier pinned-width-4 production sweep measured ~12.9 ms per verify and
3.0 drafts a round, matching the port's nominal width; the Python default's
extra drafts in this window are consistent with the controller using a wider
round while the reported width stays 4. The port's own width-5/6 arms were
slower, so matching the default's aggressive width is not a free win. The
first clean comparison is port width 4 against Python pinned width 4; the
engine-only gap against the earlier pinned-width-4 profile is about 1.3 ms
per verify, while the Python default's token yield is the larger server-side
advantage in this sweep. The next work is either to make the port's width-4
engine fast enough to beat the pinned target, or to add a width policy that
beats the default's token yield; the current fixed-width-4 process does not
do both.

**Compiled rows-gather and order-preserving `last_k` (2026-12-28).** The
opt-in rows-gather path now compiles its reshape/cast/scale/mask/softmax chain
(`cached_compile!`) and uses production's `qsa_block_topk.last_k` block sort,
keys and rank kernels for the token order. The bit-exact tests pass
(`last_k_matches_argpartition`, including duplicate scores and a
non-multiple-of-2,048 bank; `rows_attend_matches_the_gathered_chain`). At 8K
free-row class timing the compiled gather attention class read 2.719 ms in a
window where dense read 2.470; the earlier pre-compile gather class was 2.932
in an earlier window. The padded 8K last_k path read 3.081 against dense 2.732
ms in another window. The lane remains off by default. The token path uses last_k only when
the bank width is already an exact multiple of 2,048 blocks (and at least two
such blocks, so no padding); at 8K the port keeps its actual-width
argpartition, which was faster than the padded 4,096-block last_k. The
production gather's advantage is therefore not just the selector; it is the
native engine's compiled/replayed verify around the same kernels. The served
dense path and quality gates are unchanged.

### Pinned-width-4 like-for-like sweep (2026-12-28)

The eight-seed comparison above used Python production's default adaptive
width against the port's fixed width 4. A second eight-seed sweep pinned
Python 3.1 to `MTPLX_BLOCK_DRAFT_WIDTH=4` (its `speculation.block_draft_width`
was 4 in every usable run), matching the port's fixed width 4. The Python arm
had seven usable runs and the port eight. Medians:

| workload | Rust port | Python 3.1 pinned width 4 | Python faster |
| --- | ---: | ---: | ---: |
| short | 5.863 | 5.570 | 5.3% |
| 8K | 6.046 | 5.674 | 6.6% |

The port was faster in three of the seven paired rounds at each length. The
short port median includes one 10.7 ms outlier; its paired median difference
was -0.104 ms/token. The 8K paired median was -0.565 ms/token (Python faster).
The Python widths were 4 in all seven runs; the native engine was loaded, and
its `block_draft.verify` site issued 753.22 launches per run on short and
767.44 on 8K, against the port's 551. The port still issues fewer launches and
has lower client delivery overhead, but it loses the engine stages by more
than that transport advantage.

The same-window stage clocks are:

| stage | Rust port | Python 3.1 pinned width 4 |
| --- | ---: | ---: |
| short verify, per round | 13.801 ms | 12.565 ms whole (12.207 engine wall, 11.943 GPU) |
| short draft, per round | 1.296 ms | 1.207 ms whole |
| 8K verify, per round | 15.153 ms | 12.792 ms whole (12.554 engine wall, 12.300 GPU) |
| 8K draft, per round | 1.396 ms | 1.213 ms whole |
| server predicted, short / 8K | 5.816 / 5.999 ms/token | 5.222 / 5.308 ms/token |
| client, short / 8K | 5.863 / 6.046 ms/token | 5.570 / 5.674 ms/token |

At 8K the port's verify alone is 2.361 ms per round slower and its draft is
0.183 ms slower; at 45.5 rounds and 128 tokens that is about 0.90 ms/token of
engine cost, far more than the port's roughly 0.32 ms/token lower client
delivery overhead. The draft-yield difference at pinned width 4 is small
(reported tokens per round 2.91 for Python against 2.64 for the port; the
Python arm accepted 84 of 132 drafts, the port 79.5 of 134), and the engine
time, not token yield, is the dominant like-for-like gap. Python's adaptive
default made the earlier comparison look smaller: its verify was about 14.07
ms engine wall / 13.71 ms GPU, while pinned width 4 is 12.55 / 12.30 ms.
The port's short win against the default was therefore the default's
adaptive-width overhead, not a port engine win.

The stage-level verdict is now stricter: the port is not better at the core
width-4 draft or verify engine. Python 3.1 pinned width 4 beats it at both
stages and both prompt lengths, despite more launches per verify. The port's
fixed-width-4 process is not a better process than Python pinned width 4; it
only looked better on short because Python production's default uses a slower
adaptive-width process. The remaining work is width-4 engine throughput:
attention/hyper/GDN/projection kernel work and the draft stage. The port's
fused MoE is competitive with production's coalesced MoE; the stock-MoE
class-timing split and production's pinned-width profile point at the
stream-read/hyper kernels (production's `hc_verify_down_split`, `hc_verify_up`
and `hc_verify_norm` are about 2.51 ms and 242 launches; the port's
`ple_hyper` class is about 3.19 ms with ~405 stream-read launches), attention
(production's QSA rows kernels are about 0.625 ms plus the selector; the
port's dense/gather attention is 2.5-3.1 ms) and the draft stage. A served
fused-MoE class timing is still needed: the current `FREE=1` class harness
forces stock experts, so its MoE class is not the served path. The next round
should measure the served width-4 verify by class and port the largest gap;
launch-count reduction is retired as the explanation.

### Served class split and the one-row hyper lane (2026-12-28)

The class-timing harness now has `MTPLX_CLASS_TIMING_SERVED=1`: it keeps
`FusedExperts` on, captures the boundary arrays the fused lane still hands
out, and times GDN, attention and head plus the whole. MoE, routed MoE and
the hyper-write class need the stock block's inner arrays and are skipped; the
whole minus the three measured classes is the served fused MoE/PleHyper
remainder. The first sequential run was unusable as a split: it followed the
stock run, the machine load reached 7-10, and the served whole read 19.782 ms
with a 13.0 ms build, above the preceding stock whole's 18.047 ms. That is an
order/load effect, not a fused-launch result.

An order-controlled run after the one-row lane fix (below) read:

| 8K item | served (two runs) | stock (two runs) |
| --- | ---: | ---: |
| whole | 14.414-14.445 | 18.542-18.820 |
| GDN | 2.596-2.634 | 2.646-2.664 |
| attention | 2.461-2.498 | 2.496-2.516 |
| head | 1.178-1.185 | 1.146-1.158 |
| `ple_hyper` | — | 2.447-2.476 |
| MoE | — | 8.914-8.920 |
| remaining (served fused MoE + PleHyper) | 8.137-8.172 | — |
| whole steps | 445 | 1527 |

The served whole is now close to the 14.17 ms `verify_arms` all-lanes total
measured separately. The fused MoE/PleHyper remainder is about 8.16 ms, while
the stock MoE plus PleHyper is 11.36-11.39 ms; that is the fused lane's gain.
Production's pinned-width profile has MoE 5.79 ms and hyper 2.51 ms, so the
port's fused MoE/hyper group is now competitive rather than the main deficit.
The measured attention+GDN classes are about 5.06-5.13 ms against
production's `affine_qmv_wide` 3.456 + `qsa_rows` 0.625 +
`gdn_deferred_verify` 0.744 = 4.825 ms, with the head about 1.18 against
`qwen4_qproduct` 0.92. The remaining width-4 gap is therefore the
attention/GDN/projection group and the head/draft stages, not the hyper
read.

**The production `hc_verify_*` kernels are not a port win.** I ported
production's generated `hc_verify_norm`, `hc_verify_down_split` (parts 5) and
`hc_verify_up` kernels for the pack's 4-row geometry, including the split
GemvWide template and the pending-write variant. They are bit-exact against
the stock chain (`three_launches_equal_the_chain`), but in a same-window A/B
the production kernels read 2.599/2.616 ms in `ple_hyper` against the stock
fused read's 2.404/2.406; the port's stock fused read already beats them. The
port was reverted; production's split-H path is not the missing width-4
weight.

**The one-row lane was serving free rows.** The old `StreamRead` lane's
predicate used `takes_one_row_lanes`, which includes `FreeRows`, so the free
4-row sampled verify took the one-row-bit path at 2.82-2.88 ms `ple_hyper`
against the stock fused wide read's 2.40-2.55. Restricting `StreamRead::takes`
to `one_row_calls` (one row or `RowStable`) moved free rows to the stock
fused read, which is the production wide product's bits; the row-stable
greedy and prompt-wide paths are unchanged. The served launch count fell from
526 to 445 steps per verify, and the class split above is after this fix. The
six-mode parity (10 of 10 in every mode, acceptances unchanged), six law
tests, replay bit test and 8K ledger parity all pass. A fresh pinned-width-4
8-seed served sweep with this binary is still needed; the previous pinned
sweep measured 5-7% behind and predates the lane fix.

### Production 3.1's 8K lane profile and the ordered top-k (2026-12-28)

The production profile behind the comparison above was the **short** prompt's
`block_draft_verify` program, not the 8K one. A fresh one-round pinned-width-4
run with `MTPLX_NATIVE_ENGINE_PROFILE=1` produced both programs:

| production 3.1 pinned width 4 | launches | GPU ms | QSA program |
| --- | ---: | ---: | --- |
| short (128 tokens) | 731 | 12.152 | dense shortcut: `qsa_dense_verify` p1/p2 |
| 8K (8,192 history) | 811 | 13.924 | rows-gather: `qsa_rows_scores`/`values`, pooled scores, block top-k, tokens |

The server defaults `MTPLX_QSA_GATHER` on (the family default in
`mtplx/server/openai.py`) and, on this GPU, stamps
`MTPLX_QSA_GATHER_MIN_CONTEXT=4096`, so production's 8K pinned path is the
rows-gather lane even though the library's fallback floor is 16,384. The
earlier "MoE/hyper is competitive" reading compared against the short profile:
in the real 8K program production's MoE is 5.137 ms and hyper 2.471 ms (7.608
ms together) while the port's served remainder is 8.14 ms. Production's
8K QSA kernels are 0.436 ms values, 0.161 scores, 0.133 block sort, 0.086
pooled scores, 0.070 qk norm/rope, 0.065 pooled row, 0.062 prepare, 0.038
softmax, 0.035 block top-k, 0.030 epilogue, 0.026 tokens and 0.021 block keys.
The port's `GDN` and `attention` classes include their projections, while
production's 80 `affine_qmv_wide` launches are counted separately, so the
class totals are only comparable after the projection share is split out.

**The port's rows-gather lane still loses.** `verify_arms` at 8K, four rows,
order-controlled, with the selector and lane fix:

| arm | whole min/median | host-only min/median |
| --- | ---: | ---: |
| `MTPLX_RS_QSA_ROWS_ATTEND=0` | 13.906 / 14.286 | 5.593 / 5.689 |
| `MTPLX_RS_QSA_ROWS_ATTEND=1` | 14.348 / 14.770 | 5.769 / 5.947 |

The gather lane costs 0.4-0.7 ms per verify and remains off. The selector is
not the cause. On the served shape (4 rows, 2,052 blocks, top 512), batched
over ten QSA layers, the port's selection reads:

| selection | ten-layer ms |
| --- | ---: |
| MLX `argpartition` (production's dense selector at 8K) | 0.588 |
| radix top-k + `mask_chunked` (port dense) | 0.214 |
| `ordered_topk` + `tokens` (port gather) | 0.274 |

Per single layer with its own evaluation the same launches read 0.260
(argpartition), 0.178 (radix), 0.260 (ordered), 0.186 (radix+mask) and 0.260
(ordered+tokens) ms; those figures are dominated by per-call synchronization.
Batched ten-layer selection therefore adds only 0.060 ms to the gather lane,
and the port's dense selector is 2.7x faster than production's argpartition
at this shape. The gap is the attention math and its launch/build fusion:
batched over ten layers, the port's `qsa_rows` scores+softmax+values read
1.567 ms against the port's dense masked SDPA's 1.449 ms. Production's own
`qsa_rows_attend.attention` measured in isolation reads 2.052 ms eager and
1.142 ms for a ten-layer `mx.compile`, while its profile's GPU-only kernel
sum for the same ten layers is 0.635 ms (scores 0.161, values 0.436, softmax
0.038). Production's advantage in the gather lane is therefore the compiled
whole-graph path, not a faster standalone source: the port's kernels are
already faster than production's eager launch and behind its compiled
ten-layer chain by about 0.4 ms.

**`ordered_topk` replaces the padded `last_k` selector.** Production's
`qsa_block_topk.last_k` returns blobs of the selector's token lists in the
order MLX `argpartition` returns its last `topk` columns (ascending score),
and its gather path uses that selector. The radix top-k returns the correct
set in ascending block order, so `qsa_select::ordered_topk` gathers the
selected scores, runs a stable `argsort` on the 512 winners, and takes the
indices in that order. `ordered_topk_matches_argpartition` covers 513, 2,050,
4,097, 4,096 with duplicate scores and 8,192 blocks; it matches the library
order exactly, including ties. The old padded block-sort (`last_k`) kernels
were removed; the token path now uses `ordered_topk` for every
`k_eff == block_topk` and falls back to argpartition when the geometry is not
served. The selector is still behind `MTPLX_RS_QSA_ROWS_ATTEND`, because the
lane as a whole remains slower than dense.

The selection and attention microbenchmarks are kept as ignored GPU tests:
`qsa_select::tests::selection_launches_bench` and
`qsa_rows::tests::rows_launches_bench`.

**Pinned-width-4 sweep after the lane fix (2026-12-28).** Eight seeds per arm,
the port arm run without the rows-gather switch:

| stage | port median | Python 3.1 median | paired port-Python | port faster |
| --- | ---: | ---: | ---: | ---: |
| short | 5.772 ms/tok | 5.640 ms/tok | +0.216 ms/tok (+3.60%) | 3 of 8 |
| 8K | 5.902 ms/tok | 5.465 ms/tok | +0.641 ms/tok (+12.43%) | 1 of 8 |

The server's own stage timings put the remaining gap in verify, not draft:

| 8K stage | port | Python 3.1 |
| --- | ---: | ---: |
| verify per call | 14.928 ms | 13.172 ms |
| verify calls | 46.0 | 44.5 |
| draft per round | 1.256 ms | 1.266 ms |
| tokens per round | 2.72 | 2.875 |
| acceptance | 0.588 | 0.622 |

At short the verify calls are equal at 50; the port's verify is 13.614 ms per
call against Python's 12.348, while draft per round is 1.161 ms against 1.212
and acceptance is equal at 0.520. The draft stage is therefore at parity or
slightly better; the verify engine and the 8K sampled-draft acceptance are the
remaining differences. The acceptance gap is small-sample (8 x 136 drafts per
arm) and needs a longer run before it is called a draft-quality regression.

**The gather lane in the served path and the prefill parity test.** A
two-round port-only served A/B (dense against gather, both with launch
replay) read short 5.668 against 5.811 ms/tok and long 5.582 against 5.346
ms/tok. The short arms run identical code (the lane is below its context
floor), so the -2.5% is run-order noise. The long +4.4% was not an engine
win: per verify the gather arm read 15.81 ms against the dense arm's
15.19 ms, and it finished in fewer rounds (40 against 43 verify calls over
the two runs) with different sampled trajectories. A parity run with
`MTPLX_RS_QSA_ROWS_ATTEND=1` then diverged from the stock reference at token
7 of 32. The log explains why: the lane engaged on the 31-row prefill chunk
("QSA rows-gather attention: 31 rows, 2052 tokens per row"), not on a verify.
The reference is the stock mask path, which the port's dense lane matches
bit-for-bit. The gather lane therefore stays off. Any future enablement needs
a verify-only gate as well as a measured win over dense; a general
`start + rows >= MIN_CONTEXT` test lets it change prefill outputs.

### Fused QK norm, joined indexer projection, and launch replay (2026-12-28)

The port's 8K verify still uses the stock dense QSA mask path, which is the
only path that matches the stock oracle. Production's default 8K lane is the
rows-gather one, so the remaining verify gap is engine throughput inside the
stock path. Two production fusions that keep the stock bits now serve the
port.

**Fused QK RMSNorm and partial RoPE.** Production's
`qsa_dense_verify_fused.fused_qk_norm_mrope` is ported as
`mtplx_qwen4::qk_norm`: one launch for the text verify's q/k RMSNorm, partial
RoPE and head-major layout. It serves bfloat16 text forwards of 1-16 rows
with head dimensions 128 or 256 and the pack's rotary width; prefill, vision,
the replay lane and other geometries keep the stock `rms_norm` +
`apply_partial_rope` path. `fused_matches_the_stock_chain` compares exact bits
at rows 1, 2, 4, 8 and 16 at positions 0, 4096, 8192 and 32768.

An order-controlled `verify_arms` A/B at 8K, four rows, with the qk-norm
switch off and on:

| arm | whole min/median | host-only min/median |
| --- | ---: | ---: |
| `MTPLX_RS_QK_NORM=0` | 14.535 / 14.757 | 6.608 / 7.692 |
| `MTPLX_RS_QK_NORM=1` | 14.173 / 14.541 | 5.585 / 6.603 |

The second off/on pair ran later under a higher load and still read 14.757
against 14.541 ms; the host-only reduction is about 1.0 ms. The class-timing
window was load-biased across its whole and GDN entries, but its attention
class moved from 2.583-2.732 to 2.541-2.671 ms. The switch remains on by
default (`MTPLX_RS_QK_NORM=0` opts out).

**The indexer's projection joins the attention qkv.** Under the glue, the
port now tries a four-part join of q, k, v and the indexer's 640-row
`index_qk_proj`; the join is used only when the quantization layouts match
and otherwise keeps the previous three-part attention join with the indexer
separate. `joined_projections_equal_their_parts` now covers the four-part
attention case. The qk-norm-on `verify_arms` A/B read 15.820/16.419 ms off
against 14.372/14.565 ms on in the load-6.4 pair, and 13.854/14.235 off
against 13.947/14.074 on in the quieter pair: the gain is small and at worst
neutral, and it removes one projection launch per QSA layer. The switch is
`MTPLX_RS_INDEX_JOIN` (on by default).

**The port's launch replay is still slower.** With `MTPLX_RS_LAUNCH_REPLAY`
off and on, four served rounds per arm gave:

| stage | replay off | replay on |
| --- | ---: | ---: |
| short verify per call | 13.758 ms | 14.022 ms |
| 8K verify per call | 14.926 ms | 15.940 ms |
| short decode | 5.896 ms/tok | 6.006 ms/tok |
| 8K decode | 5.944 ms/tok | 6.245 ms/tok |

The arms' outputs matched; the per-layer replay still adds about 1 ms of
verify time at 8K. Production's native replay is a whole-program replay of
the verify site, while the port's site is per layer. The replay lane stays off
until that difference is addressed.

The six-mode parity (short and long), six law tests, replay bits and 8K
ledger parity pass with the two fusions on. Five QSA rot8/selector unit tests
(`a_restored_cache_rebuilds_its_rot8_mirror`, `rot8_masks_take_the_mirrors_scores`,
`rot8_row_stable_rows_equal_stepped_decodes`,
`row_stable_rows_equal_the_masks_of_stepped_decodes` and
`rows_that_select_at_once_get_their_own_selections`) fail with MLX Metal
compile errors in `mask.metal`/`mask_chunked.metal`/`radix_topk.metal`
when a small or zero score input is classified as a constant buffer. The
pre-change commit `b7d2693f` fails the same
`a_restored_cache_rebuilds_its_rot8_mirror` test, so the failures predate
this change and are outside the served gates.

**Dense-context indexer shortcut.** Production's dense QSA shortcut skips
indexer Q norm, RoPE and scoring when every complete block fits inside the
budget, while still writing raw keys and pooling the blocks for later growth.
The port now does the same in the served path: `Attention::enter` detects
`(start + rows) / ratio <= block_topk` for text, non-replay, one-sequence
forwards and carries only the raw indexer keys; `attend_cache` writes them,
extends the pooled blocks and returns `Selection::Dense` without preparing
the queries. Vision rows, the replay lane, sparse contexts and non-unit
batches keep the prepared path. The change compiles and is committed
(`f0f7cb36`); the dense-only
`dense_raw_selection_matches_the_prepared_path` test passes with identical
raw-key and pooled caches and the same dense selection. Its full-model gate
run then passed too: long parity identical, six-mode parity 10 of 10 in every
mode, six lane laws, and replay bits.

### Post-fusion pinned-width-4 sweep and the gap table (2026-12-28)

After the fused QK norm, the joined indexer projection and the dense-context
indexer shortcut, an eight-seed pinned-width-4 sweep ran at a median pre-run
load of about 6.0-6.3 (range 4.1-9.1). It still leaves the port behind on the
engine rows:

| item | short port | short Python | 8K port | 8K Python |
| --- | ---: | ---: | ---: | ---: |
| client decode | 6.533 ms/tok | 6.337 ms/tok | 6.602 ms/tok | 6.185 ms/tok |
| server predicted | 6.481 | 5.978 | 6.550 | 5.741 |
| client overhead | +0.052 | +0.358 | +0.052 | +0.444 |
| verify per call | 15.009 ms | 13.685 ms | 16.741 ms | 14.634 ms |
| draft per round | 1.407 ms | 1.416 ms | 1.549 ms | 1.441 ms |
| prefill | 77.9 ms | 80.8 ms | 1587.6 ms | 1508.2 ms |
| TTFT | 78.4 ms | 119.9 ms | 1591.8 ms | 1554.0 ms |
| tokens per round | 2.460 | 2.560 | 2.720 | 2.875 |
| acceptance | 0.521 | 0.520 | 0.588 | 0.622 |

The paired client differences are +0.389 ms/token (+5.61%) at short and
+0.801 ms/token (+13.52%) at 8K; the port is faster in 4 of 8 short rounds
and 1 of 8 long rounds. Every absolute figure is higher than the earlier
pre-fusion sweep (port 5.772/5.902, Python 5.640/5.465), so the thermal/load
states differ; the relative gaps did not close. The port loses client and
server decode, verify, 8K draft and 8K prefill/TTFT in this sweep; it wins
client overhead and short TTFT.

The launch-count row in the older table is stale: 1,608 launches is the
stock-MoE exactness path (`MTPLX_CLASS_TIMING_FREE=1` forces the fused
experts off). The served verify armed with the fused experts counted 445
steps per verify after the one-row lane fix, before the indexer join, which
is already below Python's 765.98. The served count has not been re-run
after the join and dense shortcut.

The port therefore does not win all the rows of the older gap table. The
goal remains active.

### Build versus replay: the post-fusion diagnosis (2026-12-28)

The served class timing after the fusions, at a 128-token and an 8K context,
four rows, eight rounds:

| item | 128 tokens | 8K |
| --- | ---: | ---: |
| whole | 14.292 ms | 16.055 ms |
| whole build | 6.242 ms | 6.840 ms |
| GDN | 2.995 ms | 2.830 ms |
| attention | 1.565 ms | 2.422 ms |
| head | 1.229 ms | 1.281 ms |
| remaining (fused MoE/PLE/hyper, minus measured classes) | 8.503 ms | 9.521 ms |
| whole graph steps | 435 | 435 |

The graph steps are down from 445: the four-part attention join removed ten
projections. The run's whole is higher than the earlier 14.4 ms window; the
machine was hotter (load about 5) and the build column is 6.2-6.8 ms. The
production native engine's own verify stats put its CPU + encode near 1.1 ms;
the port's host graph construction is the structural difference, not the
number of launches.

**Launch-ahead interval.** A served A/B with `MTPLX_QWEN4_LAUNCH_AHEAD` at 0,
1, 6 and 12, two rounds per arm:

| interval | short decode | 8K decode | short verify/call | 8K verify/call |
| --- | ---: | ---: | ---: | ---: |
| 0 | 10.153 ms/tok | 9.421 ms/tok | 23.207 ms | 25.768 ms |
| 1 (default) | 6.356 ms/tok | 6.024 ms/tok | 15.086 ms | 16.324 ms |
| 6 | 6.450 ms/tok | 6.203 ms/tok | 15.165 ms | 16.576 ms |
| 12 | 6.479 ms/tok | 6.335 ms/tok | 15.180 ms | 16.951 ms |

The default interval of one layer is the best of the four; launch-ahead 0 is
far worse and 6/12 are worse than 1 on this binary.

**Replay is working but per-layer replay loses.** With
`MTPLX_RS_LAUNCH_REPLAY=1` the `sampled_stats` block-drafter diagnostic
reported 60 kinds proven, 150 recorded once, 0 refused and 3,240 program runs
after one 128-token run. The full, GDN-only, attention-only and
all-except-pool sites (the new `MTPLX_RS_REPLAY_SKIP` bits 0/1/2) were then
measured against no replay, two served rounds per arm:

| arm | short verify/call | 8K verify/call |
| --- | ---: | ---: |
| no replay | 14.805 ms | 16.267 ms |
| replay all | 16.611 ms | 16.526 ms |
| replay GDN only | 16.215 ms | 16.465 ms |
| replay attention only | 14.843 ms | 16.521 ms |
| replay all except pool | 16.643 ms | 16.432 ms |

No subset wins. The per-layer site applies cost more than the build they
save. Production's native engine instead replays the whole verify as one
program (765.78 launches, 7.15 command buffers, GPU 12.24 ms, CPU+encode
1.13 ms in the earlier profile), while the port's replay is 30 recurrent
whole sites plus 10 attention enter/leave pairs. A whole-verify site needs
the QSA selection and dense mask launches to be static; the port's cache
grows every round, so their grids and mask widths change. The production
fixed-M4 bank's fixed capacity is what makes its whole program static. The
next structural target is therefore a fixed-capacity KV/QSA bank with one
whole-verify replay site, not more per-layer sites.

**The production qproduct head is not stock-bit-exact.**
`qproduct_differs_from_the_stock_four_row_vocab_head` compares the port's
qproduct kernel with MLX's own four-row product on the 248,320 x 2,048
bfloat16 8-bit group-64 vocab head and they differ. Production's qproduct
head is a class-C lane relative to the stock oracle; the port's stock-parity
verify keeps the stock head. The same applies to production's rows-gather QSA
lane, which is why it stays behind `MTPLX_RS_QSA_ROWS_ATTEND`.

### Dense QSA verify, width evidence and the quality oracle (2026-12-28)

Production's single-pass dense QSA verify kernel
(`qsa_dense_verify_fused._dense_sdpa_single_pass_kernel`) is now ported as
`mtplx_qwen4::qsa_dense` for the pack's bfloat16 16-head/2-KV-head/256-dim
geometry, 1-16 rows and at most 256 live keys. It replaces the stock
causal-mask SDPA plus sigmoid gate plus transpose for non-RowStable,
non-INT8 `Selection::Dense` forwards. `Entered.gate` now carries the raw
gate projection; `attend_cache` takes its sigmoid on the stock path and
passes the raw gate to the fused kernel. The lane is behind
`MTPLX_RS_QSA_DENSE_VERIFY`, off by default.

It is a class-C lane against the port's stock SDPA:
`fused_dense_is_class_c_against_the_stock_chain` measures 7 differing values
of 4,096 at rows 4 (max abs 2.44e-4) and 5 at rows 1 (1.22e-4). The stock
path therefore keeps the stock kernel. A short `verify_arms` A/B at 128
tokens with the lane on and off read 13.845/14.454 ms off against
13.927/14.538 ms on in the first pair and 13.871/14.556 off against
13.113/13.440 on in the second; the paired median is about -0.5 ms but the
host-only column did not improve, so the lane's speed is not established
and the stock-parity default does not take it.

**Production's default width is 4, not an adaptive 8.** A three-arm served
comparison of port fixed 4, port adaptive 8-to-4 and Python production
default was load-contaminated (two rounds; port-fixed whole 4.911 min /
19.683 max at short, production 5.486/21.087), but the production verify
width counters are reliable: short `{'4': 49}` and 8K `{'4': 43, '8': 1}`.
The production default's draft width is therefore 4 in essentially every
round, and the port's fixed width 4 is the correct like-for-like default.
The port's `--block-width 8 --adaptive-block-width` is a different
configuration, not a production match; at short its two rounds read
6.701-7.214 ms/token against the port fixed arm's quiet 4.911 ms/token, so
adaptive 8 did not win there. The earlier tokens/round difference (2.700
port against 3.355 production at 8K, both mostly width 4) is an acceptance
and target-quality difference (0.644 against 0.697), not a width effect.

**The quality oracle is now the gating question.** Production 3.1's served
default uses three class-C lanes that the port's stock-oracle gates exclude:
the qproduct head, rows-gather QSA and the dense verify kernel. The port has
ported all three, and each is better than the stock kernel on some rows or
at some contexts, but each changes last bits relative to the stock oracle.
Under strict stock-bit parity the port cannot take them; matching production
3.1's served speed while comparing against the stock oracle therefore looks
unattainable. To beat production while preserving identical quality to
**production 3.1**, the quality oracle has to be a production-3.1 served
reference with the same lanes, not the stock oracle. The next round should
build that production-matching reference/mode, enable the production lanes
together and measure both speed and production-output identity.

### Free-row qproduct head and the production-lane references (2026-12-28)

Production 3.1's installed lane on the free-row target head is now behind
`MTPLX_RS_FREE_QPRODUCT`, off by default. The target verify, the block
drafter's draft scoring and the MTP pick/draw calls all go through one
`head_forward` helper, because production's qproduct install wraps the LM
head itself: every call uses the same lane. The helper takes the wide Q8 head
at 1-12 rows and `k <= 3072`, production's speed fence on this M5; the
row-stable greedy lane is untouched. The head tests now record that qproduct
matches the stock one-row head and differs from the stock four-row head for
the 248,320 x 2,048 bfloat16 group-64 head.

**Production references.** The production server's effective environment was
extracted from its own `parse_args`, `_served_family_env_stamp`,
`_server_runtime_env_overrides` and turbo profile, then two references were
generated with the Python 3.1 worktree and the runtime venv, block width 4:

* *isolated lanes* (`py-short-lanes.json`, `py-long-lanes.json`): `stock.env`
  plus `MTPLX_QWEN4_QPRODUCT=1`, `MTPLX_ROW_STABLE_QPRODUCT=1`,
  `MTPLX_QSA_GATHER=1` (min context 2048, max rows 32) and
  `MTPLX_QSA_DENSE_VERIFY_FUSED=1`, with row-stable greedy verification off
  (`MTPLX_ROW_STABLE_GREEDY_VERIFY=0`) so the 4-row verify takes the free-row
  lanes.
* *production turbo* (`py-short-prod.json`, `py-long-prod.json`): the
  production-31 env plus the turbo profile and native engine, again with
  row-stable greedy verification off.

The turbo reference also turns on compiled/native prefill and verify lanes
the port has not ported, so it confounds the three lanes; the isolated
reference is the one to gate them against.

**Results.** The port's dense verify kernel is bit-identical to production's
`qsa_dense_verify_fused` on the rows-4, 256-key test inputs: 0 of 16,384
float32 values differ. With the production lanes the port matches the
isolated production reference at 8K (`ledger-8192`, 32 of 32 tokens), where
qproduct and rows-gather are the active lanes; the port's stock arm matches
the stock 8K reference instead. At short contexts the isolated reference
itself differs from stock on 6 of 10 cases (free-row verification changes the
multi-row numerics), and the port's production-lane arm matches it on 6 of
10. The lanes-only arm (no other port fusions) gives the same 6 of 10, and
routing qproduct to the draft head changed the short trajectories but did not
close the four cases. The four mismatches are not explained by the dense
kernel, which is bit-identical, nor by the gather/qproduct target lanes,
which match at 8K. Draft proposals differ between the two engines and a
free-row verify is batch-dependent, so a same-input verify-logits comparison
is needed to separate target numerics from draft composition. The three lanes
stay behind their switches and the stock quality gates remain the default.

**Served sweep.** Four sampled rounds of 128 tokens after a 61-token and an
8,240-token prompt, the same driver as the stock sweeps, after the free-row
head routing:

| arm | short ms/tok | short verify/call | short calls | long ms/tok | long verify/call | long calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| port stock | 6.133 | 13.736 | 50.0 | 5.854 | 14.867 | 45.5 |
| port production lanes | 6.213 | 14.044 | 50.5 | 5.802 | 15.628 | 44.5 |
| Python 3.1 production | **5.837** | **12.320** | 49.5 | **5.676** | **13.919** | 44.5 |

The production-lane arm was 1.3% slower than the port stock arm at short and
0.9% faster at long; it did not beat Python 3.1 at either prompt. The lanes
therefore do not close the verify gap. Production's 8K verify widths were
`{4: 43, 8: 1}` against the port's fixed width 4. The port still wins short
prefill (70.5 ms against 78.0), both TTFT columns (71.0 against 115.7 ms;
1,414.5 against 1,439.8 ms), client overhead and, at 8K, draft/call (1.314
against 1.374 ms); it is slightly behind 8K prefill (1,410.1 against 1,396.4
ms) and remains behind verify and decode. The host's 6.2-6.8 ms graph build is
still the structural difference, so the next step remains a fixed-capacity
KV/QSA bank with a whole-verify replay site; the production-lane switches
stay opt-in.

### Fixed-capacity verify and whole-verify replay: the negative result (2026-12-28)

The fixed-capacity dense lane and a whole-verify replay were built and
measured. The fixed lane reserves every attention KV buffer to
`FIXED_DENSE_KEYS` (256) rows, writes rows with a position-array scatter, and
skips the QSA indexer cache for a request whose whole context fits the dense
window. The qk norm and the dense QSA verify kernel take their position and
live key count as array inputs. `fixed_kv_scatter_matches_the_positional_slice_update`,
`fixed_dense_attention_matches_the_stock_dense_path` and the dense kernel's
dynamic length check pass bit for bit. `MTPLX_RS_WHOLE_VERIFY` records the
whole verify (`model/whole.rs`) with token ids, positions, live key counts
and the gathered n-gram rows as inputs, and the cache and GDN/PLE capture
arrays as outputs. The engine admits it only for sampled block requests whose
current context plus its remaining token budget and four rows fits the
256-key window. The `whole_verify` example compares it with the normal dense
verify and reports the replay state.

**What the replay measures.** On the real pack, history 60, four rows, after
the first-use compile:

| path | host build | total |
| --- | ---: | ---: |
| normal dense verify | 6.8-8.3 ms | 13.1-13.8 ms |
| fixed dense verify, no replay | 5.9-6.5 ms | 12.9-13.1 ms |
| fixed dense verify, whole replay after proof | 1.6-1.7 ms | 14.7-14.8 ms |

The replay report was `proven: 1, recorded: 0, refused: [], runs: 6`, and
every round's logits equalled the normal path bit for bit. The host build fell
from about 7 ms to 1.6 ms, but the total rose by about 1.5 ms. The normal
path's host build is largely hidden behind its GPU work; the replayed
program's 1.6 ms of host apply comes before the same roughly 13.2 ms of GPU
work. Removing an overlapped host build therefore cannot help, and the replay
adds its own apply time. The fixed path without replay saves only about
0.2-0.3 ms, in part by skipping the indexer cache writes.

The per-layer attention replay also refused the non-kernel free-row hyper
read, which the free-row verify leaves on the MLX chain rather than in a
kernel. It now records that read with the inject weights doubled, the spelling
the write's own doubling gives bit for bit. The replay-bits gate proves 870
kinds with no refusals.

**Served control.** Four rounds of the same production-lane environment, the
only difference the whole switch: at short the lanes arm's median was 7.057
ms/token and the whole arm's 7.303 (-3.4%); at 8K the admission is inactive
and the medians were 7.089 and 7.107, with identical outputs. The load ranged
from 7 to 15 during that window, so the magnitudes are noisy, but the signed
difference agrees with the isolated example. The whole mode stays opt-in and
is not a speed win.

**The next limit is GPU work and width policy.** The production Python
`_metrics` exposes the block-width controller: in this session its short runs
used `{4: 38, 8: 8}` in one quiet window and `{8: 38, 4: 4}` under a thermal
clamp (`gpu_temp_avg_c` 83.6, `gpu_cltm_clamped_pct` 81.1). The port's fixed
width 4 is a different policy, not the same target, and the production default
can raise the token yield with width 8 when its measured clean cost pays. The
production native profile for a cool width-4 short verify is 12.152 ms of GPU
in 731 launches; the 8K profile is 13.924 ms in 811 launches. Its largest
short kernels are `affine_qmv_wide` 2.902 ms (80 launches),
`moe_grouped_glu_fast_m4` 2.638 ms (40), `hc_verify_down_split` 1.007 ms (80),
`qproduct` 0.920 ms (1), `hc_verify_up` 0.891 ms (81), the fused MoE downs
1.176 ms (33) and `gdn_deferred_verify` 0.563 ms (30). The port has the
matching grouped MoE, HC, GDN and qproduct lanes, but its verify/call was
13.74 (stock) and 14.04 (production lanes) against Python's 12.32 at short,
and 14.87 and 15.63 against 13.92 at 8K, in the four-round sweep. The next
work is a per-kernel GPU comparison against these profiles plus a cost-based
block-width controller; the host-build/whole-replay direction is closed by
this measurement.

### Cost-based verify width and the fixed dense path alone (2026-12-28)

Production 3.1's block drafter picks a verify width from a shared cost table
and conditioned acceptance rates. The port now carries that controller:
`rust/crates/mtplx-engine/src/depth.rs` has the context-bucketed clean and
after-reject cost EMAs, the rollback penalty, the shared sliding-window
acceptance rates with per-request decay, hysteresis, and targeted probes. A
sampled block lane with a width-8 ceiling gets candidates (4, 8), as
production's block-size-8 default does. It is `MTPLX_RS_DEPTH_CONTROLLER`, off
by default; a lane without it stays at its fixed width. Seven unit tests cover
the candidate widths, the 4K/16K/64K buckets, the short-budget choice, cost-
steered choices, shared acceptance/cost recording, expected tokens, and the
cost-table interpolation. `SpecStats` also now reports `verify_width_counts`,
the actual widths verified, including context-copy rounds.

**The served A/B.** Two rounds of fixed width 4, fixed width 8, the controller
at a width-8 ceiling, and Python 3.1, all with the production lanes
(`MTPLX_RS_FREE_QPRODUCT`, `MTPLX_RS_QSA_ROWS_ATTEND`,
`MTPLX_RS_QSA_DENSE_VERIFY`) and sampled block decoding. The driver sends an
untimed sampled warm-up request per prompt, so the shared tables are trained
before the measured rounds. The load gate read 4.4-5.8 throughout, but the
second round's Python verify/call was about 22 ms and its decode read
9.05/9.51 ms/token, so that round is thermally or order confounded and is not
used for a speed comparison. In the first round:

| arm | short ms/token | long ms/token | short verify/call |
| --- | ---: | ---: | ---: |
| port fixed 4 | 6.601 | 6.148 | 14.81 ms |
| port fixed 8 | 8.333 | 6.516 | 25.39 ms |
| port depth 8 | 6.733 | 6.165 | 14.97 ms |
| python-production-31 | 6.469 | 6.746 | 14.75 ms |

The controller's measured widths explain it. In every measured short round
the depth arm verified width 4, as fixed 4 did (`{2: 1, 4: 51}`, then
`{4: 48}`); its long round-0 arm did the same (`{4: 43}`). The width-8 entries
in fixed 4's long round 1 (`{4: 32, 8: 5}`) are its context-copy rounds: the
depth arm has the identical counts, and its own early rounds were not the
source. Production's Python reports `{4: 38, 8: 8}` at both prompts, with
`context_copy_verify_rows.width_8_promotions` zero and its copy inactive in
the long round-0. Those eight width-8 rounds are its adaptive controller,
which gives Python 46 verify calls against the port's 52 for the same 128
tokens. The port's fixed width 8 costs 25.39 ms a verify against 14.81 for
width 4, and 3.12 tokens a round against 2.37; the expected-token gain does
not pay that cost, so the port controller correctly stays at width 4. The
remaining width gap is therefore **width-8 GPU work**, not the absence of a
policy: production can profit from width 8 in high-acceptance rounds where
the port cannot.

**The fixed dense path without replay.** `MTPLX_RS_FIXED_DENSE` now admits the
256-key fixed-capacity dense verify without the whole-verify site, so the
path that the previous round measured in isolation can be served alone. The
`whole_verify` example's fixed-plain arm is bit-exact against the normal
dense path, and its total was 12.9-13.1 ms against 13.1-13.8 ms for the normal
path at history 60 and four rows. The served A/B for this switch could not be
run in this window: the machine load stayed above 30 for the duration, so no
valid served comparison is claimed.

**Measurement note.** An `xctrace` Metal System Trace of the port's
`verify_arms` run at history 128, four rows, with the production lanes
recorded the command-buffer and encoder GPU intervals but no shader names or
per-kernel times; the CLI trace does not enable the shader timeline. The
remaining per-kernel comparison needs MLX GPU capture or production-style
kernel timers. A width-8 production profile and a port width-8 class split
are the next measurements.

### The width-8 profile and the fenced trunk qproduct lane (2026-12-28)

Production 3.1's width-8 profile was collected with
`MTPLX_BLOCK_DRAFT_WIDTH=8 MTPLX_NATIVE_ENGINE_PROFILE=1` on the same pack
(`prod31-profile-w8/`). Its GPU time is 17.493 ms over 731 launches at short
and 19.707 ms over 811 launches at 8K, against 12.152 and 13.924 ms at width
4. The width-8 kernel split shows where the difference is: the 80 trunk
projections leave MLX's `affine_qmv_wide` (80 launches, 2.902 ms at width 4)
for `qproduct` at width 8 (30 launches 2048 to 12352, 2.128 ms; 40 launches
4096 to 2048, 1.140 ms; 10 launches 2048 to 9856, 0.566 ms). The target head
goes from 0.920 to 1.169 ms. MoE's grouped GLU goes from `m4` 2.638 ms to
`m8` 4.599 ms, the HC verify down/up kernels from 1.007/0.891 to
1.373/1.077 ms, and GDN's deferred verify from 0.563 to 0.717 ms. The
production fence is rows 6-12 for the Q8 trunk shapes; width 4 must stay on
`affine_qmv_wide`.

The port's served class split at rows 4 and 8, with the production lanes and
`MTPLX_RS_FREE_QPRODUCT=0` (the class harness's head exactness currently
compares the stock head and refuses qproduct's class-C head), was:

| item | 128 rows 4 | 128 rows 8 | 8K rows 4 | 8K rows 8 |
| --- | ---: | ---: | ---: | ---: |
| whole | 15.005 | 20.572 | 16.046 | 20.838 |
| GDN | 3.204 | 4.319 | 2.911 | 3.957 |
| attention | 1.656 | 2.019 | 3.024 | 3.359 |
| head | 1.437 | 1.855 | 1.294 | 1.647 |
| remainder (fused MoE/PLE/hyper) | 8.708 | 12.379 | 8.817 | 11.875 |

The remainder, mostly the m4-to-m8 MoE and hyper work, carries about two
thirds of the width-8 growth; GDN is next. The production profile shows the
same MoE and HC growth, so the missing width-8 item was the trunk `qproduct`
lane. `QuantizedLinear::forward` now tries a `free_qproduct` path after the
row-stable kernels: it applies production's native 16-bit M5 shape fence
(rows 6-12 for Q8 trunk shapes, the wide/compact vocab branches, and the Q4
branches), flattens the rows, launches the existing `qproduct` kernel, and
restores the leading shape. It is under the same `MTPLX_RS_FREE_QPRODUCT`
switch as the head, off by default. `free_qproduct_fence_matches_production_windows`
covers the width windows, and
`qproduct_trunk_projections_equal_one_row_calls` proves the trunk shapes
(12,352, 9,856 and 2,048 outputs) at rows 6, 8 and 12 bit-identical to
one-row calls.

`sampled_stats` now separates the verify phase: the width-8 verify at short
fell from 26.24-29.36 ms before the lane to 19.45-22.94 ms after it, with the
width4 arms at 13.78-14.12 ms in the same window; the width-8/width-4 ratio
fell from about 1.7-1.8 to about 1.4-1.6. At 8K the width-8 verify was
26.74-27.52 ms before and 21.71-24.09 ms after. The before and after windows
differed in machine state (the width-4 arm moved by about 1.5 ms), so the
ratio and the served A/B are the firmer evidence.

**The served comparison is still not a win.** A three-round A/B after the
lane gave short fixed-4 5.982 ms/token and long fixed-4 5.538 against Python
6.736 and 6.163; fixed-8 was 7.607/5.905, the adaptive arm 7.674/6.29, and
the adaptive arm's short round verified width 8 for 36 of 45 rounds. A later
six-round run's clean first round read short fixed-4 5.905, long 5.494,
Python short 5.549, long 5.491, and the adaptive arm 5.975/5.473; the run
was stopped at 16 runs when the load climbed above 23, so no median is
claimed. Python's short row is still faster; the long rows are close. The
adaptive controller's width-8 choices are now feasible because the
projection lane exists, but its cost/acceptance model still needs
calibration before it can be the default. The fixed width-4 path remains the
best port configuration, and its remaining gap is width-4 verify/host work,
not the width-8 trunk projections.

`SpecStats` now also reports `row_read_seconds` (the time from a sampled
block verify's logits to its row distributions, which includes waiting for
the target's GPU work) and `commit_seconds` (the trunk cache and drafter
ring commit). `sampled_stats` prints both. The commit is only about
0.2-0.3 ms a round; the row-read field includes the target wait, so it is a
phase marker rather than a pure host cost.

### Production's HC verify read and the native executor (2026-12-28)

**The missing hyper-connection verify lane.** Production 3.1's width-4
profile (731 launches, 12.152 ms GPU) spends 2.183 ms in the production HC
read: 80 `mtplx_hc_verify_down_split` (1.007 ms), 81 `mtplx_hc_verify_up`
(0.891 ms) and 81 `mtplx_hc_verify_norm` (0.258 + 0.027 ms). The port's
width-4 stock profile with the production lanes and the qproduct head had
1,165 launches over 14.35 ms. It has no production-style HC verify read:
164 generic `gemv_wide` launches (2.457 ms) do the two HC projections, and
the RMS norm, its weight, the sigmoids and the gated products are separate
launches. The port's existing `stream_read` lane only served one-row bits
(one row or `RowStable`), so a free-row sampled verify took the stock chain.

`StreamRead` now has a free-row mode for 2 to 8 rows. It ports the library's
wide product (`gemv_wide.metal`) and its split down form (`gemv_split.metal`
from `hc_verify_read.py`), production's split down/gate kernel and its up/
stream-sum kernel. The norm launches and the proof machinery are shared with
the one-row lane. `StreamRead::takes_free` admits a free-row verify under
`MTPLX_QWEN4_HC_VERIFY_READ`; `read_free` emits the three launches and
`free_launches` is tried after the row-stable one-row lane in `read`,
`read_after` and `mix_only`. The first use of each geometry, inject flavor
and width proves the wide launches against the stock chain bit for bit; a
difference or a failed kernel leaves that width on the stock chain.

The sigmoids are class A against the port's own chain. The silu reads the
fused half of the sigmoid table and the mix gate the standalone half, but the
inject gate also reads the standalone half. Production's compiled chain uses
the fused lowering for inject; the two lowerings differ at one bf16 input
(-6.84375). An initial version using the fused table therefore differed from
the port's stock chain on rare real inputs while its random proof passed. The
standalone inject table makes the lane bit-identical to the port's class-A
chain, and `wide_free_reads_equal_the_chain` checks 2, 4 and 8 rows with both
the layer read and the final mixer. The `hc_verify_check` example forces the
lane on and off on two prefilled caches of the real pack; with the standalone
inject table every read's mixed, written and inject arrays and every round's
logits are identical.

The port's stock native profile had 1,165 launches; with the wide HC read it
has 640. In the paired whole-verify example at history 60 and four rows (the
first on/off pair, load 11-14, before the load spike) the normal MLX verify
median was 13.005 ms with the wide lane and 13.925 ms without it; the native
whole replay was 13.515 against 14.645 ms. That paired example's wide arm was
the fused-inject build; the clean served round below is the final class-A
build. In the clean first round of the served A/B the two port arms (wide
against `MTPLX_QWEN4_HC_VERIFY_READ=0`)
read 13.00 against 13.72 ms a verify and 5.878 against 6.162 ms/token at
short, 14.57 against 15.31 ms a verify and 5.376 against 5.629 ms/token at
8K, with the same output hashes. The Python arm of that run was measured
after the machine load rose and the run stopped with `NOT QUIET` after 10 of
36 requests, so no served median or Python comparison is claimed from it.
The stock gate's long parity, six-mode parity (10 of 10 each), six lane laws
and replay bits pass with the wide lane enabled in the port's production-lane
arms.

**The native executor bridge.** To compare the port's whole-program replay
with 3.1's executor, `mtplx-replay` now builds the production native engine's
executor sources beside its recorder and adds `engine_executor.mm`. That
translation unit maps the Rust `ReplaySpec` to `mtplx_engine::ProgramSpec`,
pins weights per program with model-scoped retirement, calls `Engine::seal`
and runs through `Engine::run` with the production defaults (hybrid dispatch,
minimal barriers, split 256), under `MTPLX_RS_NATIVE_REPLAY`, off by default.
Inputs are evaluated before the run because the production executor refuses
unscheduled arrays. The runtime knobs are `MTPLX_RS_REPLAY_DISPATCH`,
`MTPLX_RS_REPLAY_BARRIERS`, `MTPLX_RS_REPLAY_SPLIT`,
`MTPLX_RS_REPLAY_MIN_RUN`, `MTPLX_RS_REPLAY_ENCODE_EARLY`,
`MTPLX_RS_REPLAY_COPY_INLINE` and `MTPLX_RS_REPLAY_PROFILE`.

The native bridge sealed a recorded whole verify and ran it bit-identically.
On the whole-verify example its total was 13.6-13.8 ms, against 14.7-14.8 ms
for the existing MLX-primitive replay and 13.1-13.4 ms for the normal lanes,
so it remains off by default: its synchronous input evaluation and execution
do not beat MLX's own graph on this program. The best form for this recorded
program was concurrent/recorded with a split of 64-512; production's default
hybrid/minimal was about 1 ms slower here. The per-launch GPU profile is
available through `MTPLX_RS_REPLAY_PROFILE`.

### The exact fused PLE norm/gate and the served Python win (2026-12-28)

**Production's PLE fast decode.** Production 3.1's width-4 profile runs
`mtplx_ple_norm_gate_norm_hc4_h2048_tg512_bf16` and
`mtplx_ple_conv_silu_add_hc4_h2048_s4_k4_d3_bf16`, two launches that replace
the stock PLE norm, gate, norm and dilated short conv. Its gate dot accumulates
in float32, and its gate scales by a reciprocal of `sqrt(H)`; the stock bf16
PLE chain accumulates the dot in bf16 and divides by `sqrt(H)`. Production's
own test allows a `3.5e-2` bf16 output error, so the production lane is close
to, not equal to, the stock chain. The port's quality standard is the stock
chain's bits, so this lane ports production's first launch with the stock
arithmetic:

- the key/query dot accumulates in the element type in MLX's 512-lane tree:
  four consecutive products a logical lane in order, each simdgroup's float
  sum rounded back to bf16, and the sum of the logical simdgroups rounded
  once more;
- the gate divides by bf16 `sqrt(H)` instead of multiplying by its
  reciprocal, and the gate floor is the element type's `1e-6`;
- the norms, gate shaping and grouped norm follow production's source, with
  MLX's precise divide in the RMS reductions.

The short conv stays the stock `Ple::short_conv`. MLX's grouped conv is
width-dependent in its own right: a test of production's conv kernel matched
the stock chain at 1 and 4 rows but not at 8, while its norm/gate half was
exact throughout. Keeping the stock conv also keeps the cache tail and capture
window exactly as [`Ple::commit`] expects. `Ple::fast` replaces the gated
norm, gate and grouped norm for bf16, batch and rows 1 to 16, and
`hidden_size == 2048`; other shapes and dtypes stay stock. It returns the
`gated` residual and the `normed` conv input, the stock short conv runs on
`normed`, and the residual add order is unchanged. `Fused::PleFast` is the
lane, with the switch `MTPLX_PLE_FAST_DECODE` (on by default in the port;
production's own default is off).

`ple_fast::tests::fused_post_gather_gives_the_stock_chain_bits` compares the
gated, normed and composed outputs with the stock chain at `(batch, rows)`
`(1,1)`, `(1,4)`, `(1,8)`, `(1,16)` and `(2,4)`: the widths that route MLX's
row sum through its looped and simple kernels all match bit for bit.
`fused_post_gather_rows_are_one_row_bits` checks that every row at 2, 3, 4, 8
and 16 rows equals its one-row forward, so the lane keeps the stock
row-stability law. The `ple_fast_check` example runs real four- and eight-row
verifies on two caches with the lane on and off and matches logits and all
block-drafter taps for four rounds across commits.

The gates run with PLE on (the stock gate's `stock.env` sets the switch off):
long `ledger-8192` parity is 1 of 1 identical for 32 tokens with a 0.0000
top-1 logit gap; six-mode parity is 10 of 10 in `ar`, `whole`, `mtp2`, `mtp3`,
`block4` and `block8`; all six lane laws pass; the replay-bit test passes.

**Served A/B.** Two windows compared the production-31 command (Python 3.1,
MTP depth 2) with the port's all-lanes arm:
`--block-width 4 --sampled-speculation --no-session-bank` with
`MTPLX_RS_FREE_QPRODUCT=1`, `MTPLX_RS_QSA_ROWS_ATTEND=1`,
`MTPLX_RS_QSA_DENSE_VERIFY=1`, `MTPLX_QWEN4_HC_VERIFY_READ=1` and
`MTPLX_PLE_FAST_DECODE=1`. The same 61-token short and 8,240-token long prompts
ran 128 sampled tokens; the persistent Python production server kept about
40% of the GPU busy, so `--quiet-gpu 100` accepted the window and the driver
rotated the arms each round.

| window | short port / Python | 8K port / Python |
| --- | ---: | ---: |
| 6 rounds | 5.627 / 6.107 ms/token (port +8.5%) | 5.402 / 5.641 ms/token (port +4.4%) |
| 10 rounds | 5.732 / 6.405 ms/token (port +10.5%) | 5.540 / 5.666 ms/token (port +2.2%) |

The port wins both lengths in both windows. The short win is solid; the 8K
win is small and within the roughly four-percent order/noise band this ledger
has recorded. In the 6-round window the PLE-off port arm read 5.564 and 5.383
ms/token, so the PLE lane's own served effect is inside that band; the two
port arms produced the same outputs. The measured win belongs to the port's
accumulated lanes, not to this round's lane alone. The quality gates compare
with the stock reference; production's turbo reference also enables lanes
that are not bit-exact to stock.

**Not kept: deferred combine (2026-12-28).** A no-residual MoE down kernel and
a deferred expert write folded into the next layer's first hyper-connection
read were implemented and proved bit-exact at 4 and 8 rows (logits and
block-drafter taps across four rounds). A paired `verify_arms` run measured
base 14.015/14.494 ms min/median against defer 13.860/14.528 ms at 4 rows, and
19.449/19.952 against 19.608/19.990 ms at 8 rows; the host-only medians were
not improved either. The experiment was reverted.

### Production parity, batch 1: dashboard, model listing and the production launch line (2026-12-28)

The live Python service was audited from its own `/health`, `/openapi.json`,
`/v1/mtplx/settings`, `/v1/mtplx/app/capabilities`, `/v1/mtplx/snapshot`,
`/v1/models` and its process command. The Rust server already served the
chat, Responses, Messages, completions, retrieval (unconfigured), settings,
admin, thermal and metrics routes. It lacked the AIME benchmark group, the
dashboard mount and FastAPI's `/docs`, `/redoc` and `/openapi.json`; the
current Python worktree also has `/api/v1/models`, which the live build does
not expose.

The live launch line was, with the profile environment applied by
`--profile turbo`:

```text
mtplx serve --model <pack> --backend-id native_mtp --host 127.0.0.1 --port 8003
  --depth 2 --generation-mode mtp --profile turbo --reasoning-mode auto
  --preserve-thinking auto --verify-strategy batched --verify-core
  linear-gdn-from-conv-tape --draft-lm-head-bits 4 --draft-lm-head-group-size 64
  --draft-lm-head-mode affine --rate-limit 0 --stream-interval 1
  --scheduler-mode serial --batching-preset latency --mtp-batch-numerics
  throughput --warmup-tokens 16 --model-id qwen4-35b-a3b-optimized-speed
  --paged-kv-quantization off --fan-mode smart --retrieval-max-resident 2
  --context-window 262144 --ssd-session-cache on --ssd-session-cache-max-size auto
  --ssd-session-cache-min-prefix-tokens 512 --draft-temperature 1.0
  --draft-top-p 0.95 --draft-top-k 20 --draft-sampler-source default
  --tool-prompt-mode hybrid --chat-template-profile tokenizer --temperature 1.0
  --top-p 0.95 --top-k 20 --reasoning-parser qwen4 --reasoning-effort high
```

`mtplx-rs` now accepts that line: `--model` and `--depth` are aliases,
`--generation-mode` selects the drafter, a generation mode also turns on
sampled speculation as Python's server does, `--scheduler-mode serial` caps
the Rust scheduler at one lane, `--profile turbo` sets the port's turbo lane
environment, and the context window, fan mode, prefill chunk and startup live
settings (sampler, draft sampler, reasoning, stream interval) are applied.
`ProductionFlags` validates the Python-only implementation choices and prints
a note for the ones the port serves with its own equivalent. The CLI parses
the complete live line in a unit test. `--context-window 262144` is now
reported by `/health`, `/v1/models` and the settings policy.

The server's dashboard mount was missing. `GET /dashboard` redirects to
`/dashboard/`, which serves the vendored SPA index and its two hashed assets;
the capabilities route advertises `/dashboard/` and
`dashboard_static_bundle`. The bundle is copied from the Python package's
`mtplx/dashboard/_static` into `assets/dashboard`, so the port serves the
same live dashboard the Python server does.

`GET /v1/models` now answers with the production fields (catalog display
name, capability, vision modalities, context length), validates the
`capability` query, and adds the alternate `models` array for requests carrying
`client_version` or `x-mtplx-client`. `GET /api/v1/models` answers in
the current Python worktree's probing shape. The Qwen4 catalog's display
names and descriptions for the six Optimized/Bare Speed/Quality packs
(including FP16) are mapped from the pack folder or `public_model_id`; the
Optimized-Speed pack now reads "Qwen 4 35B-A3B Optimized Speed".

The settings/health/snapshot shapes moved toward the live build: backend ids
`native_mtp`/`native-contract-mtp`, support level
`experimental_contract_gated`, absolute `model_ref`, model display "Native
MTP", draft control max D5, "Native MTP sampler", a context-window policy
that follows the configured 262144, prefill default 4096, SSD minimum prefix
512, report of the live draft sampler values (or `null` if unset), the
snapshot's `thermal_when_s`, rolling maxima/minimum fields, `prefill_rates`
and `retrieval` object, and the dashboard's required health counts. The
server contract suite passes 7 of 7 and the CLI test suite 165 of 165.

A production-config audit server loaded from the exact line above with the
live environment on port 8098: `/health` reported `profile: turbo`,
`runtime_mode: turbo MTP`, `context_window: 262144`, generation mode MTP and
depth 2; `/v1/models`, `/api/v1/models`, `/dashboard/` and its 967 KB script
answered 200; settings matched the live backend ids, context policy, sampler
and draft sampler. A sampled chat request reported MTP depth 2 with 7 drafts
and 4 accepted, and the session bank reported its 48-entry / 48 GiB limits.

**Still open before a full production switch.**

- At batch 1 the tool contract looked like the largest gap (settled in
  batch 3: the live Qwen4 clean-room encoder returns before the shared
  contract injection, so its actual prompts carry the native XML tool
  section). The live service runs
  `--tool-prompt-mode hybrid` with policy
  `soft_schema_contract:native_xml:whole_file_reads:no_content_echo:edit_oldstring:post_tool_continue:agent_tail:dated:v13`;
  the Rust server serves the pack's native template tools and reports
  `tool_prompt_mode: native`, `tool_contract_active: false`. A production
  line is accepted, but tool-using clients do not yet get the hybrid
  contract. This is the largest daily-workload behavior gap.
- At batch 1 the port still loaded one drafter (closed in batch 2). The live server has both the MTP head
  (depth 2) and the block drafter (width 8, candidates 4 and 8) loaded and is
  currently switched to `block-drafter`; the Rust CLI's production line
  starts MTP depth 2. Runtime `generation_mode`/depth/draft-width switching
  through settings is refused by the Rust engine.
- At batch 1 the session bank did not match (prefix restore and the
  per-session cap closed in batch 4): `ram_session_block_prefix_restore` is
  false against production's true, the per-session cap is 24.0 GiB against
  31.6 GiB, the default SSD directory is the port's own
  `~/.mtplx/rust-session-bank`, the Python bank's entries are not reused,
  and the reported 512-token minimum prefix is not enforced by the port's
  store.
- The Python memory planner, memory guard, memory-pressure telemetry and
  command-buffer receipts are not present. The Rust engine has no
  memory-priced admission; a serial 262144-context run still needs a long
  context validation.
- The AIME server endpoints (`/v1/mtplx/benchmarks/aime/*`) are not ported.
  FastAPI's `/docs`, `/redoc` and `/openapi.json` were added in batch 4.
- Retrieval is still a pair of unconfigured 404 routes. The live production
  command configures no embedding or reranker model either, so its current
  behavior matches, but `--embedding-model`/`--reranker-model` and a real
  retrieval model daemon are not present.
- The capabilities payload still lacks the live build's S-Mode toggle,
  paged-KV quantization, cooperative/AR batching cores, MTP cohorts,
  startup-ownership, fan-ramp verification, parse-tools-at-completion and
  runtime-receipt flags. Several name features the port does not implement;
  the Python turbo lanes and S-Mode are the next investigation.
- The port's health/snapshot omit many production diagnostics (native engine
  receipts, n-gram prewarm, memory plan/guard, native prefill/verify round
  counters, vLLM/paged-attention fields, and the full profile env). The
  dashboard's required fields are present; the remaining schema parity is
  still to do.
- The production draft-head flags are accepted and validated, and the port's
  FRSPEC compact 4-bit table is its own implementation, but the live
  `draft_lm_head` health receipt and any production-only draft-head
  numerical lanes still need a side-by-side check.

### Production parity, batch 2: both drafters and live mode/depth switching (2026-12-28)

The authoritative Python behavior was read from the installed live service
(`Library/Application Support/MTPLX/runtime-venv/.../mtplx/server/openai.py`),
not only from the worktree. Its settings coercion accepts `generation_mode`
`mtp` or `ar` only. With the block drafter loaded and speculation on auto, a
posted `mtp` still runs block-drafter, while `ar` turns speculation off; the
settings show block-drafter whenever that lane is active. An already-active
`block-drafter` value is skipped as a dashboard echo-back before coercion.
The launch's `--generation-mode mtp` and default `--speculation auto` are why
the live server reports block-drafter.

The Rust engine now loads both the MTP head and the block drafter. A
[`DraftMode`](../crates/mtplx-engine/src/handle.rs) selects the lane per
generation, `Auto` keeps the block-drafter preference Python's auto
speculation has, and a configure job changes the mode and MTP depth between
scheduler steps. The server maps settings the same way as Python: `ar`
disables drafting, `mtp` resolves to block-drafter when that drafter is
loaded and to MTP otherwise, block-drafter echo is skipped while active, and
other values are refused with Python's message. The production CLI loads
width 8 with adaptive capping to 4 on long prompts under `--profile turbo`
when the pack has `block_drafter/config.json`, matching the live width and
candidates.

Verified with the verbatim production line and live environment on port 8098
(fan control forbidden): `/health` reported `block-drafter`, depth 2, block
width 8, available modes ar/mtp/block-drafter; settings carried 65 keys,
`draft_control: null`, `block_draft_width: 8`, candidates `[4, 8]`. Posting
`mtp` kept block-drafter, posting `block-drafter` while active was a 200
no-op, posting `ar` stopped speculation (a chat request then had no
speculation stats), and posting `mtp` restored block-drafter (the next chat
request drafted 11 tokens and accepted 4). Depth changed live from 2 to 3 and
back. `auto` and depth 9 returned Python's 400 messages. Engine handle tests
(12), server contract tests (7 of 7) and CLI tests (165) pass.

### Production parity, batch 3: the tool prompt the live Qwen4 service really sends (2026-12-28)

The live service's settings report `--tool-prompt-mode hybrid`,
`tool_contract_active: true` and policy
`soft_schema_contract:native_xml:whole_file_reads:no_content_echo:edit_oldstring:post_tool_continue:agent_tail:dated:v13`,
which made the soft-schema contract look like the largest prompt gap. The
installed runtime's own source and a live request show otherwise. In
`_encode_messages_uncached`, the Qwen4 clean-room branch converts the raw
messages and returns before the shared normalizer's
`_with_mtplx_tool_contract` call. Qwen4 tool prompts therefore carry the
native XML `<tools>` section and no contract text. A live tool request
returned `prompt_tokens: 185`, exactly the count of the Python reference
encoding with one `read_file` tool, while its receipt still reported
`qwen4_encoder_active: true`, `tool_prompt_mode: hybrid` and
`tool_contract_active: true`. The same ordering is present in the current
Python worktree.

The Rust encoder already produces that prompt. A new
[`tool_prompts_ref.py`](tool_prompts_ref.py) helper records the served
Python prompt ids for six tool cases (single tool, system plus tools, a tool
result continuation, a forced tool choice, system content parts and the
developer role) in
[`tool-prompts-ref.json`](tool-prompts-ref.json). The new
`tool_prompts_match_the_served_qwen4_encoder` parity test matches all six
token for token, including the absence of a contract or forced-choice
sentinel.

The Rust server now reports the launch policy the way live does:
`tool_prompt_mode` comes from `--tool-prompt-mode` (or
`MTPLX_TOOL_PROMPT_MODE`, default hybrid), `tool_contract_active` is true
for hybrid and compact, and the policy label is hybrid v13, native v7 or
compact v1 as appropriate. The production line no longer prints a note.
`chat_template_hash` also now matches live: Python hashes
`tokenizer.chat_template`, which is unset under
`--chat-template-profile tokenizer`, so it hashes `repr(type(tokenizer))`
and reports `cc5863be073b0194`; the old Rust value hashed the
tokenizer-compat file (`fa5c7fb06ab489f8`). On port 8098 with the verbatim
production line, the Rust server returned the same 185 prompt tokens for the
same tool request, and its settings reported hybrid, active, v13 and
`cc5863be073b0194`. The encoder parity test (4), server contract suite (7 of
7) and CLI suite (165) pass.

Not ported: the contract text itself, the agent-tail and tool-continuation
injection, and the forced-tool-choice sentinel. The live Qwen4 encoder path
does not execute any of them; they belong to the non-Qwen4 template path.
If a future Python release moves the Qwen4 return after the shared
normalizer, the Rust port should follow only then, gated by a token-parity
check against the new runtime.

### Production parity, batch 4: docs routes and session-bank limits (2026-12-28)

`GET /openapi.json`, `/docs`, `/redoc` and `/docs/oauth2-redirect` now serve
the live Python service's exact responses, vendored under
`crates/mtplx-server/assets/docs`. `/docs/` and `/redoc/` answer FastAPI's
307 redirects to the unslashed pages. On port 8098 the bodies matched live
byte counts and the OpenAPI SHA-256 (`7c7fb19f...`) matched the captured live
document. The spec still lists the unimplemented AIME routes.

The engine now publishes its bank report as soon as the bank exists, so a
fresh server reports the configured limits rather than zero until the first
request. Python's memory plan prices the automatic per-session cap as
`min(max(1 GiB, 2/3 of the bank budget), (usable - weights - 3 GiB) / 2)`.
The port now computes that ceiling from the loaded engine budget, the pack's
root safetensors with the streamed n-gram table excluded, and Python's 3 GiB
runtime transients. On this machine the ceiling is 33,964,235,719 bytes, so
the reported cap is `31.6G` instead of the old flat `24.0G`; an explicit
per-session value is clamped to an automatic bank budget, and an explicit
bank budget turns the plan ceiling off, as in Python.

Python's `MTPLX_SESSION_BLOCK_PREFIX_RESTORE` defaults on, and the Rust bank
already had the matching inexact restore. A production profile now takes
that as its default unless `MTPLX_RS_SESSION_BANK_RESTORE` or
`--session-bank-restore` overrides it, and the engine status reports the
effective mode so settings show `ram_session_block_prefix_restore: true`.
Verified on port 8098 with the verbatim production line and no prior
request: settings carried 65 keys, `ram_session_cache_max_entries: 48`,
`ram_session_cache_max_size: 48.0G`, `ram_session_cache_per_session_max_size:
31.6G`, block-prefix restore true, and the hybrid tool policy. The bank index
test, the server contract suite (7 of 7), engine handle tests (12) and CLI
tests (165) pass.

Still open in this area: the SSD tier still defaults to
`~/.mtplx/rust-session-bank` with the port's store format, so live
`~/.mtplx/session-bank` entries are not reused; the 512-token minimum prefix
was not enforced until batch 6; and the full memory
plan, guard, pressure and admission arithmetic described in the batch-1
ledger remain unported.

### Production parity, batch 5: production PLE fast decode and conv fusion (2026-12-28)

Production's PLE fast path is two launches: a norm/gate/norm kernel whose
key-query dot accumulates in float32 and whose gate scales by an
`INV_SQRT_H` reciprocal, and a dilated depthwise conv kernel that also
computes the exact-sigmoid silu, the `value * sigmoid(gate)` residual add
and the new conv state. The port already had the first kernel in a
stock-bit-preserving form; the earlier PLE batch kept the stock short conv
and residual add. It now has a production-exact lane:

- `ple_fast/norm_gate_norm_production.metal` is Python's kernel source,
  including float32 dot accumulation, `INV_SQRT_H`, the float32 gate floor
  and plain RMS divides.
- `ple_fast/conv_silu_add.metal` is Python's dilated conv/silu/add/state
  kernel, with its threadgroup geometry and weight reshape.
- `MTPLX_RS_PLE_PRODUCTION` selects the two-launch lane; `--profile turbo`
  sets it. The existing stock-bit lane (the port's own K1 kernel and stock
  short conv) stays in place and is used whenever the forward is capturing.
  That mirrors Python's `capture is None` guard. The live block-drafter
  verify captures, so this lane's served effect is on non-capturing AR and
  short prefill forwards, not the captured verify path.

The new `production_fast_decode_matches_the_float32_reference_bits` test
builds Python's own float32-summed MLX reference and requires gate, normed,
out and new conv state to match bit for bit at rows 1, 4, 8 and 16
(`hidden_size == 2048`, `hc_count == 4`). The earlier stock-bit tests still
pass, and the two-launch lane is deterministic across the served geometries.
An AR parity run with the lane off and on, on two short prompts, produced
identical tokens for 14 shared steps and top-1 agreement 1.0000; mean KL was
1.028e-02 nats and the largest step 7.443e-02. That is the expected Class-B
size of Python's own non-bit-exact lane, not a port-vs-Python loss; Python
production enables it in its turbo profile. The gain over the port's
existing stock-bit PLE lane is unmeasured; a served A/B for this lane alone
is the next step. CLI 165, server contract 7 of 7, and the PLE kernel tests
pass.

**Lane audit: the bit-exact GQA verify lane stays off (2026-12-28).** The
port's `MTPLX_QWEN4_GQA_VERIFY_SDPA` lane is bit-exact, is off by default,
and was not enabled. A three-round served A/B at width 4 with the production
flags compared `gqa-off` and `gqa-on`: round 0 had the on arm faster at
both 61-token and 8,240-token prompts (6.184 against 6.351 and 5.737 against
5.962 ms/token) with identical output hashes, while later rounds drifted to
10–12 ms and reversed. The machine was contended and the driver reported
foreign processes, so no reliable win was established. This port lane is
also a different algorithm from Python's Class-B `MTPLX_GQA_PACKED_SDPA`
packed kernel; that production lane remains a port target. Leave the
switched bit-exact lane off until a quiet A/B or the production packed
kernel is ported.

### Production parity, batch 6: the SSD tier's minimum prefix (2026-12-28)

Python's cold tier skips an entry whose token count is below
`ssd_session_cache_min_prefix_tokens` before writing it, counts that as
`skipped_too_short`, and reports the tier's actual threshold. The Rust tier
did none of the three: it wrote every entry and only reported the environment
value as 512 in settings.

`SsdOptions` now carries the threshold, read from
`MTPLX_RS_SSD_MIN_PREFIX_TOKENS` with Python's 512 default. Staging refuses a
short entry before materializing any array, increments
`SsdStats::skipped_short`, and reports `min_prefix_tokens`. The settings view
reads that actual tier value, and `/admin/cache/ssd` carries both
`skipped_too_short` and `min_prefix_tokens` with Python's names. The engine
SSD test covers 512 accepted and 511/1 refused with the counter at two; the
CLI suite (165), the engine SSD tests (2) and the server contract suite (7 of
7) pass.

Still open: the SSD store is still the port's JSON-manifest/content-addressed
format under `~/.mtplx/rust-session-bank`, not Python's SQLite-manifest
format under `~/.mtplx/session-bank`, so existing Python entries are not
reused. The threshold is enforced on the tier's own writes; Python's separate
short-prompt prefix-commit admission for plain chat (tools off, prompt below
the minimum) is not yet mirrored.

### Production parity, batch 7: native telemetry for Rust dashboards (2026-12-28)

The JSON routes stay the compatibility surface, but a Rust dashboard should
not have to rediscover model state by parsing flat JSON. `mtplx-telemetry` is
the shared, MLX-free crate both sides compile against. A snapshot carries the
server profile, model/drafter geometry, engine and scheduler state, batch and
queue counters, per-request speculation (verify widths, accepted drafts by
depth, draft/verify/chain/row-read/commit timing and context-copy counts), RAM
and SSD session-bank tiers including the minimum prefix, recent requests, MLX
usage and startup caps, fan readings, and the live settings. Values are typed
throughout; there is no `serde_json::Value` in the wire contract.

`GET /v1/mtplx/telemetry` (and its `.bin` alias) serves one versioned
binary frame with `Content-Type: application/vnd.mtplx.telemetry` and
`X-MTPLX-Telemetry-Schema: 1`. The frame is the magic `MTPLXTLM`, a
little-endian schema version, then the bincode payload. Unknown magic or
version is rejected before decoding. The existing origin, API-key and rate
limit layers cover this route, so a remote M2 deployment is read with the same
auth practice as `/health`.

The CLI's `serve` also writes the same frame atomically to
`~/.mtplx/rs-telemetry.bin` every second, so a dashboard on the same host can
read it directly with no HTTP hop. `--telemetry-file PATH` or
`MTPLX_RS_TELEMETRY_FILE` selects another path, `--telemetry-file-interval`
changes the cadence, and `--no-telemetry-file` disables the local writer. The
file is mode `0600` because it can include prompt previews and session ids;
the HTTP route has the server's normal authentication. A remote server has no
shared local file, so its dashboard must use the binary HTTP route.

The metrics row a finished request leaves behind now retains the generation's
full speculation block and the session bank's fields (`session_cache_hit`,
`cache_source`, `cached_tokens`, `new_prefill_tokens`, miss reason, restore
mode/precision and seconds), and prefill samples carry the cache fields too.
The process lifetime also counts cached prompt tokens. Consequently `/metrics`,
`/v1/mtplx/snapshot` and the native snapshot agree about cache and speculation
work instead of reporting blank session fields.

The shared crate's tests cover frame round-trip, version rejection, typed
settings, and atomic private file replacement. The server tests cover model
geometry and a live binary route round-trip; the filter/pedantic checks,
contract suite and CLI tests remain the regression gate. The native schema
does not yet include Python's full `memory_plan` projection (model weights,
KV bytes per token, context fit and headroom): it reports geometry, MLX caps,
current/peak use and the session bank, not a planning estimate.

### Production parity, batch 8: the machine-aware memory plan (2026-12-28)

Python's `mtplx/memory_plan.py` prices the model, the full-window KV, QSA
auxiliary state, MTP and the block drafter against the engine envelope. The
port now carries the same solve in `mtplx-engine/src/memory_plan.rs`, for the
lossless Qwen4 production path. For the Optimized-Speed pack at the production
limits it reproduces the captured plan exactly: 137,438,953,472 bytes of RAM,
96,636,764,160 usable, 25,487,067,249 root weights, 12,800,287,096 streamed
n-gram bytes, 20,480 dense KV bytes per token, 6,976 QSA/MTP aux bytes per
token, 488,131,072 block-drafter bytes, a 1,048,576-token fit, a 262,144-token
resolved window, 48 GiB idle/steady bank budgets and 8,703,307,151 bytes of
headroom with no notes.

The plan reads the pack's config and root weights, takes the engine's actual
loaded block-drafter parameter bytes plus the 64 MiB ring, and prices the QSA
dense-prefill transient as zero only when the block-sparse prefill lane is
enabled. The drafter exposes its parameter bytes after load: the fused qkv
and gate-up weights own storage while the per-projection row views share it,
so only the owners are counted. The installed Optimized-Speed drafter's Rust
measurement is 421,022,208 bytes, matching Python's `drafter_parameter_bytes`.

The result is exposed as `/health.memory_plan` and the snapshot's
`memory_plan`, in Python's `MemoryPlan.to_dict` shape, and as the typed
`memory_plan` field of native telemetry schema version 2. Native telemetry
bumped from version 1 to version 2 because the snapshot layout changed; the
dashboard consumes schema 2 and needs the branch carrying this crate. The
session bank now uses the plan's `bank_idle_max_bytes` for its automatic
budget and the plan's play ceiling for its auto per-session cap, so a
machine whose legacy half-surplus is smaller than the plan's budget no
longer shrinks it; explicit `MTPLX_SESSION_BANK_*` values still win.

Five engine tests pin the arithmetic and the installed pack; the drafter
measurement test pins the 421,022,208-byte parameter sum; bank tests cover
the plan budget and explicit overrides; the server tests cover `/health` and
the schema-2 binary route; and the telemetry tests cover the new snapshot
layout. The plan is reporting and bank-budgeting, not admission: Python's
memory guard, prefill-pressure shedding and memory-priced refusal rules
remain a separate port, as does `MTPLX_MEMORY_BUDGET` as a server flag. The
planner is lossless-only because an S-Mode server is not served by this port.

### Production parity, batch 9: the memory-pressure probe and guard (2026-12-28)

Python's system memory probe is now in `mtplx-thermal`. `system_memory.rs`
ports the whole of `mtplx/system_memory.py`: Mach `vm_statistics64` supply
(free plus purgeable plus non-speculative file-backed pages), wired and
compressor pages, swap usage, the memorystatus level, inactive/purgeable/
speculative/internal breakdown and JSON shape; the guard and rehearsal
switches; the RAM-tier floors with the sub-48-GiB ease-in; crash-guard and
admission floors; the death signature (thrashing), compressor-full and
compressor-runaway detectors; the retention window and compressor episode;
pressure classification; inactive admission credit, effective supply and
shortfall. `os_memory.rs` ports `phys_footprint_bytes` with the complete
296-byte `RUSAGE_INFO_V4` layout check. The port covers 33 new probe tests
and its numbers were checked differentially against the installed Python.

The server now runs Python's `_MemoryPressureGuard`: a 10 s loop (2 s while
the shared machine reads under system pressure) that combines macOS pressure,
allocator pressure and whole-machine supply, with Python's precedence and
`macos`/`allocator`/`unknown`/`system_available` source names. Allocator
pressure counts MLX active plus cache against the Metal limit, raised by the
host-memory overhang beyond the per-seat allowance; the allowance and
footprint-floor arithmetic are in `memory_footprint.rs`. The decision core
reproduces the warning busy-deferral, critical edge, 30 s flap spacing and
120 s re-arm; the E2E tests replay all 19 Python decision sequences (124
calls) from `memory-guard-vectors.json`. `/health` carries `memory_guard`;
the dashboard snapshot adds `memory_pressure_level`, `memory_pressure_source`,
`allocator_fraction`, `system_available_bytes`, the last eight
`memory_guard_events`, `mlx_command_buffer_mb` from the engine's applied
rule, and a `mem` block with cache memory and the Python attribution fields
(weights, session bank, generation working set, physical footprint and host
overhang).

When the guard acts, WARNING trims the bank to half of what it holds (at
most half its budget) and CRITICAL leaves only in-flight sessions, then
clears MLX's recycled-buffer pool when the bank evicted or the level is
critical. The new `BankCommand::Trim` carries the target, reason and cache
flag; the engine hard-protects every session currently in `Serving.running`,
evicts least-recently-used entries to the target, drops their payloads and
cancels their queued SSD persistence (pending queue, staging and queued
writer jobs), reporting entries and bytes before/after. A non-banked engine
still honours the cache clear at critical. Bank, engine and canned-backend
tests pin the LRU/protection rules, SSD cancellation and the guard's exact
report/trim command sequence for WARNING and CRITICAL.

The audit in `memory-pressure.md` maps the rest of Python's stack and
`memory-guard-vectors.json` holds the generated vectors. This batch is the
probe, decision core, reporting and bank shrinking: Python's dynamic bank
ceiling (activity-pin touch and protected-active shrink), sustained-critical
abort arming and the request-side abort checks, allocation-failure and
resource-count sheds, prefill admission (geometry, growth pricing, width
narrowing and its reclamation ladder), the per-chunk prefill guard and
memory-priced refusal (507) remain to port. `MTPLX_MEMORY_BUDGET` and the
plan-shaped default context window are also still missing, and native
telemetry remains schema 2 without the pressure fields, so the dashboard
shows them only through the JSON snapshot and `/health` until the next
schema.

Regression evidence for this batch: 144 `mtplx-thermal` library tests, 75
bank tests, 115 engine tests (plus its integration suites), 161 server
library tests and 7 contract tests, 165 CLI unit tests and all other CLI
suites, with the workspace formatter and the existing clippy/filter checks
run on the touched crates.

### Production parity, batch 10: plan-shaped context, budget, allow-swap and schema 3 (2026-12-28)

The engine now picks the default serving window the way Python's server
does. After the model and block drafter load it solves the fit plan with no
requested context, lets `context_window_fit` choose the default
(`explicit > machine fit > model max`, floor 4096), then solves the final
plan against the resolved window before the warm-up and Ready. The engine's
context limit, `EngineStatus`, its stored plan, and the server's recomputed
health/snapshot plan agree. As in Python, only an explicit
`MTPLX_CONTEXT_LIMIT`/`--context-window` (or `allow_swap`) puts the window in
the final plan's requested context, so overcommit and machine-bound verdicts
belong to the final solve. The old 32,768 default survives only as the
fallback when neither the pack nor the fit provides a window.

`--memory-budget` and `MTPLX_MEMORY_BUDGET` clamp the planning RAM to
`min(host RAM, budget)` with Python's server byte parser (`48G`, `48GiB`,
underscores, fractions). The budget flows through the startup plan, the
server's recomputed plan, bank budgets, context fit and the guard's
host-memory allowance. `--allow-swap` and `MTPLX_ALLOW_SWAP` (1/true/yes/on)
lift the fit clamp for the default window and set the plan's requested
context rule; health, the snapshot and engine status report the actual
state. They do not yet bypass admission/refusal because that path is not
ported, and the CLI help says only what is implemented.

Native telemetry is now schema 3. `MemoryTelemetry` carries MLX cache bytes
and the Python attribution fields (plan weights, RAM session bank,
generation working set, physical process footprint, host overhang).
`MemoryPressureTelemetry` carries the guard's level/source, allocator
fraction, kernel supply, degraded-step health, error count, last error and
the last eight typed guard events; `GuardEventTelemetry` models the
`pressure_trim` receipt and preserves unknown future fields in a JSON-shaped
detail, and `SystemMemoryTelemetry` carries the whole kernel reading. The
server's binary route and local telemetry file emit schema 3; the dashboard
must update its lockfile and consumer before reading those frames.

The Python probe vectors are now exercised directly in the Rust suite: 19
fixture tests replay 312 of 314 representable `system_memory` vectors
(floors, crash/reading/admission floors, pressure levels, thrashing,
compressor full/runaway/thresholds, episode/window state, inactive credit,
effective supply, shortfalls, byte parsing, guard/rehearsal and the JSON
shape). The two unrepresentable cases are signed negative inputs to the
unsigned Rust floor API and are explicitly skipped. The existing guard
fixture test replays all 19 Python decision sequences (124 calls).

Regression evidence for this batch: 9 telemetry tests, 163 thermal library
tests plus its integration suites, 75 bank tests, 122 engine tests (12
model-load tests ignored) plus its suites, 169 server library tests and 7
contract tests, 168 CLI unit tests plus all its integration suites, and a
clean `cargo check --workspace`. Still open: the dynamic bank ceiling, the
sustained-critical abort (tracker and request checks), allocation and
resource-count sheds, prefill admission and its reclamation ladder, the
per-chunk prefill guard, memory-priced 507 refusal, the `allow_swap`
admission bypass, retrieval/prefill-safety policies and dashboard schema-3
consumption.

### Production parity, batch 11: the dynamic bank ceiling (2026-12-28)

The memory plan now carries Python's live-ceiling helpers.
`transient_reserve_bytes` prices the observed allocator spike over active
memory (a 3 GiB floor, a 16 GiB cap, and at most half the play above the
weights); `bank_dynamic_ceiling` subtracts the live working set
(active minus weights minus bank bytes), the drafter and that reserve from
the usable envelope, clamped to the plan's bank floor and idle budget. The
guard tick computes those readings from engine status every tick. When the
bank is more than 256 MiB above the live ceiling it sends a trim with the
`dynamic_ceiling` reason and no MLX cache clear; the engine still protects
sessions that are generating. A non-empty trim records Python's event
(`ceiling_bytes`, `bank_entries_evicted`, `bank_bytes_after`); failures and
recoveries ride the guard health under `dynamic_ceiling`. A bank whose
maximum the operator set explicitly stays on its static budget, as Python's
auto-active ceiling does.

The numeric cases are pinned against Python's `transient_reserve_bytes` and
`bank_dynamic_ceiling`, and canned-bank tests pin the command target, reason,
no-clear flag, the 256 MiB slack and the event shape. Still unmatched inside
this feature: Python also applies the effective budget on every bank put
(rather than only on the guard tick) and re-stamps its per-session activity
pin from live requests each tick; the Rust engine hard-protects running
sessions and keeps its own entry-level active pin. The admission, abort,
failure sheds, per-chunk guard, 507 refusal and served A/B remain open.

Regression evidence for this batch: 123 engine tests (12 model-load tests
ignored) plus its suites, 171 server library tests and 7 contract tests, and
a clean `cargo check --workspace`.

### Production parity, batch 12: allocation-failure and resource-count 507s (2026-12-28)

A generation that fails with Python's allocation markers (`insufficient
memory`, `out of memory`, `failed to allocate`,
`kIOGPUCommandBufferCallbackErrorOutOfMemory`, `metal::malloc`,
`maximum allowed buffer size`) is no longer an anonymous 500. The server
classifies the failure, sheds, and answers the structured 507 with code
`insufficient_memory`. An ordinary memory refusal trims the session bank to
half its effective budget (the static maximum capped by the live dynamic
ceiling, protecting in-flight sessions), clears the MLX pool, and records
`allocation_failure_shed` with the bank bytes and cache receipt. A
resource-count failure (`resource limit` plus `exceeded`) releases every
saved entry not in flight, clears the pool, records `resource_count_shed`
(released entries, bank count and bytes), and names the live-buffer limit
and what was released in the message. Both messages include Python's
plan-dependent advice, including the `--context-window` and `--allow-swap`
variants.

Open chat and completions streams now emit Python's error frame envelope
(`choices[0].finish_reason: "error"` with the error object at the top level)
followed by `[DONE]`; both API encode functions are pinned to Python's key
order. Non-streaming failures keep the matching HTTP status and JSON error
body. The engine's trim protection also includes queued requests that named
a session, so a shed cannot evict a conversation waiting for a lane.

Regression evidence for this batch: 89 API tests, 123 engine tests
(12 ignored) plus its suites, 179 server library tests and 8 contract tests
(including an end-to-end HTTP test for the JSON 507, both streamed error
frames and both shed events), and a clean `cargo check --workspace`. Still
open: put-time dynamic-ceiling enforcement and the activity-pin touch, the
sustained-critical abort, prefill admission and its reclamation ladder, the
per-chunk prefill guard, memory-priced 507 refusal, the `allow_swap`
admission bypass, retrieval/prefill-safety policies and served A/B.

### Production parity, batch 13: prompt context refusals (2026-12-28)

`generate::context_fits` now matches Python's `_reject_prompt_over_context`
for every route that shares prompt preparation (chat, completions, Responses,
Messages and completions prompt scoring). A prompt that fills or overflows the
served window is refused with 400, code `context_length_exceeded`, the
OpenAI-style "maximum context length is N tokens, but the prompt alone has M
tokens, leaving no room to generate" text, and Python's four-case advice
(no plan, window below the plan's fit, machine-bound window, or overcommitted
window). The structured detail carries both `message` and `code`.

When the served window was explicitly overcommitted past the memory plan's
fit and the prompt reaches that fit, the request is refused before any stream
opens with 507, code `insufficient_memory`, Python's `--context-window N
exceeds this machine's memory-plan fit of F tokens...` text and its structured
detail. `allow_swap` skips only that plan refusal, not the 400 at the window
boundary. If the engine status has no explicit context limit, the plan's
resolved window is used as Python's `state.context_window` would be.

Regression evidence for this batch: 7 generate tests (all four advice cases,
the 400 boundary, the overcommitted 507 and the `allow_swap` bypass), a
contract test that drives the 400, the 507 and a below-fit admission through
`/v1/completions`, and the full server and workspace checks recorded with the
commit. Still open: the pre-stream memory-short refusal, prefill admission and
its reclamation ladder, the per-chunk guard, the sustained-critical abort,
put-time dynamic-ceiling enforcement, the activity-pin touch, retrieval and
prefill-safety policies, and served A/B.

### Production parity, batch 14: sustained-critical pressure abort (2026-12-28)

The guard loop now ports Python's `_note_critical_pressure_tick` and
`_pressure_abort_requested`: three consecutive CRITICAL ticks with the engine
busy arm a shared abort flag, and any idle or subcritical tick clears it. The
abort level includes Python's system-only softening: a whole-machine CRITICAL
whose free pages plus the allocator pool already cover the abort floor reads
as WARNING for the tracker (the trim still acts on free pages). Arming and
clearing record Python's `pressure_abort_armed` / `pressure_abort_cleared`
events; the four recorded tracker sequences match exactly.

Every request now carries the abort flag into the engine. At each scheduler
step the engine stops lanes that are still prefilling and lanes decoding
under the block drafter, reporting a sentinel failure; one-token and MTP
decode lanes keep running, as Python's do. The server maps the sentinel
through Python's `_critical_prefill_pressure_exception`: it sheds the bank
and allocator pool like an allocation failure and answers the structured 507
with code `insufficient_memory`. Its detail says either "the Mac ran out of
free memory during prefill..." when the last pressure source was
`system_available`, or "sustained critical memory pressure during prefill;
aborted before the allocator wall", and carries the plan-dependent advice.

The tracker vectors, the sentinel 507 with its shed and both detail variants,
and a chat request submitted while the flag is armed (507, then success after
the flag clears) are pinned; the fake backend emulates the engine abort so the
server path is exercised without a model. Regression evidence for this batch:
123 engine tests (12 ignored) plus its suites, 186 server library tests and
9 contract tests, and a clean `cargo check --workspace --all-targets`.

Still open in this area: Python's queued/postcommit abort paths. The port has
no postcommit lane; a request waiting for a lane aborts when it reaches
prefill, not while still queued. The prefill admission and reclamation
ladder, the per-chunk prefill guard, put-time dynamic-ceiling enforcement and
the activity-pin touch, retrieval/prefill-safety policies, and served A/B
remain open.

### Production parity, batch 15: put-time dynamic ceiling and session activity pins (2026-12-28)

The dynamic ceiling now applies where Python applies it on every bank put,
not only on the guard tick. `IndexConfig` records whether the bank budget was
auto-sized; `Index::insert_with_limit` caps the global budget at the live
effective maximum while keeping the oversized check and the per-session
budget on the static limits, and protects the entry being inserted exactly
as Python's `_evict_if_needed(protected_tokens=...)` does. The engine's
`Bank::commit` computes the live ceiling from the startup memory plan, MLX
active and peak memory and the post-put bank bytes (including the new entry),
applies the transient reserve and the plan's floor/idle clamps, and passes it
to the index. An explicitly sized bank, an unavailable plan or an unreadable
allocator keeps the static maximum.

The session activity pin Python maintains through `touch_sessions` is now
present too. Restores and puts touch the session; the engine also re-stamps
every running session and every named waiting session on each scheduler
step, so a turn longer than the active-pin TTL keeps its session's entries
ahead of idle sessions. Global eviction prefers idle sessions over touched
ones, and the activity map is bounded and TTL-filtered like Python's.

The numeric ceiling cases (base reserve, observed-spike reserve, floor clamp,
explicit budget and unavailable plan) and the index cases (effective-limit
eviction, protected new entry, touched-session preference) are pinned.
Regression evidence for this batch: 77 bank-crate tests, 124 engine tests
(12 ignored) plus its suites, 186 server library tests and 9 contract tests,
and a clean `cargo check --workspace --all-targets`.

Still open in the ceiling: Python's `dynamic_ceiling_errors` count and
`last_dynamic_ceiling_bytes` health fields are not surfaced by the Rust bank.
The prefill admission and reclamation ladder, the per-chunk prefill guard,
the pre-stream memory-short refusal, queued abort paths,
retrieval/prefill-safety policies, remaining turbo-lane/diagnostic parity and
served A/B remain open.

### Production parity, batch 16: Python's token budget and its receipt (2026-12-28)

Generation budgeting now follows Python's `_generation_params`. The room is
`context_window - prompt_tokens` (the old Rust formula allowed one extra
token), an absent `max_tokens` asks for all remaining context, a live
`max_response_tokens` cap applies (including a zero or negative value, which
resolves to Python's one-token minimum), and `MTPLX_UNCAPPED_RESPONSE_LEASE_TOKENS`
can bound an uncapped request only when no server cap is set. Both the
effective maximum and the decode lease are reported in `mtplx_stats`:
`request_max_tokens`, `server_max_response_tokens`, `effective_max_tokens`,
`decode_lease_tokens`, `uncapped_response_requested`,
`uncapped_response_lease_tokens`, `uncapped_response_lease_applied`,
`remaining_context_tokens`, `server_cap_applied` and `context_cap_applied`.
Chat, completions, Responses and Messages share the chat preparation and its
receipt; completions adds the same keys to its own stats.

Regression evidence for this batch: 10 generate tests (exact remaining room,
default budget, server cap including zero, decode-lease application rules and
every receipt key), a chat test that checks the receipt on a real collected
answer, 190 server library tests and 9 contract tests, and a clean
`cargo check --workspace --all-targets`. Still open: Python's warning logs for
tiny and clamped max_tokens, the admission/pre-chunk guards, queued abort
paths, retrieval/prefill-safety policies and served A/B.

### Production parity, batch 17: pre-stream memory-short refusal (2026-12-28)

Python's `_reject_memory_short_before_stream` is now ported. Chat preparation
(also used by Responses and Messages) and completions check, after prompt
validation and before any response opens, whether the idle Mac has less free
memory plus this engine's reclaimable memory than the Mac's admission abort
floor. Refused requests get Python's structured 507 (`insufficient_memory`)
with the `memory` detail (refusal reason, prompt tokens, system available and
abort-floor bytes, allocator pool, bank bytes, and the zero vision,
queued-persistence and idle-temporary terms Qwen4 reports), and record the
`memory_refused_before_stream` guard event with the full system-memory
reading. The refusal is bypassed by `--allow-swap` and by
`MTPLX_PREFILL_ADMISSION_SHED`; it does not fire while the engine is busy, when
the allocator limit or reading is unavailable, or when active memory is zero.

The reclaimable terms are measured from the live engine status: MLX's cache
pool and the session bank's bytes. Qwen4 has no idle-vision term, its queued
SSD snapshots are cancelled with evicted RAM entries in this port, and its
engine does not retain an idle temporary pool between requests, so those
terms are zero as they are on the served Python runtime.

Regression evidence for this batch: 4 admission tests (shortfall, pool and
bank reclaimable accounting, switch/`allow_swap` bypass, missing readings),
194 server library tests and 9 contract tests, and a clean
`cargo check --workspace --all-targets`. Still open: the in-generation
prefill admission and its reclamation ladder, the per-chunk prefill guard,
memory-priced admission refusal, queued abort paths, retrieval/prefill-safety
policies, diagnostics/capabilities parity and served A/B.

### Production parity, batch 18: dynamic-ceiling health and bank diagnostics (2026-12-28)

The session bank now keeps Python's live dynamic-ceiling state and exposes
it where Python does. `BankStats` carries `dynamic_ceiling_bytes`,
`dynamic_ceiling_errors` and `active_pin_ttl_s`. The bank stores the startup
memory plan, computes the live ceiling from MLX active and peak memory at
creation, on each put, and whenever a report is built for publish or
`/admin/sessions`; a put whose allocator reading fails counts a
`dynamic_ceiling_errors` entry and keeps the static budget, matching
`effective_max_bytes`. The admin `session_bank` object now reports
`effective_max_bytes = min(max_bytes, dynamic ceiling)`, the last ceiling,
the error count and the active-pin TTL, and `/health` carries its own
`session_bank` object (zeroed from the engine's stats when no report has been
built yet).

Regression evidence for this batch: an engine test of commit-time ceiling
recording and failed-reading accounting, 125 engine tests (12 ignored) plus
its suites, 194 server library tests, 9 contract tests including the new
`/health` `session_bank` assertions, and a clean
`cargo check --workspace --all-targets`. Still open: in-generation prefill
admission and its reclamation ladder, the per-chunk prefill guard,
memory-priced admission refusal, queued abort paths, retrieval/prefill-safety
policies, the broader diagnostics/capabilities surface, remaining production
turbo lanes, and served A/B.

### Production parity, batch 19: app capabilities shape (2026-12-28)

`GET /v1/mtplx/app/capabilities` now carries Python's full contract shape:
the complete `features` map, the `openai_bridge` block, and the static
`scheduler` descriptor (modes, presets, v1 done path and default policy)
instead of raw scheduler counters. Endpoints, mutable settings, restart
settings and snapshot intervals already matched Python's recorded payload.

Support flags are truthful for the port rather than copied wholesale. The
false flags are `paged_kv_quantization` (the CLI accepts only `off`),
`batching_policy` (presets are accepted but not applied),
`mtp_cohorts_experimental`, `startup_ownership`, `s_mode_toggle` (lossless
only), and `runtime_receipt_c6`; the SSD flags follow the live tier state.
The `native_telemetry` flag is kept as a Rust extension. `openai_bridge`
names the port's Qwen XML tool parser (`parse_order: ["qwen_xml"]`) and its
preservation/default flags; `scheduler.modes` lists the modes the lane
scheduler accepts and serves, without the experimental cohort chassis.

Regression evidence for this batch: a contract test that compares every key
against `tests/fixtures/python/capabilities.json` and pins the documented
port differences, 194 server library tests and 10 contract tests, and a clean
`cargo check --workspace --all-targets`. Still open: in-generation prefill
admission and its reclamation ladder, the per-chunk prefill guard,
memory-priced admission refusal, queued abort paths, retrieval/prefill-safety
policies, remaining diagnostics beyond capabilities, remaining production
turbo lanes, and served A/B.

### Production parity, batch 20: health request counters and request defaults (2026-12-29)

`/health` now publishes the remaining top-level request counters Python
clients read from the request record: `requests_cancelled` from the lifetime
totals, `dashboard_active_requests` from the in-flight registry, and
`idle_seconds` as the time since the last finished request (null before the
first one). It also reports the live `stream_interval` (default 1) and
`paged_kv_quantization` (`off`, the only mode this port serves). The
insertions keep Python's key order around `max_response_tokens` and the API
key fields.

Regression evidence for this batch: 194 server library tests and 10 contract
tests (including the new health counter assertions and the preserved key
order), and a clean `cargo check --workspace --all-targets`. Still open:
in-generation prefill admission and its reclamation ladder, the per-chunk
prefill guard, memory-priced admission refusal, queued abort paths,
retrieval/prefill-safety policies, remaining diagnostics, remaining
production turbo lanes, and served A/B.

### First queued served A/B against production Qwen4 (2026-12-28, 23:11 CST)

With the machine's shared heavy-run lock (`/tmp/mtplx-heavy.lock`) held, the
release binary at `70bdaf0c` served on port 18090 with the production-
equivalent launch (`block-drafter` width 8, MTP depth 2, turbo profile,
context window 262144, SSD cache off, no telemetry file) while production
Python 3.1 served on 8003. Production was idle before every request. Both
models were resident; timings are therefore indicative, not a quiet
single-model A/B. The raw summary is [`results/served-ab-20261228.json`](results/served-ab-20261228.json).

Health agreed on the served configuration and plan: model
`qwen4-35b-a3b-optimized-speed`, `block-drafter`, depth 2, context window
262144, turbo profile, plan usable bytes 96,636,764,160, weights
25,487,067,249, KV 20,480 B/token, bank idle/steady 51,539,607,552, and an
empty session bank at 51,539,607,552 effective/dynamic ceiling with zero
ceiling errors.

Three greedy chat prompts (`temperature: 0`, `enable_thinking: false`) and
one streamed prompt were sent to both servers:

| prompt | prompt tokens | Rust result | Python result | match |
| --- | ---: | --- | --- | --- |
| arithmetic "17 * 23" | 38 | `391`, 4 tokens, stop | `391`, 4 tokens, stop | exact content/usage/finish |
| ocean sentence | 30 | "The ocean breathes in slow, salt-heavy tides, ..." (23 tokens) | "The ocean breathes in slow, salt-heavy rhythms, ..." (21 tokens) | shared 6-token prefix, then diverged |
| 7,041-token repeat | 7,041 | `dog`, 2 tokens, stop | `dog`, 2 tokens, stop | exact content/usage/finish |
| streamed counting | 35 | "1, 2, 3, 4, 5", 12 SSE events | "1, 2, 3, 4, 5", 7 SSE events | content and final usage equal |

This is the first served quality signal against production, and it is a
finding rather than a pass: production's greedy ocean answer took a different
branch after the shared prefix, while the arithmetic and long-prompt answers
matched. The leading explanation is a Class-B production lane the port does
not reproduce (the compiled/native verify and other profile lanes enabled by
`--profile turbo`), not prompt encoding: prompt token counts matched on every
case. Timing fields also differed (cold first-request prefill on Rust
402 ms vs Python 88 ms for 38 tokens; subsequent 30-token prefill Rust 74 ms
vs Python 126 ms; 7,041-token prefill Rust 1,198 ms vs Python 1,230 ms;
decode figures were noisy with both models resident).

Next for this validation: repeat with a warm-up request and the current HEAD
binary, repeat the diverging prompt and bisect production lane switches
(starting with compiled/native verify) to find what moves the greedy branch.
The served comparison is therefore started but not yet complete.

### Warm served repeat (2026-12-28, 23:12 CST)

A second queued run at current HEAD `06ae8df4` added one unrecorded
"Say hello." warm-up request per server and repeated the ocean prompt. The
production and Rust health/plan/bank values still matched. Results are in
[`results/served-ab-warm-20261228.json`](results/served-ab-warm-20261228.json).

- The arithmetic (`391`) and 7,041-token (`dog`) greedy answers matched again
  exactly (content, usage, finish reason).
- The ocean prompt diverged again after the shared "The ocean breathes in
  slow, salt-heavy " prefix: Rust gave the 23-token "tides, swallowing the
  light of a thousand drowned suns." answer and Python the 21-token
  "rhythms, its vastness holding secrets older than language." answer. Each
  server repeated its own answer on the second attempt, so the branch
  difference is deterministic, not sampling noise.
- The streamed counting answer matched ("1, 2, 3, 4, 5"); Rust sent 12 SSE
  events and Python 7.
- Warm timings were close. Arithmetic: prefill 83.7 ms Rust vs 73.6 ms
  Python, decode 24.4 vs 24.6 ms, wall 0.109 vs 0.199 s. Ocean: prefill 75.3
  vs 74.8 ms, decode 275.9 vs 215.1 ms (83.4 vs 97.6 tok/s), wall 0.352 vs
  0.401 s. Long repeat: prefill 1,182.9 vs 1,142.0 ms, decode 23.6 vs
  27.5 ms, wall 1.211 vs 1.430 s. Stream: 0.110 vs 0.273 s. These remain
  two-models-resident measurements, not a quiet single-model benchmark.
- The repeated ocean request restored 29 cached prompt tokens on Rust (the
  bank inferred the session without a session header) and 0 on Python; the
  repeated-prompt prefill difference (14.2 ms vs 74.6 ms) follows from that
  and should be checked as a session-inference parity question of its own.

The served validation now has a reproduced quality finding to chase:
production's greedy branch on the creative prompt differs from the port's
while arithmetic, the long prompt and streaming match. The next step is a
controlled production lane ablation (compiled/native verify first, then the
other turbo-profile kernels) on that prompt, and a repeat after aligning the
port's lane math.


### Production greedy verify scope, one-row HC v3, and the block prefill split (2026-12-29)

The ocean prompt's served divergence was traced with a serialized lane ablation
under `/tmp/mtplx-heavy.lock`. The ablation also exposed two production lanes
the port lacked (the 8-bit one-row hyper-connection read v3) and a prompt
prefill split whose numerics decide the greedy branch.

**The ablation.** Fifteen arms ran one at a time with the live production
Python 3.0 overlay (`PYTHONPATH=~/.mtplx/overlay-hol/pkg`) and its seven
operator exports, the same Qwen4 pack and launch line, and the same two warm-up
requests before `"Write one sentence about the ocean."` (`temperature 0`,
`enable_thinking false`, `max_tokens 48`). Both engines ran block width 8:
Python's response reported `verify_width_counts {"8": 11}`,
`block_draft_width 8`, `drafted_tokens 77`, `accepted_drafts 11`; Rust ran
`--block-width 8`. Python's runtime receipt reported `prefill_native_steps 1/1`,
`draft_native_rounds 11/11` and `verify_native_rounds 8/11`; its AR arm reported
no draft or verify rounds. The aggregate is
[`results/lane-ablation-20261229.json`](results/lane-ablation-20261229.json).

| arm | lane change | branch | tokens |
| --- | --- | --- | ---: |
| `py_turbo_block` | production baseline | "The ocean breathes in slow, salt-heavy rhythms, ..." | 21 |
| `py_turbo_ar` | target-only AR, no verify | "The ocean stretches beyond the horizon ..." | 32 |
| `py_turbo_rowstable_off` | `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` | rhythms | 21 |
| `py_turbo_ple_off` | `MTPLX_PLE_FAST_DECODE=0` | rhythms (different ending) | 28 |
| `py_turbo_qproduct_off` | qproduct + row-stable qproduct off | rhythms | 21 |
| `py_turbo_hc_off` | `MTPLX_QWEN4_HC_VERIFY_READ=0` | rhythms | 21 |
| `py_turbo_qsa_dense_off` | `MTPLX_QSA_DENSE_VERIFY_FUSED=0` | "The ocean stretches beyond the reach of the eye ..." | 43 |
| `py_turbo_moe_off` | `MTPLX_QWEN4_MOE_COALESCED=0` | "The ocean stretches beyond the reach of any map ..." | 28 |
| `py_turbo_relaxed_off` | relaxed draft ties off | rhythms | 21 |
| `py_turbo_lanes_off` | eight production lanes off | "The ocean stretches beyond the reach of the eye ..." | 47 |
| `rs_turbo_block` | port baseline (old scope) | "The ocean breathes in slow, salt-heavy tides, ..." | 23 |
| `rs_turbo_ar` | port AR | "The ocean stretches beyond the edge of sight ..." | 32 |
| `rs_stock_block` | port stable profile, block | "The ocean breathes in slow, salt-heavy tides, ..." | 32 |
| `rs_stock_ar` | port stable profile, AR | "The ocean breathes in slow, salt-heavy tides, ..." | 32 |
| `rs_rowstable_off_block` | greedy row-stable off | "The ocean breathes in slow, salt-heavy tides, ..." | 24 |

- Production's greedy block branch needs both the fused dense QSA verify kernel
  and the coalesced MoE lane; turning either off moves Python to
  "stretches". Turning off row-stable qproduct, HC verify read, relaxed draft
  ties or PLE does not. Those are the lanes outside Python's
  `row_stable_verify` hook: the hook covers `mx.quantized_matmul` only (plus
  the precise attention gate and QSA epilogue tables), so the 8-row dense QSA
  SDPA and grouped MoE kernels run wide.
- Python's greedy verify is not its AR output: AR takes the "stretches" branch
  while block verify takes "rhythms". The port's full `RowStable` mode made
  greedy verify match one-token decode by suppressing those wide lanes, which
  is the wrong target for production parity.

**Isolation arms.** A second run toggled the remaining lanes around the same
prompt:

| arm | configuration | result |
| --- | --- | --- |
| `py_turbo_ar_hc_v3_off` | Python AR, `MTPLX_FUSED_HC_V3=0` | "breathes ... tides, swallowing the light of a thousand drowned suns." (23) |
| `py_turbo_ar_hc_fused_off` | Python AR, v3 and fused HC reads off | same 23-token tides answer |
| `py_turbo_block_hc_v3_off` | Python block, v3 off | rhythms (21) |
| `py_turbo_block_native_off` | Python block, `MTPLX_NATIVE_ENGINE=0` | rhythms (21); draft and verify native rounds 0/11, prefill custom-kernel coverage still 1/1 |
| `py_turbo_block_chunk29` | Python block, prefill chunk 29 | "The ocean stretches beyond the farthest line of sight ..." (22) |
| `rs_turbo_block_pv` | production verify scope, v3 on, whole-prompt prefill | tides (31), 17 verify calls, 119 drafts |
| `rs_turbo_block_v3_off` | production verify scope, v3 off, whole-prompt prefill | same tides (31) |
| `rs_turbo_block_prefill_off` | production verify scope, v3 on, prompt-minus-last split | tides (32), 98 drafts |
| `rs_turbo_block_v3_prefill_off` | production verify scope, v3 off, prompt-minus-last split | **rhythms (21), identical to Python**; 77 drafts, 11 verify calls |
| `rs_turbo_block_old_verify` | full row-stable verify, v3 off, prompt-minus-last split | tides (23) |
| `rs_turbo_ar_v3` | Rust AR, v3 on | "stretches beyond the edge of sight ..." (48, length) |
| `rs_turbo_ar_v3_off` | Rust AR, v3 off | "stretches beyond the edge of sight ..." (32, stop) |

Two things follow. First, v3 is what moves Python's AR onto the "stretches"
branch; without it Python AR gives the same 23-token tides answer as Rust's old
block output. Rust AR reaches "stretches" even without v3, so another AR lane
still differs; with v3 on it reaches the branch but not Python's continuation
("horizon" against "edge of sight"). Second, the block branch depends on the
prompt prefill split: forcing Python to chunk the 30-token prompt as 29 + 1
flips its default rhythms answer to "stretches". The port's whole-prompt
prefill did not match Python's 30-row prefill; its old prompt-minus-last split
with v3 disabled for the one-row finish does, and that is the configuration
kept for the served block path.

**The changes.**

- `mtplx_mlx::QuantizedRowStable` is a narrower guard: quantized projections
  stay row-stable (qproduct for 2 to 16 rows, else qmv, with the one-row
  fallback), while dense projections, attention, QSA dense, HC and MoE keep
  free rows. `MTPLX_RS_PRODUCTION_VERIFY=1` (set by `--profile turbo`) makes
  greedy `VerifyRows::OneRow` rounds enter it together with `FreeRows`;
  `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` keeps the free rows and drops the
  quantized guard, as Python's switch does. The full `RowStable` mode remains
  for non-turbo profiles and for `MTPLX_RS_PRODUCTION_VERIFY=0`.
- `mtplx_qwen4::hc_v3` ports production 3.0's `hyper_connection_v3` kernels
  verbatim (`hc_v3/r1.metal`, `r2.metal`, `r1_pending.metal`), quantizes the
  same `[down; inject]` and `up` packs through the existing 8-bit pack
  quantizer, and serves one-row reads and pending writes before the stream
  lanes. On M3 and later it launches 1024-thread groups and on earlier GPUs
  512, matching production 3.0. `MTPLX_FUSED_HC_V3=1` (set by `--profile
  turbo`) turns it on. `rust/tools/parity/hc_v3_ref.py` writes
  `hc-v3-ref.json` from production 3.0; `hc_v3::tests::v3_outputs_equal_productions_bits`
  matches both plain and pending outputs bit for bit.
  `mtplx_qwen4::HcV3Suspend` keeps the v3 read off for the block drafter's
  one-row prefill finish, a stand-in for a row of production's wide prefill,
  where the one-row v3 lane never applies.
- `MTPLX_RS_BLOCK_PREFILL_ALL=1` prefills the whole prompt for block lanes and
  takes the first token from the final prefill row's logits. It remains an
  opt-in experiment, off by default: the port's whole-prompt prefill did not
  reproduce production's block branch, while the prompt-minus-last split (with
  the one-row finish's v3 read suspended) did. Restored sessions keep the old
  split.
- `--profile turbo` sets production verify scope and v3 only when the operator
  has not set them; a CLI test pins the profile's defaults and pins block
  prefill all off.

**Validation.** With the final configuration, the cold 30-token ocean request
returned Python's exact 21-token answer and the arithmetic `"17 * 23"` request
returned `"391"` on both servers. The block path's draft counts matched
Python's (77) and it took 11 verify calls. Still divergent: the 35-token
autumn prompt after the shared "...revealing" prefix (Python stopped at 45
tokens; Rust reached 48), a 3,523-token repeated prompt from the first
generated token, and target-only AR after the shared "The ocean stretches
beyond" prefix (Python " the horizon" against Rust " the edge of sight").
The autumn and long-prompt differences are expected to be further
lane/numerics gaps, not prompt encoding: prompt token counts matched (35 and
3,523).

**Still open.** Python's block drafter at widths above four routes its 4-bit
draft scoring through `nax_q4_matmul`, which the port does not have; it is
draft-only (target verify keeps the original head). The native replay executor
and compiled GDN are still not ported; the v3 routes are not on the
block-drafter verify. AR lane-by-lane parity and long-context prefill
selection remain open after those probes. The port's full row-stable greedy
verify remains available with `MTPLX_RS_PRODUCTION_VERIFY=0` for the port's
one-token-identity quality mode.


### NAX Q4 draft scoring, lazy HC v3, and the production-switch audit (2026-12-29)

The live production service runs block width 8. At that width Python scores
the block drafter's 4-bit projections through `nax_q4_matmul`: the compact
65,536-row draft head (`N=65536, K=2048`, 4-bit/g64, requantized from the
target 8-bit head by FR-Spec), the fused gate/up projection (`N=12288,
K=2048`) and the down projection (`N=2048, K=6144`), plus the drafter's `fc`
(`N=2048, K=10240`) and fused KV (`N=512, K=2048`) projections once their
widths pass the M5 fence. The port had none of this lane, so its draft
proposals came from MLX's scalar `qmm4` path and differed from production's
bits even where the target answer agreed. This batch ports the lane and
records the full production-switch audit that followed.

**The port.** `mtplx_mlx::nax_q4` is production 3.0's `nax_verify_qmm.py`:
the same Metal 4 MPP `matmul2d` source generated per geometry, the same
production headers byte for byte (`nax_q4/*.h.metal`), `_select_q4_tile` for
the M5/M6 tile families (including narrow 8x16 tiles and split-K), the
split-K reduction, and the environment fences (`MTPLX_NAX_VERIFY_QMM`,
`MTPLX_NAX_VERIFY_MIN_ROWS`, `MTPLX_NAX_VERIFY_MIN_N`,
`MTPLX_NAX_NARROW_TILES`, `MTPLX_NAX_Q4_DUAL_DIE_TILE`,
`MTPLX_NAX_Q4_NONTEMPORAL`). `drafter_wins` reproduces Python's
`drafter_nax_q4_wins` fence, and `NaxQ4Draft` is the counterpart of
`_quantized_linear_call`: the block drafter holds it while it proposes
(`Model::block_score`) and while it observes the taps (`BlockDrafter::observe`),
so the drafter's projections and draft head take the NAX route while target
prefill, target verify and MTP decode keep their own lanes. On this
`applegpu_g17s` (40 cores, no narrow tiles), `_select_q4_tile` returns
`(bm=8, 4x32, split_k=1)` for every width-5..8 draft shape, with `bm=16` at
M=9..16; the non-split-K path is what serves production here.

| real width-8 draft shape (M=7) | N x K | wins at M=7 | route |
| --- | ---: | --- | --- |
| compact draft head | 65,536 x 2,048 | yes (M>=5) | `nax_q4_matmul`, `nt_sp` |
| fused gate/up | 12,288 x 2,048 | yes (M>=5) | `nax_q4_matmul`, `ca_sp` |
| down projection | 2,048 x 6,144 | yes (M>=6) | `nax_q4_matmul`, `ca_sp` |
| `fc` (observe) | 2,048 x 10,240 | yes (M>=6) | `nax_q4_matmul`, `ca_sp` |
| fused KV (observe) | 512 x 2,048 | yes (M>=7) | `nax_q4_matmul`, `ca_sp` |
| fused QKV | 2,560 x 2,048 | no | MLX `qmm4` |
| Q/K/V separate, O, gate/up separate | 256..2,048 x 2,048 | no | MLX `qmm4` |

The target model has no 4-bit affine modules (421 8-bit affine, 101 4-bit
`lut4_lm`), so `nax_q4` is draft-only on this pack, exactly as in production.
The fixture's routing section records every projection and both the compact
and full-vocab head paths.

**Reference fixture and tests.** `nax_q4_ref.py` writes
[`nax-q4-ref.json`](nax-q4-ref.json): 106 production cases, 23 kernel
variants, deterministic integer-derived inputs, input/output digests,
geometry, launch grid/template args and the route table. Two consecutive runs
produce the same JSON (sha256 `9f88ff8c...`). Rust tests in `nax_q4.rs`
cover:

- the generated Metal source's SHA-256 against Python's generator for ten
  geometries (base bf16/fp16, no K-spread, split-K 4, multi-M, single
  simdgroup, narrow 4x16/8x16, narrow split-K 4/8);
- direct numerics against production on bf16, fp16, group 32/64, N tails,
  forced nontemporal loads, split-K reduction, single-simdgroup and M>16;
- production fixture hashes for the real compact-head, gate/up, down, `fc`
  and fused-KV shapes, generated from the fixture's own inputs.

All seven `nax_q4` tests pass, including the narrow 8x16 tile, split-K 4/8, scalar reduction, and full-vocab `nt_ls` variants. The Python route table also confirms that the
port's `drafter_wins` / `supported` predicates reproduce the effective route
for the real drafter and draft-head shapes.

**Lazy HC v3.** The 8-bit one-row hyper-connection pack was previously built
at load for all 40 layers even in block mode, where the one-row prefill finish
is suspended and the pack is unused. It is now built on the first unsuspended
one-row read (`GatedResidual::v3_pack`), which for AR happens during the
startup warm-up and for block mode never happens: multi-row prefill/verify
reads and the suspended block finish do not build it. This removes the eager
pack construction and its ~180 MB from block starts. The served block
v3-on/off and AR warm-up measurement is still pending; the code path is pinned
by `GatedResidual::v3_serves` (one row, unsuspended) rather than by a new
served timing.

**QSA rows-gather gate and floor.** The rows-gather lane was gated only by
`!RowStable::active()` and a 4,096-token floor. Under the production verify
scope (`FreeRows` + quantized-only row stability), `RowStable` is no longer
the verify marker, so a short final prefill chunk at long context could take
the verify-only lane, and an in-between context (2,048..4,095) stayed on the
dense mask where production already gathers. It is now verify-only
(`FreeRows::active()`) with production's 2,048 floor. This does not change
short prompts; the long-context geometry arm that validates it still needs a
quiet lock slot.

**Served validation status.** A served A/B of the new binary (block NAX
on/off, block HC v3 on/off, AR HC v3 on/off, and the 3,523-token geometry
arms) was queued on `/tmp/mtplx-heavy.lock`, but the lock stayed with another
session's multi-arm Nemo benchmark for the rest of this session. The one arm
that started before a runner bookkeeping error reported `load_seconds 2.998`
and RSS 24.3 GB; that sample predates the one-row gating fix and is not a
controlled measurement. The kernel/source/fixture tests above and the earlier
served runs are the performance evidence in this batch; the new served A/B
and long-context geometry arm remain to be run before claiming production
performance for this binary.

**Production-switch audit and lane scopes.** Three read-only scopes and a
full readiness audit are recorded in
[`results/production-readiness-audit-20261229.md`](results/production-readiness-audit-20261229.md),
[`results/lane-scope-compiled-gdn-20261229.md`](results/lane-scope-compiled-gdn-20261229.md),
[`results/lane-scope-native-replay-20261229.md`](results/lane-scope-native-replay-20261229.md)
and [`results/lane-scope-qsa-prefill-20261229.md`](results/lane-scope-qsa-prefill-20261229.md).
Their main conclusions supersede parts of the older "Still open" checklist:

- **Closed/non-blocking now:** the hybrid tool-prompt contract is
  behaviourally closed for the live Qwen4 path (the clean-room encoder returns
  the native XML prompt before the shared contract injection; six tool cases
  are token-exact). Memory planner, guard, pressure telemetry, prefix
  restore, per-session cap, 512-token minimum, mode/depth switching,
  capability shape and health request counters are already ported. The v3
  routes are not on the production block-drafter verify and should not be
  ported for that target.
- **Top blockers, in order:** (1) Python's in-generation memory admission
  stack (growth pricing, eight-step reclamation ladder, per-chunk
  `_PrefillSystemGuard`, answer-room pricing, queued/postcommit abort,
  `allow_swap` admission bypass, prompt-scoring admission) is missing; this is
  the main safety gap at the live 262,144-token window and 48 GiB bank.
  (2) No 262,144-token long-context validation; the longest recorded cases
  are 4K/8K/22K. Production also grants a 4,096-row wide prefill chunk per
  request, while Rust's default is 2,048 and it has no wide grant/width
  steps; production's V3 QSA index selector is unported also.
  (3) Production answer parity is not established: autumn short, the
  3,523-token repeat and target-only AR remain divergent (the NAX port
  addresses draft scoring, not target-verify numerics). (4) Agent
  request-policy contracts and transcript canonicalization are not ported
  (no-tools/post-tool answer contracts, simple-chitchat history dropping,
  aborted-turn removal, OpenCode preamble stripping). (5) `response_format`
  constrained decoding is not ported; a JSON format is now rejected with an
  explicit 400 (the audit found it was previously ignored and returned
  unconstrained text with HTTP 200), but full grammar support remains open.
  (6) Draft-width policy,
  draft-head flags/receipts and the remaining production draft lanes are
  still open; `nax_q4` itself is now ported. (7) Remaining turbo lanes for
  AR/MTP/prefill (compiled GDN, compiled verify, fixed-M4, paged attention,
  fused GDN pieces) and the native replay executor are not ported; they are
  performance/coverage work, not current block-verify correctness. (8)
  Session-bank SSD migration/Python-store reuse and short-prefix admission
  are absent. (9) The operational cutover is not prepared: the live launchd
  plist invokes the Python wrapper with short flags; swapping in `mtplx-rs`
  without the full production line would drop drafting/turbo/SSD and listen
  on the wrong default port. (10) AIME server endpoints and diagnostics
  parity remain open.
- **Compiled GDN:** Python's lane is whole-decoder-layer compiled runs
  (`MTPLX_COMPILED_GDN` and `MTPLX_QWEN4EXP_COMPILE` are aliases), not a GDN
  kernel; the Rust analog is bit-exact launch replay, which is currently
  slower and off. It is not a switch blocker; run the two missing
  production-default ablations before deciding.
- **Native replay:** Python's executor is a Metal-launch recorder/replayer
  around MLX, bit-checked, worth ~0.4–0.6 ms/token on block-8; the Rust bridge
  and whole-verify paths are bit-identical but slower because launch-ahead
  already hides graph build. It is optional for correctness and telemetry,
  and should not be ported now without a new performance design.
- **Long-context QSA:** Python production prefills the 3,523-token prompt in
  one 4,096-token-granted adapter chunk (receipt `prefill_total_steps=1`),
  uses rows-gather verify from 2,048 tokens, and defaults `MTPLX_V3_QSA_INDEX=1`
  at 2,052..4,095-token dense prefill. Rust previously did 2,048 + 1,474 +
  one-row finish, kept rows-gather at a 4,096 floor (now 2,048 and
  verify-only), and runs its eager selector instead of V3. The single
  highest-value geometry arm is Rust turbo with `--prefill-chunk-tokens 4096`
  (with and without `MTPLX_RS_BLOCK_PREFILL_ALL=1`) against the Python
  baseline on the 3,523-token prompt; the 35-token autumn divergence is not
  a QSA issue.

**Still open.** The full ranked list is in the audit; the immediate order for
a safe switch is memory admission + 262K validation, then quality parity
(autumn/long/AR and a production-matching oracle), agent contracts and
`response_format`, draft-width/receipt work, remaining turbo lanes as
needed, and finally the operational cutover with a fresh full workspace test
run. The `nax_q4_matmul` item in the preceding batch is closed by this batch;
the draft-only nature of that lane is unchanged.

> This batch supersedes the open items at the end of the preceding batch
> wherever it lands them; the open list below is the current one.

### Production transition wave: admission, request surface, draft parity, long context, replay, GDN, bank, AIME and cutover (2026-12-29)

This batch implements the remaining production-transition workstreams in
parallel and records what is still open. Each workstream was built and tested
independently, then integrated; the full test matrix is below.

**Memory admission.** Python's in-generation admission stack is now ported:
engine-side growth/scratch/QSA/answer-room pricing, the reclamation ladder,
`PrefillGuard` state machine, queued and postcommit abort verdicts,
`allow_swap` bypass and prompt-scoring admission
(`mtplx-engine/src/admission.rs`, `mtplx-server/src/admission/{stack,live}.rs`).
It is wired into chat/completions (including Responses and Messages through
`chat::start`), clamps the answer token cap, carries the chosen prefill width,
and the engine checks queued requests and per-chunk prefill guards before
scheduler steps, mapping trips to structured 507s (`failure.rs`). Tests:
engine `admission::` 25 passed, server `admission::` 23 passed, `failure::` 10
passed, chat route tests 8 passed, contract 10 passed. Remaining: the guard
progress callback is not wired, streaming-company wait is a bounded synchronous
poll, and several bank reclamation moves (queued persistence, move-to-SSD,
whole-conversation/idle-vision release) remain approximations of Python's
ladder.

**Agent request contracts and constrained decoding.** The live default agent
policy is ported in `agent_policy.rs`: no-tools direct-reply contract,
post-tool answer contract, simple-chitchat history dropping, aborted-turn
removal, OpenCode preamble stripping, user-retry pollution canonicalization,
and deferred-tool filtering. A 40-shape fixture generated from the Python
overlay matches post-policy messages, prompt tools, flags and Qwen4 prompt
token IDs exactly. `response_format` is now enforced by a real constrained
decoder (`mtplx-api/src/constrained.rs`, `mtplx-engine/src/constrained.rs`):
`json_object` and a practical `json_schema` subset, per-token ByteLevel masks,
sampler integration, and Qwen `<think>` prelude handling. Constrained requests
are pinned to the one-token AR lane so speculation cannot bypass masks; MTP and
block speculation remain unconstrained-bypassed by design. Tests: API 123
passed, engine constrained 13 + sampling 10 passed. Remaining: schema subset
limits (no `anyOf`/numeric bounds/patterns/recursive refs), no constrained
speculative lanes, `response_format + logprobs` is a clear 400, and legacy
opt-in agent compaction/steering is not ported.

**Draft-width policy, draft-head flags and receipts.** `--draft-lm-head-bits`,
`--draft-lm-head-group-size` and `--draft-lm-head-mode` are wired into actual
head selection (4/8-bit, g64, affine) and unsupported layouts are refused.
Turbo defaults to production FRSPEC (builtin 64k, 4-bit), fixed width 8 for
greedy with the existing sampled depth controller armed (candidates [4, 8]);
`adaptive_block_width` remains an explicit pin. `/health`, engine status and
settings now carry `draft_lm_head`, identity, formats, norm repairs, candidates
and last verify widths. Tests: qwen4 draft 14 passed (2 ignored),
production-pack ignored digest tests passed, CLI production flags 6 passed, CLI
172 passed, engine handle 15 passed, server settings 6 and info 9 passed.
Remaining: the port's identity digest uses its own byte convention (not live
Python's `dc350fd786120c26`), and only the 4/8-bit affine layouts are served.

**Shared-expert fusion, autumn parity, and the long prompt.** Python's
production layout fuses the shared gate/up into one 1,024-row affine
projection and keeps the router separate; MLX's affine `quantized_matmul` is
width-dependent for rows 33..511, so the fused projection rounds differently
from the port's old two 512-row projections. `SparseMoe::load` now builds
Python's layout (`join_shared_gate_up`; `shared_halves` for the grouped lane),
pinned by `fused-gateup-prefill-ref.json` and 14 `moe::tests`. On the 12:48
binary (`/tmp/mtplx-rs-answer-parity-gdn`, sha256 `a881a50f…`) served turbo
matches production exactly on ocean (21), arithmetic (`391`) and the 35-token
autumn prompt (45, the full string); the earlier 12:19 binary matched the same
three. `rs_block_all` (whole-prompt prefill) breaks ocean/autumn, so the split
is retained. On the 12:48 binary `MTPLX_FUSED_GATE_UP=0` moves ocean
(21 → 36) but leaves autumn identical, so the served autumn answer is not
sensitive to that switch alone; the shared layout is production's layout, but
the exact contribution of the shared projection versus the batch's other
prefill lanes is not isolated. For the 3,523-token prompt the fold is inert in
both engines (`rs_block_fold_on`, `py_block_fold_off`), Python's gate/up/down
tile switches are inert for `lut4_lm`, WY-NAX is on without fallback
(`rs_block_trace`), and the remaining gap is Python's fused routed gate/up
(paired) numerics against the port's bit-inert pairing — the README's known
unresolved `PAIR` numerics (`results/fused-gate-20261224-attributed.json`),
plus possible HC wide-read and rows-gather bit differences. See
`results/answer-parity-20261229.md` for per-arm results and binary provenance.

**Long-context wide prefill and V3 QSA.** Production's wide-prefill policy is
ported in `mtplx-bank/src/spans.rs` and engine `Engine::wide_prefill`: profile
`turbo` grants 4,096-row chunks for prompts over 2,048 with a memory-aware
itemized bill, and cold block lanes receiving a wide grant prefill the whole
prompt; `--prefill-chunk-tokens` still pins a width. `MTPLX_V3_QSA_INDEX` is
now recognized (default on) and V3 rows-gather token lists use ascending block
order; four V3 fixture cases pin block sets against the FP32 oracle and
`row_tokens`/`dense_mask` digests. Tests: bank spans 16 passed, qwen4 V3 4
passed, engine wide grant 1 passed. Remaining: full V3 Metal score/top-k
kernels are not ported (Rust uses its eager/oracle selection), wide-request
checkpoints still use the base width for restore, and a 262,144-token served
validation has not run.

**Native replay executor.** `mtplx-replay` now supports uniquely-owned donated
inputs and output aliasing, clobber-aware site proof/fallback, native
submit/collect/give-up/in-flight APIs and stats, and a preferred native path.
The fixed-capacity dense verify bank was raised from 256 to the production
1,024-row bucket, greedy block verify is admitted under whole-verify +
production verify, and whole-verify `Kind` includes quantized row-stability.
Tests: replay builder 13 and replay 13 passed. Remaining: no measured served
win yet; rows-gather fixed bank, a block-drafter propose site and async
cross-round submit/collect pipelining are not implemented, and the lane stays
off by default.

**Compiled GDN.** Actual shaped `mx.compile` whole-run compilation is
implemented (`qwen4/src/compiled_gdn.rs`): maximal contiguous non-PLE linear
runs (Qwen4: 11 runs/29 layers; Flash-Next: 13/35), Python env aliases at load,
S/B/capture envelope, first-call bit-exact proof and eager fallback, and a
report. It proved bit-exact on real 4-layer Qwen4 slices (including capture,
S=4, B=2, HC v3 on). The lane is off by default; no full-pack served benchmark
has been recorded, so it remains opt-in rather than a production default.
Tests: 6 compiled-GDN tests passed, 2 ignored real-pack tests.

**Fused one-row GDN decode and AR.** Python's `gdn_step_fused` one-row decode
kernel is ported (`gdn_step_fused.rs` + `gdn_step_fused/step.metal`) and
served at S=1/B=1 when a state exists and capture is off; the block one-row
finish suspends it (`GdnStepFusedSuspend`) so short block prefill keeps the
stock-exact bits. `gdn_step_fused` fixture/test passes and the existing GDN
tests (16) pass. On the 12:48 binary the lane moved target-only AR from the
48-token "edge of sight" answer to a 39-token "breathes … tides … darkness"
answer (`rs_ar_gdn_step_off` restores "edge of sight"), but AR still does not
reach Python's 32-token "horizon" (autumn 45 against Python's 43). Fold is
inert for AR too (`py_ar_fold_off` keeps "horizon"; `rs_ar_fold_on` equals
turbo), and GDN/attention glue-off are inert. The leading unported AR lanes
are fused QSA QKV (`MTPLX_FUSED_QSA_QKV`; Python `=0` moves to 23 tokens "edge
of every map ever drawn"), fused GDN conv-norm, PLE production bits
(`rs_ar_ple_prod_off` moves Rust to 21 tokens), MoE pairing/coalesced and the
context-dependent grouped-MoE gate table. Python's fused GDN input projection
(`MTPLX_FUSED_GDN_INPROJ`) was implemented as an opt-in lane
(`Projections::forward_joined`; commits `56842f76`, `066daf56`) and probed:
with it on in turbo, block ocean/autumn/long regressed (48/43/"meditative")
and AR moved to a 23-token "edge of every map ever drawn" answer; with
`MTPLX_FUSED_GDN_INPROJ=0` the same binary reproduced the `gdn` outputs
exactly, and the reverted turbo default (`gdnin2`) matches `gdn`. It is
therefore opt-in/default off and not a parity fix; its negative result also
shows Rust's joined in-proj qmm does not reproduce Python's fused `_projection`
numerics at these widths. Python's block control (`py_block_inproj_off`) moves
ocean 21 → 28, leaves autumn 45, and moves the long answer ("…reads like a
mantra, a tide coming in and receding"), so Python's block prefill does use
the fused in-proj; the gap is Rust's joined path. With the lane on, whole-prompt
`rs_block_all` restores autumn 45 but still gives ocean 48; a same-M
single-layer Python-vs-Rust fixture of the fused projection is the next
diagnostic.

**Session-bank SSD migration.** `mtplx-bank/src/python` reads and validates
Python's `manifest.sqlite` + `payload.json` + blobs format 3, converts Qwen4
checkpoints/rings/MTP history into Rust's store, and ships
`mtplx-python-import` plus a migration runbook. A read-only dry run of the live
101 GB store validates 106/108 entries (two windowed MTP heads skipped; 0
invalid); a 725-token live entry imported and round-tripped. The short-prompt
prompt-prefix-commit admission rule is implemented in `mtplx-bank/src/admission`
and engine `ssd.rs`. Tests: bank 88 unit + 14 importer tests passed, engine SSD
4 passed. Remaining: not route-wired (handle.rs still keeps only its existing
policy), windowed MTP heads/draft rings cannot be represented, and no
model-backed restore test has run.

**AIME server endpoints and diagnostics.** Nine AIME routes are registered
(`start`, `active`, `history`, `{run_id}`, `pause`, `resume`, `skip`, `cancel`,
`stream`) with a state machine, JSONL persistence under
`~/.mtplx/benchmarks/aime`, SSE replay/keep-alive and in-process runner.
`/health`, `/snapshot` and `/metrics` now publish partial runtime receipts,
round counters, the Rust profile env subset, `ngram_prewarm` as lazy mmap,
vLLM/paged fields, smart-fan flattening, AIME env fields and truthful
capability/diagnostic blocks. Tests: AIME 12, diagnostics 9, new info/route
tests passed; full server lib 250 passed. Remaining: no process isolation or
parent-runtime release, no C6 native counters, profile_env is a subset, and
paged KV/startup ngram prewarm are not implemented.

**Operational cutover.** `rust/deploy/com.mtplx.rust-serve.plist.template`
contains the full production launch line for a Rust service (port 8003, turbo,
both drafters, SSDs, sampler/reasoning/tool settings) and
`rust/deploy/README.md` documents rehearsal, verification and rollback.
`mtplx-rs status/stop` discovery now probes 8003 alongside 8091/8000/18083/18085.
Tests: CLI 172 passed, discovery 10 and stop 15 passed. The live Python plist
and store were not modified.

**Integrated verification.** `cargo check --locked --workspace --all-targets`
passes; `mtplx-mlx` 103 passed (1 ignored); `mtplx-api` 123; `mtplx-engine`
168 passed (12 ignored); `mtplx-server` 250 + contract 10; `mtplx-bank` 88 + 14
importer; `mtplx-replay` 13 + 13; `mtplx-cli` 172; `mtplx-qwen4` 245 passed
with the same 9 pre-existing MLX `utils.h` Metal-source failures (15 ignored).
The shared release binary builds from this tree. After the opt-in fused GDN
in-proj lane, `cargo check --locked --workspace --all-targets` passes and the
targeted suites are green: `mtplx-qwen4` `gdn::tests` 19 passed (2 ignored),
`glue::tests` 6, `gdn_step_fused` 1, `mtplx-cli` `production_flags` 6 + full
CLI 172, `mtplx-server` `diagnostics::tests` 9 + full lib 250. The release
binary was rebuilt after reverting the lane's turbo default (`gdnin2`).

**Still open / residual.** 262,144-token served validation; full V3 QSA kernel
port and wide-request bank/restore grid; long-prompt parity (remaining gap is
Python's fused routed gate/up `PAIR` numerics, plus possible HC wide-read and
rows-gather bits; fold, tile switches and WY-NAX fallback are ruled out) and AR
parity (fused one-row GDN step active and necessary but not sufficient; fused
GDN in-proj implemented opt-in and ruled out as a parity fix — Rust's joined
qmm does not reproduce Python's fused `_projection` bits, with a row-count/split
interaction still to pin down in a same-M single-layer fixture; fused QSA QKV,
fused GDN conv-norm, PLE production bits, MoE pairing/coalesced and the
context-dependent grouped-MoE gate table remain unported); the autumn
shared-fusion attribution is not isolated from the other batch prefill lanes,
though the current binary matches; opt-in compiled GDN and native replay
full-pack performance; AIME process isolation; session-bank route wiring and
windowed-head/ring support; admission's guard progress callback and some bank
reclamation moves; draft-head cross-language identity;
and the non-default specialized lanes (S-Mode, paged-KV, MTP cohorts,
non-serial batching).
