# Parity tools for the Rust port

The Rust port is checked against the Python MTPLX runtime at temperature 0: same
pack, same prompts, same MLX release (0.32.2). The tools here record what Python
does and compare the Rust port with it.

| File | What it is |
|---|---|
| `cases.json` | The chat cases. All ten are encoded; the three marked `"model": true` are also decoded. |
| `encode-ref.json` | Prompt ids from Python's `encode_qwen4_chat` for every case, used by `cargo test -p mtplx-pack`. |
| `reference.py` | Runs the Python runtime on the cases: prompt ids, greedy tokens, and optionally a top-5 logit trace and per-layer dumps. |
| `stock.env` | Turns off the Python runtime's kernel lanes, so it runs the plain MLX graph the Rust port mirrors (the *stock arm*). |
| `slice_pack.py` | Cuts a pack to its first N decoder layers, for runs that fit beside a production engine. |
| `compare_dumps.py` | Compares per-forward layer dumps of the two runtimes, array by array. |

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
   cd rust
   cargo build --release -p mtplx-cli
   ./target/release/mtplx-rs parity --pack "$P" --reference "$O/py-stock.json" \
       --out "$O/rs.json" --max-tokens 128 --trace
   ./target/release/mtplx-rs compare --reference "$O/py-stock.json" --candidate "$O/rs.json"
   ./target/release/mtplx-rs compare --reference "$O/py-default.json" --candidate "$O/rs.json"
   ```

`compare` prints, per case, whether the token ids are identical and, if not, the
first divergent step, both runtimes' picks and the reference's top-1/top-2 margin
there. A divergence at a near-tie (a margin well under 0.1) points at accumulated
rounding; one at a wide margin points at a defect.

Both processes must see the same `MLX_ENABLE_TF32` (unset in both is fine): it
changes every f32 matmul, quantized matmul and SDPA result on M5.

## Finding where two runs part

Record per-layer dumps of the first forwards of one case on both sides, then
compare them:

```bash
# Python (stock arm)
... reference.py ... --dump-dir "$O/py-dump" --dump-case single-user --dump-forwards 4
# Rust
./target/release/mtplx-rs parity ... --dump-dir "$O/rs-dump" --dump-case single-user --dump-forwards 4
python rust/tools/parity/compare_dumps.py "$O/py-dump" "$O/rs-dump"
```

Each `forward_NNN.safetensors` holds `input_ids`, `layer_in_0`, every
`layer_NN` output (`[B, S, hc * hidden]`) and the last row of the logits. The
first array that is not `exact` is the layer to read.

A full-model dump needs the full model loaded twice over the session. To dump
layer by layer on less memory, slice the pack and run the same steps on the slice:

```bash
python rust/tools/parity/slice_pack.py --pack "$P" --layers 4 --out "$O/pack-l4"
```
