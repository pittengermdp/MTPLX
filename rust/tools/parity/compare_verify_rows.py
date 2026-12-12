"""Compare the rows of one verify forward with the one-token forwards of the same tokens.

    python compare_verify_rows.py <verify forward> <one-token forward>...

The verify forward is a ``forward_NNN.safetensors`` dump of a speculative run
(``--mtp-depth`` or ``--block-width``); the one-token forwards, one per verify
row in order, come from a one-token run of the same case dumped with enough
``--dump-forwards``. Row ``r`` is comparable when the one-token run fed the same
token at the same position, that is while the drafts before it held; the script
checks the token. For each row it prints the first probe, in forward order, that
differs from the one-token forward, how many probes differ, and the largest
logit difference. Each row's probes come from the dump's ``[B, S, ...]`` arrays
at ``S = r``; ``logits_rows`` holds every row of the verify's logits.
"""

from __future__ import annotations

import re
import sys

#: The probes inside a layer, in the order the layer computes them.
_SUB_PROBES = (
    "mixer_in",
    "mixer",
    "moe_in",
    "router",
    "inds",
    "routed",
    "shared_mlp",
    "shared_gate",
    "moe",
)


def _keys_in_order(dump: dict) -> list[str]:
    layers = sorted(
        {int(match.group(1)) for key in dump for match in [re.match(r"layer_(\d+)", key)] if match}
    )
    keys = ["layer_in_0"]
    for layer in layers:
        keys += [f"layer_{layer:02d}.{probe}" for probe in _SUB_PROBES]
        keys.append(f"layer_{layer:02d}")
    return keys


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    import mlx.core as mx

    verify = mx.load(sys.argv[1])
    ids = verify["input_ids"].reshape(-1).tolist()
    worst = 0
    for row, path in enumerate(sys.argv[2:]):
        one = mx.load(path)
        fed = one["input_ids"].reshape(-1).tolist()
        if fed != [ids[row]]:
            print(f"row {row}: {path} fed {fed}, the verify row {ids[row]}; not comparable")
            worst = max(worst, 2)
            continue
        first, differing = None, 0
        for key in _keys_in_order(verify):
            if key not in verify or key not in one:
                continue
            x, y = verify[key][:, row : row + 1], one[key]
            if x.shape != y.shape:
                print(f"row {row} {key}: shape {tuple(x.shape)} vs {tuple(y.shape)}")
                worst = max(worst, 2)
                continue
            if mx.array_equal(x, y).item():
                continue
            differing += 1
            if first is None:
                gap = mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item()
                share = mx.mean((x != y).astype(mx.float32)).item()
                first = f"{key} (max|d| {gap:.3g}, {share:.1%} of elements)"
        logits = "n/a"
        if "logits_rows" in verify and "logits" in one:
            gap = mx.abs(
                verify["logits_rows"][row].astype(mx.float32) - one["logits"].astype(mx.float32)
            )
            logits = f"{mx.max(gap).item():.4g}"
        verdict = "exact" if first is None else f"first differs at {first}"
        print(f"row {row} token {ids[row]}: {verdict}; {differing} probes differ; logits max|d| {logits}")
        worst = max(worst, int(first is not None))
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
