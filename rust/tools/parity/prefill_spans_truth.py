"""Python's prefill chunk spans, as the fixture `mtplx-engine`'s span rule is tested against.

For each knob setting below, this resolves the width the way `mtplx/generation.py` does
(`_prefill_chunk_size`, `_prefill_chunk_env_is_pinned`, `_explicit_prefill_chunk_cap`,
`_prefill_tail_coalesce_enabled`) and cuts each token count with
`_build_prefill_chunk_spans(..., check_headroom=False)`, the plan with memory to spare.
The fixture holds the span lengths; spans are contiguous from 0.

Run it with the runtime venv, in a clean environment, from the repository root:

    env -i HOME=$HOME PATH=/usr/bin:/bin \\
      "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -I \\
      rust/tools/parity/prefill_spans_truth.py \\
      --out rust/crates/mtplx-engine/src/prefill_spans_cases.json

A width under 1 (`0`, `-5`) clamps to 1 row and cuts every token alone; the Rust tests
check that on small counts, since its spans would fill the fixture.

A knob setting that leaves `MTPLX_PREFILL_CHUNK_SIZE` unset is not here: Python then
takes a RAM-aware width, and the port resolves unset like the production profile's `auto`.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

KNOBS = (
    "MTPLX_PREFILL_CHUNK_SIZE",
    "MTPLX_PREFILL_CHUNK_SIZE_DENSE",
    "MTPLX_PREFILL_CHUNK_SIZE_REPAGE",
    "MTPLX_PREFILL_TAIL_COALESCE",
)
PROFILE = {
    "MTPLX_PREFILL_CHUNK_SIZE": "auto",
    "MTPLX_PREFILL_CHUNK_SIZE_DENSE": "2048",
    "MTPLX_PREFILL_CHUNK_SIZE_REPAGE": "2048",
}
CASES = (
    ("profile_auto", PROFILE),
    ("pinned_2048", {"MTPLX_PREFILL_CHUNK_SIZE": "2048"}),
    ("coalesce_off", {**PROFILE, "MTPLX_PREFILL_TAIL_COALESCE": "off"}),
    ("coalesce_false", {**PROFILE, "MTPLX_PREFILL_TAIL_COALESCE": " False "}),
    ("coalesce_on", {**PROFILE, "MTPLX_PREFILL_TAIL_COALESCE": "1"}),
    ("pinned_4096", {"MTPLX_PREFILL_CHUNK_SIZE": "4096"}),
    ("layout_4096", {**PROFILE, "MTPLX_PREFILL_CHUNK_SIZE_DENSE": "4096",
                     "MTPLX_PREFILL_CHUNK_SIZE_REPAGE": "4096"}),
    ("pinned_1024", {"MTPLX_PREFILL_CHUNK_SIZE": "1024"}),
    ("pinned_3000", {"MTPLX_PREFILL_CHUNK_SIZE": "3000"}),
    ("pinned_padded", {"MTPLX_PREFILL_CHUNK_SIZE": " 2048 "}),
    ("auto_upper", {**PROFILE, "MTPLX_PREFILL_CHUNK_SIZE": "AUTO"}),
    ("unparsed", {"MTPLX_PREFILL_CHUNK_SIZE": "lots"}),
)
COUNTS = (1, 17, 512, 2047, 2048, 2049, 2104, 2105, 2559, 2560, 2561, 3000, 4095, 4096,
          4097, 4600, 4608, 4609, 5120, 5121, 6144, 6145, 6656, 6657, 8191, 8192, 8193,
          8704, 8705, 22527, 22584, 34872, 65590)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import mtplx.generation as generation

    cases = []
    for name, env in CASES:
        for key in KNOBS:
            os.environ.pop(key, None)
        os.environ.update(env)
        width = generation._prefill_chunk_size()
        cases.append({
            "name": name,
            "env": env,
            "chunk": width,
            "pinned": generation._prefill_chunk_env_is_pinned(),
            "explicit_cap": generation._explicit_prefill_chunk_cap(),
            "coalesce": generation._prefill_tail_coalesce_enabled(),
            "spans": {
                str(count): [end - start for start, end in
                             generation._build_prefill_chunk_spans(count, width,
                                                                   check_headroom=False)]
                for count in COUNTS
            },
        })
    lines = ",\n".join(json.dumps(case, separators=(",", ":")) for case in cases)
    args.out.write_text('{"generator":"rust/tools/parity/prefill_spans_truth.py","cases":[\n'
                        + lines + "\n]}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
