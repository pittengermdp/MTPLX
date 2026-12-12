"""Export the Python model catalog for the Rust port.

Writes ``rust/crates/mtplx-models/catalog.json`` from the Python package, so the
Rust crate and ``mtplx/model_catalog.py`` stay one list:

- ``models``: ``OFFICIAL_CATALOG`` (``mtplx/model_catalog.py``), one object per
  ``CatalogModel`` with its fields as Python names them;
- ``public_aliases``: ``_KNOWN_PUBLIC_MODEL_ALIASES`` (``mtplx/artifacts.py``),
  lower-cased name to Hugging Face repo id;
- ``default_models``: what ``select_default_model`` picks for each Apple silicon
  generation at a ladder of memory sizes (``mtplx/default_models.py``). The Rust
  side takes the row of its generation with the largest memory not above its own.

Run from the repository root with the runtime venv's Python:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    PYTHONPATH=$PWD "$PY" rust/tools/catalog/export_catalog.py

Rerun it whenever the Python catalog changes; ``cargo test -p mtplx-models``
checks the file parses.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

MEMORY_LADDER_GIB = (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
GENERATIONS = ("m1", "m2", "m3", "m4", "m5")


def _plain(value):
    if isinstance(value, (frozenset, set)):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def main() -> int:
    os.environ.pop("MTPLX_DEFAULT_MODEL_VARIANT", None)
    from mtplx.artifacts import _KNOWN_PUBLIC_MODEL_ALIASES
    from mtplx.default_models import DefaultModelUnavailable, select_default_model
    from mtplx.model_catalog import OFFICIAL_CATALOG

    models = []
    for entry in OFFICIAL_CATALOG:
        row = {key: _plain(value) for key, value in dataclasses.asdict(entry).items()}
        models.append(row)

    defaults = []
    for generation in GENERATIONS:
        for memory in MEMORY_LADDER_GIB:
            hardware = {
                "system": "Darwin",
                "machine": "arm64",
                "chip": f"Apple {generation.upper()}",
                "apple_silicon_generation": generation,
                "is_apple_silicon": True,
                "memory_gib": float(memory),
            }
            try:
                selection = select_default_model(hardware=hardware)
            except DefaultModelUnavailable:
                continue
            defaults.append(
                {
                    "generation": generation,
                    "memory_gib": memory,
                    "hf_model_id": selection.hf_model,
                }
            )

    document = {
        "source": "mtplx/model_catalog.py, mtplx/artifacts.py, mtplx/default_models.py",
        "models": models,
        "public_aliases": {
            str(key).lower(): value for key, value in sorted(_KNOWN_PUBLIC_MODEL_ALIASES.items())
        },
        "default_models": defaults,
    }
    out = Path(__file__).resolve().parents[2] / "crates" / "mtplx-models" / "catalog.json"
    out.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{out}: {len(models)} models, {len(document['public_aliases'])} aliases, {len(defaults)} default rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
