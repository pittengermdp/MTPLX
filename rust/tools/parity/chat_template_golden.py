#!/usr/bin/env python3
"""Regenerate the chat-template parity goldens for `mtplx-pack`.

The Rust side must render byte-for-byte what a pack produces through
`tokenizer.apply_chat_template`. That is only testable if the expected bytes come
from Python, so this script writes them:

    chat_template_golden.py --repo <repo-root>

It rewrites two fixtures under
`rust/crates/mtplx-pack/tests/fixtures/chat_template/`:

    golden.json      one entry per case in cases.json
    float_repr.json  `json.dumps` output for a seeded float corpus

`golden.json` records either the exact rendered text or, when Python's template
raised, only `{"raises": true}` plus the Python message for reference. The Rust
test asserts the raise and the text, not the wording: a template's
`raise_exception` reaches Python as `TemplateError(msg)` while an engine failure
reaches it as `TypeError(...)`, and the engine's own English differs. Asserting
"both refused" is the claim that can actually be kept.

Requires the jinja2 that the MTPLX runtime venv carries (3.1.6+; transformers
refuses to render below that).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import jinja2
import jinja2.sandbox

FIXTURES = Path("rust/crates/mtplx-pack/tests/fixtures/chat_template")
TEMPLATE = FIXTURES / "qwen38_chat_template.jinja"
CASES = FIXTURES / "cases.json"
GOLDEN = FIXTURES / "golden.json"
FLOATS = FIXTURES / "float_repr.json"


def compile_template(source: str) -> jinja2.Template:
    """The environment transformers builds in `_compile_jinja_template`.

    `AssistantTracker` only backs the `{% generation %}` tag, which the shipped
    template does not use and the port refuses outright, so it is omitted.
    """
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )

    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        # transformers' override: Jinja's own filter sorts keys and escapes HTML.
        return json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
        )

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source)


def write_golden(template: jinja2.Template, cases: list[dict]) -> int:
    out = []
    for case in cases:
        kwargs = dict(case.get("kwargs", {}))
        if "tools" in case:
            kwargs["tools"] = case["tools"]
        entry: dict = {"name": case["name"]}
        try:
            entry["text"] = template.render(messages=case["messages"], **kwargs)
        except Exception as exc:  # noqa: BLE001 - any refusal is a refusal
            entry["raises"] = True
            entry["python_error"] = f"{type(exc).__name__}: {exc}"
        out.append(entry)
    GOLDEN.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(out)


def float_corpus() -> list[float]:
    """Hand-picked edge cases, then a seeded random stream.

    The literals are where CPython's `repr(float)` and Rust's float printing
    disagree: the two-digit signed exponent, the `.0` kept on integral values, the
    fixed/exponential threshold, subnormals, and 17-significant-digit values whose
    last digit Rust's `Display` rounds the other way.
    """
    fixed = [
        0.0, -0.0, 1.0, -1.0, 3.0, 0.5, 0.1, 1e16, 1e15, 1e17, 1e-4, 1e-5, 1e-7, 1e-10,
        1.5e-5, 1234567890.123456, 1 / 3, 2 / 3, 1e30, 1e308, 5e-324, 1.7976931348623157e308,
        1e-300, 0.30000000000000004, 2.5, 100.0, 1e6, 12345678901234567.0,
        123456789012345678.0, -1e-7, -3.141592653589793, 1e22, 1e23, 9.999999999999999e22,
        0.0001, 0.00012, 1e-45, 1e-44, 3.0000000000000004, 1e100, 1e-100, -273689391209042.12,
        1334659218715519.2, -866132883107291.2, 1e-45, 2.0**53, 2.0**53 + 2.0,
    ]
    rng = random.Random(7)
    picked = list(fixed)
    for _ in range(4000):
        picked.append(rng.uniform(-1e6, 1e6))
        picked.append(rng.uniform(-1e-5, 1e-5))
        picked.append(float(rng.randint(-(10**12), 10**12)))
        picked.append(rng.uniform(-1, 1) * 10 ** rng.randint(-20, 20))
    return picked


def write_floats(limit: int) -> int:
    rows = []
    seen = set()
    for value in float_corpus():
        text = json.dumps(value)
        if text in seen:
            continue
        seen.add(text)
        rows.append({"value": text, "dumps": json.dumps(json.loads(text))})
        if len(rows) >= limit:
            break
    FLOATS.write_text(json.dumps(rows, indent=1) + "\n")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".", help="repository root")
    ap.add_argument(
        "--float-limit",
        type=int,
        default=1500,
        help="distinct float reprs to commit (the corpus is seeded, so raise it freely)",
    )
    args = ap.parse_args()
    root = Path(args.repo).resolve()
    global FIXTURES, TEMPLATE, CASES, GOLDEN, FLOATS
    FIXTURES = root / FIXTURES
    TEMPLATE, CASES, GOLDEN, FLOATS = (
        FIXTURES / "qwen38_chat_template.jinja",
        FIXTURES / "cases.json",
        FIXTURES / "golden.json",
        FIXTURES / "float_repr.json",
    )
    source = TEMPLATE.read_text(encoding="utf-8")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    template = compile_template(source)
    n = write_golden(template, cases)
    m = write_floats(args.float_limit)
    print(f"golden: {n} cases -> {GOLDEN.relative_to(root)}")
    print(f"floats: {m} distinct reprs -> {FLOATS.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
