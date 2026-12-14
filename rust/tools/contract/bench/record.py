#!/usr/bin/env python3
"""Record the Python `mtplx bench` answers that `mtplx-rs bench` must give.

Everything here is pure: no model, no server, no GPU. The AIME runner
scenarios run Python's real `AIMERunner` against a fake `httpx` that serves
canned server-sent events, so the request bodies, headers and cancel calls
it sends are recorded as well.

Run it from the repository root with the MTPLX runtime venv's Python (CPython
3.14, whose `json` and `ast` messages the fixtures hold):

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    PYTHONPATH=$PWD "$PY" -P rust/tools/contract/bench/record.py

It writes one JSON file per area into
`rust/crates/mtplx-bench/tests/fixtures/python/` (or `--out DIR`), plus
`index.json` with the Python version and the commit.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import datetime
import io
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

from mtplx.benchmarks import schema
from mtplx.benchmarks.runners import aime as aime_runner
from mtplx.benchmarks.validators import aime as aime_validator
from mtplx.benchmarks.validators import basic
from mtplx.commands import public
from mtplx.kpi import runtime_kpis

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = ROOT / "rust" / "crates" / "mtplx-bench" / "tests" / "fixtures" / "python"


def write(out: Path, name: str, payload: Any) -> None:
    path = out / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def line(value: Any) -> str:
    """The canonical text the Rust tests compare against."""
    return json.dumps(value, sort_keys=True)


def validation(result: basic.ValidationResult) -> dict[str, Any]:
    return {"name": result.name, "passed": result.passed, "detail": result.detail}


# --------------------------------------------------------------------------- pyjson

FLOATS = [
    0.0, -0.0, 0.1, 0.5, 1.0, 2.5, 57.0, 59.0, 100.0, 1234.5678, 3.141592653589793,
    0.30000000000000004, 1e-05, 0.0001, 0.00012345, 1e-07, -2.5e-07, 1e15, 1e16,
    1.5e16, 9999999999999998.0, 123456789012345680.0, 1e22, 1e100,
    1.7976931348623157e308, 5e-324, 2.2250738585072014e-308, -57.25, 61.234567890123,
    0.95, 0.85, 45.0, 1.0 / 3.0, 2.0 / 3.0, 100.0 / 7.0,
]


def record_pyjson(out: Path) -> None:
    values: list[Any] = [
        None, True, False, 0, -7, 12345678901234, "", "plain", "ü and 😀",
        "quote \" backslash \\ slash / tab \t newline \n cr \r",
        "controls \x00 \x01 \x1f del \x7f nbsp \xa0 line-sep \u2028",
        [], {}, [[]], [{}], {"a": {}},
        {"b": [1, "ü"], "a": {"y": True, "x": None}},
        {"tok_s": 57.0, "delta": -1.5, "pct": -2.5862068965517238, "n": 3, "ok": None},
        {"nested": {"z": [1.0, 2, {"k": [True, False, None]}], "a": "x"}, "B": 1, "a": 2, "_": 3},
        FLOATS,
    ]
    cases = []
    for value in values:
        cases.append(
            {
                "value": value,
                "pretty": json.dumps(value, indent=2, sort_keys=True),
                "line_sorted": json.dumps(value, sort_keys=True),
                "line_raw": json.dumps(value, ensure_ascii=False),
            }
        )
    write(out, "pyjson", {"cases": cases, "float_repr": [[f, repr(f)] for f in FLOATS]})


# --------------------------------------------------------------------------- json check

JSON_TEXTS = [
    "", " ", "{}", "[]", '{"a": 1}', '{"a": 1,}', "[1,2,]", "[1,]", "{'a': 1}", '{"a" 1}',
    '{"a": 1 "b": 2}', "[1 2]", '"abc', '"a\\qb"', '"\\u12G4"', '"tab\there"', '"del\x7fok"',
    "NaN", "Infinity", "-Infinity", "-", "01", "1.", ".5", "1e", "1e5", "-0", "-0.0e-0",
    "true", "tru", "nul", "fals", '{"a":[1,{"b":}]}', "[1]x", "\ufeff{}", '{"a": "\\ud800"}',
    '{\n  "a": 1,\n  "b": \n}', '{"a":1}\n\n{"b":2}', '"é" x', "[", "{", '{"a"', '{"a":',
    '{"a":1', "[1,", '"\\', '"\\u00', " [1] ", "1 2", '{"a":1}garbage', "[-]", "[--1]",
    "[1e+]", "[0x10]", "[+1]", '{"a": tRue}', '["a\\/b"]', '"\\x"', "[" * 40 + "]" * 40,
    '{"a": 1, }', '{,}', '[,1]', '{"a":1,,"b":2}', '{"a":1 , "b" : [ 1 , 2 ] }',
    '{"é": "ü", "x": "\\u00e9"}', '"\\ud83d\\ude00"', '\n\n  x', 'é', '{"a": 1}\n',
    '{"name": "search", "arguments": {"query": "mlx"}}', "nan", "inf", "-NaN", "Infinityx",
    "1.5E+3", "1e-", "2.", "-", "[1.0e]", '"multi\nline"', "{\"a\":\n\n\n  }",
]


def record_jsoncheck(out: Path) -> None:
    cases = []
    for text in JSON_TEXTS:
        result = basic.validate_json_text(text)
        cases.append({"text": text, "passed": result.passed, "detail": result.detail})
    write(out, "jsoncheck", {"cases": cases})


# --------------------------------------------------------------------------- validators

def loop_text(gram: str, repeats: int) -> str:
    return " ".join([gram] * repeats)


PYTHON_TEXTS = [
    "",
    "# only a comment\n",
    "def f(x):\n    return x + 1\n",
    "class A:\n    pass\n  x = 1\n",
    "if x:\npass\n",
    "print('a'\n",
    "x = [1, 2,\n",
    "```python\nprint('hi')\n```\n",
    "Here is the code:\n\nprint('hi')\n",
    'x = f"{"nested"}"\n',
    "match cmd:\n    case [a, b]:\n        pass\n    case _:\n        pass\n",
    "def f[T](x: T) -> T:\n    return x\n",
    "type Alias = list[int]\n",
    "try:\n    pass\nexcept* ValueError:\n    pass\n",
    "if (n := 10) > 5:\n    pass\n",
    'print "hello"\n',
    "if True:\n\tx = 1\n        y = 2\n",
    "a\x00b\n",
    "return 1\n",
    "yield 1\n",
    "await x\n",
    "break\n",
    "def f(a, a):\n    pass\n",
    "f(x for x in y, 1)\n",
    "a = 1 = 2\n",
    "del f()\n",
    "f(**a, *b)\n",
    "x = 0777\n",
    "x = 1_000 + 0b101 + 0o17 + 0xFF + 1.e5 + 1j\n",
    "x = 1 ± 2\n",
    "café = 1\n",
    '"""unterminated\n',
    "x = 1 + \\\n",
    "lambda: (yield)\n",
    "async def f():\n    return [x async for x in y]\n",
    "def f():\n    nonlocal x\n",
    "x = '\\N{BOGUS NAME}'\n",
    "x = f'{a!z}'\n",
    "for i in range(3):\n    print(i)\nelse:\n    pass\n",
    "with (open('a') as f, open('b') as g):\n    pass\n",
    "def f(*, a, b=1, **kw): ...\n",
    "x = {**a, 'b': 1}\n",
    "@decorator\ndef f(): pass\n",
    "x = [i for i in range(10) if i % 2]\n",
    "global x\n",
    "x: int = 5\n",
    "import os, sys\nfrom . import a\n",
    "from __future__ import annotations\n",
    "def f():\n    '''doc'''\n    return\n",
    "x = (1,\n     2)\ny = 3\n",
    "if x:\n    pass\nelif y:\n    pass\nelse\n    pass\n",
    "def f(:\n    pass\n",
    "print(1))\n",
    "x = 1\n    y = 2\n",
    "\n\n\nx = (\n",
    "s = 'it''s'\n",
    "x = 1;;\n",
    "class C(metaclass=M): pass\n",
    "assert x, 'msg'\n",
    "raise ValueError from None\n",
    "x = not\n",
    "t = 1,\n",
    "x = [*a, *b]\n",
    "print(f'{x=}')\n",
    "x = t'hello {name}'\n",
]

LOOP_TEXTS = [
    "",
    "one two three",
    loop_text("the quick brown fox jumps over the lazy", 4),
    loop_text("the quick brown fox jumps over the lazy", 3),
    loop_text("The Quick BROWN fox jumps over the LAZY", 2) + " " + loop_text("the quick brown fox jumps over the lazy", 2),
    loop_text("a b c d e f g h", 5) + " " + loop_text("i j k l m n o p", 6),
    loop_text("i j k l m n o p", 5) + " " + loop_text("a b c d e f g h", 5),
    "\x1c".join(["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8"] * 5),
    "\xa0".join(["it's", "x", "y", "z", "q", "r", "s", "t"] * 5),
    " ".join(["él", "ñ", "ß", "Σ", "word", "x", "y", "z"] * 5),
    "\n".join(["def", "f():", "return", "1", "#", "comment", "here", "now"] * 4),
    " ".join(str(i) for i in range(100)),
    "spam " * 31,
    "spam " * 32,
    "spam " * 40,
    "token\ttoken token\ntoken  " * 10,
    " ".join(['say "hi"', "x", "y", "z", "q", "r", "s", "t"] * 5),
]

DELIMITER_TEXTS = [
    "", "()", "([]{})", "(]", ")", "([)]", "(((", "((((((((((", "{[(<", "def f(x):\n    return [x]\n",
    "s = '(('", 's = "))"', "s = 'it\\'s'", "don't (", "x = 'unterminated", 'x = "a\\"b"', "é(ü]",
    "a)b", "print('(')", "f('''x''')", "f(\"a'b\")", "x = [1, {2: (3)}]", "}{",
    "x = '\\\\'", "x = '\\\\' + (", "😀(😀]",
]

TOOL_TEXTS = [
    "", "tool_call", "TOOL_CALL", "Function", "FUNCTIONAL", "functions are here", "toolcall",
    '{"name": "search"}', "<tool_call>", "İ function",
]

CATEGORY_GRID = [
    ("json_tool", "json_tool_shape"),
    ("JSON_TOOL", "x"),
    ("cold_coding", "cold_code_generation"),
    ("warm_coding", "warm_code_continuation"),
    ("long_coding", "flappy_html5_canvas_game"),
    ("creative", "creative_prose"),
    ("Coding_Thing", "plain"),
    ("creative", "CODE_sample"),
    ("creative", "my_python_prompt"),
    ("warm_coding", "python_modules_long_high_acceptance"),
    ("other", "full_python_file"),
    ("long_prefix", "long_prefix_reuse"),
    ("", ""),
]

GRID_TEXTS = [
    '  {"name": "search", "arguments": {"query": "x"}}  ',
    '{"name": "search",}',
    "def f(x):\n    return x\n",
    "def f(x:\n    return x\n",
    "```python\nprint(1)\n```",
    "Once upon a time.",
    loop_text("alpha beta gamma delta epsilon zeta eta theta", 5),
]


def record_validators(out: Path) -> None:
    python = []
    for text in PYTHON_TEXTS:
        result = basic.validate_python_syntax(text)
        lineno = None
        try:
            ast.parse(text)
        except SyntaxError as exc:
            lineno = exc.lineno
        except Exception:  # noqa: BLE001 - ValueError for NUL in older Pythons
            lineno = None
        python.append({"text": text, **validation(result), "lineno": lineno})
    loops = [{"text": t, **validation(basic.validate_no_degenerate_loop(t))} for t in LOOP_TEXTS]
    delimiters = [
        {"text": t, **validation(basic.validate_balanced_delimiters(t))} for t in DELIMITER_TEXTS
    ]
    tools = [
        {"text": t, **validation(basic.validate_contains_tool_call_shape(t))} for t in TOOL_TEXTS
    ]
    grid = []
    for text in GRID_TEXTS:
        for category, prompt_id in CATEGORY_GRID:
            results = basic.validate_benchmark_output(text, category=category, prompt_id=prompt_id)
            grid.append(
                {
                    "text": text,
                    "category": category,
                    "prompt_id": prompt_id,
                    "results": [validation(r) for r in results],
                }
            )
    write(
        out,
        "validators",
        {
            "python_syntax": python,
            "no_degenerate_loop": loops,
            "balanced_delimiters": delimiters,
            "tool_call_shape": tools,
            "benchmark_output": grid,
            "truncation_sensitive": sorted(basic.TRUNCATION_SENSITIVE_VALIDATORS),
        },
    )


QUALITY_ROWS: list[list[dict[str, Any]]] = [
    [],
    [{}],
    [{"validations": []}],
    [{"validations": [{"name": "json", "passed": True}]}],
    [{"validations": [{"name": "json", "passed": False, "detail": "Expecting value"}]}],
    [{"hit_token_budget": True, "validations": [{"name": "json", "passed": False, "detail": "x"}]}],
    [{"finish_reason": "length", "validations": [{"name": "python_syntax", "passed": False}]}],
    [{"finish_reason": "length", "validations": [{"name": "no_degenerate_loop", "passed": False, "detail": "loop"}]}],
    [{"finish_reason": "stop", "validations": [{"name": "balanced_delimiters", "passed": False, "detail": "d"}]}],
    [{"hit_token_budget": "yes", "validations": [{"name": "balanced_delimiters", "passed": 0}]}],
    [{"hit_token_budget": 0, "validations": [{"name": "json", "passed": 1}]}],
    [{"validations": "not a list"}],
    [{"validations": [1, "x", None, {"name": None, "passed": False, "detail": None}]}],
    [{"validations": [{"name": 5, "passed": False, "detail": 7.5}]}],
    [{"validations": [{"name": True, "passed": [], "detail": ["a"]}]}],
    [
        {"validations": [{"name": "json", "passed": True}, {"name": "python_syntax", "passed": False, "detail": "bad"}]},
        {"finish_reason": "length", "validations": [{"name": "json", "passed": False, "detail": "cut"}]},
        {"validations": None},
    ],
]


def record_quality(out: Path) -> None:
    cases = [{"rows": rows, "summary": line(basic.summarize_benchmark_quality(rows))} for rows in QUALITY_ROWS]
    write(out, "quality", {"cases": cases})


# --------------------------------------------------------------------------- AIME grading

PAD = "x" * 500
AIME_TEXTS = [
    "", "\\boxed{247}", "\\boxed{ 247 }", "\\boxed{\\,247\\,}", "\\BOXED{12}", "\\boxed {12}",
    "\\boxed{x+1}", "\\boxed{12} then \\boxed{13}", "\\boxed{-5}", "\\boxed{12345}", "\\boxed{1487}",
    "\\boxed{007}", "final answer is 42", "The answer is: 42", "answer = 7", "answer: 7.",
    "the final answer is $42$", PAD + " final answer is 42", "final answer is 42 " + PAD,
    "final answer is 42 " + "y" * 380, "candidate_answer=17", "candidate_answer: 17.",
    "candidate_answer=17\n\\boxed{17}", "candidate_answer=1234567", "CANDIDATE_ANSWER = 9\n",
    "my_candidate_answer=3.", "\\boxed{17}.", "\\boxed{17}", "\\boxed{17} more text",
    "\\boxed{17}x", "candidate_answer=17 and", "candidate_answer=17</think>",
    "candidate_answer=17$", "candidate_answer=17\\boxed{17}", "candidate_answer=17\n",
    "\\boxed{١٢}", "\\boxed{１２}", "answer is ٣", "So m+n = 3 + 4 = 7.",
    "Therefore the final answer is 204.", "The answer is \\boxed{88}", "answer=12\n\\boxed{13}",
    "candidate_answer=5\ncandidate_answer=6.", "\\boxed{5}\\boxed{6}", "\\boxed{ -0 }",
    "Answer: 033", "answer:\n 44", "the answer is -12", "answer is 12345",
]


def record_aime(out: Path) -> None:
    cases = []
    for text in AIME_TEXTS:
        boxed = aime_validator.extract_boxed(text)
        final = aime_runner._extract_final_visible_answer(text)
        commit = aime_runner._extract_stream_commit(text)
        cases.append(
            {
                "text": text,
                "extract_boxed": boxed,
                "candidate": aime_runner.extract_candidate_answer(text),
                "candidate_stable": aime_runner.extract_candidate_answer(text, require_stable_boundary=True),
                "boxed_submission": aime_runner.extract_boxed_submission(text),
                "boxed_submission_stable": aime_runner.extract_boxed_submission(text, require_stable_boundary=True),
                "stream_commit": list(commit) if commit else None,
                "final_visible": list(final) if final else None,
                "declared": aime_runner.extract_declared_answer(text),
            }
        )
    grades = []
    for extracted, expected in [(None, 5), (5, 5), (6, 5), (1487, 487), (-5, 5), (0, 0), (None, 0)]:
        grades.append({"extracted": extracted, "expected": expected, "status": aime_validator.grade(extracted, expected)})
    write(out, "aime_grade", {"cases": cases, "grades": grades, "fallback_tail_chars": aime_validator._FALLBACK_TAIL_CHARS})


# --------------------------------------------------------------------------- AIME declared answers

DECLARED_TEXTS = [
    # _DECLARED_ANSWER_RE
    "The final answer is 42.", "final answer is 42", "answer = 7", "Answer: \\boxed{12}",
    "the answer is -5.", "Final answer: 033", "Thus the answer: 9$", "the answers are 5",
    "My answer is 12 and the final answer is 13.", "answer is 12345",
    # _VARIABLE_SUM_ANSWER_RE
    "So m + n = 3 + 4 = 7.", "p+q = 10 + 5 + 1 = 16", "m+n = 7", "So m + n = $3 + 4 = 7$.",
    # _TOTAL_COUNT_ARITHMETIC_ANSWER_RE
    "Total count = 5 + 6 + 7 = 18.", "  the total count is 1 + 2 = 3$", "Total count = 5 + 6 = 11",
    # _TOTAL_NUMBER_ANSWER_RE
    "Therefore the total number of ways is 120.", "So the final total number of valid pairs = $56$.",
    "total number of ways is 120", "Hence total number of x. is 5.",
    # count summary
    "The counts are:\nCase 1: 5\nCase 2: 6\nCase 3: 7\nTotal = 18.",
    "The counts are:\nCase 1: 5\nCase 2: 6\nTotal = 11.",
    "So the final cases are:\n\nA: 1\nB: 2\nC: 3\nD: 4\nSum: 1 + 2 + 3 + 4 = 10\nthen more",
    "Contributions are:\nx: 1\ny: 2\nz: 3\nwhat now\nSum = 6.",
    "Total count is sum over all k.\nk=1: 2\nk=2: 3\nk=3: 4\nTotal is 9",
    # walkdown
    "Let's sum the counts.\nTotal = 32 + 16 + 8 + 4 + 2.\n32 + 16 = 48.\n48 + 8 = 56.\n56 + 4 = 60.\n60 + 2 = 62.",
    "Total sum = 1 + 2 + 3 + 4 + 5\n1 + 2 = 3\n3 + 3 = 6\n6 + 4 = 10\n10 + 5 = 15",
    "Total sum = 1 + 2 + 3\n1 + 2 = 3\n3 + 3 = 6",
    "Sum the counts:\nTotal = 10 + 20\n\n10 + 20 = 31\n10 + 20 = 30",
    "Count the cases.\nTotal = 10 + 20\nsomething\n10 + 20 = 30",
    "Count the cases.\nTotal = 10 + 20\n10 + 20 = 30.\n",
    # arithmetic confirmation
    "We have the cases.\nSo the calculation $5 + 15 + 20 + 15 + 6 + 1 = 62$ is correct.",
    "We count solutions.\nsum is 1 + 2 + (3 - 1) = 5.",
    "We count solutions.\nsum gives 1 + 2 = 4.",
    "Nothing relevant here.\nThe calculation 1 + 2 = 3 is correct.",
    "We count solutions.\nThe calculation 007 + 1 = 8.",
    # total desired arithmetic
    "Total good = 98 - 28 = 70.", "So total valid values: 100 - 30 - 1 = 69$", "Total good = 98 - 28 = 71.",
    # divisor count
    "The product of all possible positive values is N.\nThe number of positive divisors of N is 24.",
    "We need product P = 2^3 3^2.\nNumber of divisors of P (3+1)(2+1) = 12.",
    "The number of positive divisors of N is 24.",
    # set cardinality
    "The set of valid integers is {1, 2, 3}.\nSo the size of this set is 3.",
    "Some text.\nThe size of the set is 4.",
    # final count scalar
    "The set of valid N has these members.\nTherefore\nCount = 12.",
    "The valid values are listed.\nHence\nfor k = 3 we get\nCount = 5.",
    "The valid values are listed.\nCount = 5.",
    "Prime squares are excluded, no other cases.\nThe final count is 17",
    # positions and line ends
    "answer = 1\r\nThe counts are:\r\nA: 1\r\nB: 2\r\nC: 3\r\nTotal = 6.",
    "final answer is 5\x1cTotal good = 9 - 1 = 8.", "answer is ٣٣.", "answer = 4 answer = 5",
    "The final answer is 42 and then \\boxed{41}", "candidate_answer=17\nThe final answer is 18.",
    "Total good = 9 - 1 = 8.\nThe final answer is 7.", "The final answer is 7.\nTotal good = 9 - 1 = 8.",
]

ARITHMETIC_TEXTS = [
    " 5 + 3", "5 + 3 ", "007 + 1", "00 + 1", "0 + 1", "5 - - 3", "--3", "+3", "(5)", "()", "5 3",
    "5(3)", "(5\t+3)", "5\x0c+ 3", "5\x0b+3", "5\x1f+3", "5\xa0+3", "1-(2-3)", "((1))", "(", "1+",
    "5)", "\t5+3", "\x0c5+3", "12 - 30", "", "  ", "1 - -(-(2))", "9999999999 + 1",
]

DECLARED_HELPERS = [
    "_extract_count_summary_answer",
    "_extract_count_total_walkdown_answer",
    "_extract_count_arithmetic_confirmation_answer",
    "_extract_total_desired_arithmetic_answer",
    "_extract_divisor_count_answer",
    "_extract_set_cardinality_answer",
    "_extract_final_count_scalar_answer",
]


def record_aime_declared(out: Path) -> None:
    cases = []
    for text in DECLARED_TEXTS + AIME_TEXTS:
        final = aime_runner._extract_final_visible_answer(text)
        helpers = {}
        for name in DECLARED_HELPERS:
            found = getattr(aime_runner, name)(text)
            helpers[name.removeprefix("_extract_")] = list(found) if found else None
        cases.append(
            {
                "text": text,
                "declared": aime_runner.extract_declared_answer(text),
                "declared_stable": aime_runner.extract_declared_answer(text, require_stable_boundary=True),
                "final_visible": list(final) if final else None,
                "helpers": helpers,
            }
        )
    arithmetic = [{"text": t, "value": aime_runner._safe_integer_arithmetic(t)} for t in ARITHMETIC_TEXTS]
    splitlines = [{"text": t, "lines": t.splitlines()} for t in ["a\r\nb\rc\nd", "a\x0bb\x0cc\x1cd\x1de\x1ef\x1fg", "a\x85b c d", "", "\n", "a\n\nb\n"]]
    write(out, "aime_declared", {"cases": cases, "arithmetic": arithmetic, "splitlines": splitlines})


# --------------------------------------------------------------------------- suites and records

def record_suites(out: Path) -> None:
    suites = {}
    for name in sorted(runtime_kpis.PROMPT_SUITES):
        path = runtime_kpis.prompt_suite_path(name)
        suites[name] = Path(path).name
    files = {}
    for file_name in sorted(set(suites.values())):
        cases = schema.load_prompt_suite(runtime_kpis.PROMPT_SUITE_DIR / file_name)
        files[file_name] = [
            {
                "id": c.id,
                "category": c.category,
                "prompt": c.prompt,
                "max_tokens": c.max_tokens,
                "notes": c.notes,
                "messages": c.messages,
                "prompt_sha256": c.prompt_sha256,
            }
            for c in cases
        ]
    try:
        runtime_kpis.prompt_suite_path("no-such-suite")
        unknown = None
    except SystemExit as exc:
        unknown = str(exc)
    bad = {}
    with tempfile.TemporaryDirectory() as tmp:
        lines = {
            "unknown_key": '{"id": "a", "category": "c", "prompt": "p", "foo": 1}',
            "missing_one": '{"id": "a", "category": "c"}',
            "missing_two": '{"id": "a"}',
            "missing_three": "{}",
            "not_json": '{"id": ',
            "blank_lines": '\n\n{"id": "a", "category": "c", "prompt": "p"}\n   \n',
            "full": '{"id": "a", "category": "c", "prompt": "p", "max_tokens": 9, "notes": "n", "messages": [{"role": "user", "content": "hi"}]}',
        }
        for key, text in lines.items():
            path = Path(tmp) / f"{key}.jsonl"
            path.write_text(text + "\n", encoding="utf-8")
            try:
                cases = schema.load_prompt_suite(path)
                bad[key] = {"ok": [c.__dict__ for c in cases]}
            except Exception as exc:  # noqa: BLE001 - record the message
                bad[key] = {"error": f"{type(exc).__name__}: {exc}"}
        existing = Path(tmp) / "mine.jsonl"
        existing.write_text('{"id": "a", "category": "c", "prompt": "p"}\n', encoding="utf-8")
        given = runtime_kpis.prompt_suite_path(str(existing))
        resolves_file = given == str(existing)
    case = schema.load_prompt_suite(runtime_kpis.PROMPT_SUITE_DIR / "default.jsonl")[0]
    config = schema.BenchmarkConfig(backend="mtplx-rs-http", model_path="Qwen4-35B-A3B", max_tokens=128)
    empty = schema.empty_record(case, config)
    filled = schema.empty_record(case, config)
    filled.generated_tokens = 128
    filled.elapsed_s = 2.25
    filled.tok_s = 56.888888888888886
    filled.accepted_tokens = 90
    filled.output = "def f():\n    return 'é'\n"
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "records.jsonl"
        schema.write_jsonl(path, [empty, filled])
        records = path.read_text(encoding="utf-8").splitlines()
    write(
        out,
        "suites",
        {
            "suites": suites,
            "files": files,
            "unknown_suite_error": unknown,
            "existing_file_resolves_as_given": resolves_file,
            "bad_files": bad,
            "records": records,
            "sampler_defaults": {"temperature": schema.DEFAULT_TEMPERATURE, "top_p": schema.DEFAULT_TOP_P, "top_k": schema.DEFAULT_TOP_K},
        },
    )


# --------------------------------------------------------------------------- envelopes

def bucket(delta: Any, elapsed: Any, total: int, verify: Any = None, cache: Any = None, event: str = "decode_trace_bucket") -> dict[str, Any]:
    row: dict[str, Any] = {"event": event, "generated_tokens_delta": delta, "elapsed_s": elapsed, "generated_tokens_total": total}
    if verify is not None:
        row["verify_ms_per_call_delta"] = verify
    if cache is not None:
        row["mlx_memory"] = {"cache_memory_bytes": cache}
    return row


def trace_cases() -> list[list[dict[str, Any]]]:
    steady = [bucket(8, 0.125, 8 * (i + 1), verify=40.0 + i, cache=1_500_000_000 + i) for i in range(20)]
    slowing = [bucket(10, 0.1 + 0.01 * i, 10 * (i + 1)) for i in range(15)]
    mixed = [
        bucket(0, 0.5, 0),
        bucket(5, 0.2, 5, event="other"),
        bucket(3, 0.06, 3, verify=12.0),
        bucket(-1, 0.1, 3),
        bucket(70, 1.4, 73, verify=None),
        bucket(2, None, 75, verify=80.0, cache=None),
        {"event": "decode_trace_bucket", "generated_tokens_delta": 4, "generated_tokens_total": 79, "mlx_memory": "n/a"},
    ]
    return [[], steady, slowing, mixed, [bucket(1, 0.0, 1)], [bucket(64, 1.0, 64)]]


def record_envelope(out: Path) -> None:
    traces = []
    with tempfile.TemporaryDirectory() as tmp:
        for index, rows in enumerate(trace_cases()):
            path = Path(tmp) / f"trace-{index}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            summary = runtime_kpis.summarize_decode_trace(path)
            summary["path"] = "{path}"
            traces.append({"rows": rows, "summary": line(summary)})
    traces.append({"rows": None, "summary": line(runtime_kpis.summarize_decode_trace(None))})
    runtime_cases = []
    for summary, rows in [
        ({}, []),
        ({}, [{"generated_tokens": 128, "elapsed_s": 2.5}, {"generated_tokens": 64, "elapsed_s": 1.25, "verify_calls": 10, "verify_time_s": 0.5}]),
        ({"generated_tokens": 100, "elapsed_s": 2.0, "mean_tok_s": 49.5, "verify_calls": 4, "verify_time_s": 0.2, "draft_time_s": 0.1, "accept_time_s": 0.05, "accepted_by_depth": [3, 2]}, [{"generated_tokens": 1}]),
        ({}, [{"generated_tokens": 0, "elapsed_s": 0.0}]),
        ({"generated_tokens": 0, "elapsed_s": 0}, [{"generated_tokens": 10, "elapsed_s": 0.5}]),
    ]:
        runtime_cases.append({"summary": summary, "rows": rows, "runtime": line(runtime_kpis._runtime_metrics(summary, rows))})
    gate_cases = []
    for runtime, suite, strict_cold, strict_product, telemetry, trace, fan in [
        ({"tok_s": 56.0}, "default", False, False, {}, {}, False),
        ({"tok_s": 56.0}, "cold-long-code-192", False, False, {}, {}, False),
        ({"tok_s": 54.9}, "default", True, False, {}, {}, False),
        ({"tok_s": None}, "default", True, True, {"telemetry_unavailable": True}, {}, True),
        ({"tok_s": 51.0}, "flappy", False, True, {"telemetry_unavailable": False}, {"last64_over_first64": 0.91, "last10_over_first10": 0.85, "late_verify_ms": 75.0}, False),
        ({"tok_s": 49.0}, "flappy", False, True, {}, {"last64_over_first64": 0.89, "last10_over_first10": 0.84, "late_verify_ms": 75.1}, False),
    ]:
        gates = runtime_kpis._strict_gates(runtime, suite=suite, strict_cold=strict_cold, strict_product=strict_product, telemetry=telemetry, trace=trace, fan_controlled=fan)
        gate_cases.append({"runtime": runtime, "suite": suite, "strict_cold": strict_cold, "strict_product": strict_product, "telemetry": telemetry, "trace": trace, "fan_controlled": fan, "gates": line(gates)})
    failure_rows = [
        {"prompt_id": "a", "validations": [{"name": "json", "passed": False, "detail": "x"}, {"name": "no_degenerate_loop", "passed": True}]},
        {"prompt_id": "b", "validations": [{"name": "python_syntax", "passed": False}]},
        {"prompt_id": "c"},
    ]
    smells = [
        {},
        {"mean_accept_probability_by_depth": [0.9, 0.39, None, 0.4, 0.1]},
    ]
    console = []
    for envelope in [
        {},
        {"run_id": "r", "harness": "http", "runtime_profile": None, "runtime": {"tok_s": 0, "mean_tok_s": 55.5, "generated_tokens": 0}, "decode_trace": {"generated_tokens": 64, "first64_tok_s": 50.0, "last64_tok_s": 45.0, "last64_over_first64": 0.9, "last10_over_first10": 0.88, "late_verify_ms": None}, "quality": {"passed": True, "failures": []}, "correctness": {"exactness_smoke": None}, "strict_passed": None, "artifacts": {"envelope": "e.json"}},
        {"run_id": "s", "runtime": {"tok_s": 61.0, "late_verify_ms": 12.5}, "quality": {"passed": False, "failures": [{"prompt_id": "a", "validation": "json", "detail": "x"}]}, "correctness": {"exactness_smoke": {"passed": True}}, "strict_passed": False},
    ]:
        console.append({"envelope": envelope, "summary": line(public._bench_run_console_summary(envelope))})
    write(
        out,
        "envelope",
        {
            "traces": traces,
            "runtime": runtime_cases,
            "strict_gates": gate_cases,
            "quality_failures": {"rows": failure_rows, "failures": line(runtime_kpis._quality_failures(failure_rows))},
            "acceptance_smells": [{"summary": s, "smells": line(runtime_kpis._acceptance_smells(s))} for s in smells],
            "console_summary": console,
        },
    )


# --------------------------------------------------------------------------- compare

def env(label: str | None, tok_s: Any, ratio: Any = 0.95, quality: Any = True, exact: Any = True, run_id: str | None = None) -> dict[str, Any]:
    envelope: dict[str, Any] = {
        "runtime": {"tok_s": tok_s},
        "decode_trace": {"last64_over_first64": ratio},
        "quality": {"passed": quality},
        "correctness": {"exactness_smoke": {"passed": exact}},
    }
    if label is not None:
        envelope["suite"] = label
    if run_id is not None:
        envelope["run_id"] = run_id
    return envelope


def nightly(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {"action": "bench nightly", "tasks": tasks}


COMPARE_CASES: list[dict[str, Any]] = [
    {"name": "plain", "before": env("default", 60.0), "after": env("default", 61.0)},
    {"name": "cold_floor", "before": env("cold-long-code-192", 60.0), "after": env("cold-long-code-192", 58.0), "strict_cold": True},
    {"name": "cold_tolerance_fail", "before": env("cold-long-code-192", 62.0), "after": env("cold-long-code-192", 60.5), "strict_cold": True},
    {"name": "cold_tolerance_wide", "before": env("cold-long-code-192", 62.0), "after": env("cold-long-code-192", 60.5), "strict_cold": True, "tolerance": 3.0},
    {"name": "strict_flappy", "before": env("flappy", 50.0, 0.9), "after": env("flappy", 44.9, 0.84), "strict": True},
    {"name": "strict_flappy_pass", "before": env("flappy", 50.0, 0.9), "after": env("flappy", 45.0, 0.85), "strict": True},
    {"name": "strict_not_flappy", "before": env("default", 50.0), "after": env("default", 10.0, 0.1), "strict": True},
    {"name": "strict_exactness", "before": env("default", 50.0), "after": env("default", 51.0, exact=False), "strict_exactness": True},
    {"name": "exactness_without_flag", "before": env("default", 50.0), "after": env("default", 51.0, exact=False)},
    {"name": "quality_fail", "before": env("default", 50.0), "after": env("default", 51.0, quality=False)},
    {"name": "quality_zero", "before": env("default", 50.0), "after": env("default", 51.0, quality=0)},
    {"name": "quality_missing", "before": env("default", 50.0), "after": {"suite": "default", "runtime": {"tok_s": 51}}},
    {"name": "values_odd", "before": env("default", "57.5", "0.9"), "after": env("default", True, None)},
    {"name": "before_zero", "before": env("default", 0), "after": env("default", 55.0)},
    {"name": "before_missing", "before": {"suite": "default"}, "after": env("default", 55.0)},
    {"name": "runtime_not_object", "before": {"suite": "default", "runtime": [1]}, "after": env("default", "x")},
    {"name": "label_from_run_id", "before": env(None, 50.0, run_id="run-1"), "after": env(None, 52.5, run_id="run-1")},
    {"name": "label_default", "before": env(None, 50.0), "after": env(None, 49.0)},
    {
        "name": "nightly",
        "before": nightly([
            {"label": "flappy-6k", "envelope": env("flappy", 50.0, 0.9)},
            {"label": "cold-long-code-192", "envelope": env("cold-long-code-192", 60.0)},
            {"suite": "python_modules_long", "runtime": {"tok_s": 40.0}},
            {"label": "only-before", "envelope": env("x", 1.0)},
        ]),
        "after": nightly([
            {"label": "flappy-6k", "envelope": env("flappy", 46.0, 0.86)},
            {"label": "cold-long-code-192", "envelope": env("cold-long-code-192", 59.5)},
            {"suite": "python_modules_long", "runtime": {"tok_s": 41.0}},
            {"envelope": env("y", 2.0)},
        ]),
        "strict": True,
        "strict_cold": True,
    },
    {"name": "tasks_key_only", "before": {"tasks": [{"label": "a", "envelope": env("a", 1.0)}]}, "after": {"tasks": [{"label": "a", "envelope": env("a", 2.0)}]}},
    {"name": "no_labels", "before": env("a", 1.0), "after": env("b", 1.0)},
    {"name": "missing_after", "before": env("a", 1.0), "after": None},
    {"name": "not_object", "before": [1, 2], "after": env("a", 1.0)},
    {"name": "with_output", "before": env("default", 60.0), "after": env("default", 59.0), "output": True},
    {"name": "unicode_label", "before": env("café-ü", 60.0), "after": env("café-ü", 59.0)},
]


def record_compare(out: Path) -> None:
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in COMPARE_CASES:
            folder = Path(tmp) / case["name"]
            folder.mkdir()
            before = folder / "before.json"
            before.write_text(json.dumps(case["before"]), encoding="utf-8")
            after_path = None
            if case["after"] is not None:
                after_path = folder / "after.json"
                after_path.write_text(json.dumps(case["after"]), encoding="utf-8")
            output = folder / "report.json" if case.get("output") else None
            args = types.SimpleNamespace(
                before=str(before),
                after=str(after_path) if after_path else None,
                strict=bool(case.get("strict")),
                strict_cold=bool(case.get("strict_cold")),
                strict_exactness=bool(case.get("strict_exactness")),
                cold_regression_tolerance_pct=float(case.get("tolerance", 2.0)),
                output=str(output) if output else None,
            )
            stdout = io.StringIO()
            record: dict[str, Any] = {k: v for k, v in case.items() if k not in ("before", "after")}
            record["before"] = case["before"]
            record["after"] = case["after"]
            try:
                with contextlib.redirect_stdout(stdout):
                    code = public._cmd_bench_compare_envelopes(args)
                record["exit"] = code
            except SystemExit as exc:
                record["exit"] = 1
                record["stderr"] = str(exc.code).replace(str(folder), "{dir}")
            record["stdout"] = stdout.getvalue().replace(str(folder), "{dir}")
            if output is not None and output.exists():
                record["output_file"] = output.read_text(encoding="utf-8").replace(str(folder), "{dir}")
            cases.append(record)
    write(out, "compare", {"cases": cases})


# --------------------------------------------------------------------------- AIME CLI format

def record_aime_format(out: Path) -> None:
    events = [
        {"idx": 3, "status": "correct", "extracted": 17, "expected": 17, "duration_ms": 12345, "reasoning_token_count": 400, "answer_token_count": 20},
        {"idx": 12, "status": "wrong", "extracted": 16, "expected": 17, "duration_ms": 250, "reasoning_token_count": 0, "answer_token_count": 0},
        {"idx": 1, "status": "abstain", "extracted": None, "expected": 204, "duration_ms": 0},
        {"idx": None, "status": None, "extracted": None, "expected": None, "duration_ms": None},
        {"idx": 30, "status": "skipped", "extracted": None, "expected": 5, "duration_ms": -5, "answer_token_count": 3},
        {"idx": 7, "status": "cancelled_by_user", "extracted": 0, "expected": 0, "duration_ms": 1050, "reasoning_token_count": 1, "answer_token_count": 0},
        {"idx": 9, "status": "wrong", "extracted": -3, "expected": 33, "duration_ms": 2500.0, "reasoning_token_count": 5, "answer_token_count": 0},
        {"idx": 4, "status": "correct", "extracted": 100, "expected": 100, "duration_ms": 999999, "reasoning_token_count": 31000, "answer_token_count": 1234},
        {"idx": 5, "status": "correct", "extracted": 1, "expected": 1, "duration_ms": 150, "reasoning_token_count": 1},
    ]
    lines = [{"event": e, "line": public._format_aime_question_line(e)} for e in events]
    statuses = ["correct", "wrong", "abstain", "skipped", None, "correct", "correct", "wrong", "correct", "abstain"]
    grids = []
    for per_question in [
        [],
        [{"idx": i, "status": statuses[(i - 1) % len(statuses)]} for i in range(1, 31)],
        [{"idx": i, "status": "correct"} for i in range(1, 8)],
        [{"idx": i, "status": "wrong"} for i in range(1, 16)],
        [{"idx": 2, "status": "correct"}, {"idx": 5, "status": "skipped"}, {"idx": 13, "status": "wrong"}],
        [{"idx": 1, "status": "wrong"}, {"idx": 1, "status": "correct"}],
        [{"idx": 0, "status": "correct"}],
    ]:
        grids.append({"per_question": per_question, "lines": public._format_aime_grid(per_question)})
    summaries = []
    for summary in [
        {"state": "done", "score": 20, "total": 30, "accuracy": 0.6666666666666666, "duration_ms": 5400000, "model": "Qwen4-35B-A3B", "per_question": grids[1]["per_question"]},
        {"score": 0, "total": 5, "accuracy": None, "duration_ms": None, "per_question": []},
        {"state": "cancelled", "score": 1, "total": 30, "duration_ms": 30000, "model": "", "per_question": [{"idx": 1, "status": "correct"}]},
        {"state": "done", "score": 3, "total": 3, "accuracy": 1, "duration_ms": 0, "model": "m", "per_question": grids[2]["per_question"][:3]},
        {"state": "done", "score": 1, "total": 8, "accuracy": 0.125, "duration_ms": 90000.0, "model": "é-model"},
    ]:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            public._print_aime_summary(summary)
        summaries.append({"summary": summary, "stdout": stdout.getvalue()})
    write(out, "aime_format", {"question_lines": lines, "grids": grids, "summaries": summaries})


# --------------------------------------------------------------------------- AIME runner

RUN_ID = "aime-2026-20261214T150000Z-abc123"
MODEL = "Qwen4-35B-A3B-MTPLX-Optimized-Quality"
BASE_URL = "http://127.0.0.1:8091"


def chunk(reasoning: str | None = None, content: str | None = None, usage: Any = None, stats: Any = None, finish: str | None = None) -> str:
    delta: dict[str, Any] = {}
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if content is not None:
        delta["content"] = content
    body: dict[str, Any] = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    if stats is not None:
        body["mtplx_stats"] = stats
    return "data: " + json.dumps(body)


STATS = {
    "prompt_tokens": 210, "completion_tokens": 812, "cached_tokens": 0, "decode_tok_s": 61.5,
    "request_tok_s": 58.25, "display_decode_tok_s": 60.0, "request_temperature": None,
    "effective_temperature": 0.6, "effective_top_p": 0.95, "effective_top_k": 20,
    "request_enable_thinking": True, "accepted_by_depth": [500, 200], "request_session_bank_bypass": True,
}
USAGE = {"prompt_tokens": 210, "completion_tokens": 812, "total_tokens": 1022, "completion_tokens_details": {"reasoning_tokens": 780}}


def scenario_streams() -> dict[str, list[list[str] | dict[str, Any]]]:
    return {
        "mixed": [
            # q1: reasoning, then a visible answer; stops at the stable commit.
            [
                ": keep-alive",
                chunk(reasoning="Let me think. "),
                chunk(reasoning="Case one gives 17."),
                "",
                chunk(content="We get 17.\n"),
                chunk(content="candidate_answer=17\n"),
                chunk(content="\\boxed{17}"),
                chunk(content=" trailing words that never arrive"),
                chunk(usage=USAGE, stats=STATS, finish="stop"),
                "data: [DONE]",
            ],
            # q2: a wrong boxed answer, usage only, no stats.
            [
                chunk(reasoning="Hmm"),
                chunk(content="So the total is \\boxed{12"),
                chunk(content="3} done"),
                chunk(usage={"prompt_tokens": 50, "completion_tokens": 9}, finish="stop"),
                "data: [DONE]",
            ],
            # q3: reasoning only, never a visible answer (abstain), stats without usage.
            [
                chunk(reasoning="I could not finish \\boxed{5} in reasoning."),
                chunk(stats={"completion_tokens": 4096, "reasoning_tokens": 4096, "request_session_bank_bypass": False, "session_cache_hit": True}, finish="length"),
                "data: not json",
                "data: [DONE]",
            ],
            # q4: no usage at all; token counts are estimated from the text.
            [
                chunk(content="The answer: is unclear "),
                chunk(content="final answer is 42"),
                "data: [DONE]",
            ],
        ],
        "error": [
            [chunk(content="\\boxed{1}."), "data: [DONE]"],
            {"status": 500, "body": '{"error": {"message": "engine failed"}}'},
        ],
    }


class FakeResponse:
    def __init__(self, status: int, lines: list[str], body: str = "") -> None:
        self.status_code = status
        self._lines = lines
        self._body = body

    async def aread(self) -> bytes:
        return self._body.encode()

    async def aiter_lines(self):  # noqa: ANN201 - async generator
        for item in self._lines:
            yield item


class FakeStream:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response

    async def __aenter__(self) -> FakeResponse:
        return self.response

    async def __aexit__(self, *exc: Any) -> None:
        return None


def make_fake_httpx(streams: list[Any], calls: list[dict[str, Any]]) -> types.SimpleNamespace:
    queue = list(streams)

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

        def stream(self, method: str, url: str, json: Any = None, headers: Any = None) -> FakeStream:  # noqa: A002
            calls.append({"kind": "stream", "method": method, "url": url, "json": json, "headers": headers})
            item = queue.pop(0)
            if isinstance(item, dict):
                return FakeStream(FakeResponse(item["status"], [], item["body"]))
            return FakeStream(FakeResponse(200, item))

        async def post(self, url: str, headers: Any = None, **kwargs: Any) -> types.SimpleNamespace:
            calls.append({"kind": "post", "url": url, "headers": headers})
            return types.SimpleNamespace(status_code=200)

    return types.SimpleNamespace(AsyncClient=FakeClient, Timeout=lambda *a, **k: None)


def run_scenario(name: str, streams: list[Any], tmp: Path) -> dict[str, Any]:
    import httpx  # the real module, patched for the run

    calls: list[dict[str, Any]] = []
    fake = make_fake_httpx(streams, calls)
    saved = (httpx.AsyncClient, httpx.Timeout)
    httpx.AsyncClient, httpx.Timeout = fake.AsyncClient, fake.Timeout
    problems = aime_runner.load_dataset()[: len(streams)]
    persist = tmp / name
    try:
        runner = aime_runner.AIMERunner(
            problems=problems,
            model_id=MODEL,
            base_url=BASE_URL,
            run_id=RUN_ID,
            persist_dir=persist,
            chat_metrics_factory=aime_runner._noop_chat_metrics_factory,
        )
        runner._visible_submission_enabled = False
        events: list[dict[str, Any]] = []

        async def go() -> None:
            queue, _ = runner.subscribe()
            task = await runner.start()
            await task
            while not queue.empty():
                events.append(queue.get_nowait())

        asyncio.run(go())
    finally:
        httpx.AsyncClient, httpx.Timeout = saved
    lines = (persist / f"{RUN_ID}.jsonl").read_text(encoding="utf-8").splitlines()
    return {
        "name": name,
        "streams": streams,
        "problem_ids": [p.id for p in problems],
        "calls": calls,
        "rows": [json.loads(x) for x in lines],
        "lines": lines,
        "events": [e for e in events if e.get("event") in {"question_started", "question_done", "run_done", "error"}],
    }


def record_aime_runner(out: Path) -> None:
    scenarios = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, streams in scenario_streams().items():
            scenarios.append(run_scenario(name, streams, Path(tmp)))
    dataset = [
        {"id": p.id, "set": p.set, "year": p.year, "index": p.index, "answer": p.answer, "source": p.source, "problem_sha_prefix": p.problem[:40]}
        for p in aime_runner.load_dataset()
    ]
    problem = aime_runner.load_dataset()[0]
    write(
        out,
        "aime_runner",
        {
            "run_id": RUN_ID,
            "model": MODEL,
            "base_url": BASE_URL,
            "scenarios": scenarios,
            "dataset": dataset,
            "prompts": {
                "thinking": aime_runner.aime_prompt_messages(problem, enable_thinking=True),
                "fast": aime_runner.aime_prompt_messages(problem, enable_thinking=False),
            },
            "volatile_row_keys": ["started_at", "ended_at", "duration_ms"],
            "volatile_summary_keys": ["duration_ms", "ended_at"],
        },
    )


# --------------------------------------------------------------------------- main

SERVE_ROUTES: dict[str, tuple[int, str, str]] = {
    "/ok/health": (200, "application/json", '{"ok": true, "status": "ok", "model": "m"}'),
    "/ok/metrics": (200, "application/json", '{"requests_total": 3, "decode_tok_s": 55.5}'),
    "/down/health": (200, "application/json", '{"ok": false, "status": "loading"}'),
    "/down/metrics": (404, "application/json", '{"error": "no metrics"}'),
    "/text/health": (200, "text/plain", "fine"),
    "/text/metrics": (500, "text/plain", "boom"),
    "/auth/health": (401, "application/json", '{"error": "auth"}'),
    "/auth/metrics": (403, "application/json", '{"error": "auth"}'),
    "/zero/health": (200, "application/json", '{"ok": 0}'),
    "/zero/metrics": (200, "application/json", "[1, 2.5, null]"),
}

SERVE_CASES = [
    ("ok", None, 5),
    ("ok", "flappy", 3),
    ("down", None, 5),
    ("text", None, 5),
    ("auth", "multiturn-flappy", 0),
    ("zero", None, 5),
    ("closed", None, 5),
]


def record_serve(out: Path) -> None:
    """`bench serve` against a local server whose routes are SERVE_ROUTES."""
    import http.server
    import socket
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
            status, kind, body = SERVE_ROUTES.get(self.path, (404, "text/plain", "missing"))
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    port = server.server_address[1]
    cases = []
    try:
        for prefix, suite, turns in SERVE_CASES:
            base = f"http://127.0.0.1:{closed_port}" if prefix == "closed" else f"http://127.0.0.1:{port}/{prefix}"
            args = types.SimpleNamespace(url=base + "/", suite=suite, turns=turns)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = public._cmd_bench_serve(args)
            cases.append(
                {
                    "prefix": prefix,
                    "suite": suite,
                    "turns": turns,
                    "stdout": stdout.getvalue().replace(base, "{base}"),
                    "exit": code,
                }
            )
    finally:
        server.shutdown()
    write(out, "serve", {"routes": SERVE_ROUTES, "cases": cases})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", nargs="*", help="record only these areas")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    areas = {
        "pyjson": record_pyjson,
        "jsoncheck": record_jsoncheck,
        "validators": record_validators,
        "quality": record_quality,
        "aime_grade": record_aime,
        "aime_declared": record_aime_declared,
        "suites": record_suites,
        "envelope": record_envelope,
        "compare": record_compare,
        "aime_format": record_aime_format,
        "aime_runner": record_aime_runner,
        "serve": record_serve,
    }
    for name, fn in areas.items():
        if args.only and name not in args.only:
            continue
        fn(args.out)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    write(
        args.out,
        "index",
        {
            "python": sys.version.split()[0],
            "commit": commit,
            "recorded_at": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "areas": sorted(areas),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
