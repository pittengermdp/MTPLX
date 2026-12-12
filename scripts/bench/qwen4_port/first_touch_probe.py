"""Tell a first-touch cost from a per-shape cost on a running `mtplx-rs serve`.

It sends text A twice, then text B (fresh text of the same token count) twice. A cost that
follows the shape is paid once, by A's first send; one that follows the content, such as PLE
n-gram rows read from the SSD on first touch, is paid again by B's first send. For each
request it prints the wall-clock window (epoch seconds, to line up with a samply profile),
the time to the first token, and the deltas of:
- the server's user and system CPU time;
- the CPU time of every MTLCompilerService process (Metal compiles shaders there, outside
  the server);
- system-wide page-ins from vm_stat (16 KiB pages read from disk).

Run it from the repository root with the runtime venv's Python, against a server started
alone (under `samply record` to get stacks too, then see samply_window.py):
    python scripts/bench/qwen4_port/first_touch_probe.py <pack> <port> <server pid> <prompt tokens>
"""

import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent


def bench() -> ModuleType:
    """The full-model benchmark driver beside this file, for its prompts and HTTP client."""
    sys.path.insert(0, str(HERE))
    return importlib.import_module("bench_port_fixes")


def seconds(field: str) -> float:
    """`ps` CPU time ([[dd-]hh:]mm:ss.cc) in seconds."""
    total = 0.0
    for part in field.replace("-", ":").split(":"):
        total = total * 60 + float(part)
    return total


def counters(pid: int) -> dict:
    line = subprocess.run(["ps", "-o", "utime=,stime=", "-p", str(pid)],
                          capture_output=True, text=True).stdout.split()
    compiler = 0.0
    out = subprocess.run(["ps", "-Ao", "time=,comm="], capture_output=True, text=True).stdout
    for row in out.splitlines():
        cpu, _, comm = row.strip().partition(" ")
        if "MTLCompilerService" in comm:
            compiler += seconds(cpu)
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pageins = next(int(r.split()[-1].rstrip(".")) for r in vm.splitlines() if r.startswith("Pageins"))
    return {"user_s": seconds(line[0]), "sys_s": seconds(line[1]), "compiler_s": compiler,
            "pageins": pageins}


def fresh_texts(repo: Path, pack: Path, n: int) -> tuple[str, str]:
    """Two disjoint n-token cuts of the repository's Python sources: text the sweep never sends."""
    from tokenizers import Tokenizer  # the runtime venv has it

    tokenizer = Tokenizer.from_file(str(pack / "tokenizer-compat" / "tokenizer.json"))
    text = ""
    for path in sorted(repo.glob("mtplx/**/*.py")):
        text += path.read_text(errors="replace") + "\n\n"
        if len(text) > 40 * n:
            break
    ids = tokenizer.encode(text).ids
    if len(ids) < 2 * n:
        raise SystemExit(f"only {len(ids)} tokens of source text, need {2 * n}")
    return tokenizer.decode(ids[:n]), tokenizer.decode(ids[n:2 * n])


def main() -> None:
    pack, port, pid, n = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    b = bench()
    b.request(port, [{"role": "user", "content": b.SHORT_PROMPT}], 32)  # warm-up
    text_a, text_b = fresh_texts(b.REPO, pack, n)
    for name, text in (("A-first", text_a), ("A-repeat", text_a), ("B-first", text_b), ("B-repeat", text_b)):
        messages = [{"role": "user", "content": text + b.LONG_QUESTION}]
        before = counters(pid)
        start = time.time()
        run = b.request(port, messages, 16)
        end = time.time()
        after = counters(pid)
        delta = {k: round(after[k] - before[k], 3) for k in before}
        print(json.dumps({"name": name, "start": start, "end": end, "prompt_tokens": run["prompt_tokens"],
                          "ttft_s": run["ttft_s"], **delta}), flush=True)


if __name__ == "__main__":
    main()
