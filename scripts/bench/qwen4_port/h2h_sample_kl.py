#!/usr/bin/env python3
"""Head-to-head sampled distribution: Python's served lane against the port's.

    # A phase, no window needed — point at a server that is already up:
    python3 scripts/bench/qwen4_port/h2h_sample_kl.py collect \
        --url http://127.0.0.1:8003 --arm python --draws 1500 --out draws.jsonl

    # B phase, inside a model-load window, the same prompts and settings:
    python3 .../h2h_sample_kl.py collect --serve /path/to/mtplx-rs \
        --serve-args "--block-width 8 --sampled-speculation" --arm rust_chain ...

    python3 .../h2h_sample_kl.py analyze --draws draws.jsonl --json-out report.json

Why a head-to-head at all. `kl --gate chain` (PR #21) scored the drafted lane
against the port's *own* one-token arm, so it could never see a wrong sampling law
or a logits difference upstream of the sampler — it proved the round preserves
whatever `p` is, not that `p` is Python's. This closes that half.

Three arms, deliberately. `python` is production's served lane (turbo profile:
`/health` says its 4-bit `vk_k` verify kernels are "argmax- and
sampler-distribution-validated, not bit-exact vs stock"), `rust_ar` is the port
without drafting, `rust_chain` with it. A python-vs-rust_chain gap that is absent
python-vs-rust_ar is the chain; a gap present in both is the sampler law or the
trunk's numerics. Without the middle arm the two are indistinguishable.

What is compared. Position 0 only — the first streamed token after the shared
prompt. That is the one position where both runtimes are teacher-forced by
construction: identical prefix, identical logits row, so their token histograms
estimate the same distribution. Deeper positions diverge the moment a draw
differs, which is expected behaviour for two correct samplers and not a defect, so
they cannot be pooled without inventing a shared history.

Prompts are chosen for spread before any draw is spent, because at production's
settings most first tokens are deterministic: `screen` counts the distinct atoms in
a small pilot and keeps only prompts whose target actually has several tokens to
choose between. A gate run on one-hot rows proves nothing, which PR #21 learned the
hard way.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.parse
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_port_fixes import split_extra  # noqa: E402

SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

# Prompts whose opening is genuinely undecided: a list to begin, a joke to land,
# a continuation that could go several ways. Kept short so the first token is a
# real choice rather than a format echo.
CANDIDATE_PROMPTS = {
    "list-open": "Name three things that always slow down a busy machine:",
    "joke": "Write a one-line joke about caching:",
    "story": "Begin a story with the sentence: The last train was",
    "synonym": "Give me a single word that means 'reluctant':",
    "guess": "I'm thinking of a number between 1 and 10. It is",
    "translate": "Translate into French, one word only: dog =",
    "colour": "The colour of a clear midday sky is",
    "opposite": "The opposite of 'abundant' is",
    "finish": "She opened the door and saw",
    "recommend": "The best book I read recently was",
    # Prompts whose answer is one short word with no obvious winner: with the
    # reasoning channel off these put real mass on several distinct openings,
    # which is what a distributional comparison needs.
    "fruit": "Name one fruit. One word only:",
    "planet": "Name one planet. One word only:",
    "verb-run": "A synonym for 'run', one word:",
    "big": "A single word meaning very large:",
    "fast": "One word meaning extremely fast:",
    "metal": "Name one metal. One word:",
    "ocean": "Name one ocean. One word:",
    "prime": "Name a prime number under 20:",
}


def stream_pieces(url: str, prompt: str, max_tokens: int, seed: int,
                  thinking: bool = True) -> list[str]:
    """The streamed token pieces of one sampled chat send, in order.

    `thinking=False` matters more than it looks: with the reasoning channel on,
    production's first token is "The" at every seed and every temperature, and the
    ten tokens after it are boilerplate that repeats within a shared prefix. The
    distribution the gate needs is in the answer, not the preamble.
    """
    target = urllib.parse.urlsplit(url)
    payload = {"messages": [{"role": "user", "content": prompt}], "stream": True,
               "max_tokens": max_tokens, "seed": seed, **SAMPLED}
    if not thinking:
        payload["enable_thinking"] = False
    body = json.dumps(payload)
    conn = http.client.HTTPConnection(target.hostname, target.port, timeout=180)
    conn.request("POST", "/v1/chat/completions", body,
                 {"Content-Type": "application/json",
                  **({"Host": target.netloc} if target.hostname == "localhost" else {})})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read()[:200]!r}")
    pieces: list[str] = []
    for raw in response:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            # The Qwen4 packs answer on `reasoning_content`; a reader that looks
            # only at `content` silently collects nothing.
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                pieces.append(piece)
    conn.close()
    return pieces


def cmd_screen(args: argparse.Namespace) -> int:
    """How much spread each candidate prompt's first token actually has."""
    counts: dict[str, Counter] = {}
    for name, prompt in CANDIDATE_PROMPTS.items():
        hist: Counter = Counter()
        for seed in range(args.pilot):
            try:
                pieces = stream_pieces(args.url, prompt, 1, seed + 1, not args.no_thinking)
            except (RuntimeError, TimeoutError, OSError) as error:
                print(f"  {name}: {error}", flush=True)
                continue
            if pieces:
                hist[pieces[0]] += 1
        counts[name] = hist
        atoms = len(hist)
        total = sum(hist.values()) or 1
        top = hist.most_common(1)[0][1] / total if hist else 0.0
        print(f"  {name:12s} atoms {atoms:3d}  top-1 mass {top:.3f}  n {total}", flush=True)
    kept = [n for n, h in counts.items() if len(h) >= 3]
    print(f"kept {len(kept)} prompts with >=3 atoms: {kept}")
    if args.out:
        Path(args.out).write_text(json.dumps({k: dict(v) for k, v in counts.items()}) + "\n")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    url = args.url
    child = None
    log = None
    if args.serve:
        env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
        # split_extra is the harness's own: tokens of the form KEY=VALUE become
        # environment, the rest are serve arguments. Hand-rolling that split here
        # would be a second rule for the same string.
        extra = split_extra(args.serve_args, env)
        command = [args.serve, "serve", "--pack", args.pack,
                   "--port", str(args.port), *extra]
        log = Path(f"{args.out}.{args.arm}.log").open("w")
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        url = f"http://127.0.0.1:{args.port}"
        deadline = time.time() + 600
        while True:
            if child.poll() is not None:
                raise RuntimeError(f"server exited {child.returncode}; see {log.name}")
            if time.time() > deadline:
                raise RuntimeError("server never became ready")
            try:
                with http.client.HTTPConnection("127.0.0.1", args.port, timeout=5) as probe:
                    probe.request("GET", "/health")
                    body = json.loads(probe.getresponse().read())
                if body.get("status") == "ok":
                    print(f"  {args.arm}: {json.dumps({k: body.get(k) for k in (
                        'generation_mode', 'sampled_speculation', 'block_width')})}", flush=True)
                    if args.require_speculation is not None and "sampled_speculation" in body:
                        if bool(body["sampled_speculation"]) != args.require_speculation:
                            raise RuntimeError(
                                f"arm {args.arm} claims sampled_speculation="
                                f"{bool(body['sampled_speculation'])}, wanted "
                                f"{args.require_speculation}"
                            )
                    break
            except (ConnectionError, OSError, json.JSONDecodeError):
                pass
            time.sleep(1)

    names = args.prompt or list(CANDIDATE_PROMPTS)
    try:
        with Path(args.out).open("a") as sink:
            for name in names:
                began = time.time()
                hist: Counter = Counter()
                errors = 0
                sequences: list[list[str]] = []
                for seed in range(args.draws):
                    try:
                        pieces = stream_pieces(url, CANDIDATE_PROMPTS[name], args.tokens,
                                               seed + 1, not args.no_thinking)
                    except (RuntimeError, TimeoutError, OSError):
                        errors += 1
                        continue
                    if pieces:
                        sequences.append(pieces)
                hist.update(pieces[0] for pieces in sequences if pieces)
                row = {"arm": args.arm, "prompt": name, "url": url,
                       "draws": len(sequences), "errors": errors,
                       # The whole completion, not its first token: position 0 on
                       # this pack is "The" at every seed and every temperature,
                       # so the comparison has to be conditioned on a shared
                       # prefix further in, where the distribution actually has
                       # spread. `analyze` does that bucketing.
                       "sequences": sequences,
                       "first_atoms": len(hist),
                       "seconds": round(time.time() - began, 1),
                       "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "load": round(load_average(), 2)}
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                print(f"  {args.arm}/{name}: {row['draws']} draws, {len(hist)} atoms, "
                      f"{row['seconds']}s, {errors} errors", flush=True)
    finally:
        if child is not None:
            child.terminate()
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
        if log is not None:
            log.close()
    return 0


def load_average() -> float:
    return os.getloadavg()[0]


def chi_square_p(stat: float, df: int) -> float:
    """Upper tail of a chi-square, from the regularised incomplete gamma."""
    if df <= 0 or stat <= 0.0:
        return 1.0
    a, x = df / 2.0, stat / 2.0

    def lgamma(v: float) -> float:
        c = [0.9999999999998099, 676.5203681218851, -1259.1392167224028,
             771.3234287776531, -176.61502916835897, 12.507343278686905,
             -0.13857109526572012, 9.984369578019572e-6, 1.5056327314897333e-7]
        t = v + 7.5
        ag = c[0] + sum(ci / (v + i) for i, ci in enumerate(c) if i > 0)
        return (0.5 * math.log(2 * math.pi) + (v + 0.5) * math.log(t) - t
                + math.log(ag) - math.log(v))

    if x < a + 1.0:
        term = total = 1.0 / a
        for n in range(1, 500):
            term *= x / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        lower = total * math.exp(-x + a * math.log(x) - lgamma(a))
        return max(0.0, min(1.0, 1.0 - lower))
    tiny, b, d = 1e-300, x + 1.0 - a, 1e-300
    d = 1.0 / b
    h = d
    c = 1.0 / tiny
    for n in range(1, 500):
        an = -n * (n - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - lgamma(a)) * h))


def fit(expected: dict[str, float], seen: Counter, n: int) -> tuple[float, int, float]:
    """Pearson's statistic of one arm's draws against a reference proportion."""
    atoms = set(expected) | set(seen)
    stat = 0.0
    for atom in atoms:
        want = expected.get(atom, 0.0) * n
        if want > 0:
            gap = seen.get(atom, 0) - want
            stat += gap * gap / want
    df = len([a for a in atoms if expected.get(a, 0.0) > 0]) - 1
    return stat, max(df, 1), chi_square_p(stat, max(df, 1))


def bootstrap_floor(hist: Counter, draws: int = 400) -> tuple[float, float]:
    """KL between two independent multinomials of the same size from the same
    proportions — the noise a correct pair of arms must show anyway."""
    total = sum(hist.values())
    if total < 30 or len(hist) < 2:
        return float("nan"), float("nan")
    atoms = sorted(hist)
    weights = [hist[a] / total for a in atoms]
    rng = random.Random(20261219)
    values: list[float] = []
    for _ in range(draws):
        a: Counter = Counter()
        b: Counter = Counter()
        for _ in range(min(total, 4000)):
            a[rng.choices(atoms, weights)[0]] += 1
            b[rng.choices(atoms, weights)[0]] += 1
        values.append(kl(a, b))
    values.sort()
    return values[len(values) // 2], values[min(len(values) - 1, int(len(values) * 0.95))]


def kl(p: Counter, q: Counter) -> float:
    tp, tq = sum(p.values()), sum(q.values())
    if not tp or not tq:
        return float("nan")
    atoms = set(p) | set(q)
    out = 0.0
    for atom in atoms:
        pv = p.get(atom, 0) / tp + 0.5 / tp
        qv = q.get(atom, 0) / tq + 0.5 / tq
        out += pv * math.log(pv / qv)
    return out


def conditional_pairs(sequences: list[list[str]], prefix: tuple[str, ...],
                     depth: int) -> Counter:
    """The token at `depth` among the runs whose first `len(prefix)` tokens are
    `prefix`. Conditioning is what makes two differently-seeded samplers
    comparable: unconditionally their contexts diverge, so their marginals at
    position k mix many different logits rows."""
    out: Counter = Counter()
    for pieces in sequences:
        if len(pieces) > depth and tuple(pieces[:depth]) == prefix:
            out[pieces[depth]] += 1
    return out


def cmd_analyze(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.draws).read_text().splitlines() if line.strip()]
    seq: dict[tuple[str, str], list[list[str]]] = {}
    for row in rows:
        seq.setdefault((row["arm"], row["prompt"]), []).extend(row.get("sequences", []))
    prompts = sorted({prompt for _, prompt in seq})
    report = {"min_bucket": args.min_bucket, "depths": [], "verdict": "nothing compared"}
    all_p: list[float] = []
    ratios: list[tuple[float, float]] = []
    for prompt in prompts:
        reference = seq.get(("python", prompt), [])
        if not reference:
            continue
        longest = max((len(x) for x in reference), default=0)
        # Depth 0 is the first answer token. It needs no shared prefix at all:
        # both arms were handed the same prompt, so their histograms estimate the
        # same row. With the reasoning preamble off this is where the spread is.
        for depth in range(0, min(longest, args.max_depth) + 1):
            counts = Counter(tuple(x[:depth]) for x in reference if len(x) > depth)
            if not counts:
                break
            prefix, held = counts.most_common(1)[0]
            py = conditional_pairs(reference, prefix, depth)
            n_py = sum(py.values())
            if n_py < args.min_bucket:
                continue
            proportions = {atom: count / n_py for atom, count in py.items()}
            entry = {"prompt": prompt, "depth": depth,
                     "prefix": "".join(prefix)[:70] or "(the prompt itself)",
                     "prefix_share": round(held / len(reference), 3),
                     "python_n": n_py, "python_atoms": len(py),
                     "python_top_share": round(max(py.values()) / n_py, 3),
                     "arms": {}}
            if len(py) < 2:
                entry["note"] = "reference bucket is one-hot at this depth"
                report["depths"].append(entry)
                continue
            floor_med, _floor_p95 = bootstrap_floor(py)
            entry["noise_floor_median_kl"] = (None if floor_med != floor_med
                                              else round(floor_med, 6))
            for arm in ("rust_ar", "rust_chain"):
                other = seq.get((arm, prompt))
                if not other:
                    continue
                hist = conditional_pairs(other, prefix, depth)
                n = sum(hist.values())
                if n < args.min_bucket:
                    continue
                stat, df, p_value = fit(proportions, hist, n)
                divergence = kl(py, hist)
                entry["arms"][arm] = {
                    "n": n, "atoms": len(hist),
                    "atoms_only_here": sorted(a for a in hist if a not in py)[:4],
                    "atoms_only_python": sorted(a for a in py if a not in hist)[:4],
                    "kl": round(divergence, 6),
                    "chi2": round(stat, 1), "df": df, "p_value": round(p_value, 5),
                }
                all_p.append(p_value)
                if floor_med == floor_med and floor_med > 0:
                    ratios.append((divergence, floor_med))
            report["depths"].append(entry)
    worst = min(all_p) if all_p else None
    report["comparisons"] = len(all_p)
    report["smallest_p"] = worst
    if ratios:
        observed = sum(o for o, _ in ratios)
        expected = sum(e for _, e in ratios)
        report["kl_over_noise_floor"] = round(observed / expected, 3)
    if worst is None:
        report["verdict"] = "no depth had a shared bucket of the minimum size"
    elif worst > 0.001:
        report["verdict"] = "matched Python's served distribution at every tested depth"
    else:
        report["verdict"] = "diverged from Python at some depth"
    print(json.dumps(report, indent=1))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=1) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    screen = sub.add_parser("screen", help="count first-token atoms per prompt")
    screen.add_argument("--url", required=True)
    screen.add_argument("--pilot", type=int, default=120)
    screen.add_argument("--no-thinking", dest="no_thinking", action="store_true")
    screen.add_argument("--out")
    screen.set_defaults(func=cmd_screen)
    collect = sub.add_parser("collect", help="draw first tokens from one arm")
    collect.add_argument("--url", help="an already-running server")
    collect.add_argument("--serve", help="mtplx-rs to start")
    collect.add_argument("--serve-args", default="")
    collect.add_argument("--pack")
    collect.add_argument("--port", type=int, default=8095)
    collect.add_argument("--no-thinking", dest="no_thinking", action="store_true")
    collect.add_argument("--arm", required=True, choices=("python", "rust_ar", "rust_chain"))
    collect.add_argument("--draws", type=int, default=1200)
    collect.add_argument("--tokens", type=int, default=12,
                        help="tokens per drawn completion; deeper positions are where "
                             "the first-token collapse is not in the way")
    collect.add_argument("--prompt", action="append", default=[])
    collect.add_argument("--out", required=True)
    collect.add_argument("--require-speculation", dest="require_speculation",
                         type=lambda v: v.lower() in ("1", "true", "yes", "on"))
    collect.set_defaults(func=cmd_collect)
    analyze = sub.add_parser("analyze", help="compare the collected histograms")
    analyze.add_argument("--draws", required=True)
    analyze.add_argument("--json-out")
    analyze.add_argument("--min-bucket", type=int, default=250,
                        help="fewest completions a shared prefix must hold on both sides")
    analyze.add_argument("--max-depth", type=int, default=11)
    analyze.set_defaults(func=cmd_analyze)
    args = ap.parse_args()
    if args.command == "collect" and not (args.url or args.serve):
        ap.error("collect needs --url or --serve")
    if args.command == "collect" and args.serve and not args.pack:
        ap.error("--serve needs --pack")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
