#!/usr/bin/env python3
"""Exercise the new classifier on synthetic rows: each case must produce the verdict it
names, so a classifier that always answers the same way cannot pass."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lut4_token_gate as g  # noqa: E402


def row(arm, name, py, rs, pfin="stop", rfin="stop", repeats=("same", "same")):
    return {
        "arm": arm,
        "name": name,
        "python": {"text": py, "finish_reason": pfin},
        "rust": {"text": rs, "finish_reason": rfin},
        "identical": py == rs and pfin == rfin,
        "repeat_ok": {"python": repeats[0] == "same", "rust": repeats[1] == "same"},
    }


def check(label, got, want):
    status = "ok" if got == want else "FAIL"
    print(f"  [{status}] {label}: {got!r}" + ("" if status == "ok" else f" want {want!r}"))
    return status == "ok"


prompts = [{"name": "p"}]
cases = []

# 1. Both sides agree outright.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "B", "B")]
cases.append(check(
    "agreeing arm", g.lane_attribution(["stock", "paired"], prompts, rows)["paired"]["headline"], "agree"))

# 2. Only Python's text moved when the lane came on: the 2026-12-24 shape.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "B", "A")]
at = g.lane_attribution(["stock", "paired"], prompts, rows)
cases.append(check("python moved, port inert", at["paired"]["headline"], "python_lane_only"))
cases.append(check("  and nothing is unexplained", at["paired"]["unexplained"], 0))

# 3. Only the port moved.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "A", "C")]
cases.append(check("port moved, python inert",
                   g.lane_attribution(["stock", "paired"], prompts, rows)["paired"]["headline"],
                   "port_lane_only"))

# 4. Both moved and still disagree.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "B", "C")]
cases.append(check("both moved",
                   g.lane_attribution(["stock", "paired"], prompts, rows)["paired"]["headline"],
                   "both_moved"))

# 5. Neither side's text moved when the lane came on, yet the sides differ. That shape
# necessarily carries a stock arm that already disagreed — if nothing moved and stock agreed
# the fused texts are equal by construction — so this is the one case that is a numerics
# claim, and `both_moved` above must not be confused with it.
rows = [row("stock", "p", "A", "B"), row("paired", "p", "A", "B")]
at = g.lane_attribution(["stock", "paired"], prompts, rows)
cases.append(check("neither moved, sides differ", at["paired"]["headline"], "unexplained_numerics"))
cases.append(check("  counted as unexplained", at["paired"]["unexplained"], 1))

# 5b. A stale `identical` flag must not erase a disagreement: the classifier reads the texts.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "Z", "Y")]
rows[1]["identical"] = True  # as a caller that compared before writing the texts would leave it
cases.append(check("stale identical flag ignored",
                   g.lane_attribution(["stock", "paired"], prompts, rows)["paired"]["headline"],
                   "both_moved"))

# 6. No stock control: undetermined, never a guess.
at = g.lane_attribution(["paired"], prompts, [row("paired", "p", "B", "A")])
cases.append(check("no control arm", at["paired"]["headline"], "undetermined"))
cases.append(check("  with the missing control named", "stock" in at["paired"]["reason"], True))

# 7. A stop-reason difference alone counts as a moved text, not as agreement.
rows = [row("stock", "p", "A", "A", pfin="stop", rfin="stop"),
        row("paired", "p", "A", "A", pfin="length", rfin="stop")]
cases.append(check("finish reason alone moves the verdict",
                   g.lane_attribution(["stock", "paired"], prompts, rows)["paired"]["headline"],
                   "python_lane_only"))

# 8. The stock arm's own disagreement is unexplained by construction.
rows = [row("stock", "p", "A", "B")]
cases.append(check("stock arm disagreement is numerics",
                   g.lane_attribution(["stock"], prompts, rows)["stock"]["headline"],
                   "unexplained_numerics"))

# 9. arm_collapses must not call two arms identical when nothing was run.
cases.append(check("empty prompts collapse nothing",
                   g.arm_collapses(["stock", "paired"], [], []), []))
cases.append(check("one arm collapses nothing",
                   g.arm_collapses(["stock"], prompts, [row("stock", "p", "A", "A")]), []))
rows = [row("stock", "p", "A", "A"), row("paired", "p", "B", "B")]
cases.append(check("differing arms are not collapsed",
                   g.arm_collapses(["stock", "paired"], prompts, rows), []))
rows = [row("stock", "p", "A", "A"), row("paired", "p", "A", "A")]
cases.append(check("identical arms are named",
                   len(g.arm_collapses(["stock", "paired"], prompts, rows)), 1))

# 9b. A side that will not repeat its own greedy answer invalidates the comparison, whatever
#     else the row looks like: the same texts, the same lanes, and no verdict.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "B", "A", repeats=("drift", "same"))]
cases.append(check(
    "a drifting side outranks the lane story",
    g.lane_attribution(["stock", "paired"], prompts, rows)["paired"]["headline"],
    "unreproducible"))
rows = [row("stock", "p", "A", "B", repeats=("same", "drift"))]
cases.append(check("the port drifting is caught too",
                   g.lane_attribution(["stock"], prompts, rows)["stock"]["headline"],
                   "unreproducible"))

# 9c. The in-process reference leg: the port's served text *is* Python's in-process text, while
#     Python's served text is something else. That is the shape measured on 2026-12-24, and it is
#     not a port defect. A reference that matches both Python arms must not excuse anything.
rows = [row("stock", "p", "X", "Y")]
ref = {"status": "ok", "texts": {"p": "Y"}}
cases.append(check("port equals in-process, served python moved",
                   g.lane_attribution(["stock"], prompts, rows, ref)["stock"]["headline"],
                   "python_served_runtime"))
rows = [row("stock", "p", "Y", "X")]
cases.append(check("port is the one that moved against in-process",
                   g.lane_attribution(["stock"], prompts, rows, ref)["stock"]["headline"],
                   "unexplained_numerics"))
rows = [row("stock", "p", "X", "Y")]
cases.append(check("a failed reference excuses nothing",
                   g.lane_attribution(["stock"], prompts, rows, {"status": "failed"})["stock"]["headline"],
                   "unexplained_numerics"))
cases.append(check("no reference at all excuses nothing",
                   g.lane_attribution(["stock"], prompts, rows)["stock"]["headline"],
                   "unexplained_numerics"))

# 9d. The answer split. The reference record carries the whole greedy stream, so a prompt that
#     finished thinking is compared on its answer, and one that never got there is left whole.
marker = g.CLOSE_THINKING
cases.append(check("marker length is the template's", len(marker), 8))
cases.append(check("split on the answer", g.after_thinking("preamble" + marker + "answer"), "answer"))
cases.append(check("stream with no marker stays whole", g.after_thinking("no marker here"), "no marker here"))
cases.append(check("None stays None", g.after_thinking(None), None))
cases.append(check("split takes the last marker",
                   g.after_thinking("a" + marker + "b" + marker + "c"), "c"))

# 9e. The reference is the last check, not the first: a one-sided lane must still be reported as
#     a lane even when the port also happens to match the reference, and a reference that matches
#     Python's served text too excuses nothing.
rows = [row("stock", "p", "A", "A"), row("paired", "p", "B", "A")]
ref = {"status": "ok", "texts": {"p": "A"}}
cases.append(check("the lane story outranks the reference",
                   g.lane_attribution(["stock", "paired"], prompts, rows, ref)["paired"]["headline"],
                   "python_lane_only"))
rows = [row("stock", "p", "A", "B"), row("paired", "p", "A", "B")]
cases.append(check("a fused arm the reference explains",
                   g.lane_attribution(["stock", "paired"], prompts, rows,
                                      {"status": "ok", "texts": {"p": "B"}})["paired"]["headline"],
                   "python_served_runtime"))
# Both sides already agree in that fixture, so nothing is left for a reference to excuse; the case
# that matters is a reference that matches Python's side instead of the port's, which must not
# clear a disagreement.
rows = [row("stock", "p", "A", "B"), row("paired", "p", "A", "B")]
ref_py = {"status": "ok", "texts": {"p": "A"}}
cases.append(check("a reference matching python's side excuses nothing",
                   g.lane_attribution(["stock", "paired"], prompts, rows, ref_py)["paired"]["headline"],
                   "unexplained_numerics"))

# 10. first_difference: None, the index, or the shorter length on a prefix.
cases.append(check("equal texts", g.first_difference("abc", "abc"), None))
cases.append(check("differing text", g.first_difference("abc", "abd"), 2))
cases.append(check("prefix", g.first_difference("abc", "ab"), 2))
cases.append(check("None vs text", g.first_difference(None, "ab"), 0))

print(f"\n{sum(cases)}/{len(cases)} pass")
raise SystemExit(0 if all(cases) else 1)
