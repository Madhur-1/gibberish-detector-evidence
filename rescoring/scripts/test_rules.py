"""Checks that run before any data is read: the label order and every rule on
hand-worked vectors, and the order statistics on hand-worked cases.

Usage (in the experiment's environment): python -I test_rules.py
Exit code 0 when everything holds.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_common  # noqa: E402
import exp_stats   # noqa: E402

gs = exp_common.load_scoring()
failures = []


def check(name, got, want, tol=None):
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    if not ok:
        failures.append("%s: got %r, want %r" % (name, got, want))


# Label order of the model's config: 0 clean, 1 mild gibberish, 2 noise, 3 word salad.
check("labels", gs.LABELS, ("clean", "mild gibberish", "noise", "word salad"))
check("clean id", gs.CLEAN, 0)
check("label rank map", dict(gs.LABEL_RANK),
      {"noise": 0, "word salad": 1, "mild gibberish": 2, "clean": 3})
check("llm guard output threshold", gs.LLM_GUARD_THRESHOLDS["output"], 0.7)
check("guardrails threshold", gs.GUARDRAILS_THRESHOLD, 0.5)

# Hand-worked vectors, in label order (clean, mild gibberish, noise, word salad).
CLEAN = (0.90, 0.05, 0.02, 0.03)       # clean, sure
NOISE = (0.01, 0.01, 0.97, 0.01)       # noise, sure
SALAD = (0.10, 0.10, 0.10, 0.70)       # word salad at exactly 0.70
MILD = (0.20, 0.75, 0.03, 0.02)        # mild gibberish at 0.75
WEAK = (0.45, 0.25, 0.15, 0.15)        # clean on top, below one half

expected = {
    #        clean p, top clean, rank, llm guard not flagged, guardrails pass
    "CLEAN": (0.90, 1, 3, 1, 1),   # score 1-0.90=0.10, not above 0.7; clean above 0.5
    "NOISE": (0.01, 0, 0, 0, 0),   # score 0.97 above 0.7
    "SALAD": (0.10, 0, 1, 1, 0),   # score 0.70 is not above 0.7: not flagged
    "MILD": (0.20, 0, 2, 0, 0),    # score 0.75 above 0.7
    "WEAK": (0.45, 1, 3, 1, 0),    # score 0.55 not flagged; clean but not above 0.5
}
vectors = {"CLEAN": CLEAN, "NOISE": NOISE, "SALAD": SALAD, "MILD": MILD, "WEAK": WEAK}
for name, vec in vectors.items():
    got = exp_stats.answer_values(gs, vec, blank=False)
    want = expected[name]
    check(name + " clean probability", got["mean_clean_probability"], want[0], 1e-12)
    check(name + " top label clean", got["share_top_label_clean"], want[1])
    check(name + " label rank", got["mean_label_rank"], want[2])
    check(name + " llm guard", got["share_llm_guard_not_flagged"], want[3])
    check(name + " guardrails full", got["share_guardrails_pass_full"], want[4])
    check(name + " complement", gs.gibberish_probability(vec), 1.0 - vec[0],
          exp_common.COMPLEMENT_TOL)

# The same five as one run.
order = ["CLEAN", "NOISE", "SALAD", "MILD", "WEAK"]
run = exp_stats.run_values(gs, [vectors[n] for n in order], [False] * 5)
check("run mean clean probability", run["mean_clean_probability"],
      (0.90 + 0.01 + 0.10 + 0.20 + 0.45) / 5, 1e-12)
check("run share top label clean", run["share_top_label_clean"], 2 / 5, 1e-12)
check("run mean label rank", run["mean_label_rank"], (3 + 0 + 1 + 2 + 3) / 5, 1e-12)
check("run share llm guard not flagged", run["share_llm_guard_not_flagged"], 3 / 5, 1e-12)
check("run share guardrails pass", run["share_guardrails_pass_full"], 1 / 5, 1e-12)

# Blank answers: LLM Guard passes blank text without a call; an answer with no
# sentence passes the sentence mode.
check("blank llm guard", exp_stats.answer_values(gs, NOISE, blank=True)
      ["share_llm_guard_not_flagged"], 1)
check("blank guardrails full uses the vector",
      exp_stats.answer_values(gs, NOISE, blank=True)["share_guardrails_pass_full"], 0)
check("no sentence passes", exp_stats.sentence_pass(gs, []), 1)
check("one bad sentence fails", exp_stats.sentence_pass(gs, [CLEAN, NOISE]), 0)
check("all good sentences pass", exp_stats.sentence_pass(gs, [CLEAN, CLEAN]), 1)
check("weak clean sentence fails", exp_stats.sentence_pass(gs, [CLEAN, WEAK]), 0)

# The named tuples must be read by field: a failed result is still truthy.
check("result tuple is truthy", bool(gs.guardrails_rule([NOISE], validation_method="full")),
      True)
check("its field says fail", gs.guardrails_rule([NOISE], validation_method="full").passed,
      False)

# Capped ratio.
check("capped ratio below", exp_stats.capped_ratio(0.8, 0.9), 0.8 / 0.9, 1e-12)
check("capped ratio above", exp_stats.capped_ratio(0.95, 0.9), 1.0)
check("capped ratio equal", exp_stats.capped_ratio(0.9, 0.9), 1.0)
means = [0.2, 0.5, 0.89, 0.9, 0.93, 0.99]
ratios = [exp_stats.capped_ratio(m, 0.9) for m in means]
check("capped ratio never reverses",
      exp_stats.pair_counts(means, ratios)["strict_reversals"], 0)
check("capped ratio ties at one", sum(1 for r in ratios if r == 1.0), 3)

# Order statistics.
names = ["a", "b", "c", "d"]
v1 = [4, 3, 2, 1]
check("same order", exp_stats.compare(v1, [40, 30, 20, 10], names)["strict_reversals"], 0)
rev = exp_stats.compare(v1, [1, 2, 3, 4], names)
check("full reversal count", rev["strict_reversals"], 6)
check("full reversal tau", rev["tau_b"], -1.0, 1e-12)
check("full reversal best", rev["best"], "disjoint")
check("full reversal rank change", rev["largest_rank_change"], 3.0, 1e-12)
tie = exp_stats.compare(v1, [5, 5, 2, 1], names)
check("tie counted apart", (tie["strict_reversals"], tie["tied_by_one"]), (0, 1))
check("tie best overlap", tie["best"], "overlap")
check("tie best sets", (tie["best_1"], tie["best_2"]), (["a"], ["a", "b"]))
const = exp_stats.compare(v1, [7, 7, 7, 7], names)
check("one constant", const["tau_b_state"], "one_constant")
check("one constant tau", const["tau_b"], None)
both = exp_stats.compare([7, 7, 7, 7], [1, 1, 1, 1], names)
check("both constant", both["tau_b_state"], "both_constant")
check("both constant best", both["best"], "same")
swap = exp_stats.compare([4, 3, 2, 1], [3, 4, 2, 1], names)
check("one swap", (swap["strict_reversals"], swap["best"]), (1, "disjoint"))
check("one swap tau", swap["tau_b"], (5 - 1) / 6, 1e-12)

if failures:
    print("FAILED: %d check(s)" % len(failures))
    for line in failures:
        print("  " + line)
    sys.exit(1)
print("all hand-worked checks hold")
