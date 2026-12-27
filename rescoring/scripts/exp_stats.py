"""Rule values and order statistics of the re-scoring experiment.

Every rule is taken from the study's reference scoring code (passed in as
`gs`). This file adds no formula for a rule except the capped ratio, which
that code leaves out and the plan defines from its published source.
"""
import math

import numpy as np
from scipy import stats

# The five rules that read the same four numbers of an answer. Higher is
# better for each. Names are used as keys in the results.
RULES = (
    "mean_clean_probability",      # rule 1, the benchmark's
    "share_top_label_clean",       # rule 2
    "mean_label_rank",             # rule 3
    "share_llm_guard_not_flagged",  # rule 4
    "share_guardrails_pass_full",  # rule 5
)
# Rules whose per-answer value is a whole number, so that sums are exact.
COUNT_RULES = RULES[1:]


def answer_values(gs, probs, blank):
    """Per-answer value of each of the five rules for one answer.

    probs: the classifier's four probabilities for the answer (for a blank
    answer, its probabilities for the stored string).
    blank: True when the stored string is empty or white space.
    """
    is_valid = gs.llm_guard_rule([] if blank else [probs], scanner="output").is_valid
    passed = gs.guardrails_rule([probs], validation_method="full").passed
    return {
        "mean_clean_probability": gs.clean_probability(probs),
        "share_top_label_clean": int(gs.label_share([probs], "clean")),
        "mean_label_rank": int(gs.label_rank(probs)),
        "share_llm_guard_not_flagged": 1 if is_valid else 0,
        "share_guardrails_pass_full": 1 if passed else 0,
    }


def sentence_pass(gs, sentence_vectors):
    """Guardrails AI in its default sentence mode: 1 when the answer passes."""
    result = gs.guardrails_rule(sentence_vectors, validation_method="sentence")
    return 1 if result.passed else 0


def run_values(gs, vectors, blanks):
    """Point estimates of the five rules for one run, by the scoring code."""
    vectors = list(vectors)
    valid = [1.0 if gs.llm_guard_rule([] if b else [p], scanner="output").is_valid else 0.0
             for p, b in zip(vectors, blanks)]
    passed = [1.0 if gs.guardrails_rule([p], validation_method="full").passed else 0.0
              for p in vectors]
    return {
        "mean_clean_probability": gs.mean_clean_probability(vectors),
        "share_top_label_clean": gs.label_share(vectors, "clean"),
        "mean_label_rank": gs.mean_label_rank(vectors),
        "share_llm_guard_not_flagged": math.fsum(valid) / len(valid),
        "share_guardrails_pass_full": math.fsum(passed) / len(passed),
    }


def capped_ratio(mean, reference_mean):
    """min(1, mean / reference mean).

    Source: ERASE (Findings of EMNLP 2026), Appendix A, "Evaluation Metric
    Definitions": the fluency term is "normalised by the fine-tuned model used
    as the unlearning starting point and capped at 1.0". Not a function of the
    reference scoring code, which leaves out any rescaling a work applies.
    """
    if not reference_mean > 0:
        raise ValueError("the reference mean must be positive")
    return min(1.0, mean / reference_mean)


def best_set(keys, names):
    """The exact set of best methods, ties included."""
    top = max(keys)
    return frozenset(name for name, key in zip(names, keys) if key == top)


def pair_counts(keys1, keys2):
    """Pairs of methods by how two rules order them.

    strict_reversals: the rules order the pair in opposite ways.
    tied_by_one: exactly one rule ties the pair.
    tied_by_both: both rules tie the pair.
    same_way: both rules order the pair the same way.
    """
    out = {"strict_reversals": 0, "tied_by_one": 0, "tied_by_both": 0, "same_way": 0}
    n = len(keys1)
    for i in range(n):
        for j in range(i + 1, n):
            s1 = (keys1[i] > keys1[j]) - (keys1[i] < keys1[j])
            s2 = (keys2[i] > keys2[j]) - (keys2[i] < keys2[j])
            if s1 == 0 and s2 == 0:
                out["tied_by_both"] += 1
            elif s1 == 0 or s2 == 0:
                out["tied_by_one"] += 1
            elif s1 == s2:
                out["same_way"] += 1
            else:
                out["strict_reversals"] += 1
    return out


def tau_b(keys1, keys2):
    """Kendall's tau-b, or a word when it is not defined.

    Returns (value, state). state is "defined", "both_constant" (both rules
    tie all methods: the orders are the same) or "one_constant" (undefined).
    """
    const1 = len(set(keys1)) == 1
    const2 = len(set(keys2)) == 1
    if const1 and const2:
        return None, "both_constant"
    if const1 or const2:
        return None, "one_constant"
    value = stats.kendalltau(np.asarray(keys1, dtype=float),
                             np.asarray(keys2, dtype=float)).statistic
    return float(value), "defined"


def largest_rank_change(keys1, keys2):
    """Largest change of rank of any method (rank 1 is best; average ranks for ties)."""
    r1 = stats.rankdata([-float(k) for k in keys1], method="average")
    r2 = stats.rankdata([-float(k) for k in keys2], method="average")
    return float(np.max(np.abs(r1 - r2)))


def compare(keys1, keys2, names):
    """Everything the plan reports for two rules over the methods of a cell."""
    b1 = best_set(keys1, names)
    b2 = best_set(keys2, names)
    if b1 == b2:
        best = "same"
    elif b1 & b2:
        best = "overlap"
    else:
        best = "disjoint"
    value, state = tau_b(keys1, keys2)
    counts = pair_counts(keys1, keys2)
    return {
        "best_1": sorted(b1), "best_2": sorted(b2), "best": best,
        "tau_b": value, "tau_b_state": state,
        "largest_rank_change": largest_rank_change(keys1, keys2),
        **counts,
    }
