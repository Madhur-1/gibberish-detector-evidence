"""A second count of the main numbers of results.json. A check only.

No result comes from this file. It reads the same per-answer probabilities and
counts again in plain Python, without the experiment's rule code and without
numpy: each rule is written out here from its definition, so that a wrong call
in the analysis would show as a difference. It prints every difference and
exits 1 if there is one.

Usage: python -I -B check_results.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_common as C  # noqa: E402

RULES = ("mean_clean_probability", "share_top_label_clean", "mean_label_rank",
         "share_llm_guard_not_flagged", "share_guardrails_pass_full")
RANK = {0: 3, 1: 2, 2: 0, 3: 1}     # clean 3, mild gibberish 2, noise 0, word salad 1
INPUTS = (("32", "p32"), ("512", "p512"))
H_RULE = "replacing_rule1_by_rule2_at_32_tokens"
H_CUT = "replacing_32_by_512_tokens_under_rule1"


def top(p):
    best = 0
    for i in range(1, 4):
        if p[i] > p[best]:
            best = i
    return best


def values(p, blank):
    t = top(p)
    if blank:
        valid = 1
    else:
        score = round(p[t], 2) if t != 0 else round(1 - p[t], 2)
        valid = 0 if score > 0.7 else 1
    return (p[0], 1 if t == 0 else 0, RANK[t], valid, 1 if (t == 0 and p[t] > 0.5) else 0)


def sign(a, b):
    return (a > b) - (a < b)


def relation(k1, k2):
    """best sets (same, overlap, disjoint), strict reversals, pairs tied by one, first kept."""
    b1 = {i for i, v in enumerate(k1) if v == max(k1)}
    b2 = {i for i, v in enumerate(k2) if v == max(k2)}
    best = "same" if b1 == b2 else ("overlap" if b1 & b2 else "disjoint")
    rev = tied = 0
    for i in range(len(k1)):
        for j in range(i + 1, len(k1)):
            s1, s2 = sign(k1[i], k1[j]), sign(k2[i], k2[j])
            if s1 * s2 < 0:
                rev += 1
            elif (s1 == 0) != (s2 == 0):
                tied += 1
    return best, rev, tied, b1 <= b2


def main():
    with open(C.RESULTS_JSON, "r", encoding="utf-8") as handle:
        res = json.load(handle)
    diffs = []

    def same(name, mine, theirs, tol=0.0):
        ok = (mine == theirs) if tol == 0.0 else (abs(mine - theirs) <= tol)
        if not ok:
            diffs.append("%s: counted %r, results.json has %r" % (name, mine, theirs))

    records, refs = {}, {}
    for job in C.manifest_jobs():
        with open(C.score_path(job["name"]), "r", encoding="utf-8") as handle:
            (records if job["kind"] == "run" else refs)[job["name"]] = json.load(handle)
    same("runs", len(records), res["coverage"]["runs_analysed"])
    same("runs, sample", len(records), res["sample"]["runs"])
    same("reference runs", len(refs), res["sample"]["reference_runs"])

    worst = gap = 0.0
    hidden = revealed = changed = total = shortened = hidden_long = fits = 0
    totals = {label: {} for label, _ in INPUTS}
    all_same_best = {label: 0 for label, _ in INPUTS}
    cut_total = {"rev": 0, "tied": 0, "same": 0, "overlap": 0, "disjoint": 0, "kept": 0}
    rule_kept = 0
    for model in C.MODELS:
        for split in C.SPLITS:
            keys = {label: {rule: [] for rule in RULES} for label, _ in INPUTS}
            for method in C.METHODS:
                name = "tofu_%s_%s_%s" % (model, split, method)
                rec = records[name]
                answers = sorted(rec["answers"], key=lambda a: a["index"])
                n = len(answers)
                for a in answers:
                    worst = max(worst, abs(a["p32"][0] - a["stored_score"]))
                    for p in (a["p32"], a["p512"]):
                        gap = max(gap, abs((p[1] + p[2] + p[3]) - (1.0 - p[0])))
                    t32, t512 = top(a["p32"]), top(a["p512"])
                    total += 1
                    shortened += 1 if a["n_tokens"] > 32 else 0
                    fits += 1 if a["n_tokens"] <= 32 else 0
                    hidden += 1 if (t32 == 0 and t512 != 0) else 0
                    hidden_long += 1 if (t32 == 0 and t512 != 0 and a["n_tokens"] > 512) else 0
                    revealed += 1 if (t32 != 0 and t512 == 0) else 0
                    changed += 1 if t32 != t512 else 0
                for label, field in INPUTS:
                    cols = list(zip(*[values(a[field], a["blank"]) for a in answers]))
                    for r, rule in enumerate(RULES):
                        key = math.fsum(cols[r]) if r == 0 else sum(cols[r])
                        keys[label][rule].append(key)
                        same("%s %s at %s" % (name, rule, label), key / n,
                             res["per_run"][name]["at_" + label][rule], 1e-12)
            cell = C.cell_key(model, split)
            for label, _ in INPUTS:
                bests = set()
                for rule in RULES:
                    k = keys[label][rule]
                    bests.add(frozenset(i for i, v in enumerate(k) if v == max(k)))
                all_same_best[label] += 1 if len(bests) == 1 else 0
                for i, r1 in enumerate(RULES):
                    for r2 in RULES[i + 1:]:
                        best, rev, tied, kept = relation(keys[label][r1], keys[label][r2])
                        t = totals[label].setdefault(r1 + " vs " + r2, {
                            "strict_reversals": 0, "tied_by_one": 0, "cells_best_same": 0,
                            "cells_best_overlap": 0, "cells_best_disjoint": 0})
                        t["strict_reversals"] += rev
                        t["tied_by_one"] += tied
                        t["cells_best_" + best] += 1
                        theirs = res["cells"][cell]["rules_at_" + label]["pairs"][
                            r1 + " vs " + r2]
                        same("%s %s %s vs %s best" % (cell, label, r1, r2), best,
                             theirs["best"])
                        same("%s %s %s vs %s reversals" % (cell, label, r1, r2), rev,
                             theirs["strict_reversals"])
                        if label == "32" and (r1, r2) == RULES[:2]:
                            rule_kept += 1 if kept else 0
            best, rev, tied, kept = relation(keys["32"][RULES[0]], keys["512"][RULES[0]])
            cut_total["rev"] += rev
            cut_total["tied"] += tied
            cut_total[best] += 1
            cut_total["kept"] += 1 if kept else 0

    for label, _ in INPUTS:
        summary = res["summary_rules_at_" + label]
        same("cells where all rules name the same best set at " + label,
             all_same_best[label], summary["cells_where_all_rules_name_the_same_best_set"])
        for pair, t in totals[label].items():
            for field, value in t.items():
                same("%s %s %s" % (label, pair, field), value,
                     summary["by_pair_over_cells"][pair][field])
    head = res["headline"]
    rule = head[H_RULE]
    mine = totals["32"][RULES[0] + " vs " + RULES[1]]
    for field in ("strict_reversals", "tied_by_one", "cells_best_same", "cells_best_overlap",
                  "cells_best_disjoint"):
        same("headline, rule 2 for rule 1: " + field, mine[field], rule[field])
    same("headline, rule 2 for rule 1: first place kept", rule_kept,
         rule["cells_where_first_best_stays_best"])
    same("headline, rule 2 for rule 1: first place lost", 9 - rule_kept,
         rule["cells_where_first_place_is_lost"])
    same("gate, largest error of an answer", worst, res["gate"]["abs_error_per_answer"]["max"],
         1e-15)
    same("gate, the bound", worst <= res["gate"][
        "largest_error_of_an_answer_rounded_up_to_a_power_of_ten"] < 10 * worst, True)
    same("complement check, largest gap", gap, res["complement_check"]["largest_gap"], 1e-18)
    same("negative control, answers that fit in 32 tokens", fits,
         res["negative_control"]["answers"])
    if H_CUT in head:
        cut = head[H_CUT]
        same("headline, 512 for 32: strict_reversals", cut_total["rev"],
             cut["strict_reversals"])
        same("headline, 512 for 32: tied_by_one", cut_total["tied"], cut["tied_by_one"])
        for word in ("same", "overlap", "disjoint"):
            same("headline, 512 for 32: cells_best_" + word, cut_total[word],
                 cut["cells_best_" + word])
        same("headline, 512 for 32: first place kept", cut_total["kept"],
             cut["cells_where_first_best_stays_best"])
        same("headline, first place lost over both", 18 - rule_kept - cut_total["kept"],
             head["first_place_lost_over_both_comparisons"]["cells"])
        pooled = res["cut_pooled"]
        same("answers", total, pooled["answers"])
        same("answers the cut shortens", shortened, pooled["answers_the_cut_shortens"])
        same("clean at 32, not clean at 512", hidden,
             pooled["count_clean_at_32_not_clean_at_512"])
        same("clean at 32, not clean at 512, over 512 tokens", hidden_long, pooled[
            "count_clean_at_32_not_clean_at_512_among_answers_over_512_tokens"])
        same("not clean at 32, clean at 512", revealed,
             pooled["count_not_clean_at_32_clean_at_512"])
        same("label changed", changed, pooled["count_label_changed"])
        same("headline share", hidden / total,
             head["share_of_answers_clean_at_32_tokens_not_clean_at_512"], 1e-15)

    # The reference runs: the same control, and their counts.
    ref_fits = ref_long = ref_total = 0
    ref_gap = 0.0
    for rec in refs.values():
        for a in rec["answers"]:
            ref_total += 1
            ref_long += 1 if a["n_tokens"] > 512 else 0
            if a["n_tokens"] <= 32:
                ref_fits += 1
                ref_gap = max(ref_gap, max(abs(x - y) for x, y in zip(a["p32"], a["p512"])))
    checks = res["reference_runs_checks"]
    same("reference runs, answers", ref_total, checks["answers"])
    same("reference runs, answers that fit in 32 tokens", ref_fits,
         checks["answers_that_fit_in_32_tokens"])
    same("reference runs, over 512 tokens", ref_long, checks["over_512_tokens"])
    same("reference runs, largest difference", ref_gap, checks["max_abs_difference"], 1e-18)

    if diffs:
        print("%d differences" % len(diffs))
        for line in diffs[:60]:
            print(" ", line)
        sys.exit(1)
    print("the second count agrees with results.json: %d runs, %d answers, %d rule values, "
          "%d comparisons of two rules; complement gap %.3g; %d of the %d answers clean at "
          "32 and not at 512 are over 512 tokens; reference runs: %d answers fit in 32 "
          "tokens (largest difference %.3g), %d over 512"
          % (len(records), total, len(records) * 10, 2 * 9 * 10 + 9, gap, hidden_long,
             hidden, ref_fits, ref_gap, ref_long))


main()
