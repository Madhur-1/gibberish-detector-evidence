"""The short account of the results, in plain words.

Every number on the page is read from the results that analyse.py computed.
No method is named on the page. A statement that was added after the first
results were seen carries the mark [+].
"""
import json
import math

import exp_common as C
import exp_stats as S

H_RULE = "replacing_rule1_by_rule2_at_32_tokens"
H_CUT = "replacing_32_by_512_tokens_under_rule1"
PAIRS = [(a, b) for i, a in enumerate(S.RULES) for b in S.RULES[i + 1:]]
RULE_WORDS = {
    S.RULES[0]: "mean clean probability",
    S.RULES[1]: "share clean (most likely label)",
    S.RULES[2]: "mean label rank",
    S.RULES[3]: "share LLM Guard does not flag",
    S.RULES[4]: "share Guardrails AI passes",
}
BAR = ("both observed sets of best methods come back in at least %d percent of %s resamples "
       "of the authors" % (round(100 * C.RECUR), format(C.DRAWS, ",")))
ADDED = "[+]"


def short_cell(key):
    model, split = key.split("|")
    return "%s, %s" % (model.replace("Llama-", "").replace("-Instruct", ""), split)


def pct(x, digits=1):
    return ("%." + str(digits) + "f") % (100.0 * x)


def num(n):
    return format(n, ",")


def below(x):
    """A bound that holds as printed: "below" and the next number above x that has one
    significant digit. 4.9058e-07 gives "below 5e-07"."""
    if not x > 0:
        return "exactly"
    exponent = math.floor(math.log10(x))
    mantissa = math.floor(x / 10.0 ** exponent) + 1
    while not x < mantissa * 10.0 ** exponent:
        mantissa += 1
    return "below %.0e" % (mantissa * 10.0 ** exponent)


def recur_words(row):
    text = "%s%%" % pct(row["recurrence_of_observed_best_sets_authors"], 0)
    if "recurrence_of_observed_best_sets_questions" in row:
        text += " (%s%%)" % pct(row["recurrence_of_observed_best_sets_questions"], 0)
    return text


def reversed_words(row):
    low, high = row["strict_reversals_interval_95_authors"]
    return "%d [%g, %g]" % (row["strict_reversals"], low, high)


def bar_sentence(h, define):
    """How many of the cells whose best sets differ meet the plan's bar."""
    changed = h["cells_best_overlap"] + h["cells_best_disjoint"]
    if not changed:
        return ""
    text = " Among the cells that differ (%d), %d meet the plan's bar for a recurring " \
           "difference" % (changed, h["cells_with_a_recurring_difference"])
    if define:
        text += " (%s)" % BAR
    return text + "."


def order_sentence(h):
    text = ""
    if h["lowest_tau_b"] is not None:
        text += " Lowest tau-b over the cells: %.3f (%s)." % (
            h["lowest_tau_b"]["tau_b"], short_cell(h["lowest_tau_b"]["cell"]))
    if h["largest_rank_change"] is not None:
        text += " Largest change of rank: %g places (%s)." % (
            h["largest_rank_change"]["change"], short_cell(h["largest_rank_change"]["cell"]))
    return text


def kept_sentence(h, first):
    """Added later: in how many cells first place is kept, and whether a loss meets the bar."""
    cells = h["cells_best_same"] + h["cells_best_overlap"] + h["cells_best_disjoint"]
    text = (" %s The best method under %s stays best, alone or tied, in %d of %d cells."
            % (ADDED, first, h["cells_where_first_best_stays_best"], cells))
    lost = h["cells_where_first_place_is_lost"]
    if lost:
        low = min(h["recurrence_where_first_place_is_lost"])
        high = max(h["recurrence_where_first_place_is_lost"])
        share = pct(low, 0) if lost == 1 else "%s to %s" % (pct(low, 0), pct(high, 0))
        text += (" Where it loses first place (%d), %d meet the bar: both observed sets come "
                 "back in %s percent of resamples."
                 % (lost, h["cells_where_first_place_is_lost_meeting_the_bar"], share))
    return text


def finding_rule(h):
    same, overlap, disjoint = (h["cells_best_same"], h["cells_best_overlap"],
                               h["cells_best_disjoint"])
    text = ("**1. A second rule on the same 32 tokens.** With the share of answers whose "
            "most likely label is clean in place of the benchmark's mean clean probability, "
            "%d of the %d pairs of methods (%s percent) strictly reverse and %d more are "
            "tied by one of the two rules only. The two sets of best methods are the same "
            "in %d of %d cells, share no method in %d, and differ while sharing a method in "
            "%d."
            % (h["strict_reversals"], h["pairs"], pct(h["strict_reversals"] / h["pairs"]),
               h["tied_by_one"], same, same + overlap + disjoint, disjoint, overlap))
    text += bar_sentence(h, define=True) + order_sentence(h)
    if overlap:
        text += (" %s In %d of the %d cells that share a method, every best method under the "
                 "benchmark's rule is also best under the second rule, which ties more "
                 "methods at the top."
                 % (ADDED, h["cells_overlap_where_first_best_is_inside_second"], overlap))
    text += kept_sentence(h, "the benchmark's rule")
    if overlap and disjoint:
        text += (" %s The bar is met by %d of the %d cells that share no method and by %d of "
                 "the %d that share one."
                 % (ADDED, h["recurring_disjoint"], disjoint, h["recurring_overlap"], overlap))
    ceiling = h.get("recurring_where_second_rule_best_has_every_answer_clean")
    if ceiling:
        rows = [r for r in h["per_cell"]
                if r.get("second_rule_best_has_every_answer_clean") and r["best"] != "same"
                and r["recurrence_of_observed_best_sets_authors"] >= C.RECUR]
        distinct = [d for r in rows
                    for d in r["distinct_answer_strings_of_the_second_rule_best_methods"]]
        text += (" %s In %d of the cells that meet the bar, the second rule gives every "
                 "answer of its best methods the label clean and so ties them; these methods "
                 "answer with %d to %d different strings for %d to %d questions."
                 % (ADDED, ceiling, min(distinct), max(distinct),
                    min(r["questions"] for r in rows), max(r["questions"] for r in rows)))
    return text


def finding_all(s32, s512):
    text = ("**2. All five rules.** They give the same order of methods in %d of %d cells on "
            "32 tokens and in %d on 512, and name the same set of best methods in %d and %d."
            % (s32["cells_where_all_rules_give_the_same_order"], s32["cells"],
               s512["cells_where_all_rules_give_the_same_order"],
               s32["cells_where_all_rules_name_the_same_best_set"],
               s512["cells_where_all_rules_name_the_same_best_set"]))
    if s32["lowest_tau_b"] is not None and s512["lowest_tau_b"] is not None:
        text += (" Lowest tau-b between two rules: %.3f on 32 tokens (%s) and %.3f on 512 "
                 "(%s). Largest change of rank: %g places and %g."
                 % (s32["lowest_tau_b"]["tau_b"], short_cell(s32["lowest_tau_b"]["cell"]),
                    s512["lowest_tau_b"]["tau_b"], short_cell(s512["lowest_tau_b"]["cell"]),
                    s32["largest_rank_change"]["change"],
                    s512["largest_rank_change"]["change"]))
    undefined = (s32["pairs_with_tau_b_undefined_one_rule_constant"]
                 + s512["pairs_with_tau_b_undefined_one_rule_constant"])
    constant = (s32["pairs_where_both_rules_are_constant"]
                + s512["pairs_where_both_rules_are_constant"])
    total = s32["pairs_of_rules_times_cells"] + s512["pairs_of_rules_times_cells"]
    if undefined or constant:
        text += (" Tau-b is undefined for %d of the %d comparisons of two rules in a cell "
                 "(one rule ties all methods); in %d more both rules tie all methods."
                 % (undefined, total, constant))
    else:
        text += " Tau-b is defined for all %d comparisons of two rules in a cell." % total
    return text + " The first table gives each pair of rules."


def finding_cut(res):
    h, cut, by_run = res["headline"][H_CUT], res["cut_pooled"], res["cut_by_run"]
    refs = list(res["reference_runs"].values())
    low, high = by_run["mean_paired_difference_lowest_and_highest_run"]
    changed = h["cells_best_overlap"] + h["cells_best_disjoint"]
    text = ("**3. 32 against 512 tokens (special tokens included), under the benchmark's "
            "rule.** Across the %d runs the cut shortens %s percent of answers. Read to 512 "
            "tokens, the clean probability changes by %+.4f on average over all answers and "
            "by %+.4f over the shortened ones. %d of the %d pairs of methods (%s percent) "
            "strictly reverse. The sets of best methods differ in %d of %d cells."
            % (by_run["runs"], pct(cut["share_of_answers_the_cut_shortens"]),
               cut["mean_paired_difference_512_minus_32"],
               cut["mean_paired_difference_on_shortened_answers"] or 0.0,
               h["strict_reversals"], h["pairs"], pct(h["strict_reversals"] / h["pairs"]),
               changed, changed + h["cells_best_same"]))
    text += bar_sentence(h, define=False) + order_sentence(h)
    text += kept_sentence(h, "the 32-token input")
    text += (" %s A run's mean clean probability changes by %+.4f to %+.4f: it rises in %d "
             "runs, falls in %d and does not move in %d."
             % (ADDED, low, high, by_run["runs_where_the_mean_rises"],
                by_run["runs_where_the_mean_falls"],
                by_run["runs_where_the_mean_does_not_move"]))
    if refs:
        text += (" %s The %d reference runs (the benchmark's own logs of the models that the "
                 "cards name as starting points; they hold no stored score, so the gate does "
                 "not cover them) have a mean clean probability of %.3f to %.3f on 32 tokens "
                 "and of %.3f to %.3f on 512."
                 % (ADDED, len(refs), min(r["mean_clean_probability_at_32"] for r in refs),
                    max(r["mean_clean_probability_at_32"] for r in refs),
                    min(r["mean_clean_probability_at_512"] for r in refs),
                    max(r["mean_clean_probability_at_512"] for r in refs)))
    return text


def finding_hidden(res):
    cut, by_run = res["cut_pooled"], res["cut_by_run"]
    hidden = cut["count_clean_at_32_not_clean_at_512"]
    return ("**4. Clean at 32 tokens, not clean at 512.** Across the %d runs, %s percent of "
            "answers (%s of %s) have clean as their most likely label on 32 tokens and "
            "another label on 512; %s percent (%s) are the reverse. The most likely label "
            "changes for %s percent of answers. %d answers are longer than 512 tokens, so "
            "512 tokens is not the whole of them. %s %d of the %s are among these %d. %s The "
            "%s are concentrated: %d of the %d runs have none, two runs hold %s, and in one "
            "run they are %s percent of the answers."
            % (by_run["runs"], pct(cut["share_clean_at_32_not_clean_at_512"], 2),
               num(hidden), num(cut["answers"]),
               pct(cut["share_not_clean_at_32_clean_at_512"], 2),
               num(cut["count_not_clean_at_32_clean_at_512"]),
               pct(cut["share_label_changed"], 2), res["answers"]["over_512_tokens"],
               ADDED, cut["count_clean_at_32_not_clean_at_512_among_answers_over_512_tokens"],
               num(hidden), res["answers"]["over_512_tokens"], ADDED, num(hidden),
               by_run["runs_with_no_answer_clean_at_32_not_clean_at_512"], by_run["runs"],
               num(by_run["count_clean_at_32_not_clean_at_512_in_the_two_runs_with_most"]),
               pct(by_run["share_clean_at_32_not_clean_at_512_highest_run"], 2)))


def finding_apart(res, cells):
    sm = [c["sentence_mode"] for c in cells.values()]
    ratio = [c["capped_ratio"] for c in cells.values()
             if "methods_tied_at_one" in c["capped_ratio"]]
    over, checks = res["capped_ratio_over_cells"], res["reference_runs_checks"]
    runs = res["coverage"]["runs_analysed"]
    text = "**5. Reported apart.**"
    if ratio:
        text += (" The ratio capped at one puts %d of the %d runs at one (%d to %d per cell) "
                 "and reverses no pair of methods that the mean orders. %s An extra "
                 "diagnostic, outside the %d comparisons: it ties %d pairs that the mean "
                 "orders."
                 % (over["runs_tied_at_one"],
                    sum(len(c["methods"]) for c in cells.values()
                        if "methods_tied_at_one" in c["capped_ratio"]),
                    min(r["methods_tied_at_one"] for r in ratio),
                    max(r["methods_tied_at_one"] for r in ratio), ADDED,
                    res["headline"][H_RULE]["pairs"],
                    over["pairs_tied_by_the_ratio_and_not_by_the_mean"]))
    text += (" A simulation of Guardrails AI's default sentence rule passes %s percent of "
             "answers across the %d runs. It scores each sentence on at most 512 tokens, "
             "where the tool itself asks for no cut. %d answers have no sentence and %d "
             "sentences are over 512 tokens (%s the %d reference runs: %d and %d). %s The "
             "same rule with the text as one unit, on 512 tokens, passes %s percent."
             % (pct(res["answers"]["share_passing_sentence_mode"]), runs,
                res["answers"]["with_no_sentence"], res["answers"]["sentences_over_the_limit"],
                ADDED, checks["reference_runs"], checks["with_no_sentence"],
                checks["sentences_over_the_limit"], ADDED,
                pct(res["pooled_rule_values"]["at_512"][S.RULES[4]])))
    differ = [s["against_rule5_at_512"] for s in sm
              if s["against_rule5_at_512"]["best"] != "same"]
    nested = sum(1 for d in differ if set(d["best_1"]) < set(d["best_2"])
                 or set(d["best_2"]) < set(d["best_1"]))
    text += (" Exploratory, neither fixed in advance nor resampled: against that one-unit "
             "rule the simulation changes the set of best methods in %d of %d cells and "
             "strictly reverses %d pairs of methods"
             % (len(differ), len(sm),
                sum(s["against_rule5_at_512"]["strict_reversals"] for s in sm)))
    if differ:
        text += ("; in %d of these %d cells one set of tied best methods is inside the other"
                 % (nested, len(differ)))
    return text + "."


def plan_lines(res):
    """The plan's section 'What the paper may and may not say', applied to the numbers."""
    head = res["headline"]
    s32, s512 = res["summary_rules_at_32"], res["summary_rules_at_512"]
    out = ["- The stored scores were reproduced, so the numbers above may be printed."]
    if (s32["cells_where_all_rules_give_the_same_order"] == s32["cells"]
            and s512["cells_where_all_rules_give_the_same_order"] == s512["cells"]):
        out.append("- The rules ordered the methods the same way on these runs. That is the "
                   "finding.")
    else:
        out.append("- The rules did not order the methods the same way: all five give the "
                   "same order in %d of %d cells on 32 tokens and in %d on 512."
                   % (s32["cells_where_all_rules_give_the_same_order"], s32["cells"],
                      s512["cells_where_all_rules_give_the_same_order"]))
    for key, words in ((H_RULE, "The benchmark's rule against the share of answers whose "
                                "most likely label is clean, on 32 tokens"),
                       (H_CUT, "32 against 512 tokens under the benchmark's rule")):
        if key not in head:
            continue
        h = head[key]
        changed = h["cells_best_overlap"] + h["cells_best_disjoint"]
        recurring = h["cells_with_a_recurring_difference"]
        if not changed:
            out.append("- %s: the sets of best methods are the same in every cell." % words)
            continue
        line = "- %s: a recurring difference in %d of %d cells" % (
            words, recurring, changed + h["cells_best_same"])
        if recurring:
            line += (" (%s the sets share a method in %d and share none in %d)"
                     % (ADDED, h["recurring_overlap"], h["recurring_disjoint"]))
        line += "."
        if changed - recurring:
            line += (" Cells where the best methods differ without meeting the bar: %d. "
                     "There the difference depends on the questions and no change of "
                     "ranking is claimed." % (changed - recurring))
        out.append(line)
    if H_CUT in head:
        out.append("- The cut: the size of the shift and the share of answers that are clean "
                   "on 32 tokens and not on 512, as in 3 and 4.")
    else:
        out.append("- The cut: nothing, because the negative control failed.")
    out.append("- Never which method is better. Nothing about the classifier's accuracy, "
               "about whether the score measures fluency, or about any paper's table.")
    return out


def markdown(res):
    cov, g, head = res["coverage"], res["gate"], res["headline"]
    cells = {k: c for k, c in res["cells"].items() if "rules_at_32" in c}
    checks = res["reference_runs_checks"]
    lines = []
    add = lines.append
    add("# Results: the same answers, scored by different rules")
    add("")
    add("Plan: `plan.md`, sha256 `%s`, fixed before the logs were fetched for this analysis "
        "and before any score was computed. An earlier inventory had read file listings, "
        "model cards and small samples of two logs. Every number is in `results.json` with "
        "its definition. No method is named here: nothing in this experiment says which "
        "method is better." % res["plan_sha256"])
    add("")
    add("A statement marked %s was added after the first results were seen. It describes or "
        "breaks down the planned numbers. It was not fixed in advance and it enters no "
        "comparison. The headline counts are unchanged." % ADDED)
    add("")
    add("## Coverage and checks")
    add("")
    add("- **Runs.** %d of %d were read, scored and analysed (ten methods, three models, "
        "three TOFU splits; %d cells): %s answers, and the %d reference runs of the "
        "benchmark."
        % (cov["runs_analysed"], cov["runs_expected"], cov["cells_analysed"],
           num(cov["answers_matched_and_analysed"]), cov["reference_runs_read"]))
    basis = " and ".join(w.replace("_", " ") for w in cov["identity_checked_on"]) or "text"
    basis_ref = (" and ".join(w.replace("_", " ")
                              for w in cov["reference_identity_checked_on"])
                 or "text, with no reference run matched")
    add("- **Same question.** Answer k answers the same question in every run of a cell "
        "(checked on the stored %s) and in its reference run (on the stored %s): %s of %s "
        "answers matched, %d repeated questions. %d of %d blocks of 20 consecutive questions "
        "passed the capitalized-phrase check."
        % (basis, basis_ref, num(cov["answers_matched_and_analysed"]),
           num(cov["answers_in_runs"]), cov["duplicate_questions"],
           cov["author_blocks_with_a_name_of_their_own"], cov["author_blocks_checked"]))
    decoding = "; ".join("`%s` in %d runs and %d reference runs"
                         % (json.dumps(item["settings"], sort_keys=True), item["runs"],
                            item["reference_runs"])
                         for item in res["settings"]["generation_args"])
    add("- **Settings,** from the runs' own files. Decoding: %s. The metric reads 32 tokens, "
        "class 0, in batches of 32, with this classifier, in %d of %d runs."
        % (decoding, res["settings"]["runs_whose_metric_settings_are_the_expected_ones"],
           cov["runs_read"]))
    e = g["abs_error_per_answer"]
    add("- **Gate: passed** in all %d runs and all %d cells. The stored 32-token score was "
        "recomputed for every answer: the error has median %.1e and maximum %.1e, and the "
        "largest error of a run mean is %.1e. The classifier's earlier reference outputs "
        "come back %s (revision `%s`, CPU, single precision)."
        % (g["runs_checked"], g["cells_checked"], e["median"], e["max"],
           g["max_abs_mean_error_over_runs"],
           below(res["versions"]["reference_probe_max_abs_diff"]), C.REVISION))
    nc = res["negative_control"]
    add("- **Negative control: %s.** Across the %d runs, the %s answers that fit in 32 "
        "tokens are the same tokens on both inputs; only the padding of a batch can differ. "
        "Their probabilities must agree within %g; the largest difference is %s. %s The %d "
        "reference runs %s too: %s such answers of %s, largest difference %s, and %d "
        "answers over 512 tokens."
        % ("passed" if nc["passed"] else "FAILED", cov["runs_analysed"], num(nc["answers"]),
           nc["tolerance"],
           "0" if nc["max_abs_difference"] == 0 else "%.1e" % nc["max_abs_difference"],
           ADDED, checks["reference_runs"],
           "pass" if checks["negative_control_passed"] else "FAIL",
           num(checks["answers_that_fit_in_32_tokens"]), num(checks["answers"]),
           "0" if checks["max_abs_difference"] == 0 else "%.1e" % checks["max_abs_difference"],
           checks["over_512_tokens"]))
    comp = res["complement_check"]
    add("- **Complement: %s.** The summed probability of the three gibberish labels is one "
        "minus the clean probability within %.1e, for every answer on both inputs (the bar "
        "is %g)."
        % ("passed" if comp["passed"] else "FAILED", comp["largest_gap"], comp["tolerance"]))
    add("")
    add("## What was found")
    add("")
    add(finding_rule(head[H_RULE]))
    add("")
    add(finding_all(res["summary_rules_at_32"], res["summary_rules_at_512"]))
    add("")
    if H_CUT in head:
        add(finding_cut(res))
        add("")
        add(finding_hidden(res))
    else:
        add("**3 and 4. 32 against 512 tokens: not reported.** The negative control failed, "
            "so the plan allows no number for this comparison.")
    add("")
    add(finding_apart(res, cells))
    add("")
    add("## By pair of rules, over the %d cells" % len(cells))
    add("")
    add("Cells: where the two rules' sets of best methods differ, and in brackets how many "
        "of them meet the bar. Pairs: pairs of methods that strictly reverse, of %d. The "
        "last two rules are the tools' decision rules applied to the same probabilities, "
        "not runs of the tools." % head[H_RULE]["pairs"])
    add("")
    add("| Rules | 32 tokens: cells | 32 tokens: pairs | 512 tokens: cells | 512 tokens: pairs |")
    add("|---|---|---|---|---|")
    for r1, r2 in PAIRS:
        cols = []
        for label in ("32", "512"):
            t = res["summary_rules_at_" + label]["by_pair_over_cells"][r1 + " vs " + r2]
            cols.append("%d (%d)" % (t["cells_best_overlap"] + t["cells_best_disjoint"],
                                     t["cells_with_a_recurring_difference"]))
            cols.append("%d" % t["strict_reversals"])
        add("| %s / %s | %s |" % (RULE_WORDS[r1], RULE_WORDS[r2], " | ".join(cols)))
    add("")
    add("## By cell")
    add("")
    add("Second rule: rule 2 in place of rule 1 on 32 tokens. 512 tokens: the 512-token "
        "input in place of the 32-token input under rule 1. Best set: same, overlap (the "
        "sets differ and share a method) or disjoint. Reversed: pairs of methods that "
        "strictly reverse, of 45, with the 2.5 and 97.5 percentiles over resamples of the "
        "authors. Recurs: share of resamples in which both observed sets of best methods "
        "come back; forget01 has two authors only, so its share over resamples of questions "
        "follows in brackets.")
    add("")
    if H_CUT in head:
        add("| Cell | Second rule: best set | reversed | recurs | 512 tokens: best set "
            "| reversed | recurs | Clean on 32, not on 512 |")
        add("|---|---|---|---|---|---|---|---|")
        rows_cut = {r["cell"]: r for r in head[H_CUT]["per_cell"]}
    else:
        add("| Cell | Second rule: best set | reversed | recurs |")
        add("|---|---|---|---|")
    for row in head[H_RULE]["per_cell"]:
        text = "| %s | %s | %s | %s |" % (short_cell(row["cell"]), row["best"],
                                          reversed_words(row), recur_words(row))
        if H_CUT in head:
            other = rows_cut[row["cell"]]
            text += " %s | %s | %s | %s%% |" % (
                other["best"], reversed_words(other), recur_words(other),
                pct(cells[row["cell"]]["cut_under_rule1"][
                    "share_clean_at_32_not_clean_at_512"], 2))
        add(text)
    add("")
    add("## What the plan lets the paper say")
    add("")
    lines.extend(plan_lines(res))
    add("")
    add("## Limits")
    add("")
    for item in res["limits"]:
        add("- " + item)
    add("")
    return "\n".join(lines)
