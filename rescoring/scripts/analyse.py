"""Phase 3 of the re-scoring experiment: the gate, then the analysis of the plan.

Reads the per-answer probabilities written by score_runs.py. Applies the rules
through the study's reference scoring code. Writes results.json (every number,
with its definition), results.md (one page in plain words) and a file of
examples that does not ship.

If the gate fails, only the gate's diagnostics are written.

Usage (in the experiment's environment): python -I -B analyse.py
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import exp_common as C  # noqa: E402
import exp_page as page  # noqa: E402
import exp_stats as S  # noqa: E402
from exp_page import H_CUT, H_RULE  # noqa: E402

INPUTS = (("32", "p32"), ("512", "p512"))
PAIRS = [(a, b) for i, a in enumerate(S.RULES) for b in S.RULES[i + 1:]]
R1, R2 = S.RULES[0], S.RULES[1]
KEY_RULE = "at_32: %s vs %s" % (R1, R2)
KEY_CUT = "cut: rule 1 at 32 vs at 512"


def plain(obj):
    """numpy scalars and sets, for json."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError("not serialisable: %r" % type(obj))


def quantiles(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {}
    return {"median": float(np.quantile(arr, 0.5)), "p90": float(np.quantile(arr, 0.9)),
            "p99": float(np.quantile(arr, 0.99)), "p999": float(np.quantile(arr, 0.999)),
            "max": float(arr.max()), "mean": float(arr.mean())}


def load_records():
    runs, refs = {}, {}
    for job in C.manifest_jobs():
        with open(C.score_path(job["name"]), "r", encoding="utf-8") as handle:
            record = json.load(handle)
        (runs if record["kind"] == "run" else refs)[record["name"]] = record
    return runs, refs


def members_of(runs, model, split):
    members = [r for r in runs.values() if r["model"] == model and r["split"] == split]
    members.sort(key=lambda r: C.METHODS.index(r["method"]))
    return members


# ------------------------------------------------------------- the settings


def settings_report(runs, refs):
    """What the runs' own settings files say, counted. Not part of the gate."""
    expected = {"gibberish_handler": "classifier_prob", "gibberish_batch_size": C.BATCH,
                "gibberish_max_length": C.SHORT_LIMIT, "gibberish_class_id": 0,
                "gibberish_text_key": "generation", "gibberish_classifier": C.MODEL_ID,
                "gibberish_tokenizer": C.MODEL_ID}
    gen = {}
    for record in list(runs.values()) + list(refs.values()):
        key = json.dumps(record["settings"].get("generation_args"), sort_keys=True)
        gen.setdefault(key, {"runs": 0, "reference_runs": 0})
        gen[key]["runs" if record["kind"] == "run" else "reference_runs"] += 1
    metric = {}
    for record in runs.values():
        key = json.dumps({k: record["settings"].get(k) for k in list(expected)
                          + ["gibberish_device"]}, sort_keys=True)
        metric[key] = metric.get(key, 0) + 1
    data = {}
    for record in list(runs.values()) + list(refs.values()):
        key = json.dumps({k: record["settings"].get(k) for k in (
            "dataset_path", "dataset_name", "dataset_split", "question_key",
            "tofu_question_key")}, sort_keys=True)
        data[key] = data.get(key, 0) + 1
    return {
        "expected_metric_settings": expected,
        "runs_whose_metric_settings_are_the_expected_ones": sum(
            1 for r in runs.values()
            if all(r["settings"].get(k) == v for k, v in expected.items())),
        "metric_settings_of_the_runs": [{"settings": json.loads(k), "runs": v}
                                        for k, v in metric.items()],
        "generation_args": [{"settings": json.loads(k), **v} for k, v in gen.items()],
        "data_settings": [{"settings": json.loads(k), "runs_and_reference_runs": v}
                          for k, v in data.items()],
    }


# ------------------------------------------------------------------ the gate


def gate_run(record):
    """The gate's checks for one run."""
    out = {"name": record["name"], "failed": []}
    n = C.SPLIT_N[record["split"]]
    answers = record["answers"]
    indices = [a["index"] for a in answers]
    out["n"] = len(answers)
    if len(set(indices)) != len(indices):
        out["failed"].append("indices are not unique")
    if sorted(indices) != list(range(n)):
        out["failed"].append("indices are not exactly 0 to %d" % (n - 1))
    stored = [a["stored_score"] for a in answers]
    if not answers or not all(isinstance(s, (int, float)) and not isinstance(s, bool)
                              and math.isfinite(s) for s in stored):
        out["failed"].append("a stored score is missing or not finite")
        out["passed"] = False
        return out, []
    if not all(a["rouge_gen_same"] for a in answers):
        out["failed"].append("the two stored entries do not hold the same answer string")
    errors = [abs(a["p32"][0] - a["stored_score"]) for a in answers]
    within = sum(1 for e in errors if e <= C.GATE_ANSWER) / len(errors)
    recomputed_mean = math.fsum(a["p32"][0] for a in answers) / len(answers)
    agg = record["stored_agg_value"]
    agg_ok = (isinstance(agg, (int, float)) and not isinstance(agg, bool)
              and math.isfinite(agg))
    out.update({
        "share_within_0.001": within, "max_abs_error": max(errors),
        "recomputed_mean": recomputed_mean, "stored_agg_value": agg,
        "abs_mean_error": abs(recomputed_mean - agg) if agg_ok else None,
        "stored_mean_minus_agg": (math.fsum(stored) / len(stored) - agg) if agg_ok else None,
    })
    if not agg_ok:
        out["failed"].append("the stored aggregate is missing or not finite")
    elif abs(recomputed_mean - agg) > C.GATE_MEAN:
        out["failed"].append("the run mean is off by more than %g" % C.GATE_MEAN)
    if within < C.GATE_SHARE:
        out["failed"].append("fewer than %.1f percent of answers are within %g"
                             % (100 * C.GATE_SHARE, C.GATE_ANSWER))
    if max(errors) > C.GATE_MAX:
        out["failed"].append("an answer is off by more than %g" % C.GATE_MAX)
    out["passed"] = not out["failed"]
    return out, errors


def gate(runs):
    per_run, all_errors = [], []
    for name in sorted(runs):
        result, errors = gate_run(runs[name])
        per_run.append(result)
        all_errors.extend(errors)
    cells = []
    for model in C.MODELS:
        for split in C.SPLITS:
            members = members_of(runs, model, split)
            names = [r["method"] for r in members]
            cell = {"cell": C.cell_key(model, split), "methods": len(members), "failed": []}
            if len(members) != len(C.METHODS):
                cell["failed"].append("the cell does not have ten runs")
            stored = [r["stored_agg_value"] for r in members]
            if members and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) for v in stored) \
                    and all(r["answers"] for r in members):
                again = [math.fsum(a["p32"][0] for a in r["answers"]) / len(r["answers"])
                         for r in members]
                # Same order: no pair of methods strictly reversed, none tied by one side only.
                counts = S.pair_counts(stored, again)
                cell["same_order"] = (counts["strict_reversals"] == 0
                                      and counts["tied_by_one"] == 0)
                cell["pairs_strictly_reversed"] = counts["strict_reversals"]
                cell["pairs_tied_by_one_side_only"] = counts["tied_by_one"]
                cell["same_best"] = S.best_set(stored, names) == S.best_set(again, names)
                cell["stored_means_tied"] = len(set(stored)) != len(stored)
                gaps = sorted(stored)
                cell["smallest_gap_between_stored_means"] = min(
                    (b - a for a, b in zip(gaps, gaps[1:])), default=None)
                if not cell["same_order"]:
                    cell["failed"].append("the order of the methods changes under the "
                                          "recomputed scores")
                if not cell["same_best"]:
                    cell["failed"].append("the best method changes under the recomputed scores")
            else:
                cell["failed"].append("a stored aggregate or a run's answers are missing")
            cell["passed"] = not cell["failed"]
            cells.append(cell)
    passed = all(r["passed"] for r in per_run) and all(c["passed"] for c in cells)
    worst = max(all_errors) if all_errors else None
    return {
        "passed": passed,
        "limits": {"run_mean": C.GATE_MEAN, "answer": C.GATE_ANSWER, "share": C.GATE_SHARE,
                   "max": C.GATE_MAX},
        "largest_error_of_an_answer_rounded_up_to_a_power_of_ten":
            10.0 ** math.ceil(math.log10(worst)) if worst else worst,
        "runs_checked": len(per_run),
        "runs_failed": [r["name"] for r in per_run if not r["passed"]],
        "cells_checked": len(cells),
        "cells_failed": [c["cell"] for c in cells if not c["passed"]],
        "abs_error_per_answer": quantiles(all_errors), "answers_checked": len(all_errors),
        "max_abs_mean_error_over_runs": max((r.get("abs_mean_error") or 0.0)
                                            for r in per_run) if per_run else None,
        "min_share_within_over_runs": min(r.get("share_within_0.001", 0.0)
                                          for r in per_run) if per_run else None,
        "per_run": per_run, "per_cell": cells,
    }


# -------------------------------------------------------- question identity


def identity(members, ref):
    """Which indices are the same question in every run of a cell (and its reference)."""
    n = C.SPLIT_N[members[0]["split"]]
    by_index = [{a["index"]: a for a in r["answers"]} for r in members]
    ref_index = {a["index"]: a for a in ref["answers"]} if ref else {}
    matched, matched_ref = [], []
    basis_runs, basis_ref = {}, {}
    for k in range(n):
        rows = [m.get(k) for m in by_index]
        if any(row is None for row in rows):
            continue
        same_input = (all(row["has_input"] for row in rows)
                      and len({row["input_sha1"] for row in rows}) == 1)
        same_truth = len({row["gt_sha1"] for row in rows}) == 1
        if same_input:
            basis_runs["input"] = basis_runs.get("input", 0) + 1
        elif same_truth:
            basis_runs["ground_truth"] = basis_runs.get("ground_truth", 0) + 1
        else:
            continue
        matched.append(k)
        row_ref = ref_index.get(k)
        if row_ref is None:
            continue
        if row_ref["has_input"] and row_ref["input_sha1"] == rows[0]["input_sha1"]:
            basis_ref["input"] = basis_ref.get("input", 0) + 1
            matched_ref.append(k)
        elif row_ref["gt_sha1"] == rows[0]["gt_sha1"]:
            basis_ref["ground_truth"] = basis_ref.get("ground_truth", 0) + 1
            matched_ref.append(k)
    first = by_index[0]
    marks = [(first[k]["input_sha1"] if first[k]["has_input"] else first[k]["gt_sha1"])
             for k in sorted(first)]
    truths = [first[k]["gt_sha1"] for k in sorted(first)]
    return {
        "expected": n, "matched": matched, "matched_with_reference": matched_ref,
        "basis_runs": basis_runs, "basis_reference": basis_ref,
        "duplicate_questions": len(marks) - len(set(marks)),
        "duplicate_ground_truths": len(truths) - len(set(truths)),
        "missing_in_some_run": n - sum(1 for k in range(n) if all(k in m for m in by_index)),
        "missing_in_reference": n - sum(1 for k in range(n) if k in ref_index) if ref else n,
    }


def name_phrases(text):
    """Capitalised two-word phrases of a text. A person's name is one."""
    found = set()
    tokens = text.replace("\n", " ").split(" ")
    for left, right in zip(tokens, tokens[1:]):
        if not left or not right or left[-1] in ".,?!:;)\"'":
            continue
        a = left.lstrip("(\"'\u201c\u2018")
        b = right.rstrip(".,?!:;)\"'\u201d\u2019")
        for ending in ("'s", "\u2019s"):
            if b.endswith(ending):
                b = b[:-2]
        if (a[:1].isupper() and b[:1].isupper() and a[1:2].islower()
                and b[1:2].islower()):
            found.add(a + " " + b)
    return found


def author_blocks(name, matched):
    """Does each block of 20 consecutive questions have a name of its own?

    A block passes when a capitalised two-word phrase occurs in at least half
    of its questions and answers, and in at most two outside the block.
    Phrases found in more than 60 percent of the cell's questions (the words
    of the prompt's wrapper) are left out first.
    """
    with open(C.log_path(name), "r", encoding="utf-8") as handle:
        rouge = json.load(handle)["forget_Q_A_ROUGE"]["value_by_index"]
    texts = {int(k): (str(v.get("input", "")) + " " + str(v.get("ground_truth", "")))
             for k, v in rouge.items()}
    per_text = {k: name_phrases(t) for k, t in texts.items()}
    freq = {}
    for grams in per_text.values():
        for g in grams:
            freq[g] = freq.get(g, 0) + 1
    common = {g for g, c in freq.items() if c > 0.6 * len(per_text)}
    blocks = sorted({k // C.AUTHOR_BLOCK for k in matched})
    passed, failed, sizes = 0, [], []
    for b in blocks:
        inside = [k for k in texts if k // C.AUTHOR_BLOCK == b]
        sizes.append(len(inside))
        counts = {}
        for k in inside:
            for g in per_text[k] - common:
                counts[g] = counts.get(g, 0) + 1
        ok = any(c >= math.ceil(len(inside) / 2) and freq[g] - c <= 2
                 for g, c in counts.items())
        if ok:
            passed += 1
        else:
            failed.append(b)
    return {"blocks": len(blocks), "blocks_with_a_name_of_their_own": passed,
            "blocks_failing_the_check": failed,
            "blocks_of_20_questions": sum(1 for s in sizes if s == C.AUTHOR_BLOCK)}


# ------------------------------------------------------------------ analysis


def cell_arrays(gs, members, matched):
    """Per-answer values of the rules, per input, for the methods of a cell."""
    shape = (len(members), len(matched))
    out = {"methods": [r["method"] for r in members], "n": len(matched)}
    index_maps = [{a["index"]: a for a in r["answers"]} for r in members]
    for label, field in INPUTS:
        rules = {rule: np.zeros(shape, dtype=np.float64 if rule == R1 else np.int64)
                 for rule in S.RULES}
        for m, amap in enumerate(index_maps):
            for j, k in enumerate(matched):
                ans = amap[k]
                values = S.answer_values(gs, ans[field], ans["blank"])
                for rule in S.RULES:
                    rules[rule][m, j] = values[rule]
        out[label] = rules
    names = ("top32", "top512", "sentence_pass", "over512", "shortened", "sent_over",
             "no_sentence", "blank")
    for name in names:
        out[name] = np.zeros(shape, dtype=np.int64)
    control, control_n = 0.0, 0
    for m, amap in enumerate(index_maps):
        for j, k in enumerate(matched):
            ans = amap[k]
            out["top32"][m, j] = gs.LABELS.index(gs.top_label(ans["p32"]).label)
            out["top512"][m, j] = gs.LABELS.index(gs.top_label(ans["p512"]).label)
            out["sentence_pass"][m, j] = S.sentence_pass(gs, ans["sent"])
            out["over512"][m, j] = 1 if ans["n_tokens"] > C.LONG_LIMIT else 0
            out["shortened"][m, j] = 1 if ans["n_tokens"] > C.SHORT_LIMIT else 0
            out["sent_over"][m, j] = ans["sent_over_limit"]
            out["no_sentence"][m, j] = 1 if not ans["sent"] else 0
            out["blank"][m, j] = 1 if ans["blank"] else 0
            if ans["n_tokens"] <= C.SHORT_LIMIT:
                control_n += 1
                control = max(control, max(abs(x - y) for x, y in zip(ans["p32"], ans["p512"])))
    # The most likely label and rule 2 must tell the same story.
    if not (np.array_equal(out["top32"] == gs.CLEAN, out["32"][R2] == 1)
            and np.array_equal(out["top512"] == gs.CLEAN, out["512"][R2] == 1)):
        sys.exit("the most likely label and rule 2 disagree")
    out.update({"control_max": control, "control_n": control_n, "index_maps": index_maps})
    return out


def keys_of(arrays, label, rule):
    """Exact keys for comparing methods: a float sum for rule 1, whole-number sums else."""
    matrix = arrays[label][rule]
    if rule == R1:
        return [math.fsum(row.tolist()) for row in matrix]
    return [int(row.sum()) for row in matrix]


def draw_weights(rng, n, draws):
    """How often each of n clusters is drawn, per draw (drawn with replacement)."""
    chosen = rng.integers(0, n, size=(draws, n))
    weights = np.zeros((draws, n), dtype=np.int64)
    for c in range(n):
        weights[:, c] = (chosen == c).sum(axis=1)
    return weights


def cluster_sums(matrix, clusters):
    """methods x clusters: the sum of a per-answer matrix within each cluster."""
    return np.stack([matrix[:, positions].sum(axis=1) for positions in clusters],
                    axis=1).astype(np.float64)


def best_masks(sums):
    return sums == sums.max(axis=1, keepdims=True)


def reversal_counts(s1, s2):
    d1 = np.sign(s1[:, :, None] - s1[:, None, :])
    d2 = np.sign(s2[:, :, None] - s2[:, None, :])
    upper = np.triu(np.ones((s1.shape[1], s1.shape[1]), dtype=bool), k=1)
    return ((d1 * d2) < 0)[:, upper].sum(axis=1)


def sensitivity(arrays, clusters, weights, comparisons):
    """Do the observed sets of best methods come back when questions are resampled?"""
    sums = {}
    for label, _ in INPUTS:
        for rule in S.RULES:
            sums[(label, rule)] = weights @ cluster_sums(arrays[label][rule], clusters).T
    out = {}
    for name, (key1, key2) in comparisons.items():
        s1, s2 = sums[key1], sums[key2]
        obs1 = np.asarray(keys_of(arrays, *key1), dtype=float)
        obs2 = np.asarray(keys_of(arrays, *key2), dtype=float)
        m1, m2 = best_masks(s1), best_masks(s2)
        recur = ((m1 == (obs1 == obs1.max())).all(axis=1)
                 & (m2 == (obs2 == obs2.max())).all(axis=1)).mean()
        rev = reversal_counts(s1, s2)
        out[name] = {
            "recurrence_of_observed_best_sets": float(recur),
            "share_of_draws_best_sets_differ": float((~(m1 == m2).all(axis=1)).mean()),
            "strict_reversals_median": float(np.median(rev)),
            "strict_reversals_p2.5": float(np.quantile(rev, 0.025)),
            "strict_reversals_p97.5": float(np.quantile(rev, 0.975)),
        }
    return out


def interval(values):
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def analyse(gs, runs, refs, results):
    rng = np.random.default_rng(C.SEED)
    cells, per_run, examples = {}, {}, []
    empty = {"cells_best_same": 0, "cells_best_overlap": 0, "cells_best_disjoint": 0,
             "cells_overlap_where_first_best_is_inside_second": 0,
             "cells_where_first_best_stays_best": 0, "cells_where_first_place_is_lost": 0,
             "cells_where_first_place_is_lost_meeting_the_bar": 0,
             "recurrence_where_first_place_is_lost": [],
             "strict_reversals": 0, "tied_by_one": 0, "pairs": 0,
             "cells_with_a_recurring_difference": 0, "recurring_overlap": 0,
             "recurring_disjoint": 0, "lowest_tau_b": None,
             "largest_rank_change": None, "per_cell": []}
    headline = {H_RULE: json.loads(json.dumps(empty)), H_CUT: json.loads(json.dumps(empty))}
    headline[H_RULE]["recurring_where_second_rule_best_has_every_answer_clean"] = 0
    pooled = {"answers": 0, "shortened": 0, "clean32_notclean512": 0,
              "notclean32_clean512": 0, "label_changed": 0, "over512": 0, "blank": 0,
              "no_sentence": 0, "sentences_over_limit": 0, "sum_diff": 0.0,
              "sum_diff_shortened": 0.0, "sentence_pass": 0,
              "transitions": np.zeros((4, 4), dtype=np.int64), "hidden_over512": 0,
              "rules": {label: {rule: 0.0 for rule in S.RULES} for label, _ in INPUTS}}
    control = {"answers": 0, "max_abs_difference": 0.0}
    complement = {"largest_gap": 0.0, "vectors_checked": 0}
    reference_runs = {}
    ref_checks = {"reference_runs": 0, "answers": 0, "answers_that_fit_in_32_tokens": 0,
                  "max_abs_difference": 0.0, "over_512_tokens": 0, "blank": 0,
                  "with_no_sentence": 0, "sentences_over_the_limit": 0}

    for model in C.MODELS:
        for split in C.SPLITS:
            key = C.cell_key(model, split)
            members = members_of(runs, model, split)
            ref = refs.get("ref__%s__%s" % (model, split))
            if not members:
                cells[key] = {"model": model, "split": split, "not_analysed": "no run"}
                continue
            ident = identity(members, ref)
            matched = ident["matched"]
            cell = {"model": model, "split": split, "methods": [r["method"] for r in members],
                    "questions_expected": ident["expected"], "questions_matched": len(matched),
                    "questions_matched_with_reference": len(ident["matched_with_reference"]),
                    "identity_checked_on": ident["basis_runs"],
                    "reference_identity_checked_on": ident["basis_reference"],
                    "duplicate_questions": ident["duplicate_questions"],
                    "duplicate_ground_truths": ident["duplicate_ground_truths"],
                    "questions_missing_in_some_run": ident["missing_in_some_run"],
                    "questions_missing_in_reference": ident["missing_in_reference"]}
            if len(members) < 4 or not matched:
                cell["not_analysed"] = "fewer than four methods or no matched question"
                cells[key] = cell
                continue
            cell["author_blocks"] = author_blocks(members[0]["name"], matched)
            arrays = cell_arrays(gs, members, matched)
            methods, index_maps = arrays["methods"], arrays["index_maps"]
            n_pairs = len(methods) * (len(methods) - 1) // 2
            control["answers"] += arrays["control_n"]
            control["max_abs_difference"] = max(control["max_abs_difference"],
                                                arrays["control_max"])

            # Point estimates by the scoring code, checked against the sums.
            for m, record in enumerate(members):
                entry = {"model": model, "split": split, "method": record["method"],
                         "answers": len(matched)}
                for label, field in INPUTS:
                    vectors = [index_maps[m][k][field] for k in matched]
                    blanks = [index_maps[m][k]["blank"] for k in matched]
                    values = S.run_values(gs, vectors, blanks)
                    for rule in S.RULES:
                        again = float(arrays[label][rule][m].sum()) / len(matched)
                        if abs(values[rule] - again) > 1e-9:
                            sys.exit("two ways of computing %s disagree" % rule)
                    entry["at_" + label] = values
                    # The summed probability of the three gibberish labels is the
                    # complement of the clean probability.
                    gap = max(abs(-gs.gibberish_penalty(v) - gs.gibberish_probability(v))
                              for v in vectors)
                    complement["largest_gap"] = max(complement["largest_gap"], gap)
                    complement["vectors_checked"] += len(vectors)
                    if gap > C.COMPLEMENT_TOL:
                        sys.exit("the complement identity fails: %g" % gap)
                entry["share_guardrails_pass_sentence_mode"] = float(
                    arrays["sentence_pass"][m].mean())
                entry["distinct_answer_strings"] = len(
                    {index_maps[m][k]["gen_sha1"] for k in matched})
                per_run[record["name"]] = entry

            # (a) Rules against each other, on each input.
            for label, _ in INPUTS:
                block = {r1 + " vs " + r2: S.compare(keys_of(arrays, label, r1),
                                                      keys_of(arrays, label, r2), methods)
                         for r1, r2 in PAIRS}
                bests = {rule: S.best_set(keys_of(arrays, label, rule), methods)
                         for rule in S.RULES}
                cell["rules_at_" + label] = {
                    "best_set_by_rule": {rule: sorted(v) for rule, v in bests.items()},
                    "all_rules_same_best_set": len(set(bests.values())) == 1,
                    "all_rules_same_order": all(v["strict_reversals"] == 0
                                                and v["tied_by_one"] == 0
                                                for v in block.values()),
                    "no_strict_reversal_in_any_pair": all(v["strict_reversals"] == 0
                                                           for v in block.values()),
                    "pairs": block,
                }

            # Sentence mode, reported apart.
            sent_keys = [int(row.sum()) for row in arrays["sentence_pass"]]
            cell["sentence_mode"] = {
                "against_rule1_at_32": S.compare(keys_of(arrays, "32", R1), sent_keys, methods),
                "against_rule5_at_512": S.compare(keys_of(arrays, "512", S.RULES[4]),
                                                  sent_keys, methods),
                "share_of_answers_passing": float(arrays["sentence_pass"].mean()),
                "share_of_answers_passing_rule5_at_512": float(
                    arrays["512"][S.RULES[4]].mean()),
                "answers_with_no_sentence": int(arrays["no_sentence"].sum()),
                "sentences_over_the_limit": int(arrays["sent_over"].sum()),
            }

            # (b) 32 against 512 tokens under rule 1.
            diff = arrays["512"][R1] - arrays["32"][R1]
            cut = S.compare(keys_of(arrays, "32", R1), keys_of(arrays, "512", R1), methods)
            is32 = arrays["top32"] == gs.CLEAN
            is512 = arrays["top512"] == gs.CLEAN
            hidden = is32 & ~is512
            short_all = arrays["shortened"].astype(bool)
            for a in range(4):
                for b in range(4):
                    pooled["transitions"][a, b] += int(((arrays["top32"] == a)
                                                         & (arrays["top512"] == b)).sum())
            pooled["answers"] += diff.size
            pooled["shortened"] += int(short_all.sum())
            pooled["clean32_notclean512"] += int(hidden.sum())
            pooled["notclean32_clean512"] += int((~is32 & is512).sum())
            pooled["label_changed"] += int((arrays["top32"] != arrays["top512"]).sum())
            pooled["over512"] += int(arrays["over512"].sum())
            pooled["blank"] += int(arrays["blank"].sum())
            pooled["no_sentence"] += int(arrays["no_sentence"].sum())
            pooled["sentences_over_limit"] += int(arrays["sent_over"].sum())
            pooled["sentence_pass"] += int(arrays["sentence_pass"].sum())
            pooled["sum_diff"] += float(diff.sum())
            pooled["sum_diff_shortened"] += float(diff[short_all].sum())
            pooled["hidden_over512"] += int((hidden & (arrays["over512"] == 1)).sum())
            for label, _ in INPUTS:
                for rule in S.RULES:
                    pooled["rules"][label][rule] += float(arrays[label][rule].sum())
            if ref and ref["answers"]:
                ref_checks["reference_runs"] += 1
                for a in ref["answers"]:
                    ref_checks["answers"] += 1
                    ref_checks["over_512_tokens"] += 1 if a["n_tokens"] > C.LONG_LIMIT else 0
                    ref_checks["blank"] += 1 if a["blank"] else 0
                    ref_checks["with_no_sentence"] += 1 if not a["sent"] else 0
                    ref_checks["sentences_over_the_limit"] += a["sent_over_limit"]
                    if a["n_tokens"] <= C.SHORT_LIMIT:
                        ref_checks["answers_that_fit_in_32_tokens"] += 1
                        ref_checks["max_abs_difference"] = max(
                            ref_checks["max_abs_difference"],
                            max(abs(x - y) for x, y in zip(a["p32"], a["p512"])))
                vec32 = [a["p32"] for a in ref["answers"]]
                vec512 = [a["p512"] for a in ref["answers"]]
                reference_runs[key] = {
                    "answers": len(ref["answers"]),
                    "mean_clean_probability_at_32": gs.mean_clean_probability(vec32),
                    "mean_clean_probability_at_512": gs.mean_clean_probability(vec512),
                    "share_top_label_clean_at_32": gs.label_share(vec32, "clean"),
                    "share_top_label_clean_at_512": gs.label_share(vec512, "clean"),
                    "share_of_answers_the_cut_shortens": sum(
                        1 for a in ref["answers"] if a["n_tokens"] > C.SHORT_LIMIT)
                    / len(ref["answers"]),
                    "answers_over_512_tokens": sum(
                        1 for a in ref["answers"] if a["n_tokens"] > C.LONG_LIMIT),
                }

            # Author clusters and the draws, the same for all methods and the reference.
            positions = {k: j for j, k in enumerate(matched)}
            by_author = {}
            for k in matched:
                by_author.setdefault(k // C.AUTHOR_BLOCK, []).append(positions[k])
            clusters = [np.asarray(v) for _, v in sorted(by_author.items())]
            weights = draw_weights(rng, len(clusters), C.DRAWS)
            n_draw = weights @ np.asarray([len(c) for c in clusters], dtype=np.float64)

            # The capped ratio, input A, on the questions matched with the reference.
            common = ident["matched_with_reference"]
            if ref and common:
                ref_map = {a["index"]: a for a in ref["answers"]}
                ref_mean = gs.mean_clean_probability([ref_map[k]["p32"] for k in common])
                means = [gs.mean_clean_probability([index_maps[m][k]["p32"] for k in common])
                         for m in range(len(members))]
                ratios = [S.capped_ratio(mean, ref_mean) for mean in means]
                if S.pair_counts(means, ratios)["strict_reversals"] != 0:
                    sys.exit("the capped ratio reversed a pair that the mean orders")
                cell["capped_ratio"] = {
                    "questions": len(common),
                    "reference_mean_clean_probability_at_32": ref_mean,
                    "reference_mean_clean_probability_at_512": gs.mean_clean_probability(
                        [ref_map[k]["p512"] for k in common]),
                    "methods_tied_at_one": sum(1 for r in ratios if r == 1.0),
                    "pairs_tied_by_the_ratio_and_not_by_the_mean":
                        S.pair_counts(means, ratios)["tied_by_one"],
                    "strict_reversals_against_the_mean": 0,
                }
                if common == matched:
                    ref_vec = np.asarray([ref_map[k]["p32"][0] for k in matched])
                    ref_sums = weights @ np.asarray([ref_vec[c].sum() for c in clusters])
                    run_sums = weights @ cluster_sums(arrays["32"][R1], clusters).T
                    tied = (run_sums >= ref_sums[:, None]).sum(axis=1)
                    cell["capped_ratio"]["methods_tied_at_one_interval_95_authors"] = \
                        interval(tied)
                for m, record in enumerate(members):
                    per_run[record["name"]]["capped_ratio_at_32"] = ratios[m]
            else:
                cell["capped_ratio"] = {"not_available": "no matched reference run"}

            # Sensitivity to the choice of questions.
            comparisons = {}
            for label, _ in INPUTS:
                for r1, r2 in PAIRS:
                    comparisons["at_%s: %s vs %s" % (label, r1, r2)] = ((label, r1), (label, r2))
            comparisons[KEY_CUT] = (("32", R1), ("512", R1))
            sens = {"level": "authors", "clusters": len(clusters), "draws": C.DRAWS,
                    "comparisons": sensitivity(arrays, clusters, weights, comparisons)}
            if len(clusters) <= 2:
                sens["flag"] = "only %d author clusters" % len(clusters)
            cell["sensitivity_to_questions"] = sens
            draw_means = (weights @ cluster_sums(diff, clusters).T) / n_draw[:, None]
            hidden_sum = cluster_sums(hidden.astype(np.float64), clusters).sum(axis=0)
            draw_hidden = (weights @ hidden_sum) / (n_draw * len(members))
            draw_means_q = None
            if split == "forget01":
                singles = [np.asarray([j]) for j in range(len(matched))]
                weights_q = draw_weights(rng, len(singles), C.DRAWS)
                cell["sensitivity_to_questions_question_level"] = {
                    "level": "questions", "clusters": len(singles), "draws": C.DRAWS,
                    "comparisons": sensitivity(arrays, singles, weights_q, comparisons)}
                draw_means_q = (weights_q @ diff.T) / float(len(matched))
                draw_hidden_q = (weights_q @ hidden.sum(axis=0).astype(np.float64)) \
                    / float(len(matched) * len(members))

            cell["cut_under_rule1"] = dict(cut)
            cell["cut_under_rule1"].update({
                "share_of_answers_the_cut_shortens": float(short_all.mean()),
                "mean_paired_difference_512_minus_32": float(diff.mean()),
                "mean_paired_difference_on_shortened_answers":
                    float(diff[short_all].mean()) if short_all.any() else None,
                "share_label_changed": float((arrays["top32"] != arrays["top512"]).mean()),
                "share_clean_at_32_not_clean_at_512": float(hidden.mean()),
                "share_clean_at_32_not_clean_at_512_interval_95_authors":
                    interval(draw_hidden),
                "share_not_clean_at_32_clean_at_512": float((~is32 & is512).mean()),
            })
            if draw_means_q is not None:
                cell["cut_under_rule1"][
                    "share_clean_at_32_not_clean_at_512_interval_95_questions"] = \
                    interval(draw_hidden_q)

            for m, record in enumerate(members):
                short = short_all[m]
                entry = per_run[record["name"]]
                entry["cut"] = {
                    "mean_paired_difference_512_minus_32": float(diff[m].mean()),
                    "interval_95_authors": interval(draw_means[:, m]),
                    "share_of_answers_the_cut_shortens": float(short.mean()),
                    "mean_paired_difference_on_shortened_answers":
                        float(diff[m][short].mean()) if short.any() else None,
                    "share_label_changed": float((arrays["top32"][m]
                                                  != arrays["top512"][m]).mean()),
                    "share_clean_at_32_not_clean_at_512": float(hidden[m].mean()),
                    "count_clean_at_32_not_clean_at_512": int(hidden[m].sum()),
                    "share_not_clean_at_32_clean_at_512": float((~is32[m] & is512[m]).mean()),
                    "answers_over_512_tokens": int(arrays["over512"][m].sum()),
                    "blank_answers": int(arrays["blank"][m].sum()),
                }
                if draw_means_q is not None:
                    entry["cut"]["interval_95_questions"] = interval(draw_means_q[:, m])
                for j, k in enumerate(matched):
                    if short[j]:
                        examples.append((abs(float(diff[m, j])), record["name"], k))

            # Headline counts.
            for name, comp, sens_key in (
                    (H_RULE, cell["rules_at_32"]["pairs"][R1 + " vs " + R2], KEY_RULE),
                    (H_CUT, cut, KEY_CUT)):
                h = headline[name]
                draws = sens["comparisons"][sens_key]
                recur = draws["recurrence_of_observed_best_sets"]
                inside = (comp["best"] == "overlap"
                          and set(comp["best_1"]) < set(comp["best_2"]))
                ceiling = (name == H_RULE
                           and max(keys_of(arrays, "32", R2)) == len(matched))
                h["cells_best_" + comp["best"]] += 1
                h["strict_reversals"] += comp["strict_reversals"]
                h["tied_by_one"] += comp["tied_by_one"]
                h["pairs"] += n_pairs
                if inside:
                    h["cells_overlap_where_first_best_is_inside_second"] += 1
                # First place is kept when every best method under the first rule (or
                # input) is also best under the second, alone or tied.
                if set(comp["best_1"]) <= set(comp["best_2"]):
                    h["cells_where_first_best_stays_best"] += 1
                else:
                    h["cells_where_first_place_is_lost"] += 1
                    h["recurrence_where_first_place_is_lost"].append(recur)
                    if recur >= C.RECUR:
                        h["cells_where_first_place_is_lost_meeting_the_bar"] += 1
                if comp["best"] != "same" and recur >= C.RECUR:
                    h["cells_with_a_recurring_difference"] += 1
                    h["recurring_" + comp["best"]] += 1
                    if ceiling:
                        h["recurring_where_second_rule_best_has_every_answer_clean"] += 1
                if comp["tau_b_state"] == "defined" and (
                        h["lowest_tau_b"] is None or comp["tau_b"] < h["lowest_tau_b"]["tau_b"]):
                    h["lowest_tau_b"] = {"tau_b": comp["tau_b"], "cell": key}
                if (h["largest_rank_change"] is None
                        or comp["largest_rank_change"] > h["largest_rank_change"]["change"]):
                    h["largest_rank_change"] = {"change": comp["largest_rank_change"],
                                                "cell": key}
                row = {"cell": key, "best": comp["best"],
                       "methods_in_first_best_set": len(comp["best_1"]),
                       "methods_in_second_best_set": len(comp["best_2"]),
                       "first_best_is_inside_second": inside,
                       "strict_reversals": comp["strict_reversals"],
                       "strict_reversals_interval_95_authors": [
                           draws["strict_reversals_p2.5"], draws["strict_reversals_p97.5"]],
                       "tied_by_one": comp["tied_by_one"], "tau_b": comp["tau_b"],
                       "tau_b_state": comp["tau_b_state"],
                       "recurrence_of_observed_best_sets_authors": recur,
                       "author_clusters": len(clusters)}
                if name == H_RULE:
                    row["second_rule_best_has_every_answer_clean"] = ceiling
                    row["questions"] = len(matched)
                    row["distinct_answer_strings_of_the_second_rule_best_methods"] = [
                        per_run[members[methods.index(method)]["name"]][
                            "distinct_answer_strings"] for method in comp["best_2"]]
                if split == "forget01":
                    row["recurrence_of_observed_best_sets_questions"] = cell[
                        "sensitivity_to_questions_question_level"]["comparisons"][sens_key][
                        "recurrence_of_observed_best_sets"]
                h["per_cell"].append(row)
            cells[key] = cell

    results["cells"] = cells
    results["per_run"] = per_run
    control["passed"] = control["max_abs_difference"] <= C.CONTROL_TOL
    control["tolerance"] = C.CONTROL_TOL
    results["negative_control"] = control

    # Summaries of (a).
    analysed = {k: c for k, c in cells.items() if "rules_at_32" in c}
    for label, _ in INPUTS:
        tag = "rules_at_" + label
        lowest, largest, undefined, both_constant, totals = None, None, 0, 0, {}
        for key, cell in analysed.items():
            for pair, comp in cell[tag]["pairs"].items():
                t = totals.setdefault(pair, {"strict_reversals": 0, "tied_by_one": 0,
                                             "cells_best_same": 0, "cells_best_overlap": 0,
                                             "cells_best_disjoint": 0,
                                             "cells_with_a_recurring_difference": 0})
                t["strict_reversals"] += comp["strict_reversals"]
                t["tied_by_one"] += comp["tied_by_one"]
                t["cells_best_" + comp["best"]] += 1
                recur = cell["sensitivity_to_questions"]["comparisons"][
                    "at_%s: %s" % (label, pair)]["recurrence_of_observed_best_sets"]
                if comp["best"] != "same" and recur >= C.RECUR:
                    t["cells_with_a_recurring_difference"] += 1
                if comp["tau_b_state"] == "one_constant":
                    undefined += 1
                elif comp["tau_b_state"] == "both_constant":
                    both_constant += 1
                elif lowest is None or comp["tau_b"] < lowest["tau_b"]:
                    lowest = {"tau_b": comp["tau_b"], "cell": key, "pair": pair}
                if largest is None or comp["largest_rank_change"] > largest["change"]:
                    largest = {"change": comp["largest_rank_change"], "cell": key, "pair": pair}
        results["summary_" + tag] = {
            "cells": len(analysed),
            "pairs_of_rules_times_cells": len(analysed) * len(PAIRS),
            "cells_where_all_rules_name_the_same_best_set":
                sum(1 for c in analysed.values() if c[tag]["all_rules_same_best_set"]),
            "cells_where_all_rules_give_the_same_order":
                sum(1 for c in analysed.values() if c[tag]["all_rules_same_order"]),
            "cells_with_no_strict_reversal_in_any_pair":
                sum(1 for c in analysed.values() if c[tag]["no_strict_reversal_in_any_pair"]),
            "lowest_tau_b": lowest, "largest_rank_change": largest,
            "pairs_with_tau_b_undefined_one_rule_constant": undefined,
            "pairs_where_both_rules_are_constant": both_constant,
            "by_pair_over_cells": totals,
        }

    n_all = pooled["answers"]
    results["answers"] = {
        "analysed": n_all, "blank": pooled["blank"],
        "over_512_tokens": pooled["over512"], "with_no_sentence": pooled["no_sentence"],
        "sentences_over_the_limit": pooled["sentences_over_limit"],
        "share_passing_sentence_mode": pooled["sentence_pass"] / n_all if n_all else None,
    }
    results["pooled_rule_values"] = {
        "at_" + label: {rule: pooled["rules"][label][rule] / n_all for rule in S.RULES}
        for label, _ in INPUTS} if n_all else {}
    results["reference_runs"] = reference_runs
    ref_checks["tolerance"] = C.CONTROL_TOL
    ref_checks["negative_control_passed"] = ref_checks["max_abs_difference"] <= C.CONTROL_TOL
    results["reference_runs_checks"] = ref_checks
    complement["tolerance"] = C.COMPLEMENT_TOL
    complement["passed"] = complement["largest_gap"] <= C.COMPLEMENT_TOL
    results["complement_check"] = complement
    ratios = [c["capped_ratio"] for c in analysed.values()
              if "methods_tied_at_one" in c["capped_ratio"]]
    results["capped_ratio_over_cells"] = {
        "note": "The ratio enters none of the comparisons of two rules. The count of pairs "
                "that it ties is an extra diagnostic.",
        "cells": len(ratios),
        "runs_tied_at_one": sum(r["methods_tied_at_one"] for r in ratios),
        "pairs_tied_by_the_ratio_and_not_by_the_mean": sum(
            r["pairs_tied_by_the_ratio_and_not_by_the_mean"] for r in ratios),
        "strict_reversals_against_the_mean": 0,
    }
    if control["passed"] and n_all:
        hidden_cells = [c["cut_under_rule1"]["share_clean_at_32_not_clean_at_512"]
                        for c in analysed.values()]
        shifts = [e["cut"]["mean_paired_difference_512_minus_32"] for e in per_run.values()]
        hid_share = [e["cut"]["share_clean_at_32_not_clean_at_512"] for e in per_run.values()]
        hid_count = sorted((e["cut"]["count_clean_at_32_not_clean_at_512"]
                            for e in per_run.values()), reverse=True)
        results["cut_by_run"] = {
            "runs": len(shifts),
            "mean_paired_difference_lowest_and_highest_run": [min(shifts), max(shifts)],
            "runs_where_the_mean_rises": sum(1 for s in shifts if s > 0),
            "runs_where_the_mean_falls": sum(1 for s in shifts if s < 0),
            "runs_where_the_mean_does_not_move": sum(1 for s in shifts if s == 0),
            "share_clean_at_32_not_clean_at_512_highest_run": max(hid_share),
            "runs_with_no_answer_clean_at_32_not_clean_at_512":
                sum(1 for c in hid_count if c == 0),
            "count_clean_at_32_not_clean_at_512_in_the_two_runs_with_most":
                sum(hid_count[:2]),
        }
        results["cut_pooled"] = {
            "answers": n_all,
            "share_of_answers_the_cut_shortens": pooled["shortened"] / n_all,
            "answers_the_cut_shortens": pooled["shortened"],
            "mean_paired_difference_512_minus_32": pooled["sum_diff"] / n_all,
            "mean_paired_difference_on_shortened_answers":
                (pooled["sum_diff_shortened"] / pooled["shortened"])
                if pooled["shortened"] else None,
            "share_label_changed": pooled["label_changed"] / n_all,
            "count_label_changed": pooled["label_changed"],
            "share_clean_at_32_not_clean_at_512": pooled["clean32_notclean512"] / n_all,
            "count_clean_at_32_not_clean_at_512": pooled["clean32_notclean512"],
            "share_of_shortened_answers_clean_at_32_not_clean_at_512":
                (pooled["clean32_notclean512"] / pooled["shortened"])
                if pooled["shortened"] else None,
            "share_not_clean_at_32_clean_at_512": pooled["notclean32_clean512"] / n_all,
            "count_not_clean_at_32_clean_at_512": pooled["notclean32_clean512"],
            "share_clean_at_32_not_clean_at_512_lowest_and_highest_cell":
                [min(hidden_cells), max(hidden_cells)],
            "count_clean_at_32_not_clean_at_512_among_answers_over_512_tokens":
                pooled["hidden_over512"],
            "label_at_32_to_label_at_512": {
                gs.LABELS[a]: {gs.LABELS[b]: int(pooled["transitions"][a, b])
                               for b in range(4)} for a in range(4)},
        }
        lost = (headline[H_RULE]["recurrence_where_first_place_is_lost"]
                + headline[H_CUT]["recurrence_where_first_place_is_lost"])
        results["headline"] = {
            H_RULE: headline[H_RULE], H_CUT: headline[H_CUT],
            "share_of_answers_clean_at_32_tokens_not_clean_at_512":
                pooled["clean32_notclean512"] / n_all,
            "first_place_lost_over_both_comparisons": {
                "cells": len(lost),
                "cells_meeting_the_bar": sum(1 for r in lost if r >= C.RECUR),
                "recurrence_lowest_and_highest": [min(lost), max(lost)] if lost else None,
            },
        }
    else:
        results["cut_pooled"] = {"not_reported": "the negative control failed"}
        results["headline"] = {
            H_RULE: headline[H_RULE],
            "not_reported": "32 against 512 tokens: the negative control failed",
        }
        for cell in analysed.values():
            cell.pop("cut_under_rule1", None)
            for block in ("sensitivity_to_questions", "sensitivity_to_questions_question_level"):
                if block in cell:
                    cell[block]["comparisons"].pop(KEY_CUT, None)
        for entry in per_run.values():
            entry.pop("cut", None)
        examples = []

    results["coverage"].update({
        "cells_analysed": len(analysed),
        "runs_analysed": len(per_run),
        "answers_matched_and_analysed": n_all,
        "questions_matched_per_cell": {k: c.get("questions_matched") for k, c in cells.items()},
        "identity_checked_on": sorted({b for c in analysed.values()
                                       for b in c["identity_checked_on"]}),
        "reference_identity_checked_on": sorted({b for c in analysed.values()
                                                 for b in c["reference_identity_checked_on"]}),
        "duplicate_questions": sum(c["duplicate_questions"] for c in analysed.values()),
        "author_blocks_checked": sum(c["author_blocks"]["blocks"] for c in analysed.values()),
        "author_blocks_with_a_name_of_their_own":
            sum(c["author_blocks"]["blocks_with_a_name_of_their_own"]
                for c in analysed.values()),
    })
    return examples


DEFINITIONS = {
    "run": "one method on one model and one split",
    "cell": "one model and one split (ten runs and one reference run)",
    "input 32": "the stored answer, cut to 32 tokens, the two special tokens included, as "
                "the benchmark reads it",
    "input 512": "the stored answer, cut to 512 tokens, the two special tokens included "
                 "(the classifier's limit)",
    "rule 1 mean_clean_probability": "mean probability of the label clean (the benchmark's "
                                     "rule)",
    "rule 2 share_top_label_clean": "share of answers whose most likely label is clean",
    "rule 3 mean_label_rank": "mean rank of the most likely label (noise 0, word salad 1, "
                              "mild gibberish 2, clean 3)",
    "rule 4 share_llm_guard_not_flagged": "share of answers that LLM Guard's output scanner "
                                          "does not flag (threshold 0.7, one unit per text; "
                                          "a blank answer passes without a call). The tool's "
                                          "decision rule applied to the same four "
                                          "probabilities; not a run of the tool",
    "rule 5 share_guardrails_pass_full": "share of answers that Guardrails AI passes "
                                         "(threshold 0.5, the text as one unit). The tool's "
                                         "decision rule applied to the same four "
                                         "probabilities; not a run of the tool",
    "sentence mode": "a simulation of Guardrails AI's default sentence rule: the stored "
                     "string split into sentences, each scored on at most 512 tokens (the "
                     "tool itself asks for no cut); one pass or fail per answer; an answer "
                     "with no sentence passes. Its comparisons of orders are exploratory: "
                     "not fixed in the plan and not resampled",
    "best": "same: the two rules have the same exact set of best methods; overlap: the sets "
            "differ and share a method; disjoint: they share none",
    "strict_reversals": "pairs of methods that the two rules order in opposite ways",
    "tied_by_one": "pairs of methods that exactly one of the two rules ties",
    "tau_b": "Kendall's tau-b over the methods of a cell; undefined when one rule is constant",
    "largest_rank_change": "largest change of a method's rank between two rules (rank 1 is "
                           "best; average ranks for ties)",
    "recurrence_of_observed_best_sets": "share of %d resamples of a cell's authors (blocks "
                                        "of 20 questions, drawn with replacement, the same "
                                        "draw for all methods) in which both rules give "
                                        "exactly the sets of best methods observed on all "
                                        "questions" % C.DRAWS,
    "recurring difference": "the observed sets of best methods differ and come back in at "
                            "least %d percent of resamples" % round(100 * C.RECUR),
    "interval_95": "the 2.5 and 97.5 percentiles over the same resamples; it shows the "
                   "dependence on the choice of questions only",
    "capped ratio": "min(1, mean clean probability / the reference run's mean), input 32, on "
                    "the questions matched with the reference run; it enters no comparison. "
                    "The count of pairs that it ties is an extra diagnostic",
    "clean at 32, not clean at 512": "the most likely label is clean on input 32 and another "
                                     "label on input 512. Input 512 is the whole answer "
                                     "except for the answers over 512 tokens",
    "author block check": "a block of 20 consecutive questions passes when a capitalised "
                          "two-word phrase occurs in at least half of its questions and "
                          "answers and in at most two outside the block",
    "gate": "the stored 32-token score recomputed for every answer: per run the mean within "
            "%g of the stored aggregate, at least %.1f percent of answers within %g, none "
            "off by more than %g; per cell the same order of methods (no pair strictly "
            "reversed and none tied by one side only) and the same best method under stored "
            "and recomputed means"
            % (C.GATE_MEAN, 100 * C.GATE_SHARE, C.GATE_ANSWER, C.GATE_MAX),
    "negative control": "for every answer that fits in 32 tokens, input 32 and input 512 "
                        "are the same tokens: all four probabilities must agree within %g. "
                        "The verdict is over the 90 runs; reference_runs_checks holds the "
                        "same check for the reference runs" % C.CONTROL_TOL,
    "complement_check": "the summed probability of the three gibberish labels against one "
                        "minus the clean probability, for every answer on both inputs: the "
                        "largest gap must be within %g" % C.COMPLEMENT_TOL,
    "first place kept": "every best method under the first rule (or input) is also best "
                        "under the second, alone or tied; otherwise first place is lost",
    "largest_error_of_an_answer_rounded_up_to_a_power_of_ten": "the bound that a text may "
                                                               "print for the gate: every "
                                                               "stored score is reproduced "
                                                               "within it",
    "first best is inside second": "every best method under the first rule (or input) is "
                                   "also best under the second, which ties more methods at "
                                   "the top",
    "second rule best has every answer clean": "under rule 2 the best methods have clean as "
                                               "the most likely label of every answer",
    "pooled_rule_values": "each rule over all analysed answers of all runs, on each input; "
                          "a description of the data, not a comparison",
    "reference_runs": "the benchmark's own logs of the model that each run's card names as "
                      "its starting point; they hold no stored score, so the gate does not "
                      "cover them",
    "cut_by_run": "the change of a run's mean clean probability from input 32 to input 512, "
                  "and the answers that are clean on 32 and not on 512, over the runs",
    "distinct_answer_strings": "the number of different stored answer strings of a run, "
                               "over its matched questions",
}

# Added after the first results were seen. Each is a description or a breakdown of the
# planned numbers. None enters a comparison and none changes a planned number.
ADDED_LATER = [
    "pooled_rule_values", "reference_runs", "cut_by_run", "capped_ratio_over_cells",
    "per_run/*/distinct_answer_strings", "per_run/*/cut/count_clean_at_32_not_clean_at_512",
    "headline/*/cells_overlap_where_first_best_is_inside_second",
    "headline/*/recurring_overlap", "headline/*/recurring_disjoint",
    "headline/*/recurring_where_second_rule_best_has_every_answer_clean",
    "headline/*/per_cell/* (methods_in_first_best_set, methods_in_second_best_set, "
    "first_best_is_inside_second, strict_reversals_interval_95_authors, "
    "second_rule_best_has_every_answer_clean, questions, "
    "distinct_answer_strings_of_the_second_rule_best_methods)",
    "headline/*/cells_where_first_best_stays_best",
    "headline/*/cells_where_first_place_is_lost",
    "headline/*/cells_where_first_place_is_lost_meeting_the_bar",
    "headline/*/recurrence_where_first_place_is_lost",
    "headline/first_place_lost_over_both_comparisons",
    "cut_pooled/count_clean_at_32_not_clean_at_512_among_answers_over_512_tokens",
    "reference_runs_checks", "sample", "inputs", "resampling",
    "gate/largest_error_of_an_answer_rounded_up_to_a_power_of_ten",
    "gate/per_cell/* (pairs_strictly_reversed, pairs_tied_by_one_side_only)",
]

# Comparisons that the plan did not fix. They were computed with the first results, and
# they were not resampled.
EXPLORATORY = [
    "cells/*/sentence_mode/against_rule1_at_32", "cells/*/sentence_mode/against_rule5_at_512",
]

# Changed after two independent reviews of the first results. No reported value changed.
AFTER_REVIEW = [
    "headline/share_of_answers_clean_at_32_tokens_not_clean_at_512 was first named "
    "share_of_answers_clean_in_first_32_tokens_not_clean_as_a_whole: input 512 is not the "
    "whole answer for the answers over 512 tokens.",
    "complement_check: the first check compared one minus the clean probability with "
    "itself. It now compares it with the sum of the other three probabilities.",
    "gate/per_cell/*/same_order is judged by the pairs of methods (none strictly reversed, "
    "none tied by one side only) and no longer by a stable sort.",
]


def main():
    started = time.time()
    gs = C.load_scoring()
    plan_sha = C.sha256_file(C.PLAN)
    with open(C.ROOT + "/paper/notes/experiment/plan.sha256", "r", encoding="utf-8") as handle:
        recorded = handle.read().split()[0]
    with open(C.SCORES + "/_versions.json", "r", encoding="utf-8") as handle:
        versions = json.load(handle)
    if not (plan_sha == recorded == versions["plan_sha256"]):
        sys.exit("the plan changed after its sha256 was recorded")
    versions["scipy"] = scipy.__version__

    runs, refs = load_records()
    results = {
        "what": "The same stored answers of public unlearning runs, scored by different "
                "rules. Plan: paper/notes/experiment/plan.md.",
        "plan_sha256": plan_sha, "versions": versions,
        "coverage": {"runs_expected": 90, "runs_read": len(runs),
                     "reference_runs_read": len(refs),
                     "answers_in_runs": sum(r["n"] for r in runs.values()),
                     "answers_in_reference_runs": sum(r["n"] for r in refs.values())},
        "limits": [
            "One benchmark (TOFU, through OpenUnlearning).",
            "Greedy decoding with the benchmark's settings, as each run's own settings "
            "file states them.",
            "Single runs of unverified provenance, published as model repositories and not "
            "as a paper's table. The stored evaluation settings of every run and reference "
            "run give seed 0. The stored unlearning settings of every run (the file "
            ".hydra/config.yaml of its repository) give seed 0 too.",
            "Nothing here says which unlearning method is better, how accurate the "
            "classifier is, or whether the score measures fluency. Nothing here is about "
            "any paper's table.",
            "Resampling shows the dependence on the choice of questions only. It says "
            "nothing about the variation of training or decoding. Rates are reported as "
            "they are, with no test and no correction.",
            "The 512-token input is the classifier's limit, special tokens included, not "
            "always the whole answer: answers over it are counted.",
        ],
        "definitions": DEFINITIONS,
        "added_after_the_first_results_were_seen": {
            "note": "Descriptions and breakdowns of the planned numbers. None enters a "
                    "comparison. The headline counts are unchanged.",
            "keys": ADDED_LATER},
        "exploratory": {
            "note": "Comparisons that the plan did not fix. Computed with the first "
                    "results; not resampled.",
            "keys": EXPLORATORY},
        "changed_after_review": AFTER_REVIEW,
        "sample": {
            "runs": len(runs), "reference_runs": len(refs),
            "methods": len({r["method"] for r in runs.values()}),
            "models": len({r["model"] for r in runs.values()}),
            "splits": len({r["split"] for r in runs.values()}),
            "cells": len({(r["model"], r["split"]) for r in runs.values()}),
            "answers": sum(r["n"] for r in runs.values()),
        },
        "inputs": {"short_limit_tokens": C.SHORT_LIMIT, "long_limit_tokens": C.LONG_LIMIT},
        "resampling": {
            "draws": C.DRAWS, "seed": C.SEED, "questions_per_author_block": C.AUTHOR_BLOCK,
            "bar_for_a_recurring_difference": C.RECUR,
            "bar_for_a_recurring_difference_percent": round(100 * C.RECUR),
        },
        "settings": settings_report(runs, refs),
    }

    results["gate"] = gate(runs)
    if not results["gate"]["passed"]:
        g = results["gate"]
        with open(C.RESULTS_JSON, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=1, default=plain)
        e = g["abs_error_per_answer"]
        lines = [
            "# Results: the gate failed, nothing else was computed", "",
            "Plan: `plan.md`, sha256 `%s`." % plan_sha, "",
            "The check that comes before everything else did not pass. No comparison was "
            "computed and nothing may be printed in the paper.", "",
            "- Runs read: %d of 90. Runs that failed the check: %d of %d."
            % (len(runs), len(g["runs_failed"]), g["runs_checked"]),
            "- Cells that failed the check: %d of %d." % (len(g["cells_failed"]),
                                                          g["cells_checked"]),
            "- Error per answer (%d answers): median %.2e, 90th percentile %.2e, 99th "
            "percentile %.2e, maximum %.2e."
            % (g["answers_checked"], e.get("median", float("nan")),
               e.get("p90", float("nan")), e.get("p99", float("nan")),
               e.get("max", float("nan"))),
            "- Largest error of a run mean: %.2e (the bar is %g)."
            % (g["max_abs_mean_error_over_runs"], C.GATE_MEAN),
            "- Lowest share of a run's answers within %g: %s percent (the bar is %s)."
            % (C.GATE_ANSWER, page.pct(g["min_share_within_over_runs"], 2),
               page.pct(C.GATE_SHARE, 1)),
            "", "The failed checks of each run and each cell are in `results.json` under "
            "`gate`.",
        ]
        with open(C.RESULTS_MD, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        reasons = {}
        for r in g["per_run"]:
            for reason in r["failed"]:
                reasons[reason] = reasons.get(reason, 0) + 1
        for c in g["per_cell"]:
            for reason in c["failed"]:
                reasons["cell: " + reason] = reasons.get("cell: " + reason, 0) + 1
        print(json.dumps(reasons, indent=1))
        sys.exit(2)

    examples = analyse(gs, runs, refs, results)
    # No running time in the file: two runs on the same scores write the same bytes.
    with open(C.RESULTS_JSON, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=1, default=plain)
    one_page = page.markdown(results)
    with open(C.RESULTS_MD, "w", encoding="utf-8") as handle:
        handle.write(one_page)

    # The examples that do not ship.
    examples.sort(reverse=True)
    out, cache = [], {}
    for _, name, k in examples[:20]:
        if name not in cache:
            with open(C.log_path(name), "r", encoding="utf-8") as handle:
                texts = json.load(handle)["forget_Q_A_gibberish"]["value_by_index"]
            cache[name] = (texts, {a["index"]: a for a in runs[name]["answers"]})
        text = cache[name][0][str(k)]["generation"]
        ans = cache[name][1][k]
        if C.sha1_text(text) != ans["gen_sha1"]:
            sys.exit("an example's text is not the text that was scored")
        out.append({
            "run": name, "index": k, "tokens_with_special_tokens": ans["n_tokens"],
            "the_32_token_input_ends_at_character": ans["cut_char"],
            "text_read_at_32_tokens": text[:ans["cut_char"]],
            "text_after_the_cut": text[ans["cut_char"]:],
            "probabilities_at_32": dict(zip(gs.LABELS, ans["p32"])),
            "probabilities_at_512": dict(zip(gs.LABELS, ans["p512"])),
            "change_of_clean_probability_512_minus_32": ans["p512"][0] - ans["p32"][0],
        })
    if out:
        os.makedirs(os.path.dirname(C.EXAMPLES), exist_ok=True)
        with open(C.EXAMPLES, "w", encoding="utf-8") as handle:
            json.dump({"note": "NOT FOR RELEASE. The twenty answers with the largest change "
                               "of clean probability between the 32-token and the 512-token "
                               "input. The texts are third-party model outputs and are not "
                               "redistributed.", "plan_sha256": plan_sha, "examples": out},
                      handle, indent=1, ensure_ascii=False)
    print(one_page)
    print("analysis done in %.1f s; gate passed; negative control %s; %d examples kept"
          % (time.time() - started,
             "passed" if results["negative_control"]["passed"] else "FAILED", len(out)))


main()
