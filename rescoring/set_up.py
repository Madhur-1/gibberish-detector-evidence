#!/usr/bin/env python3
"""Lay out a work folder for the re-scoring scripts, or check a run made in it.

    python3 -I set_up.py WORK                copy the shipped files into the new folder WORK
    (... check_results.py || test "$?" -eq 1) | python3 -I set_up.py WORK --count
                                             read what the experiment's second count
                                             printed, and say whether that is a pass
    python3 -I set_up.py WORK --check-fetch  after every fetch: are the fetched files the
                                             recorded ones, and do the scores stored in
                                             the logs come back?
    python3 -I set_up.py WORK --compare      after a complete run: is it the shipped one?

WORK must be a new or an empty folder outside this collection. A run puts
other people's logs, and twenty of their answers, into it: none of that may
ship. The last three commands end with exit code 1 when anything is missing
or is not as it must be, and they say what they looked at and what they did
not. This file starts no program and fetches nothing: the count is piped in.

The scripts in scripts/ are the ones that ran. They expect the study's
folder layout, so the first command builds that layout twice inside WORK:

    WORK/count/    for counting again from the shipped files alone
        paper/scripts/experiment/     the scripts
        paper/notes/experiment/       results.json
        data/experiment_rescoring/    manifest.json, and scores/<run>.json written
                                      from the short form scores/<run>.csv
    WORK/run/      for a fresh run: fetch, score, analyse
        paper/scripts/experiment/     the scripts
        paper/notes/experiment/       plan.md, plan.sha256
        data/experiment_rescoring/    the list of repositories
        data/reference_scores.json    the classifier's reference outputs
        release/evidence/scoring/     the reference scoring code, from ../scoring/

A fresh run starts with no manifest, no scores and no results: the fetch
records each file once, and nothing shipped can pass for a result of the run.
The fetch script reuses a file that is there when its own record names it,
without a look at its SHA-256. So --check-fetch must follow every fetch: it
compares every file with the shipped manifest, and when that check fails it
takes out of the fetch's record the surplus entries and the entries for
missing or changed files, so that the next fetch gets those files
again. A record that cannot be read, as after a fetch that was stopped while
it wrote the record, is moved aside, and the next fetch gets every file again.
The score that a run's log records for each answer is not shipped. In
WORK/count/ its place holds no number (NaN), so the second count leaves open
the two lines that need it; --count passes exactly that outcome, and
--check-fetch reads the stored scores from the fetched logs. Standard library
only. No model is run.
"""
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = "paper/scripts/experiment"
NOTES = "paper/notes/experiment"
DATA = "data/experiment_rescoring"
# The file of examples that the analysis writes last. It holds other people's answers.
EXAMPLES = "paper/not_for_release/experiment_cut_examples.json"
LISTING = "listing_2026-12-27.json"
# The columns of scores/<run>.csv. The four labels are in the order of the model's
# configuration: clean, mild gibberish, noise, word salad.
COLUMNS = ("index", "n_tokens", "blank",
           "clean_32", "mild_gibberish_32", "noise_32", "word_salad_32",
           "clean_512", "mild_gibberish_512", "noise_512", "word_salad_512")
SHORT_COPY = ("A copy written by set_up.py from the short form that ships: the token count "
              "and the four probabilities on both inputs. It has no stored score, no "
              "per-sentence values and no settings: score_runs.py writes the full record.")
# A name taken from the manifest becomes a file or a folder name in WORK.
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# The record of a run (the part "versions" of results.json): what must be the shipped
# value, and what a reader's machine may change.
RUN_MUST_BE = ("model", "revision", "plan_sha256", "reference_probe_max_abs_diff",
               "device", "dtype", "runs", "answers", "sentences")
EXACT = 1e-15
# The seed line of a settings file that is stored with a run's evaluation, and the seed
# that the README says every one of them gives.
SEED_LINE = re.compile(r"^seed:[ \t]*(\S+)[ \t]*$", re.M)
SEED = "0"


def single(text):
    """The single-precision number that a decimal text stands for, as Python holds it."""
    return struct.unpack("<f", struct.pack("<f", float(text)))[0]


def safe_name(name):
    # The whole name must fit: with match() alone, a line end after the name would pass.
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name):
        raise SystemExit("the manifest holds a name that is not one plain file name: %r"
                         % (name,))
    return name


def read_scores(path):
    """The answers of one run, from its short form."""
    answers = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("unexpected columns in " + os.path.basename(path))
        for row in reader:
            answers.append({
                "index": int(row["index"]),
                "blank": row["blank"] == "1",
                "n_tokens": int(row["n_tokens"]),
                "p32": [single(row[name]) for name in COLUMNS[3:7]],
                "p512": [single(row[name]) for name in COLUMNS[7:11]],
            })
    return answers


def read_runs(here=HERE):
    """One record per run and per reference run, in the manifest's order, with the
    SHA-256 of each of its files. Every name is checked before it is used, and the two
    entries of a run must describe it the same way."""
    with open(os.path.join(here, "manifest.json"), "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    runs = {}
    for entry in manifest["entries"]:
        name, file_name = safe_name(entry["name"]), safe_name(entry["file"])
        described = {key: entry[key] for key in ("kind", "repo", "commit", "model", "split",
                                                 "method")}
        run = runs.setdefault(name, dict(described, name=name, files={}))
        if any(run[key] != value for key, value in described.items()):
            raise SystemExit("the manifest describes %s in two ways" % name)
        if file_name in run["files"]:
            raise SystemExit("the manifest names %s/%s twice" % (name, file_name))
        run["files"][file_name] = entry["sha256"]
    return runs


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def inside(path, folder):
    """Is the path that folder or anything in it? Links are followed, and names that
    are the same folder under another spelling count too."""
    path = os.path.realpath(path)
    while True:
        if os.path.exists(path) and os.path.samefile(path, folder):
            return True
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent


def resolved(work):
    """The full path of WORK, found the same way by every command: made absolute by its
    text first, then with links followed."""
    return os.path.realpath(os.path.abspath(work))


def new_work_folder(here, work):
    """WORK for a new layout: not a link, not the folder one is in, outside the
    collection, and new or empty. Returns its full path."""
    collection = os.path.realpath(os.path.join(here, os.pardir))
    # Without a separator at its end, so that a link is seen as a link.
    given = os.path.abspath(work)
    if os.path.islink(given):
        raise SystemExit("%s is a symbolic link: name a folder of its own" % work)
    real = resolved(work)
    if os.path.exists(real) and os.path.samefile(real, os.getcwd()):
        raise SystemExit("name a new folder, not the folder you are in")
    if inside(real, collection):
        raise SystemExit("%s lies inside the collection: the run's files must not ship, "
                         "so name a folder outside it" % work)
    if os.path.exists(real) and (not os.path.isdir(real) or os.listdir(real)):
        raise SystemExit("%s is not an empty folder: name a new or an empty one" % work)
    return real


def lay_out(here, work):
    """Copy the shipped files into the two layouts that the scripts expect. Returns the
    number of files written. Everything is read and checked before the first file is
    written, so that a collection with a part missing leaves no half-filled WORK."""
    work = new_work_folder(here, work)
    scoring = os.path.join(here, os.pardir, "scoring", "gibberish_scoring.py")
    if not os.path.isfile(scoring):
        raise SystemExit("the reference scoring code is missing: this folder must stay "
                         "next to the folder scoring/ of the collection")
    try:
        runs = read_runs(here)
        scripts = sorted(name for name in os.listdir(os.path.join(here, "scripts"))
                         if name.endswith(".py"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit("the manifest or the folder scripts/ cannot be read (%s): nothing "
                         "was written" % type(error).__name__)
    copies = [(os.path.join(here, "scripts", name), os.path.join(root, SCRIPTS, name))
              for root in ("count", "run") for name in scripts]
    copies += [(os.path.join(here, "results.json"), os.path.join("count", NOTES, "results.json")),
               (os.path.join(here, "manifest.json"), os.path.join("count", DATA, "manifest.json")),
               (os.path.join(here, "plan.md"), os.path.join("run", NOTES, "plan.md")),
               (os.path.join(here, "plan.sha256"), os.path.join("run", NOTES, "plan.sha256")),
               (os.path.join(here, LISTING), os.path.join("run", DATA, LISTING)),
               (os.path.join(here, "reference_scores.json"),
                os.path.join("run", "data", "reference_scores.json")),
               (scoring, os.path.join("run", "release", "evidence", "scoring",
                                      "gibberish_scoring.py"))]
    for source, _ in copies:
        if not os.path.isfile(source):
            raise SystemExit("%s is missing from this folder: nothing was written"
                             % os.path.basename(source))
    records = []
    for run in runs.values():
        try:
            answers = read_scores(os.path.join(here, "scores", run["name"] + ".csv"))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            raise SystemExit("the scores of %s cannot be read (%s): nothing was written"
                             % (run["name"], type(error).__name__))
        for answer in answers:
            # Not shipped. A reference run has none; a run's is in its log.
            answer["stored_score"] = None if run["kind"] == "reference" else float("nan")
        record = {key: run[key] for key in ("name", "kind", "model", "split", "method",
                                            "repo", "commit")}
        record.update({"n": len(answers), "note": SHORT_COPY, "answers": answers})
        records.append(record)
    for source, target in copies:
        target = os.path.join(work, target)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(source, target)
    scores = os.path.join(work, "count", DATA, "scores")
    os.makedirs(scores, exist_ok=True)
    for record in records:
        with open(os.path.join(scores, record["name"] + ".json"), "w", encoding="utf-8") as handle:
            json.dump(record, handle)
    return len(copies) + len(records)


def stored_scores(path):
    """The score that a fetched log records for each answer, by index. None when the
    log cannot be read that way. The log is other people's data: it is only parsed."""
    try:
        entries = load_json(path)["forget_Q_A_gibberish"]["value_by_index"]
        scores = {int(key): float(entry["score"]) for key, entry in entries.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None
    return scores if all(math.isfinite(score) for score in scores.values()) else None


def check_fetch(here, work):
    """The fetched files in WORK/run against the SHA-256 that the shipped manifest
    records, the fetch's own record, and the scores stored in the fetched logs against
    the shipped probabilities. Returns the lines to print and whether all is right."""
    runs = read_runs(here)
    data = os.path.join(work, "run", DATA)
    expected = {(run["name"], name): digest
                for run in runs.values() for name, digest in run["files"].items()}
    right, other, missing = set(), [], []
    for (run, name), digest in sorted(expected.items()):
        path = os.path.join(data, "downloads", run, name)
        if not os.path.isfile(path):
            missing.append("%s/%s" % (run, name))
        elif sha256_file(path) == digest:
            right.add((run, name))
        else:
            other.append("%s/%s" % (run, name))
    lines = ["fetched files: %d of %d are there with the recorded SHA-256, %d have another, "
             "%d are not there" % (len(right), len(expected), len(other), len(missing))]
    lines += ["  another SHA-256, fetch it again: " + name for name in other[:20]]
    ok = len(right) == len(expected)

    try:
        entries = load_json(os.path.join(data, "manifest.json"))["entries"]
        seen = [(entry["name"], entry["file"]) for entry in entries]
        as_recorded = sum(1 for entry in entries
                          if expected.get((entry["name"], entry["file"])) == entry["sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        lines.append("the fetch's own record (manifest.json of the run): not there or not "
                     "readable")
        ok = False
    else:
        once = len(seen) == len(set(seen)) == len(expected) == as_recorded
        lines.append("the fetch's own record: %d entries for %d files, %d with the recorded "
                     "SHA-256: %s" % (len(seen), len(set(seen)), as_recorded,
                                      "each file once" if once else "NOT each file once"))
        ok = ok and once

    settings = sorted(key for key in right if key[1] == "config.yaml")
    seeded = 0
    for run, name in settings:
        with open(os.path.join(data, "downloads", run, name), "r", encoding="utf-8",
                  errors="replace") as handle:
            seeded += 1 if SEED_LINE.findall(handle.read()) == [SEED] else 0
    lines.append("seed in the stored evaluation settings: %s in %d of the %d settings files "
                 "that are there with the recorded SHA-256" % (SEED, seeded, len(settings)))
    ok = ok and seeded == len(settings)

    logs = [run for run in runs.values() if run["kind"] == "run"]
    if not all((run["name"], "TOFU_EVAL.json") in right for run in logs):
        lines.append("stored scores: not compared, because not every log is there with the "
                     "recorded SHA-256")
        return lines, False
    gate = load_json(os.path.join(here, "results.json"))["gate"]
    recorded = gate["abs_error_per_answer"]["max"]
    bound = gate["largest_error_of_an_answer_rounded_up_to_a_power_of_ten"]
    read, unmatched, worst = 0, 0, 0.0
    for run in logs:
        stored = stored_scores(os.path.join(data, "downloads", run["name"], "TOFU_EVAL.json"))
        shipped = {answer["index"]: answer["p32"][0] for answer in read_scores(
            os.path.join(here, "scores", run["name"] + ".csv"))}
        if stored is None or set(stored) != set(shipped):
            unmatched += 1
            continue
        read += len(stored)
        worst = max([worst] + [abs(shipped[index] - score) for index, score in stored.items()])
    same = (unmatched == 0 and is_number(recorded) and abs(worst - recorded) <= EXACT
            and power_of_ten(bound) and worst <= bound < 10 * worst)
    lines.append("stored 32-token classifier scores in the fetched logs: %d read from %d "
                 "logs, %d logs do not match in their answers; the largest gap to the "
                 "shipped probabilities is %.17g, and results.json records %r, with a "
                 "bound of %r that must be the next power of ten above it: %s"
                 % (read, len(logs) - unmatched, unmatched, worst, recorded, bound,
                    "the same" if same else "NOT the same"))
    return lines, ok and same


def mend_record(here, work):
    """After a check of the fetch that failed: keep in the fetch's own record only the
    files that are there with the recorded SHA-256, each once. The fetch script gets a
    file again when its record is gone, and writes it over what is there. So a file is
    used again only after its SHA-256 was checked. Returns how many records went.

    A record that cannot be read, as after a fetch that was stopped while it wrote the
    record, stops the fetch script at its start. Such a record is moved aside, to
    manifest.json.unreadable, so that the next fetch starts a new record and gets every
    file again. Then None is returned, or -1 when the record could not be moved."""
    runs = read_runs(here)
    data = os.path.join(work, "run", DATA)
    expected = {(run["name"], name): digest
                for run in runs.values() for name, digest in run["files"].items()}
    path = os.path.join(data, "manifest.json")
    if not os.path.lexists(path):
        return 0
    try:
        entries = load_json(path)["entries"]
        if not isinstance(entries, list):
            raise TypeError("the entries are not a list")
    except (OSError, ValueError, KeyError, TypeError):
        try:
            os.replace(path, path + ".unreadable")
        except OSError:
            return -1
        return None
    kept, seen = [], set()
    for entry in entries:
        try:
            key = (entry["name"], entry["file"])
            there = os.path.join(data, "downloads", safe_name(key[0]), safe_name(key[1]))
            right = (key not in seen and expected.get(key) == entry["sha256"]
                     and os.path.isfile(there) and sha256_file(there) == expected[key])
        except (KeyError, TypeError, SystemExit):
            right = False
        if right:
            seen.add(key)
            kept.append(entry)
    if len(kept) != len(entries):
        waiting = path + ".mended"
        with open(waiting, "w", encoding="utf-8") as handle:
            json.dump({"entries": kept}, handle, indent=1)
        os.replace(waiting, path)
    return len(entries) - len(kept)


def is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def power_of_ten(value):
    """Is the number a power of ten, such as 1e-05 or 100?"""
    if not is_number(value) or value <= 0:
        return False
    return math.isclose(value, 10.0 ** round(math.log10(value)), rel_tol=1e-12, abs_tol=0.0)


def same_value(first, second):
    """The same value of the same kind: true is not 1, and 99 is not 99.0. Two values
    that are both not a number (NaN) count as the same."""
    if type(first) is not type(second):
        return False
    return first == second or (isinstance(first, float) and first != first
                               and second != second)


def compare_scores(here, work):
    """The score files that the scoring step wrote in WORK/run against the shipped
    short form and against the fetched logs."""
    runs = read_runs(here)
    data = os.path.join(work, "run", DATA)
    fresh = copies = absent = unreadable = 0
    answers = values = labels = stored_other = 0
    gap = 0.0
    for run in runs.values():
        path = os.path.join(data, "scores", run["name"] + ".json")
        if not os.path.isfile(path):
            absent += 1
            continue
        try:
            record = load_json(path)
            listed = record["answers"]
            mine = {answer["index"]: answer for answer in listed}
        except (OSError, ValueError, KeyError, TypeError):
            unreadable += 1
            continue
        if record.get("note") == SHORT_COPY:
            copies += 1
            continue
        fresh += 1
        shipped = {answer["index"]: answer for answer in read_scores(
            os.path.join(here, "scores", run["name"] + ".csv"))}
        stored = None
        if run["kind"] == "run":
            stored = stored_scores(os.path.join(data, "downloads", run["name"],
                                                "TOFU_EVAL.json")) or {}
        if (len(mine) != len(listed) or set(mine) != set(shipped)
                or any(type(index) is not int for index in mine)):
            values += 1  # an index twice, or not the shipped answers
            continue
        for index, theirs in shipped.items():
            ours = mine[index]
            answers += 1
            try:
                # The same value of the same kind: a word is no blank mark, true no count.
                if (not same_value(ours["n_tokens"], theirs["n_tokens"])
                        or ours["blank"] is not theirs["blank"]):
                    values += 1
                for field in ("p32", "p512"):
                    if len(ours[field]) != 4 or not all(is_number(p) for p in ours[field]):
                        values += 1  # NaN and the like would hide in the largest gap
                        continue
                    gap = max(gap, max(abs(x - y) for x, y in zip(ours[field], theirs[field])))
                    if ours[field].index(max(ours[field])) != theirs[field].index(
                            max(theirs[field])):
                        labels += 1
                if stored is not None and ours["stored_score"] != stored.get(index):
                    stored_other += 1
            except (KeyError, TypeError, ValueError):
                values += 1
    lines = ["score files of the run: %d of %d written by the scoring step, %d are the shipped "
             "copy and not a fresh run, %d are not there, %d cannot be read"
             % (fresh, len(runs), copies, absent, unreadable)]
    if fresh:
        lines.append("  %d answers compared with the shipped scores: the largest gap of a "
                     "probability is %.3g; the most likely label is another in %d cases; the "
                     "token count, the blank mark or the list of answers (one for each index) "
                     "is another, or a probability is not a number, in %d; the stored score "
                     "is not the log's in %d" % (answers, gap, labels, values, stored_other))
    else:
        lines.append("  probabilities, labels, token counts and blank marks: not compared")
    ok = (fresh == len(runs) and gap == 0.0 and labels == 0 and values == 0
          and stored_other == 0)
    return lines, ok


def unequal_leaves(shipped, mine, found):
    """Walk two parsed JSON values and collect what is not the same: the number of
    whole numbers, words and missing parts, the number of decimal numbers, and the
    largest gap between two decimal numbers. A value of another kind is not the same."""
    if isinstance(shipped, dict) and isinstance(mine, dict):
        for key in set(shipped) | set(mine):
            if key not in shipped or key not in mine:
                found["other"] += 1
            else:
                unequal_leaves(shipped[key], mine[key], found)
    elif isinstance(shipped, list) and isinstance(mine, list) and len(shipped) == len(mine):
        for left, right in zip(shipped, mine):
            unequal_leaves(left, right, found)
    elif not same_value(shipped, mine):
        if isinstance(shipped, float) and isinstance(mine, float):
            found["decimal"] += 1
            if math.isfinite(shipped) and math.isfinite(mine):
                found["gap"] = max(found["gap"], abs(shipped - mine))
        else:
            found["other"] += 1


def compare_results(here, work):
    """The results of the run against the shipped results: the record of the run where
    it matters, and every value outside that record."""
    path = os.path.join(work, "run", NOTES, "results.json")
    if not os.path.isfile(path):
        return ["results.json of the run: not there, so the analysis has not run; nothing "
                "of the results was compared"], False
    shipped = load_json(os.path.join(here, "results.json"))
    try:
        mine = load_json(path)
        versions, theirs = mine["versions"], shipped["versions"]
        if not isinstance(versions, dict) or not isinstance(theirs, dict):
            raise TypeError("the record of the run is not a mapping")
    except (OSError, ValueError, KeyError, TypeError):
        return ["results.json of the run: cannot be read; nothing of the results was "
                "compared"], False
    lines, ok = [], True
    wrong = [key for key in RUN_MUST_BE
             if not same_value(versions.get(key), theirs.get(key))]
    for key in wrong:
        lines.append("the record of the run: %s is %r, and the shipped one is %r"
                     % (key, versions.get(key), theirs.get(key)))
    if not wrong:
        lines.append("the record of the run: the classifier and its revision, the plan, the "
                     "error on the reference probes, the device, the precision and the "
                     "numbers of runs, answers and sentences are the shipped ones")
    told = sorted(key for key in set(versions) | set(theirs)
                  if key not in RUN_MUST_BE
                  and not same_value(versions.get(key), theirs.get(key)))
    if told:
        lines.append("  not the shipped ones, told and not counted against the run: "
                     + ", ".join(told))
    found, parts = {"other": 0, "decimal": 0, "gap": 0.0}, []
    for key in sorted(set(shipped) | set(mine)):
        if key == "versions":
            continue
        before = found["other"] + found["decimal"]
        if key in shipped and key in mine:
            unequal_leaves(shipped[key], mine[key], found)
        else:
            found["other"] += 1
        if found["other"] + found["decimal"] != before:
            parts.append(key)
    if parts:
        lines.append("results.json: NOT the shipped values in %d places: %d whole numbers, "
                     "words or missing parts, and %d decimal numbers (largest gap %.3g); in "
                     "the parts %s" % (found["other"] + found["decimal"], found["other"],
                                       found["decimal"], found["gap"], ", ".join(parts)))
    else:
        lines.append("results.json: every value outside the record of the run is the "
                     "shipped one")
    ok = ok and not wrong and not parts

    # The other two files that the analysis writes: the short account, and last of all
    # the file of examples, which shows that the analysis ran to its end.
    try:
        with open(os.path.join(work, "run", NOTES, "results.md"), "r", encoding="utf-8") as handle:
            page = handle.read()
    except (OSError, UnicodeDecodeError):
        lines.append("results.md of the run: not there or not readable")
        ok = False
    else:
        with open(os.path.join(here, "results.md"), "r", encoding="utf-8") as handle:
            same = page == handle.read()
        lines.append("results.md of the run: %s" % ("the shipped text" if same else
                                                    "NOT the shipped text"))
        ok = ok and same
    if not os.path.isfile(os.path.join(work, "run", EXAMPLES)):
        lines.append("the file of examples, which the analysis writes last: not there, so "
                     "the analysis did not run to its end")
        ok = False
    return lines, ok


def compare(here, work):
    """Everything: the fetch, the scores, the results. True only for a complete run in
    which every compared value is the shipped one. Complete means: every fetched file,
    the fetch's own record, a fresh score file for every run and reference run,
    results.json, results.md and the file of examples are there."""
    lines, ok = [], True
    for step in (check_fetch, compare_scores, compare_results):
        more, right = step(here, work)
        lines += more
        ok = ok and right
    lines.append("the run is complete (every fetched file, the fetch's own record, every "
                 "score file, results.json, results.md and the file of examples are there) "
                 "and every compared value is the shipped one" if ok else
                 "NOT a complete run with the shipped values: see the lines above")
    return lines, ok


def count_verdict(text):
    """What the experiment's second count (check_results.py) printed, read as a verdict.
    That script is one of the scripts that ran and is not changed: it ends with exit code
    1 on any difference. From the shipped files alone it must find two, and exactly
    these two: the lines that need the scores stored in the runs' logs, which are not
    shipped. Here that outcome is a pass. Returns the lines to print and the verdict."""
    printed = [line.strip() for line in text.splitlines() if line.strip()]
    if len(printed) == 1 and printed[0].startswith("the second count agrees with results.json"):
        return ["the count agrees with results.json in full, the two lines on the stored "
                "scores included"], True
    open_lines = ["gate, largest error of an answer: counted 0.0, results.json has ",
                  "gate, the bound: counted False, results.json has True"]
    if (len(printed) == 3 and printed[0] == "2 differences"
            and printed[1].startswith(open_lines[0]) and printed[2] == open_lines[1]):
        return ["the count from the shipped files agrees with results.json in every number "
                "that it can reach",
                "left open, as expected: the two lines on the scores stored in the runs' "
                "logs (the largest error of an answer, and its bound). Those scores are not "
                "shipped; --check-fetch checks both lines after the fetch"], True
    return (["NOT as expected: the count must agree in full, or leave open the two lines on "
             "the stored scores and nothing else. It printed:"]
            + (["  " + line for line in printed[:62]] if printed else ["  nothing"])), False


def main(argv):
    flags = [a for a in argv if a.startswith("-")]
    folders = [a for a in argv if not a.startswith("-")]
    if len(folders) != 1 or len(flags) > 1 or (flags and flags[0] not in (
            "--count", "--check-fetch", "--compare")):
        print(__doc__)
        return 2
    if not flags:
        written = lay_out(HERE, folders[0])
        work = resolved(folders[0])
        print("wrote %d files into %s" % (written, work))
        # Quoted for a shell, so that the line can be pasted when a path holds a space. The
        # count ends with exit code 1 by design, because two lines are left open. The
        # brackets turn that 1 into 0, so that the line ends with the verdict's own exit
        # code also in a shell that fails a pipe when one part of it fails.
        print("count again:  (python3 -I -B %s || test \"$?\" -eq 1) | python3 -I %s %s --count"
              % (shlex.quote(os.path.join(work, "count", SCRIPTS, "check_results.py")),
                 shlex.quote(os.path.join(HERE, "set_up.py")), shlex.quote(work)))
        return 0
    work = resolved(folders[0])
    if not os.path.isdir(os.path.join(work, "run")):
        print("%s holds no folder run/: lay it out first, without a flag" % folders[0])
        return 1
    if flags[0] == "--count":
        lines, ok = count_verdict(sys.stdin.read())
    elif flags[0] == "--compare":
        lines, ok = compare(HERE, work)
    else:
        lines, ok = check_fetch(HERE, work)
        if not ok:
            gone = mend_record(HERE, work)
            if gone is None:
                lines.append("NOT a fetch to go on with. The fetch's own record could not be "
                             "read, and the fetch script stops on such a record. It was moved "
                             "aside, to manifest.json.unreadable: run the fetch again, which "
                             "now gets every file again, then this check again")
            elif gone < 0:
                lines.append("NOT a fetch to go on with. The fetch's own record could not be "
                             "read, and the fetch script stops on such a record. It could not "
                             "be moved aside either: remove manifest.json of the run by hand, "
                             "then run the fetch and this check again")
            else:
                lines.append("NOT a fetch to go on with. " + (
                    "%d entries were taken out of the fetch's own record, the surplus ones "
                    "and those for missing or changed files: run the fetch again, then this "
                    "check again" % gone if gone else
                    "See the lines above. If files are missing, run the fetch, then this "
                    "check again"))
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
