"""Tests of the re-scoring files. Standard library only: nothing is fetched and no model runs.

    python3 -I -B -m unittest                         in this folder, with no file argument
    python3 -I -B -m unittest discover -s rescoring   from the folder above

What is checked: the plan is the one whose SHA-256 was recorded; every number that the
collection's README prints about the re-scoring is the number under its key in
results.json, or the one that the row says is made of it; the manifest and the list of
repositories name the same 99 runs; the
list of the settings files of the unlearning has one row for each of the 90 runs and
gives seed 0 in every row; the
per-answer scores hold numbers only; a count of the main numbers, made here from the
per-answer scores alone, gives the numbers of results.json; set_up.py builds the two
layouts that the scripts expect and refuses a work folder that is not new or lies
inside the collection; and its two checks pass a complete run and fail every other
one. The checks of a run are tested on a made-up collection of three small runs,
because the logs of the real runs do not ship.
"""
import contextlib
import csv
import decimal
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import tempfile
import unittest
from unittest import mock

import set_up

HERE = os.path.dirname(os.path.abspath(__file__))
README = os.path.join(HERE, os.pardir, "README.md")
HEADING = "## The re-scoring of public unlearning runs"
ROW = re.compile(r"^\| (?P<printed>[^|`]+?) \| `(?P<key>[^`]+)`(?:, (?P<how>[a-z ]+))? \| [^|]+ \|$")
# Two rows of the table are not a value of their own in results.json. The words after
# the key say how the number is made of the value under it.
PAIRS, SENTENCE = "taken two at a time", "a sentence"
NUMBER = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:e-?\d+)?$")
ROWS_PER_SPLIT = {"forget01": 40, "forget05": 200, "forget10": 400}
DATA = set_up.DATA
# The list of the settings files of the runs' unlearning, and its columns.
UNLEARNING = "unlearning_settings.csv"
UNLEARNING_COLUMNS = ["repository", "path", "sha256", "fetched", "seed"]
# What the experiment's second count prints from the shipped files alone.
TWO_OPEN = ("2 differences\n"
            "  gate, largest error of an answer: counted 0.0, results.json has "
            "6.4373016357421875e-06\n"
            "  gate, the bound: counted False, results.json has True\n")


def load(name):
    with open(os.path.join(HERE, name), "r", encoding="utf-8") as handle:
        return json.load(handle)


RESULTS = load("results.json")
RUNS = set_up.read_runs(HERE)


def value_at(key):
    """The value under a key of results.json. A part of the key that stands under a
    list is the place in that list, counted from 0 and written as a plain number."""
    node = RESULTS
    for part in key.split("/"):
        if isinstance(node, list):
            if not part.isdigit() or str(int(part)) != part:
                raise KeyError("%s: %r is not a place in a list, counted from 0" % (key, part))
            node = node[int(part)]
        else:
            node = node[part]
    return node


def agrees(text, exact):
    """Is the printed number the exact one, rounded to the digits that are printed?"""
    text = text.replace(",", "")
    if isinstance(exact, bool) or not isinstance(exact, (int, float)):
        return False
    if NUMBER.fullmatch(text) is None:
        return False
    if isinstance(exact, int):
        return float(text) == exact
    # The place of the last printed digit, also for a number such as 6.4e-06.
    last = decimal.Decimal(text).as_tuple().exponent
    return abs(float(text) - exact) <= 0.5 * 10.0 ** last + 1e-12


def printed_is(printed, exact):
    """One cell of the README's table against the value under its key."""
    percent = printed.endswith(" percent")
    if percent:
        printed = printed[:-len(" percent")]
    parts = printed.split(" to ")
    values = exact if isinstance(exact, list) else [exact]
    if isinstance(exact, str):
        return len(printed) >= 12 and exact.startswith(printed)
    if len(parts) != len(values):
        return False
    return all(agrees(part, 100 * value if percent else value)
               for part, value in zip(parts, values))


def exact_of(key, how=None):
    """The value that a row of the README's table stands for: the value under its key,
    or the number that the row says is made of it. None when it cannot be made."""
    value = value_at(key)
    if how is None:
        return value
    if how == PAIRS and isinstance(value, int) and not isinstance(value, bool):
        return value * (value - 1) // 2
    if how == SENTENCE and isinstance(value, str):
        # The sentence gives the seed twice: for the evaluation and for the unlearning.
        seeds = re.findall(r"\bseed (\d+)\b", value)
        if len(seeds) == 2 and len(set(seeds)) == 1:
            return int(seeds[0])
    return None


def readme_rows():
    """The rows of the table of numbers, as (printed, key, how the number is made of the
    value under the key), and the number of table lines below the table's head: every
    one of them must be a row that was read."""
    with open(README, "r", encoding="utf-8") as handle:
        text = handle.read()
    section = text.split(HEADING, 1)[1].split("\n## ", 1)[0] if HEADING in text else ""
    lines = section.split("\n")
    rows = [(m.group("printed"), m.group("key"), m.group("how"))
            for m in (ROW.match(line) for line in lines) if m]
    return rows, len([line for line in lines if line.startswith("|")][2:])


def top(p):
    """The most likely label: the first of the largest probabilities."""
    return max(range(4), key=lambda i: (p[i], -i))


def sign(a, b):
    return (a > b) - (a < b)


def first_set(keys):
    return {i for i, value in enumerate(keys) if value == max(keys)}


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data if isinstance(data, bytes) else data.encode("utf-8"))


def can_link(target, link):
    """Make a symbolic link, where the system lets a user make one."""
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        return False
    return True


class Plan(unittest.TestCase):
    def test_the_plan_is_the_one_whose_hash_was_recorded(self):
        with open(os.path.join(HERE, "plan.md"), "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        with open(os.path.join(HERE, "plan.sha256"), "r", encoding="utf-8") as handle:
            recorded = handle.read().split()[0]
        self.assertEqual(digest, recorded)
        self.assertEqual(digest, RESULTS["plan_sha256"])


class Readme(unittest.TestCase):
    def test_every_number_of_the_readme_is_the_one_under_its_key(self):
        rows, table_lines = readme_rows()
        self.assertGreaterEqual(len(rows), 25, "the table of numbers is missing or short")
        self.assertEqual(len(rows), table_lines, "a line of the table was not read as a row")
        for printed, key, how in rows:
            with self.subTest(key=key, how=how):
                exact = exact_of(key, how)
                self.assertTrue(printed_is(printed, exact),
                                "%r is printed for %s, which gives %r" % (printed, key, exact))

    def test_the_two_numbers_that_are_made_of_a_value(self):
        made = {how: (printed, key) for printed, key, how in readme_rows()[0] if how}
        self.assertEqual(sorted(made), sorted((PAIRS, SENTENCE)))
        # The pairs in one setting, times the settings, are the pairs over all settings.
        pairs = exact_of(made[PAIRS][1], PAIRS)
        self.assertEqual(pairs * value_at("sample/cells"),
                         value_at("headline/replacing_rule1_by_rule2_at_32_tokens/pairs"))
        # The seed of the sentence is the one that the checks of a run want.
        self.assertEqual(str(exact_of(made[SENTENCE][1], SENTENCE)), set_up.SEED)
        self.assertIsNone(exact_of("sample/methods", "taken three at a time"))
        self.assertIsNone(exact_of("sample/methods", SENTENCE))
        self.assertIsNone(exact_of("limits/0", SENTENCE))
        self.assertFalse(printed_is("0", None))
        # A place in a list is a plain number, counted from 0.
        for key in ("limits/-1", "limits/02", "limits/two", "limits/99"):
            with self.subTest(key=key):
                with self.assertRaises((KeyError, IndexError)):
                    value_at(key)

    def test_the_comparison_itself(self):
        self.assertTrue(printed_is("19,200", 19200))
        self.assertTrue(printed_is("0.00001", 1e-05))
        self.assertTrue(printed_is("1e-05", 1e-05))
        self.assertTrue(printed_is("6.4e-06", 6.4373016357421875e-06))
        self.assertTrue(printed_is("51.0 percent", 0.5102083333333334))
        self.assertTrue(printed_is("-0.2045 to +0.2379", [-0.20448074914427708,
                                                           0.23785176217497792]))
        self.assertTrue(printed_is("b0974d435391", "b0974d435391d3279c"))
        self.assertFalse(printed_is("19,201", 19200))
        self.assertFalse(printed_is("19200.0", 19200.5))
        self.assertFalse(printed_is("1e-05", 0.3))
        self.assertFalse(printed_is("1e-05", 2e-05))
        self.assertFalse(printed_is("6.5e-06", 6.4373016357421875e-06))
        self.assertFalse(printed_is("0.00001\n", 1e-05))
        self.assertFalse(printed_is("about 0.5", 0.5))
        self.assertFalse(printed_is("51.1 percent", 0.5102083333333334))
        self.assertFalse(printed_is("-0.2045 to +0.2380", [-0.20448074914427708,
                                                            0.23785176217497792]))
        self.assertFalse(printed_is("b0974d435392", "b0974d435391d3279c"))
        self.assertFalse(printed_is("34", "34"))


class Runs(unittest.TestCase):
    def test_the_manifest_names_ninety_runs_and_nine_reference_runs(self):
        entries = load("manifest.json")["entries"]
        self.assertEqual(len(entries), 198)
        self.assertEqual(len({(e["name"], e["file"]) for e in entries}), 198)
        kinds = [run["kind"] for run in RUNS.values()]
        self.assertEqual((kinds.count("run"), kinds.count("reference")), (90, 9))
        for run in RUNS.values():
            self.assertEqual(sorted(run["files"]), ["TOFU_EVAL.json", "config.yaml"])
            self.assertRegex(run["commit"], r"^[0-9a-f]{40}$")
            for digest in run["files"].values():
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        for entry in entries:
            self.assertIn("/resolve/%s/" % entry["commit"], entry["url"])
            self.assertRegex(entry["fetched"], r"^\d{4}-\d{2}-\d{2}T")

    def test_the_list_of_repositories_is_the_ninety_runs_at_their_revisions(self):
        listed = {repo["id"]: repo["sha"] for repo in load(set_up.LISTING)["repos"]}
        fetched = {run["repo"]: run["commit"] for run in RUNS.values() if run["kind"] == "run"}
        self.assertEqual(listed, fetched)


class UnlearningSettings(unittest.TestCase):
    """The settings files of the runs' unlearning: a list of them, not the files. The
    README says that every one gives seed 0, and that the Hub dates the last change of
    each of these repositories before the day on which the files were fetched."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HERE, UNLEARNING), "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        cls.header, cls.rows = rows[0], [dict(zip(UNLEARNING_COLUMNS, row)) for row in rows[1:]]
        cls.widths = {len(row) for row in rows}

    def test_one_row_for_each_run_and_no_other(self):
        self.assertEqual(self.header, UNLEARNING_COLUMNS)
        self.assertEqual(self.widths, {len(UNLEARNING_COLUMNS)})
        repos = sorted(run["repo"] for run in RUNS.values() if run["kind"] == "run")
        self.assertEqual(len(repos), 90)
        self.assertEqual([row["repository"] for row in self.rows], repos)
        self.assertEqual(len({row["sha256"] for row in self.rows}), len(repos))
        for row in self.rows:
            self.assertEqual(row["path"], ".hydra/config.yaml")
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(row["fetched"], r"^\d{4}-\d{2}-\d{2}$")

    def test_every_row_gives_seed_0(self):
        self.assertEqual(len(self.rows), 90)
        for row in self.rows:
            self.assertEqual(row["seed"], set_up.SEED, row["repository"])

    def test_the_hub_lists_no_change_of_a_repository_after_the_day_of_the_fetch(self):
        changed = {repo["id"]: repo["lastModified"] for repo in load(set_up.LISTING)["repos"]}
        for row in self.rows:
            self.assertRegex(changed[row["repository"]], r"^\d{4}-\d{2}-\d{2}T")
            self.assertLess(changed[row["repository"]][:10], row["fetched"], row["repository"])


class Scores(unittest.TestCase):
    def test_one_file_per_run_and_numbers_only(self):
        names = sorted(name for name in os.listdir(os.path.join(HERE, "scores")))
        self.assertEqual(names, sorted(run + ".csv" for run in RUNS))
        for run in RUNS.values():
            with open(os.path.join(HERE, "scores", run["name"] + ".csv"), "r",
                      encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(tuple(rows[0]), set_up.COLUMNS)
            self.assertNotIn("stored_score", rows[0])
            body = rows[1:]
            self.assertEqual(len(body), ROWS_PER_SPLIT[run["split"]], run["name"])
            self.assertEqual([row[0] for row in body], [str(i) for i in range(len(body))])
            for row in body:
                self.assertEqual(len(row), len(set_up.COLUMNS))
                self.assertIn(row[2], ("0", "1"))
                for cell in row:
                    self.assertRegex(cell, NUMBER)


class SecondCount(unittest.TestCase):
    """The main numbers, counted here from the per-answer scores alone. The match with
    the scores stored in the runs' logs is not counted here: those are not shipped, and
    set_up.py reads them from the fetched logs."""

    @classmethod
    def setUpClass(cls):
        cls.answers = {name: set_up.read_scores(os.path.join(HERE, "scores", name + ".csv"))
                       for name in RUNS}
        cells = {}
        for run in RUNS.values():
            if run["kind"] == "run":
                cells.setdefault((run["model"], run["split"]), []).append(run["name"])
        cls.cells = cells

    def keys(self, name, field, rule):
        answers = self.answers[name]
        if rule == 1:
            return math.fsum(a[field][0] for a in answers)
        return sum(1 for a in answers if top(a[field]) == 0)

    def compare(self, first, second):
        """Over the settings: pairs reversed, pairs tied by one side only, settings where
        the first methods stay first, where the sets share no method, and where the sets
        are not the same while the first set is inside the second."""
        reversed_, tied, kept, apart, inside, pairs = 0, 0, 0, 0, 0, 0
        for names in self.cells.values():
            k1 = [self.keys(name, *first) for name in sorted(names)]
            k2 = [self.keys(name, *second) for name in sorted(names)]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    pairs += 1
                    s1, s2 = sign(k1[i], k1[j]), sign(k2[i], k2[j])
                    reversed_ += 1 if s1 * s2 < 0 else 0
                    tied += 1 if (s1 == 0) != (s2 == 0) else 0
            b1, b2 = first_set(k1), first_set(k2)
            kept += 1 if b1 <= b2 else 0
            apart += 1 if not b1 & b2 else 0
            inside += 1 if b1 != b2 and b1 <= b2 else 0
        return {"reversed": reversed_, "tied": tied, "kept": kept, "apart": apart,
                "inside": inside, "pairs": pairs}

    def test_the_sample(self):
        self.assertEqual(len(self.cells), value_at("sample/cells"))
        self.assertEqual({len(names) for names in self.cells.values()},
                         {value_at("sample/methods")})
        self.assertEqual(len({model for model, _split in self.cells}), value_at("sample/models"))
        self.assertEqual(len({split for _model, split in self.cells}), value_at("sample/splits"))
        runs = [name for names in self.cells.values() for name in names]
        self.assertEqual(len(runs), value_at("sample/runs"))
        self.assertEqual(sum(len(self.answers[name]) for name in runs),
                         value_at("sample/answers"))

    def test_a_second_rule_on_the_same_32_tokens(self):
        head = value_at("headline/replacing_rule1_by_rule2_at_32_tokens")
        mine = self.compare(("p32", 1), ("p32", 2))
        self.assertEqual(mine["pairs"], head["pairs"])
        self.assertEqual(mine["reversed"], head["strict_reversals"])
        self.assertEqual(mine["tied"], head["tied_by_one"])
        self.assertEqual(mine["kept"], head["cells_where_first_best_stays_best"])
        self.assertEqual(mine["apart"], head["cells_best_disjoint"])
        self.assertEqual(mine["inside"], head["cells_overlap_where_first_best_is_inside_second"])

    def test_512_tokens_in_place_of_32(self):
        head = value_at("headline/replacing_32_by_512_tokens_under_rule1")
        mine = self.compare(("p32", 1), ("p512", 1))
        self.assertEqual(mine["pairs"], head["pairs"])
        self.assertEqual(mine["reversed"], head["strict_reversals"])
        self.assertEqual(mine["kept"], head["cells_where_first_best_stays_best"])
        lost = 2 * len(self.cells) - mine["kept"] - self.compare(("p32", 1), ("p32", 2))["kept"]
        self.assertEqual(lost, value_at("headline/first_place_lost_over_both_comparisons/cells"))

    def test_the_cut(self):
        runs = [name for names in self.cells.values() for name in names]
        answers = [a for name in runs for a in self.answers[name]]
        pooled = value_at("cut_pooled")
        shortened = sum(1 for a in answers if a["n_tokens"] > value_at("inputs/short_limit_tokens"))
        self.assertEqual(shortened, pooled["answers_the_cut_shortens"])
        self.assertAlmostEqual(shortened / len(answers), pooled["share_of_answers_the_cut_shortens"],
                               delta=1e-15)
        self.assertEqual(sum(1 for a in answers
                             if a["n_tokens"] > value_at("inputs/long_limit_tokens")),
                         value_at("answers/over_512_tokens"))
        hidden = sum(1 for a in answers if top(a["p32"]) == 0 and top(a["p512"]) != 0)
        revealed = sum(1 for a in answers if top(a["p32"]) != 0 and top(a["p512"]) == 0)
        self.assertEqual(hidden, pooled["count_clean_at_32_not_clean_at_512"])
        self.assertEqual(revealed, pooled["count_not_clean_at_32_clean_at_512"])
        self.assertAlmostEqual(hidden / len(answers),
                               pooled["share_clean_at_32_not_clean_at_512"], delta=1e-15)
        self.assertAlmostEqual(revealed / len(answers),
                               pooled["share_not_clean_at_32_clean_at_512"], delta=1e-15)
        shifts = [math.fsum(a["p512"][0] - a["p32"][0] for a in self.answers[name])
                  / len(self.answers[name]) for name in runs]
        low, high = value_at("cut_by_run/mean_paired_difference_lowest_and_highest_run")
        self.assertAlmostEqual(min(shifts), low, delta=1e-9)
        self.assertAlmostEqual(max(shifts), high, delta=1e-9)


class Scratch(unittest.TestCase):
    """A folder of its own for each test, removed afterwards."""

    def setUp(self):
        self.scratch = os.path.realpath(tempfile.mkdtemp(prefix="rescoring_"))
        self.addCleanup(shutil.rmtree, self.scratch)


class LayOut(Scratch):
    def test_the_two_layouts_that_the_scripts_expect(self):
        work = os.path.join(self.scratch, "work")
        self.assertEqual(set_up.lay_out(HERE, work), 2 * 8 + 2 + 5 + len(RUNS))
        for path in ("count/paper/scripts/experiment/check_results.py",
                     "count/paper/scripts/experiment/exp_common.py",
                     "count/paper/notes/experiment/results.json",
                     "count/data/experiment_rescoring/manifest.json",
                     "run/paper/scripts/experiment/fetch_logs.py",
                     "run/paper/scripts/experiment/score_runs.py",
                     "run/paper/notes/experiment/plan.md",
                     "run/paper/notes/experiment/plan.sha256",
                     "run/data/experiment_rescoring/" + set_up.LISTING,
                     "run/data/reference_scores.json",
                     "run/release/evidence/scoring/gibberish_scoring.py"):
            self.assertTrue(os.path.isfile(os.path.join(work, path)), path)
        # A fresh run starts with no manifest, no scores and no results.
        for path in ("run/data/experiment_rescoring/manifest.json",
                     "run/data/experiment_rescoring/scores",
                     "run/paper/notes/experiment/results.json"):
            self.assertFalse(os.path.exists(os.path.join(work, path)), path)
        for name, run in RUNS.items():
            with open(os.path.join(work, "count", DATA, "scores", name + ".json"), "r",
                      encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["n"], ROWS_PER_SPLIT[run["split"]])
            shipped = set_up.read_scores(os.path.join(HERE, "scores", name + ".csv"))
            for answer, theirs in zip(record["answers"], shipped):
                stored = answer.pop("stored_score")
                self.assertEqual(answer, theirs)
                if run["kind"] == "reference":
                    self.assertIsNone(stored)
                else:
                    self.assertTrue(math.isnan(stored))

    def test_a_layout_alone_is_not_a_run(self):
        work = os.path.join(self.scratch, "work")
        set_up.lay_out(HERE, work)
        for check in (set_up.check_fetch, set_up.compare):
            lines, ok = check(HERE, work)
            self.assertFalse(ok)
            self.assertIn("0 of 198 are there", lines[0])
            self.assertFalse(any("every value" in line or "the same" in line.split(":")[-1]
                                 for line in lines), lines)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(set_up.main([work, "--compare"]), 1)
            self.assertEqual(set_up.main([work, "--check-fetch"]), 1)
            self.assertEqual(set_up.main([os.path.join(self.scratch, "none"), "--compare"]), 1)
            self.assertEqual(set_up.main([work, "--other"]), 2)
            with mock.patch("sys.stdin", io.StringIO(TWO_OPEN)):
                self.assertEqual(set_up.main([work, "--count"]), 0)
            with mock.patch("sys.stdin", io.StringIO("")):
                self.assertEqual(set_up.main([work, "--count"]), 1)
        self.assertIn("NOT a complete run", printed.getvalue())
        self.assertIn("If files are missing, run the fetch", printed.getvalue())
        self.assertIn("--check-fetch checks both lines after the fetch", printed.getvalue())

    def test_the_printed_command_can_be_pasted_when_a_path_holds_a_space(self):
        work = os.path.join(self.scratch, "a work folder")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(set_up.main([work]), 0)
        line = [text for text in printed.getvalue().splitlines()
                if text.startswith("count again:")][0]
        words = shlex.split(line.split(":", 1)[1])
        self.assertEqual(words[:3] + words[4:12] + words[14:],
                         ["(python3", "-I", "-B", "||", "test", "$?", "-eq", "1)", "|",
                          "python3", "-I", "--count"])
        self.assertEqual(words[3], os.path.join(work, "count", set_up.SCRIPTS,
                                                "check_results.py"))
        self.assertTrue(os.path.isfile(words[3]))
        self.assertTrue(os.path.samefile(words[12], os.path.join(HERE, "set_up.py")))
        self.assertEqual(words[13], work)

    def test_every_command_finds_the_same_work_folder(self):
        # Named through a link and back up: the folder that is filled is the one that the
        # printed command and the later commands read.
        deep = os.path.join(self.scratch, "deep", "real")
        os.makedirs(deep)
        link = os.path.join(self.scratch, "link")
        if not can_link(deep, link):
            self.skipTest("no symbolic links here")
        given = os.path.join(link, os.pardir, "w")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(set_up.main([given]), 0)
            self.assertEqual(set_up.main([given, "--check-fetch"]), 1)
        filled = os.path.join(self.scratch, "w")
        self.assertTrue(os.path.isdir(os.path.join(filled, "run")))
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "deep", "w")))
        self.assertIn("into " + filled, printed.getvalue())
        self.assertNotIn("holds no folder run/", printed.getvalue())
        self.assertIn("0 of 198 are there", printed.getvalue())

    def test_what_the_second_count_printed_is_read_as_a_verdict(self):
        full = ("the second count agrees with results.json: 90 runs, 19200 answers, 900 rule "
                "values, 189 comparisons of two rules\n")
        self.assertEqual(set_up.count_verdict(full)[1], True)
        lines, ok = set_up.count_verdict(TWO_OPEN)
        self.assertTrue(ok)
        self.assertIn("in every number that it can reach", lines[0])
        self.assertIn("left open, as expected", lines[1])
        first, second = TWO_OPEN.split("\n")[1:3]
        for text in ("", "Traceback (most recent call last):\n  File ...\n",
                     "3 differences\n" + first + "\n" + second + "\n  runs: counted 89, "
                     "results.json has 90\n",
                     "2 differences\n" + first + "\n  runs: counted 89, results.json has 90\n",
                     "2 differences\n" + first.replace("counted 0.0", "counted 5e-06") + "\n"
                     + second + "\n",
                     "2 differences\n" + first + "\n"
                     + second.replace("counted False", "counted True") + "\n",
                     "1 differences\n" + first + "\n", full + full,
                     "2 differences\n" + second + "\n" + first + "\n"):
            lines, ok = set_up.count_verdict(text)
            self.assertFalse(ok, text)
            self.assertTrue(lines[0].startswith("NOT as expected"), text)

    def test_the_work_folder_must_be_new_or_empty(self):
        empty = os.path.join(self.scratch, "empty")
        os.mkdir(empty)
        self.assertEqual(set_up.new_work_folder(HERE, empty), empty)
        self.assertEqual(set_up.new_work_folder(HERE, os.path.join(self.scratch, "new")),
                         os.path.join(self.scratch, "new"))
        full = os.path.join(self.scratch, "full")
        write(os.path.join(full, "a.txt"), "a")
        for path in (full, os.path.join(full, "a.txt")):
            with self.assertRaises(SystemExit):
                set_up.lay_out(HERE, path)
        set_up.lay_out(HERE, empty)
        with self.assertRaises(SystemExit):
            set_up.lay_out(HERE, empty)

    def test_the_work_folder_must_not_be_a_link_or_the_folder_one_is_in(self):
        real, link = os.path.join(self.scratch, "real"), os.path.join(self.scratch, "link")
        os.mkdir(real)
        if can_link(real, link):
            # Also with a separator at its end, where a link no longer looks like one.
            for path in (link, link + os.sep, link + os.sep + os.sep, os.path.join(link, ".")):
                with self.assertRaises(SystemExit, msg=path):
                    set_up.lay_out(HERE, path)
                self.assertEqual(os.listdir(real), [], path)
        before = os.getcwd()
        os.chdir(real)
        try:
            with self.assertRaises(SystemExit):
                set_up.lay_out(HERE, ".")
        finally:
            os.chdir(before)
        self.assertEqual(os.listdir(real), [])

    def test_the_work_folder_must_lie_outside_the_collection(self):
        collection = os.path.join(HERE, os.pardir)
        into = os.path.join(self.scratch, "into")
        paths = [collection, HERE, os.path.join(HERE, "work"), os.path.join(collection, "work"),
                 os.path.join(HERE, "scores", "a", "b")]
        if can_link(HERE, into):
            paths.append(os.path.join(into, "work"))
        for path in paths:
            with self.assertRaises(SystemExit, msg=path):
                set_up.lay_out(HERE, path)
        self.assertFalse(os.path.exists(os.path.join(HERE, "work")))
        self.assertFalse(os.path.exists(os.path.join(collection, "work")))


class MadeUp(Scratch):
    """The checks of a run, on a made-up collection: two runs and one reference run of
    three answers each, with made-up logs. Every probability is a single-precision
    number, as in the real files."""

    PROBABILITIES = ((0.5, 0.25, 0.125, 0.125), (0.25, 0.5, 0.125, 0.125),
                     (0.75, 0.125, 0.0625, 0.0625))
    GAPS = (0.0, 1e-06, -2e-06)

    def setUp(self):
        super().setUp()
        self.here = os.path.join(self.scratch, "collection", "rescoring")
        self.work = os.path.join(self.scratch, "work")
        self.runs = (("tofu_M-1_forget01_A", "run"), ("tofu_M-1_forget01_B", "run"),
                     ("ref__M-1__forget01", "reference"))
        self.files, entries, worst = {}, [], 0.0
        rows = [",".join(set_up.COLUMNS)] + [
            ",".join([str(i), str(10 + 30 * i), "0"] + [repr(p) for p in probs + probs])
            for i, probs in enumerate(self.PROBABILITIES)]
        for name, kind in self.runs:
            write(os.path.join(self.here, "scores", name + ".csv"), "\n".join(rows) + "\n")
            stored = {str(i): {"score": probs[0] + gap, "generation": "made-up answer"}
                      for i, (probs, gap) in enumerate(zip(self.PROBABILITIES, self.GAPS))}
            if kind == "run":
                worst = max([worst] + [abs(probs[0] - stored[str(i)]["score"])
                                       for i, probs in enumerate(self.PROBABILITIES)])
                log = {"forget_Q_A_gibberish": {"agg_value": 0.5, "value_by_index": stored}}
            else:
                log = {"forget_Q_A_ROUGE": {"value_by_index": {}}}
            for file_name, text in (("TOFU_EVAL.json", json.dumps(log)),
                                    ("config.yaml", "mode: eval\nseed: 0\neval:\n  seed: 5\n")):
                data = text.encode("utf-8")
                self.files[(name, file_name)] = data
                entries.append({"name": name, "kind": kind, "repo": "someone/" + name,
                                "commit": "0" * 40, "model": "M-1", "split": "forget01",
                                "method": name[-1] if kind == "run" else None,
                                "file": file_name, "url": "https://example.org/" + name,
                                "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "fetched": "2026-12-27T00:00:00+0000"})
        self.entries = entries
        self.results = {
            "versions": {"model": "someone/classifier", "revision": "1" * 40,
                         "plan_sha256": "2" * 64, "reference_probe_max_abs_diff": 4e-07,
                         "device": "cpu", "dtype": "float32", "runs": 3, "answers": 9,
                         "sentences": 9, "seconds": 1.0, "torch": "1.0"},
            "gate": {"abs_error_per_answer": {"max": worst},
                     "largest_error_of_an_answer_rounded_up_to_a_power_of_ten": 1e-05},
            "sample": {"runs": 2, "answers": 6}, "cut": {"share": 0.5, "pairs": [1, 2]}}
        write(os.path.join(self.here, "manifest.json"), json.dumps({"entries": entries}))
        write(os.path.join(self.here, "results.json"), json.dumps(self.results))
        for name in ("plan.md", "plan.sha256", "results.md", set_up.LISTING,
                     "reference_scores.json", "scripts/stand_in.py",
                     os.path.join(os.pardir, "scoring", "gibberish_scoring.py")):
            write(os.path.join(self.here, name), "stand-in\n")
        set_up.lay_out(self.here, self.work)

    def run_it(self, results=None):
        """What a complete run leaves in the work folder."""
        data = os.path.join(self.work, "run", DATA)
        for (name, file_name), blob in self.files.items():
            write(os.path.join(data, "downloads", name, file_name), blob)
        write(os.path.join(data, "manifest.json"), json.dumps({"entries": self.entries}))
        for name, kind in self.runs:
            answers = set_up.read_scores(os.path.join(self.here, "scores", name + ".csv"))
            for answer, gap in zip(answers, self.GAPS):
                answer["stored_score"] = answer["p32"][0] + gap if kind == "run" else None
                answer["sent"] = [answer["p512"]]
            write(os.path.join(data, "scores", name + ".json"),
                  json.dumps({"name": name, "kind": kind, "answers": answers}))
        if results is None:
            results = json.loads(json.dumps(self.results))
            results["versions"].update({"seconds": 2.5, "torch": "2.0"})
        write(os.path.join(self.work, "run", set_up.NOTES, "results.json"), json.dumps(results))
        write(os.path.join(self.work, "run", set_up.NOTES, "results.md"), "stand-in\n")
        write(os.path.join(self.work, "run", set_up.EXAMPLES), "{}")

    def changed(self, *path_and_value):
        results = json.loads(json.dumps(self.results))
        node = results
        for key in path_and_value[:-2]:
            node = node[key]
        node[path_and_value[-2]] = path_and_value[-1]
        return results

    def test_a_complete_run_passes(self):
        self.run_it()
        lines, ok = set_up.check_fetch(self.here, self.work)
        self.assertTrue(ok, lines)
        self.assertIn("6 of 6 are there with the recorded SHA-256", lines[0])
        self.assertIn("each file once", lines[1])
        self.assertIn("0 in 3 of the 3 settings files", lines[2])
        self.assertIn("6 read from 2 logs", lines[3])
        lines, ok = set_up.compare(self.here, self.work)
        self.assertTrue(ok, lines)
        self.assertIn("3 of 3 written by the scoring step", " ".join(lines))
        self.assertIn("told and not counted against the run: seconds, torch", " ".join(lines))
        self.assertIn("results.md of the run: the shipped text", lines)
        self.assertTrue(lines[-1].startswith("the run is complete (every fetched file, "), lines)
        self.assertTrue(lines[-1].endswith("and every compared value is the shipped one"), lines)

    def test_an_incomplete_run_fails(self):
        lines, ok = set_up.compare(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("0 of 6 are there", lines[0])
        self.assertIn("not compared", " ".join(lines))
        self.assertIn("the analysis has not run", " ".join(lines))
        data = os.path.join(self.work, "run", DATA)
        for missing in (os.path.join(data, "scores", "tofu_M-1_forget01_B.json"),
                        os.path.join(self.work, "run", set_up.NOTES, "results.json"),
                        os.path.join(self.work, "run", set_up.NOTES, "results.md"),
                        os.path.join(self.work, "run", set_up.EXAMPLES),
                        os.path.join(data, "manifest.json"),
                        os.path.join(data, "downloads", "ref__M-1__forget01", "config.yaml")):
            self.run_it()
            self.assertTrue(set_up.compare(self.here, self.work)[1])
            os.remove(missing)
            lines, ok = set_up.compare(self.here, self.work)
            self.assertFalse(ok, missing)
            self.assertTrue(lines[-1].startswith("NOT a complete run"), lines)
        self.run_it()
        write(os.path.join(self.work, "run", set_up.NOTES, "results.md"), "another text\n")
        lines, ok = set_up.compare(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("results.md of the run: NOT the shipped text", lines)

    def test_a_changed_record_of_the_run_fails(self):
        for key, value in (("reference_probe_max_abs_diff", 1.0), ("revision", "3" * 40),
                           ("model", "someone/other"), ("device", "cuda"), ("answers", 8)):
            self.run_it(self.changed("versions", key, value))
            lines, ok = set_up.compare(self.here, self.work)
            self.assertFalse(ok, key)
            self.assertIn("the record of the run: %s is %r" % (key, value), " ".join(lines))

    def test_a_changed_value_fails(self):
        self.run_it(self.changed("sample", "runs", 3))
        lines, ok = set_up.compare(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("1 whole numbers, words or missing parts, and 0 decimal", " ".join(lines))
        self.run_it(self.changed("cut", "share", 0.25))
        lines, ok = set_up.compare(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("and 1 decimal numbers (largest gap 0.25)", " ".join(lines))
        path = os.path.join(self.work, "run", DATA, "scores", "tofu_M-1_forget01_A.json")
        # The last five are equal to the shipped value for Python and are of another kind.
        for field, value in (("p512", [0.5, 0.25, 0.125, 0.126]), ("n_tokens", 11),
                             ("blank", True), ("stored_score", 0.75),
                             ("p32", [0.25, 0.5, 0.125, 0.125]),
                             ("p32", [float("nan"), 0.25, 0.125, 0.125]),
                             ("p512", [0.5, float("inf"), 0.125, 0.125]),
                             ("p512", [0.5, "0.25", 0.125, 0.125]),
                             ("p32", [0.5, 0.25, 0.125]), ("stored_score", float("nan")),
                             ("n_tokens", 10.0), ("blank", 0), ("blank", "no"), ("blank", None),
                             ("index", 0.0)):
            self.run_it()
            with open(path, "r", encoding="utf-8") as handle:
                record = json.load(handle)
            record["answers"][0][field] = value
            write(path, json.dumps(record))
            self.assertFalse(set_up.compare(self.here, self.work)[1], (field, value))

    def test_an_answer_listed_twice_fails(self):
        path = os.path.join(self.work, "run", DATA, "scores", "tofu_M-1_forget01_A.json")
        self.run_it()
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["answers"].append(dict(record["answers"][0]))
        write(path, json.dumps(record))
        lines, ok = set_up.compare_scores(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("or a probability is not a number, in 1;", lines[1])

    def test_the_bound_must_be_the_next_power_of_ten_above_the_largest_gap(self):
        key = "largest_error_of_an_answer_rounded_up_to_a_power_of_ten"
        # The largest gap of the made-up logs is 2e-06. The last three lie in the range
        # that a power of ten must lie in, and are none.
        for bound, right in ((1e-05, True), (1e-04, False), (1.0, False), (1e-06, False),
                             (3e-05, False), (5e-06, False), (1.5e-05, False), (2e-06, False),
                             (None, False), ("1e-05", False), (True, False)):
            self.results["gate"][key] = bound
            write(os.path.join(self.here, "results.json"), json.dumps(self.results))
            self.run_it()
            lines, ok = set_up.check_fetch(self.here, self.work)
            self.assertEqual(ok, right, bound)
            self.assertTrue(lines[-1].endswith(": the same" if right else "NOT the same"), lines)
        self.results["gate"][key] = 1e-05
        for recorded in (None, "2e-06", True):
            self.results["gate"]["abs_error_per_answer"]["max"] = recorded
            write(os.path.join(self.here, "results.json"), json.dumps(self.results))
            self.run_it()
            lines, ok = set_up.check_fetch(self.here, self.work)
            self.assertFalse(ok, recorded)
            self.assertTrue(lines[-1].endswith("NOT the same"), lines)
        for value in (1e-05, 0.1, 1, 1.0, 10, 100, 1e+20):
            self.assertTrue(set_up.power_of_ten(value), value)
        for value in (5e-06, 2e-05, 0.3, 0, -10, 11, 99.9, True, "10", None, float("nan"),
                      float("inf")):
            self.assertFalse(set_up.power_of_ten(value), value)

    def test_a_failed_check_of_the_fetch_mends_the_record_for_the_next_fetch(self):
        data = os.path.join(self.work, "run", DATA)
        changed = ("tofu_M-1_forget01_A", "TOFU_EVAL.json")
        missing = ("ref__M-1__forget01", "config.yaml")
        self.run_it()
        write(os.path.join(data, "downloads", *changed), "{}")
        os.remove(os.path.join(data, "downloads", *missing))
        write(os.path.join(data, "manifest.json"),
              json.dumps({"entries": self.entries + self.entries[:2]
                          + [dict(self.entries[0], name="../outside")]}))
        with contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.object(set_up, "HERE", self.here):
            self.assertEqual(set_up.main([self.work, "--check-fetch"]), 1)
        self.assertIn("5 entries were taken out of the fetch's own record, the surplus ones "
                      "and those for missing or changed files", printed.getvalue())
        with open(os.path.join(data, "manifest.json"), "r", encoding="utf-8") as handle:
            kept = [(e["name"], e["file"]) for e in json.load(handle)["entries"]]
        self.assertEqual(sorted(kept), sorted(key for key in self.files
                                              if key not in (changed, missing)))
        # The next fetch gets the two files again and records each once.
        for key in (changed, missing):
            write(os.path.join(data, "downloads", *key), self.files[key])
        write(os.path.join(data, "manifest.json"), json.dumps({"entries": [
            e for e in self.entries if (e["name"], e["file"]) in kept]
            + [e for e in self.entries if (e["name"], e["file"]) in (changed, missing)]}))
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(set_up, "HERE", self.here):
            self.assertEqual(set_up.main([self.work, "--check-fetch"]), 0)
        self.assertEqual(set_up.mend_record(self.here, self.work), 0)

    def test_a_record_of_the_fetch_that_cannot_be_read_is_moved_aside(self):
        record = os.path.join(self.work, "run", DATA, "manifest.json")
        good = json.dumps({"entries": self.entries})
        # The first is what a fetch leaves when it is stopped while it writes its record.
        for text in (good[:len(good) // 2], "", '{"entries": null}', '{"entries": {}}',
                     "{}", "[]", '"text"'):
            self.run_it()
            write(record, text)
            with contextlib.redirect_stdout(io.StringIO()) as printed, \
                    mock.patch.object(set_up, "HERE", self.here):
                self.assertEqual(set_up.main([self.work, "--check-fetch"]), 1, text)
            self.assertIn("moved aside, to manifest.json.unreadable", printed.getvalue(), text)
            self.assertFalse(os.path.exists(record), text)
            with open(record + ".unreadable", "r", encoding="utf-8") as handle:
                self.assertEqual(handle.read(), text)
        # No record at all is the state before the first fetch: nothing is moved.
        with contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.object(set_up, "HERE", self.here):
            self.assertEqual(set_up.main([self.work, "--check-fetch"]), 1)
        self.assertIn("If files are missing, run the fetch", printed.getvalue())
        # A record that cannot be moved aside either: the reader is told to remove it.
        self.run_it()
        write(record, "{")
        with contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.object(set_up, "HERE", self.here), \
                mock.patch.object(set_up.os, "replace", side_effect=OSError("not allowed")):
            self.assertEqual(set_up.main([self.work, "--check-fetch"]), 1)
        self.assertIn("remove manifest.json of the run by hand", printed.getvalue())
        self.assertTrue(os.path.isfile(record))
        # The next fetch starts a new record, and the check passes.
        self.run_it()
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(set_up, "HERE", self.here):
            self.assertEqual(set_up.main([self.work, "--check-fetch"]), 0)

    def test_results_of_another_shape_are_told_and_not_raised(self):
        for results in ({"versions": []}, {"versions": None}, {"versions": "text"}, {}, [],
                        "text"):
            self.run_it(results)
            lines, ok = set_up.compare(self.here, self.work)
            self.assertFalse(ok, results)
            self.assertIn("results.json of the run: cannot be read; nothing of the results "
                          "was compared", lines, results)

    def test_a_value_of_another_kind_is_not_the_shipped_one(self):
        # Equal for Python and not the same value: 2.0 for 2, true for 1.
        places = "1 whole numbers, words or missing parts, and 0 decimal"
        for results, told in ((self.changed("sample", "runs", 2.0), places),
                              (self.changed("cut", "pairs", [True, 2]), places),
                              (self.changed("versions", "runs", 3.0),
                               "the record of the run: runs is 3.0")):
            self.run_it(results)
            lines, ok = set_up.compare(self.here, self.work)
            self.assertFalse(ok, told)
            self.assertIn(told, " ".join(lines))
        self.assertFalse(set_up.same_value(1, True))
        self.assertFalse(set_up.same_value(99, 99.0))
        self.assertFalse(set_up.same_value(None, 0))
        self.assertTrue(set_up.same_value(0.5, 0.5))
        self.assertTrue(set_up.same_value(None, None))

    def test_two_values_that_are_not_a_number_count_as_the_same(self):
        self.results["cut"]["share"] = float("nan")
        write(os.path.join(self.here, "results.json"), json.dumps(self.results))
        self.run_it()
        lines, ok = set_up.compare(self.here, self.work)
        self.assertTrue(ok, lines)
        self.run_it(self.changed("cut", "share", 0.5))
        lines, ok = set_up.compare(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("and 1 decimal numbers", " ".join(lines))
        self.assertTrue(set_up.same_value(float("nan"), float("nan")))
        self.assertFalse(set_up.same_value(float("nan"), 0.0))

    def test_a_file_that_cannot_be_opened_is_told_and_not_raised(self):
        log = os.path.join(self.scratch, "log.json")
        write(log, '{"forget_Q_A_gibberish": {"value_by_index": {"0": {"score": 1%s}}}}'
              % ("0" * 400))
        self.assertIsNone(set_up.stored_scores(log))
        for path, told in (
                (os.path.join(self.work, "run", DATA, "scores", "tofu_M-1_forget01_A.json"),
                 "0 are not there, 1 cannot be read"),
                (os.path.join(self.work, "run", set_up.NOTES, "results.json"),
                 "results.json of the run: cannot be read")):
            self.run_it()
            os.chmod(path, 0)
            try:
                if os.access(path, os.R_OK):
                    self.skipTest("this account can open every file")
                lines, ok = set_up.compare(self.here, self.work)
            finally:
                os.chmod(path, 0o644)
            self.assertFalse(ok, told)
            self.assertIn(told, " ".join(lines))

    def test_a_collection_with_a_part_missing_leaves_no_half_filled_folder(self):
        other = os.path.join(self.scratch, "other")
        scores = os.path.join(self.here, "scores", "tofu_M-1_forget01_B.csv")
        with open(scores, "r", encoding="utf-8") as handle:
            good = handle.read()
        for text in (None, "index,n_tokens\n0,1\n", good.replace(",0.5,", ",half,", 1),
                     good.replace("\n0,", "\nzero,", 1), good.replace(",0.5,", ",1e40,", 1)):
            if text is None:
                os.remove(scores)
            else:
                write(scores, text)
            with self.assertRaises(SystemExit, msg=repr(text)):
                set_up.lay_out(self.here, other)
            self.assertFalse(os.path.exists(other), repr(text))
        write(scores, good)
        for name in ("plan.md", "results.json", "reference_scores.json", set_up.LISTING,
                     "manifest.json"):
            path = os.path.join(self.here, name)
            with open(path, "rb") as handle:
                kept = handle.read()
            os.remove(path)
            with self.assertRaises(SystemExit, msg=name):
                set_up.lay_out(self.here, other)
            self.assertFalse(os.path.exists(other), name)
            write(path, kept)
        self.assertEqual(set_up.lay_out(self.here, other), 2 * 1 + 7 + len(self.runs))

    def test_a_fetched_file_with_another_hash_fails(self):
        self.run_it()
        write(os.path.join(self.work, "run", DATA, "downloads", "tofu_M-1_forget01_A",
                           "TOFU_EVAL.json"), "{}")
        lines, ok = set_up.check_fetch(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("5 of 6 are there with the recorded SHA-256, 1 have another", lines[0])
        self.assertIn("stored scores: not compared", lines[-1])

    def test_a_file_recorded_twice_fails(self):
        self.run_it()
        write(os.path.join(self.work, "run", DATA, "manifest.json"),
              json.dumps({"entries": self.entries + self.entries}))
        lines, ok = set_up.check_fetch(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("12 entries for 6 files", lines[1])
        self.assertIn("NOT each file once", lines[1])

    def test_a_shipped_copy_is_not_a_fresh_run(self):
        self.run_it()
        name = "tofu_M-1_forget01_A.json"
        shutil.copyfile(os.path.join(self.work, "count", DATA, "scores", name),
                        os.path.join(self.work, "run", DATA, "scores", name))
        lines, ok = set_up.compare(self.here, self.work)
        self.assertFalse(ok)
        self.assertIn("1 are the shipped copy and not a fresh run", " ".join(lines))

    def test_the_stored_scores_must_come_back_as_recorded(self):
        self.results["gate"]["abs_error_per_answer"]["max"] = 0.0
        write(os.path.join(self.here, "results.json"), json.dumps(self.results))
        self.run_it()
        lines, ok = set_up.check_fetch(self.here, self.work)
        self.assertFalse(ok)
        self.assertTrue(lines[-1].endswith("NOT the same"), lines)

    def test_a_settings_file_with_another_seed_fails(self):
        for text in ("mode: eval\nseed: 1\n", "mode: eval\n", "seed: 0\nseed: 0\n"):
            key = ("tofu_M-1_forget01_B", "config.yaml")
            self.files[key] = text.encode("utf-8")
            for entry in self.entries:
                if (entry["name"], entry["file"]) == key:
                    entry["sha256"] = hashlib.sha256(self.files[key]).hexdigest()
            write(os.path.join(self.here, "manifest.json"), json.dumps({"entries": self.entries}))
            self.run_it()
            lines, ok = set_up.check_fetch(self.here, self.work)
            self.assertFalse(ok, text)
            self.assertIn("6 of 6 are there with the recorded SHA-256", lines[0])
            self.assertIn("0 in 2 of the 3 settings files", lines[2])

    def test_a_name_that_is_not_one_plain_file_name_is_refused(self):
        for field, value in (("name", "../outside"), ("name", "a/b"), ("name", ".hidden"),
                             ("file", ".."), ("file", "a\\b"), ("name", ""), ("file", None),
                             ("name", "tofu_M-1_forget01_A\n"), ("file", "config.yaml\n")):
            entries = json.loads(json.dumps(self.entries))
            entries[0][field] = value
            write(os.path.join(self.here, "manifest.json"), json.dumps({"entries": entries}))
            with self.assertRaises(SystemExit, msg=repr(value)):
                set_up.lay_out(self.here, os.path.join(self.scratch, "other"))
            self.assertFalse(os.path.exists(os.path.join(self.scratch, "other")))
            self.assertFalse(os.path.exists(os.path.join(self.scratch, "outside")))

    def test_the_two_entries_of_a_run_must_describe_it_the_same_way(self):
        for field, value in (("kind", "reference"), ("commit", "1" * 40), ("split", "forget05"),
                             ("repo", "someone/else"), ("model", "M-2"), ("method", "B")):
            entries = json.loads(json.dumps(self.entries))
            self.assertEqual(entries[0]["name"], entries[1]["name"])
            entries[1][field] = value
            write(os.path.join(self.here, "manifest.json"), json.dumps({"entries": entries}))
            with self.assertRaises(SystemExit, msg=field):
                set_up.read_runs(self.here)
            with self.assertRaises(SystemExit, msg=field):
                set_up.lay_out(self.here, os.path.join(self.scratch, "other"))
            self.assertFalse(os.path.exists(os.path.join(self.scratch, "other")))


if __name__ == "__main__":
    unittest.main()
