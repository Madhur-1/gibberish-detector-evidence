"""Count the works again: the paper's counts of confirmed works that the rows give.

    python3 -I -B -m unittest          (in this folder, with no file argument)

The README's section "Count again" has a table: a count that the paper prints, what it
counts, and a rule on the columns of works.csv. These tests read that table and apply
each rule to works.jsonl and to works.csv. They also check that the two files hold the
same rows, that the columns paper_group, use_family, own_copy and earliest_version
hold what the README defines, and what the rows show of the two things that the README
says the study did not find. Standard library only: nothing is fetched.

A rule is a small expression. It may hold the name of a column, a text in quotes, a whole
number, a list of these, the comparisons ==, !=, in and not in, the words and, or and not,
brackets, and column.startswith("text"). The rule "every row" counts all rows.
`scoring_convention` is a list of names and `year` is a number, as in works.jsonl.
`conference` is not a column of the files: see conference_of.
"""
import ast
import csv
import datetime
import json
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HEADING = "## Count again"
ROW = re.compile(r"^\| (?P<count>\d[\d,]*) \| (?P<what>[^|`]+?) \| `(?P<rule>[^`]+)` \|$")
EVERY = "every row"
# The conferences that the paper names, in its order.
CONFERENCES = ("NeurIPS", "ICLR", "ACL", "EMNLP", "ICML")
# The groups of the paper and the use families of each, as the README defines them.
GROUPS = {
    "filtering": ("guardrail", "data filter or quality check", "filter in a study of attacks"),
    "measurement": ("output quality after unlearning",),
    "optimization": ("reward, cost or search signal",),
    "other evaluation": ("other evaluation",),
    "comparison": ("comparison",),
    "mention only": ("mention only",),
}
# The six scoring conventions, and the two other entries of `scoring_convention`.
CONVENTIONS = ("clean_probability", "gibberish_probability", "top_label", "label_rank",
               "llm_guard_rule", "guardrails_rule")
NO_CONVENTION = ("not_stated", "none")
# The rule that the README gives for a score inside what a measurement work optimises.
# The paper says that the study found no such use in a training loss: the rule gives 0.
IN_OBJECTIVE = 'paper_group == "measurement" and objective_role in ("reward_term", "constraint")'


def conference_of(venue):
    """The conference that a venue names: one of the five names, then a space or a
    hyphen, then a year with or without an apostrophe, as in "ICLR 2026" or "ACL '25".
    Where a venue names two, the one that comes first in the text counts. A name inside
    a longer one, such as ACL in AACL, does not count. "" for any other venue."""
    found = []
    for name in CONFERENCES:
        match = re.search(r"(?<![A-Za-z])" + name + r"[ -]'?\d\d", venue)
        if match:
            found.append((match.start(), name))
    return min(found)[1] if found else ""


def with_conference(rows):
    for row in rows:
        row["conference"] = conference_of(row["venue"])
    return rows


def read_jsonl():
    with open(os.path.join(HERE, "works.jsonl"), "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv():
    """The rows of works.csv in the form of works.jsonl: the year as a number and the
    scoring convention as a list."""
    with open(os.path.join(HERE, "works.csv"), "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["year"].isdigit():
            row["year"] = int(row["year"])
        convention = row["scoring_convention"]
        row["scoring_convention"] = convention.split("; ") if convention else []
    return rows


def readme_table():
    """The rows of the README's table, as (count, what it counts, rule), and the number
    of table lines below the table's head: every one of them must be a row that was read."""
    with open(os.path.join(HERE, "README.md"), "r", encoding="utf-8") as handle:
        text = handle.read()
    section = text.split(HEADING, 1)[1].split("\n## ", 1)[0] if HEADING in text else ""
    lines = section.split("\n")
    rows = [(int(m.group("count").replace(",", "")), m.group("what"), m.group("rule"))
            for m in (ROW.match(line) for line in lines) if m]
    return rows, len([line for line in lines if line.startswith("|")][2:])


def value_of(node, row):
    """What one side of a comparison stands for in a row."""
    if isinstance(node, ast.Constant) and type(node.value) in (str, int):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in row:
            raise ValueError("the rows have no column %s" % node.id)
        return row[node.id]
    if isinstance(node, ast.List):
        return [value_of(item, row) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(value_of(item, row) for item in node.elts)
    raise ValueError("a rule may not hold %s here" % type(node).__name__)


def holds(node, row):
    """Does a rule, or a part of it, hold for a row? Every part is looked at, so that a
    part that is not allowed is told and never passed over."""
    if isinstance(node, ast.BoolOp):
        parts = [holds(item, row) for item in node.values]
        return all(parts) if isinstance(node.op, ast.And) else any(parts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not holds(node.operand, row)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = value_of(node.left, row), value_of(node.comparators[0], row)
        kind = node.ops[0]
        if isinstance(kind, ast.Eq):
            return left == right
        if isinstance(kind, ast.NotEq):
            return left != right
        if isinstance(kind, (ast.In, ast.NotIn)) and isinstance(right, (list, tuple)):
            return (left in right) == isinstance(kind, ast.In)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "startswith" and len(node.args) == 1 and not node.keywords):
        text, start = value_of(node.func.value, row), value_of(node.args[0], row)
        if isinstance(text, str) and isinstance(start, str):
            return text.startswith(start)
    raise ValueError("a rule may not hold %s here" % type(node).__name__)


def count(rule, rows):
    """The number of rows for which a rule holds."""
    if rule == EVERY:
        return len(rows)
    try:
        tree = ast.parse(rule, mode="eval")
    except SyntaxError:
        raise ValueError("not a rule: %s" % rule) from None
    return sum(1 for row in rows if holds(tree.body, row))


class CountAgain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jsonl = with_conference(read_jsonl())
        cls.csv = with_conference(read_csv())
        cls.table, cls.lines = readme_table()

    def test_the_two_files_hold_the_same_rows(self):
        self.assertGreater(len(self.jsonl), 0)
        self.assertEqual(self.csv, self.jsonl)
        self.assertEqual(len({row["id"] for row in self.jsonl}), len(self.jsonl))

    def test_the_table_was_read_in_full(self):
        self.assertGreaterEqual(len(self.table), 40, "the table of counts is missing or short")
        self.assertEqual(len(self.table), self.lines, "a line of the table was not read as a row")
        self.assertEqual(len({rule for _count, _what, rule in self.table}), len(self.table),
                         "a rule stands in the table twice")

    def test_every_rule_gives_the_count_that_the_paper_prints(self):
        for printed, what, rule in self.table:
            with self.subTest(what=what, rule=rule):
                self.assertEqual(count(rule, self.jsonl), printed, "from works.jsonl")
                self.assertEqual(count(rule, self.csv), printed, "from works.csv")

    def test_the_new_columns_hold_what_the_readme_defines(self):
        """Every row has a group of the paper with a use family of that group, a yes or
        a no for its own copy, and a day, a year or nothing for its earliest version."""
        with open(os.path.join(HERE, "README.md"), "r", encoding="utf-8") as handle:
            readme = handle.read()
        for group, families in GROUPS.items():
            for name in (group,) + families:
                self.assertIn("`%s`" % name, readme, "the README does not define this name")
        for row in self.jsonl:
            with self.subTest(id=row["id"]):
                self.assertIn(row["paper_group"], GROUPS)
                self.assertIn(row["use_family"], GROUPS[row["paper_group"]])
                self.assertIn(row["own_copy"], ("yes", "no"))
                first = row["earliest_version"]
                self.assertRegex(first, r"\A(\d{4}(-\d{2}-\d{2})?)?\Z")
                if len(first) == 10:
                    datetime.date.fromisoformat(first)  # a day that the calendar has

    def test_the_works_that_do_not_run_the_model_are_the_group_mention_only(self):
        idle = {row["id"] for row in self.jsonl if row["scoring_convention"] == ["none"]}
        named = {row["id"] for row in self.jsonl if row["paper_group"] == "mention only"}
        self.assertEqual(idle, named)

    def test_what_the_study_did_not_find(self):
        """The README's two lines on what the study did not find, as far as the rows show
        it: no score inside what a measurement work optimises, no convention outside the
        six, and no work that ran the model through one of the three further tools."""
        with open(os.path.join(HERE, "README.md"), "r", encoding="utf-8") as handle:
            readme = handle.read()
        self.assertIn("`%s` gives 0" % IN_OBJECTIVE, readme)
        self.assertEqual(count(IN_OBJECTIVE, self.jsonl), 0)
        self.assertEqual(count(IN_OBJECTIVE, self.csv), 0)
        roles = {row["objective_role"] for row in self.jsonl
                 if row["paper_group"] == "measurement"}
        self.assertLessEqual(roles, {"selection", "none"})
        for name in CONVENTIONS + NO_CONVENTION:
            self.assertIn("`%s`" % name, readme, "the README does not define this name")
        for row in self.jsonl:
            with self.subTest(id=row["id"]):
                self.assertGreater(len(row["scoring_convention"]), 0)
                for name in row["scoring_convention"]:
                    self.assertIn(name, CONVENTIONS + NO_CONVENTION)
                self.assertNotRegex(row["framework"], r"(?i)\b(raga\w*|ultraguard|infosys)\b")


class Rules(unittest.TestCase):
    """The reading of a rule, on made-up rows."""

    ROWS = [{"a": "x", "n": 1, "names": ["p", "q"], "day": "2024-05-01"},
            {"a": "y", "n": 2, "names": [], "day": ""}]

    def test_what_a_rule_counts(self):
        for rule, expected in (
                (EVERY, 2), ('a == "x"', 1), ('a != "x"', 1), ("n == 2", 1),
                ('a in ("x", "z")', 1), ('a not in ("x", "z")', 1), ('"p" in names', 1),
                ('"p" not in names', 1), ("names == []", 1), ('names in (["p", "q"], [])', 2),
                ('names not in (["p"], [])', 1), ('day.startswith("2024")', 1),
                ('day.startswith("")', 2), ('a == "x" and n == 1', 1), ('a == "x" and n == 2', 0),
                ('a == "x" or n == 2', 2), ('not a == "x"', 1),
                ('(a == "x" or a == "y") and n == 2', 1), ('n == "1"', 0)):
            with self.subTest(rule=rule):
                self.assertEqual(count(rule, self.ROWS), expected)

    def test_what_a_rule_may_not_hold(self):
        for rule in ('b == "x"', "a", '"x"', "n < 2", "n == 1 == 1", '"x" in a', "a ==",
                     "n == 1.5", "n == True", 'a.upper() == "X"', "len(names) == 2",
                     'day.endswith("01")', 'day.startswith("2024", 0)', 'n.startswith("1")',
                     '__import__("os")', 'a == "x" or b == "y"', 'a == "x" if n else n',
                     "names[0] == 'p'", 'a == "x"; n == 1', "every row "):
            with self.subTest(rule=rule):
                with self.assertRaises(ValueError):
                    count(rule, self.ROWS)

    def test_the_conference_that_a_venue_names(self):
        for venue, expected in (
                ("NeurIPS 2025", "NeurIPS"), ("ICLR 2026 (poster)", "ICLR"),
                ("ACL '25", "ACL"), ("ACL-2025, long papers", "ACL"),
                ("Findings of EMNLP 2026", "EMNLP"), ("ICML 2026; NeurIPS 2025 workshop", "ICML"),
                ("IJCNLP-AACL 2025", ""), ("NAACL 2025", ""), ("ACL", ""), ("ACL Anthology", ""),
                ("AAAI 2025", ""), ("arXiv preprint", ""), ("", "")):
            with self.subTest(venue=venue):
                self.assertEqual(conference_of(venue), expected)


if __name__ == "__main__":
    unittest.main()
