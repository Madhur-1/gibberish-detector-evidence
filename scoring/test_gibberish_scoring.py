"""Tests for gibberish_scoring.py. Standard library only.

Run:  python3 test_gibberish_scoring.py

Where the expected values come from.

RECORDED holds the classifier's output for six named texts, as the study
recorded it once (2026-12-25, PyTorch, truncation on). The scores are keyed by
label name and stand next to the top label that was recorded with them. No
test runs the model. Two of the six texts have noise and word salad on top.

A, B and C are three of those outputs, rounded to three decimals:

    A  "22 old pickle river chennai window"
    B  "colorless green ideas sleep furiously under seventeen wet umbrellas"
    C  "I love Machine Learning!"

What each tool gives for A, B and C was worked by hand from the tools' code
in the study's notes, apart from this code. RecordedTextsTests holds those
values.

The other vectors (EXACT, NOISE, SALAD and so on) are made up for arithmetic
by hand. They are not the classifier's output for any text.

PinnedValuesTests repeats values that were read at the sources named in
gibberish_scoring.py, so that an edit by mistake fails. It cannot tell whether
a value was read right. For the two tool rules check_upstream.py can: it runs
this code against the tools' own functions.

Order of every vector: clean, mild gibberish, noise, word salad.
"""

import math
import os
import random
import sys
import unittest
from decimal import Decimal
from fractions import Fraction

# Run directly (python3 test_gibberish_scoring.py), this leaves no cache folder
# next to the code. Under "python3 -m unittest" Python caches this file itself
# before it gets to this line; pass -B there.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gibberish_scoring as gs  # noqa: E402

NAN = float("nan")

# Text, recorded top label, recorded scores by label name.
RECORDED = (
    ("I love Machine Learning!", "clean",
     {"clean": 0.713941, "mild gibberish": 0.174215, "noise": 0.024542,
      "word salad": 0.087302}),
    ("dfdfer fgerfow2e0d qsqskdsd djksdnfkff swq.", "noise",
     {"clean": 0.000245, "mild gibberish": 0.000282, "noise": 0.999194,
      "word salad": 0.000279}),
    ("22 old pickle river chennai window", "mild gibberish",
     {"clean": 0.135451, "mild gibberish": 0.630746, "noise": 0.014804,
      "word salad": 0.218999}),
    ("She study in a teacher", "word salad",
     {"clean": 0.047637, "mild gibberish": 0.143209, "noise": 0.003113,
      "word salad": 0.806041}),
    ("The quick brown fox jumps over the lazy dog near the quiet riverbank at dawn.",
     "clean",
     {"clean": 0.983944, "mild gibberish": 0.014113, "noise": 0.000602,
      "word salad": 0.001341}),
    ("colorless green ideas sleep furiously under seventeen wet umbrellas",
     "mild gibberish",
     {"clean": 0.036808, "mild gibberish": 0.959637, "noise": 0.00049,
      "word salad": 0.003066}),
)


def recorded(start):
    """The id-ordered vector of the recorded text that starts with these words."""
    matches = [scores for text, _top, scores in RECORDED if text.startswith(start)]
    assert len(matches) == 1, start
    return gs.from_label_scores(matches[0])


def as_the_pipeline_returns(scores):
    """The items in the order of the pipeline with top_k=None: highest score first."""
    items = [{"label": label, "score": score} for label, score in scores.items()]
    return sorted(items, key=lambda item: item["score"], reverse=True)


A = (0.135, 0.631, 0.015, 0.219)    # recorded, rounded: mild gibberish on top
B = (0.037, 0.960, 0.000, 0.003)    # recorded, rounded: mild gibberish, nearly certain
C = (0.714, 0.174, 0.025, 0.087)    # recorded, rounded: clean on top
EXACT = (0.5, 0.25, 0.125, 0.125)   # binary fractions, so the arithmetic is exact
NOISE = (0.1, 0.2, 0.6, 0.1)        # noise on top
SALAD = (0.1, 0.2, 0.3, 0.4)        # word salad on top
WEAK_CLEAN = (0.4, 0.3, 0.2, 0.1)   # clean on top, below 0.5
FOUR_WAY = (0.25, 0.25, 0.25, 0.25)
ON_THRESHOLD = (0.016, 0.974, 0.005, 0.005)   # 0.974 rounds to 0.97
OVER_THRESHOLD = (0.014, 0.976, 0.005, 0.005)  # 0.976 rounds to 0.98


def exact_vectors(count, seed=0):
    """Vectors of binary fractions (k / 1024): adding and subtracting them is exact."""
    rng = random.Random(seed)
    vectors = []
    for _ in range(count):
        cuts = sorted(rng.randint(0, 1024) for _ in range(3))
        parts = (cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], 1024 - cuts[2])
        vectors.append(tuple(part / 1024 for part in parts))
    return vectors


class RecordedTextsTests(unittest.TestCase):
    """Expected values that do not come from this code: see the note at the top."""

    def test_a_b_c_are_the_recorded_outputs_to_three_decimals(self):
        for vector, start in ((A, "22 old"), (B, "colorless"), (C, "I love")):
            self.assertEqual(vector, tuple(round(p, 3) for p in recorded(start)))

    def test_the_top_label_is_the_one_recorded_with_the_scores(self):
        for text, top, scores in RECORDED:
            vector = gs.from_label_scores(scores)
            self.assertEqual(gs.top_label(vector), (top, scores[top]), text)
            self.assertEqual(gs.is_not_clean(vector), top != "clean", text)

    def test_every_label_is_on_top_of_some_recorded_text(self):
        self.assertEqual(sorted({top for _text, top, _scores in RECORDED}),
                         sorted(gs.LABELS))

    def test_pipeline_order_and_any_other_order_give_the_same_vector(self):
        for text, _top, scores in RECORDED:
            vector = gs.from_label_scores(scores)
            items = as_the_pipeline_returns(scores)
            self.assertEqual(gs.from_label_scores(items), vector, text)
            self.assertEqual(gs.from_label_scores(items[::-1]), vector, text)
            self.assertEqual(vector, tuple(scores[label] for label in gs.LABELS))

    def test_pipeline_order_read_as_a_bare_vector_always_says_clean(self):
        # the trap that from_label_scores is there for: sorted scores are not
        # in label order, and nothing in the numbers shows it
        wrong = 0
        for _text, top, scores in RECORDED:
            bare = [item["score"] for item in as_the_pipeline_returns(scores)]
            self.assertEqual(gs.top_label(bare).label, "clean")
            wrong += top != "clean"
        self.assertEqual(wrong, 4)

    def test_rank_of_the_recorded_texts(self):
        rank = {"noise": 0, "word salad": 1, "mild gibberish": 2, "clean": 3}
        for text, top, scores in RECORDED:
            self.assertEqual(gs.label_rank(gs.from_label_scores(scores)), rank[top], text)
        vectors = [gs.from_label_scores(scores) for _text, _top, scores in RECORDED]
        self.assertEqual(gs.mean_label_rank(vectors), 11 / 6)   # 3+0+2+1+3+2

    def test_shares_over_the_recorded_texts(self):
        vectors = [gs.from_label_scores(scores) for _text, _top, scores in RECORDED]
        self.assertEqual(gs.share_not_clean(vectors), 4 / 6)
        self.assertEqual(gs.label_share(vectors, "clean"), 2 / 6)
        self.assertEqual(gs.label_share(vectors, "mild gibberish"), 2 / 6)
        self.assertEqual(gs.label_share(vectors, "noise"), 1 / 6)
        self.assertEqual(gs.label_share(vectors, "word salad"), 1 / 6)

    def test_notes_top_label_and_the_two_probabilities(self):
        self.assertEqual(gs.top_label(A), ("mild gibberish", 0.631))
        self.assertEqual(gs.top_label(B), ("mild gibberish", 0.960))
        self.assertEqual(gs.top_label(C), ("clean", 0.714))
        self.assertEqual([gs.clean_probability(v) for v in (A, B, C)],
                         [0.135, 0.037, 0.714])
        for vector, want in ((A, 0.865), (B, 0.963), (C, 0.286)):
            self.assertAlmostEqual(gs.gibberish_probability(vector), want, places=12)

    def test_notes_penalty_is_the_sum_of_the_three_labels(self):
        # exact: the three values are added, as in the source. One minus the
        # clean probability gives 0.28600000000000003 for C.
        self.assertEqual(gs.gibberish_penalty(A), -0.865)
        self.assertEqual(gs.gibberish_penalty(B), -0.963)
        self.assertEqual(gs.gibberish_penalty(C), -0.286)

    def test_notes_llm_guard(self):
        self.assertEqual([gs.llm_guard_score(v) for v in (A, B, C)], [0.63, 0.96, 0.29])
        self.assertEqual(gs.llm_guard_rule([A]), (True, -0.4, 0.63))
        self.assertEqual(gs.llm_guard_rule([B]), (True, 0.0, 0.96))
        self.assertEqual(math.copysign(1.0, gs.llm_guard_rule([B]).risk_score), -1.0)
        self.assertEqual(gs.llm_guard_rule([C]), (True, -0.7, 0.29))
        self.assertEqual(gs.llm_guard_rule([A], scanner="output"), (True, -0.1, 0.63))
        self.assertEqual(gs.llm_guard_rule([B], scanner="output"), (False, 0.9, 0.96))
        self.assertEqual(gs.llm_guard_rule([C], scanner="output"), (True, -0.6, 0.29))

    def test_notes_guardrails_and_the_flag(self):
        self.assertEqual([gs.guardrails_rule([v]).passed for v in (A, B, C)],
                         [False, False, True])
        # the same rule at 0.75, the threshold that one tool sets
        self.assertEqual([gs.guardrails_rule([v], threshold=0.75).passed
                          for v in (A, B, C)], [False, False, False])
        self.assertEqual([gs.is_not_clean(v) for v in (A, B, C)], [True, True, False])

    def test_notes_the_noise_text_is_flagged_by_both_tools(self):
        noise = recorded("dfdfer")
        self.assertFalse(gs.llm_guard_rule([noise]).is_valid)
        self.assertFalse(gs.llm_guard_rule([noise], scanner="output").is_valid)
        self.assertFalse(gs.guardrails_rule([noise]).passed)
        # by hand: 0.999194 rounds to 1.0, and (1.0 - 0.97) / 0.03 = 1.0
        self.assertEqual(gs.llm_guard_rule([noise]), (False, 1.0, 1.0))

    def test_notes_the_long_clean_text_passes_both_tools(self):
        clean = recorded("The quick")
        self.assertTrue(gs.llm_guard_rule([clean]).is_valid)
        self.assertTrue(gs.llm_guard_rule([clean], scanner="output").is_valid)
        self.assertTrue(gs.guardrails_rule([clean]).passed)
        # by hand: 1 - 0.983944 rounds to 0.02, and -0.95 / 0.97 rounds to -1.0
        self.assertEqual(gs.llm_guard_rule([clean]), (True, -1.0, 0.02))

    def test_the_word_salad_text_by_hand(self):
        salad = recorded("She study")
        self.assertEqual(gs.llm_guard_score(salad), 0.81)         # 0.806041
        self.assertEqual(gs.llm_guard_rule([salad]), (True, -0.2, 0.81))   # -0.16 / 0.97
        self.assertEqual(gs.llm_guard_rule([salad], scanner="output"),
                         (False, 0.4, 0.81))                      # 0.11 / 0.3
        self.assertFalse(gs.guardrails_rule([salad]).passed)
        self.assertAlmostEqual(gs.gibberish_penalty(salad), -0.952363, places=12)


class InputTests(unittest.TestCase):

    def test_softmax_of_equal_logits_is_a_quarter_each(self):
        self.assertEqual(gs.softmax([0.0, 0.0, 0.0, 0.0]), FOUR_WAY)
        self.assertEqual(gs.softmax([7.5, 7.5, 7.5, 7.5]), FOUR_WAY)

    def test_softmax_hand_case(self):
        # exp of the logits is 1, 2, 4, 1; the sum is 8
        probs = gs.softmax([0.0, math.log(2), math.log(4), 0.0])
        for got, want in zip(probs, (0.125, 0.25, 0.5, 0.125)):
            self.assertAlmostEqual(got, want, places=12)

    def test_softmax_gives_four_probabilities_that_sum_to_one(self):
        rng = random.Random(1)
        for _ in range(200):
            probs = gs.softmax([rng.uniform(-12, 12) for _ in range(4)])
            self.assertEqual(len(probs), 4)
            self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=12)
            self.assertEqual(gs.check_probabilities(probs), probs)

    def test_softmax_keeps_the_order_of_the_logits(self):
        probs = gs.softmax([0.2, 1.7, -2.0, 0.6])
        self.assertEqual(sorted(range(4), key=probs.__getitem__), [2, 0, 3, 1])

    def test_softmax_does_not_overflow(self):
        self.assertEqual(gs.softmax([1000.0, 0.0, 0.0, 0.0]), (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(gs.softmax([-1000.0, -1000.0, -1000.0, -1000.0]), FOUR_WAY)

    def test_softmax_needs_four_finite_logits(self):
        for bad in ([], [0.0], [0.0, 0.0, 0.0], [0.0] * 5,
                    [0.0, float("inf"), 0.0, 0.0], [0.0, NAN, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                gs.softmax(bad)

    def test_check_returns_a_tuple_of_floats(self):
        self.assertEqual(gs.check_probabilities([1, 0, 0, 0]), (1.0, 0.0, 0.0, 0.0))
        self.assertIsInstance(gs.check_probabilities([1, 0, 0, 0])[0], float)

    def test_check_refuses_a_wrong_number_of_values(self):
        for bad in ([], [1.0], [0.5, 0.5], [0.5, 0.25, 0.25], [0.2] * 5):
            with self.assertRaises(ValueError):
                gs.check_probabilities(bad)

    def test_check_refuses_a_value_below_zero(self):
        for bad in ([1.2, -0.2, 0.0, 0.0], [0.5, 0.5, 0.5, -0.5],
                    [-0.005, 1.0, 0.0, 0.005], [NAN, 0.5, 0.25, 0.25]):
            with self.assertRaises(ValueError):
                gs.check_probabilities(bad)

    def test_check_refuses_a_value_above_one_even_when_the_sum_passes(self):
        # the sum 1.005 lies within the tolerance; the value 1.005 does not
        with self.assertRaises(ValueError):
            gs.check_probabilities([1.005, 0.0, 0.0, 0.0])

    def test_check_refuses_a_sum_that_is_not_one(self):
        for bad in ([0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.25, 0.0], [0.0, 0.0, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                gs.check_probabilities(bad)

    def test_check_accepts_values_rounded_to_three_decimals(self):
        self.assertEqual(gs.check_probabilities((0.333, 0.333, 0.333, 0.0)),
                         (0.333, 0.333, 0.333, 0.0))

    def test_the_sum_may_be_off_by_up_to_one_hundredth(self):
        for good in ((0.991, 0.0, 0.0, 0.0),          # 0.009 under
                     (0.99, 0.0, 0.0, 0.0),           # 0.01 under
                     (0.33, 0.33, 0.33, 0.0),         # 0.01 under, after binary rounding
                     (0.2525, 0.2525, 0.2525, 0.2525),   # 0.01 over
                     (0.34, 0.33, 0.33, 0.01)):       # 0.01 over
            self.assertEqual(gs.check_probabilities(good), good)
        for bad in ((0.989, 0.0, 0.0, 0.0),           # 0.011 under
                    (0.253, 0.253, 0.253, 0.253)):    # 0.012 over
            with self.assertRaises(ValueError):
                gs.check_probabilities(bad)
        self.assertEqual(gs.SUM_TOLERANCE, 0.01)

    def test_text_bytes_and_booleans_are_refused(self):
        for bad in ("1000", "0123", b"1000", bytearray(b"text"),
                    [True, False, False, False], ["1", "0", "0", "0"],
                    [b"1", 0.0, 0.0, 0.0], {"clean": 1.0, "noise": 0.0}):
            with self.assertRaises(TypeError):
                gs.check_probabilities(bad)
            with self.assertRaises(TypeError):
                gs.softmax(bad)
        with self.assertRaises(TypeError):
            gs.clean_probability("1000")
        with self.assertRaises(TypeError):
            gs.llm_guard_rule(["1000"])

    def test_logits_passed_by_mistake_are_refused_everywhere(self):
        logits = [2.0, -1.0, 0.3, 0.1]
        for function in (gs.clean_probability, gs.gibberish_probability,
                         gs.gibberish_penalty, gs.top_label, gs.is_not_clean,
                         gs.label_rank, gs.llm_guard_score,
                         gs.guardrails_is_gibberish):
            with self.assertRaises(ValueError):
                function(logits)
        with self.assertRaises(ValueError):
            gs.llm_guard_rule([logits])
        with self.assertRaises(ValueError):
            gs.guardrails_rule([logits])

    def test_logits_that_look_like_probabilities_are_not_caught(self):
        # the docstring of check_probabilities says so
        self.assertEqual(gs.check_probabilities([0.4, 0.3, 0.2, 0.1]), WEAK_CLEAN)

    def test_a_bare_vector_where_a_list_of_vectors_belongs_gets_a_hint(self):
        for call in (lambda: gs.llm_guard_rule(A),
                     lambda: gs.guardrails_rule(A),
                     lambda: gs.guardrails_rule(A, validation_method="full"),
                     lambda: gs.mean_clean_probability(A),
                     lambda: gs.share_not_clean(A),
                     lambda: gs.label_share(A, "noise"),
                     lambda: gs.mean_label_rank(A)):
            with self.assertRaisesRegex(ValueError, r"wrap it in a list: \[probs\]"):
                call()
        with self.assertRaises(TypeError):
            gs.mean_clean_probability("0.5")
        with self.assertRaises(TypeError):
            gs.llm_guard_rule({"clean": 1.0})


class FromLabelScoresTests(unittest.TestCase):

    SCORES = {"clean": 0.5, "mild gibberish": 0.25, "noise": 0.125, "word salad": 0.125}

    def items(self, scores=None):
        scores = self.SCORES if scores is None else scores
        return [{"label": label, "score": score} for label, score in scores.items()]

    def test_a_mapping_and_a_list_of_items_give_the_id_order(self):
        self.assertEqual(gs.from_label_scores(self.SCORES), EXACT)
        self.assertEqual(gs.from_label_scores(self.items()), EXACT)
        self.assertEqual(gs.from_label_scores(iter(self.items())), EXACT)

    def test_the_order_of_the_items_does_not_matter(self):
        shuffled = {"word salad": 0.4, "clean": 0.1, "noise": 0.3, "mild gibberish": 0.2}
        self.assertEqual(gs.from_label_scores(shuffled), SALAD)
        self.assertEqual(gs.from_label_scores(self.items(shuffled)), SALAD)
        self.assertEqual(gs.top_label(gs.from_label_scores(shuffled)).label, "word salad")

    def test_extra_keys_in_an_item_are_ignored(self):
        items = [dict(item, rank=position) for position, item in enumerate(self.items())]
        self.assertEqual(gs.from_label_scores(items), EXACT)

    def test_a_missing_label_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no score for: noise"):
            gs.from_label_scores({"clean": 0.5, "mild gibberish": 0.25, "word salad": 0.25})
        with self.assertRaises(ValueError):
            gs.from_label_scores(self.items()[:3])
        with self.assertRaises(ValueError):
            gs.from_label_scores([])

    def test_the_default_output_of_the_pipeline_is_refused(self):
        # with default arguments the pipeline returns the top label alone
        with self.assertRaisesRegex(ValueError, "top_k=None"):
            gs.from_label_scores([{"label": "clean", "score": 0.9}])

    def test_an_unknown_label_is_refused(self):
        for label in ("gibberish", "LABEL_0", "Clean", "word_salad", 0, None):
            scores = dict(self.SCORES)
            del scores["clean"]
            scores[label] = 0.5
            with self.assertRaisesRegex(ValueError, "unknown label"):
                gs.from_label_scores(scores)
            with self.assertRaisesRegex(ValueError, "unknown label"):
                gs.from_label_scores(self.items(scores))

    def test_a_repeated_label_is_refused(self):
        items = self.items() + [{"label": "noise", "score": 0.125}]
        with self.assertRaisesRegex(ValueError, "given twice"):
            gs.from_label_scores(items)
        four = self.items()[:3] + [{"label": "clean", "score": 0.125}]
        with self.assertRaisesRegex(ValueError, "given twice"):
            gs.from_label_scores(four)

    def test_items_of_another_shape_are_refused(self):
        for bad in ([{"label": "clean"}] * 4, [("clean", 0.5)] * 4, [0.5, 0.25, 0.125, 0.125],
                    [self.items(), self.items()]):     # the output for two texts
            with self.assertRaises(ValueError):
                gs.from_label_scores(bad)
        with self.assertRaises(TypeError):
            gs.from_label_scores("clean")

    def test_the_scores_are_checked_like_any_probabilities(self):
        with self.assertRaises(ValueError):       # logits
            gs.from_label_scores({"clean": 2.0, "mild gibberish": -1.0, "noise": 0.3,
                                  "word salad": 0.1})
        with self.assertRaises(ValueError):       # sum of 0.5
            gs.from_label_scores({"clean": 0.2, "mild gibberish": 0.1, "noise": 0.1,
                                  "word salad": 0.1})
        with self.assertRaises(TypeError):
            gs.from_label_scores({"clean": "0.5", "mild gibberish": 0.25, "noise": 0.125,
                                  "word salad": 0.125})


class CleanProbabilityTests(unittest.TestCase):

    def test_hand_cases(self):
        self.assertEqual(gs.clean_probability(A), 0.135)
        self.assertEqual(gs.clean_probability(B), 0.037)
        self.assertEqual(gs.clean_probability(C), 0.714)
        self.assertEqual(gs.clean_probability(EXACT), 0.5)

    def test_it_is_the_first_value_whatever_the_top_label(self):
        self.assertEqual(gs.clean_probability(NOISE), 0.1)
        self.assertEqual(gs.clean_probability((0.0, 0.0, 0.0, 1.0)), 0.0)
        self.assertEqual(gs.clean_probability((1.0, 0.0, 0.0, 0.0)), 1.0)

    def test_mean_hand_cases(self):
        # (0.5 + 0.25) / 2
        self.assertEqual(gs.mean_clean_probability([EXACT, FOUR_WAY]), 0.375)
        # (0.135 + 0.037 + 0.714) / 3 = 0.886 / 3
        self.assertAlmostEqual(gs.mean_clean_probability([A, B, C]), 0.886 / 3, places=12)

    def test_mean_of_one_text_is_its_value(self):
        self.assertEqual(gs.mean_clean_probability([C]), 0.714)

    def test_mean_of_no_texts_is_refused(self):
        with self.assertRaises(ValueError):
            gs.mean_clean_probability([])


class GibberishProbabilityTests(unittest.TestCase):

    def test_hand_cases(self):
        self.assertEqual(gs.gibberish_probability(EXACT), 0.5)
        self.assertEqual(gs.gibberish_penalty(EXACT), -0.5)
        self.assertEqual(gs.gibberish_probability(NOISE), 0.9)
        self.assertAlmostEqual(gs.gibberish_penalty(NOISE), -0.9, places=12)

    def test_ends_of_the_range(self):
        self.assertEqual(gs.gibberish_probability((1.0, 0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(gs.gibberish_penalty((1.0, 0.0, 0.0, 0.0)), 0.0)
        self.assertEqual(gs.gibberish_probability((0.0, 0.0, 0.0, 1.0)), 1.0)
        self.assertEqual(gs.gibberish_penalty((0.0, 0.0, 0.0, 1.0)), -1.0)

    def test_the_three_gibberish_labels_count_alike(self):
        for vector in ((0.5, 0.5, 0.0, 0.0), (0.5, 0.0, 0.5, 0.0), (0.5, 0.0, 0.0, 0.5)):
            self.assertEqual(gs.gibberish_probability(vector), 0.5)
            self.assertEqual(gs.gibberish_penalty(vector), -0.5)

    def test_on_rounded_input_the_penalty_is_the_sum_and_not_clean_minus_one(self):
        rounded = (0.333, 0.333, 0.333, 0.0)       # sums to 0.999
        self.assertEqual(gs.gibberish_penalty(rounded), -0.666)
        self.assertEqual(gs.gibberish_probability(rounded), 0.667)
        self.assertNotEqual(gs.gibberish_penalty(rounded),
                            gs.clean_probability(rounded) - 1)

    def test_on_rounded_input_the_penalty_can_pass_minus_one(self):
        over = (0.0, 0.34, 0.34, 0.33)             # sums to 1.01, within the tolerance
        self.assertAlmostEqual(gs.gibberish_penalty(over), -1.01, places=12)
        self.assertLess(gs.gibberish_penalty(over), -1.0)
        self.assertEqual(gs.gibberish_probability(over), 1.0)


class TopLabelTests(unittest.TestCase):

    def test_each_label_on_top(self):
        self.assertEqual(gs.top_label(C), ("clean", 0.714))
        self.assertEqual(gs.top_label(A), ("mild gibberish", 0.631))
        self.assertEqual(gs.top_label(NOISE), ("noise", 0.6))
        self.assertEqual(gs.top_label(SALAD), ("word salad", 0.4))

    def test_result_has_named_fields(self):
        top = gs.top_label(A)
        self.assertEqual(top.label, "mild gibberish")
        self.assertEqual(top.probability, 0.631)

    def test_a_tie_goes_to_the_lowest_label_id(self):
        self.assertEqual(gs.top_label((0.5, 0.5, 0.0, 0.0)).label, "clean")
        self.assertEqual(gs.top_label((0.0, 0.5, 0.5, 0.0)).label, "mild gibberish")
        self.assertEqual(gs.top_label((0.0, 0.0, 0.5, 0.5)).label, "noise")
        self.assertEqual(gs.top_label((0.4, 0.1, 0.1, 0.4)).label, "clean")
        self.assertEqual(gs.top_label(FOUR_WAY), ("clean", 0.25))

    def test_flag(self):
        for vector in (A, B, NOISE, SALAD):
            self.assertTrue(gs.is_not_clean(vector))
        for vector in (C, EXACT, WEAK_CLEAN, FOUR_WAY):
            self.assertFalse(gs.is_not_clean(vector))

    def test_share_not_clean(self):
        self.assertAlmostEqual(gs.share_not_clean([A, B, C]), 2 / 3, places=12)
        self.assertEqual(gs.share_not_clean([A, B, C, EXACT]), 0.5)
        self.assertEqual(gs.share_not_clean([C, EXACT]), 0.0)
        self.assertEqual(gs.share_not_clean([A, NOISE, SALAD]), 1.0)

    def test_share_of_one_text(self):
        self.assertEqual(gs.share_not_clean([A]), 1.0)
        self.assertEqual(gs.share_not_clean([C]), 0.0)

    def test_label_share(self):
        texts = [A, B, C, NOISE]
        self.assertEqual(gs.label_share(texts, "mild gibberish"), 0.5)
        self.assertEqual(gs.label_share(texts, "clean"), 0.25)
        self.assertEqual(gs.label_share(texts, "noise"), 0.25)
        self.assertEqual(gs.label_share(texts, "word salad"), 0.0)

    def test_label_shares_sum_to_one_and_match_the_flag(self):
        texts = exact_vectors(50, seed=2)
        shares = [gs.label_share(texts, label) for label in gs.LABELS]
        self.assertAlmostEqual(sum(shares), 1.0, places=12)
        self.assertAlmostEqual(gs.share_not_clean(texts), 1.0 - shares[0], places=12)

    def test_shares_of_no_texts_and_unknown_labels_are_refused(self):
        with self.assertRaises(ValueError):
            gs.share_not_clean([])
        with self.assertRaises(ValueError):
            gs.label_share([], "noise")
        with self.assertRaises(ValueError):
            gs.label_share([A], "gibberish")


class LabelRankTests(unittest.TestCase):

    def test_rank_of_each_label(self):
        self.assertEqual(gs.label_rank(NOISE), 0)
        self.assertEqual(gs.label_rank(SALAD), 1)
        self.assertEqual(gs.label_rank(A), 2)
        self.assertEqual(gs.label_rank(C), 3)

    def test_rank_ignores_the_probability(self):
        self.assertEqual(gs.label_rank(A), gs.label_rank(B))
        self.assertEqual(gs.label_rank(C), gs.label_rank(WEAK_CLEAN))

    def test_a_tie_between_noise_and_word_salad_ranks_as_noise(self):
        self.assertEqual(gs.label_rank((0.0, 0.0, 0.5, 0.5)), 0)

    def test_plain_mean(self):
        # (0 + 1 + 2 + 3) / 4
        self.assertEqual(gs.mean_label_rank([NOISE, SALAD, A, C]), 1.5)
        # (2 + 2 + 3) / 3
        self.assertAlmostEqual(gs.mean_label_rank([A, B, C]), 7 / 3, places=12)
        self.assertEqual(gs.mean_label_rank([C]), 3.0)

    def test_the_mean_does_not_weigh_by_the_probability(self):
        # clean with 0.5 and clean with 1.0 both count 3
        self.assertEqual(gs.mean_label_rank([EXACT, (1.0, 0.0, 0.0, 0.0)]), 3.0)

    def test_plain_mean_of_no_units_is_refused(self):
        with self.assertRaises(ValueError):
            gs.mean_label_rank([])


class IterableTests(unittest.TestCase):
    """Every function over several texts reads its input once, so a generator works."""

    def test_a_generator_gives_what_a_list_gives(self):
        texts = [A, B, C, NOISE, SALAD, EXACT]
        cases = (
            (gs.mean_clean_probability, {}),
            (gs.share_not_clean, {}),
            (gs.label_share, {"label": "mild gibberish"}),
            (gs.mean_label_rank, {}),
            (gs.llm_guard_rule, {"match_type": "sentence"}),
            (gs.llm_guard_rule, {"match_type": "sentence", "scanner": "output"}),
            (gs.guardrails_rule, {}),
        )
        for function, options in cases:
            from_list = function(texts, **options)
            self.assertEqual(function((v for v in texts), **options), from_list)
            self.assertEqual(function(iter(tuple(texts)), **options), from_list)

    def test_values_by_hand_from_generators(self):
        self.assertEqual(gs.mean_clean_probability(v for v in (EXACT, FOUR_WAY)), 0.375)
        self.assertEqual(gs.share_not_clean(v for v in (A, C)), 0.5)
        self.assertEqual(gs.label_share((v for v in (A, C)), "clean"), 0.5)
        self.assertEqual(gs.mean_label_rank(v for v in (NOISE, C)), 1.5)
        self.assertEqual(gs.llm_guard_rule((v for v in (C, B)), match_type="sentence"),
                         (True, 0.0, 0.96))
        self.assertEqual(gs.guardrails_rule(v for v in (C, A)), (False, (1,)))
        self.assertEqual(gs.guardrails_rule((v for v in (A,)), validation_method="full"),
                         (False, (0,)))

    def test_an_empty_generator_is_no_texts(self):
        with self.assertRaises(ValueError):
            gs.mean_clean_probability(v for v in ())
        self.assertEqual(gs.llm_guard_rule(v for v in ()), (True, -1.0, None))
        self.assertEqual(gs.guardrails_rule(v for v in ()), (True, ()))


class LlmGuardScoreTests(unittest.TestCase):

    def test_hand_cases(self):
        self.assertEqual(gs.llm_guard_score(A), 0.63)   # mild gibberish on top: 0.631
        self.assertEqual(gs.llm_guard_score(B), 0.96)   # mild gibberish on top: 0.960
        self.assertEqual(gs.llm_guard_score(C), 0.29)   # clean on top: 1 - 0.714 = 0.286
        self.assertEqual(gs.llm_guard_score(EXACT), 0.5)

    def test_score_is_not_the_summed_gibberish_probability(self):
        # noise on top with 0.6: the score is 0.6, the three labels sum to 0.9
        self.assertEqual(gs.llm_guard_score(NOISE), 0.6)
        self.assertEqual(gs.gibberish_probability(NOISE), 0.9)

    def test_score_is_rounded_to_two_decimals(self):
        self.assertEqual(gs.llm_guard_score(ON_THRESHOLD), 0.97)
        self.assertEqual(gs.llm_guard_score(OVER_THRESHOLD), 0.98)

    def test_rounding_works_on_the_binary_value(self):
        # 0.975 as a float lies just below 0.975, so it rounds down
        self.assertEqual(gs.llm_guard_score((0.025, 0.975, 0.0, 0.0)), 0.97)

    def test_a_single_precision_value_can_round_the_other_way(self):
        # 0.975 held in single precision is 0.9750000238418579: it rounds up
        single = 0.9750000238418579
        self.assertEqual(gs.llm_guard_score((1 - single, single, 0.0, 0.0)), 0.98)
        self.assertTrue(gs.llm_guard_rule([(0.025, 0.975, 0.0, 0.0)]).is_valid)
        self.assertFalse(gs.llm_guard_rule([(1 - single, single, 0.0, 0.0)]).is_valid)

    def test_an_exact_half_rounds_to_the_even_digit(self):
        # these three are exact in binary, so round() meets a true tie
        self.assertEqual(gs.llm_guard_score((0.375, 0.625, 0.0, 0.0)), 0.62)
        self.assertEqual(gs.llm_guard_score((0.625, 0.375, 0.0, 0.0)), 0.38)
        self.assertEqual(gs.llm_guard_score((0.875, 0.125, 0.0, 0.0)), 0.12)

    def test_with_clean_on_top_the_score_is_one_minus_clean(self):
        for vector in exact_vectors(300, seed=4):
            if gs.top_label(vector).label == "clean":
                self.assertEqual(gs.llm_guard_score(vector),
                                 round(gs.gibberish_probability(vector), 2))

    def test_with_clean_on_top_the_score_is_at_most_three_quarters(self):
        self.assertEqual(gs.llm_guard_score(FOUR_WAY), 0.75)
        for vector in exact_vectors(300, seed=5):
            if gs.top_label(vector).label == "clean":
                self.assertLessEqual(gs.llm_guard_score(vector), 0.75)

    def test_with_a_gibberish_label_on_top_the_score_is_its_probability(self):
        self.assertEqual(gs.llm_guard_score(SALAD), 0.4)
        self.assertEqual(gs.llm_guard_score((0.0, 0.0, 0.0, 1.0)), 1.0)
        self.assertEqual(gs.llm_guard_score((1.0, 0.0, 0.0, 0.0)), 0.0)


class LlmGuardRiskScoreTests(unittest.TestCase):

    def test_hand_cases_below_the_threshold(self):
        self.assertEqual(gs.llm_guard_risk_score(0.63, 0.97), -0.4)   # -0.34 / 0.97
        self.assertEqual(gs.llm_guard_risk_score(0.63, 0.7), -0.1)    # -0.07 / 0.7
        self.assertEqual(gs.llm_guard_risk_score(0.29, 0.97), -0.7)   # -0.68 / 0.97
        self.assertEqual(gs.llm_guard_risk_score(0.29, 0.7), -0.6)    # -0.41 / 0.7

    def test_hand_cases_above_the_threshold(self):
        self.assertEqual(gs.llm_guard_risk_score(0.96, 0.7), 0.9)     # 0.26 / 0.3
        self.assertEqual(gs.llm_guard_risk_score(0.98, 0.97), 0.3)    # 0.01 / 0.03
        self.assertEqual(gs.llm_guard_risk_score(0.75, 0.7), 0.2)     # 0.05 / 0.3
        self.assertEqual(gs.llm_guard_risk_score(0.71, 0.7), 0.0)     # 0.01 / 0.3

    def test_an_exact_half_rounds_to_the_even_digit(self):
        self.assertEqual(gs.llm_guard_risk_score(0.75, 1.0), -0.2)    # -0.25 exactly
        self.assertEqual(gs.llm_guard_risk_score(0.625, 0.5), 0.2)    # 0.25 exactly

    def test_just_below_the_threshold_gives_minus_zero(self):
        risk = gs.llm_guard_risk_score(0.96, 0.97)                    # -0.01 / 0.97
        self.assertEqual(risk, 0.0)
        self.assertEqual(math.copysign(1.0, risk), -1.0)

    def test_ends_and_the_threshold_itself(self):
        self.assertEqual(gs.llm_guard_risk_score(0.0, 0.97), -1.0)
        self.assertEqual(gs.llm_guard_risk_score(1.0, 0.97), 1.0)
        self.assertEqual(gs.llm_guard_risk_score(0.97, 0.97), 0.0)
        self.assertEqual(gs.llm_guard_risk_score(0.7, 0.7), 0.0)

    def test_result_is_kept_within_minus_one_and_one(self):
        self.assertEqual(gs.llm_guard_risk_score(2.0, 0.5), 1.0)      # 1.5 / 0.5 = 3
        self.assertEqual(gs.llm_guard_risk_score(-1.0, 0.5), -1.0)    # -1.5 / 0.5 = -3
        self.assertEqual(gs.llm_guard_risk_score(float("inf"), 0.97), 1.0)
        self.assertEqual(gs.llm_guard_risk_score(-float("inf"), 0.97), -1.0)

    def test_result_is_a_float(self):
        for score, threshold in ((2.0, 0.5), (-1.0, 0.5), (0.63, 0.97), (1, 1)):
            self.assertIs(type(gs.llm_guard_risk_score(score, threshold)), float)

    def test_nan_stays_nan_as_in_the_tool(self):
        self.assertTrue(math.isnan(gs.llm_guard_risk_score(0.63, NAN)))
        self.assertTrue(math.isnan(gs.llm_guard_risk_score(NAN, 0.97)))
        self.assertTrue(math.isnan(gs.llm_guard_risk_score(NAN, NAN)))

    def test_an_infinite_threshold_gives_nan_whatever_the_score(self):
        inf = float("inf")
        for threshold in (inf, -inf):
            for score in (0.63, 0.0, 1.0, inf, -inf, NAN):
                self.assertTrue(math.isnan(gs.llm_guard_risk_score(score, threshold)),
                                (score, threshold))

    def test_a_zero_denominator_divides_by_zero_as_in_the_tool(self):
        for score, threshold in ((0.0, 0.0), (-0.5, 0.0), (1.2, 1.0), (NAN, 0.0)):
            with self.assertRaises(ZeroDivisionError):
                gs.llm_guard_risk_score(score, threshold)
        self.assertEqual(gs.llm_guard_risk_score(0.5, 0.0), 0.5)      # 0.5 / (1 - 0)
        self.assertEqual(gs.llm_guard_risk_score(1.0, 1.0), 0.0)      # 0 / 1
        self.assertTrue(math.isnan(gs.llm_guard_risk_score(NAN, 1.0)))

    def test_the_threshold_is_used_as_given(self):
        self.assertEqual(gs.llm_guard_risk_score(0.63, Fraction(97, 100)), -0.4)
        self.assertEqual(gs.llm_guard_risk_score(0.5, 1), -0.5)       # an integer
        with self.assertRaises(TypeError):
            gs.llm_guard_risk_score(0.63, Decimal("0.97"))


class LlmGuardRuleTests(unittest.TestCase):

    def test_defaults_are_the_prompt_scanner_on_the_whole_text(self):
        self.assertEqual(gs.llm_guard_rule([B]),
                         gs.llm_guard_rule([B], scanner="prompt", threshold=0.97,
                                           match_type="full"))
        self.assertEqual(gs.llm_guard_rule([B], scanner="output"),
                         gs.llm_guard_rule([B], threshold=0.7))

    def test_result_has_named_fields(self):
        result = gs.llm_guard_rule([B], scanner="output")
        self.assertIs(result.is_valid, False)
        self.assertEqual(result.risk_score, 0.9)
        self.assertEqual(result.score, 0.96)

    def test_a_score_that_rounds_onto_the_threshold_is_valid(self):
        # 0.974 is above 0.97, but the scanner compares the rounded score 0.97
        self.assertEqual(gs.llm_guard_rule([ON_THRESHOLD]), (True, 0.0, 0.97))
        self.assertEqual(gs.llm_guard_rule([OVER_THRESHOLD]), (False, 0.3, 0.98))

    def test_the_output_threshold_itself_is_valid(self):
        on_it = (0.3, 0.25, 0.25, 0.2)        # clean on top: 1 - 0.3 = 0.7
        self.assertEqual(gs.llm_guard_rule([on_it], scanner="output"), (True, 0.0, 0.7))

    def test_a_clean_top_label_can_be_flagged_as_an_output(self):
        weak = (0.29, 0.25, 0.25, 0.21)       # clean on top: 1 - 0.29 = 0.71
        self.assertEqual(gs.top_label(weak).label, "clean")
        self.assertEqual(gs.llm_guard_rule([weak], scanner="output"), (False, 0.0, 0.71))
        self.assertEqual(gs.llm_guard_rule([weak]), (True, -0.3, 0.71))

    def test_a_four_way_tie(self):
        # the tie goes to clean, so the score is 1 - 0.25
        self.assertEqual(gs.llm_guard_rule([FOUR_WAY]), (True, -0.2, 0.75))
        self.assertEqual(gs.llm_guard_rule([FOUR_WAY], scanner="output"), (False, 0.2, 0.75))

    def test_a_clean_top_label_is_never_flagged_as_a_prompt(self):
        for vector in exact_vectors(300, seed=6):
            if gs.top_label(vector).label == "clean":
                self.assertTrue(gs.llm_guard_rule([vector]).is_valid)

    def test_threshold_replaces_the_default(self):
        self.assertEqual(gs.llm_guard_rule([B], threshold=0.5), (False, 0.9, 0.96))
        self.assertEqual(gs.llm_guard_rule([B], scanner="output", threshold=0.97),
                         gs.llm_guard_rule([B]))

    def test_a_higher_threshold_flags_less(self):
        self.assertFalse(gs.llm_guard_rule([B], threshold=0.95).is_valid)
        self.assertTrue(gs.llm_guard_rule([B], threshold=0.96).is_valid)   # equal: valid
        self.assertTrue(gs.llm_guard_rule([B], threshold=0.97).is_valid)

    def test_the_api_settings_pass_what_the_output_default_flags(self):
        self.assertFalse(gs.llm_guard_rule([B], scanner="output").is_valid)
        api = gs.LLM_GUARD_API_THRESHOLDS["output"]
        self.assertTrue(gs.llm_guard_rule([B], scanner="output", threshold=api).is_valid)

    def test_sentence_mode_takes_the_highest_score(self):
        for units in ([C, A, B], [B, A, C], [A, B, C]):
            self.assertEqual(gs.llm_guard_rule(units, match_type="sentence"),
                             (True, 0.0, 0.96))
            self.assertEqual(gs.llm_guard_rule(units, scanner="output",
                                               match_type="sentence"),
                             (False, 0.9, 0.96))
        self.assertEqual(gs.llm_guard_rule([C, A], scanner="output", match_type="sentence"),
                         (True, -0.1, 0.63))

    def test_sentence_mode_does_not_stop_at_the_first_unit_over_the_threshold(self):
        first = (0.1, 0.8, 0.05, 0.05)        # 0.8 is over 0.7 already
        for units in ([first, B], [B, first]):
            self.assertEqual(gs.llm_guard_rule(units, scanner="output",
                                               match_type="sentence"),
                             (False, 0.9, 0.96))

    def test_sentence_mode_with_one_unit_equals_full_mode(self):
        for vector in (A, B, C, FOUR_WAY):
            self.assertEqual(gs.llm_guard_rule([vector], match_type="sentence"),
                             gs.llm_guard_rule([vector]))

    def test_full_mode_takes_one_unit_only(self):
        with self.assertRaises(ValueError):
            gs.llm_guard_rule([A, B])

    def test_blank_text_is_valid_with_risk_minus_one(self):
        for scanner in ("prompt", "output"):
            for match_type in ("full", "sentence"):
                result = gs.llm_guard_rule([], scanner=scanner, match_type=match_type)
                self.assertEqual(result, (True, -1.0, None))

    def test_unknown_settings_are_refused(self):
        with self.assertRaises(ValueError):
            gs.llm_guard_rule([A], scanner="input")
        with self.assertRaises(ValueError):
            gs.llm_guard_rule([A], match_type="paragraph")

    def test_a_nan_threshold_gives_valid_with_a_nan_risk_as_in_the_tool(self):
        result = gs.llm_guard_rule([A], threshold=NAN)
        self.assertIs(result.is_valid, True)
        self.assertTrue(math.isnan(result.risk_score))
        self.assertEqual(result.score, 0.63)

    def test_a_threshold_of_zero_with_a_score_of_zero_divides_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            gs.llm_guard_rule([(1.0, 0.0, 0.0, 0.0)], threshold=0.0)
        self.assertEqual(gs.llm_guard_rule([B], threshold=0.0), (False, 1.0, 0.96))
        self.assertEqual(gs.llm_guard_rule([], threshold=0.0), (True, -1.0, None))

    def test_a_decimal_threshold_fails_in_the_risk_score_as_in_the_tool(self):
        with self.assertRaises(TypeError):
            gs.llm_guard_rule([A], threshold=Decimal("0.97"))
        self.assertEqual(gs.llm_guard_rule([A], threshold=Fraction(97, 100)),
                         (True, -0.4, 0.63))


class GuardrailsTests(unittest.TestCase):

    def test_units_by_hand(self):
        self.assertTrue(gs.guardrails_is_gibberish(A))        # top label mild gibberish
        self.assertTrue(gs.guardrails_is_gibberish(B))
        self.assertTrue(gs.guardrails_is_gibberish(NOISE))
        self.assertFalse(gs.guardrails_is_gibberish(C))       # clean, 0.714 > 0.5
        self.assertFalse(gs.guardrails_is_gibberish((0.51, 0.49, 0.0, 0.0)))

    def test_a_clean_top_label_below_the_threshold_is_gibberish(self):
        self.assertEqual(gs.top_label(WEAK_CLEAN), ("clean", 0.4))
        self.assertTrue(gs.guardrails_is_gibberish(WEAK_CLEAN))
        self.assertTrue(gs.guardrails_is_gibberish(FOUR_WAY))

    def test_a_clean_top_label_on_the_threshold_is_gibberish(self):
        self.assertTrue(gs.guardrails_is_gibberish((0.5, 0.5, 0.0, 0.0)))
        self.assertTrue(gs.guardrails_is_gibberish(EXACT))    # clean with exactly 0.5
        self.assertFalse(gs.guardrails_is_gibberish(EXACT, threshold=0.49))

    def test_the_probability_is_not_rounded_before_the_comparison(self):
        # 0.504 is above 0.5; rounded to two decimals it would sit on it
        self.assertFalse(gs.guardrails_is_gibberish((0.504, 0.496, 0.0, 0.0)))
        self.assertFalse(gs.guardrails_is_gibberish((0.5001, 0.4999, 0.0, 0.0)))
        # 0.4955 is below 0.496; rounded to two decimals it would pass it
        self.assertTrue(gs.guardrails_is_gibberish((0.4955, 0.2545, 0.25, 0.0),
                                                   threshold=0.496))

    def test_a_higher_threshold_flags_more(self):
        self.assertFalse(gs.guardrails_is_gibberish(C, threshold=0.7))
        self.assertTrue(gs.guardrails_is_gibberish(C, threshold=0.75))
        self.assertTrue(gs.guardrails_is_gibberish((1.0, 0.0, 0.0, 0.0), threshold=1.0))

    def test_the_threshold_does_not_rescue_a_gibberish_top_label(self):
        self.assertTrue(gs.guardrails_is_gibberish(A, threshold=0.0))
        self.assertFalse(gs.guardrails_is_gibberish(WEAK_CLEAN, threshold=0.0))

    def test_the_threshold_is_turned_into_a_float_as_in_the_tool(self):
        self.assertFalse(gs.guardrails_is_gibberish(C, threshold=Decimal("0.5")))
        self.assertTrue(gs.guardrails_is_gibberish(C, threshold="0.75"))
        self.assertEqual(gs.guardrails_rule([C, A], threshold=Decimal("0.5")),
                         (False, (1,)))

    def test_a_threshold_that_is_no_number_is_refused_whatever_the_units(self):
        # the tool turns the threshold into a float when the validator is made,
        # so before it sees a text: no text, a gibberish top label, a clean one
        for units in ([], [NOISE], [C], [NOISE, C]):
            with self.assertRaises(ValueError):
                gs.guardrails_rule(units, threshold="bad")
            with self.assertRaises(TypeError):
                gs.guardrails_rule(units, threshold=None)
        for vector in (NOISE, C):
            with self.assertRaises(ValueError):
                gs.guardrails_is_gibberish(vector, threshold="bad")
            with self.assertRaises(TypeError):
                gs.guardrails_is_gibberish(vector, threshold=None)
            with self.assertRaises(ValueError):
                gs.guardrails_rule([vector], threshold="bad", validation_method="full")

    def test_the_threshold_is_turned_into_a_float_before_the_method_is_checked(self):
        with self.assertRaises(TypeError):        # not the ValueError of the method
            gs.guardrails_rule([C], threshold=None, validation_method="paragraph")

    def test_the_default_threshold_is_one_half_in_both_functions(self):
        just_over = (0.55, 0.45, 0.0, 0.0)        # clean on top with 0.55
        just_under = (0.45, 0.35, 0.2, 0.0)       # clean on top with 0.45
        self.assertFalse(gs.guardrails_is_gibberish(just_over))
        self.assertTrue(gs.guardrails_is_gibberish(just_under))
        self.assertEqual(gs.guardrails_rule([just_over]), (True, ()))
        self.assertEqual(gs.guardrails_rule([just_under]), (False, (0,)))
        self.assertEqual(gs.guardrails_rule([just_over], validation_method="full"),
                         (True, ()))
        self.assertEqual(gs.guardrails_rule([just_under], validation_method="full"),
                         (False, (0,)))

    def test_defaults_are_sentence_mode_at_one_half(self):
        self.assertEqual(gs.guardrails_rule([C, A]),
                         gs.guardrails_rule([C, A], threshold=0.5,
                                            validation_method="sentence"))
        self.assertEqual(gs.guardrails_rule([EXACT]), (False, (0,)))   # 0.5 is not above 0.5

    def test_sentence_mode(self):
        self.assertEqual(gs.guardrails_rule([C]), (True, ()))
        self.assertEqual(gs.guardrails_rule([C, C, C]), (True, ()))
        self.assertEqual(gs.guardrails_rule([C, A, C, B]), (False, (1, 3)))
        self.assertEqual(gs.guardrails_rule([A]), (False, (0,)))

    def test_result_has_named_fields(self):
        result = gs.guardrails_rule([C, A])
        self.assertIs(result.passed, False)
        self.assertEqual(result.failing_units, (1,))

    def test_a_text_with_no_sentence_passes(self):
        self.assertEqual(gs.guardrails_rule([]), (True, ()))

    def test_full_mode(self):
        self.assertEqual(gs.guardrails_rule([C], validation_method="full"), (True, ()))
        self.assertEqual(gs.guardrails_rule([A], validation_method="full"), (False, (0,)))
        self.assertEqual(gs.guardrails_rule([C], threshold=0.75, validation_method="full"),
                         (False, (0,)))

    def test_full_mode_takes_exactly_one_unit(self):
        for units in ([], [C, C]):
            with self.assertRaises(ValueError):
                gs.guardrails_rule(units, validation_method="full")

    def test_an_unknown_method_is_refused(self):
        with self.assertRaises(ValueError):
            gs.guardrails_rule([C], validation_method="paragraph")


class IdentityTests(unittest.TestCase):
    """What the docstrings say holds for probabilities that sum to one exactly."""

    def test_the_fixed_vectors_sum_to_one(self):
        for vector in (A, B, C, EXACT, NOISE, SALAD, WEAK_CLEAN, FOUR_WAY,
                       ON_THRESHOLD, OVER_THRESHOLD):
            self.assertAlmostEqual(sum(gs.check_probabilities(vector)), 1.0, places=12)
        for vector in exact_vectors(200, seed=7):
            self.assertEqual(sum(gs.check_probabilities(vector)), 1.0)

    def test_gibberish_probability_is_the_sum_of_the_three_gibberish_labels(self):
        for vector in exact_vectors(200, seed=8):
            self.assertEqual(gs.gibberish_probability(vector),
                             vector[1] + vector[2] + vector[3])

    def test_penalty_is_clean_probability_minus_one(self):
        for vector in exact_vectors(200, seed=9):
            self.assertEqual(gs.gibberish_penalty(vector), gs.clean_probability(vector) - 1)

    def test_penalty_is_minus_the_gibberish_probability(self):
        for vector in exact_vectors(200, seed=10):
            self.assertEqual(gs.gibberish_penalty(vector), -gs.gibberish_probability(vector))

    def test_the_penalty_lies_between_minus_one_and_zero(self):
        for vector in exact_vectors(200, seed=15):
            self.assertTrue(-1.0 <= gs.gibberish_penalty(vector) <= 0.0)

    def test_the_two_probability_conventions_rank_any_two_texts_alike(self):
        vectors = exact_vectors(60, seed=12) + [EXACT, FOUR_WAY]
        for first in vectors:
            for second in vectors:
                cleaner = gs.clean_probability(first) > gs.clean_probability(second)
                self.assertEqual(
                    cleaner,
                    gs.gibberish_probability(first) < gs.gibberish_probability(second))
                self.assertEqual(
                    cleaner, gs.gibberish_penalty(first) > gs.gibberish_penalty(second))

    def test_the_flag_is_true_exactly_when_the_rank_is_below_three(self):
        for vector in exact_vectors(200, seed=14):
            self.assertEqual(gs.is_not_clean(vector), gs.label_rank(vector) < 3)


class ConventionsGiveOtherVerdictsTests(unittest.TestCase):

    def test_llm_guard_passes_what_guardrails_fails(self):
        self.assertTrue(gs.llm_guard_rule([A]).is_valid)
        self.assertTrue(gs.llm_guard_rule([A], scanner="output").is_valid)
        self.assertFalse(gs.guardrails_rule([A]).passed)

    def test_the_top_label_says_clean_and_guardrails_says_gibberish(self):
        self.assertFalse(gs.is_not_clean(WEAK_CLEAN))
        self.assertEqual(gs.label_rank(WEAK_CLEAN), 3)
        self.assertTrue(gs.guardrails_is_gibberish(WEAK_CLEAN))

    def test_the_two_scanners_of_llm_guard_part_ways_on_one_vector(self):
        self.assertTrue(gs.llm_guard_rule([B], scanner="prompt").is_valid)
        self.assertFalse(gs.llm_guard_rule([B], scanner="output").is_valid)

    def test_the_two_thresholds_point_opposite_ways(self):
        # Guardrails: the threshold is on the clean probability, so raising it fails more
        self.assertTrue(gs.guardrails_rule([C], threshold=0.5).passed)
        self.assertFalse(gs.guardrails_rule([C], threshold=0.75).passed)
        # LLM Guard: the threshold is on the gibberish score, so raising it flags less
        self.assertFalse(gs.llm_guard_rule([B], threshold=0.7).is_valid)
        self.assertTrue(gs.llm_guard_rule([B], threshold=0.97).is_valid)

    def test_the_readme_example(self):
        probs = gs.softmax([0.0, 1.5, -2.2, 0.5])
        self.assertEqual(round(gs.clean_probability(probs), 3), 0.138)
        self.assertEqual(gs.llm_guard_rule([probs]), (True, -0.4, 0.62))
        self.assertEqual(gs.guardrails_rule([probs]), (False, (0,)))
        scores = [{"label": "noise", "score": 0.7}, {"label": "clean", "score": 0.2},
                  {"label": "word salad", "score": 0.06},
                  {"label": "mild gibberish", "score": 0.04}]
        self.assertEqual(gs.from_label_scores(scores), (0.2, 0.04, 0.7, 0.06))
        self.assertEqual(gs.top_label(gs.from_label_scores(scores)).label, "noise")


# tool, use, truncation, max_tokens, and words that the source note must hold
PINNED_LIMITS = (
    ("OpenUnlearning", "TOFU, metric forget_Q_A_gibberish", True, 32,
     ("e9cdb0ec959f21fab66ac97842d821ec663933b1",
      "679dd0d695781d71dd10fcd37be3e7c7041deb51",
      "a730f58c43fba4bdaeea7b007ccbcc43ac1b7b31", "forget_Q_A_gibberish.yaml L11")),
    ("OpenUnlearning", "MUSE, metric forget_gibberish", True, 512,
     ("Same repository and commit", "forget_gibberish.yaml L11")),
    ("AltPO", "answers on the forget set", True, 256,
     ("c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67", "utils.py L104-106")),
    ("Curiosity-driven Red-teaming", "generated test cases", True, 512,
     ("14ae09d708fb05372670abff8d062207a71425b0", "clean_reward.py L17-18")),
    ("LAION llmdq", "an instruction and its answer, example and test settings",
     True, 512,
     ("c05b6a711b9df5bc273e88d450d6defee8906163", "test_config.yaml L18",
      "scorer/base.py L40-41", "default is 1024", "scorer/implementation.py L66")),
    ("LLM Guard", "prompt scanner and output scanner, tag v0.3.16", True, 512,
     ("32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce", "gibberish.py L19-23")),
    ("LLM Guard API", "prompt scanner, settings file at tag v0.3.16", True, 256,
     ("scanners.yml L57-60", "Read, not run", "scanner.py L16, L95-97, L151-153")),
    ("Guardrails AI gibberish_text", "each sentence, or the whole text", False, None,
     ("86aac61c485c49b09e34427a31894e9a09cebed0", "main.py L63-66")),
    ("is-nonsense-mcp", "each text", False, None,
     ("0592762faa5098c2d223cbbf635afb585fb87b60", "main.py L64 and L101")),
    ("Climate NLP toolbox", "each cleaned text of a dataset", True, 512,
     ("9f541fc90ae85c95aeb5862a47456c69c7f2729e", "data_augmentation.py L78-79")),
)


class PinnedValuesTests(unittest.TestCase):
    """Values read at the sources, repeated to catch edits. Not a check of the reading."""

    def test_labels(self):
        self.assertEqual(gs.LABELS, ("clean", "mild gibberish", "noise", "word salad"))
        self.assertEqual(gs.CLEAN, 0)
        self.assertEqual(gs.GIBBERISH_LABELS, ("mild gibberish", "noise", "word salad"))
        self.assertEqual(gs.MODEL_ID, "madhurjindal/autonlp-Gibberish-Detector-492513457")
        for index, label in enumerate(("clean", "mild gibberish", "noise", "word salad")):
            one_hot = [0.0, 0.0, 0.0, 0.0]
            one_hot[index] = 1.0
            self.assertEqual(gs.top_label(one_hot), (label, 1.0))

    def test_label_rank(self):
        self.assertEqual(gs.LABEL_RANK,
                         {"noise": 0, "word salad": 1, "mild gibberish": 2, "clean": 3})

    def test_llm_guard(self):
        self.assertEqual(gs.LLM_GUARD_TAG, "v0.3.16")
        self.assertEqual(gs.LLM_GUARD_COMMIT, "32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce")
        self.assertEqual(gs.LLM_GUARD_THRESHOLDS, {"prompt": 0.97, "output": 0.7})
        self.assertEqual(gs.LLM_GUARD_MATCH_TYPE, "full")
        self.assertEqual(gs.LLM_GUARD_API_THRESHOLDS, {"prompt": 0.97, "output": 0.97})

    def test_guardrails(self):
        self.assertEqual(gs.GUARDRAILS_COMMIT, "86aac61c485c49b09e34427a31894e9a09cebed0")
        self.assertEqual(gs.GUARDRAILS_THRESHOLD, 0.5)
        self.assertEqual(gs.GUARDRAILS_VALIDATION_METHOD, "sentence")

    def test_every_input_limit(self):
        self.assertEqual(gs.MODEL_MAX_TOKENS, 512)
        self.assertEqual([tuple(row[:4]) for row in gs.CLASSIFIER_INPUT_LIMITS],
                         [row[:4] for row in PINNED_LIMITS])
        for row, pinned in zip(gs.CLASSIFIER_INPUT_LIMITS, PINNED_LIMITS):
            for words in pinned[4]:
                self.assertIn(words, row.source, row.tool)

    def test_the_limits_agree_with_each_other(self):
        seen = set()
        for row in gs.CLASSIFIER_INPUT_LIMITS:
            self.assertNotIn((row.tool, row.use), seen)
            seen.add((row.tool, row.use))
            if row.truncation:
                self.assertIsInstance(row.max_tokens, int)
                self.assertLessEqual(row.max_tokens, gs.MODEL_MAX_TOKENS)
            else:
                self.assertIsNone(row.max_tokens)

    def test_the_mappings_are_read_only(self):
        for mapping, key in ((gs.LABEL_RANK, "clean"), (gs.LLM_GUARD_THRESHOLDS, "prompt"),
                             (gs.LLM_GUARD_API_THRESHOLDS, "output")):
            with self.assertRaises(TypeError):
                mapping[key] = 0
            with self.assertRaises(TypeError):
                del mapping[key]
        self.assertTrue(gs.llm_guard_rule([B]).is_valid)      # the default still holds

    def test_every_public_name_exists(self):
        for name in gs.__all__:
            self.assertTrue(hasattr(gs, name), name)
        self.assertEqual(len(set(gs.__all__)), len(gs.__all__))


if __name__ == "__main__":
    unittest.main()
