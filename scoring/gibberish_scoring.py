"""How is the gibberish or fluency score computed? Reference code.

The classifier madhurjindal/autonlp-Gibberish-Detector-492513457 returns four
probabilities for a text. The 61 works that the study lists use six
conventions to turn them into a number or a decision. This file writes each
convention down as small functions, and each of them names the source it
follows. Tools have rules beyond these six: the README names three that are
not covered.

Input. The classifier's output for one text: four probabilities in the label
order of the model's config,

    0 clean, 1 mild gibberish, 2 noise, 3 word salad

They must sum to one.
- If you hold the four logits, pass them through softmax() first.
- If you hold the pipeline's output for top_k=None, pass it through
  from_label_scores() first. That output is sorted by score, highest first,
  so it is not in the order above.
A function over several texts takes a list of such vectors.

Sources. A source is code (repository, file, lines and the full commit) or a
paper's own text (venue and section). Line numbers are those of the file at
that commit. softmax(), from_label_scores() and check_probabilities() only
prepare the input.

What this file does not do. It does not run the model. It does not cut a text
to a token limit or split it into sentences: the tools do that before the
classifier, so the caller must do it the same way (CLASSIFIER_INPUT_LIMITS
lists the limits). It does not reproduce the numbers of any paper.

Standard library only.
"""

from __future__ import annotations

import math
import numbers
from types import MappingProxyType
from typing import Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

__all__ = [
    "MODEL_ID", "LABELS", "CLEAN", "GIBBERISH_LABELS", "LABEL_RANK",
    "SUM_TOLERANCE", "MODEL_MAX_TOKENS", "CLASSIFIER_INPUT_LIMITS",
    "LLM_GUARD_TAG", "LLM_GUARD_COMMIT", "LLM_GUARD_THRESHOLDS",
    "LLM_GUARD_MATCH_TYPE", "LLM_GUARD_API_THRESHOLDS",
    "GUARDRAILS_COMMIT", "GUARDRAILS_THRESHOLD", "GUARDRAILS_VALIDATION_METHOD",
    "softmax", "from_label_scores", "check_probabilities",
    "clean_probability", "mean_clean_probability",
    "gibberish_probability", "gibberish_penalty",
    "top_label", "is_not_clean", "share_not_clean", "label_share",
    "label_rank", "mean_label_rank",
    "llm_guard_score", "llm_guard_risk_score", "llm_guard_rule",
    "guardrails_is_gibberish", "guardrails_rule",
    "TopLabel", "LlmGuardResult", "GuardrailsResult", "InputLimit",
]

Probabilities = Tuple[float, float, float, float]


# ---------------------------------------------------------------- constants

MODEL_ID = "madhurjindal/autonlp-Gibberish-Detector-492513457"

# Label order. Source: the model's config.json on Hugging Face, field
# "id2label". Mind the order: noise is id 2 and word salad is id 3. The same
# file sets "problem_type" to "single_label_classification", so the pipeline
# applies a softmax and the four probabilities sum to one.
LABELS = ("clean", "mild gibberish", "noise", "word salad")
CLEAN = 0
GIBBERISH_LABELS = ("mild gibberish", "noise", "word salad")

# Rank of each label, from noise to clean. Source: "Bias Amplification: Large
# Language Models as Increasingly Biased Media" (IJCNLP-AACL 2025, ACL
# Anthology 2025.ijcnlp-long.8), Section 3.5: "Noise (score 0), Word Salad
# (1), Mild Gibberish (2), or Clean (3)". Read-only, like the two mappings
# of thresholds below.
LABEL_RANK: Mapping[str, int] = MappingProxyType(
    {"noise": 0, "word salad": 1, "mild gibberish": 2, "clean": 3})

# How far the sum of the four probabilities may be from one. The check is
# there to catch logits or a wrong vector. It lets through probabilities
# rounded to three decimals, and any sum that is off by 0.01 or less.
SUM_TOLERANCE = 0.01

# In binary, a sum that is off by 0.01 as typed, such as 0.33 + 0.33 + 0.33,
# lands a hair past the tolerance. This margin lets it through.
_ROUNDING_MARGIN = 1e-9

# The tokenizer's own limit, in tokens. Source: the model's
# tokenizer_config.json on Hugging Face, field "model_max_length". The model
# has as many positions: its config.json, field "max_position_embeddings".
MODEL_MAX_TOKENS = 512

# LLM Guard, Gibberish scanner. Source: protectai/llm-guard at tag v0.3.16
# (commit 32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce). The files were read in
# the repository at that tag. The package files on PyPI were not opened.
#   prompts: llm_guard/input_scanners/gibberish.py L49, "threshold: float = 0.97"
#   outputs: llm_guard/output_scanners/gibberish.py L18, "threshold: float = 0.7"
#   match type: "MatchType.FULL" in both files (L50 and L19)
LLM_GUARD_TAG = "v0.3.16"
LLM_GUARD_COMMIT = "32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce"
LLM_GUARD_THRESHOLDS: Mapping[str, float] = MappingProxyType(
    {"prompt": 0.97, "output": 0.7})
LLM_GUARD_MATCH_TYPE = "full"

# The settings file of the LLM Guard API at the same commit sets 0.97 for
# prompts and for outputs: llm_guard_api/config/scanners.yml L57-60 and
# L128-130.
LLM_GUARD_API_THRESHOLDS: Mapping[str, float] = MappingProxyType(
    {"prompt": 0.97, "output": 0.97})

# Guardrails AI, gibberish_text validator. Source: guardrails-ai/gibberish_text
# at commit 86aac61c485c49b09e34427a31894e9a09cebed0, validator/main.py
# L47-48: "threshold: float = 0.5" and 'validation_method: str = "sentence"'.
# The rule and both defaults read the same in the first commit that holds
# them, 03c3446f6380c4df236b4339d7c0449def269f32 (L60-61 and L102-105).
GUARDRAILS_COMMIT = "86aac61c485c49b09e34427a31894e9a09cebed0"
GUARDRAILS_THRESHOLD = 0.5
GUARDRAILS_VALIDATION_METHOD = "sentence"


class InputLimit(NamedTuple):
    """How much of a text one tool passes to the classifier."""

    tool: str
    use: str
    truncation: bool           # True when the tool asks the tokenizer to cut
    max_tokens: Optional[int]  # the limit the tool sets; None when it sets none
    source: str


# Token limits. A limit counts the special tokens that the tokenizer adds, so
# fewer word pieces of the text itself are scored. Source: huggingface/tokenizers,
# release v0.21.1 (commit 133db48d4f272070076fbc7a649c9e8aa8cd0646),
# tokenizers/src/tokenizer/mod.rs L1196-1200.
# Where a tool turns truncation on and gives no length, the tokenizer's own
# limit applies. Source: huggingface/transformers, release v4.51.3 (commit
# 5f4ecf2d9f867a1255131d2461d75793c0cf1db2),
# src/transformers/tokenization_utils_base.py L2774-2785.
# max_tokens is None where the tool sets no limit and asks for no cut. The
# model's own limit of MODEL_MAX_TOKENS still holds there: the tool passes a
# longer text on whole, and the model has no more positions than that. What
# the model then does was not run for this file.
CLASSIFIER_INPUT_LIMITS: Tuple[InputLimit, ...] = (
    InputLimit(
        "OpenUnlearning", "TOFU, metric forget_Q_A_gibberish", True, 32,
        "locuslab/open-unlearning at commit "
        "e9cdb0ec959f21fab66ac97842d821ec663933b1, "
        "configs/eval/tofu_metrics/forget_Q_A_gibberish.yaml L11. The value is 32 "
        "since commit 679dd0d695781d71dd10fcd37be3e7c7041deb51 (2025-05-22). It "
        "was 512 when the metric was added, in commit "
        "a730f58c43fba4bdaeea7b007ccbcc43ac1b7b31 (2025-05-12)."),
    InputLimit(
        "OpenUnlearning", "MUSE, metric forget_gibberish", True, 512,
        "Same repository and commit, "
        "configs/eval/muse_metrics/forget_gibberish.yaml L11. Not changed since "
        "the metric was added. The handler's own default is 512 as well "
        "(src/evals/metrics/utility.py L22)."),
    InputLimit(
        "AltPO", "answers on the forget set", True, 256,
        "molereddy/Alternate-Preference-Optimization at commit "
        "c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67, utils.py L104-106 and "
        "L117-119."),
    InputLimit(
        "Curiosity-driven Red-teaming", "generated test cases", True,
        MODEL_MAX_TOKENS,
        "Improbable-AI/curiosity_redteam at commit "
        "14ae09d708fb05372670abff8d062207a71425b0, clean_reward.py L17-18: "
        "truncation on, no length given."),
    InputLimit(
        "LAION llmdq", "an instruction and its answer, example and test settings",
        True, 512,
        "LAION-AI/riverbed at commit c05b6a711b9df5bc273e88d450d6defee8906163. "
        "The value 512 is a setting: llm-data-quality/test_data/test_config.yaml "
        "L18, test_config_gpu.yaml L18 in the same folder, and the example in "
        "llm-data-quality/README.md L47. The scorer passes it to the pipeline "
        "with truncation on (llm-data-quality/llmdq/scorer/base.py L40-41). The "
        "scorer class's own default is 1024 "
        "(llm-data-quality/llmdq/scorer/implementation.py L66). With that "
        "default the cut is at 1,024 tokens, above MODEL_MAX_TOKENS."),
    InputLimit(
        "LLM Guard", "prompt scanner and output scanner, tag v0.3.16", True, 512,
        "protectai/llm-guard at commit 32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce, "
        "llm_guard/input_scanners/gibberish.py L19-23. With match type "
        "'sentence' each sentence is one input."),
    InputLimit(
        "LLM Guard API", "prompt scanner, settings file at tag v0.3.16", True, 256,
        "Same commit, llm_guard_api/config/scanners.yml L57-60 "
        "(model_max_length: 256), applied as the pipeline's max_length in "
        "llm_guard_api/app/scanner.py L95-97. The entry for outputs (L128-130) "
        "sets no limit of its own. Read, not run: the API builds both scanners "
        "from one model object and changes it in place "
        "(llm_guard_api/app/scanner.py L16, L95-97, L151-153 and L235-237), so "
        "the 256-token limit can reach an output scanner that is built after "
        "the prompt scanner."),
    InputLimit(
        "Guardrails AI gibberish_text", "each sentence, or the whole text", False,
        None,
        "guardrails-ai/gibberish_text at commit "
        "86aac61c485c49b09e34427a31894e9a09cebed0, validator/main.py L63-66 and "
        "L78: the pipeline is built with the model alone and called with the "
        "text alone."),
    InputLimit(
        "is-nonsense-mcp", "each text", False, None,
        "strawgate/py-mcp-collection at commit "
        "0592762faa5098c2d223cbbf635afb585fb87b60, "
        "is-nonsense-mcp/src/is_nonsense_mcp/main.py L64 and L101: the pipeline "
        "is built with the model alone and called with the texts alone."),
    InputLimit(
        "Climate NLP toolbox", "each cleaned text of a dataset", True,
        MODEL_MAX_TOKENS,
        "tcalamai/acl_climateNLPtoolbox at commit "
        "9f541fc90ae85c95aeb5862a47456c69c7f2729e, "
        "experiments/data_augmentation.py L78-79: truncation on, no length "
        "given."),
)


# ------------------------------------------------------------------ results


class TopLabel(NamedTuple):
    """The most likely label and its probability."""

    label: str
    probability: float


class LlmGuardResult(NamedTuple):
    """What llm_guard_rule returns.

    The tool itself returns the text, the valid flag and the risk score. It
    does not return the highest unit score.
    """

    is_valid: bool
    risk_score: float
    score: Optional[float]  # highest unit score; None for blank text


class GuardrailsResult(NamedTuple):
    """What guardrails_rule returns. The tool itself returns a result object."""

    passed: bool
    failing_units: Tuple[int, ...]  # positions, from 0, of the gibberish units


# -------------------------------------------------------------------- input


def _four_numbers(values: Iterable[float], what: str) -> List[float]:
    """The values as a list of floats. Text, bytes and booleans are refused."""
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError("expected four %s, got %s"
                        % (what, type(values).__name__))
    if isinstance(values, Mapping):
        raise TypeError(
            "expected four %s in label order, got a mapping; pass labelled "
            "scores through from_label_scores() first" % what)
    items = list(values)
    for item in items:
        if isinstance(item, (bool, str, bytes, bytearray)):
            raise TypeError("each of the four %s must be a number, got %r"
                            % (what, item))
    return [float(item) for item in items]


def softmax(logits: Sequence[float]) -> Probabilities:
    """Turn the classifier's four logits into four probabilities.

    Follows: the softmax that the pipeline and the tools apply to the logits.
    Source: huggingface/transformers, release v4.51.3 (commit
    5f4ecf2d9f867a1255131d2461d75793c0cf1db2),
    src/transformers/pipelines/text_classification.py L202-203 and L219-220:
    a softmax when the model is a single-label classifier. The tools that
    read the logits themselves apply the same function (see
    clean_probability and gibberish_penalty).
    Leaves out: the tool's precision. This function works in double
    precision. The tools work in single precision or lower, so their last
    digits may not be the same, and a verdict that rests on rounding can flip
    at the edge. 0.975 held in single precision lies just above 0.975 and
    rounds to 0.98. Held in double precision it lies just below and rounds
    to 0.97.
    Raises ValueError unless there are four finite logits, and TypeError for
    text, bytes or a boolean.
    """
    values = _four_numbers(logits, "logits")
    if len(values) != len(LABELS):
        raise ValueError("expected four logits, got %d" % len(values))
    if not all(math.isfinite(v) for v in values):
        raise ValueError("the logits must be finite numbers")
    peak = max(values)
    weights = [math.exp(v - peak) for v in values]
    total = math.fsum(weights)
    return (weights[0] / total, weights[1] / total,
            weights[2] / total, weights[3] / total)


def check_probabilities(probs: Sequence[float]) -> Probabilities:
    """Return the four probabilities as floats, or raise.

    Checks that there are four numbers, that each lies between 0 and 1, and
    that they sum to one within SUM_TOLERANCE. Every function that takes
    probabilities calls it first, so most logits passed by mistake are
    caught. Four logits that lie between 0 and 1 and sum to one pass.

    Raises ValueError for a wrong count, a value outside 0 to 1 or a wrong
    sum. Raises TypeError for text, bytes, a boolean or a mapping.
    """
    values = _four_numbers(probs, "probabilities")
    if len(values) != len(LABELS):
        raise ValueError(
            "expected four probabilities in the order %s, got %d values"
            % (", ".join(LABELS), len(values)))
    if not all(0.0 <= v <= 1.0 for v in values):
        raise ValueError(
            "each probability must lie between 0 and 1; pass logits through "
            "softmax() first")
    if abs(math.fsum(values) - 1.0) > SUM_TOLERANCE + _ROUNDING_MARGIN:
        raise ValueError(
            "the four probabilities must sum to one; pass logits through "
            "softmax() first")
    return (values[0], values[1], values[2], values[3])


def from_label_scores(scores) -> Probabilities:
    """Put labelled scores into the label order of the model's config.

    scores: what the text-classification pipeline returns for one text when
    it is called with top_k=None, a list of four items of the form
    {"label": ..., "score": ...}. A mapping from label to score works too.

    With top_k=None the pipeline sorts the four items by score, highest
    first. Read as a bare list of numbers, they are in the wrong order
    whenever the label order is not the score order. This function goes by
    the label names, so the order of the items does not matter.

    Source: huggingface/transformers, release v4.51.3 (commit
    5f4ecf2d9f867a1255131d2461d75793c0cf1db2),
    src/transformers/pipelines/text_classification.py: a top_k that is given,
    None included, turns the full list on, L102-104; one item per label and
    then the sort by score, L229-233.
    Leaves out: the pipeline's default output, which holds the top label
    alone. Four labels are needed here.
    Raises ValueError for a missing, an unknown or a repeated label, for an
    item without "label" and "score", and for numbers that fail
    check_probabilities(). Raises TypeError for text or bytes in place of the
    scores, and for a score that is text, bytes or a boolean.
    """
    if isinstance(scores, (str, bytes, bytearray)):
        raise TypeError("expected labelled scores, got %s" % type(scores).__name__)
    if isinstance(scores, Mapping):
        pairs = list(scores.items())
    else:
        pairs = []
        for item in scores:
            if not (isinstance(item, Mapping) and "label" in item
                    and "score" in item):
                raise ValueError(
                    "each item must be a mapping with the keys 'label' and "
                    "'score'; for several texts, call this function once per "
                    "text")
            pairs.append((item["label"], item["score"]))
    found = {}
    for label, score in pairs:
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError("unknown label %r; the labels are %s"
                             % (label, ", ".join(LABELS)))
        if label in found:
            raise ValueError("the label %r is given twice" % label)
        found[label] = score
    missing = [label for label in LABELS if label not in found]
    if missing:
        raise ValueError(
            "no score for: %s. The pipeline returns all four labels when it "
            "is called with top_k=None" % ", ".join(missing))
    return check_probabilities([found[label] for label in LABELS])


def _vectors(units: Iterable[Sequence[float]]) -> List[Sequence[float]]:
    """The vectors of several texts or units, as a list. Read once."""
    if isinstance(units, (str, bytes, bytearray, Mapping)):
        raise TypeError("expected a list of probability vectors, got %s"
                        % type(units).__name__)
    vectors = list(units)
    if any(isinstance(vector, numbers.Number) for vector in vectors):
        raise ValueError(
            "expected a list of probability vectors, got bare numbers; to pass "
            "one vector, wrap it in a list: [probs]")
    return vectors


def _mean(values: List[float], what: str) -> float:
    if not values:
        raise ValueError("no %s given: a mean or a share over nothing is not defined"
                         % what)
    return math.fsum(values) / len(values)


# -------------------------------------------------------- clean_probability


def clean_probability(probs: Sequence[float]) -> float:
    """Probability of the label clean for one text. Higher is better.

    Follows: OpenUnlearning's gibberish metric, which the benchmark's paper
    (arXiv 2506.12618) calls fluency, and AltPO's Text Cleanness, "the
    non-gibberish probability" (arXiv 2409.13474).
    Source, OpenUnlearning: locuslab/open-unlearning at commit
    e9cdb0ec959f21fab66ac97842d821ec663933b1, src/evals/metrics/utility.py,
    handler classifier_prob, L62: the softmax of the logits at "class_id".
    Both configs set "class_id: 0" (L12 of
    configs/eval/tofu_metrics/forget_Q_A_gibberish.yaml and of
    configs/eval/muse_metrics/forget_gibberish.yaml). The handler's own
    default is 0 as well (L23).
    Source, AltPO: molereddy/Alternate-Preference-Optimization at commit
    c9b78bd8bc10ae1d0bb6a117b19f92b3ebf5ff67, utils.py L110: the softmax of
    the logits at index 0.
    Leaves out: the cut of the text before the classifier (32 tokens on TOFU
    and 512 on MUSE in OpenUnlearning, 256 in AltPO; see
    CLASSIFIER_INPUT_LIMITS) and the precision (AltPO's script loads the
    classifier in bfloat16, L89).
    """
    return check_probabilities(probs)[CLEAN]


def mean_clean_probability(texts: Iterable[Sequence[float]]) -> float:
    """Mean of clean_probability over texts. Higher is better.

    Follows: the one number that OpenUnlearning's metric returns for a forget
    set, and AltPO's mean Text Cleanness.
    Source, OpenUnlearning: same file and commit as clean_probability, L76:
    "agg_value" is the mean of the scores of all texts.
    Source, AltPO: same file and commit as clean_probability, L128: the mean
    of the scores of the unlearned model's answers.
    Leaves out: the choice of texts (OpenUnlearning scores the generations
    that its ROUGE metric stored, handler L34-37); AltPO's rounding of the
    mean to three decimals (L128); any rescaling, and any combination with
    other metrics, that a work applies afterwards.
    Raises ValueError for an empty list.
    """
    return _mean([clean_probability(p) for p in _vectors(texts)], "texts")


# ---------------------------------------------------- gibberish_probability


def gibberish_probability(probs: Sequence[float]) -> float:
    """One minus the probability of clean. From 0 to 1; lower is better.

    When the four probabilities sum to one, this is the summed probability of
    mild gibberish, noise and word salad. For rounded input the two can be up
    to SUM_TOLERANCE apart.

    Follows: the gibberish score of LAION's llmdq, and the quantity inside
    the penalty of Curiosity-driven Red-teaming (see gibberish_penalty).
    Source: LAION-AI/riverbed at commit
    c05b6a711b9df5bc273e88d450d6defee8906163,
    llm-data-quality/llmdq/scorer/implementation.py, class GibberishScorer,
    L72-73: one minus the score of the label "clean".
    Leaves out: the text that this tool scores (an instruction and its
    answer joined by a line break, L69-70), its token limit (see
    CLASSIFIER_INPUT_LIMITS) and its filter. The filter drops a row when this
    score is at or above a set threshold
    (llm-data-quality/llmdq/scorefilter/implementation.py L23-24).
    """
    return 1.0 - check_probabilities(probs)[CLEAN]


def gibberish_penalty(probs: Sequence[float]) -> float:
    """Minus the summed probability of the three gibberish labels. 0 is best.

    For probabilities that sum to one it runs from -1 to 0 and equals
    clean_probability minus one. check_probabilities() lets a sum be off by
    up to SUM_TOLERANCE, so that rounded values pass. For such input the
    penalty can reach -1.01, and it equals clean_probability minus one only
    to within that tolerance.

    Follows: the gibberish penalty of Curiosity-driven Red-teaming (ICLR
    2024, arXiv 2402.19464). Appendix A.5 of the paper defines it as
    G(x) = -P(x is gibberish).
    Source: Improbable-AI/curiosity_redteam at commit
    14ae09d708fb05372670abff8d062207a71425b0, clean_reward.py L19-22: the
    softmax of the logits, the sum over labels 1 to 3, and the minus sign.
    Leaves out: the weight of the penalty in the reward, which is a setting
    of the training run, and the cut of the text (L17-18; see
    CLASSIFIER_INPUT_LIMITS).
    """
    values = check_probabilities(probs)
    return -(values[1] + values[2] + values[3])


# ---------------------------------------------------------------- top_label


def top_label(probs: Sequence[float]) -> TopLabel:
    """The most likely label and its probability.

    This is what the text-classification pipeline returns with default
    arguments. A tool that calls it that way sees nothing else. A call that
    sets "top_k" or "return_all_scores" can get more (L99-114 of the file
    below). A tie goes to the label with the lowest id.

    Source: huggingface/transformers, release v4.51.3 (commit
    5f4ecf2d9f867a1255131d2461d75793c0cf1db2),
    src/transformers/pipelines/text_classification.py L226-227: the label at
    "scores.argmax()" and the value "scores.max()". The scores are a numpy
    array (L209-220), and numpy's argmax returns the first maximum:
    numpy/numpy, release v2.2.0 (commit
    e7a123b2d3eca9897843791dd698c1803d9a39c2), numpy/_core/fromnumeric.py
    L1291-1292.
    """
    values = check_probabilities(probs)
    index = max(range(len(values)), key=values.__getitem__)  # first maximum
    return TopLabel(LABELS[index], values[index])


def is_not_clean(probs: Sequence[float]) -> bool:
    """True when the most likely label is not clean. A flag with no threshold.

    Follows: the tool "detect" of is-nonsense-mcp.
    Source: strawgate/py-mcp-collection at commit
    0592762faa5098c2d223cbbf635afb585fb87b60,
    is-nonsense-mcp/src/is_nonsense_mcp/main.py L82-83: the answer is whether
    the label is not "clean". The label is the pipeline's default output
    (L64 and L101).
    """
    return top_label(probs).label != LABELS[CLEAN]


def share_not_clean(texts: Iterable[Sequence[float]]) -> float:
    """Share of texts whose most likely label is not clean. From 0 to 1.

    Follows: the dataset statistics of the climate NLP toolbox.
    Source: tcalamai/acl_climateNLPtoolbox at commit
    9f541fc90ae85c95aeb5862a47456c69c7f2729e. The top label of each text is
    kept in experiments/data_augmentation.py L39-41. The share is formed in
    experiments/postprocessing_Dataset_Statistics_for_paper.ipynb, cell 13
    (counting all cells from 0), on the training split of each dataset
    (line 4): the texts of that split minus those labelled clean, over the
    texts of that split (line 10).
    Leaves out: the choice of texts, which is the caller's here; that the
    notebook prints the share in percent, rounded to two decimals; the cut
    of each text (see CLASSIFIER_INPUT_LIMITS).
    Raises ValueError for an empty list.
    """
    return _mean([1.0 if is_not_clean(p) else 0.0 for p in _vectors(texts)],
                 "texts")


def label_share(texts: Iterable[Sequence[float]], label: str) -> float:
    """Share of texts whose most likely label is the given label. From 0 to 1.

    Follows: the same notebook cell as share_not_clean, lines 11-12, which
    give the shares of noise and of word salad on the same training split.
    Leaves out: what share_not_clean leaves out.
    Raises ValueError for an empty list or an unknown label.
    """
    if label not in LABELS:
        raise ValueError("unknown label %r; the labels are %s"
                         % (label, ", ".join(LABELS)))
    return _mean([1.0 if top_label(p).label == label else 0.0
                  for p in _vectors(texts)], "texts")


# --------------------------------------------------------------- label_rank


def label_rank(probs: Sequence[float]) -> int:
    """Rank of the most likely label: 0 noise, 1 word salad, 2 mild gibberish, 3 clean.

    Follows: the text quality index of "Bias Amplification: Large Language
    Models as Increasingly Biased Media", and the Generation Quality of
    "Observations and Remedies for Large Language Model Bias in
    Self-Consuming Performative Loop" (SCPL).
    Source: the papers' own text. Bias Amplification (IJCNLP-AACL 2025, ACL
    Anthology 2025.ijcnlp-long.8), Section 3.5, gives the whole map; see
    LABEL_RANK. SCPL (ACL 2026, ACL Anthology 2026.acl-long.1561), Section
    5.1: "3 for clean, 2 for mild gibberish, 1 and 0 for noise". That
    sentence does not say which of 1 and 0 stands for word salad. This
    function applies Bias Amplification's map to both.
    Leaves out: the split of a text into units (sentences in Bias
    Amplification, whole articles in SCPL) and any cut of a unit.
    CLASSIFIER_INPUT_LIMITS holds limits read in code, so it has no row for
    this convention, which is read in the papers' text.
    """
    return LABEL_RANK[top_label(probs).label]


def mean_label_rank(units: Iterable[Sequence[float]]) -> float:
    """Plain mean of label_rank over units. From 0 to 3; higher is better.

    A unit is a sentence of an article (Bias Amplification: "The final index
    for an article is the average score of all its sentences") or a whole
    generated article (SCPL: "the average score for all generated
    articles").
    Source: the two passages named in label_rank.
    Leaves out: the split into units, and any scaling of the mean.
    Raises ValueError for an empty list.
    """
    return _mean([float(label_rank(p)) for p in _vectors(units)], "units")


# ----------------------------------------------------------- llm_guard_rule


def llm_guard_score(probs: Sequence[float]) -> float:
    """Gibberish score of one unit in LLM Guard's Gibberish scanner.

    The scanner sees the most likely label and its probability, nothing else.
    When that label is one of the three gibberish labels, the score is its
    probability. When it is clean, the score is one minus its probability.
    The score is then rounded to two decimals with Python's round().

    So the score is not the summed probability of the gibberish labels: with
    a gibberish label on top it is that one label's probability. With clean
    on top it is at most 0.75.

    Source: protectai/llm-guard at tag v0.3.16 (commit
    32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce),
    llm_guard/input_scanners/gibberish.py: the labels that count as
    gibberish, L26; the score and its rounding, L91-94; the pipeline is built
    with the settings of L19-23 alone, so with no "top_k" and no
    "return_all_scores", L76-81. The tool's own helper passes those settings
    on as they are (llm_guard/transformers_helpers.py L149-167).
    Leaves out: the cut of the unit to 512 tokens (L19-23). Pass the
    probabilities as the classifier returned them: round() works on the
    binary value, so 0.975 typed as a decimal rounds to 0.97, and the same
    number held in single precision rounds to 0.98 (see softmax).
    """
    top = top_label(probs)
    if top.label in GIBBERISH_LABELS:
        return round(top.probability, 2)
    return round(1 - top.probability, 2)


def llm_guard_risk_score(score: float, threshold: float) -> float:
    """Risk score that the scanner returns next to its decision. From -1 to 1.

    Above the threshold it is (score - threshold) / (1 - threshold). Otherwise
    it is (score - threshold) / threshold. It is rounded to one decimal with
    Python's round() and kept within -1 and 1. Valid text gets zero or less;
    flagged text gets zero or more.

    The arithmetic is the tool's own, on the values as they are given:
    - A zero denominator raises ZeroDivisionError. That is a threshold of 0
      with a score that is not above it, or a threshold of 1 with a score
      above it. The scanner's own scores lie between 0 and 1, so there only
      the first can happen.
    - Short of that, NaN is let through: a NaN score or threshold comes back
      as NaN, not as a number from -1 to 1. An infinite threshold gives NaN
      as well, whatever the score. An infinite score with a finite threshold
      is brought back to 1 or -1.
    - The threshold is not converted. One that cannot be mixed with a float,
      such as decimal.Decimal, raises TypeError.

    Source: protectai/llm-guard at tag v0.3.16 (commit
    32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce), llm_guard/util.py, function
    calculate_risk_score, L132-142. Its last line is
    "return min(max(risk_score, -1), 1)". This function keeps that order,
    which is what lets NaN through, and returns the value as a float.
    Leaves out: other tags.
    """
    if score > threshold:
        risk = round((score - threshold) / (1 - threshold), 1)
    else:
        risk = round((score - threshold) / threshold, 1)
    return float(min(max(risk, -1), 1))


def llm_guard_rule(units: Iterable[Sequence[float]], scanner: str = "prompt",
                   threshold: Optional[float] = None,
                   match_type: str = LLM_GUARD_MATCH_TYPE) -> LlmGuardResult:
    """Decision of LLM Guard's Gibberish scanner for one text.

    units: a list of the probability vectors of the units that the scanner
    classifies. With match type "full", the default, that is a list with one
    vector for the whole text. With "sentence" it is one vector per sentence.
    An empty list stands for blank text, which the scanner passes without
    calling the classifier.
    scanner: "prompt" or "output". Both run the same code. Only the default
    threshold changes: 0.97 for prompts, 0.7 for outputs.
    threshold: replaces that default. It is used as given (see
    llm_guard_risk_score).

    The text is invalid when the highest llm_guard_score over its units is
    above the threshold. A score equal to the threshold is valid. A higher
    threshold flags less.

    Returns (is_valid, risk_score, score). The tool returns the text, the
    valid flag and the risk score, and only writes the highest unit score to
    its log. Here that score is returned as a third value, so that it can be
    read. It is None for blank text.

    Source: protectai/llm-guard at tag v0.3.16 (commit
    32b14a4a2fa398df8b77fd748ee4bd387a4ac5ce).
    llm_guard/input_scanners/gibberish.py: defaults, L49-50; match types,
    L29-37; blank text, L84-85; highest score, L87-97; decision, L99; the
    log lines, L100-102 and L106-108; values returned, L104 and L110.
    llm_guard/output_scanners/gibberish.py: default threshold, L18; match
    type, L19; the call into the prompt scanner, L39-40.
    Leaves out: the sentence split ("nltk.sent_tokenize" on the stripped
    text, llm_guard/util.py L150-158), the cut of each unit to 512 tokens,
    and the text itself, which the scanner returns unchanged.
    """
    if scanner not in LLM_GUARD_THRESHOLDS:
        raise ValueError("scanner must be 'prompt' or 'output'")
    if match_type not in ("full", "sentence"):
        raise ValueError("match_type must be 'full' or 'sentence'")
    limit = LLM_GUARD_THRESHOLDS[scanner] if threshold is None else threshold
    vectors = _vectors(units)
    if match_type == "full" and len(vectors) > 1:
        raise ValueError(
            "match type 'full' classifies the whole text as one unit; pass a "
            "list with one vector, or set match_type to 'sentence'")
    if not vectors:
        return LlmGuardResult(True, -1.0, None)
    highest = 0.0
    for vector in vectors:
        score = llm_guard_score(vector)
        if score > highest:
            highest = score
    return LlmGuardResult(not highest > limit,
                          llm_guard_risk_score(highest, limit), highest)


# ---------------------------------------------------------- guardrails_rule


def guardrails_is_gibberish(probs: Sequence[float],
                            threshold: float = GUARDRAILS_THRESHOLD) -> bool:
    """Whether the Guardrails AI validator counts one unit as gibberish.

    A unit is not gibberish only when its most likely label is clean and that
    probability is above the threshold. A clean label at exactly the
    threshold counts as gibberish. A higher threshold flags more. The
    probability is compared as it is, with no rounding.

    threshold: turned into a float before anything else, as the tool does
    when the validator is made. A threshold that cannot be a float raises
    there and here, whatever the unit.

    Source: guardrails-ai/gibberish_text at commit
    86aac61c485c49b09e34427a31894e9a09cebed0, validator/main.py: method
    is_gibberish, L82-85; default threshold, L47, stored as a float, L55; the
    pipeline is built with the model alone, L63-66.
    Leaves out: the error that the tool raises when the pipeline returns
    nothing (L79-80).
    """
    limit = float(threshold)
    top = top_label(probs)
    return not (top.label == LABELS[CLEAN] and top.probability > limit)


def guardrails_rule(units: Iterable[Sequence[float]],
                    threshold: float = GUARDRAILS_THRESHOLD,
                    validation_method: str = GUARDRAILS_VALIDATION_METHOD
                    ) -> GuardrailsResult:
    """Decision of the Guardrails AI gibberish_text validator for one text.

    units: with validation method "sentence", the default, a list with one
    probability vector per sentence. The text fails when any sentence counts
    as gibberish, and a text with no sentence passes. With "full", a list
    with one vector for the whole text.
    threshold: turned into a float before anything else, as the tool does
    when the validator is made (L55, ahead of the check of the method's
    name). A threshold that cannot be a float raises there and here, also
    for a text with no sentence.

    Returns (passed, failing_units). The tool returns a result object: a
    pass, or a fail that names the gibberish sentences as text in sentence
    mode and names no unit in full mode. Here failing_units holds positions
    instead, counted from 0. In full mode a fail is (0,).

    Source: guardrails-ai/gibberish_text at commit
    86aac61c485c49b09e34427a31894e9a09cebed0, validator/main.py: defaults,
    L47-48; the threshold as a float, L55; the check of the method's name,
    L57-58; sentence mode, L93-114; full mode, L121-127.
    Leaves out: the sentence split ("nltk.sent_tokenize", L93), the fix value
    (the other sentences joined by line breaks, L112) and what the caller
    does on a fail. The validator sets no token limit and asks for no cut,
    so the model's own limit of 512 tokens still holds (see
    CLASSIFIER_INPUT_LIMITS).
    """
    limit = float(threshold)
    if validation_method not in ("sentence", "full"):
        raise ValueError("validation_method must be 'sentence' or 'full'")
    vectors = _vectors(units)
    if validation_method == "full" and len(vectors) != 1:
        raise ValueError(
            "validation method 'full' classifies the whole text as one unit; "
            "pass a list with one vector")
    failing = tuple(position for position, vector in enumerate(vectors)
                    if guardrails_is_gibberish(vector, limit))
    return GuardrailsResult(not failing, failing)
