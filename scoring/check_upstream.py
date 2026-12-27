"""Opt-in check of gibberish_scoring.py against the tools' own code.

Off by default, because it fetches. Standard library only.

    python3 check_upstream.py --fetch

It downloads four files from raw.githubusercontent.com, each at the commit
that gibberish_scoring.py names, and holds them in memory. Each file must
match the SHA-256 recorded below, or the check stops before it runs a line
of it. Nothing is written to disk and none of that code is kept here.

Then it does two things.

1. It reads the defaults in those files (thresholds, match type, validation
   method, model, token limit) and compares them with the constants of
   gibberish_scoring.py and with the defaults in the signatures of its
   functions.
2. It runs the tools' own functions and compares every result with this
   code: the risk score and the scan methods of LLM Guard, and the methods
   of the Guardrails AI validator. First with thresholds and modes passed
   in, then with every optional argument of this code left at its default.
   The functions are taken out of the files as they stand. Only the
   classifier, the sentence splitter, the logger and the result classes are
   stand-ins. The tools' constructors are not run: the check sets the few
   attributes that the functions read, as the constructors set them.

The stand-in classifier returns what the text-classification pipeline
returns by default: the first label with the highest score, and that score.
The vectors are random ones, the same held in single precision, and sweeps
across the default thresholds.

What it cannot show: what the tools' constructors do with a setting (the
Guardrails AI validator turns its threshold into a float there; the unit
tests hold that), that the tools call the classifier as the stand-in
assumes, or that the model gives these labels in this order. The last two
are read in the pipeline's code and in the model's config; both are named in
gibberish_scoring.py.
"""

import __future__

import ast
import enum
import hashlib
import inspect
import math
import os
import random
import struct
import sys
import urllib.request
import warnings
from decimal import Decimal

sys.dont_write_bytecode = True     # run as a script, this leaves no cache folder here
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gibberish_scoring as gs  # noqa: E402

RAW = "https://raw.githubusercontent.com/"
LLM_GUARD = RAW + "protectai/llm-guard/" + gs.LLM_GUARD_COMMIT + "/"
GUARDRAILS = RAW + "guardrails-ai/gibberish_text/" + gs.GUARDRAILS_COMMIT + "/"

# name, address, SHA-256 of the file at that commit
PINNED_FILES = (
    ("risk score", LLM_GUARD + "llm_guard/util.py",
     "5f7764535a3fd659791b98fafe9f5a559db26992ebc6a2b4b907da5424b14abc"),
    ("prompt scanner", LLM_GUARD + "llm_guard/input_scanners/gibberish.py",
     "064997dadf5da9e0b31cb1403ea6edcb61237ff0c5d8145ce2b139fb655001c1"),
    ("output scanner", LLM_GUARD + "llm_guard/output_scanners/gibberish.py",
     "6fae00f307db5937c885dd242531f7280d42d363a20611aa3939568174c116a9"),
    ("validator", GUARDRAILS + "validator/main.py",
     "c15fe3c381d78255641ea90912805be76a96ea870401d64bc64da3c18da8cbc4"),
)

# The check's own copy of the label order (the model's config.json, "id2label").
ID2LABEL = ("clean", "mild gibberish", "noise", "word salad")

NAN, INF = float("nan"), float("inf")


# ------------------------------------------------------------ fetch and read


def fetch(address, digest):
    """The file as text, once its SHA-256 has been checked."""
    try:
        with urllib.request.urlopen(address, timeout=60) as response:
            data = response.read()
    except OSError as error:
        raise SystemExit("stopped: could not fetch %s (%s)" % (address, error))
    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise SystemExit("stopped: %s\n  has SHA-256 %s\n  expected    %s"
                         % (address, found, digest))
    return data.decode("utf-8")


def find(tree, name, cls=None):
    """The definition or the assignment called name, at the top or in a class."""
    body = tree.body
    if cls is not None:
        body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls][0].body
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return node
    raise SystemExit("stopped: %r was not found where it was read" % name)


def load(tree, name, namespace, cls=None):
    """Run one definition of the upstream file, and nothing else of that file."""
    module = ast.Module(body=[find(tree, name, cls)], type_ignores=[])
    code = compile(module, "<upstream %s>" % name, "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)  # noqa: S102 - the file's SHA-256 was checked in fetch()
    return namespace[name]


def default_of(function, argument):
    """The node of the default value of one argument of a function definition."""
    args = function.args
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == argument:
            return default
    positional = args.args[len(args.args) - len(args.defaults):]
    for arg, default in zip(positional, args.defaults):
        if arg.arg == argument:
            return default
    raise SystemExit("stopped: no default for %r" % argument)


# ------------------------------------------------------------------ stand-ins


class Classifier:
    """Stand-in for the pipeline: the first label with the highest score."""

    def __init__(self):
        self.vectors = {}

    def top(self, text):
        vector = self.vectors[text]
        index = max(range(len(vector)), key=vector.__getitem__)
        return {"label": ID2LABEL[index], "score": vector[index]}

    def __call__(self, inputs):
        if isinstance(inputs, str):
            return [self.top(inputs)]
        return [self.top(text) for text in inputs]


class Logger:
    """Keeps the score that the scanner writes to its log."""

    def __init__(self):
        self.score = None

    def warning(self, _message, **fields):
        self.score = fields.get("score")

    def debug(self, _message, **fields):
        if "highest_score" in fields:
            self.score = fields["highest_score"]


class PassResult:
    pass


class FailResult:
    def __init__(self, **fields):
        self.fields = fields


class Nltk:
    sent_tokenize = staticmethod(str.split)


class Holder:
    """An object to hang the tool's attributes on."""


# ------------------------------------------------------------------- vectors


def single(value):
    """The value as it is after a round trip through single precision."""
    return struct.unpack("f", struct.pack("f", value))[0]


def some_vectors(rng, count):
    vectors = []
    for _ in range(count):
        logits = [rng.uniform(-6, 6) for _ in range(4)]
        if rng.random() < 0.5:
            logits[rng.randrange(4)] += rng.uniform(2, 9)      # one clear top label
        vector = gs.softmax(logits)
        vectors.append(vector)
        vectors.append(tuple(single(p) for p in vector))
    for top in range(4):                       # each label on top, across 0.97
        for step in range(9600, 9900):
            p = step / 10000.0
            vector = [(1.0 - p) / 3.0] * 4
            vector[top] = p
            vectors.append(tuple(vector))
            vectors.append(tuple(single(v) for v in vector))
    for step in range(2510, 3600):             # clean on top, 1 - p across 0.7
        p = step / 10000.0
        vector = (p, (1.0 - p) / 3.0, (1.0 - p) / 3.0, (1.0 - p) / 3.0)
        vectors.append(vector)
        vectors.append(tuple(single(v) for v in vector))
    for step in range(0, 1001):                # clean against one label, across 0.5
        vectors.append((step / 1000.0, 1.0 - step / 1000.0, 0.0, 0.0))
    vectors += [(0.25, 0.25, 0.25, 0.25), (0.5, 0.5, 0.0, 0.0), (0.0, 0.5, 0.5, 0.0),
                (0.0, 0.0, 0.5, 0.5), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                (0.375, 0.625, 0.0, 0.0), (0.625, 0.375, 0.0, 0.0), (0.875, 0.125, 0.0, 0.0)]
    return vectors


# ------------------------------------------------------------------- compare


def outcome(function, *args, **options):
    try:
        return ("value", function(*args, **options))
    except Exception as error:  # noqa: BLE001 - the kind of error is what is compared
        return ("error", type(error).__name__)


def same_number(first, second):
    if first is None or second is None:
        return first is second
    first, second = float(first), float(second)
    if math.isnan(first) or math.isnan(second):
        return math.isnan(first) and math.isnan(second)
    return first == second and math.copysign(1.0, first) == math.copysign(1.0, second)


class Tally:
    def __init__(self):
        self.rows = []

    def add(self, name, checked, mismatches):
        self.rows.append((name, checked, mismatches))

    def report(self):
        bad = 0
        for name, checked, mismatches in self.rows:
            print("%-52s %8d compared, %d mismatches" % (name, checked, len(mismatches)))
            for example in mismatches[:5]:
                print("      ", example)
            bad += len(mismatches)
        total = sum(checked for _name, checked, _mismatches in self.rows)
        print()
        if bad:
            print("%d of %d comparisons do not agree" % (bad, total))
        else:
            print("all %d comparisons agree" % total)
        return bad


# -------------------------------------------------------------------- checks


def read_defaults(trees, match_type):
    """The defaults that the upstream files give their scanners and validator."""
    prompt_init = find(trees["prompt scanner"], "__init__", cls="Gibberish")
    output_init = find(trees["output scanner"], "__init__", cls="Gibberish")
    validator_init = find(trees["validator"], "__init__", cls="GibberishText")
    return {
        "prompt threshold": ast.literal_eval(default_of(prompt_init, "threshold")),
        "output threshold": ast.literal_eval(default_of(output_init, "threshold")),
        "prompt match type": match_type[default_of(prompt_init, "match_type").attr].value,
        "output match type": match_type[default_of(output_init, "match_type").attr].value,
        "validator threshold": ast.literal_eval(default_of(validator_init, "threshold")),
        "validator method": ast.literal_eval(default_of(validator_init, "validation_method")),
    }


def own_default(function, argument):
    """The default of one argument in the signature of a function of this code."""
    return inspect.signature(function).parameters[argument].default


def check_defaults(trees, theirs, tally):
    """Step 1: the defaults in the files against the constants and the signatures."""
    validator_init = find(trees["validator"], "__init__", cls="GibberishText")
    model = find(trees["prompt scanner"], "DEFAULT_MODEL").value
    model_args = {keyword.arg: ast.literal_eval(keyword.value) for keyword in model.keywords}
    validator_model = [ast.literal_eval(node.value) for node in validator_init.body
                       if isinstance(node, ast.Assign)
                       and getattr(node.targets[0], "attr", None) == "_model_name"]
    limits = {row.tool: row for row in gs.CLASSIFIER_INPUT_LIMITS}
    pairs = (
        ("prompt threshold", theirs["prompt threshold"], gs.LLM_GUARD_THRESHOLDS["prompt"]),
        ("output threshold", theirs["output threshold"], gs.LLM_GUARD_THRESHOLDS["output"]),
        ("prompt match type", theirs["prompt match type"], gs.LLM_GUARD_MATCH_TYPE),
        ("output match type", theirs["output match type"], gs.LLM_GUARD_MATCH_TYPE),
        ("match type in the signature of llm_guard_rule", theirs["prompt match type"],
         own_default(gs.llm_guard_rule, "match_type")),
        ("gibberish labels",
         sorted(ast.literal_eval(find(trees["prompt scanner"], "_gibberish_labels").value)),
         sorted(gs.GIBBERISH_LABELS)),
        ("LLM Guard model", model_args["path"], gs.MODEL_ID),
        ("LLM Guard token limit",
         (model_args["pipeline_kwargs"]["truncation"], model_args["pipeline_kwargs"]["max_length"]),
         (limits["LLM Guard"].truncation, limits["LLM Guard"].max_tokens)),
        ("validator threshold", theirs["validator threshold"], gs.GUARDRAILS_THRESHOLD),
        ("threshold in the signature of guardrails_rule", theirs["validator threshold"],
         own_default(gs.guardrails_rule, "threshold")),
        ("threshold in the signature of guardrails_is_gibberish",
         theirs["validator threshold"], own_default(gs.guardrails_is_gibberish, "threshold")),
        ("validator method", theirs["validator method"], gs.GUARDRAILS_VALIDATION_METHOD),
        ("method in the signature of guardrails_rule", theirs["validator method"],
         own_default(gs.guardrails_rule, "validation_method")),
        ("validator model", validator_model, [gs.MODEL_ID]),
        ("label order of the stand-in", ID2LABEL, gs.LABELS),
    )
    mismatches = ["%s: the file has %r, this code has %r" % (name, upstream, ours)
                  for name, upstream, ours in pairs if upstream != ours]
    tally.add("defaults, constants and signatures", len(pairs), mismatches)


def check_through_defaults(scan, output_scan, match_type, namespace, methods, theirs,
                           vectors, tally):
    """Step 2 once more, with every optional argument of this code left at its default.

    The tools' side is built with the defaults read in their files.
    """
    classifier = Classifier()
    logger = namespace["LOGGER"]
    validator_class = type("Validator", (), dict(methods))
    mismatches = []
    checked = 0
    for vector in vectors:
        classifier.vectors = {"u0": vector}
        inner = Holder()
        inner._classifier = classifier
        inner.scan = lambda text, inner=inner: scan(inner, text)

        inner._threshold = theirs["prompt threshold"]
        inner._match_type = match_type(theirs["prompt match type"])
        logger.score = None
        _text, valid, risk = scan(inner, "u0")
        ours = gs.llm_guard_rule([vector])
        checked += 1
        if not (valid is ours.is_valid and same_number(risk, ours.risk_score)
                and same_number(logger.score, ours.score)):
            mismatches.append(("llm_guard_rule", vector, (valid, risk, logger.score), ours))

        inner._threshold = theirs["output threshold"]
        inner._match_type = match_type(theirs["output match type"])
        outer = Holder()
        outer._scanner = inner          # as the output scanner's constructor sets it
        logger.score = None
        _text, valid, risk = output_scan(outer, "not the output", "u0")
        ours = gs.llm_guard_rule([vector], scanner="output")
        checked += 1
        if not (valid is ours.is_valid and same_number(risk, ours.risk_score)
                and same_number(logger.score, ours.score)):
            mismatches.append(("llm_guard_rule, output", vector, (valid, risk, logger.score),
                               ours))

        made = validator_class()
        made._threshold = float(theirs["validator threshold"])
        made._validation_method = theirs["validator method"]
        made._pipe = classifier
        checked += 2
        if made.is_gibberish("u0") is not gs.guardrails_is_gibberish(vector):
            mismatches.append(("guardrails_is_gibberish", vector))
        passed = isinstance(made.validate("u0", {}), PassResult)
        if passed is not gs.guardrails_rule([vector]).passed:
            mismatches.append(("guardrails_rule", vector))
    tally.add("both tools, every default left in place", checked, mismatches)


def check_risk_score(upstream_risk, tally):
    grid = [step / 100.0 for step in range(101)]
    edges = [NAN, INF, -INF, -0.5, 1.5, 2.0, 0, 1, Decimal("0.97")]
    mismatches = []
    checked = 0
    for score in grid + edges:
        for threshold in grid + edges:
            theirs = outcome(upstream_risk, score, threshold)
            ours = outcome(gs.llm_guard_risk_score, score, threshold)
            checked += 1
            if theirs[0] != ours[0] or (theirs[1] != ours[1] if theirs[0] == "error"
                                        else not same_number(theirs[1], ours[1])):
                mismatches.append((score, threshold, theirs, ours))
    tally.add("LLM Guard risk score", checked, mismatches)


def check_scanner(scan, match_type, namespace, vectors, rng, tally):
    classifier = Classifier()
    logger = namespace["LOGGER"]
    thresholds = [0.97, 0.7, 0.5, 0.9, 0.8, 0.75, 0.999, 1.0, 0.0, NAN, Decimal("0.97")]

    def compare(units, threshold, mode, text):
        scanner = Holder()
        scanner._threshold = threshold
        scanner._match_type = match_type(mode)
        scanner._classifier = classifier
        classifier.vectors = {"u%d" % i: vector for i, vector in enumerate(units)}
        logger.score = None
        theirs = outcome(scan, scanner, text)
        ours = outcome(gs.llm_guard_rule, units, threshold=threshold, match_type=mode)
        if theirs[0] != ours[0]:
            return (units, threshold, theirs, ours)
        if theirs[0] == "error":
            return None if theirs[1] == ours[1] else (units, threshold, theirs, ours)
        same = (theirs[1][0] == text and theirs[1][1] is ours[1].is_valid
                and same_number(theirs[1][2], ours[1].risk_score)
                and same_number(logger.score, ours[1].score))
        return None if same else (units, threshold, theirs, logger.score, ours)

    for name, cases in (
            ("LLM Guard scanner, whole text",
             [([vector], threshold, "full", "u0")
              for vector in vectors for threshold in thresholds]),
            ("LLM Guard scanner, sentences",
             [(units, rng.choice(thresholds), "sentence",
               " ".join("u%d" % i for i in range(len(units))))
              for units in ([rng.choice(vectors) for _ in range(rng.randint(1, 6))]
                            for _ in range(40000))]),
            ("LLM Guard scanner, blank text",
             [([], threshold, mode, "   ") for threshold in thresholds
              for mode in ("full", "sentence")])):
        found = [compare(*case) for case in cases]
        tally.add(name, len(cases), [item for item in found if item is not None])


def check_validator(methods, vectors, rng, tally):
    classifier = Classifier()
    thresholds = [0.5, 0.75, 0.0, 1.0, 0.49, 0.3, 0.25, 0.9, 0.6, Decimal("0.5")]
    validator_class = type("Validator", (), dict(methods))

    def validator(units, threshold, method):
        made = validator_class()
        made._threshold = float(threshold)          # as the tool's __init__ stores it
        made._validation_method = method
        made._pipe = classifier
        classifier.vectors = {"u%d" % i: vector for i, vector in enumerate(units)}
        return made

    mismatches = []
    checked = 0
    for vector in vectors:
        for threshold in thresholds:
            theirs = validator([vector], threshold, "full").is_gibberish("u0")
            ours = gs.guardrails_is_gibberish(vector, threshold)
            checked += 1
            if theirs is not ours:
                mismatches.append((vector, threshold, theirs, ours))
    tally.add("Guardrails validator, one unit", checked, mismatches)

    mismatches = []
    checked = 0
    for _ in range(40000):
        units = [rng.choice(vectors) for _ in range(rng.randint(0, 6))]
        threshold = rng.choice(thresholds)
        keys = ["u%d" % i for i in range(len(units))]
        result = validator(units, threshold, "sentence").validate(" ".join(keys), {})
        passed = isinstance(result, PassResult)
        named = [] if passed else result.fields["error_message"].split("\n")
        failing = tuple(i for i, key in enumerate(keys) if "- " + key in named)
        kept = None if passed else result.fields["fix_value"].split("\n")
        ours = gs.guardrails_rule(units, threshold=threshold, validation_method="sentence")
        ours_kept = [key for i, key in enumerate(keys) if i not in ours.failing_units]
        checked += 1
        if (passed is not ours.passed or failing != ours.failing_units
                or (kept is not None and [key for key in kept if key] != ours_kept)):
            mismatches.append((units, threshold, passed, failing, ours))
    tally.add("Guardrails validator, sentences", checked, mismatches)

    mismatches = []
    checked = 0
    for vector in vectors[:8000]:
        for threshold in thresholds:
            result = validator([vector], threshold, "full").validate("u0", {})
            ours = gs.guardrails_rule([vector], threshold=threshold, validation_method="full")
            checked += 1
            if isinstance(result, PassResult) is not ours.passed:
                mismatches.append((vector, threshold, type(result).__name__, ours))
    tally.add("Guardrails validator, whole text", checked, mismatches)


def main(arguments):
    if arguments != ["--fetch"]:
        print(__doc__)
        print("Nothing was fetched. To run the check:  python3 check_upstream.py --fetch")
        print()
        for name, address, digest in PINNED_FILES:
            print("%-15s %s\n%-15s SHA-256 %s" % (name, address, "", digest))
        return 0
    trees = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # the files are parsed as they stand
        for name, address, digest in PINNED_FILES:
            trees[name] = ast.parse(fetch(address, digest), filename=address)
    print("fetched %d files; every SHA-256 matches" % len(trees))

    upstream_risk = load(trees["risk score"], "calculate_risk_score", {})
    scanner_space = {
        "Enum": enum.Enum, "split_text_by_sentences": str.split, "LOGGER": Logger(),
        "calculate_risk_score": upstream_risk,
        "_gibberish_labels": ast.literal_eval(
            find(trees["prompt scanner"], "_gibberish_labels").value),
    }
    match_type = load(trees["prompt scanner"], "MatchType", scanner_space)
    scan = load(trees["prompt scanner"], "scan", scanner_space, cls="Gibberish")
    output_scan = load(trees["output scanner"], "scan", {}, cls="Gibberish")
    validator_space = {"PassResult": PassResult, "FailResult": FailResult, "nltk": Nltk}
    methods = {name: load(trees["validator"], name, validator_space, cls="GibberishText")
               for name in ("is_gibberish", "validate_each_sentence", "validate_full_text",
                            "validate")}

    rng = random.Random(20261227)
    vectors = some_vectors(rng, 6000)
    theirs = read_defaults(trees, match_type)
    tally = Tally()
    check_defaults(trees, theirs, tally)
    check_risk_score(upstream_risk, tally)
    check_scanner(scan, match_type, scanner_space, vectors, rng, tally)
    check_validator(methods, vectors, rng, tally)
    check_through_defaults(scan, output_scan, match_type, scanner_space, methods, theirs,
                           vectors, tally)
    return 1 if tally.report() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
