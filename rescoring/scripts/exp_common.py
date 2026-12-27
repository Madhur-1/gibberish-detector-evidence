"""Shared paths, constants and helpers of the re-scoring experiment.

The plan is paper/notes/experiment/plan.md. Its sha256 was recorded before any
log was fetched (paper/notes/experiment/plan.sha256).
"""
import hashlib
import importlib.util
import json
import os

# The project folder: three levels above this file (paper/scripts/experiment).
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", ".."))
OUT = ROOT + "/data/experiment_rescoring"
DOWNLOADS = OUT + "/downloads"
SCORES = OUT + "/scores"
MANIFEST = OUT + "/manifest.json"
PLAN = ROOT + "/paper/notes/experiment/plan.md"
RESULTS_JSON = ROOT + "/paper/notes/experiment/results.json"
RESULTS_MD = ROOT + "/paper/notes/experiment/results.md"
EXAMPLES = ROOT + "/paper/not_for_release/experiment_cut_examples.json"
SCORING_FILE = ROOT + "/release/evidence/scoring/gibberish_scoring.py"

MODEL_ID = "madhurjindal/autonlp-Gibberish-Detector-492513457"
REVISION = "76672dd7d3575f68ab980705bcec975cc62de71c"

MODELS = ("Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct")
SPLITS = ("forget01", "forget05", "forget10")
METHODS = ("GradDiff", "IdkDPO", "IdkNLL", "NPO", "PDU", "RMU", "SatImp", "SimNPO",
           "UNDIAL", "WGA")
SPLIT_N = {"forget01": 40, "forget05": 200, "forget10": 400}
AUTHOR_BLOCK = 20          # TOFU: 20 questions per author, in the data's order

SHORT_LIMIT = 32           # the benchmark's cut on TOFU, special tokens included
LONG_LIMIT = 512           # the classifier's own limit, special tokens included
BATCH = 32                 # the benchmark's batch size for this metric

SEED = 20261227
DRAWS = 2000

# The gate (plan, "The gate, before anything else").
GATE_MEAN = 0.0005         # run mean against the stored aggregate
GATE_ANSWER = 0.001        # per answer, for at least GATE_SHARE of a run's answers
GATE_SHARE = 0.995
GATE_MAX = 0.01            # no answer may be off by more than this
CONTROL_TOL = 1e-5         # negative control: answers that fit in 32 tokens
COMPLEMENT_TOL = 1e-6
RECUR = 0.95               # a difference "recurs" at or above this share of draws


def load_scoring():
    """The study's reference scoring code, imported from its file."""
    spec = importlib.util.spec_from_file_location("gibberish_scoring", SCORING_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha1_text(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def manifest_jobs():
    """One record per run and per reference run, in the manifest's order."""
    with open(MANIFEST, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    seen = {}
    for entry in manifest["entries"]:
        job = seen.setdefault(entry["name"], {
            "name": entry["name"], "kind": entry["kind"], "repo": entry["repo"],
            "commit": entry["commit"], "model": entry["model"], "split": entry["split"],
            "method": entry["method"], "files": {}})
        job["files"][entry["file"]] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
    return list(seen.values())


def log_path(name):
    return os.path.join(DOWNLOADS, name, "TOFU_EVAL.json")


def config_path(name):
    return os.path.join(DOWNLOADS, name, "config.yaml")


def score_path(name):
    return os.path.join(SCORES, name + ".json")


def cell_key(model, split):
    return "%s|%s" % (model, split)
