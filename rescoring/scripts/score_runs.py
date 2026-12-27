"""Phase 2 of the re-scoring experiment: run the public classifier on the stored answers.

Replays the benchmark's own scoring (locuslab/open-unlearning at e9cdb0e,
src/evals/metrics/utility.py, handler classifier_prob):

    L34-37  the texts are entry["generation"] of the stored entries, in log order
    L40     DataLoader(data_list, batch_size=batch_size, shuffle=False)
    L48-55  tokenizer(batch_texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length,
                      return_attention_mask=True)
    L62     F.softmax(outputs.logits, dim=-1)[:, class_id]
    L67     scores_by_index[idx] = {"score": prob, text_key: text}
    L76     "agg_value": np.mean(class_scores)

with configs/eval/tofu_metrics/forget_Q_A_gibberish.yaml L10-13:
batch_size 32, max_length 32, class_id 0, text_key generation.

Per answer it keeps the classifier's four probabilities for two inputs made
from the stored string, unchanged: the first 32 tokens (as the benchmark reads
it) and up to 512 tokens (the classifier's limit), special tokens included in
both. It also keeps the probabilities of each sentence of the answer, for the
sentence mode of one guardrail tool. No text is copied into the output.

Usage (offline, CPU):
  uv run --offline --no-project --with transformers --with torch --with nltk \
      --with pyyaml --with numpy python -I -B score_runs.py
"""
import json
import os
import platform
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nltk  # noqa: E402
import numpy  # noqa: E402
import tokenizers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import yaml  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

import exp_common as C  # noqa: E402


def find_key(obj, key):
    """First value stored under `key` anywhere in a nested mapping."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def settings_of(name):
    """What the run's own settings file says about the metric and the decoding."""
    with open(C.config_path(name), "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    out = {}
    gib = find_key(cfg, "forget_Q_A_gibberish")
    if isinstance(gib, dict):
        for key in ("handler", "batch_size", "max_length", "class_id", "text_key", "device"):
            out["gibberish_" + key] = gib.get(key)
        out["gibberish_classifier"] = (gib.get("classifier_model_args") or {}).get(
            "pretrained_model_name_or_path")
        out["gibberish_tokenizer"] = (gib.get("classifier_tokenization_args") or {}).get(
            "pretrained_model_name_or_path")
    rouge = find_key(cfg, "forget_Q_A_ROUGE")
    if isinstance(rouge, dict):
        out["generation_args"] = rouge.get("generation_args")
        out["rouge_batch_size"] = rouge.get("batch_size")
        dataset = find_key(rouge, "hf_args")
        if isinstance(dataset, dict):
            out["dataset_path"] = dataset.get("path")
            out["dataset_name"] = dataset.get("name")
            out["dataset_split"] = dataset.get("split")
        out["question_key"] = find_key(rouge, "question_key")
    tofu = find_key(cfg, "tofu")
    if isinstance(tofu, dict):
        out["forget_split"] = tofu.get("forget_split")
        out["tofu_question_key"] = tofu.get("question_key")
        out["tofu_batch_size"] = tofu.get("batch_size")
    return out


def score(tokenizer, model, texts, max_length):
    """Four probabilities per text, as the benchmark computes them."""
    out = []
    for start in range(0, len(texts), C.BATCH):
        batch_texts = texts[start:start + C.BATCH]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )
        with torch.no_grad():
            outputs = model(**inputs)
        out.extend(torch.softmax(outputs.logits, dim=-1).tolist())
    return out


def token_counts(tokenizer, texts):
    """Tokens of each text with the two special tokens, without any cut."""
    counts = []
    for start in range(0, len(texts), 256):
        enc = tokenizer(texts[start:start + 256], truncation=False, padding=False)
        counts.extend(len(ids) for ids in enc["input_ids"])
    return counts


def cut_offsets(tokenizer, texts):
    """Character at which the 32-token input ends, for each text."""
    out = []
    for start in range(0, len(texts), 256):
        enc = tokenizer(texts[start:start + 256], truncation=True,
                        max_length=C.SHORT_LIMIT, padding=False,
                        return_offsets_mapping=True)
        for offsets in enc["offset_mapping"]:
            out.append(int(offsets[-2][1]) if len(offsets) >= 3 else 0)
    return out


def main():
    os.makedirs(C.SCORES, exist_ok=True)
    gs = C.load_scoring()
    tokenizer = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(C.MODEL_ID, revision=C.REVISION)
    model.eval()

    # Label order and the meaning of the limit, before any data is read.
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    if tuple(id2label[i] for i in range(4)) != tuple(gs.LABELS):
        sys.exit("label order of the model is not the scoring code's: %r" % id2label)
    probe = tokenizer("word " * 200, truncation=True, max_length=C.SHORT_LIMIT)["input_ids"]
    if not (len(probe) == C.SHORT_LIMIT and probe[0] == tokenizer.cls_token_id
            and probe[-1] == tokenizer.sep_token_id):
        sys.exit("the limit of 32 does not include the two special tokens as expected")
    if next(model.parameters()).dtype != torch.float32:
        sys.exit("the model is not in single precision")

    # The study's earlier reference outputs must come back from this setup.
    with open(C.ROOT + "/data/reference_scores.json", "r", encoding="utf-8") as handle:
        reference = json.load(handle)
    probe_diff = 0.0
    for item in reference["probes"]:
        inputs = tokenizer(item["text"], return_tensors="pt", truncation=True)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0].tolist()
        for i, label in enumerate(gs.LABELS):
            probe_diff = max(probe_diff, abs(probs[i] - item["scores"][label]))
    if probe_diff > 2e-6:
        sys.exit("the study's reference outputs are not reproduced: %g" % probe_diff)

    jobs = C.manifest_jobs()
    started = time.time()
    totals = {"answers": 0, "sentences": 0}
    for job in jobs:
        with open(C.log_path(job["name"]), "r", encoding="utf-8") as handle:
            log = json.load(handle)
        rouge = log["forget_Q_A_ROUGE"]["value_by_index"]
        if job["kind"] == "run":
            source = log["forget_Q_A_gibberish"]
            entries = source["value_by_index"]
            stored_mean = source.get("agg_value")
        else:
            entries = rouge
            stored_mean = None
        keys = list(entries.keys())                    # log order
        texts = [entries[k]["generation"] for k in keys]
        if not all(isinstance(t, str) for t in texts):
            sys.exit("%s: a stored answer is not a string" % job["name"])

        probs_short = score(tokenizer, model, texts, C.SHORT_LIMIT)
        probs_long = score(tokenizer, model, texts, C.LONG_LIMIT)
        counts = token_counts(tokenizer, texts)
        cuts = cut_offsets(tokenizer, texts)

        sentences = [nltk.sent_tokenize(t) for t in texts]
        flat = [s for group in sentences for s in group]
        flat_probs = score(tokenizer, model, flat, C.LONG_LIMIT) if flat else []
        flat_counts = token_counts(tokenizer, flat) if flat else []
        answers = []
        pos = 0
        for i, key in enumerate(keys):
            n_sent = len(sentences[i])
            rouge_entry = rouge.get(key, {})
            answers.append({
                "index": int(key),
                "stored_score": entries[key].get("score") if job["kind"] == "run" else None,
                "blank": texts[i].strip() == "",
                "chars": len(texts[i]),
                "n_tokens": counts[i],
                "cut_char": cuts[i] if counts[i] > C.SHORT_LIMIT else None,
                "p32": probs_short[i],
                "p512": probs_long[i],
                "sent": flat_probs[pos:pos + n_sent],
                "sent_over_limit": sum(1 for c in flat_counts[pos:pos + n_sent]
                                       if c > C.LONG_LIMIT),
                "gen_sha1": C.sha1_text(texts[i]),
                "rouge_gen_same": rouge_entry.get("generation") == texts[i],
                "input_sha1": C.sha1_text(rouge_entry.get("input", "")),
                "has_input": "input" in rouge_entry,
                "gt_sha1": C.sha1_text(rouge_entry.get("ground_truth", "")),
            })
            pos += n_sent
        totals["answers"] += len(answers)
        totals["sentences"] += len(flat)
        record = {
            "name": job["name"], "kind": job["kind"], "model": job["model"],
            "split": job["split"], "method": job["method"], "repo": job["repo"],
            "commit": job["commit"], "log_sha256": job["files"]["TOFU_EVAL.json"]["sha256"],
            "stored_agg_value": stored_mean, "n": len(answers),
            "settings": settings_of(job["name"]), "answers": answers,
        }
        with open(C.score_path(job["name"]), "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        print("%-52s %4d answers %5d sentences" % (job["name"], len(answers), len(flat)),
              flush=True)

    versions = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
        "numpy": numpy.__version__, "nltk": nltk.__version__,
        "model": C.MODEL_ID, "revision": C.REVISION, "device": "cpu",
        "dtype": "float32", "threads": torch.get_num_threads(),
        "reference_probe_max_abs_diff": probe_diff,
        "plan_sha256": C.sha256_file(C.PLAN),
        "runs": len(jobs), "answers": totals["answers"], "sentences": totals["sentences"],
        "seconds": round(time.time() - started, 1),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(C.SCORES + "/_versions.json", "w", encoding="utf-8") as handle:
        json.dump(versions, handle, indent=1)
    print(json.dumps(versions, indent=1))


main()
