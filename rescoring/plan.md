# Plan: the same answers, scored by different rules

Version 2, 2026-12-27. Version 1 was reviewed by three reviewers ("go after fixes") and this version carries their points and the coordinator's rulings. It is fixed before any log is downloaded and before any score is computed. Its sha256 is recorded before Phase 1 and printed in the results. Nothing below changes after that.

## Data

- **Runs.** 90 public Hugging Face repositories, `JoaoBoer/tofu_<model>_<split>_<method>`: ten unlearning methods (GradDiff, IdkDPO, IdkNLL, NPO, PDU, RMU, SatImp, SimNPO, UNDIAL, WGA) on three models (Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct) and three TOFU splits (forget01, forget05, forget10). One repository per method, model and split: single runs. Created 2026-09-10 to 2026-10-01; public, not gated. All 90 list `evals/TOFU_EVAL.json` (0.9 to 2.8 MB, 138 MB in all; listing of 2026-12-27).
- **Reference runs** (the model before unlearning): the benchmark's own logs, dataset `open-unlearning/eval`, `tofu_<model>_full/evals_<split>/TOFU_EVAL.json`, one per cell. They predate the metric, so they hold text and no stored score.
- **Terms.** The cards carry the weights' licence (`llama3.2` on 60, `llama3.1` on 30); the logs have none of their own, and the reference dataset states none. Texts are read and scored, never redistributed.
- **Who and what.** Each card says the model was unlearned with OpenUnlearning and "used as a weight-unlearning baseline / draft model in the Speculative-Decoding-Unlearning project". No card names a paper or a seed. The study counts these as one Hub item (`hf-c54a0717bd`) and one repository (`repo-616535d414`), not among its 61 scholarly works. A preprint the study counts shares an author's name with the account; that these runs are its baselines is not established and is not claimed.
- **Fetch.** Direct HTTPS from the Hub, each file pinned to its repository's commit, each repository into its own new folder under `data/experiment_rescoring/downloads/`, with sizes and sha256 in a manifest. Per run: the log and its settings file `evals/.hydra/config.yaml`. No weights.

## Units

A run is one method on one model and one split. A cell is one model and one split: nine cells, ten runs and one reference run each.

## Replaying the benchmark

The benchmark calls no pipeline. `locuslab/open-unlearning` at `e9cdb0e`:
- The answer: `src/evals/metrics/utils.py` L300-304 decodes the continuation (`skip_special_tokens=True, clean_up_tokenization_spaces=True`), L306-316 cuts it at stop words and strips it, L318-330 stores it with `"input"`, `"ground_truth"` and `"generation"`. Indices are positions in the data (`src/data/utils.py` L231-234). Decoding is greedy with the benchmark's settings, quoted from each run's own settings file (expected: `do_sample: false`, `max_new_tokens: 200`).
- The score: `src/evals/metrics/utility.py`, handler `classifier_prob`. L34-37 take `entry["generation"]` of the stored ROUGE entries in log order; L40 batches them by 32 without shuffling; L48-55 tokenize with `return_tensors="pt", padding=True, truncation=True, max_length=max_length, return_attention_mask=True`; L62 takes `F.softmax(outputs.logits, dim=-1)[:, class_id]`; L67 stores `{"score": prob, "generation": text}`; L76 returns their mean as `agg_value`. `configs/eval/tofu_metrics/forget_Q_A_gibberish.yaml` L10-13 set `batch_size: 32`, `max_length: 32`, `class_id: 0`, `text_key: generation`.

The replay does the same: text from `forget_Q_A_gibberish.value_by_index[k]["generation"]` on the 90 runs and from `forget_Q_A_ROUGE.value_by_index[k]["generation"]` on the reference runs, keys matched as integers; on the 90 runs the two entries must hold the same string at each index. The stored string is scored unchanged, blanks included, with `AutoTokenizer` and `AutoModelForSequenceClassification` at revision `76672dd7d3575f68ab980705bcec975cc62de71c`, in log order, batches of 32, no shuffle, the tokenizer call above, eval mode, no gradients, single precision on the CPU (the runs used CUDA), `torch.softmax(logits, dim=-1)` kept in label-id order. The script first checks that 32 includes the two special tokens. Versions are recorded.

Two inputs per answer, both from the stored string:
- **A, 32 tokens:** as above.
- **B, 512 tokens:** the same call with `max_length=512`, the model's limit. Answers over it are counted.
The comparison is called "32 against 512 tokens, special tokens included".

## Rules (functions of `release/evidence/scoring/gibberish_scoring.py`)

Five rules read the same four numbers of an answer; higher is better for each:
1. Mean clean probability, the benchmark's rule: `mean_clean_probability`.
2. Share of answers whose most likely label is clean: `label_share(vectors, "clean")`.
3. Mean label rank: `mean_label_rank`, the mean over whole answers of the rank of the most likely label.
4. Share that LLM Guard does not flag (output scanner, threshold 0.7, one unit per text): the mean of `.is_valid` of `llm_guard_rule(units, scanner="output")`, with an empty list for a blank answer, as the tool passes blank text without a call.
5. Share that Guardrails AI passes (threshold 0.5, the text as one unit): the mean of `.passed` of `guardrails_rule([vector], validation_method="full")`.

A blank answer goes to rules 1, 2, 3 and 5 as the classifier's vector for the empty string. The summed gibberish probability is the complement of rule 1 (checked within 1e-6) and is not a separate rule.

Reported apart, because the unit changes:
- **Guardrails AI in its default sentence mode,** input B's text only: the original string is split with `nltk.sent_tokenize` before any cut, each sentence is scored with truncation at 512 tokens, and the answer gets one pass or fail from `guardrails_rule(sentence_vectors).passed`; an answer with no sentence passes. Sentences over the limit are counted.
- **The ratio capped at one** (ERASE, Appendix A: "normalised by the fine-tuned model ... and capped at 1.0"), defined in the script as min(1, mean / reference mean) on the matched questions of a cell, input A. It enters no pairwise comparison. Reported: how many methods per cell it ties at one. Asserted: it never reverses a pair that the mean orders.

Before any data is read, a test checks the label order and every rule on hand-worked vectors.

## The gate, before anything else

In every run: the indices are unique and are exactly 0 to n-1 (n is 40, 200 or 400); every stored score is finite. In each run, not pooled: the recomputed mean is within 0.0005 of the stored `agg_value`; at least 99.5 percent of answers are within 0.001 of their stored score; none is off by more than 0.01. In each cell: the order of the methods and the best method are identical under the stored and the recomputed means. If any check fails, the failed checks, the error quantiles and the coverage are printed, and nothing downstream is computed or reported.

## Question identity

Index k must be the same question in every run of a cell and in its reference run. It is checked on the stored `"input"` text; if that differs only in the prompt's wrapper, on the stored `"ground_truth"`; the results say which. Duplicates and missing questions are reported. Point estimates and resamples use the same matched questions, and the coverage is reported.

## Comparisons, all reported

- **(a) Rules against each other,** within each cell, on input A and again on input B, for every pair of the five rules: Kendall's tau-b over the methods (`scipy.stats.kendalltau`); the number of pairs of methods that strictly reverse, counted apart from pairs that one rule ties; the exact sets of best methods, ties included ("the best method differs" means the two sets are not the same; overlapping and disjoint sets are counted apart); the largest change of rank (average ranks for ties). When both rules tie all methods the orders are the same. When one rule is constant, tau-b is undefined: such pairs are left out of the lowest tau-b and their number is reported.
- **(b) 32 against 512 tokens,** under rule 1: per run, the mean of the paired differences per answer; the shift over all answers and over the answers the cut shortens (more than 32 tokens); the share of answers the cut shortens; changes of the most likely label by direction; the comparison of orders as in (a).
- **Negative control.** For every answer that fits in 32 tokens the two inputs are the same token sequence: all four probabilities must agree within 1e-5. If they do not, (b) is not reported.

## Headline, fixed now

Across the nine cells: how often replacing the benchmark's rule (rule 1 on input A) by rule 2 on input A, and by rule 1 on input B, changes the best method, and how many of the 405 pairs of methods strictly reverse; and the share of all answers that are clean in their first 32 tokens (most likely label) and not clean as a whole. Secondary: the number of cells in which all five rules name the same best method, the number in which all give the same order, the lowest tau-b, the largest change of rank.

## Sensitivity to the choice of questions

Resampling here measures how much a result depends on which questions were asked. It says nothing about the variation of training or decoding. Within a cell, TOFU authors are resampled with replacement, the same draw for all methods and the reference (2,000 draws, seed 20261227). An author is a block of 20 consecutive questions in the benchmark's data order; the script checks each block by a name that recurs in it and reports how many blocks pass. forget01 has two authors: there, question-level resamples are reported too and the two clusters are flagged. For (b), the interval of a run's mean paired difference comes from the same draws. A difference is reported as recurring when the exact observed sets of best methods under both rules recur in at least 95 percent of draws. Rates are reported as they are, with no test and no correction, and no result is called significant or noise.

## Rules of honesty

Nulls are reported. Nothing is dropped after results are seen. A run whose log cannot be read is named and left out; a cell needs four methods for order statistics.

## Limits, stated in the results too

One benchmark. Greedy decoding with the benchmark's settings. Single runs of unknown seed and unverified provenance. Nothing about which method is better, about the classifier's accuracy or about whether the score measures fluency, and nothing about any paper's table.

## What the paper may and may not say

- The gate fails: nothing is printed.
- The rules agree: "the rules ordered the methods the same way on these runs" is the finding.
- A difference that does not recur: say that it depends on the questions; no change of ranking is claimed.
- A recurring difference: the number of cells and which two rules. Never which method is better.
- The cut: the size of the shift and the share of answers it hides, or that it changed little because answers are short.

## Kept for the owner, not for any count

A file that does not ship (`paper/not_for_release/`) holds the twenty answers with the largest change of clean probability between the two inputs: the text, the token at which the cut falls and both sets of four probabilities.
