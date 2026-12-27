# How is the gibberish or fluency score computed?

The classifier `madhurjindal/autonlp-Gibberish-Detector-492513457` returns four probabilities for a text: clean, mild gibberish, noise and word salad. Works turn them into a number or a decision by six conventions. `gibberish_scoring.py` writes each convention down as small functions that name the source they follow.

The six names are the ones used in the `scoring_convention` column of `../works.csv`. They cover 49 of its 61 works. Of the other 12, 9 state no rule (`not_stated`) and 3 do not run the model (`none`).

Tools have rules beyond these six. Three of them are named under "Not covered".

## The six conventions

| Convention | What it returns | Who uses it | Where it is defined |
|---|---|---|---|
| `clean_probability` | The probability of clean for one text, and its mean over texts. Higher is better. | OpenUnlearning (its gibberish metric, called fluency in its paper) and AltPO (Text Cleanness). | `locuslab/open-unlearning` at `e9cdb0ec`: `src/evals/metrics/utility.py` L62 and L76. `molereddy/Alternate-Preference-Optimization` at `c9b78bd8`: `utils.py` L110 and L128. |
| `gibberish_probability` | One minus the probability of clean. When the four probabilities sum to one, that is the summed probability of the three gibberish labels. The penalty is minus that sum, from -1 to 0. | LAION llmdq (gibberish score) and Curiosity-driven Red-teaming (gibberish penalty). | `LAION-AI/riverbed` at `c05b6a71`: `llm-data-quality/llmdq/scorer/implementation.py` L72-73. `Improbable-AI/curiosity_redteam` at `14ae09d7`: `clean_reward.py` L19-22. |
| `top_label` | The most likely label and its probability. Also a flag for any label but clean, and a share over texts. | The `transformers` pipeline by default, is-nonsense-mcp (`detect`) and the climate NLP toolbox (share per dataset, on its training split). | `huggingface/transformers` v4.51.3: `src/transformers/pipelines/text_classification.py` L226-227. `strawgate/py-mcp-collection` at `0592762f`: `is-nonsense-mcp/src/is_nonsense_mcp/main.py` L82-83. `tcalamai/acl_climateNLPtoolbox` at `9f541fc9`: `experiments/postprocessing_Dataset_Statistics_for_paper.ipynb`, cell 13. |
| `label_rank` | The rank of the most likely label: 0 noise, 1 word salad, 2 mild gibberish, 3 clean. Then a plain mean over sentences or texts. | Bias Amplification (text quality index) and SCPL (Generation Quality). | Bias Amplification, IJCNLP-AACL 2025 (`2025.ijcnlp-long.8`), Section 3.5. SCPL, ACL 2026 (`2026.acl-long.1561`), Section 5.1. |
| `llm_guard_rule` | Valid or not, and a risk score from -1 to 1. A text is invalid above 0.97 as a prompt and above 0.7 as an output. The function also returns the score behind the decision, rounded to two decimals. The tool only writes that score to its log. | The Gibberish scanner of LLM Guard at tag v0.3.16. | `protectai/llm-guard` at `32b14a4a`: `llm_guard/input_scanners/gibberish.py` L83-110, `llm_guard/output_scanners/gibberish.py` L18, `llm_guard/util.py` L132-142. |
| `guardrails_rule` | Pass or fail. A sentence passes when its most likely label is clean with a probability above 0.5. The function also returns the positions of the failing sentences. The tool returns a result object that names them as text. | The `gibberish_text` validator of Guardrails AI. | `guardrails-ai/gibberish_text` at `86aac61c`: `validator/main.py` L82-85 and L93-127. |

The docstrings of the six conventions name their sources and list what the functions leave out, such as a cut of the text or a rounding step. A function that shares its source with the one before it points there. For code, a source is the repository, the file, the lines and the full commit, and line numbers are those of the file at that commit. For `label_rank` and its mean, the source is the papers' own text. `check_probabilities` is this file's own input check and has no source.

Three things to know before comparing numbers:

- The pipeline does not return the scores in label order. Called with `top_k=None`, it sorts the four labels by score, highest first (`huggingface/transformers` v4.51.3, `src/transformers/pipelines/text_classification.py` L229-233). The functions expect the order of the model's config: clean, mild gibberish, noise, word salad. Pass the pipeline's output through `from_label_scores` first. It goes by the label names and refuses a missing, an unknown or a repeated label.
- The score of LLM Guard is not the summed gibberish probability. With a gibberish label on top, it is that one label's probability.
- The two thresholds point opposite ways. In Guardrails AI a higher threshold fails more text. In LLM Guard a higher threshold flags less.

## Example

```python
from gibberish_scoring import (softmax, from_label_scores, clean_probability,
                               llm_guard_rule, guardrails_rule)

probs = softmax([0.0, 1.5, -2.2, 0.5])      # four made-up logits for one text
print(round(clean_probability(probs), 3))   # 0.138
print(llm_guard_rule([probs]).is_valid)     # True: the score 0.62 is not above 0.97
print(guardrails_rule([probs]).passed)      # False: the top label is mild gibberish

# Made-up output of the pipeline with top_k=None: sorted by score, so go by the labels.
scores = [{"label": "noise", "score": 0.7}, {"label": "clean", "score": 0.2},
          {"label": "word salad", "score": 0.06}, {"label": "mild gibberish", "score": 0.04}]
print(from_label_scores(scores))            # (0.2, 0.04, 0.7, 0.06)
```

One vector, two verdicts: LLM Guard passes the first text and Guardrails AI fails it.

## Tests

From this folder:

```
python3 test_gibberish_scoring.py
```

From the folder above it: `python3 -I -B -m unittest discover -s scoring`.

144 tests, standard library only, no model run. They hold:

- The classifier's recorded output for six named texts, keyed by label name. Noise and word salad are on top of two of them. For three of the texts, the tests hold what each rule gives, as worked by hand in the study's notes.
- Hand-worked cases and edges: ties, an exact half in rounding, a score that rounds onto a threshold, a sum that is 0.01 off, NaN, a zero denominator, a generator as input.
- The identities between the conventions, on probabilities that sum to one exactly.
- Vectors on which two conventions give two verdicts.
- The pinned values, repeated so that an edit by mistake fails. These cannot tell whether a value was read right.

```
python3 check_upstream.py --fetch
```

An opt-in check, off by default because it fetches. Run it from this folder too. In plain words: it downloads four source files of the two tools, each pinned to a full commit and checked by SHA-256 before use, and runs eight of their definitions on your machine. The files are those of LLM Guard and Guardrails AI on `raw.githubusercontent.com`. Then it compares the defaults in those files with the constants and the function defaults here, and runs the tools' own functions against this code on about 610,000 cases, with thresholds passed in and with every default left in place. It keeps none of their code and writes nothing to disk. Without `--fetch` it only prints what it would fetch.

## What the code does not do

- It does not run the model. You bring the four probabilities, or the four logits and `softmax`, or the pipeline's labelled scores and `from_label_scores`.
- It does not reproduce the numbers of any paper.
- It does not cut or split a text. Each tool does that before the classifier, so do it first, the same way. `CLASSIFIER_INPUT_LIMITS` lists the limits. OpenUnlearning cuts at 32 tokens on TOFU (since commit `679dd0d6` of 2025-05-22, 512 before) and at 512 on MUSE. AltPO cuts at 256. LLM Guard cuts at 512. The settings file of the LLM Guard API sets 256 for prompts, and that limit can reach its output scanner too (read, not run). Guardrails AI and is-nonsense-mcp set no limit, so there the model's own limit of 512 tokens still holds.
- It does not work in the tools' precision. It works in double precision and the pipeline in single precision, so a verdict that rests on rounding can flip at the edge: 0.975 rounds to 0.98 in single precision and to 0.97 in double precision.
- It does not insist on a sum of exactly one. The sum may be off by up to 0.01, so that rounded values pass. On such input the penalty can reach -1.01, and the identities between the conventions hold only to within that tolerance.

## Not covered

- The Cleanness Indistinguishability of AltPO. It is a two-sample test on two sets of scores, which the standard library does not have. AltPO's script also rounds the mean to three decimals (`utils.py` L128). This file returns the mean unrounded.
- The normalized score of DRAGON (ICLR 2026, arXiv 2511.05784). The paper gives the detector's output "a score from 0 (noise) to 3 (clean)" and says that this score "is normalized" inside a larger metric (Appendix C.2.2). The proceedings version adds the range: "we first normalize it to [0, 1]" (Appendix D.8). Neither prints a formula for that step.
- The filter of LAION llmdq. It drops a row when the gibberish score is at or above a set threshold (`LAION-AI/riverbed` at `c05b6a71`: `llm-data-quality/llmdq/scorefilter/implementation.py` L23-24). The example in its README and its two test settings put that threshold at 0.1, with direction `le` (`llm-data-quality/README.md` L66-68; `llm-data-quality/test_data/test_config.yaml` and `test_config_gpu.yaml`, L43-45 of each). The same example and settings cut the input at 512 tokens (README L47; L18 of each settings file; passed to the pipeline in `llm-data-quality/llmdq/scorer/base.py` L40-41). The scorer class's own default is 1,024 (`llm-data-quality/llmdq/scorer/implementation.py` L66). To apply the filter, compare `gibberish_probability` with the threshold yourself.
- Composite scores, such as a harmonic mean of fluency and model utility, and any rescaling before a number is reported. They need numbers that do not come from this classifier.
- LLM Guard at other tags. The functions follow tag v0.3.16 only, read in the repository. The package files on PyPI were not opened. It is the first tag with this risk score: at tag v0.3.15 valid text gets 0.0 and flagged text gets 1.0. The prompt default was 0.7 at tags v0.3.10 and v0.3.12, and it is 0.97 from tag v0.3.13 on.
- The rule of RagaAI LLM Hub. Its score is 0 when the most likely label is clean, and that label's probability otherwise. A prompt fails when the score is at or above 0.5 (`raga-ai-hub/raga-llm-hub` at commit `4ad51d58d007bb1bea04a0e871e58ad9150169ee`: `src/raga_llm_hub/guardrails/gibberish.py` L14, L36-39 and L45).
- The rule of UltraGuard. It forms the score as LLM Guard does, but rounds it to four decimals, not two, and its default threshold is 0.9 for prompts and for outputs (release 0.1.5 on PyPI, source archive: `ultraguard/scanner/scanners/input/gibberish.py` L53, L125-128 and L134; `ultraguard/scanner/scanners/output/gibberish.py` L32). So `llm_guard_rule` with a threshold of 0.9 can give another verdict at a rounding edge. Its risk score was not read.
- The rule of the Infosys Responsible AI Toolkit. It takes the most likely label and its probability, rounded to two decimals: of the whole text up to 500 tokens, and of each sentence of a longer text. For a longer text it then picks one sentence: the first with the most severe gibberish label among the sentences with a probability of 0.7 or more, or else the sentence with the highest probability. The text fails only when the label of the whole text, or of that sentence, is noise and its rounded probability is above the threshold, which is 0.7 in the settings of the toolkit's own front end; the server has no default (`Infosys/Infosys-Responsible-AI-Toolkit` at commit `07768eaf74290401e9499f6bb64ab9e0dfbedb37`: `responsible-ai-moderationmodel/src/service/gibberish_service.py` L65, L70-78 and L81-103; `responsible-ai-moderationlayer/src/service/service.py` L850-852 and L1012; `responsible-ai-mfe/src/app/fm-moderation/fm-moderation.component.ts` L1907-1925 and L1969-1977). Read, not run.
- The rules and thresholds of other works and tools. Only the six conventions in the table are written down. Where a work or a tool calls LLM Guard or Guardrails AI with its own threshold, pass that threshold to the function.
