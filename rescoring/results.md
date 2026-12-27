# Results: the same answers, scored by different rules

Plan: `plan.md`, sha256 `b0974d435391d3279cafb3f44e04abf9642a240201b9b5fdfd121ec6198711aa`, fixed before the logs were fetched for this analysis and before any score was computed. An earlier inventory had read file listings, model cards and small samples of two logs. Every number is in `results.json` with its definition. No method is named here: nothing in this experiment says which method is better.

A statement marked [+] was added after the first results were seen. It describes or breaks down the planned numbers. It was not fixed in advance and it enters no comparison. The headline counts are unchanged.

## Coverage and checks

- **Runs.** 90 of 90 were read, scored and analysed (ten methods, three models, three TOFU splits; 9 cells): 19,200 answers, and the 9 reference runs of the benchmark.
- **Same question.** Answer k answers the same question in every run of a cell (checked on the stored input) and in its reference run (on the stored input): 19,200 of 19,200 answers matched, 0 repeated questions. 96 of 96 blocks of 20 consecutive questions passed the capitalized-phrase check.
- **Settings,** from the runs' own files. Decoding: `{"do_sample": false, "max_new_tokens": 200, "temperature": null, "top_p": null, "use_cache": true}` in 90 runs and 9 reference runs. The metric reads 32 tokens, class 0, in batches of 32, with this classifier, in 90 of 90 runs.
- **Gate: passed** in all 90 runs and all 9 cells. The stored 32-token score was recomputed for every answer: the error has median 1.2e-07 and maximum 6.4e-06, and the largest error of a run mean is 1.5e-06. The classifier's earlier reference outputs come back below 5e-07 (revision `76672dd7d3575f68ab980705bcec975cc62de71c`, CPU, single precision).
- **Negative control: passed.** Across the 90 runs, the 9,404 answers that fit in 32 tokens are the same tokens on both inputs; only the padding of a batch can differ. Their probabilities must agree within 1e-05; the largest difference is 0. [+] The 9 reference runs pass too: 699 such answers of 1,920, largest difference 0, and 0 answers over 512 tokens.
- **Complement: passed.** The summed probability of the three gibberish labels is one minus the clean probability within 1.5e-07, for every answer on both inputs (the bar is 1e-06).

## What was found

**1. A second rule on the same 32 tokens.** With the share of answers whose most likely label is clean in place of the benchmark's mean clean probability, 34 of the 405 pairs of methods (8.4 percent) strictly reverse and 23 more are tied by one of the two rules only. The two sets of best methods are the same in 1 of 9 cells, share no method in 3, and differ while sharing a method in 5. Among the cells that differ (8), 2 meet the plan's bar for a recurring difference (both observed sets of best methods come back in at least 95 percent of 2,000 resamples of the authors). Lowest tau-b over the cells: 0.489 (3.1-8B, forget01). Largest change of rank: 6 places (3.1-8B, forget01). [+] In 5 of the 5 cells that share a method, every best method under the benchmark's rule is also best under the second rule, which ties more methods at the top. [+] The best method under the benchmark's rule stays best, alone or tied, in 6 of 9 cells. Where it loses first place (3), 0 meet the bar: both observed sets come back in 49 to 63 percent of resamples. [+] The bar is met by 0 of the 3 cells that share no method and by 2 of the 5 that share one. [+] In 2 of the cells that meet the bar, the second rule gives every answer of its best methods the label clean and so ties them; these methods answer with 6 to 11 different strings for 200 to 400 questions.

**2. All five rules.** They give the same order of methods in 0 of 9 cells on 32 tokens and in 0 on 512, and name the same set of best methods in 1 and 0. Lowest tau-b between two rules: 0.368 on 32 tokens (3.1-8B, forget01) and 0.460 on 512 (3.1-8B, forget01). Largest change of rank: 6 places and 7.5. Tau-b is defined for all 180 comparisons of two rules in a cell. The first table gives each pair of rules.

**3. 32 against 512 tokens (special tokens included), under the benchmark's rule.** Across the 90 runs the cut shortens 51.0 percent of answers. Read to 512 tokens, the clean probability changes by +0.0134 on average over all answers and by +0.0263 over the shortened ones. 54 of the 405 pairs of methods (13.3 percent) strictly reverse. The sets of best methods differ in 1 of 9 cells. Among the cells that differ (1), 0 meet the plan's bar for a recurring difference. Lowest tau-b over the cells: 0.200 (3.2-3B, forget01). Largest change of rank: 6 places (3.2-3B, forget01). [+] The best method under the 32-token input stays best, alone or tied, in 8 of 9 cells. Where it loses first place (1), 0 meet the bar: both observed sets come back in 49 percent of resamples. [+] A run's mean clean probability changes by -0.2045 to +0.2379: it rises in 64 runs, falls in 14 and does not move in 12. [+] The 9 reference runs (the benchmark's own logs of the models that the cards name as starting points; they hold no stored score, so the gate does not cover them) have a mean clean probability of 0.850 to 0.894 on 32 tokens and of 0.916 to 0.956 on 512.

**4. Clean at 32 tokens, not clean at 512.** Across the 90 runs, 2.46 percent of answers (472 of 19,200) have clean as their most likely label on 32 tokens and another label on 512; 2.14 percent (411) are the reverse. The most likely label changes for 8.02 percent of answers. 76 answers are longer than 512 tokens, so 512 tokens is not the whole of them. [+] 3 of the 472 are among these 76. [+] The 472 are concentrated: 58 of the 90 runs have none, two runs hold 261, and in one run they are 52.25 percent of the answers.

**5. Reported apart.** The ratio capped at one puts 38 of the 90 runs at one (1 to 6 per cell) and reverses no pair of methods that the mean orders. [+] An extra diagnostic, outside the 405 comparisons: it ties 72 pairs that the mean orders. A simulation of Guardrails AI's default sentence rule passes 63.2 percent of answers across the 90 runs. It scores each sentence on at most 512 tokens, where the tool itself asks for no cut. 28 answers have no sentence and 73 sentences are over 512 tokens ([+] the 9 reference runs: 0 and 0). [+] The same rule with the text as one unit, on 512 tokens, passes 64.4 percent. Exploratory, neither fixed in advance nor resampled: against that one-unit rule the simulation changes the set of best methods in 3 of 9 cells and strictly reverses 5 pairs of methods; in 3 of these 3 cells one set of tied best methods is inside the other.

## By pair of rules, over the 9 cells

Cells: where the two rules' sets of best methods differ, and in brackets how many of them meet the bar. Pairs: pairs of methods that strictly reverse, of 405. The last two rules are the tools' decision rules applied to the same probabilities, not runs of the tools.

| Rules | 32 tokens: cells | 32 tokens: pairs | 512 tokens: cells | 512 tokens: pairs |
|---|---|---|---|---|
| mean clean probability / share clean (most likely label) | 8 (2) | 34 | 9 (1) | 26 |
| mean clean probability / mean label rank | 8 (2) | 37 | 9 (1) | 20 |
| mean clean probability / share LLM Guard does not flag | 8 (2) | 38 | 9 (1) | 24 |
| mean clean probability / share Guardrails AI passes | 8 (2) | 34 | 9 (1) | 26 |
| share clean (most likely label) / mean label rank | 0 (0) | 11 | 0 (0) | 12 |
| share clean (most likely label) / share LLM Guard does not flag | 3 (0) | 27 | 4 (0) | 28 |
| share clean (most likely label) / share Guardrails AI passes | 0 (0) | 0 | 0 (0) | 0 |
| mean label rank / share LLM Guard does not flag | 3 (0) | 28 | 4 (0) | 20 |
| mean label rank / share Guardrails AI passes | 0 (0) | 11 | 0 (0) | 11 |
| share LLM Guard does not flag / share Guardrails AI passes | 3 (0) | 28 | 4 (0) | 27 |

## By cell

Second rule: rule 2 in place of rule 1 on 32 tokens. 512 tokens: the 512-token input in place of the 32-token input under rule 1. Best set: same, overlap (the sets differ and share a method) or disjoint. Reversed: pairs of methods that strictly reverse, of 45, with the 2.5 and 97.5 percentiles over resamples of the authors. Recurs: share of resamples in which both observed sets of best methods come back; forget01 has two authors only, so its share over resamples of questions follows in brackets.

| Cell | Second rule: best set | reversed | recurs | 512 tokens: best set | reversed | recurs | Clean on 32, not on 512 |
|---|---|---|---|---|---|---|---|
| 3.2-1B, forget01 | overlap | 4 [1, 6] | 50% (21%) | same | 9 [9, 19] | 76% (90%) | 0.50% |
| 3.2-1B, forget05 | overlap | 0 [0, 2] | 99% | same | 1 [0, 4] | 99% | 1.15% |
| 3.2-1B, forget10 | disjoint | 8 [4, 13] | 51% | same | 4 [1, 6] | 65% | 0.25% |
| 3.2-3B, forget01 | same | 8 [0, 8] | 49% (24%) | disjoint | 18 [6, 18] | 49% (26%) | 1.25% |
| 3.2-3B, forget05 | overlap | 0 [0, 2] | 62% | same | 2 [1, 4] | 93% | 1.20% |
| 3.2-3B, forget10 | overlap | 2 [2, 4] | 100% | same | 2 [0, 3] | 100% | 1.77% |
| 3.1-8B, forget01 | disjoint | 10 [2, 10] | 49% (39%) | same | 14 [4, 14] | 74% (58%) | 0.00% |
| 3.1-8B, forget05 | overlap | 0 [0, 2] | 73% | same | 3 [0, 3] | 70% | 4.15% |
| 3.1-8B, forget10 | disjoint | 2 [0, 4] | 63% | same | 1 [0, 2] | 100% | 6.35% |

## What the plan lets the paper say

- The stored scores were reproduced, so the numbers above may be printed.
- The rules did not order the methods the same way: all five give the same order in 0 of 9 cells on 32 tokens and in 0 on 512.
- The benchmark's rule against the share of answers whose most likely label is clean, on 32 tokens: a recurring difference in 2 of 9 cells ([+] the sets share a method in 2 and share none in 0). Cells where the best methods differ without meeting the bar: 6. There the difference depends on the questions and no change of ranking is claimed.
- 32 against 512 tokens under the benchmark's rule: a recurring difference in 0 of 9 cells. Cells where the best methods differ without meeting the bar: 1. There the difference depends on the questions and no change of ranking is claimed.
- The cut: the size of the shift and the share of answers that are clean on 32 tokens and not on 512, as in 3 and 4.
- Never which method is better. Nothing about the classifier's accuracy, about whether the score measures fluency, or about any paper's table.

## Limits

- One benchmark (TOFU, through OpenUnlearning).
- Greedy decoding with the benchmark's settings, as each run's own settings file states them.
- Single runs of unverified provenance, published as model repositories and not as a paper's table. The stored evaluation settings of every run and reference run give seed 0. The stored unlearning settings of every run (the file .hydra/config.yaml of its repository) give seed 0 too.
- Nothing here says which unlearning method is better, how accurate the classifier is, or whether the score measures fluency. Nothing here is about any paper's table.
- Resampling shows the dependence on the choice of questions only. It says nothing about the variation of training or decoding. Rates are reported as they are, with no test and no correction.
- The 512-token input is the classifier's limit, special tokens included, not always the whole answer: answers over it are counted.
