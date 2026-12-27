# Gibberish Detector: where it is cited and used

Version 0.1. Evidence checked up to 2026-12-27.

## What this is

A list of public works, tools and code repositories that cite or run the Hugging Face model
`madhurjindal/autonlp-Gibberish-Detector-492513457`. Every row has a public link to its source.
Works and tools also carry a short exact quote from the source.

This is the data release of the paper "Gibberish Detector: High-Accuracy Text Classification Model". It is kept at https://github.com/Madhur-1/gibberish-detector-evidence.

| File | Rows | What it holds |
|---|---:|---|
| `works.csv`, `works.jsonl` | 61 | Scholarly works that name the model or ran it through a framework |
| `tools.csv` | 26 | Tools and packages that run the model, or name it in an example |
| `repositories.csv` | 328 | Code repositories that run, name, list or compare the model. Forks and mirrors are left out |

`tools.csv` has 26 rows of tools and packages. 25 have a feature of their own that runs the model: the `status` is `default`, `only model` or `optional`. 1 names the model in an example only.

Two folders come with the list. `scoring/` holds reference code for the scoring conventions. `rescoring/` holds the paper's re-scoring of public unlearning runs: the plan, the code and the results. Each has a section below.

Only confirmed rows are here. Items that the study holds as probable or unverified are left out.
Products are not in this version. A submission that has not appeared at a venue is listed as an OpenReview submission, type preprint.
Where the passage is only in an anonymous submission, the authors are given as Anonymous and the row links to that submission only.

## How it was made

1. AI search agents, run by the model's author, looked for the model's ID, URL, DOI and citation title in scholarly indexes, publisher sites, preprint servers, code hosts, package registries, the Hugging Face Hub and the open web.
2. A row was kept only with a URL and an exact quote read in the source itself. A search snippet was never enough.
3. Rows for the same item were merged. A preprint and its published version are one work. A thesis and a paper stay two.
4. Each scholarly work then went to two independent AI reviewers, reviewer A and reviewer B, each built on a different underlying model. Each opened the source again and labelled the work without seeing the other's answer.
5. Where the two disagreed, an adjudicator built on yet another model ruled. One search agent was built on the same underlying model as reviewer A. It is among the finders of 1 row here: `sch-2323355457`. Other agents found that row too.
6. 1 work could be opened only in a browser, so it had no such review. The model's author read it and copied the passage. That row says so.
7. A work that ran the model through a framework is confirmed only when three things were seen: the work's own text says it used the feature, the framework's source or the work's own code loads this model in that feature, and it did so at the time.
8. Each tool and repository was opened again by a separate AI verifier or by the same two reviewers. The `checked_by` column says which. A `runs it` label from one verifier alone is less sure: read it as an upper bound. Each tool's status and day of adoption were read by both reviewers, and one definition was applied to every row. Of the 26 rows, 20 rest on the two reviewers, 5 on the definition and 1 on the adjudicator's ruling.
9. Quotes are exact and at most 40 words. Only layout is repaired: line breaks from PDF text are removed, also inside the model's ID and URL, and a footnote number stuck to the model's ID is set apart. "[...]" marks a cut or a jump between two passages.
10. A script builds these files from the study's ledger and checks them: no empty required field, no long quote, confirmed rows only.

## Definitions

- **Names the model.** The work's own text holds the model ID, its URL, its DOI or a reference entry for it.
- **Ran it through a framework.** The work does not name the model. It runs a feature of LLM Guard, Guardrails AI or OpenUnlearning that loads this model, or its own copy of that feature. The features are the Gibberish scanner of LLM Guard, the GibberishText validator of Guardrails AI and the gibberish (fluency) metric of OpenUnlearning, which is optional.
- **Confirmed.** The source was opened and the passage was seen in it, by the checkers named in the row.
- **Use.** `used in the method`: the work runs the model in its method or its evaluation. `compared against`: it tests the model or compares against it. `mentioned`: it names the model and does not run it.
- **Field.** Set by rule. The framework decides first: OpenUnlearning gives machine unlearning, LLM Guard and Guardrails give guardrails. Otherwise keywords in the title decide, then keywords in the quotes. A work that fits none is `evaluation` if it runs or compares the model, and `other` if it only names it. The `field_basis` column shows the rule that fired.
- **Reference form.** How the work points to the model: a reference entry under the model card's title ("Gibberish detector: High-accuracy text classification model"), a reference entry under another title, a footnote URL, the model ID in the text, or none.
- **Scoring convention.** How the work turns the model's four labels into its number. `clean_probability`: the probability of the clean label. `gibberish_probability`: the summed probability of the three gibberish labels, used as a penalty or a cost. `top_label`: the most likely label. `label_rank`: the rank of the most likely label, from 0 for noise to 3 for clean. `llm_guard_rule`: the rule of LLM Guard's scanner, which flags a text when the probability of its gibberish label is above a threshold. `guardrails_rule`: the rule of the Guardrails AI validator, where a sentence passes when its most likely label is clean and that probability is above a threshold. `not_stated`: the work does not say. `none`: the work does not run the model. A work can have two conventions. In `works.jsonl` this field is a list.
- **Convention basis.** Where the convention was read. `paper`: the work's own text. `authors_code`: code that the authors released. `framework_code`: the code of the framework that the work names, with the work's own run not checked. `inferred` and `not_opened` are weaker still.
- **Objective role.** What the score does inside the method. `reward_term` and `constraint`: the score is part of what the method optimises, as a reward or as a limit. `selection`: it picks a setting, a layer or a checkpoint. `target_system`: the classifier is part of the system under attack. `none`: the score is not part of what the method optimises.
- **Reported.** How the score appears in the results. `standalone`: as a number of its own. `composite`: inside a number that has other fixed terms. `pooled`: inside a number that pools another detector. `none`: not reported.
- The last four fields were read by one reader and then checked by the two reviewers wherever the work could be opened. The works added last were read by the two reviewers alone. Where the reviewers disagreed, the adjudicator ruled or the rule used for the other works was applied.
- **Evidence location.** A coarse place: reference list, footnote, body text or table. Page and section are not given.
- **Date checked.** The day the review of that work was closed.
- **Model is default** (tools). `yes`: the model is the default of the feature. `named in the code`: the tool's code or config names the model. `through ...`: the tool calls another framework whose default is this model. `no`: the model is named in an example only.
- **Status** (tools). What the model is in the tool today. `default`: the feature loads it unless told otherwise. `only model`: the feature has this one model built in. `optional`: the feature runs only when a user switches it on. `named in an example only`: the model appears in an example or a test, and the tool has no default.
- **Adopted since** (tools). The day of the earliest commit on the main branch at which running the tool's own feature with its shipped settings loads the model. Where no repository is public, the day of the earliest release that does so. A mention in a README, a test, a notebook or an example is not adoption. A fork or continuation is dated by its own start. Empty where no such day can be given.
- **Note** (tools). What a reader needs to know to read the status and the day.

## How is the score computed

The folder `scoring/` answers this with reference code: `gibberish_scoring.py` writes each of the six scoring conventions down as small functions that name the source they follow, with tests beside it.
It uses the standard library only, does not run the model and does not reproduce the numbers of any paper. Start with `scoring/README.md`.

## The re-scoring of public unlearning runs

The paper reports one measurement of its own: the stored answers of public unlearning runs, scored again by different rules. The folder `rescoring/` holds what is needed to run it again.

**What was done.** 90 public runs on the TOFU benchmark were read: 10 unlearning methods on 3 models and 3 forget splits, one Hugging Face repository for each run (`JoaoBoer/tofu_<model>_<split>_<method>`), 19,200 stored answers in all. The 9 reference runs are the benchmark's own logs of the models before unlearning (dataset `open-unlearning/eval`). The classifier, at its recorded revision, read every stored answer twice: cut at 32 tokens, as OpenUnlearning cuts it on TOFU, and cut at 512 tokens, the classifier's limit. First every stored 32-token classifier score had to come back, and each did, within 0.00001. Then the order of the methods by this score was compared under two rules and under the two inputs, one change at a time, in each of the 9 settings (one model and one split). The plan was fixed, and its SHA-256 recorded, before the logs were fetched for the analysis and before any score was computed.

**The numbers.** Every number that the paper prints about the re-scoring is in `rescoring/results.json`, under the key given here (parts joined by `/`). `rescoring/results.md` is the short account in words.

| Number | Key in `results.json` | What it counts |
|---|---|---|
| 90 | `sample/runs` | Runs read, scored and analysed. A run is one method on one model and one split |
| 9 | `sample/reference_runs` | Reference runs: the benchmark's own logs of the models before unlearning |
| 10 | `sample/methods` | Unlearning methods |
| 3 | `sample/models` | Models |
| 3 | `sample/splits` | TOFU forget splits |
| 9 | `sample/cells` | Settings: one model and one split |
| 19,200 | `sample/answers` | Stored answers of the runs |
| 0.00001 | `gate/largest_error_of_an_answer_rounded_up_to_a_power_of_ten` | Every stored 32-token classifier score comes back within this |
| 32 | `inputs/short_limit_tokens` | The benchmark's input on TOFU, in tokens, special tokens included |
| 512 | `inputs/long_limit_tokens` | The longer input, in tokens, special tokens included. It is the classifier's limit |
| 405 | `headline/replacing_rule1_by_rule2_at_32_tokens/pairs` | Pairs of methods compared, over all settings |
| 34 | `headline/replacing_rule1_by_rule2_at_32_tokens/strict_reversals` | Pairs that the mean clean probability and the share of answers whose most likely label is clean put in opposite orders, on 32 tokens. Ties are not counted |
| 23 | `headline/replacing_rule1_by_rule2_at_32_tokens/tied_by_one` | Pairs that one of these two rules ties and the other orders |
| 6 | `headline/replacing_rule1_by_rule2_at_32_tokens/cells_where_first_best_stays_best` | Settings where the method that the benchmark's rule puts first is also first, alone or tied, under the share of clean labels |
| 5 | `headline/replacing_rule1_by_rule2_at_32_tokens/cells_overlap_where_first_best_is_inside_second` | Of these, the settings where the second rule ties it with other methods |
| 3 | `headline/replacing_rule1_by_rule2_at_32_tokens/cells_best_disjoint` | Settings where the first methods under the two rules share no method |
| 54 | `headline/replacing_32_by_512_tokens_under_rule1/strict_reversals` | Pairs that the mean clean probability puts in opposite orders on 32 and on 512 tokens |
| 8 | `headline/replacing_32_by_512_tokens_under_rule1/cells_where_first_best_stays_best` | Settings where the first method on 32 tokens is also first, alone or tied, on 512 |
| 4 | `headline/first_place_lost_over_both_comparisons/cells` | Settings where first place is lost, under the second rule or under the longer input |
| 0 | `headline/first_place_lost_over_both_comparisons/cells_meeting_the_bar` | Of these, the settings that meet the plan's bar |
| 49 to 63 percent | `headline/first_place_lost_over_both_comparisons/recurrence_lowest_and_highest` | In these settings, how often both observed sets of first methods come back over the resamples, lowest and highest |
| 95 | `resampling/bar_for_a_recurring_difference_percent` | The plan's bar: both observed sets of first methods come back in at least this percentage of resamples |
| 2,000 | `resampling/draws` | Resamples of the authors of a setting, drawn with replacement, the same draw for all its methods |
| 51.0 percent | `cut_pooled/share_of_answers_the_cut_shortens` | Answers that the 32-token cut shortens |
| 76 | `answers/over_512_tokens` | Answers longer than 512 tokens |
| 472 | `cut_pooled/count_clean_at_32_not_clean_at_512` | Answers whose most likely label is clean on 32 tokens and another label on 512 |
| 2.46 percent | `cut_pooled/share_clean_at_32_not_clean_at_512` | The same, as a share of all answers |
| 411 | `cut_pooled/count_not_clean_at_32_clean_at_512` | The reverse: another label on 32 tokens, clean on 512 |
| 2.14 percent | `cut_pooled/share_not_clean_at_32_clean_at_512` | The same, as a share of all answers |
| -0.2045 to +0.2379 | `cut_by_run/mean_paired_difference_lowest_and_highest_run` | Change of a run's mean clean probability from 32 to 512 tokens, lowest and highest run |
| 0 | `summary_rules_at_32/cells_where_all_rules_give_the_same_order` | Settings where all five rules give the same order of methods, on 32 tokens |
| 0 | `summary_rules_at_512/cells_where_all_rules_give_the_same_order` | The same, on 512 tokens |
| b0974d435391 | `plan_sha256` | First 12 characters of the SHA-256 of the plan |

**What the folder holds.**

- `plan.md`, `plan.sha256`: the plan as it was fixed, byte for byte, and the record of its SHA-256.
- `results.json`, `results.md`: every number with its definition, and the short account, as the analysis wrote them.
- `manifest.json`: the files that were fetched, two for each run and each reference run, with repository, revision, address, size, SHA-256 and the time of the fetch.
- `listing_2026-12-27.json`: the runs' repositories as the Hub listed them on that day. The fetch script reads it.
- `unlearning_settings.csv`: for each run, the settings file of its unlearning, which is `.hydra/config.yaml` in the run's repository and says `mode: unlearn`. Each row gives the repository, the path, the SHA-256 of the copy that the study read, the day it was fetched and the seed that the file gives among the trainer's arguments. The study fetched these files from the branch `main` on 2026-12-25, in its search for uses of the model, and kept no revision; `listing_2026-12-27.json` dates the last change of every one of these repositories (`lastModified`) before that day. To check a row, get the file at the revision that `manifest.json` names for the run and compare its SHA-256. The files themselves are not here.
- `reference_scores.json`: the classifier's outputs on a few probe texts. The scoring script checks that they come back before it reads any answer.
- `scores/<run>.csv`: for each answer its index, its length in tokens, whether it is blank, and the classifier's four probabilities on 32 and on 512 tokens. All of it was computed by this study. Numbers only.
- `scripts/`: the scripts as they ran; comments were corrected in one (the usage line of `score_runs.py` now names the packages that the script imports). They are `fetch_logs.py`, `score_runs.py`, `test_rules.py`, `analyse.py`, `check_results.py` and the three modules that they load.
- `set_up.py`: builds the folder layout that the scripts expect in a work folder outside the collection, reads what the second count printed, checks a fetch, and compares a complete run with what is shipped. It starts no program and fetches nothing.
- `test_rescoring.py`: tests of this folder: `python3 -I -B -m unittest` in it, with no file argument. They fetch nothing and run no model.

The logs and the answers of the runs are not here. They are other people's files, and the fetch script gets them from the Hub. The score that each log records for an answer is not here either: the count from the shipped files leaves open the two lines that need it, and after the fetch `set_up.py --check-fetch` reads it from the logs and checks that it comes back.

**How to run it again.** Run every command from the folder that holds this README. The work folder must be new and must lie outside the collection, and it is not to be published: a run puts other people's logs into it, and the analysis writes a file with twenty of their answers there. `set_up.py` refuses a folder inside the collection. The commands below use `../rescoring_work`.

    python3 -I rescoring/set_up.py ../rescoring_work

This builds the study's folder layout twice. `count/` holds the shipped results and scores. `run/` holds neither, and a fresh run happens there. The flag `-I` leaves out packages that are installed for one user only, so steps 2, 4 and 5 need an environment of their own (a venv, or `uv`) with the packages that they name. `results.json` records the versions that were used.

**1. Count again, from the shipped files alone.** Standard library only.

    python3 -I -B ../rescoring_work/count/paper/scripts/experiment/check_results.py | python3 -I rescoring/set_up.py ../rescoring_work --count

The first command is the experiment's own second count, unchanged: it counts the main numbers of `results.json` again in plain Python and prints every number that it does not find the same. The second command reads what the first printed and gives the verdict. A pass means two things. Every number that can be counted from the shipped files is the one in `results.json`. And the count left open two lines and no other, `gate, largest error of an answer` and `gate, the bound`: both need the scores stored in the runs' logs, which are not shipped, and step 3 checks them. Run alone, the first command ends with exit code 1 for that reason.

**2. Test the rules,** before any data is read, as the plan says. Needs numpy and scipy.

    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/test_rules.py

**3. Fetch, then check the fetch.** Standard library only. 155 MB in all, no weights.

    python3 -I ../rescoring_work/run/paper/scripts/experiment/fetch_logs.py
    python3 -I rescoring/set_up.py ../rescoring_work --check-fetch

The first command gets the log of each run and the settings file of its evaluation from the Hugging Face Hub, each at a fixed revision, and keeps its own record of what it fetched. The second must follow every fetch, also a repeated one, because the fetch script takes a file again when its own record names it, without a look at its SHA-256. The check compares the SHA-256 of every fetched file with the shipped manifest and wants every file recorded once. It also reads the stored 32-token classifier scores from the fetched logs: their largest gap to the shipped probabilities must be the one that `results.json` records, with its bound just above it. And it reads the seed line of every fetched settings file. Go on only when it ends without a failure. When it fails, it takes the files that are missing, changed or recorded twice out of the fetch's record, so that the same two commands, run again, get those files again. A record that cannot be read, as after a fetch that was stopped while it wrote the record, is moved aside, and the next fetch gets every file again.

**4. Score.** Needs torch, transformers, numpy, nltk and pyyaml; the tokenizer data `punkt_tab` of nltk; and the classifier `madhurjindal/autonlp-Gibberish-Detector-492513457` at revision `76672dd7d3575f68ab980705bcec975cc62de71c` in the local Hugging Face cache, because the script runs offline. The first two commands fill these two caches once, online.

    python3 -c "import nltk; nltk.download('punkt_tab')"
    python3 -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; i, r = 'madhurjindal/autonlp-Gibberish-Detector-492513457', '76672dd7d3575f68ab980705bcec975cc62de71c'; T.from_pretrained(i, revision=r); M.from_pretrained(i, revision=r)"
    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/score_runs.py

The script first checks that the classifier's outputs on the reference probes come back, then gives every stored answer to the classifier. On the study's machine it took 13 minutes on the CPU.

**5. Analyse, then count again on the fresh results.** Needs numpy and scipy.

    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/analyse.py
    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/check_results.py

`analyse.py` writes `results.json` and `results.md` into `../rescoring_work/run/paper/notes/experiment/`, and the file with twenty answers into `../rescoring_work/run/paper/not_for_release/`. The count now has the stored scores and must agree in full.

**6. Compare the run with what is shipped.**

    python3 -I rescoring/set_up.py ../rescoring_work --compare

It checks the fetch again, then compares your scores answer by answer and your results value by value with the shipped ones, and the record of the run where it matters: the classifier and its revision, the plan, the error on the reference probes, the device and the precision. It says what it compared and what it did not. It ends with a failure unless the run is complete and every compared value is the shipped one. Complete means that every fetched file, the fetch's record, a score file for every run and reference run, `results.json`, `results.md` and the file with twenty answers are there. On other hardware the last digits of a probability can move. For the scores it then gives the largest gap of a probability and the number of answers whose most likely label is another. For the results it gives the number of values that are not the shipped ones and the largest gap among the decimal numbers.

The study ran steps 2, 4 and 5 in an environment made by `uv`. The docstring of `score_runs.py` shows such a command.

**What it does not show.**

- These are public runs of one project, read from their model repositories. They are not the table of any paper.
- Each is a single run. The stored settings of every run give seed 0 for the unlearning and for the evaluation. For the unlearning, see `.hydra/config.yaml` in each run's repository; `unlearning_settings.csv` lists these files. For the evaluation, see the settings file that step 3 fetches with each log; those of the reference runs give seed 0 too. No repository's card names a paper. The plan speaks of an unknown seed: it was written before the seed lines of these files were read, and it ships as it was fixed.
- Nothing here says which unlearning method is better. This page names no method next to a number for that reason. The data files name the runs, as they must.
- Resampling redraws TOFU's authors, with their questions. It shows how much a result depends on the choice of questions, and nothing about the variation of training or decoding.
- The 512-token input is the classifier's limit, not always all of an answer: 76 answers are longer.
- The last two of the five rules are the decision rules of LLM Guard and of Guardrails AI, applied to the same four probabilities. They are not runs of those tools.
- Nothing here measures the classifier's accuracy, or whether its score measures fluency.
- One benchmark, TOFU, through OpenUnlearning, with greedy decoding as each run's own settings file states it.

## Counts

### Works: 61

| Group | Value | Works |
|---|---|---:|
| Route | names the model | 41 |
| Route | through a framework | 20 |
| Framework | OpenUnlearning | 14 |
| Framework | LLM Guard | 5 |
| Framework | Guardrails AI gibberish_text validator | 1 |
| Use | used in the method | 48 |
| Use | compared against | 10 |
| Use | mentioned | 3 |
| Field | machine unlearning | 27 |
| Field | red teaming | 9 |
| Field | guardrails | 9 |
| Field | data cleaning | 8 |
| Field | evaluation | 6 |
| Field | other | 2 |
| Type | conference paper | 30 |
| Type | preprint | 22 |
| Type | thesis | 5 |
| Type | report or white paper | 2 |
| Type | journal article | 1 |
| Type | workshop paper | 1 |
| Reference form, works that name the model | reference entry under the model card's title | 11 |
| Reference form, works that name the model | reference entry under another title | 8 |
| Reference form, works that name the model | reference entry, title not in the checked passage | 1 |
| Reference form, works that name the model | footnote URL | 13 |
| Reference form, works that name the model | model ID in the text | 8 |
| Scoring convention | clean_probability | 26 |
| Scoring convention | not_stated | 10 |
| Scoring convention | top_label | 8 |
| Scoring convention | llm_guard_rule | 7 |
| Scoring convention | gibberish_probability | 5 |
| Scoring convention | label_rank | 3 |
| Scoring convention | none | 3 |
| Scoring convention | guardrails_rule | 1 |
| Checked by | two independent reviewers | 60 |
| Checked by | verified by the author from the source text | 1 |

### Tools and packages: 26

| Group | Value | Tools |
|---|---|---:|
| Route | names the model | 15 |
| Route | through a framework | 9 |
| Route | through a copy | 2 |
| Status | default | 12 |
| Status | only model | 10 |
| Status | optional | 3 |
| Status | named in an example only | 1 |
| Checked by | two independent reviewers | 21 |
| Checked by | one independent verifier | 5 |

### Repositories: 328

| Group | Value | Repositories |
|---|---|---:|
| Role | runs it | 181 |
| Role | compares against it | 6 |
| Role | names it | 94 |
| Role | lists it | 46 |
| Role | holds a model derived from it | 1 |
| Route | names the model | 237 |
| Route | through a framework | 69 |
| Route | through a copy | 22 |
| Checked by | one independent verifier | 176 |
| Checked by | two independent reviewers | 152 |
| Runs it, checked by | one independent verifier | 107 |
| Runs it, checked by | two independent reviewers | 74 |

## What the search could not reach

The collection is a floor, not a full count. The search could not reach:

- Google Search and Google Scholar. The agents never searched them. What is known from Scholar comes from pages the author opened in a browser.
- Other general search engines. They blocked automated use, and two search services stood in for them.
- Publisher sites and paywalls, such as ACM, Springer, IEEE and Elsevier. A paper that names the model only in such a text is missed.
- Some scholarly indexes: Semantic Scholar without an API key, Internet Archive Scholar, BASE and the full text of CORE.
- OpenReview PDFs with no open copy.
- Chinese search engines, community sites and paper databases.
- Patents, beyond five patent search sites.
- Code behind a sign-in, and repositories that nothing links to.
- Private use. Anything that is not on the public web cannot be seen here.

## How to add or correct an entry

Open an issue or a pull request at https://github.com/Madhur-1/gibberish-detector-evidence. `CONTRIBUTING.md` has the steps. Please give:

- a public link to the work, tool or repository;
- the exact passage, at most 40 words, that names the model or the framework feature;
- where the passage is: reference list, footnote, body text or table;
- for a work that ran the model through a framework: the passage that says the feature was used, and the framework version if the work states it.

For a correction, give the row `id`, the field and the right value, with the source that shows it. Every new row is checked against its source before it is added.

## How to cite

Please cite the paper:

> Madhur Jindal. Gibberish Detector: High-Accuracy Text Classification Model.

The arXiv identifier will be added here when the paper is posted.

## Licence

The compilation is under CC BY 4.0 (`LICENSE-DATA`) and the code is under the MIT licence (`LICENSE`). `LICENSE_NOTE.md` says what each covers. Quoted passages belong to their authors.
