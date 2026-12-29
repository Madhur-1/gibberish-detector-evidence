# Gibberish Detector: where it is cited and used

Version 0.2.1. Evidence checked up to 2026-12-27. Each version has a tag of its name at https://github.com/Madhur-1/gibberish-detector-evidence: this one is `v0.2.1`.

New in version 0.2.1: the paper's arXiv reference under "How to cite", and the file `CITATION.cff`. No row and no column changed since version 0.2.

New in version 0.2: four columns at the end of `works.csv` and `works.jsonl` (`paper_group`, `use_family`, `own_copy`, `earliest_version`), so that the paper's counts of confirmed works can be made from the rows, as far as the columns reach (see "Count again"); and pinned package versions and the expected output of each step of the re-scoring. Every column of version 0.1 is unchanged, in name and in value.

## What this is

A list of public works, tools and code repositories that cite or run the Hugging Face model
`madhurjindal/autonlp-Gibberish-Detector-492513457`. Every row has a public link to its source.
Works and tools also carry a short exact quote from the source.

This is the data release of the paper "Gibberish Detector: High-Accuracy Text Classification Model". It is kept at https://github.com/Madhur-1/gibberish-detector-evidence.

| File | Rows | What it holds |
|---|---:|---|
| `works.csv`, `works.jsonl` | 61 | Scholarly works that name the model or ran it through a framework |
| `tools.csv` | 26 | Tools and packages that run the model, or name it in an example |
| `repositories.csv` | 328 | Code repositories that run, name, list or compare the model, or hold a model derived from it. Forks and mirrors are left out |

`tools.csv` has 26 rows of tools and packages. 25 have a feature of their own that runs the model: the `status` is `default`, `only model` or `optional`. 1 names the model in an example only.

Two folders come with the list. `scoring/` holds reference code for the scoring conventions. `rescoring/` holds the paper's re-scoring of public unlearning runs: the plan, the code and the results. Each has a section below. One file of tests comes with it too: `test_count_again.py` makes the counts of the section "Count again" from the rows.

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
8. Each tool and repository was opened again by a separate AI verifier or by the same two reviewers. The `checked_by` column says which. A `runs it` label from one verifier alone is less sure: read it as an upper bound. Each tool's status and day of adoption were then read by both reviewers, and one definition was applied to every row. Of the 26 rows, 20 rest on the two reviewers, 5 on the definition and 1 on the adjudicator's ruling. This split is about the status and the day, and no column of `tools.csv` holds it. `checked_by` is about the check named first in this step, that of the row itself: it reads `two independent reviewers` in 21 rows and `one independent verifier` in 5 rows.
9. Quotes are exact and at most 40 words. Only layout is repaired: line breaks from PDF text are removed, also inside the model's ID and URL, and a footnote number stuck to the model's ID is set apart. "[...]" marks a cut or a jump between two passages.
10. A script builds these files from the study's ledger and checks them: no empty required field, no long quote, confirmed rows only.

## Definitions

- **Names the model.** The work's own text holds the model ID, its URL, its DOI or a reference entry for it.
- **Ran it through a framework.** The work does not name the model. It runs a feature of LLM Guard, Guardrails AI or OpenUnlearning that loads this model, or its own copy of that feature (see `own_copy`). The features are the Gibberish scanner of LLM Guard, the GibberishText validator of Guardrails AI and the gibberish (fluency) metric of OpenUnlearning, which is optional.
- **Route** (tools and repositories). In `tools.csv` and `repositories.csv` the same column says how a tool or a repository reaches the model: `names the model`, `through a framework`, or `through a copy`, where it uses a copy of the model that is kept under another name. The `framework_or_copy` column names the framework or the copy.
- **Confirmed.** The source was opened and the passage was seen in it, by the checkers named in the row.
- **Use.** `used in the method`: the work runs the model in its method or its evaluation. `compared against`: it tests the model or compares against it. `mentioned`: it names the model and does not run it.
- **Field.** Set by rule. The framework decides first: OpenUnlearning gives machine unlearning, LLM Guard and Guardrails give guardrails. Otherwise keywords in the title decide, then keywords in the quotes. A work that fits none is `evaluation` if it runs or compares the model, and `other` if it only names it. The `field_basis` column shows the rule that fired.
- **Reference form.** How the work points to the model: a reference entry under the model card's title ("Gibberish detector: High-accuracy text classification model"), a reference entry under another title, a reference entry whose title the checked passage does not show (`reference entry, title not in the checked passage`), a footnote URL, the model ID in the text, or `none`. `none` stands for a work that ran the model through a framework and does not name it.
- **Scoring convention.** How the work turns the model's four labels into its number. `clean_probability`: the probability of the clean label. `gibberish_probability`: the summed probability of the three gibberish labels, used as a penalty or a cost. `top_label`: the most likely label. `label_rank`: the rank of the most likely label, from 0 for noise to 3 for clean. `llm_guard_rule`: the rule of LLM Guard's scanner. It takes the most likely label and its probability. The score is that probability when the label is one of the three gibberish labels, and one minus that probability when the label is clean. The score is rounded to two decimals, and the text is flagged when the score is above a threshold. `guardrails_rule`: the rule of the Guardrails AI validator. In its default mode a sentence passes when its most likely label is clean and that probability is above a threshold, and a text fails when one of its sentences fails. In its other mode the whole text is judged as one unit. The re-scoring below applies the rule in that mode as one of its five rules, and reports the sentence mode apart. `not_stated`: the work does not say. `none`: the work does not run the model. A work can have two entries, and one of them can be `not_stated`. In `works.jsonl` this field is a list.
- **Convention basis.** Where the convention was read. `paper`: the work's own text. `authors_code`: code that the authors released. `framework_code`: the code of the framework that the work names, with the work's own run not checked. `inferred` and `not_opened` are weaker still. For `not_stated` and `none` it says what was read to find that.
- **Objective role.** What the score does inside the method. `reward_term` and `constraint`: the score is part of what the method optimises, as a reward or as a limit. `selection`: it picks a setting, a layer or a checkpoint. `target_system`: the classifier is part of the system under attack. `none`: the score is not part of what the method optimises.
- **Reported.** How the score appears in the results. `standalone`: as a number of its own. `composite`: inside a number that has other fixed terms. `pooled`: inside a number that pools another detector. `none`: not reported.
- The last four fields were read by one reader and then checked by the two reviewers wherever the work could be opened. The works added last were read by the two reviewers alone. Where the reviewers disagreed, the adjudicator ruled or the rule used for the other works was applied.
- **Paper group.** The group under which the paper lists the work in its table of every work (Extended Data Table 1). It says what the classifier does in the work. `filtering`: the work screens text with it. `measurement`: the work measures the output of an unlearned model with it. `optimization`: the work optimizes prompts against the score. `other evaluation`: the work uses the score in another evaluation. `comparison`: the work only tests the classifier or compares against it. `mention only`: the work names the classifier and does not run it. A work that compares against the classifier beside another use keeps `compared against` in `use` and has the group of that other use. The group comes from the family that the same reviewed reading gives each work, with no new judgement.
- **Use family.** The finer family inside the group, in the words of the Use column of that table. `filtering` has three: `guardrail`, `data filter or quality check` and `filter in a study of attacks`. `measurement` has `output quality after unlearning` and `optimization` has `reward, cost or search signal`. The other three groups have one family each, under the group's own name.
- **Field and paper group.** `field` is set by rule from the framework and from keywords, so it says what a work is about. `paper_group` says what the classifier does in the work. The two can part: `sch-ab95074670` is a machine-unlearning paper by its `field`, and it runs the classifier as a filter, so its group is `filtering`. So `field` gives 27 machine-unlearning works, and the paper's 26 are the group `measurement`.
- **Own copy.** `yes`: the work ran a framework's feature in a copy of its own, which rebuilds that feature, and not in the framework itself. `no`: every other work. It comes from the route that the same reading records for the score.
- **Earliest version.** A date from the study's two histories, that of the unlearning works and that of the red-teaming works. For all rows but two it is the date of the earliest dated public version of the work: the day of the first arXiv version, from arXiv's own record, or the day of the work's record on OpenReview. That first version was not always opened, so this date is that of the work and not always that of the passage. The day of a first arXiv version can lie before the month in the arXiv number. The two other rows carry the date of a copy that holds the passage: `sch-ab95074670` the creation date of the PDF of its proceedings version, because its two earlier arXiv versions do not hold the passage, and `sch-2323355457` the creation date of the PDF of an archived copy of its submission. A year alone where the histories hold no day. Filled for 33 works: 1 of the 16 in `filtering`, all 26 in `measurement` and 6 of the 7 in `optimization`. 31 of them have a day and 2 a year alone. Empty for every other work: the two histories do not date it. `year` is the year recorded for the listed version, which can be a later one.
- **Evidence location.** A coarse place, set by rule from the form of each quoted passage: reference list, footnote, body text or table, or more than one of these, joined by "and", where the quote holds more than one passage. Where the link shows which copy was read, a note in brackets names it: the arXiv version, an ancillary file or an archived copy. Page and section are not given.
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

**The numbers.** Every number that the paper prints about the re-scoring is in `rescoring/results.json`, under the key given here (parts joined by `/`). Two rows are not a value of their own there: the pairs in one setting are worked out from the number of methods, and the seed stands in a sentence, the third of the list `limits` (a number in a key is a place in a list, counted from 0). `rescoring/results.md` is the short account in words.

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
| 45 | `sample/methods`, taken two at a time | Pairs of methods in one setting. Times the settings, they are the pairs over all settings |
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
| 0 | `limits/2`, a sentence | The seed that the stored settings of every run give, for the unlearning and for the evaluation |
| b0974d435391 | `plan_sha256` | First 12 characters of the SHA-256 of the plan |

The plan and `results.json` name four paths of the study's own folders. `paper/notes/experiment/plan.md` is `rescoring/plan.md` here, and `release/evidence/scoring/gibberish_scoring.py` is `scoring/gibberish_scoring.py`. `data/experiment_rescoring/downloads/` and `paper/not_for_release/` are not in this collection: a run makes them inside its work folder.

**What the folder holds.**

- `plan.md`, `plan.sha256`: the plan as it was fixed, byte for byte, and the record of its SHA-256.
- `results.json`, `results.md`: every number with its definition, and the short account, as the analysis wrote them.
- `manifest.json`: the files that were fetched, two for each run and each reference run, with repository, revision, address, size, SHA-256 and the time of the fetch.
- `listing_2026-12-27.json`: the runs' repositories as the Hub listed them on that day. The fetch script reads it.
- `unlearning_settings.csv`: for each run, the settings file of its unlearning, which is `.hydra/config.yaml` in the run's repository and says `mode: unlearn`. Each row gives the repository, the path, the SHA-256 of the copy that the study read, the day it was fetched and the seed that the file gives among the trainer's arguments. The study fetched these files from the branch `main` on 2026-12-25, in its search for uses of the model, and kept no revision; `listing_2026-12-27.json` dates the last change of every one of these repositories (`lastModified`) before that day. To check a row, get the file at the revision that `manifest.json` names for the run and compare its SHA-256. The address is `https://huggingface.co/<repository>/resolve/<commit>/.hydra/config.yaml`, with the commit from `manifest.json`. The files themselves are not here.
- `reference_scores.json`: the classifier's outputs on a few probe texts. The scoring script checks that they come back before it reads any answer.
- `scores/<run>.csv`: for each answer its index, its length in tokens, whether it is blank, and the classifier's four probabilities on 32 and on 512 tokens. All of it was computed by this study. Numbers only.
- `scripts/`: the scripts as they ran; comments were corrected in one (the usage line of `score_runs.py` now names the packages that the script imports). They are `fetch_logs.py`, `score_runs.py`, `test_rules.py`, `analyse.py`, `check_results.py` and the three modules that they load.
- `requirements.txt`: the package versions for steps 2, 4 and 5 below.
- `set_up.py`: builds the folder layout that the scripts expect in a work folder outside the collection, reads what the second count printed, checks a fetch, and compares a complete run with what is shipped. It starts no program and fetches nothing.
- `test_rescoring.py`: tests of this folder. From the folder that holds this README: `python3 -I -B -m unittest discover -s rescoring`. They fetch nothing and run no model.

The logs and the answers of the runs are not here. They are other people's files, and the fetch script gets them from the Hub. The score that each log records for an answer is not here either: the count from the shipped files leaves open the two lines that need it, and after the fetch `set_up.py --check-fetch` reads it from the logs and checks that it comes back.

**How to run it again.** Run every command from the folder that holds this README. The work folder must be new and must lie outside the collection, and it is not to be published: a run puts other people's logs into it, and the analysis writes a file with twenty of their answers there. `set_up.py` refuses a folder inside the collection. The commands below use `../rescoring_work`.

    python3 -I rescoring/set_up.py ../rescoring_work

This builds the study's folder layout twice. `count/` holds the shipped results and scores. `run/` holds neither, and a fresh run happens there. Steps 1, 3 and 6 need the standard library only. Steps 2, 4 and 5 need packages. The flag `-I` leaves out packages that are installed for one user only, so give these steps an environment of their own. `rescoring/requirements.txt` pins the versions:

    python3 -m venv ../rescoring_env && . ../rescoring_env/bin/activate
    python3 -m pip install -r rescoring/requirements.txt

From then on `python3` is that environment's Python. The environment takes about 1 GB of disk. `results.json` records the versions that the study used of Python (3.12.13), torch, transformers, tokenizers, numpy, scipy and nltk, and the file pins the six packages to them. PyYAML, huggingface_hub and safetensors are recorded nowhere else: their pins are the versions of the check run named under step 6.

**1. Count again, from the shipped files alone.** Standard library only.

    (python3 -I -B ../rescoring_work/count/paper/scripts/experiment/check_results.py || test "$?" -eq 1) | python3 -I rescoring/set_up.py ../rescoring_work --count

The first command is the experiment's own second count, unchanged: it counts the main numbers of `results.json` again in plain Python and prints the number of differences and the details of the first 60. The second command reads what the first printed and gives the verdict in two lines: the first ends with `in every number that it can reach`, and the second starts with `left open, as expected`. A pass means two things. Every number that the second count counts is the one in `results.json`. And the count left open two lines and no other, `gate, largest error of an answer` and `gate, the bound`: both need the scores stored in the runs' logs, which are not shipped, and step 3 checks them. Run alone, the first command ends with exit code 1 for that reason. The brackets around it turn that 1 into 0, so that the whole line ends with the verdict's own exit code, 0 on a pass and 1 otherwise, also in a shell that fails a pipe when one part of it fails. The line is written for sh, bash and zsh.

The second count does not reach every number of the table above. It counts the runs and the reference runs, the pairs that are put in opposite orders, the pairs that one rule ties, the settings where the first method stays first, where the first methods share no method and where first place is lost, and the answers whose most likely label changes between the two inputs. The tests of the folder count more from the shipped scores: the methods, models, splits, settings and answers, the pairs over all settings, the settings where the second rule ties the first method with others, the answers that the cut shortens, the answers longer than 512 tokens, the two shares of answers whose label changes, and the lowest and highest change of a run's mean. Neither counts the settings where all five rules give the same order, nor what rests on the resamples: how often the observed sets of first methods come back, and the settings that meet the bar. Those are made again only by a fresh analysis, step 5, and step 6 compares its results value by value with the shipped ones.

**2. Test the rules,** before any data is read, as the plan says. Needs numpy and scipy.

    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/test_rules.py

It ends with the line `all hand-worked checks hold`.

**3. Fetch, then check the fetch.** Standard library only. 155 MB in all, no weights.

    python3 -I ../rescoring_work/run/paper/scripts/experiment/fetch_logs.py
    python3 -I rescoring/set_up.py ../rescoring_work --check-fetch

The first command gets the log of each run and the settings file of its evaluation from the Hugging Face Hub, each at a fixed revision, and keeps its own record of what it fetched. It ends with the line `files in manifest: 198 | logs: 99 | bytes: 154661296`. The second must follow every fetch, also a repeated one, because the fetch script reuses a file that is there when its own record names it, without a look at its SHA-256. The check compares the SHA-256 of every fetched file with the shipped manifest and wants every file recorded once. It also reads the stored 32-token classifier scores from the fetched logs: their largest gap to the shipped probabilities must be the one that `results.json` records, with its bound just above it. And it reads the seed line of every fetched settings file. Go on only when it ends without a failure: its last line is the one on the stored scores and closes with `the same`. When it fails, it removes from the fetch's record the surplus entries and the entries for missing or changed files, so that the same two commands, run again, get those files again. A record that cannot be read, as after a fetch that was stopped while it wrote the record, is moved aside, and the next fetch gets every file again.

**4. Score.** Needs torch, transformers, numpy, nltk and pyyaml; the tokenizer data `punkt_tab` of nltk; and the classifier `madhurjindal/autonlp-Gibberish-Detector-492513457` at revision `76672dd7d3575f68ab980705bcec975cc62de71c` in the local Hugging Face cache, because the script runs offline. The first two commands fill these two caches once, online.

    python3 -c "import nltk; nltk.download('punkt_tab')"
    python3 -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; i, r = 'madhurjindal/autonlp-Gibberish-Detector-492513457', '76672dd7d3575f68ab980705bcec975cc62de71c'; T.from_pretrained(i, revision=r); M.from_pretrained(i, revision=r)"
    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/score_runs.py

The first command fetches from the NLTK project's data repository on `raw.githubusercontent.com`: one archive of about 4.3 MB of text tables, which it puts into the folder `nltk_data` of your home folder unless `NLTK_DATA` names another. A copy of that archive with SHA-256 `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106` gave the shipped count of 153,727 sentences (`versions/sentences` in `results.json`). The second command downloads about 268 MB of weights. It may print `Please set a HF_TOKEN`: none is needed.

The script first checks that the classifier's outputs on the reference probes come back, then gives every stored answer to the classifier. On the study's machine it took 13 minutes on the CPU. It prints one line for each run and ends with the record of the run, whose last entry is `finished`. The message `Token indices sequence length is longer than the specified maximum sequence length for this model (558 > 512)` is expected: the script counts the tokens of a whole answer before it cuts it.

**5. Analyse, then count again on the fresh results.** Needs numpy and scipy.

    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/analyse.py
    python3 -I -B ../rescoring_work/run/paper/scripts/experiment/check_results.py

`analyse.py` writes `results.json` and `results.md` into `../rescoring_work/run/paper/notes/experiment/`, and the file with twenty answers into `../rescoring_work/run/paper/not_for_release/`. Its last line starts with `analysis done` and says that the gate and the negative control passed. The count now has the stored scores and must agree in full: its one line starts with `the second count agrees with results.json`.

**6. Compare the run with what is shipped.**

    python3 -I rescoring/set_up.py ../rescoring_work --compare

It checks the fetch again, then compares your scores answer by answer and your results value by value with the shipped ones, and the record of the run where it matters: the classifier and its revision, the plan, the error on the reference probes, the device and the precision. It says what it compared and what it did not. It ends with a failure unless the run is complete and every compared value is the shipped one; on a pass its last line starts with `the run is complete`. Complete means that every fetched file, the fetch's record, a score file for every run and reference run, `results.json`, `results.md` and the file with twenty answers are there. On other hardware, or with other package versions, the last digits of a probability can move. For the scores it then gives the largest gap of a probability and the number of cases in which the most likely label is another, a case being one answer on one of the two inputs. For the results it gives the number of values that are not the shipped ones and the largest gap among the decimal numbers.

Checked on 2026-12-27: a run from a fresh clone with the versions in `rescoring/requirements.txt` gave every shipped score and result exactly. It ran on the study's own machine. Other hardware and other versions were not tried.

The study ran steps 2, 4 and 5 in an environment made by `uv`. The docstring of `score_runs.py` shows such a command. That command carries `--offline` and fails while the cache of `uv` is empty, so leave `--offline` out the first time.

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
| Paper group | filtering | 16 |
| Paper group | measurement | 26 |
| Paper group | optimization | 7 |
| Paper group | other evaluation | 6 |
| Paper group | comparison | 3 |
| Paper group | mention only | 3 |
| Use family | guardrail | 7 |
| Use family | data filter or quality check | 5 |
| Use family | filter in a study of attacks | 4 |
| Use family | output quality after unlearning | 26 |
| Use family | reward, cost or search signal | 7 |
| Use family | other evaluation | 6 |
| Use family | comparison | 3 |
| Use family | mention only | 3 |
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

## Count again

The paper says that a reader can count the works again from the rows. This table gives the paper's counts of confirmed works that can be made from these columns, each with the rule on `works.csv` and `works.jsonl` that gives it.

| Paper prints | What it counts | Rule |
|---:|---|---|
| 61 | Confirmed works | `every row` |
| 41 | Works that name the model in their text | `route == "names the model"` |
| 20 | Works that use it through a tool's feature, or through their own copy of that feature | `route == "through a framework"` |
| 16 | Filtering: works that screen text with the classifier | `paper_group == "filtering"` |
| 26 | Measurement: works that measure the output of an unlearned model. These are the paper's machine-unlearning works | `paper_group == "measurement"` |
| 7 | Optimization: works that optimize prompts against the score | `paper_group == "optimization"` |
| 6 | Of the optimization works, those in red teaming | `paper_group == "optimization" and field == "red teaming"` |
| 6 | Works that use the score in another evaluation | `paper_group == "other evaluation"` |
| 3 | Works that only test the classifier or compare against it | `paper_group == "comparison"` |
| 3 | Works that name the classifier without running it | `paper_group == "mention only"` |
| 3 | Works where the score guides the method and also enters the reported results | `objective_role in ("reward_term", "constraint") and reported != "none"` |
| 14 | Measurement works that never name the classifier in their text: they use OpenUnlearning's metric | `paper_group == "measurement" and route == "through a framework"` |
| 2 | Of these, works that run the metric in a copy of their own | `paper_group == "measurement" and route == "through a framework" and own_copy == "yes"` |
| 1 | Measurement works whose earliest dated version is of 2024 | `paper_group == "measurement" and earliest_version.startswith("2024")` |
| 5 | Measurement works whose earliest dated version is of 2025 | `paper_group == "measurement" and earliest_version.startswith("2025")` |
| 20 | Measurement works whose earliest dated version is of 2026 | `paper_group == "measurement" and earliest_version.startswith("2026")` |
| 25 | Measurement works where a score built on the classifier goes into a reported result | `paper_group == "measurement" and reported != "none"` |
| 12 | Measurement works where the score also helps to choose a hyperparameter, a layer or a checkpoint | `paper_group == "measurement" and objective_role == "selection"` |
| 49 | Works under at least one of the six conventions | `scoring_convention not in (["not_stated"], ["none"])` |
| 9 | Works for which the rule could not be determined | `scoring_convention == ["not_stated"]` |
| 3 | Works that do not run the model, and so have no convention. They are the works of the group mention only | `scoring_convention == ["none"]` |
| 26 | Works under the convention clean_probability | `"clean_probability" in scoring_convention` |
| 5 | Works under the convention gibberish_probability | `"gibberish_probability" in scoring_convention` |
| 8 | Works under the convention top_label | `"top_label" in scoring_convention` |
| 3 | Works under the convention label_rank | `"label_rank" in scoring_convention` |
| 7 | Works under the convention llm_guard_rule | `"llm_guard_rule" in scoring_convention` |
| 1 | Works under the convention guardrails_rule | `"guardrails_rule" in scoring_convention` |
| 24 | Measurement works under clean_probability | `paper_group == "measurement" and "clean_probability" in scoring_convention` |
| 2 | Measurement works that follow another rule or state none | `paper_group == "measurement" and "clean_probability" not in scoring_convention` |
| 2 | Works of other groups under clean_probability | `paper_group != "measurement" and "clean_probability" in scoring_convention` |
| 2 | Works under a convention that is marked as inferred | `convention_basis == "inferred" and scoring_convention not in (["not_stated"], ["none"])` |
| 1 | Works under a convention that rests on a passage that the reviewers could not check | `convention_basis == "not_opened" and scoring_convention not in (["not_stated"], ["none"])` |
| 1 | Works that the two reviewers did not judge: the author read the passage | `checked_by == "verified by the author from the source text"` |
| 1 | Works with the recorded year 2023 | `year == 2023` |
| 8 | Works with the recorded year 2024 | `year == 2024` |
| 11 | Works with the recorded year 2025 | `year == 2025` |
| 41 | Works with the recorded year 2026 | `year == 2026` |
| 30 | Conference papers | `work_type == "conference paper"` |
| 8 | Conference papers at NeurIPS | `work_type == "conference paper" and conference == "NeurIPS"` |
| 5 | Conference papers at ICLR | `work_type == "conference paper" and conference == "ICLR"` |
| 4 | Conference papers at ACL | `work_type == "conference paper" and conference == "ACL"` |
| 3 | Conference papers at EMNLP | `work_type == "conference paper" and conference == "EMNLP"` |
| 2 | Conference papers at ICML | `work_type == "conference paper" and conference == "ICML"` |
| 8 | Conference papers at other venues | `work_type == "conference paper" and conference == ""` |

How to read a rule: the name of a column stands for its value in a row, `scoring_convention` is a list of names and `year` is a number, as in `works.jsonl`. `conference` is not a column. It is the first of NeurIPS, ICLR, ACL, EMNLP and ICML that the `venue` names with a space or a hyphen and then a year right after it, as in "ICLR 2026", and it is empty for every other venue. A name inside a longer one, such as ACL in AACL, does not count.

`test_count_again.py` reads this table and applies each rule to both files. Its docstring says what a rule may hold.

Four counts of the paper cannot be made from these rows:

- Google Scholar listed 4 of the 61 works as citing the model. That list is a page that the author opened in a browser, and no column holds it.
- The two reviewers' verdicts were not the same on 2 of the 78 works that they judged. Only confirmed works are here, and the single verdicts are not shipped.
- At least 24 of the confirmed repositories hold code or files of counted works. `repositories.csv` does not say which work.
- 5 of the optimization works in red teaming reuse the term or the code of the first one, `sch-2323355457`. No column says that one work reuses the term or the code of another.

The paper also says of two things that the study did not find them. The rows show this as far as their columns reach:

- No use of the score in a training loss among the measurement works. In these rows `objective_role` is `selection` or `none`, so in none of them is the score part of what the method optimises: `paper_group == "measurement" and objective_role in ("reward_term", "constraint")` gives 0.
- No traced work under one of the three further rules of tools that `scoring/README.md` names under "Not covered". No entry of `scoring_convention` is outside the six conventions, `not_stated` and `none`, and no `framework` is one of those three tools. For the works with `not_stated` the rows cannot show more than that.

## Tests

Three sets of tests come with the collection. They need the standard library only, fetch nothing and run no model. Run each from the folder that holds this README:

    python3 -I -B -m unittest
    python3 -I -B -m unittest discover -s scoring
    python3 -I -B -m unittest discover -s rescoring

The first counts the works again (`test_count_again.py`), the second tests the scoring code and the third the re-scoring files. Each ends with `OK`.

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

> Madhur Jindal. Gibberish Detector: High-Accuracy Text Classification Model. arXiv:2612.44778, 2026. https://arxiv.org/abs/2612.44778

The BibTeX entry is on the model card: https://huggingface.co/madhurjindal/autonlp-Gibberish-Detector-492513457

The file `CITATION.cff` holds the same reference: GitHub's "Cite this repository" button uses it.

## Licence

The compilation is under CC BY 4.0 (`LICENSE-DATA`) and the code is under the MIT licence (`LICENSE`). `LICENSE_NOTE.md` says what each covers. Quoted passages belong to their authors.
