# What survives in a preference pair?

Start here for the public-file part of the project. This directory runs separately from the cluster. It needs no model server, research cache, credentials or access to other users' runs. Code reads named public files and outputs aggregates. Do not commit caches, row fingerprints, responses, tokenizer files or weights.

[Protocol and original sources](../../prereg/v4_lineage.md) · [Readout plan](../../prereg/v4_head_readout.md) · [Checked numbers](../../results/v4/history/)

For a five-record experiment with no downloads, try the [preference review tool](REVIEW.md). It ranks pairs for inspection using scores from two models and an optional common reference. The [harder queue](../../results/v4/fine/fp16/review_budget.json) includes alternatives that at least one training file never compared.

If you already have four scalar scores per question, try the [opponent sensitivity check](OPPONENTS.md). It tests whether changing opponents can reverse a model ranking while keeping every winning and losing answer fixed.

## A short demonstration

The [Tülu 2.5 card](https://huggingface.co/datasets/allenai/tulu-2.5-preference-data/blob/main/README.md) specifies the average of the [HelpSteer](https://huggingface.co/datasets/nvidia/HelpSteer/blob/main/README.md) attributes except verbosity. Does `chosen` have the higher value? Reproduce the count two ways, with Python dictionaries and a SQLite join. Use Python 3.10+ with SQLite JSON functions and curl. This downloads about 74 MB if the files are absent. Starting in this directory,

```sh
export C="$(mktemp -d)"
export R=../../results/v4/history
python3 orientation.py "$C" --fetch --standalone --check "$R/orientation.json"
```

The command returns 8,123 comparable prompts, with 0 higher, 955 equal and 7,168 lower. Of 9,270 public pairs, exclude 20 absent prompts, one prompt shared across source splits, 487 identical texts, 538 ambiguous assignments and 101 cases where only other texts repeat. Using just training rows in the source adds one lower case. All 8,123 chosen texts achieve the minimum, counting ties. In 1,478 cases all four attributes strictly favor the rejected text. Checking just helpfulness gives 81 higher, 2,486 equal and 5,556 lower. Attribute definitions matter.

The full audit also checks [the earlier release](https://huggingface.co/datasets/allenai/preference-datasets-tulu) and the HelpSteer-tagged part of the Tülu mixture. Each contains the identical multiset of all 9,270 oriented pairs. These are three views of the same observations. [Columbia](https://huggingface.co/datasets/Columbia-NLP/DPO-HelpSteer) and [when2rl](https://huggingface.co/datasets/when2rl/HelpSteer_reformatted) share another set. Using the same four attributes on 7,893 aligned training pairs in either gives 7,202 higher, 571 equal and 120 lower. Their own exported scores are strict throughout. Avoid treating any one rating convention as universal ground truth. The [public HelpSteer checkpoint card](https://huggingface.co/allenai/tulu-v2.5-dpo-13b-helpsteer) names the split. It provides no hash of the training tensors.

## Is a strictly better answer necessarily unique?

[Argilla's cleaned release](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned) assigns a higher score to the chosen answer in all 60,917 pairs. In 53,254 we could also match both responses by exact Unicode text to one four-answer source list with distinct texts and 16 readable aspect ratings. In 13,760, several responses tie for best under the four-aspect mean. **All 13,760 pairs give credit to the first such response.** Uniform credit among the maxima would give 47.39% to the first. This order is in the original [OpenBMB list](https://huggingface.co/datasets/openbmb/UltraFeedback). The exported pair need not show it.

The Tülu mean-aspect split shows the same direction in 13,039 of 13,039 such cases among 49,790 matches. By comparison [RLHFlow](https://huggingface.co/datasets/RLHFlow/UltraFeedback-preference-standard) lists many pairs per prompt. Its 25,695 earliest selections in 53,587 qualifying pairs match the uniform expectation to two decimals in percent. Equal-prompt weighting also matches. This is a comparison of published assignments. It says nothing by itself about learning or the reason for the choice.

## Are two test splits interchangeable?

The revised [H4](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) and [TRL](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) files have the same 63,135 scored pairs with multiplicity. Each has disjoint training and test prompts. But 1,964 of H4's 2,000 test pairs occur identically in TRL training, and 964 of TRL's 1,000 in H4 training. Preserve the publisher, immutable revision and split in any evaluation. Confirm the model's actual training membership if making a leakage claim.

## Complete reproduction

Use a private local cache with sufficient space (allow 15 GB for all parts here including projections). Review [the public file manifest](releases.json), [secondary sources](annotations.json) and [additional derivatives](helpsteer.json) and follow each dataset's terms. No commit in this directory includes raw responses. From the same shell, set the environment variables above if needed.

```sh
python3 -m venv "$C/venv"
. "$C/venv/bin/activate"
python3 -m pip install numpy==1.26.4 pyarrow==23.0.1 orjson==3.11.8 sentencepiece==0.2.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest test_audit
python3 fetch.py "$C"
python3 fetch.py "$C" --verify
python3 records.py "$C"
python3 lineage.py "$C" "$R/releases.json" --check
python3 confirm.py "$C" "$R/releases.json" "$R/confirm.json"
python3 annotations.py "$C" --fetch --check "$R/annotations.json"
python3 orientation.py "$C" --fetch --check "$R/orientation.json"
```

Use Python 3.12 for the pinned environment. Download and verification are explicit. Omit `--fetch` from the last two commands once cached. `records.py` builds local checksummed indexes, including hashes of exact strings. `lineage.py` starts from these indexes. `confirm.py` reads the original strings independently for selected results. An existing report is checked, never overwritten. A modified parser needs a clean index location. A row with different scores stays an exact text pair but no longer counts as the same scored tuple. Use `split` counts under `confirm.json` (key `splits`) for multiplicity and score checks.

### Reading the files

* `releases.json → banks → NAME → against → H4_SPLIT` counts rows in NAME present in H4_SPLIT. `test_in` reverses the direction for each H4 test. `same` means prompt plus both answer strings with their declared roles. `reverse` requires distinct answers. Prompt overlap alone cannot recover which answer received credit.
* `origin → revised-original → distinct → aspects` uses the mean of helpfulness, honesty, instruction following and truthfulness. `overall` uses the separately recorded overall field. `both_unique` allows a repeat among the two unselected answers. Within each panel, `tied_max` counts chosen texts at a tied maximum, `first_tied` additionally requires the earliest one, and `tie` compares just the exported pair under this rubric. `first_and_restart` checks both a first maximum and the historical rejected-index rule. `same_grade` holds the winner and rejected grade fixed, then compares with an equal draw from the alternatives. Total variation is half the L1 distance of the two distributions. In prompt-weighted variants raw counts remain row counts.
* `annotations.json` compares the labels to their exact sources. On [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2/blob/main/README.md), 728 of 1,622 tied four-score comparisons have a nonzero separate human preference. Counts use the sign in the preference file, retaining both source orders. For [PRM800K](https://github.com/openai/prm800k) every one of 5,027 all-distinct matches pairs `solution` with `found_error`. Only 3,291 have exact stored answer equality for just the chosen answer. Exact answer strings are a separate measurement from step labels or mathematical equivalence.
* `orientation.json` reports every inclusion bucket, the exact score-gap histogram in quarter units, and attribute-wise dominance. `weak` requires one strict improvement and no losses. `strict` requires improvements on every component. `chosen` and `rejected` contain sums, with denominators in `order.n`. `vs` counts multiset intersections.

For methods and caveats see [Unpacking DPO and PPO, Appendix B](https://arxiv.org/pdf/2406.09279). The files can change independently of the reported experiments. These comparisons show relationships among pinned snapshots and do not ascribe behavior, intent or training history to a model author.

## Can an output matrix identify the matching comparison file?

[Analysis plan](../../prereg/v4_head_readout.md) · [Tülu models and data](tulu.json) · [Main result](../../results/v4/history/head_readout.json) · [Independent check](../../results/v4/history/head_confirm.json)

In the same directory and environment as above, these commands fetch 8 × 328 MB of weight slices plus the paired data. No model inference. The server must support HTTP ranges. Individual license terms still apply.

```sh
python3 heads.py "$C" --fetch --check "$R/head_readout.json"
python3 exposure.py "$C" --fetch --check "$R/head_readout.json"
python3 readout.py "$C" "$R/head_readout.json" --check
python3 reproduce.py "$C" "$R/head_readout.json"
```

`heads.py` checks the dictionary, tensor role, storage, dtype and shape. It reads byte ranges from a named published checkpoint, parsing ZIP metadata statically or reading the safetensors index. It checks the ZIP member CRC where applicable. The explicit `--check` compares each range to its committed digest. `exposure.py` tokenizes the last two alternatives after requiring identical earlier context. Subtract the shared prefix of the tokenized answers. For each token, subtract the number of occurrences on the rejected side from its count on the chosen side. Divide by their sum, center within bins of log frequency and normalize the resulting vector `w`. The main result restricts total count to [2, 128], excluding special IDs. The independent checker re-parses the entire HelpSteer split and checks all seven histogram hashes. Use `--full` on the checker for independent tokenization of all seven.

Subtract the common SFT output matrix from each DPO matrix, giving `D`. Neither strings nor tokens are passed through the network. A large norm of `D.T @ w` relative to the matrix norm suggests alignment, invariant under reversing the entire comparison file. Scoring all 49 combinations, the highest-total one-to-one assignment links each public dataset to the correct model. The same assignment maximizes the sum of log scores. All seven columns prefer the named checkpoint, but one row ranks its own file sixth. The more permissive all-frequency analysis recovers all row maxima. Using only tokens seen once fails at one-to-one assignment for the raw changes. The assignments are a finite diagnostic on a related collection. There is no random-sampling interpretation for the 5,040 permutations.

To read the **sign**, build an average of unit directions from other known model-file pairs and correlate the projected token changes with `w`. The designated HelpSteer model correlates +0.185 with the orientations of the public file. The six other models score between −0.010 and +0.011 on that file. The projected contrast restricted to the 7,168 inversions remains +0.179. The method uses other known mappings for calibration. This is a correlation among token types, with no direct claim about generations, behavioral preference rates, provenance of a specific row or utility of a trained model.

For future releases, check assignment invariance to direction, the proximity of the second-best pairing and whether file identity is confounded with domain, token frequency, response length, data size or the SFT reference. The harder test keeps the candidate texts fixed and changes only which got credit.

## Which response received credit?

[Protocol](../../prereg/v4_choice_readout.md) · [All seven](../../results/v4/history/choices_full.json) · [Same scores](../../results/v4/history/omitted.json) · [Opposite labels](../../results/v4/history/conflict.json)

The matching score above ignores orientation. For orientation, project each token's output change onto a common direction calibrated on the other model/file pairs. Center the projected values within the same count bins and divide by token counts. Sum over each side. For one dataset the same word can be useful even if it is ubiquitous in that domain. It must occur disproportionately on one side. Use the complete pairs to count tokens without their orientation. This is a transductive test. It may pick up aggregate length, topic and style.

After fetching the public release files and running the matrix checks above, run the following commands. Use an empty private cache for a clean rebuild. The local indexes and tokenized responses should stay there.

```sh
python3 duels.py "$C" --full
python3 decisions.py "$C" "$R/head_readout.json" "$R/choices_full.json" --full --check
for task in omitted conflict
do
  python3 omitted.py "$C" "$task"
  python3 omitted.py "$C" "$task" --reference "$R/head_readout.json" --out "$R/$task.json" --check
done
```

The seven full-file orientation rates span 51.61–62.28%. Simple length rules win in several comparisons. On HelpSteer, the shorter answer gets 66.67%, versus 61.71% for the projection. Among the two UltraFeedback recipes, 2,872 pairs have exactly the same prompt and texts but opposite labels. Calibrate with the *other five* models. Subtract one model's projected score from the other's to say which file preferred which answer. This recovers 61.33%, against 67.53% by assigning the longer response to the aspect-mean file. Among 375 pairs within 10% of one another in length, the same two rates are 66.80% and 51.33%. Changing the subset changes the scientific conclusion.

There is a smaller signal when replacing one answer by a comparison omitted from the training pair, with exactly the same public grade. On the aspect-mean and overall files, the projections respectively favor the selected positive in 52.07% and 53.76% of cases, and disfavor the selected negative in 53.29% and 53.30%. Comparing two unused alternatives yields 49.38% and 49.59%. These are corpus-level contrasts. They cannot establish a specific document's training membership or a causal effect. A [full-model check](../../prereg/v4_sibling.md) uses the same responses.

## Can it choose a file for a new checkpoint?

[Ten-model plan](../../prereg/v4_more.md) · [Ten new datasets and models](more.json) · [Results](../../results/v4/history/second.json) · [Independent implementation](../../results/v4/history/second_independent.json)

The initial seven assignments were known. The other ten come from the same public Tülu 2.5 DPO 13B series. Candidate files include two sets with full and 60,908-example versions. The ten assignments were held out from method development, and model cards define the answer key. There is no new architecture in this comparison. We never use a file's name to score its match. We do use the metadata to locate and verify each snapshot.

| Fixed score on ten new models and files | Unique first by model | Unique first by file | Maximum sum under one-to-one matching |
|---|---:|---:|---:|
| Norm of aligned change, 2 to 128 occurrences | 6 | 4 | 7 |
| Norm using unsigned exposure | 4 | 1 | 3 |
| Norm after randomly relabeling the exact same examples | 1 | 1 | 0 |
| Norm without a frequency restriction | 10 | 5 | 10 |
| Signed change calibrated on earlier examples | **10** | **10** | **10** |

The first row is the original assignment method. It exchanges Orca, SHP-2 and the full Stack Exchange file. Summing logs instead rescues the assignment, and both versions are recorded. For signed scores, build one feature direction from the first seven mappings, excluding the full HH mapping for its smaller sibling. Excluding HH for the entire panel also gives 10/10. Each designated score beats its own row and column alternatives. The smallest correct score (0.031) is below the largest mismatch (0.055). There is no universal threshold here. Use comparisons to alternatives.

After the seven-way commands, the following commands verify the second panel. The independent checker requires SciPy. It reads the same counted tokens and weight bytes but computes new scores and uses a different discrete optimizer.

```sh
python3 extend_data.py "$C" --threads 4
python3 expand.py "$C" "$R/head_readout.json" "$R/second.json" --check
python3 confirm_more.py "$C" "$R"
```

**Can the calibration come from one example?** [Follow-up](../../results/v4/history/probes/base_outcomes.json) on the now-known panel. A direction from **any one** of the original assignments suffices for 10/10 under one-to-one matching. Independent retrieval at 2–128 occurrences is less consistent. A direction from the [starting model alone](../../prereg/v4_unnamed.md) retrieves 5/10 models' files by row and 8/10 jointly. One fixed random direction gets 7/10 and 8/10, respectively. These controls rule out a claim that the mean starting activation explains the effect.

## What can two models reveal together?

On 13,479 full-context UltraFeedback pairs shared by two public 13B models' files, compare each model's log odds for the same two responses. Use the absolute difference to prioritize inspection without knowing their labels. Of the 1,348 largest differences, 1,330 are label disagreements. Among all 2,859 disagreements the signed difference assigns the winners correctly 2,856 times. This measures agreement with published decisions given the actual candidate responses. It does not establish what the models would do on a fresh question. See the [working paper](../../paper/trace/trace.pdf), [precision check](../../prereg/v4_precision.md) and [full-model analysis](../../results/v4/fine/fp16/joint_labels.json). The original BF16 sibling scores failed a numerical check and are excluded.

Test the version of the benchmark too. A comparison of Zephyr with three revised-data fits changes from −11.73 points on the October 2023 test to +10.61 on the revision. Over 85% of test prompts in each release appear in the other's training file. Filtering either version's training prompts out of both tests gives two small, mostly shared sets and no clear difference between models. See the [paired version comparison](../../results/v4/history/split_reversal.json).

## What changed in the published policies?

A first check uses all the layers of the public checkpoints. For answer `y` given prompt `x`, use `log p_DPO(y|x) − log p_SFT(y|x)`. Include EOS. Compare the two answers under the same prompt. This is the ordering of DPO implicit rewards under a positive scale, given the stated reference. It is different from the most likely response under the tuned model.

* On 7,136 eligible comparisons where the exported HelpSteer winner had the lower four-aspect sum, the [published HelpSteer policy](https://huggingface.co/allenai/tulu-v2.5-dpo-13b-helpsteer) gives it a larger change in 6,826 (95.66%). The proportion is 95.88% within 10% length difference. On the 1,469 pairs where all four individual attributes are lower, the count is 1,450 (98.71%). Of 953 equal sums, it favors 854 exported winners. [Protocol](../../prereg/v4_direct_public.md), [scores](../../results/v4/public_orientation/public_main.json), [raw reconstruction](../../results/v4/fine/bf16/independent_orientation.json).
* For validation, average over all strict answer pairs within each prompt, then across 407 prompts. The larger sum gets the larger implicit reward 32.35% of the time. Within 10% length, the proportion rises to 47.97% on 181 prompts. Two [other checkpoints](../../results/v4/public_orientation/public_prm_overall.json) from the same series get 59.1% (overall UltraFeedback) and 46.8% (PRM800K) on the full validation slice. Training-file agreement and held-out quality answer different questions.
* In a [separate family](../../prereg/v4_negative_credit.md) H4 preferences change across releases. On 6,954 exposed prompts with exactly the same preferred text and two different, equally rated negatives, the public Zephyr model gives the historical negative the smaller gain in 80.74% of cases. Fits using the revised file give this direction 37.98% of the time. The checkpoints also differ in training recipe and other examples. The [output matrix alone](../../results/v4/history/zephyr_trace.json) gives 55.15%, behind the simple length comparator. See the [policy scores](../../results/v4/history/negative_main_3.json) and [version audit](../../results/v4/history/overlap.json).

These are observations of public artifacts. They cannot identify a developer's intention, the exact input pipeline, or the quality of a newly generated answer. [The controlled comparison](../../prereg/v4_orientation_trial.md) uses the same text with different signs. [The finer-precision study](../../prereg/v4_precision.md) checks numerical stability.

## Remove the last known mapping

The [anonymous comparison](../../prereg/v4_unmatched.md) removes a proposed model and data file before estimating the direction from the other checkpoints and files. Compute provisional matches on that smaller matrix using log magnitudes. Orient a shared vector with the labels of those tentative matches. Use only that vector to score the missing entry. Neither an original training log nor a ground-truth mapping is supplied. We know the results on these files from developing the earlier methods. This is a new analysis of **already studied** examples.

| Features | File retrieval for each policy | Policy retrieval for each file | Joint assignment |
|---|---:|---:|---:|
| Ten, 2–128 occurrences | 9 | 9 | 10 |
| Ten, all frequencies | 10 | 10 | 10 |
| Ten, permuted labels at 2–128 | 1 | 1 | 1 |
| Seventeen, 2–128 occurrences | 16 | 16 | 17 |
| Seventeen, all frequencies | 17 | 17 | 17 |

The [same record](../../results/v4/history/unmatched.json) includes alternative methods. Averaging over all possible matches at all frequencies gives 4 correct model queries in 17. Splitting token IDs in two and checking cosine alignment within each proposed match gives 17 correct model queries and 13 correct file queries. Even the raw magnitude gives a perfect joint assignment at all frequencies. A joint objective can mask real failures of independent retrieval. The data sets differ in token frequency, size and normalization, so this comparison cannot resolve what drives the alignment.

After the earlier commands, run `python3 unmatched.py "$C" "$R" --check`. No new data access is required.

The [unsigned counts experiment](../../prereg/v4_unigram.md) estimates a projection direction using reference weights and word frequencies before asking which tokens received credit. Run `python3 unigram.py "$C" "$R" tulu` after building the 17 model and file caches. This is a follow-up on a known collection. Score the additional models below before interpreting it as a general test.

## Matching candidate mixtures at a new scale

The [cross-scale protocol](../../prereg/v4_wide.md) specifies ten paired checkpoints, ten mixture releases and one additional checkpoint with potentially ambiguous metadata. The [audit checks](../../prereg/v4_wide_checks.md) include the diagonal-only baseline, before/after baselines, length labels, common prefixes, data overlap and independent implementation. [Metadata](wide.json) and [matrix headers](../../results/v4/history/wide/headers.json) record the public artifacts. Reading the 405B model needs its final projection and the corresponding starting layer, about 4.2 GB each. It does not require inference or full model weights.

Use a fresh cache outside version control. The data download alone needs about 13 GiB, plus temporary storage and aggregate counts for both tokenizers. Allow at least 35 GiB total for a single process. Add `tokenizers==0.22.2` to the earlier environment. The following steps fetch the public matrices from byte ranges. Run them in this directory with an account and network authorized for these data. Keep checkpoint matrices and response-level files private.

```bash
export W="$(mktemp -d)" T="$(mktemp -d)"
export OUTPUT=../../results/v4/history/wide
python3 -m unittest test_audit test_wide test_unigram
python3 wide_source.py "$W" --fetch
python3 wide_source.py "$W" --fetch --tokens
python3 wide_source.py "$W" --fetch --data o21 o27 o213 o232 o3t o3tg o3ig ll8 ll70 ll405
python3 wide_data.py "$W" "$OUTPUT" index all
python3 wide_data.py "$W" "$OUTPUT" overlap all
python3 wide_data.py "$W" "$OUTPUT" count all
for k in o21 o27 o213 o232 o3t o3tg o3ig ll8 ll70 ll405 o3i
do
  folder=$(mktemp -d "$T/projection.XXXXXX")
  python3 wide_score.py "$W" "$OUTPUT" "$k" --fetch --keep "$folder" || exit 1
  python3 wide_confirm.py "$W" "$OUTPUT" "$k" --folder "$folder" || exit 1
  python3 unigram.py "$W" "$OUTPUT" "$k" --folder "$folder" || exit 1
  rm -- "$folder/$k"_{s,d}.matrix "$folder/$k"_{s,d}.receipt.json
  rmdir "$folder"
done
python3 wide_score.py "$W" "$OUTPUT" combine
python3 wide_confirm.py "$W" "$OUTPUT" combine
python3 unigram.py "$W" "$OUTPUT" combine
```

Within either indexing or counting, pass individual file keys in place of `all` to divide the workload. Overlap needs every index. Projection queries need all count panels for the corresponding tokenizer. The final table and its independent check require every query. Use a fresh output directory if computing from scratch. The independent check starts at the archived counts, reads the same public matrix bytes again, reconstructs the primary statistic and solves the assignment using dynamic programming. It tests neither the identities in the public cards nor the actual training inputs.
