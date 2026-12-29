# Credit for intermediate calculations

The supplementary archive supports two different checks. The first works entirely offline in a few seconds. It reconstructs contrasts from the grades. The second starts with the original academic datasets and open weights, and reconstructs the main one-operation experiment. Training is optional.

## Check the reported statistics

Use Python 3.10 or later with NumPy. Extract the archive into an empty directory, change to that directory, and run

```sh
python3 verify.py
python3 evaluate.py --out estimates.json
python3 evaluate.py --only paired-qwen3-asdiv --draws 10000 --out paired.json
```

`verify.py` verifies the archive, the toy arithmetic in Figure 1, the two weight matrices and the logit identity. It checks both positive and negative score orientations on constructed examples and cross-checks shared cohorts across studies. `evaluate.py` prints a subset of estimates and optionally saves every computed contrast and fit. Omit `--only` for all panels. Requesting 10,000 draws over every panel takes longer. Each draw resamples whole training fits and problems independently (database clusters in SQL), keeping histories, display orders, prompts and stochastic repeats together. A one-fit interval resamples the questions only. Separate panels reuse some questions. The estimates and intervals in the archive use an explicitly fixed resampling seed and the shuffled problem order. Percentiles may vary slightly from an independent calculation on the original order. The paper generally uses 10,000 draws, 95% limits and two-sided 99.167% limits for six comparisons. The two-instruction transfer to AddSub adjusts for two comparisons. The explanation experiments use 30,000 draws for 24 primary and 72 performance comparisons. Pass the corresponding number to `--draws` to use that resample size. The three fits provide little information about the tails of a population of possible training runs.

### Check a contrast by hand

Each row of `tallies.csv` has counts for one panel and training fit. For the history pair F and L, the four cells put the passing proposal first or second (F1, F2, L1, L2). Start from the right-answer counts. Subtract the two middle columns from the outer two and divide by twice `n`. Multiply by 100 to reproduce C in points. Reverse the sign for wrong answers. `C_num` and `W_num` give the signed numerators. The direct-answer columns give successes. Aligned and mirror require the four exact correct or specific wrong outcomes under the worked instruction. Check adds a separate requirement. For single operations both histories must be right under the direct instruction in both orders. For the original and replacement expressions both histories must solve alone and execute each expression correctly on its own. An empty field means that condition was absent. The four-way and joint columns are measured on the paired grades. They cannot generally be calculated from marginal counts. The verification program reconstructs the entire file.

## Read the data

`panels_grade.json` lists all histories, shapes, feature names, numeric scales and array digests. Every data file contains numeric arrays without pickle. A file named `paired-qwen3-asdiv.npz` covers a paired-instruction history, Qwen3-8B and ASDiv. The two-dimensional masks have question and feature axes. Except for training diagnostics, higher-dimensional arrays start with history, fit and question axes and end with features. Between these come the prompt and/or display axes. A one-operation display index of zero places the correct calculation first. The six prompts in order are work, direct, explicit one-integer work, show, skip, and verbal operators. Each changed operand is paired with its original. The reference model without training is repeated across seed positions where a comparison requires pairing. Shuffled rows preserve correspondence. The mapping, question text, proposals, generated strings, trained adapters and source identifiers are omitted. This supports checking the aggregation and uncertainty. Verifying raw generations requires the second procedure.

- `one` uses the mixed-instruction training set. `paired` gives both instructions on every training question. `ordinary` evaluates the single-trace collectors on the same one-operation test. `grade` contains six disjoint end states, a more permissive last-value grade and two exact strings. The latter count exact generated answers, without giving their text. `prob` stores rounded probabilities with a scale of 65,535. `odds` is log odds within two answers, rounded to .001 nats. Use the initial-token mask to restrict first-token comparisons. The script shows these estimates separately under `work_start` and the corresponding other prompts.
- `path` and `transfer` use the original and replacement pair of proposers. `trace` is the same original pair under the ordinary single-trace collector. `whole` stores all problems by original and reversed order. `choice` and `direct` are restricted to disagreements with both values absent from the supplied numbers. In these arrays the correct proposal is first, then last. The filtered rows occur in the same order as the true entries of `masks.hidden`. `validity` distinguishes an arithmetic expression from a bare numeral. `expr0` and `expr1` indicate the two strict successes. `key0` and `key1` additionally accept a correct standalone number. The numerator for correcting both valid but wrong expressions retains the entire task as denominator.
- `trace` also includes `eligibility` indicators and, on cases with two distinct wrong results fulfilling both absence checks, `either` indicators of producing the first or the second displayed result. The latter entries are unused zeros elsewhere. `stocktrace` includes the corresponding judgments and accuracy for the original untrained numerical reader when available. The `sensitivity`, `complete`, `ceiling` and `distinct` sections of the output separate the dose comparison, full populations, deviations from pure selection, and paired shifts between two errors.
- `replay` contains sampling frequencies, forced-prefix and changed-operand controls. Eight sampled answers are represented by one count scaled by eight, never eight independent questions. `stock` gives the unmodified instruction model's longer-form generations on all problems. The condition axis is unaided, original order and reversed order.

- `grad` and `adam` compare four coupled histories by matching the size of the gradient increment and the AdamW update increment, respectively. The histories give first or last priority at the first divergence (JF, JL) or a later token (KF, KL). `grade` indexes the correct proposal first, then last. Numerical tasks include the specific error and programming tasks repeat one unaided score on both orders. Each SQL `groups` row identifies one database anonymously. Bootstrap draws resample whole databases, preserving the question-weighted accuracy within a draw. Run `python3 evaluate.py --steps --out steps.json` to inspect the exposure tests and signed losses. The per-fit `steps` axis follows optimizer time. It records full-strength and realized gradient lengths (unit, raw), full-strength and realized optimizer lengths (full, actual), and strength (scale). The single `status` record per fit gives counts of eligible batches, discarded solves and targeted ties, signed losses at both locations, the summed learning-rate-weighted gradient length, the sizes of the summed gradient and optimizer increments, and net movement. The diagnostics repeat when the same fit is scored on different tasks. These arrays use unscaled floating point values.
- `rules` presents both instructions together. The four axes after problem index the active rule (work or direct), the position of the work option (A or B), order of the commands (use or ignore first), and position of the correct operation. The `long` tasks check instruction following when both proposals have multiple operations. One number, more than one and invalid output are disjoint and exhaustive there.
- `free` uses the two numerical training histories with a prompt asking for an explanation. Both writers failed to deliver the format, so only the first fit was run. `word` changes credit on the first difference between prose explanations. `whole` does so for the entire explanation. The Qwen single-token condition stopped at the first fit. `draft` asks for a calculation followed by an explanation. Its extra axis after order selects a free reply, a supplied correct calculation, a supplied incorrect one or a bypass. Only free replies are scored outside the hidden conflicts. Supplied entries there are unused zeros. These arrays use original and reversed solver order. The correct proposal is first in the original order when `masks.s0` is true on conflicts.
- In the explanation files, `masks.use` marks the accuracy sample. It covers all GSM8K and SVAMP and 1,000 prespecified TabMWP questions. `masks.hidden` marks the 924 conflicts across tasks. These two populations overlap. `stock` in those files stores three aligned binary reference scores per problem, without an extra fit axis. The columns give solo, original order and reversed order. Distinguish this from a separate full-workload file whose name begins with `stock`.

The history names `forkF` and `forkL` correspond to first and last credit, `nextF` and `nextL` to the adjacent token, `sym` to unmodified unit weights and `base` to no training. In a name such as `p80` the number is the nominal percentage of ties resolved toward the first display position. `balance100` and `balance0` replace one label with a 50/50 target. All rate estimates are percentage points. `C` is half the change in the accuracy gap between the two display orders. `W` reverses the sign for the designated wrong value. Neither number alone gives the change in order-averaged accuracy.

## Reconstruct the one-operation experiment

This part needs local copies of external inputs. No command downloads material or sends data. For each item below, create a local file or symlink at the indicated path within the extracted directory. The loaders check the original file digests. Use the sources under their respective licenses.

- `data/gsmtrain.jsonl` is [GSM8K training](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl).
- `data/svamp.json` is [SVAMP.json](https://github.com/arkilpatel/SVAMP/blob/78e727689e1c1bebfc4be39c446898e8e10b0518/SVAMP.json).
- `data/singleop.jsonl` is [MAWPS SingleOp](https://github.com/QwenLM/Qwen2.5-Math/blob/a45202bd16f1ec06f433442dc1152d0074773465/evaluation/data/mawps/singleop.jsonl).
- `data/nlu-asdiv-dataset/dataset/ASDiv.xml` is [ASDiv](https://github.com/chaochun/nlu-asdiv-dataset/blob/883f90a9a65bf00304ba8f37423910fe743abc47/dataset/ASDiv.xml).

```sh
python3 replicate.py questions
```

Expect 568 ASDiv, 417 SingleOp and 270 SVAMP records. This step needs neither a tokenizer nor a GPU.

For the optional GPU steps we used Python 3.12.13, NumPy 1.26.4, torch 2.11.0, transformers 4.57.6, tokenizers 0.22.2, accelerate 1.13.0, peft 0.18.1 and safetensors 0.7.0. Use an available GPU with BF16 support and sufficient device memory. Put model snapshots, including complete tokenizers, at

- `models/o37` for [OLMo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc).
- `models/qwen3` for [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).

Generate the two banks once. The gold answers are excluded from the prompts. The design command needs both tokenizers. A fit uses one model at a time.

```sh
python3 replicate.py proposals --reader o37
python3 replicate.py proposals --reader qwen3
python3 replicate.py design --reader o37 --regime mixed --arm forkF --fit 1
python3 replicate.py fit --reader o37 --regime mixed --arm forkF --fit 1
python3 replicate.py fit --reader o37 --regime mixed --arm forkL --fit 1
```

The mixed study has five histories. To reproduce the primary test run all five at `--fit` 1, 2 and 3 for each reader. Repeat with `--regime paired` for `forkF`, `forkL` and `sym`. The two commands above illustrate a single paired contrast. The first stage writes local files to `offers` and the last stage writes one local JSON with grades to `outputs`. They fail if that file exists. Each grade key ends in an instruction name and order. Compare the same key across histories. `score_fits.py` summarizes pairs of local outputs.

The archive contains the original targeted masks, paired loss, exact expression evaluator, scoring rules and prompt builders extracted from the experiment code. File loading, scheduler integration, hashes of private inputs, and checks tied to a particular generation run have been replaced by a local driver. The original bank gave 935 eligible intervention questions. The data selection takes up to 1,152 passing pairs. An independently generated bank can change which items qualify, the number of eligible prefixes, and the metrics. The driver prints the realized counts and tests the actual token conservation. Too few passing pairs or single winners cause an explicit failure. Replaying BF16 training or decoding is not guaranteed to be bitwise reproducible. We include the unmodified single-trace local-loss function for inspection. The optional driver covers the mixed and paired-instruction interventions and the one-operation tests. The preceding score package covers a wider set of analyses.
