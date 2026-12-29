# Credit for intermediate calculations

The supplementary archive supports two different checks. The first works entirely offline in a few seconds. It reconstructs contrasts from the grades. The second starts with the original academic datasets and open weights, and reconstructs the main one-operation experiment. Training is optional. Use `python3 generator_cases.py` for the original and replacement one-operation subsets, with the separate single-number check and paired intervals. The two sets can overlap. The two generators agree on the operation count in these cases and disagree on the final number.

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

`panels_grade.json` lists all histories, shapes, feature names, numeric scales and array digests. Every data file contains numeric arrays without pickle. A file named `paired-qwen3-asdiv.npz` covers a paired-instruction history, Qwen3-8B and ASDiv. The two-dimensional masks have question and feature axes. Except for training diagnostics, higher-dimensional arrays start with history, fit and question axes and end with features. Between these come the prompt and/or display axes. A one-operation display index of zero places the correct calculation first. The six prompts in order are work, direct, explicit one-integer work, show, skip, and verbal operators. Each changed operand is paired with its original. The reference model without training is repeated across seed positions where a comparison requires pairing. Shuffled rows preserve correspondence. For `one`, `paired` and `ordinary`, matching question order across fits, policies and writers within a dataset was checked from the ordered source identifiers before using the same secret permutation. Compute the number of training fits with each outcome for each problem with `evaluate.repeated(evaluate.read("one-o37-asdiv"))["aligned"].sum(0)`. Pass `ordinary=True` for `ordinary` histories. `both_positive` requires all direct replies correct plus a strictly positive accuracy contrast and a strictly positive opposite-signed specified error contrast on that problem. The mapping, question text, proposals, generated strings, trained adapters and source identifiers are omitted. This supports checking the aggregation and uncertainty. Verifying raw generations requires the second procedure.

- `one` uses the mixed-instruction training set. `paired` gives both instructions on every training question. `ordinary` evaluates the single-trace collectors on the same one-operation test. `grade` contains six disjoint end states, a more permissive last-value grade and two exact strings. The latter count exact generated answers, without giving their text. `prob` stores rounded probabilities with a scale of 65,535. `odds` is log odds within two answers, rounded to .001 nats. Use the initial-token mask to restrict first-token comparisons. The script shows these estimates separately under `work_start` and the corresponding other prompts.
- `path` and `transfer` use the original and replacement pair of proposers. `trace` is the same original pair under the ordinary single-trace collector. `whole` stores all problems by original and reversed order. `choice` and `direct` are restricted to disagreements with both values absent from the supplied numbers. In these arrays the correct proposal is first, then last. The filtered rows occur in the same order as the true entries of `masks.hidden`. `validity` distinguishes an arithmetic expression from a bare numeral. `expr0` and `expr1` indicate the two strict successes. `key0` and `key1` additionally accept a correct standalone number. The numerator for correcting both valid but wrong expressions retains the entire task as denominator.
- `trace` also includes `eligibility` indicators and, on cases with two distinct wrong results fulfilling both absence checks, `either` indicators of producing the first or the second displayed result. The latter entries are unused zeros elsewhere. `stocktrace` includes the corresponding judgments and accuracy for the original untrained numerical reader when available. The `sensitivity`, `complete`, `ceiling` and `distinct` sections of the output separate the dose comparison, full populations, deviations from pure selection, and paired shifts between two errors.
- `replay` contains sampling frequencies, forced-prefix and changed-operand controls. Eight sampled answers are represented by one count scaled by eight, never eight independent questions. `stock` gives the unmodified instruction model's longer-form generations on all problems. The condition axis is unaided, original order and reversed order.

### Joint sampling

The three sets of one-operation grades include two additional evaluations. `sample_display` holds the order of the two proposed calculations fixed between histories, requires both direct answers correct, and predicts which writer gives the right number and which gives the particular wrong number under the every-result request. It averages the two displays within problem. `sample_eight` requires the corresponding pattern in both orders together. `sample_four` uses both orders and omits the Direct prompts. `sample_display_unique` and `sample_distinct` repeat the fixed-order and eight-answer comparisons on questions unique to one dataset. All event summaries are expectations over hypothetical samples at temperature one.

In each case, `event` is a lower bound on the event alone for any coupling. `lower` and `upper` bound the event probability minus its reversed counterpart, even if all remaining probability mass can produce the same grades in other ways. `canonical_low` and `canonical_high` restrict the events to specific token sequences including termination. The bounds use a one-unit allowance for quantization in each stored probability. `independent` and `reverse_independent` multiply the stored canonical probabilities. These two descriptive estimates assume independence. The checks in `joint_sample.py` and `fixed_sample.py` require no external optimizer.

### Explanation and control experiments

- `teach` records the two teachers' free replies as grades on 973 new GSM8K training questions. The order axis places the first generator first, then last. `valid_first` says whether that generator's proposal passes. `selected` marks the responses retained for students. All four final boxes must pass, regardless of calculation. The `used` summary normalizes within fit by its retained count and averages the fit means. These descriptive numbers have no bootstrap. The raw grade arrays retain all 973 questions. The `reference` flag uses a text pattern for possible position words. It cannot measure the meaning of a reference.
- `student` records held-out replies from fresh students of each teacher (F or L). RF and RL reverse which proposal display gets each unaltered teaching reply within a question, for F and L respectively. The reflected contrast uses RL minus RF to test a reversal. The sum of the ordinary and reflected effects equals the sum of F versus RF and RL versus L. The `use` mask identifies the whole benchmark or its fixed 1,000-question subset. `hidden` identifies the primary conflicts independently. As in `draft`, some TabMWP conflicts are outside the 1,000-question subset.
- `digit` is the within-teacher label exchange, when the initial student experiment advances. JF and JL keep their respective predecessor's replies and teacher-forced prefixes. They exchange the label at one earlier differing numerical token between the two displays wherever eligible. These panels repeat the same grades for F, L, RF and RL in matched order. The offline check compares them row by row. The statistic `draft_H` is the drop from F versus L to JF versus JL on calculation accuracy. `draft_error_H` uses the specific mistaken result with reversed sign. `yes_H` and `bad_H` use the final boxes. The analysis code verifies that each drop equals the sum of the within-teacher changes.
- `title` uses whole-reply likelihoods. After question come instruction (work or direct), location of the correct expression, and a free, Answer or Solution start. The numerical score includes termination. The two free canonical probabilities sum over both headings. Verify each as a weighted sum of the two probabilities after supplying the headings, using the measured first-line probabilities. `qualified` requires all eight direct answers correct and the predicted pattern of eight answers under work. Each reversal switches the assignment of correct and incorrect proposed results.
- `stop` varies a common parser in a replay with the same fitted weights for the two parser conditions. Axes after question in `grade` are full output or first line, original or replacement pair, position of the changing solver and outcome. The earlier fit's accuracy bits appear in `prior` in source and display order. The masks under `raw` and `line` identify individual success, executability (`expr`), conflict membership with answers absent (`hidden`) and whether the text changed (`trim`). Recompute the contrasts with `python3 evaluate.py --only stop --out stop.json`. The reported placement effect on the replacement and the effect of cutting off extra text are different comparisons.
- `grad` and `adam` compare four coupled histories by matching the size of the gradient increment and the AdamW update increment, respectively. The histories give first or last priority at the first divergence (JF, JL) or a later token (KF, KL). `grade` indexes the correct proposal first, then last. Numerical tasks include the specific error and programming tasks repeat one unaided score on both orders. Each SQL `groups` row identifies one database anonymously. Bootstrap draws resample whole databases, preserving the question-weighted accuracy within a draw. Run `python3 evaluate.py --steps --out steps.json` to inspect the exposure tests and signed losses. The per-fit `steps` axis follows optimizer time. It records full-strength and realized gradient lengths (unit, raw), full-strength and realized optimizer lengths (full, actual), and strength (scale). The single `status` record per fit gives counts of eligible batches, discarded solves and targeted ties, signed losses at both locations, the summed learning-rate-weighted gradient length, the sizes of the summed gradient and optimizer increments, and net movement. The diagnostics repeat when the same fit is scored on different tasks. These arrays use unscaled floating point values.
- `rules` presents both instructions together. The four axes after problem index the active rule (work or direct), the position of the work option (A or B), order of the commands (use or ignore first), and position of the correct operation. The `long` tasks check instruction following when both proposals have multiple operations. One number, more than one and invalid output are disjoint and exhaustive there.
- `free` uses the two numerical training histories with a prompt asking for an explanation. Both writers failed to deliver the format, so only the first fit was run. `word` changes credit on the first difference between prose explanations. `whole` does so for the entire explanation. The Qwen single-token condition stopped at the first fit. `draft` asks for a calculation followed by an explanation. Its extra axis after order selects a free reply, a supplied correct calculation, a supplied incorrect one or a bypass. Only free replies are scored outside the hidden conflicts. Supplied entries there are unused zeros. These arrays use original and reversed solver order. The correct proposal is first in the original order when `masks.s0` is true on conflicts.
- For `draft`, the `verified` estimates multiply each problem's signed contrast by the indicator for all four correct final boxes. The denominator is all conflicts. `accepted` is the mean of that indicator. Dividing `within` by `accepted` gives a conditional contrast as a fraction only when that denominator is positive. `stable` additionally requires all twelve answers with supplied prefixes to be correct. `lasttwo` repeats the calculation on the second and third fits.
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

### Optional check on the resampling tail

The original percentile interval for the lower limit on the fixed-display signed comparison uses 10,000 draws. With SciPy installed, run `OPENBLAS_NUM_THREADS=1 python3 resample.py` to verify its lower endpoint using an approximation to the full distribution of the item and fit resampling law. The check enumerates the ten possible unordered sets of three resampled fits, retaining multiplicities. For each set it convolves the empirical distribution of the fit-averaged scores using a zero-padded Fourier transform. Each output row shows the grid width in percentage points, the range for the adjusted lower endpoint allowing half a grid step of rounding error, and the corresponding range for the fraction of bootstrap means at or below zero. The ranges allow for discretization. They do not cover floating-point errors, model variability, or generalization to new problems.

### Verified teaching in both directions

In `lesson` and `relay` panel names, the model tag identifies the teacher. The student is the other family. In `lesson` each pair gives two displays per teaching question. The two bits `left` and `right` identify the proposal in the original order whose complete numerical trace the teacher emitted. Both bits are zero on rejection. `valid` requires four replies accepted, `matched` additionally requires identical reply multisets, `changed` reports an exchange of the two valid traces and `kept` denotes actual student enrollment. The software recomputes these intersections and the flow of cases before and after balancing from binary grades. No question, value, token ID or proposed expression is included.

In `relay` the first three benchmarks have one prompt class. ASDiv, SingleOp and the 270-question single-operation SVAMP subset (`short`) have Work and Direct, in that order. The grade tensor includes both orders and all three students. The analysis orients the conflicts by the valid proposal and retains every problem, including illegal proposals, in the separate absolute accuracy estimates. `error` indicates the particular incorrect numerical answer only on eligible conflicts. Apply this interpretation only if the corresponding direction reached student training.

### Rebuild the cross-family experiment

`relay.py` is a second optional driver. It uses the same offline environment and five benchmark datasets. Start with the files for the one-operation experiment, including the two local training proposal files from `replicate.py`. Add the raw GSM8K main test JSONL as `data/gsmtest.jsonl` and TabMWP dev JSON as `data/tabmwp-dev.json`. See `materials.SOURCES` for the exact hashes. The SVAMP file serves both evaluations. The output directory `relay` is local and can contain benchmark and generated text. Keep it private.

In addition to the two base models, place these snapshots in the folders shown. The three additional models only generate expressions. The largest requires capacity for a 32B model in BF16 plus generation memory.

| Folder below `models` | Model | Revision |
|---|---|---|
| `o332` | allenai/Olmo-3.1-32B-Instruct | `ac0587e4a7744a551c059d8cd17ba220bc940dae` |
| `q314` | Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` |
| `gr8` | ibm-granite/granite-3.3-8b-instruct | `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` |

Generate the added suggestions once. Model-generated outputs vary across inference stacks. The `design` command builds a new pool and reports its realized size and checksum. The original study had 1,036 ties and 768 single successes. The test keys are used to determine eligibility and grades and never enter the prompt.

```bash
for model in o332 q314 gr8
do
    python3 relay.py propose --reader "$model" --part train
done
for model in o37 qwen3
do
    python3 relay.py propose --reader "$model" --part test
done
python3 relay.py design
```

In all remaining commands `--reader` identifies the **teacher**. `--fit 1` uses the first pair of teacher histories and fresh students in the other family. The two teachers generate answers on both displays. The `match` command verifies the full answer stream, checks the paired student batches, and prints the number of examples remaining at each stage. It will stop if the final number of examples is below 64 or no assignments change. This fixed rule also applies to the student command. For every eligible pair, train the three students. Use `--fit 2` and `--fit 3` for additional fit pairs. Output paths are unique and existing fit files are protected from replacement.

```bash
for model in o37 qwen3
do
    python3 relay.py teach --reader "$model" --policy forkF --fit 1
    python3 relay.py teach --reader "$model" --policy forkL --fit 1
    python3 relay.py match --reader "$model" --fit 1
    for policy in F L Draw
    do
        python3 relay.py student --reader "$model" --arm "$policy" --fit 1
    done
    python3 relay.py show --reader "$model" --fit 1
done
```

`show` reports the paired accuracy and specific-error contrasts in points for this local fit. In the saved arrays, each dataset's first dimension follows original item order. Within each question, the axes index command, display and six grades in `relay_design.NAMES` order. A suffix `_f` marks three flags for each question, namely whether each proposal passes and whether the question belongs to the conflict set. The `labels` matrix stores the teacher checks, in the exact row order used for `lesson`. The primary conflict sample can change when regenerating proposals. The archive's main scoring program recovers the paper estimates from the historical grades instead.

### Audit a different training history

Use `python3 credit_flow.py` for small examples and `python3 check_credit.py` for tests against an independent implementation using full prefixes and enumeration over every label subset. Both need Python only. With your own data run `python3 credit_flow.py batches.jsonl`. Each line represents one pair of optimizer batches. Here is an example in which one complete solution changes to another.

```json
{"eos":0,"left":[[[6,7],[10,60,0]]],"right":[[[6,7],[42,60,0]]]}
```

Each row is a prompt token sequence, a teacher-forced response including the unique final stop token, optionally the loss weights at those positions, then optionally a list of edits. Each edit gives a zero-based position and its replacement label. Leave the observed continuation untouched. For example, `[[6,7],[10,60,0],[1,1,1],[[0,42]]]` gives credit to 42 on a prefix where the model subsequently sees 10. A soft target can be encoded with two copies weighted appropriately. Use nonnegative integers, short decimals or rational strings. For exact powers of two the decimal values and binary fractions coincide. The default divisor is the sum of loss weights on each side. Use `"divisors":[a,b]` to set the actual denominators explicitly, for example when some prefix tokens are masked. Supply the entire pair of batches at once so identical contexts are aggregated. No input text or token IDs are emitted. The audit applies to teacher-forced cross-entropy without smoothing, dropout, cross-example attention, clipping inside the loss or other extra terms.

`credit_totals.csv` gives the corresponding diagnostics for the fitted designs. Prefixes from different optimizer steps are counted separately. The counts are summed over steps. A position bin is one prompt, reply index and label. The two flow violation counts give prefixes where incoming credit differs from the sum of outgoing credit, separately for each side. The five distances average over optimizer steps in loss units. `reassigned` measures changes to the conditional label distribution at shared prefixes. `exposure` measures changes in prefix mass. `table_distance` measures changes in the joint table, `prompt_mass_distance` measures only at the empty reply prefix, and `terminal_distance` measures only stop edges. These scores need no fitted model. They distinguish interventions on the training objective and cannot tell whether a model will later favor the first candidate.

### Test what survives a second round of training

Use `python3 practice_metrics.py` and `python3 logged_metrics.py` for the two sets of student estimates. Add `--intervals` to recompute the paired resampling tests with 10,000 draws. Use `python3 issued.py` to reconstruct teacher counts, including cases without enough accepted examples to teach a student. The three scripts use only Python and NumPy.

* In `practice-TEACHER.npz` the axes are paired fit, student (`WF WL WDraw BareF BareL VisibleF VisibleL`), item, request (work followed by direct), location of the correct proposal (first followed by last), and grade. Grades indicate strict success, specified error, valid format, success and specified error under the last-value test, a complete numerical reply, and hitting the token cap. The last-value test still requires a terminated reply containing only numbers in the specified format, one per line. `tab_single` repeats the 137 one-operation rows of `tab`.
* In `issued.npz` each matrix describes a complete run of 5,425 GSM8K inputs. Columns give group (0 neither succeeds, 1 a single success, 2 identical successful traces, 3 distinct successful traces), the two independent display coins, acceptance, the index of the sole valid proposal or of the accepted distinct trace (−1 if neither applies), and inclusion after trimming. For one success the index is known even on rejection. There is no alternate orientation trial to consult at filtering time.
* In `logged-TEACHER-STUDENT.npz` the axes are fit, teacher history (Earlier and Later, or a single unadapted writer), student order (Linked and Independent), item, request, correct location, and grade. The first six grades follow the other verified student study, adding three for exactly one result (success, specified error, valid). Counts in all arrays refer to questions in a dataset. Different views, histories, and the repeated TabMWP subset do not supply independent items.

### Recreate the follow-up students

Use `students.py` in the GPU environment described for `relay.py`. The first argument is always the teacher. The integer is the fit number, 1, 2 or 3. For the practice control use the same teacher files as `relay.py match` and the same fresh student family as `relay.py student`. For example, take the first pair of Qwen teachers and OLMo students.

```bash
for arm in WF WL WDraw VisibleF VisibleL BareF BareL
do
    python3 students.py qwen3 practice 1 o37 "$arm"
done
```

For the single-issuance experiment, also supply `models/ms24` (mistralai/Mistral-Small-24B-Instruct-2501, revision `8f4e4ef338fcc155464a42e15580e27a3bc91dd9`) and `models/phi14` (microsoft/phi-4, revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`). We check input eligibility using all four tokenizers. The Mistral template uses the fixed date 2026-12-29 for the teacher inputs. Run the fixed proposal generators and `relay.py design` first. These teachers do not use the paired teacher files.

```bash
for history in forkF forkL
do
    python3 students.py qwen3 "$history" 1
    for order in Linked Independent
    do
        python3 students.py qwen3 "$history" 1 o37 "$order"
    done
done
python3 students.py ms24 stock 1
python3 students.py phi14 stock 1
```

Exchange `qwen3` and `o37` for the reverse direction. For a stock writer, append a reader (`o37` or `qwen3`), an order (`Linked` or `Independent`), and `--dry` to the corresponding command above to check the training stream. The program stops with “Insufficient accepted replies” on fewer than 128 examples. Only run eligible students, dropping `--dry` to train. The products of local reruns go to `students/`. They are separate from the historical grades. Reruns with newly generated proposals can change eligibility and the number of test conflicts. The paper's sample-size checks and analysis scripts are specific to the archived sets.
