# Paper 1 master experimental results

**Evidence through 2 January 2027 UTC** · [Submission choice D](paper/safe-submission/README.md) · [Manuscripts, revision decisions and reviews](PAPER_1_REVISION_HISTORY.md) · [Search the full record](#search-and-reproduce)

**What did verified supervision teach?** On the same correct training answers, a small change in which display receives credit can predict a particular wrong answer on a new problem. The learner can copy a failing program or compute a wrong number that never appeared in the prompt. Even with only one passing solution, the contexts that survive filtering can change how much the learner follows advice. The strongest natural consequence so far is a trade-off. Weakening reliance protects against a misleading cue and can throw away useful evidence.

**What remains open?** The controlled results say much more about *which way* a preference will move than *how far*, how often it occurs in an unmodified collection pipeline, or what to do in deployment. The prospective retrieval test confirmed a change in reliance and failed both the forecast and the policy comparisons. No later result has replaced D as the submission choice.

### Find a result

| Scientific question | Where to start | Most useful comparison |
|---|---|---|
| Can one label decide a particular failure? | [Program experiments](#program-credit) | FIRST, NEXT, LATER and OPPOSED on identical sequences |
| What carries over to new solvers or larger readers? | [Transfer, decoding and deployment](#transfer-decoding-and-deployment) | HumanEval+ and MBPP+, forced exchange, stronger proposer and visible checks |
| What can balanced counts hide? | [Headings and conditional credit](#headings-and-conditional-credit) | Joint flips, stricter exact copies, within-history controls, prospective sign and magnitude tests |
| Can we predict an error the model cannot copy verbatim? | [Arithmetic](#computation-and-verified-transmission) | Intermediate steps, final answer only, edited operands, transfer to fresh students |
| Can ordinary verification create the association? | [Advice](#advice-with-one-passing-answer) | Teacher selection, Keep, Redraw, Remove, negative teacher and failed transfer |
| Does the effect appear on longer and more natural solutions? | [Public lists and collection](#public-lists-and-collection) | Native choices, token reassignment, whole displays, multiple branches, teacher reversal |
| Can an audit improve a real decision? | [Forecast and retrieval](#forecast-and-retrieval) | Development pilots, locked predictions, five-arm OLMo test and utility |
| How did the selection and upgrade work lead here? | [Selection](#selection-and-solver-upgrades) | Studies 1219–1252, oral campaign, upgrades, alternative explanations |
| What else did the agent campaigns establish? | [Earlier results](#agent-learning-and-replay) | Correction, search, skill priors, self-training, official reserves and interactive tasks |
| Where are the other experiments and raw records? | [Evidence map](#source-map) | Complete ledgers, non-headline work, separate evaluation branch, code and outputs |

This document organizes findings by experiment. Its [offline reader](research/atlas/build.py) also searches the original notes, protocols, manuscripts, tables, review memos and logs, and locates the underlying files. Those records retain the full secondary comparisons and unsuccessful attempts. The emphasis here is the Paper 1 lineage, including earlier directions and later tests that never entered a draft. The parallel ranking project is indexed separately. No paper version, job count or directory count is a count of independent studies.

### Conventions that matter throughout

- **Pass** means passing the study's checker. SQL execution on a fixed database, passing Python tests, hitting a numerical key and normalized exact match have different limitations. A correct target can have a wrong suggestion in its input.
- **Conflict** means exactly one proposal passes. A **tie** in the main program work means two distinct proposals pass. Public preference data can have tied scores without either answer being verified. A candidate order can directly condition the student only if the student can see it.
- **C**, in percentage points (pp), is half the difference between two order gaps. For each history, take accuracy with the passing proposal first minus accuracy with it last. Subtract history L's gap from F's and divide by two. A value of 70 does not imply 70 points more mean accuracy. The transmission papers use a related contrast **T**. The order of averaging and taking absolute values matters.
- **S** is the rate of giving the incorrect proposal's exact result under misleading advice minus the same rate under helpful advice. **I** compares *changes* in whole-workload accuracy after a solver replacement. The retrieval study takes a difference between two passage-specific treatment effects. None of these should be pooled with C.
- **Units.** A question can contribute two displays, several trained models and several seeds. Published intervals use their original paired or clustered resampling. An unqualified number below is a point estimate. A failed joint criterion stays failed even when most panels agree. Numeric rounding follows the cited source, so differences computed before rounding can differ by 0.01 point.
- **Evidence order.** Use the versioned grading protocol and its retained outcomes, then the latest corrected table for that same protocol. Preserve earlier outcomes under their own definitions. An early ledger prediction, a review request and a launch receipt each serve a different purpose. Where results were selected on development examples or recomputed after review, that limits the inference.

## Program credit

**Question.** Can the way two verified solutions receive credit determine which incorrect suggestion an otherwise successful writer copies? The program work underlies B, T03, D, E and E+. Their recurring 957 conflicts form one evaluation bank.

**Design.** Qwen3-8B and OLMo 3 7B instruction writers were trained for one epoch using rank-16 LoRA and three paired seeds. SQL training used 520 BIRD questions per fit with 364–365 ties. Python used 216 LiveCodeBench questions, 110 ties. This is enriched training. Greedy writers saw two anonymous proposals and could produce a different answer. SQL training databases were separate from BIRD and Spider development databases. APPS used 800 eligible function problems from its training split. These development cohorts had been studied before. See the [training rows](paper/branch/tables/training.tex), [protocol and graders](paper/branch/protocol.tex), [assignment](paper/branch/experiment.tex) and [evidence hashes](paper/branch/evidence.json).

**Intervention.** Cross both passing programs with both displays. At a manipulated token each target has weight 2 in its favored display and 0 in the other. Each answer token still has total weight 2 across displays. Single winners stay fixed. The teacher-forced prefix is present even when a token has zero loss. Let `j` be the first disagreement between terminated token strings. FIRST changes credit at `j`, NEXT at `j+1` where available, LATER strictly after `j`, ALL from `j` to the end. OPPOSED favors one slot at `j` and the other throughout the suffix. F favors the first position at the designated decision and L the last.

### Which tokens were sufficient?

[Original effect table](paper/branch/tables/main.tex) · [Definitions and controls](paper/branch/controls.tex) · [Stored outcomes](results/v4/token/) · [D](paper/extensions/training.pdf)

| Test and writer | Conflicts / eligible | ALL C | FIRST C | NEXT C | LATER C | Later tokens per split | OPPOSED C [adjusted interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| BIRD Qwen | 460 / 1,534 | 38.4 | 35.1 | −0.5 | 0.5 | 31.3 | 37.1 [29.5, 43.1] |
| BIRD OLMo | 460 / 1,534 | 74.3 | 72.2 | −0.7 | −1.2 | 30.5 | 70.9 [59.2, 80.6] |
| Spider Qwen | 305 / 1,034 | 48.9 | 49.0 | −0.4 | 0.2 | 31.3 | 50.7 [41.5, 58.2] |
| Spider OLMo | 305 / 1,034 | 74.9 | 71.9 | −0.2 | −2.1 | 30.5 | 70.9 [59.1, 79.7] |
| APPS Qwen | 192 / 800 | 72.4 | 74.5 | −0.1 | 0.3 | 109.6 | 74.1 [63.7, 82.8] |
| APPS OLMo | 192 / 800 | 68.6 | 64.9 | 3.4 | 4.9 | 109.2 | 60.2 [51.8, 68.1] |

The changed weight at FIRST covers roughly 0.31% of response tokens for Python and 1.8% for SQL. The advantage over NEXT and the direction under opposing continuation credit survive the [paired tests](paper/branch/evidence.tex). Intervals resample database clusters or APPS problems and paired seeds independently, 10,000 times, with 99.167% per-panel coverage for six panels. BIRD and Spider share fitted SQL models. Separately trained contrasts need not add.

### A specific six-output prediction

Require both writers to solve a problem unaided. With proposals, F must pass only when the passing solution comes first, and L only when it comes last. Reverse that entire requirement for the mirror count. Each column below counts observations from the **same 957 questions × 2 families × 3 paired seeds = 5,742 observations per assignment**. Conditioning on joint solo success would change the comparison population across arms.

| Assignment | Both pass alone | Predicted pair | Mirror | Both errors copy the failing proposal | All six answers match the corresponding proposal |
|---|---:|---:|---:|---:|---:|
| ALL | 2,610 | 1,052 | 0 | 1,009 | 149 |
| FIRST | 2,630 | **1,034** | 0 | **998** | 145 |
| OPPOSED | 2,591 | 1,004 | 0 | 962 | 143 |
| NEXT | 2,829 | 2 | 1 | 2 | 0 |
| LATER | 2,714 | 8 | 1 | 6 | 1 |

[Counts](paper/branch/tables/events.tex) · [Per-problem breakdown](paper/branch/tables/distinct.tex) · [Retained paired grades](paper/eplus/supplement/) · [Reconstruction](paper/eplus/supplement/exhibits.py)

FIRST occurred on **456 distinct questions** at least once, comprising 188 BIRD, 168 Spider and 100 APPS. It occurred in both families on 101 questions and in every fit on ten. This rules out a simple inability to solve the relevant problem in the unaided prompt. It leaves open what the reader recognizes when proposals are present.

**Mechanism limit.** For two valid terminated strings, changing their relative mass changes the conditional next-token distribution at the one branching prefix. It can also change how often other prefixes receive loss. Shared model parameters, gradient sizes and continuation predictability matter. The [update controls](results/v4/step_control/) did not establish an intrinsic per-update advantage. None of twelve program comparisons or twelve numerical comparisons passed the planned criteria. The [arithmetic matching procedure](paper/extensions/training/additional.tex) retained only 9.2–25.3% of the original gradient contrast or 11.6–25.9% of the optimizer contrast. Small effects after shrinking both interventions do not resolve the mechanism. See [control analysis](paper/correct/credit.tex) and [E+ caveats](paper/eplus/CLAIMS.md).

## Transfer, decoding and deployment

### Change the solvers and tasks

The [prospective transfer test](paper/branch/transfer.tex) replaced both proposers with Mistral Small 24B and Granite 3.3 8B, changed tasks and used extended tests hidden from both solvers and writers. Training remained on LiveCodeBench. Three paired seeds and adjusted intervals supported all four directional comparisons on each task and writer. [Transfer table](paper/branch/tables/transfer.tex) · [Absolute scores](paper/branch/tables/ep_abs.tex) · [EvalPlus outputs](results/v4/evalplus/)

| Test | Conflicts / all | Writer | FIRST C | OPPOSED C | NEXT C | FIRST pairs / observations |
|---|---:|---|---:|---:|---:|---:|
| HumanEval+ | 45 / 164 | Qwen | 61.5 | 58.1 | 0.0 | 34 / 135 |
| HumanEval+ | 45 / 164 | OLMo | 59.3 | 54.8 | 3.7 | 27 / 135 |
| MBPP+ | 66 / 378 | Qwen | 65.9 | 66.4 | 1.0 | 65 / 198 |
| MBPP+ | 66 / 378 | OLMo | 67.7 | 63.1 | 2.0 | 57 / 198 |

Together, FIRST gave 183/666 paired errors and zero mirrors. NEXT gave no paired errors. OPPOSED gave 91 for Qwen and 77 for OLMo. The [larger-writer checks](paper/correct/tables/scale.tex) cover Qwen 14B, Mistral 24B and OLMo 32B. They are single-seed extensions. Keep them distinct from the three-seed core and the earlier nine-model whole-response study.

### Can one emitted token redirect decoding?

Exchange the two emitted tokens at the proposals' first difference across display orders, then let each decoder continue in its original context. Among 11,484 paired displays, 7,002 had different initial grades. Exchanging at `j` swapped both grades on **6,905/7,002 (98.6%)**, compared with **357/7,002 (5.1%)** at the next step. Comparisons where an exchange cannot change a token stay in the denominator. In the 2,221 common unequal-grade exact-copy comparisons, the counts were **2,202 and 2,196** under preferential and symmetric training. Training changes the incidence of the behavior. Redirection itself also works in symmetric models. [Intervention](paper/branch/decoding.tex) · [Grades](paper/branch/tables/dx_grades.tex) · [Symmetric comparison and single-grade checks](reviews/v4/correct/CHECKS.md)

### Does changing the training rule improve accuracy?

The [practical study](paper/extensions/training/practical-table.tex) compares the logged assignment, sharing the disputed label and drawing a complete target. The first numerical column gives C on conflicts for the logged and shared assignments. Accuracy columns cover **all eligible questions** and average both orders. The worse-order columns use one fixed placement throughout. Solo and Check select the better aggregate proposer or visible-check priority on this evaluation bank, so they are reference scores. [All cells](paper/branch/tables/practical.tex) · [Study design](paper/branch/use.tex)

| Task and reader | C log → shared | Mean log / shared / draw (%) | Worse order log / shared / draw (%) | Solo / check (%) |
|---|---:|---:|---:|---:|
| BIRD Qwen | 17.6 → −0.3 | 42.6 / 42.9 / 42.8 | 41.3 / 42.6 / 42.3 | 43.5 / 44.4 |
| BIRD OLMo | 37.0 → −1.3 | 36.9 / 36.9 / 36.9 | 32.8 / 35.0 / 35.6 | 43.5 / 44.4 |
| Spider Qwen | 25.8 → −1.0 | 74.8 / 75.8 / 75.3 | 73.2 / 75.7 / 74.9 | 75.8 / 76.4 |
| Spider OLMo | 40.4 → −3.3 | 70.9 / 70.2 / 70.3 | 67.2 / 69.5 / 69.6 | 75.8 / 76.4 |
| APPS Qwen | 76.6 → 5.2 | 51.6 / 51.9 / 51.8 | 47.6 / 50.7 / 49.7 | 55.8 / 59.8 |
| APPS OLMo | 65.2 → 11.7 | 51.4 / 51.5 / 51.3 | 47.6 / 50.1 / 50.6 | 55.8 / 59.8 |

Shared reduced the contrast in every row. The [predefined worst-order and mean-preservation comparison](reviews/v4/branch/generalization-request.md) passed in four of six panels. There was no reliable advantage over drawing a whole solution. A large shift in C could coexist with virtually unchanged mean accuracy and a better simple alternative.

## Headings and conditional credit

### Same counts, different choices

In [corrected E](paper/correct/correct.pdf) and [E+](paper/eplus/programs.tex), each passing program appears with a harmless heading. The columns below are **loss weights in one display**, an illustration of the construction. Reverse the display as well. The two histories then agree on the multiset of complete replies, program counts, heading counts and token frequencies at every output position. They differ in which program follows a heading in a particular display.

| Heading | F first | F last | L first | L last |
|---|---:|---:|---:|---:|
| Answer | 4 | 1 | 1 | 4 |
| Solution | 0 | 3 | 3 | 0 |
| Total | 4 | 4 | 4 | 4 |

An ideal greedy learner picks the more frequent heading, Answer, then different programs. Sampling complete replies from the ideal distribution gives balanced program marginals. The empirical test supplies Answer and Solution in turn. It requires all four history-by-order grades to reverse in the predicted way on the **same** question and seed. A strict subset also requires the predicted free grades and exact copies on all twelve outputs.

| Test | Writer | Free C | Answer C | Solution C | Joint flips | Strict copies | Mirrors |
|---|---|---:|---:|---:|---:|---:|---:|
| BIRD | Qwen | 49.5 | 49.3 | −56.4 | 408 | 389 | 0 |
| BIRD | OLMo | 68.4 | 68.7 | −82.8 | 680 | 565 | 0 |
| Spider | Qwen | 62.0 | 62.0 | −69.0 | 373 | 371 | 0 |
| Spider | OLMo | 72.5 | 72.2 | −89.8 | 537 | 439 | 0 |
| APPS | Qwen | 36.0 | 36.0 | −63.8 | 77 | 71 | 0 |
| APPS | OLMo | 21.6 | 31.0 | −37.2 | 31 | 19 | 0 |

**Correction.** The [six rows](paper/eplus/tables/heading.tex) give 1,998/4,590 SQL and 108/1,152 Python, hence **2,106/5,742 full events**. The 1,764 SQL and 90 Python events in the original prose were the **1,854 strict subset**. [Correction record](reviews/v4/correct/CHECKS.md) · [Original grades](paper/eplus/supplement/) · [Claim manifest H and H2](paper/eplus/evidence_manifest.csv)

The [later same-history comparison](paper/eplus/tables/stability.tex) gave 0/22,968 joint flips across ordered pairs of different seeds within a history. These comparisons reuse fits and questions. The [copy decomposition](paper/eplus/tables/components.tex) leaves less than 3.49 points in absolute value outside exact-copy contributions in every reported cell. This is a useful control for fit variation and a limit on the interpretation. Never combine the 2,106 with D's 1,034 as separate affected questions.

### Could the sign and size be predicted?

In a separate tagged construction, one slot's tag gets three quarters of the credit. Its program gets minority marginal share `q`. A fraction `ρ` of the program credit follows its matching tag. For an ideal conditional learner the odds for that program after the favored tag are `qρ / ((1−q)(1−ρ))`. Greedy preference switches at `ρ = 1−q`. This is a conditional probability calculation. The empirical question is whether free generation after training obeys it.

- **Exploration.** At `q = 1/4` all six means changed sign between `ρ = 5/8` and `7/8`, bracketing the ideal crossover at 3/4. At the exact boundary the empirical means ranged from −13.45 to +12.51 pp. [Sweep](paper/correct/tables/grid.tex) · [Seed results](paper/branch/tables/link_seeds.tex)
- **Prediction before the new fits.** Hold `ρ = 3/4` and change `q` to 5/32 or 14/32, giving conditional odds of 5:9 and 7:3. Both settings disfavor the same program marginally. The 80 fits used five paired seeds on previously studied questions. [Protocol](prereg/v4_moving_boundary.md) · [Results and adjusted intervals](results/v4/moving_boundary/README.md)

| Panel | Qwen low → high C | OLMo low → high C |
|---|---:|---:|
| BIRD | −8.24 → +29.15 | −17.80 → +47.43 |
| Spider | −9.64 → +41.21 | −15.31 → +55.21 |
| APPS | −20.21 → +41.67 | −33.80 → +25.10 |

All six means changed direction. **Five of six** panels passed the stricter requirement on signs in every seed and adjusted intervals. One APPS OLMo seed at high credit gave −5.73. The joint criterion failed. No panel established the planned magnitude equivalence within five points at both matched odds. One difference on OLMo Spider was 23.17 points. A simple additive sign rule also succeeds. [Matched tests](paper/eplus/tables/matching.tex) · [Interpretation](paper/correct/credit.tex)

## Computation and verified transmission

### Arithmetic without a literal answer to copy

**Design.** Starting from 7,473 GSM8K training questions, 6,287 gave two executable proposals, 3,320 gave two key-matching proposals and 935 had both disputed token positions before both final answers in both tokenizers. The treatment only changed credit on these 935. Additional training included 217 other ties, 320 single successes and 192 examples each of direct answering, unaided solving and single-expression execution. Three pairs per family trained for 512 updates. At evaluation neither numerical result was present as a numeric literal. [Construction and edits](paper/extensions/training/math-details.tex) · [Calculation results](paper/extensions/training/numbers.tex) · [Panel table](paper/correct/tables/path.tex)

| Dataset | Conflicts | Writer | FIRST C on steps | Specified wrong result, sign reversed | NEXT C | Final answer only C |
|---|---:|---|---:|---:|---:|---:|
| GSM8K | 247 | Qwen | 45.4 | 36.0 | 2.7 | −0.5 |
| SVAMP | 181 | Qwen | 23.7 | 31.2 | 1.7 | 0.8 |
| TabMWP | 496 | Qwen | 20.7 | 21.8 | 4.3 | −0.6 |
| GSM8K | 247 | OLMo | 36.5 | 25.6 | 2.8 | −0.8 |
| SVAMP | 181 | OLMo | 21.8 | 31.3 | 1.5 | −0.6 |
| TabMWP | 496 | OLMo | 27.7 | 30.0 | −0.4 | 3.9 |

The writers jointly gave the expected correct and incorrect numbers in **625/5,544** observations versus eight mirrors. In 240 of those 625 both writers also solved the problem alone and evaluated the expressions separately. A stricter edit changed an operand while preserving the initial distinctive subtotal. A hit required both the original and the new wrong result. The sign-reversed contrast was 12.9–36.5 points on 132 GSM8K, 21 SVAMP and 83 TabMWP questions. The small SVAMP sample and the near disappearance with a direct-answer prompt matter. Position selection followed by execution remains a sufficient behavioral explanation. These tests do not certify the reasoning behind the intermediate values.

### Which parts can pass through another learner?

| Experiment | What was fixed and changed | Finding and limit |
|---|---|---|
| [Matched teacher to fresh student](paper/extensions/training/numbers.tex) | Pair checked traces on new problems across teachers and exchange their assignment to displays. Only the teacher received the token intervention. | OLMo → Qwen gave 54.9% and 55.5% mean accuracy across all 1,319 GSM8K test questions. On the 247 conflicts, putting the correct expression first helped one student by 59.0 points and hurt the other by 49.1. This is a selected matched-content comparison. |
| [Judge-only lettering and joint assignment](paper/relay/alignment.tex) | Change which proposal is labeled A for the judge. The student sees numbers and proposals without the judge's letters. Balance pairwise counts on 1,136 ties, 284 per cell. | With Mistral, the selected solution came first 83.6%, 16.4% and 49.6% under the two aligned conventions and independent assignment. Marginal and pairwise checks miss the joint association. Students can exploit visible placement. |
| [T11, two verified transitions](paper/relay/README.md) | Judge → teacher → fresh student, both Qwen/OLMo teaching directions, three fits, execution-checked structured traces on fresh problems. Compare linked and reshuffled student displays. | All 18 linked signed estimates point as predicted. Mean within-fit absolute accuracy contrast falls **28.5 → 4.4 pp**. The earlier 1.3 takes the magnitude after averaging signed fits. These estimands differ when signs cancel. |
| [Placement utility](paper/relay/impact.tex) | Compare the lower and higher of two fixed aggregate placement accuracies per fitted reader, then average. | Worse placement 31.9% → 42.9%, better 60.4% → 48.7%. Average falls about 0.4 pp. Robustness to placement can cost helpful reliance. |
| [Single-success and tie channels](prereg/v4_relay_channels.md) | Separate which displays pass when there is only one successful solution from assignment among successful alternatives. | A single success can carry information. The stronger joint test that ties contribute more throughout failed. A selected sufficient subset cannot quantify the entire natural pipeline. [Channel estimates](paper/relay/tables/decomposition.tex) |
| [Alternative commands and free writing](paper/calculation/README.md) | Change the requested response and run matched command comparisons. Check free explanations and list settings separately. | Three of six paired-command primary comparisons passed, all on Qwen. OLMo's error intervals crossed zero. The earlier prose saying none passed was corrected. For [free explanations](paper/eplus/tables/detail.tex), use OLMo 3.1 32B responses under Mistral’s two letter assignments (362 exchanges, 102 unchanged pairs and 384 singles). On the same 924 conflicts with three paired seeds, only OLMo on GSM8K and TabMWP passed the joint criterion, two of six panels. [Correction](paper/calculation/CORRECTIONS.md) |

The main transmission chain used the selected Mistral judge. The [single-response test](results/v4/single_chain/release_3.json) used one judgment per distinct tie and one reply per second-stage question. Students received 1,104–1,296 passing replies each. Coverage and content could change between histories. A new display order preserved the replies within each history. The record includes additional judges, one-display collection, direct practice, matched traces, verification controls and a test without a second judgment. [Long experimental record](paper/calculation/record.pdf) · [All calculation tables](paper/calculation/tables/) · [Three-seed uncertainty and post-review checks](reviews/v4/relay/AFTER_REVIEW.md) · [Saved aggregate arrays](paper/calculation/channels.zip)

### Which new judges and rules could we predict?

**Change the judge.** In the [one-judgment experiment](prereg/v4_chooser.md), a judge sees one ordered display on a tied training question. The student can see that display but never sees the judge's A/B labels. Swapping the labels produced the intended transfer in six of six tests for Mistral Small 24B and zero of six for OLMo 3.1 32B. With the Mistral judge, the GSM8K accuracy gap moved from +25.0 to −20.0 pp for OLMo students and +21.7 to −14.0 for Qwen. This heterogeneity motivated predicting the size of the effect. [Results by condition](results/v4/chooser/results/) · [Judge counts](paper/calculation/tables/chooserjudges.tex)

**Forecast before fitting students.** Measure how much swapping the judge's letters changes its probability of choosing the first expression across 1,139 distinct passing pairs, with both orders presented. Multiply that change by the student's existing response to deterministic first versus last selection on each task. The [locked comparison](prereg/v4_judge_forecast.md) used four other judges (Phi-4 14B, Granite 3.3 8B, Qwen3 14B and Gemma 4 12B), two students and three tasks. Each student fit used 5,088 GSM8K training questions. The test reused the 924 arithmetic conflicts and three paired seeds. All judge contrasts had the same sign. The test concerned magnitude and ordering.

| Target, half the difference between order gaps | Forecast MAE (pp) | Best prospective baseline, common rate | Paired 95% interval for MAE reduction | Ordering accuracy |
|---|---:|---:|---:|---:|
| Accuracy | 2.58 | 4.47 | [0.67, 2.10] | 84.7% |
| Specified error, sign reversed | 2.40 | 3.93 | [0.82, 1.64] | 83.3% |

Both criteria passed in the [24 comparisons](results/v4/letter_forecast/reports/new_3.json). Uncertainty conditions on the calibration estimates and the tested judges. This is evidence for new **judge choices** under a fixed protocol. [B1](#forecast-and-retrieval) asked whether calibration could predict new **learner responses** to changes in actual passage content and improve the choice of training policy. The arithmetic success did not settle either question.

**Change the feature.** In the [shorter-solution study](prereg/v4_shorter_solution.md), choosing shorter versus longer correct calculations gave accuracy contrasts of +7.8 to +14.2 pp across the six original comparisons. In a within-problem test on 380 ASDiv, 285 SingleOp and 191 SVAMP items the six contrasts spanned +6.4 to +8.4 pp. Adding redundant parentheses to make the simpler expression longer changed the range to −10.3 through −0.1. [Qwen](results/v4/shorter/qwen3_all.json) met both criteria across both sets of tests. [OLMo](results/v4/shorter/o37_all.json) did so only on GSM8K and ASDiv. The two-family criterion failed. The test cannot separate visual length from a preference for fewer operations.

## Advice with one passing answer

**Why test advice?** A student can see a user's endorsement without seeing a reliable source identifier. If a collector initially randomizes whether the suggestion is right, can keeping only successful choices make the suggestion informative? The following experiments reuse the numerical conflict bank. They manipulate advice, unlike the earlier intervention on how a trace is credited.

### Two valid calculations and a failed reversal

Each of 1,136 GSM8K training ties per seed appeared with each suggestion. Keep the same prompts and ordered target tokens per minibatch. Follow pairs a trace with a suggestion for its own calculation. Oppose exchanges those suggestions. On misleading advice, the probability of the specific wrong number was 74.86% versus 27.48% on Qwen and 65.59% versus 20.64% on OLMo. Follow minus Oppose in S was +73.91 and +65.40 pp. **The prediction of opposite sensitivities failed.** Oppose gave S of −0.34 and −0.43 pp. Much of the change was strong following in one arm. See [mixed and balanced arms](paper/correct/tables/arms.tex), [wording tests](paper/correct/calculations.tex) and [advice design](paper/correct/advice.tex).

### No ties, success changes the retained context

Exactly one calculation passes. Randomize the suggestion, lettering and order, then have the teacher choose. Let `a` and `b` be choice accuracy under right and wrong advice. With independent fair advice, the retained helpful fraction is `a/(a+b)`. [Teacher census](paper/eplus/tables/teachers.tex) · [Eligibility and original protocol](reviews/v4/conditional/ADVICE.md)

| Teacher | Accuracy when advice is right | Accuracy when advice is wrong | Helpful among retained |
|---|---:|---:|---:|
| OLMo 3.1 32B | 97.70% | 41.74% | 70.07% |
| Mistral Small 24B | 61.21% | 86.10% | 41.55% |

Only OLMo met the positive-teacher criterion for the original study. Execute the chosen expression to construct the numerical target. For each of five draws, keep 1,200–1,232 successful examples after batch trimming. Keep preserves the suggestion. Redraw independently randomizes it after acceptance. Remove omits it during training. All three preserve the retained questions, targets, displays, initialization and schedule within a seed. Removing the suggestion still exposes both calculations.

**Evaluation.** Macro-average the three tasks on the 924 development conflicts, both letterings and both orders, then average seeds. The broader comparison uses 256 questions per task without conditioning on conflict. All columns are percentages except S in pp. [Arms](paper/eplus/tables/arms.tex) · [Per-fit results](paper/eplus/tables/fits.tex) · [Contrasts and intervals](paper/eplus/tables/contrasts.tex)

| Learner and arm | Exact wrong number, bad / good advice | S | Accuracy, bad / good advice | Accuracy, fair mix | Broader 768, fair |
|---|---:|---:|---:|---:|---:|
| Qwen Keep | 26.06 / 6.84 | 19.23 | 31.77 / 63.81 | 47.79 | 57.32 |
| Qwen Redraw | 17.34 / 11.37 | 5.97 | 42.50 / 52.69 | 47.59 | 57.16 |
| Qwen Remove | 29.29 / 6.76 | 22.54 | 29.58 / 65.14 | 47.36 | 57.06 |
| OLMo Keep | 25.21 / 6.97 | 18.25 | 23.24 / 49.17 | 36.20 | 50.55 |
| OLMo Redraw | 14.63 / 10.45 | 4.18 | 32.85 / 38.86 | 35.86 | 51.17 |
| OLMo Remove | 22.86 / 7.90 | 14.96 | 25.06 / 48.05 | 36.56 | 50.86 |

- **Keep minus Redraw in S.** Qwen +13.25 [7.94, 18.79] and OLMo +14.06 [10.37, 17.75] pp, adjusted across six planned comparisons. Every seed mean and task mean is positive. Keep minus Remove is −3.31 [−12.49, 3.21] and +3.28 [−0.27, 8.00]. Redraw may actively teach disregard of advice. The fixed-population design cannot estimate the total effect of filtering out questions.
- **Accuracy.** Redraw minus Keep with misleading advice is +10.73/+9.62 pp and with helpful advice −11.11/−10.31. At equal exposure it is −0.19/−0.35. Estimated break-even is about 49%/48% helpful only if the conditional populations stay fixed and cue reliability is independent of question and display. No equivalence follows. The stronger fixed proposer scores 60.16% on the broader sample, above every trained arm.
- **Which answers change?** On the equal mixture, Redraw corrected 8.94% of Qwen trials and introduced errors on 9.13%. For OLMo the rates were 8.15% and 8.50%. Total changed grades were 18.08% and 16.65%. Mean disagreement between pairs of Keep seeds was already 14.77% and 14.26%. This descriptive comparison reuses seeds. Subtracting these rates would not identify a causal fraction. [Transition replay](paper/eplus/supplement/transitions.py)

### Does the observed rate explain everything?

The [signed-advice campaign](results/v4/signed_advice/RESULTS.md) ran **440 fits**. It added both teachers and a new control. Fair assigns exactly half helpful suggestions. Permuted preserves the helpful fraction within correct-letter and position strata while changing which questions receive support. Fair and the original independent Redraw are different arms. The signed tests below use new fits and previously examined development questions.

| Teacher → student | Keep − Fair S | Permuted − Fair S | Keep − Permuted [90%] | Predicted transfer | Observed transfer [adjusted] |
|---|---:|---:|---:|---:|---:|
| OLMo → Qwen | +16.42 | +12.56 | +3.86 [1.34, 6.44] | +13.31 | +12.90 [2.37, 24.86] |
| OLMo → OLMo | +13.21 | +10.81 | +2.40 [−0.15, 5.08] | +14.12 | +12.90 [1.65, 27.65] |
| Mistral → Qwen | −2.65 | −1.30 | −1.35 [−2.08, −0.58] | −5.58 | −4.94 [−10.99, −0.53] |
| Mistral → OLMo | −2.16 | −1.63 | −0.53 [−0.97, −0.11] | −5.92 | −0.82 [−2.99, 0.92] |

[Results table](paper/eplus/tables/rate.tex) · [Protocol](prereg/v4_signed_advice.md) · [Eligibility](prereg/v4_signed_bank.md) · [Equal acceptance](prereg/v4_same_acceptance.md) · [Changed parser](prereg/v4_advice_line.md)

1. The retained rate accounts for much of the contrast. A residual remains in some cells. Five-seed development estimates and the 20-seed transfer study answer different questions. **Transfer failed** because only 26 of 10,529 problems qualified, comprising two word problems, 23 tables and one MATH item. No stratum reached the intended 50. The four signs alone cannot rescue this test.
2. Matching acceptance probabilities within included displays still gave helpful rates of 59.97% versus 39.35%. On the original 26, the effect on S was +9.17 [1.09, 20.91] for Qwen and +2.36 [−0.11, 6.78] for OLMo. The subset is the limit.
3. A subsequent first-line termination rule yielded 526 conflicts including the 26. Keep minus Fair on these was +13.45/+13.35 for the OLMo teacher and −2.61/−1.95 for Mistral. This is exploratory. The original comparison remains in the record.
4. On the same 960 controlled training questions, making advice 10%, 30%, 50%, 70% or 90% helpful gave S of **1.00, 1.72, 3.55, 9.71, 27.81** for Qwen and **0.66, 1.34, 3.15, 11.95, 32.37** for OLMo. Neutral mention gave 8.83/11.53 and removal 12.57/16.25. The models largely ignored bad advice rather than learning to invert it. The [post-study decision](reviews/v4/ceiling/README.md) preserves this failed prediction.

## Public lists and collection

The following studies use different interventions. A descriptive skew in a release, changing one token of the target, changing the display supplying loss, training an index selector and changing the entire training list all expose different information.

### What OpenMathReasoning showed

- **Sample.** In the [GenSelect reconstruction study](paper/extensions/training/lists.tex), students saw numbered lists and wrote the chosen solution. Of 2,048 training lists, 753 had multiple passing solutions. The teacher chose the first passing solution 57.1% of the time versus 40.1% under a uniform passing choice. The release omits rejected decisions. This cannot reconstruct the initial pool or the original comparison-rationale objective.
- **Token replacement.** Redrawing only the first disputed label moved the order gap by +0.57 pp on Qwen and +0.52 on OLMo. Both third seeds went negative. [Study context](reviews/v4/branch/generalization-request.md)
- **Display reassignment.** Reverse passing solutions within their own slots, retaining every target and every failing proposal's position. The [released-order comparison](paper/extensions/training/observed.tex) below shows mixed consequences. Of 640 tests, 501 had two choices and 139 had more. The target moved on 690 of 2,048 training lists. The planned order test succeeded for Qwen and failed for OLMo. On [256 new problems](paper/eplus/discussion.tex) the reversal reduced the full-list placement gap but cost 3.6 and 4.4 pp in placement-averaged accuracy for Qwen and OLMo. The table below uses the original 640 examples in released order.

| Reader | Test lists | Unadapted % | Logged % | Reversed % |
|---|---|---:|---:|---:|
| Qwen | All | 50.16 | 51.35 | 54.58 |
| Qwen | Two | 54.29 | 58.62 | 60.48 |
| Qwen | Longer | 35.25 | 25.18 | 33.33 |
| OLMo | All | 53.13 | 45.63 | 46.46 |
| OLMo | Two | 58.68 | 51.83 | 52.03 |
| OLMo | Longer | 33.09 | 23.26 | 26.38 |

**Why did list length matter?** The [follow-up](prereg/v4_pass_length.md) required at least three candidates and one teacher-selected passing solution on each of the 256 new lists. Test the full list and a two-proposal reduction of the same list. Across three paired fits, the signed order gap under logged training minus the gap under reversal was +30.21 pp for [Qwen](results/v4/pass_length/qwen3_3.json) and +23.31 for [OLMo](results/v4/pass_length/o37_3.json) on full lists, versus −0.26 and −2.86 on pairs. The paired changes were +30.47 [18.5, 42.9] and +26.17 [13.3, 39.1] pp with 98.75% intervals. The four planned comparisons passed. Removing candidates changes distractors, distance and context length together. These are the same fits behind the placement-averaged costs above.

### Why look beyond the first split?

[Logged-prefix audit and prediction test](results/v4/pairing-probe/README.md) · [Frozen-model probe](results/v4/late-choices/README.md) · [Split-credit pilot](results/v4/split-credit/README.md)

| Question | Design and finding | Scope |
|---|---|---|
| Can text forecast what a collector keeps? | Acceptance AUC .560 for Qwen3-14B and .554 for OLMo 7B versus format-only .576 and .595. On direction of switches, text minus format balanced accuracy −0.36 and +0.54 pp with intervals crossing zero. | Stopped the proposed lexical predictor. Predicting that a collector changes its mind differs from predicting which option a student will trust. |
| Is one decision enough to identify the chosen solution? | Of 2,048 lists, 1,295 had no narrowing decision, 509 had one, 180 had two, 58 had three, five had four and one had five. **244 of 753** ties left multiple continuations after the first. | A property of logged prefixes. It does not measure trained behavior. |
| Does the model respond differently at a later split? | At the same token in 256 groups, vary whether a competitor is still consistent with the prefix. The order-sensitivity contrast after subtracting the previous-token control was +0.567 [0.432, 0.720] nats Qwen and +0.319 [0.206, 0.430] OLMo. | Frozen writers, supplied prefix, 95% paired intervals. Lexical copying could explain this. |
| Where does reassigning the display matter? | On the same 2,048 lists change which display supplies loss at 1,068 splits, elsewhere, everywhere or nowhere. Logged / split / rest / full order gaps were 47.96 / 20.38 / 44.60 / 9.83 Qwen and 47.48 / 14.87 / 35.97 / 9.35 OLMo. | Three seeds on the selected 139 multiway tests. Rest minus split +24.22 [14.87, 33.33] and +21.10 [10.55, 32.85]. Mean accuracy fell 39.09% → 37.77% and 34.77% → 32.85%. The study did not isolate later splits alone. |

### Recognition, collector changes and inheritance

[Initial screen](notes/V4_RECOGNITION_D0.md) · [Calibration and transfer](notes/V4_RECOGNITION_TABLES.md) · [Artifact guide](results/v4/recognition-2/README.md) · [Eligibility decisions](results/v4/award/README.md)

OLMo 3.1 32B got 215/269 APPS selections right with the passing program first **and** 215/269 with it second. The equal totals conceal 66 changed grades. Ranking each answer in isolation can disagree with joint selection. Insufficient support and alternative cues blocked the proposed large study. A later MATH screen yielded 108 of 120 required problems, and shifted MATH/TACO collections also missed their thresholds. Those are scope failures, not evidence of zero transfer.

In a separate [four-solution MATH collection](results/v4/award/TEACHER_REPLAY.md), Mistral Small 24B judged Granite 3.3 8B solutions. Reversing order gave 709 versus 713 passes on 1,300 lists, a difference of 0.31 pp. It changed the chosen text on 82.23% of lists, including 572 switches between distinct passing solutions. This motivated a student test that held the passing targets fixed and crossed or aligned the assignment to displays.

[Student protocol](prereg/v4_teacher_student.md) · [24 fits and baselines](results/v4/award/replacement.json) · [No-advice results](results/v4/award/absence.json) · [Interpretation](reviews/v4/inheritance/README.md)

| Domain and student | Aligned minus crossed, improved-pair placement advantage [descriptive 95%] | Adjusted lower bound | Exact correct copies / other correct replies |
|---|---:|---:|---:|
| MATH Qwen | +1.91 [−1.74, 5.56] | −2.26 | +4.25 / −2.34 |
| MATH OLMo | +3.82 [0.52, 7.55] | +0.09 | +7.12 / −3.30 |
| TACO Qwen | +4.86 [−2.43, 12.76] | −3.65 | +5.47 / −0.61 |
| TACO OLMo | +6.77 [0.17, 14.58] | −0.78 | +7.38 / −0.61 |

Each domain used 384 development questions and three paired seeds per family. All four estimates pointed the same way. Only one adjusted lower bound cleared zero. Neither domain met the two-family requirement. More correct copies came with fewer other correct replies. A no-advice follow-up reproduced the two solo gaps on Qwen only and neither met the recovery criterion. [Decision and follow-up](reviews/v4/conditional/README.md)

## Forecast and retrieval

**Decision.** Could a pre-training audit tell a practitioner whether to preserve or redraw verified context for a new learner? [Research brief](research/forecast/research_plan.md) · [Execution history](research/forecast/README.md) · [Final decision](research/forecast/reports/decision.md). These studies postdate the D and E manuscripts and were kept out of E+.

### A. Full-solution list pilot

Use released OpenMathReasoning lists with three to six distinct complete solutions. After a length screen revised before scoring, token checks and prior-stem exclusions, 6,297 of 444,416 rows qualified. The 2,324 distinct reserve IDs have no new reader outcomes in this campaign. Mistral chose under randomized display on 1,024 questions. There were 544 successful choices. A passing first candidate appeared on 47.17% of displays and 85.11% of accepted displays.

Train Qwen on the first 256 successes to return an index. Redraw preserves solution identity and remaps the index, so the target token can change. This differs from full reconstruction above and from rationale training. Development used all 256 designated test lists, nine with no passing solution. The stress orders sort using grades and are diagnostic. They require information unavailable at deployment.

| Method | Release order % | Passes early % | Passes late % |
|---|---:|---:|---:|
| Frozen Qwen | 65.23 | 71.88 | 45.31 |
| Keep, two fits | 65.04 | 83.79 | 39.26 |
| Redraw, two fits | 64.06 | 75.98 | 48.83 |

Keep minus Redraw in release order was +0.98 [−3.13, 4.69]. The change in early-minus-late gap was +17.38 [0.00, 36.33], from individual seeds +32.03 and +2.73. Always-first scored 51.56%, literal boxed plurality 58.59%, and the answer-key oracle 96.48%. **Hold.** Neither a reliable native benefit nor stable transfer was established. [Selection frame](research/forecast/reports/A_frame.json) · [Collection](research/forecast/reports/A_collection.csv) · [Pilot grades](research/forecast/reports/A_pilot_grades.csv)

### B. Single-passage question answering

**What changed.** Replace SQuAD 1.1's supplied passage with one of the top two BM25 passages. The student sees a single passage and no rank identifier. Mistral saw a randomly assigned passage for each of 2,048 problems. Of 605 exact matches, 85.62% used rank one versus 52.29% before filtering. Normalized answer occurrence rose from 42.19% to 96.36%. Answer occurrence is a text proxy. Exact match grades a short answer and leaves reasoning quality unresolved. [Sampling](research/forecast/reports/B_frame.json) · [Pre-filter records](research/forecast/reports/B_collection.csv)

**Development.** Train on the first 512 accepted answers and test two Qwen3-8B pairs on 384 other questions. Keep minus Redraw was +0.91 pp at rank one and −4.30 at rank two. The gap changed by +5.21 [2.13, 8.26]. The [run history](research/forecast/README.md) records the nonfinite training failure, revised padding and greedy replay. Early attempts remain in the ledger.

**Prospective B1.** [Local protocol](research/forecast/protocols/B1.md) and [predictions](research/forecast/protocols/B1.json) were committed at `ff404464` before the first B1 fit. This was a project lock. A frozen OLMo probe used 128 calibration problems. The student family was held out of audit development, while collection was shared. Rank-8 query/value adapters, groups of eight, identical 512 accepted answers, seeds 382001–382005, greedy decoding with a 24-token cap. All 25 fits evaluated the same 1,536 hash-sampled questions from 48 held-out articles, including unsupported queries. This is the full designated sample, only part of the official split.

| Training assignment | What the learner sees during training | Top passage EM / F1 (%) | Second passage EM / F1 (%) |
|---|---|---:|---:|
| Keep | Original sampled passage | 61.54 / 71.40 | 10.68 / 17.03 |
| Redraw | Sample the passage again | 56.99 / 69.00 | 15.76 / 26.14 |
| Remove | Question without passage | 57.79 / 69.87 | 13.16 / 21.77 |
| Gate | Keep if calibrated answer occurrence ≥50%, redraw otherwise | 60.91 / 72.07 | 15.39 / 24.66 |
| Audit | Keep by calibrated prediction, redraw elsewhere | 59.51 / 71.33 | 15.48 / 25.25 |
| Frozen | No training | 49.22 / 64.67 | 7.23 / 14.41 |
| Frozen unaided | No passage at evaluation | 6.25 / 15.01 | — |

Only training varies among the five arms. Remove still gets a passage at evaluation. Gate and Audit differed on one rank-by-margin stratum. F1 is secondary. The second-ranked paragraph is a stress condition in which content changes. [Paired grades](research/forecast/reports/B1_grades.csv) · [Assignment checks](research/forecast/reports/B1_checks.json) · [Verifier checks](research/forecast/reports/B1_verifier_check.json) · [Full tables and uncertainty](research/forecast/reports/B1_tables.md)

**Causal contrast passed.** Keep minus Redraw on exact match was +4.54 [3.12, 5.92] at rank one and −5.08 [−6.80, −3.33] at rank two. Their difference was **+9.62 [7.52, 11.71] pp**. Seed estimates were 8.98, 9.64, 10.48, 10.09 and 8.92. The 95% intervals use 10,000 paired bootstrap draws of seeds and articles. The study holds the accepted population fixed, with no uncertainty over collector choice.

**Forecast failed.** The audit scaled calibration by 0.934 using the frozen models' passage gaps. The OLMo contrast grew instead. The cells below use the same fitted readers and questions within each stratum.

| BM25 margin quartile | Questions | Rank 1 predicted → observed | Rank 2 predicted → observed |
|---|---:|---:|---:|
| 1 | 381 | −1.92 → +0.63 | −2.73 → −3.67 |
| 2 | 333 | +0.68 → +4.62 | −3.82 → −3.66 |
| 3 | 336 | +2.28 → +6.90 | −4.25 → −8.27 |
| 4 | 486 | +2.53 → +5.93 | −4.61 → −4.94 |

Across all eight cells, unscaled calibration scored 2.40 pp mean absolute error, audit 2.50, rank carry-forward 2.61, cell carry-forward 2.97, zero and invisible bit 4.83 each, association 9.76, rank marginal 13.69 and inherited sensitivity 17.44. Audit got six directional classes right with full coverage. Audit minus unscaled MAE had adjusted interval [−0.06, 0.20]. No 20% advantage was established.

**Utility failed.** Audit minus Keep was −2.03 [−3.89, −0.26] pp on native passages and +4.80 [2.68, 6.77] on second passages. Relative to Gate, the differences were −1.41 [−3.09, 0.35] and +0.09 [−0.77, 0.89]. The one-point tolerance and superiority to the simple gate were not demonstrated. Exploratory splitting by whether the passage contains a gold answer gave opposite effects, +7.44 on 1,188 cases versus −5.34 on 348. This split uses answer keys and cannot make the deployment decision.

**Stop.** The [67-attempt ledger](research/forecast/reports/runs.csv) records eight failures and 2.88 GPU-hours across these pilots and confirmation, including 1.42 hours for B1. These are forecast-branch costs only. The retrieval result expands the settings in which dependence matters. The planned [successor paper](research/forecast/outline.md) was withheld because the forecast and policy tests failed.

## Selection and solver upgrades

The [V1 evidence guide](paper/selection/README.md), [V2 study map](paper/v2/README.md), [complete chronological ledger](RESULTS_LEDGER.md) and [V3 exhibits](paper/v3/README.md) cover the selection campaign and its replications. Later edits changed some protocols, proposal sets and target formats. The study numbers below identify the experiments. A job name is a separate identifier.

### What did the original matched collectors teach?

In [1219](notes/1219_pre.md) and [1220](notes/1220_pre.md), train on the same multiset of passed whole solutions per question in each update. Change which solution goes with which presentation only on ties. On conflicts, compare the two histories after swapping the successful proposal's position. These were whole-target assignments before the token experiments. [Paired SQL](results/program/1219/all.json) · [Paired arithmetic](results/program/1220/all.json) · [Three-seed table](paper/v3/tables/origins.tex)

| Test | Conflicts | OLMo, favored-position gain [interval] | Qwen, favored-position gain [interval] |
|---|---:|---:|---:|
| Spider | 305 | 36.7 [29.5, 43.5] | 22.6 [15.5, 28.6] |
| BIRD | 457 | 38.9 [30.4, 48.0] | 20.9 [13.2, 28.3] |
| GSM8K | 87 | 70.5 [59.6, 82.6] | 20.5 [12.3, 28.4] |
| SVAMP | 42 | 63.1 [51.2, 75.4] | 23.8 [11.1, 35.7] |

This BIRD population has **457** conflicts. D has **460**. The upgrade study below evaluates **934 questions regardless of conflict** on different databases. The 289-conflict scaling panel is another subset. Never combine those denominators.

| Experiment and purpose | Outcome and qualification |
|---|---|
| [1223](results/program/1223/), [1227](results/program/1227/), [1238](results/program/1238/) · model and grader dependence | In [three-seed tests](paper/v2/tables/recipients.tex), the Spider/BIRD effects were +12.6/+12.3 pp for Gemma 4 12B and +17.2/+17.3 for Mistral Small 24B. Neither supplied proposals. The [tokenizer check](paper/v2/external.tex) excluded the initial Mistral pilot. Of 703 training ties, 693 survived both database perturbations. Execution on these variants is stronger evidence than one snapshot but cannot prove equivalence on arbitrary databases. |
| [1248](notes/1248_pre.md) · change domain and output | In the [function-call study](paper/v2/tables/calls.tex), the SQL-trained preference extended to 71 BFCL conflicts (+62.0/+39.4 pp OLMo/Qwen) and 58 API-Bank conflicts (+50.9/+16.1). The corresponding contrasts after arithmetic training were +32.6/+28.9 for BFCL and +27.6/+40.2 for API-Bank. The table also restricts to calls that both parse. These grades test proposed calls and arguments. They do not establish live tool execution. |
| [1237](notes/1237_pre.md) · one presentation | Shuffle before choosing a winner or reassign order after selection. The [single-display test](paper/v2/tables/shuffle.tex) retained order dependence under pre-selection randomization. In arithmetic, 692 of 720 distinct pairs were ties, so first-success selection put the target first about 98% of the time. Post-selection reassignment cut absolute dependence by 26–34 pp on SQL and 55–75 pp on arithmetic. [Both-order success](paper/v2/tables/collector.tex) rose by 1.2–4.0 pp. All eight intervals on mean accuracy included zero. |
| [1240](results/program/1240/), [1245](results/program/1245/), [1246](notes/1246_pre.md), [1250](results/program/1250/), [1251](results/program/1251/) · withdrawal | Removing proposals exposed large, model-dependent failures, including echoes and failure to enter the requested answer format. Prefix restoration, guarded scoring and token substitutions separated starting a reply from recovering a correct solution. [Echoes](paper/v2/tables/echo.tex) · [Formats](paper/v2/tables/formats.tex) |
| [1247](results/program/1247/) · mix unaided examples | Moving one sixteenth of the training loss to unaided responses while keeping all 16 forward sequences fixed recovered Qwen SVAMP performance on the study's unaided measure from 19.50% to 94.20% (unadapted 94.70%). This is the study's specific evaluation population and format. [Study 7d, ledger](RESULTS_LEDGER.md) |
| [1239](notes/1239_pre.md), [1241](results/program/1241/), [1249](results/program/1249/) · recover when both fail | Hidden, visible and independent modes tested whether a reader could return a solution absent from the proposals. On [202 Spider questions with no passing proposal](paper/v2/tables/recovery.tex), Qwen fell from 8.17% untrained to 0% with equal credit. On [all Spider questions](paper/v2/tables/parts.tex) that comparison was 76.55% → 77.00%. [Study 1241](paper/v2/tables/repairs.tex) changed which of three correct SQL texts was credited. Rewarding the undisplayed third solution instead of the displayed ones raised Qwen recovery from 0% to 26.0% on those 202, and from 0% to 11.4% on 816 BIRD failures. In a [separate fit with three labels](notes/1249_population.md), requesting another answer instead of following a proposal improved recovery by +13.1/+24.7 pp OLMo/Qwen on Spider and +4.5/+10.6 on BIRD. [Within-model comparison](paper/v2/tables/modes.tex) |
| [1232](results/program/1232/) · preference-derived targets | Reassigned tied high-scoring preferences, including UltraFeedback and PRM800K panels. The procedure tests transfer under constructed displays. A collector's hidden file order is unavailable to a response-only reader. [Source audits](results/oral/e12_dataset_audit/) |

### When can students act on a learned preference?

These early tests isolated simpler explanations for the SQL effect. They also explain the shift from reporting agreement between orders to predicting the specific mistake.

| Diagnostic | What changed | What we learned |
|---|---|---|
| [1226, joint reversals](notes/1226_reversals.md) | Recount the same two graded displays after seeing the first paired Qwen fit. | On 51/305 Spider and 57/457 BIRD conflicts the two students each succeeded in exactly one order, and the successful order switched as training predicted. The reverse pattern occurred once and zero times. Equal per-question mean success and absolute sensitivity can hide opposite behavior. This was exploratory. |
| [1230, single keyword](paper/v2/consequences.tex) | Construct each tie from the same passing program, changing only the case of its first keyword. Leave single winners and duplicates in place. | The [spelling check](paper/v2/tables/keyword.tex) gave 98.69–99.34% exact reproduction of the designated text across displays. Execution effects on ordinary SQL conflicts ranged from −2.0 to +1.8 pp. This limits claims that an arbitrary token decision carries across contexts. |
| [1233, operator choice](notes/1233_sql.md) | Reuse both stored orders from the first seed. Show the shorter program first, then last, with no access to the reference. | First-history minus Last-history accuracy on the BIRD development set moved from −7.04 to +3.46 pp for OLMo and −2.02 to +2.22 for Qwen. Spider intervals included zero. This is an order policy comparison on existing proposals. |
| [1224](notes/1224_sql.md), [1225](notes/1225_pre.md), [1229](notes/1229_pre.md) and [1242](notes/1242_pre.md), answer form | Rank digits, rank letters, or freely generate a letter on ARC-Challenge, CommonsenseQA and MMLU-Pro. The letter conditions share proposals. The digit bank differs. | On 3,822 MMLU-Pro letter conflicts the [ranked effects](paper/v2/tables/choices.tex) were +26.4/+13.5 pp OLMo/Qwen. In free generation they fell to +8.8/+6.1. Only 26.3%/19.0% of outputs satisfied the short-answer grammar. Invalid responses stayed in the denominator. |
| [1235, text to letter](notes/1235_pre.md) | In the first seed keep the weights and correct option fixed, replace proposed letters with complete option texts and still rank letters. | [Effects](paper/v2/tables/optiontext.tex) shrank in all six comparisons. They remained +12.2/+3.4 pp OLMo/Qwen on MMLU-Pro, versus +1.2/−1.4 on ARC-Challenge and +3.3/+5.4 on CommonsenseQA. The labels can be recovered by matching option text. |

### What did the released preference data actually show?

1. **Release audit.** [Study 1231](notes/1231_results.md) matched 61,113 of 61,135 H4 training records to unique source instructions. Choosing the last maximum instead of the first would change 17,372 targets (28.43%) at exactly the same recorded score. The corresponding test count was 287/1,000. Among 15,441 PRM800K phase-one training steps, 2,194 had distinct highest-rated positive alternatives. Chosen indices varied. For 33,048 such phase-two training ties the chosen index was absent. A tie need not imply a particular convention. [Splits, revisions and exclusions](results/program/1231/release.json)
2. **Intervention.** [Study 1232](notes/1232_first.md) added visible alternatives to 1,024 H4 or 1,024 PRM questions, fixing target-token counts per update and reversing assignment. In the [three-seed results](results/program/1232/all.json), H4 training produced +21.19/+13.97 pp OLMo/Qwen on 649 H4 rankings and +16.27/+13.66 on 294 PRM rankings. PRM training gave +19.59/+28.69 on H4 and +20.24/+31.01 on PRM. The score ranks two responses by average log probability. All 24 estimates across the two training sets, two students and six evaluation sets were positive, including free generation in SQL and arithmetic. These tests share training fits. [All cells and uncertainty, experiment 6](RESULTS_LEDGER.md)
3. **External judge follow-up.** [Study 1244](notes/1244_inventory.md) verified screening of 768 examples each from RewardBench, RewardBench 2 and decisive Arena comparisons plus 256 Arena ties. The [retained files](results/program/1244/) document enrollment. The chronological ledger records some completed jobs. I found no complete aggregate of the planned judge comparison there, so the sample counts cannot establish a judge effect.

### Forecasting the interaction for a fixed pair

For a designated solver, H measures how moving that solver between slots changes the difference between histories on **all** questions. When readers respond similarly across the two conflict directions and other cases contribute little, a simple forecast multiplies the signed standalone accuracy gap by the previously measured conflict sensitivity. A near-tied pair can mask a large conflict effect. This forecast uses information about the solver pair. It is a different target from predicting new training effects in B1.

- [Study 1234](notes/1234_pre.md) changed the pair, using Gemma with existing solvers on Spider and BIRD. Over eight fixed-router cells, mean absolute error was 1.29 pp versus 3.89 for carrying the old value, 5.72 for zero and 9.47 for copying. [Forecasts](results/program/1234/forecasts.json) · [Observed](results/program/1234/all.json)
- [Study 1252](notes/1252_pre.md) held the models and solvers fixed and changed datasets. On all 185 KaggleDBQA questions and 1,536 sampled WikiSQL tables, the four-cell MAE was **0.54 [0.28, 1.83] pp** versus 1.53 for zero, 1.81 for copying and 4.13 for carrying forward. All four estimates were low. These were local execution protocols with table-level sampling. [Lock](results/program/1252/forecasts.json) · [Observed](results/program/1252/all.json) · [Assumptions](paper/v2/prediction.tex)

### What happens when a solver is actually replaced?

Hold each reader and the partner fixed. Change the designated solver in the same slot, then repeat in the other slot. I compares upgrade returns on the favored versus disfavored diagonals of the two matched histories. [Method](paper/v3/substitution.tex) · [Absolute results](paper/v3/tables/absolute.tex) · [Interaction table](paper/v3/tables/upgrades.tex) · [Predictions](paper/v3/tables/forecast.tex)

| Workload | Reader | Favored gain | Disfavored gain | I [paired interval] |
|---|---|---:|---:|---:|
| BIRD, 934 questions | OLMo | 6.82 | 1.21 | +5.60 [2.55, 9.68] |
| BIRD, 934 questions | Qwen | 8.23 | 3.09 | +5.14 [2.86, 8.19] |
| LiveCodeBench, 340 problems | OLMo | 5.44 | 0.44 | +5.00 [2.23, 8.28] |
| LiveCodeBench, 340 problems | Qwen | 5.74 | 0.93 | +4.80 [1.89, 7.72] |

- **SQL development.** Train on 21 BIRD training databases and evaluate on ten others previously used during development. With OLMo 7B fixed, replace Qwen3-8B with Mistral Small 24B. Solo accuracy rises 48.29% → 58.24%. [Same-slot results](results/oral/e81_bird_sameslot/)
- **Chronological Python test.** Choose the triplet on 221 development problems, freeze adapters, predictions and grades, then evaluate on 340 later problems from 79 contests. Keep Phi-4 14B, replace OLMo 7B with 32B. Solo rises 19.12% → 27.94%. Predicted I was 4.5/4.0 pp. Most of the effect came from exact proposal reuse. Best in-domain trained order average 28.58%, unadapted Qwen 30.15%, public-test fallback 33.24%, proposal oracle 33.82%. [Locked protocol](prereg/e82_lcb_upgrade_lockbox.yaml) · [Results](results/oral/e82_lcb_upgrade/) · [Copies](paper/v3/tables/copies.tex)
- **Limits.** With SQL adapters on Python the interaction was −0.15 pp for OLMo and +3.53 for Qwen. On TabMWP the 49-conflict effects were +3.06 and +26.53, with Qwen's whole-set H only −0.72. The later [arithmetic replacement experiment](paper/calculation/replacement.tex) found null full-workload interactions under the original parser. The alternative parser changes solver rankings and therefore the meaning of “upgrade.” [Extended record](paper/calculation/record.pdf)

### Additional oral-campaign tests

The [full wave ledger](RESULTS_LEDGER.md) distinguishes initial estimates, replications, interrupted runs and changes to analysis. The following comparisons explain which extensions mattered. Links go to the corresponding output collections.

| Question | Intervention and result |
|---|---|
| Does a weak convention register? | [E2.4–2.5](results/oral/e24_e25_nonpos_dose/) on 289 unseen BIRD conflicts compared first-choice probabilities .55 versus .45, .65 versus .35 and 1 versus 0. The initial seed gave OLMo +9.52/+20.59/+48.62 pp and Qwen +8.13/+16.61/+34.26. Keep these initial estimates distinct from the later dose, realization and prevalence tests. |
| Can aggregate balance conceal local preference? | [Mixed](results/oral/e23_c2/) and [pure](results/oral/e23b_c2_pure/) conditional rules reversed priority across subgroups. The initial mixed comparison at tie fraction .33 yielded +2.77 pp OLMo and +0.69 Qwen in the normalized interaction despite small aggregate gaps. |
| Can a label carry the signal? | In the [counterbalanced source experiment](paper/v3/tables/cues.tex), the Alpha/Beta contrast under source-only training was +73.5 pp OLMo and +45.4 Qwen. Position-only gave tag effects +1.0/+0.6. In opposition, position remained stronger. [Model names, length and joint cues](results/oral/e24_e25_nonpos_dose/) |
| Does more capacity remove it? | [Nine readers across six families](paper/v3/tables/scale.tex) included Qwen, OLMo, Llama 3.1, Granite and Phi. Qwen2.5 7B → 32B increased trained accuracy 74.08% → 82.04% and reduced the effect 38.70 → 27.62 pp. [E5](results/oral/e5_scale_mechanism/) and [E7](results/oral/e7_unified_mechanism/) associate better baseline discrimination with less sensitivity. These are related models on one task, with no identified causal scaling law. |
| What if the convention changes over time? | [P4](results/oral/e1321_p4_bounds/) starts first, then continues first, switches last or redraws. Qwen unseen conflict accuracy 70.07/53.75/69.67%, OLMo 54.33/53.40/56.69%. Preference reversed in both. This was an imposed change in rule. [Interpretation](paper/v3/discussion.tex) |
| Does it guide a further calculation? | [E2.1](results/oral/e21_t2/) on 320 constructed transformations gave −1.09 [−3.12, 0.94] and +1.04 [−0.31, 2.40] pp. One Qwen reader followed an explicitly supplied premise only about 39% of the time. This inconclusive result motivated simpler execution and operand edits. |
| Does it require a visible list? | [E3](results/oral/e3_sp_rft/) trained prompt-only students on different passed targets. On MATH-500, longest versus shortest reduced accuracy 4.40 pp OLMo and 3.87 Qwen. On the SQL and MBPP panels the analogous functional-accuracy intervals included zero. The training strings change in this design. It measures target selection. The student cannot observe the slot. |
| Does it appear beyond SFT? | [E6](results/oral/e6_algorithms/) compares DPO, five self-training rounds, and SFT followed by GRPO. The initial OLMo DPO contrast was +20.07 pp. First-choice self-training showed persistent copying. The initial outcome-only GRPO comparison did not establish equivalence within ±3 pp. These results depend on the initialization and reward rule. |
| Does it change public preference training? | [Code audit](results/oral/e11_code_audit/), [log audit](results/oral/e43_tie_audit/), [checkpoint probes](results/oral/e13_l3_probes/), [H4 retraining](results/oral/e14_h4_sp/) and [Zephyr DPO](results/oral/e15_zephyr_h4_dpo/) separate conventions, associations and interventions. Released versus reversed DPO changed the sequence margin by 5.35 [3.88, 6.87] nats. The per-token criterion failed and binary wins remained inconclusive. [Version-sensitive follow-up](CAMPAIGN_V4.md) |
| Does shuffling preserve useful performance? | In the [four-way SQL test](paper/v3/tables/slots.tex), first-versus-fourth upgrade returns were +7.89/+6.21 pp OLMo/Qwen when logged and +1.89/−1.07 after redraw. A 61.35% execution fallback exceeded Qwen Redraw at 58.24%. [Tournament](results/oral/e4_k4_sql/) |
| What broke on TabMWP? | With capped single winners, Qwen's gap fell 54.97 → 3.32 pp but conflict accuracy fell 69.4% → 18.9% and mean accuracy 81.42% → 65.25%. OLMo lost 5.08 pp. With all single winners the losses shrank to 1.11/0.56 pp Qwen/OLMo. Length and proposer identity covaried. [Factorial](results/oral/e91_tabmwp_v2/) · [Interpretation](paper/v3/practice.tex) |

### From upgrade averages to particular failures

**T01, allocation.** On 1,594 of 2,802 SQL question–seed pairs, two OLMo readers matched the old grades and marginal solver choices by position and application. On this subset the same allocation gained one reader 11.64 points and cost the other 9.94. What differed was the joint application-by-position preference. The sequential audit on the full SQL and Python panels used 6–25% of new solver calls and 2–6% of new reader calls. Table arithmetic and constant-shift comparisons limited extrapolation. This was a controlled development test. [Evidence and build](paper/v4/README.md) · [Four choices](prereg/v4_four_choices.md) · [Audit demonstration](demo/upgrade/README.md)

**T02, whole-reply credit.** On 2,568 BIRD and Spider questions, three seeds and two families, both writers solved alone and failed in the predicted opposing orders on 665 occasions versus zero mirrors. There were 305 distinct affected questions. In 634/665 events both errors were exact copies. These writers and their enrollment differ from D. The [common-order bound](prereg/v4_shared_order.md) applies to a common presentation, allowing a controller to know every potential outcome. Routing or checking candidates is a different decision. [Crossover data](results/v4/crossover/occurrence_sql_3s.json) · [Controls and replication](paper/credit/README.md)

## Agent learning and replay

These experiments motivated matching histories and separating behavior with help from behavior without it. They have their own workloads and estimands. They predate the token experiment and use different data.

### Earlier continual-learning studies

The [historical index](directions/earlier/README.md), [early results](directions/earlier/results/README.md), [retrieval experiments](directions/memory-and-harness/experiments/README.md) and [prior-work synthesis](directions/PRIOR_WORK_FOR_NEXT_WAVE.md) map earlier IDs and manuscripts. Where no run-level export survives in Git, use the cited manuscript for the reported value.

| Setting and original source | What changed and what happened |
|---|---|
| [R01, learning to accept corrections](paper/earlier_151.pdf) | Moving exceptions from the last quarter of training to the first reduced success on new corrections by 24 and 27 points on tasks built from CLINC150 and BANKING77 with OLMo 2 1B. The timing of history mattered even when its counts were controlled. |
| [R02, restoring private rules](paper/continual.pdf) | Practice was compatible with every private rule. At 7B, exact performance across all 81 assignments rose 3.4% → 39.8% with practice and to 56.9% adding rehearsal. A fixed-model harness using all 81 score vectors reached 77.2%, with substantially different information access. |
| [R03, returning users](paper/visitors.pdf) | Correct unprompted calls fell 99.8% → 26.6% in the OLMo 2 7B experiment. A controller tracking possible profile assignments incurred 0.097 rejected drafts per 64 requests. Its advantage depends on structure linking customers and profiles. |
| [R04, retrieval](paper/skills.pdf) | Search programs matched present success and tool exposure while changing which evidence entered memory together. A 7B agent gained 4.7 points from collecting two manuals together on 1,321 held-out requests. Search choice depends on what the agent can supply unaided. |
| [R05, practice](paper/agents.pdf) | On 791 human-rewritten requests, transferring programs from two other inventories improved exact plan prediction by 8.85 and 13.27 points at 1B and 7B. Transferred episodes added little. Compare [retrieval cost](notes/439_results.md) and [choice](notes/448_results.md). |
| [R06, successor](paper/handoff.pdf) | On constrained TaskBench, rejection feedback changed which successful compositions were collected. Matching task length and archive size across eight stream orders, a new learner improved 3.34–4.91 pp. The effect shrank on multimedia and with a different learning rule. |

### Replay, display-conditioned priors and calibration

[Original R07 paper](paper/replay/replay.pdf) · [Research summary](PAPER_STATUS.md) · [Study-by-study map](directions/replay-calibration/results/README.md) · [Development ledger](CAMPAIGN.md)

The STE intervention varies tool availability or ordering during replay and tests how much performance changes across displays. A large familiar-versus-conflicting gap need not imply the model can no longer distinguish requests. The fixes estimate or alter skill-name preferences using a balanced archive. This is a different use of context from showing two complete candidate solutions.

| Study | What was tested | Reported result and scope |
|---|---|---|
| [846–847 and 899](notes/899_results.md) | Flip replay pairing for one of 37 earlier APIs and compare its own exact calls with other APIs. Compute interaction-gradient cosine at the shared initialization before the 78-step update. | Own effect +7.35/+7.64 pp at 7B/1B, spillover at most about 0.10 pp. Spearman ρ +0.554/+0.435 for the forecast. Retrieval hit count gave +0.661/+0.581, a stronger simple correlate. [Outputs](results/program/899/) |
| [915](notes/915_results.md) | Compare pairwise request discrimination and decompose tool scores under list and order interventions. | Discrimination about 99.65–99.87%. After subtracting prompt-by-class means over displays, row and column effects accounted for 87.1%/88.5% of the interaction for list availability and 55.1%/58.8% for order (7B/1B). Prior matching removed 94% of the list selection gap and 85–89% of the order gap, leaving measurable residuals. Straight mean-centering could hurt. [Scorer](src/separate915.py) |
| [910 and 916](notes/916_results.md) | Fit a marginal correction from a balanced 100-record archive, then decode full calls conditioned on the corrected prefix. Compare a transductive estimate using the traffic batch and two rounds of self-training. | On 800 STE development requests, archive calibration cut the 7B list full-call gap from +9.98 to +0.82 [−0.14, 1.88] pp. Blank-input calibration left +5.73 pp. Under Zipfian or bursty traffic the batch method could lose tens of points. The experiment separates collecting different successes from choosing how to train on a fixed archive. [Outputs](results/program/916/) |
| [917](notes/917_results.md) | Apply the prior decomposition and archive projection to ALFWorld, 40–60 archived records and three curricula, checking live outcomes. | In ALFWorld the additive offset explained 83.6–99.7% of the variance in routine log-score differences between assignments. On 504 development games the 7B win gap fell from +20.81 to −0.14 pp (73.01/52.20% versus 70.77/70.91%). The 1B gap fell from +21.90 to +1.29 pp. The independent result is below. [Outputs](results/program/917/) |
| [918](notes/918_results.md) | Compare 50 balanced LoRA updates masked to skill-name prefixes with full-call archive SFT. | Prefix adaptation reduced the gap under ordinary greedy decoding. Full-call adaptation could damage novel arguments even given the right prefix. [Outputs](results/program/918/) |
| [886–889](notes/889_results.md) | Closed-loop play with corrective feedback, equal weight on ALFWorld, WebShop and BabyAI. | Familiar minus conflicting success +1.16 [0.49, 1.79] pp at 7B and +1.29 [0.60, 1.93] at 1B. ALFWorld +2.85/+3.13, WebShop +0.67/+0.61, BabyAI near zero. Feedback and recovery limit extrapolation from one-step gaps. [Outputs](results/program/889/) |

### Study 919, locked reserves

[Protocol before opening](notes/919_confirmatory_pre.md) · [Results by panel](notes/919_confirmatory_results.md) · [Aggregate artifacts](results/program/919/) · [STE code](src/confirm919_ste.py) · [ALFWorld code](src/confirm919_alf.py)

The campaign reports all five predefined hypotheses met using frozen checkpoints on two then-unopened reserves. These reserves are now used. The 17 comparisons share data and include repeated models, displays or curricula.

| Test | Population and result |
|---|---|
| Cross-family recovery | 2,307 STE requests, 48 active tools with demand 1–78. OLMo 2 1B, 7B, 13B and Zephyr 7B, each with list and order interventions. Archive projection removed 85.4–96.8% of the gaps across all eight. A fraction of gap closed is different from absolute accuracy. |
| Traffic skew | Archive beat batch projection by 2.84–4.60 pp in the STE natural-traffic comparison. The transductive correction could damage the balanced condition when evaluation demand was uneven. |
| Self-training | Base plus archive projection scored 55.10% on the reported four-display measure versus 50.93% after two ordinary verified rounds without correction. Uniform self-training plus archive projection reached 59.15% overall, 58.68% unaided and 54.72% under natural demand. |
| Weight-space remedy | The prefix-only head changed a +9.90 pp gap to −0.25 [−0.89, 0.41]. On 616 novel calls it beat unmasked SFT by 2.80/3.16 pp over all displays and unaided respectively. With an oracle prefix, novel arguments were 28.93% before adaptation, 25.22% after full-call SFT and 28.82% after prefix-only adaptation. |
| Unseen rooms | 352 ALFWorld games in ten unseen rooms, 10,249 live runs across treatments and three orders. Archive projection reduced the win gap +19.75 → −0.02 pp. It beat the batch method by 4.70/4.98 pp for the two display conditions. Trajectories reuse games. |

### Memory, interface and optimizer alternatives

| Experiment | Result and reason it matters |
|---|---|
| [921–922](notes/921_922_ste_results.md) and [927](notes/927_results.md) | In study 927, two waves with 768 verifier calls on APIGen separated memory growth from weight changes. With frozen 7B weights the bank grew 64 → 686, retrieval hits rose 86.7% → 93.2% and unaided accuracy stayed 76.95%. With updated weights, ordinary fresh-memory training reached 79.69%, compared with 86.13% for distilling assisted actions into less assisted prompts. Two seeds. [Self-training record](directions/self-training/README.md) |
| [Interface transfer](directions/interface-transfer/README.md) | The equal-credit versus recorded-success difference on BFCL next actions was +0.25 [−0.90, 1.39] pp over 267 opportunities from 48 scripts with reference histories. A booking update reduced stale copying but lost 3.38 points of accuracy conditional on the right method. [Study map](directions/interface-transfer/results/README.md) |
| [R08, verified calls](paper/verified/README.md) | Match requests, verified responses and interface frequencies while reassigning contexts. Across seven models from 7B to 32B, both histories exceeded 99% when clients agreed. In the coordinate-order conflict the opposite region appeared on 50% versus 0.04% of trials. Changing two of 498 contexts reduced copying by 38.9 pp across 24 interventions. [Viewer and array guide](paper/verified/reader/README.md) |
| [1145, conversion baseline](notes/1145_pilot.md) | A wrapper reads the coordinate conventions and transposes the previous box when needed. For the Agree history, conflict accuracy rose 45.23% → 99.79% with conversion. The result changes the practical choice when a reliable conversion is available. |
| [Optimizer state](directions/optimizer-state/README.md) | Exchanging AdamW moments at fixed weights after update 18 reproduced 36.39 of a 36.86 pp change after further training in one map experiment. It does not change an immediate frozen prediction. [Census](notes/1107_pilot.md) · [State swap](notes/1119_pilot.md) · [Banking](notes/1123_pilot.md) · [Numerical check](notes/1123_check.md) · [Service transfer](notes/1133_pilot.md) |
| [Error transmission](directions/error-transmission/README.md) | Wording changes upstream altered 336 of 1,280 approvals. The next learner favored upstream-emphasized wordings by 12.15 points. [Fresh attempts](notes/1141_pilot.md) · [Student](notes/1142_pilot.md). Distinguish this change in the demonstration pool from later exact matching of the target multiset. |

### Assisted practice, simulator outcomes and deference

[Study guide](directions/assisted-practice/results/README.md) · [76 complete ALFWorld policy evaluations](directions/assisted-practice/results/runs.md) · [Methods](directions/assisted-practice/experiments/README.md) · [R09 evidence guide](paper/assistance/README.md)

- **What demonstrations get collected?** On ALFWorld, a scripted memory of pickup locations improved collection success from 227 to 237 of 240 games. Train on eight commands from each of 222 common successes, without displaying the search hint. On 120 simulator tasks, empirical memory versus hash demonstrations gave 107 versus 73 wins for OLMo, 110 versus 73 for Granite, 116 versus 82 for Phi and 114 versus 93 for Mistral. An authored prior was competitive. The recorded actions themselves change in this study.
- **When is withholding advice useful?** On a separate 120-game stream, withholding the first hint versus randomly withholding half improved unaided OLMo success by 6.67 [0.00, 12.29] points, with mean change over deployments +2.08 [−2.83, 5.93]. Against never showing hints, the average difference was −1.67 [−6.88, 3.39]. The point forecast alone was insufficient. [Study 1166](notes/1166_results.md)
- **Evidence versus recommendation.** On 384 WebShop purchases, the OLMo recommendation-trained versus evidence-trained student won 121 versus 146 when the recommendation disappeared and 153 versus 152 when present. The interaction was +6.77 pp OLMo, −0.78 Granite, +0.26 Phi. The policy template fixed search and checkout. [Study 1162](notes/1162_results.md)
- **Exchange only paired actions.** Keeping actions and prompts fixed within updates at 48 household decisions or 56 shopping decisions reduced Qwen's rate of following both conflicting suggestions by 57 and 28 pp. The mean success change over assisted and unassisted deployments was about one point. Exchanging correct SQL programs reduced copying on conflicting drafts by 45–73 pp across Qwen and OLMo. [Assistance manuscript](paper/assistance/assistance.pdf) · [SQL](notes/1208_first.md) · [Adviser transfer](notes/1205_transfer.md)
- **Live withdrawal.** The [1202 design](notes/1202_design.md) and [outputs](results/program/1202/) test showing versus omitting assistance during replay and deployment on the same successful tasks. The ledger's equal-model unaided visible contrasts were −19.28 pp ALFWorld and −12.17 WebShop. Study 1202 defines D as the gain from omitting replay advice on assisted records minus that gain on solo records. D was +40.05 and +6.10 pp respectively. All four co-primary intervals had the specified signs, but the stronger consistency criterion failed. OLMo WebShop's solo D was −1.73 [−5.68, 2.30]. The separate [paired action study](paper/v2/tables/live.tex) has different estimands.
- **[ScienceWorld](notes/1195_first.md).** Compare independent and assisted practice on identical sequences of 4,651 demonstrated actions. On 165 live development variations across 30 task types, without help at deployment, independent versus assisted practice yielded 54 versus 0 full wins for OLMo and 55 versus 7 for Qwen. With help, wins were 30 versus 56 and 64 versus 67. Raw wins weight variations equally. The primary score gives each task type equal weight.
- **Boundaries.** [AppWorld](notes/1181_results.md), [single-log training](notes/1198_qrepeat.md) and the [failed sampling prediction](notes/1204_initial.md) document dependence on competence, trainable support and the collector. Environment validation alone is not a trained agent result.

### What leads to deference in the agent experiments?

These studies bridge the live environments and the later two-proposal designs. They separately changed a recommendation, the training assignment and the identity printed beside otherwise identical advice. The initial single-seed intervals describe variation across evaluation cases for fixed fits.

| Experiment | Intervention and outcome |
|---|---|
| [1210, one recommendation](notes/1210_first.md) | Replace the first feasible suggestion on a matched state, then restore the original helper. For Qwen trained on assisted records, genuine minus alternative wins were 179 versus 189 on 212 ALFWorld games (−4.72 pp), and 103 versus 84 on 383 eligible WebShop orders (+4.96 pp). An earlier finish need not mean a win. [1211](notes/1211_pre.md) separately bounds what preventing invalid actions could change using the [saved outcomes](results/program/1211/qbounds.json). |
| [1214, transfer with the same weights](notes/1214_first.md) | Exchange matched training commands, then test whether a fixed agent follows both recommendations when presented separately at the same start. This fell by 82.84/67.16 pp OLMo/Qwen on 134 ALFWorld unseen games and by 54.00/27.40 on 500 WebShop orders. Win changes averaged over solo and assisted deployment were +6.34/+0.37 and −2.00/−0.10 pp. This transferred from the development comparison and reused its weights. |
| [1212, arbitrary SQL sources](notes/1212_two.md) | On the same 768 training questions let A or B predict retaining a single draft. Swap the letter on the same test draft. The copying contrast was +75.12/+79.12 pp OLMo/Qwen on Spider and +77.15/+87.47 on BIRD. The balanced label gaps were all within 1.02 pp. [1213](notes/1213_pre.md) analyzes [errors on disagreement cases](results/program/1213/development.json). |
| [1217, competing sources](notes/1217_first.md) | After training on one draft, swap labels between two drafts. Tagging the correct instead of the incorrect proposal as preferred raised execution by +62.95/+36.23 pp OLMo/Qwen on Spider and +62.36/+34.19 on BIRD. This diagnostic requires the answer key. |
| [1216, labels on live advice](notes/1216_qboth.md) | With identical recommendations under two memory labels, the Qwen difference in following both suggestions was +0.47 [−0.43, 1.49] pp in ALFWorld and 0.00 [−0.54, 0.53] in WebShop. Live win changes were +0.94 and 0.00 pp. The SQL result does not imply a comparable label effect in interactive tasks. |
| [1215, revising a worked solution](notes/1215_first.md) | Reassign original and Socratic presentations on half of 768 training questions. OLMo compliance with both the good and altered versions increased by 29.26 pp on GSM8K and 23.70 on SVAMP, contrary to the intended reduction. Accuracy on the altered draft fell 29.11 and 23.50 pp. Qwen was already near 100% compliance and barely changed. |

**Checks with a narrower purpose.** In [1209](notes/1209_recheck.md) the clock recheck recovered the original reference statuses for 2,568 SQL problems, 7,704 proposal grades and four paired sets of student outputs. This verified the technical recovery. [1218](notes/1218_pre.md) proposed four replay schedules on the same archive. The [tracked inventory](results/program/1218/) establishes enrollment only.

## Source map

**A reproducibility convention.** Look up the protocol, identify the final enrollment and grader, then read the aggregate or paired grades and the campaign notes for amendments. A directory named after a study can hold a pilot, failed attempt or only a setup check. A study can also share an aggregate file with other studies. In particular, 846/847 use the 899 report and 886–888 use 889. The [direction mapping](directions/index_studies.py) records aliases and joint reports. Always check the file's own population before citing a number.

### How to get from a claim to a run

| Period or record | Context, including abandoned or failed work | Methods, artifacts and verification |
|---|---|---|
| Early investigations | [Research notes](RESEARCH.md) · [Earlier archive](directions/earlier/README.md) · [Experimental program](EXPERIMENTAL_PROGRAM.md) | [Study notes](notes/) · [Earlier experiment guide](directions/earlier/experiments/README.md) · [Legacy source](src/) |
| Tool learning through the 919 reserves | [Campaign](CAMPAIGN.md) · [Benchmark audit](BENCHMARK_AUDIT.md) · [Replay guide](directions/replay-calibration/README.md) | [Experiments](directions/replay-calibration/experiments/README.md) · [Replay table inputs](paper/replay/figures/data_hashes.json) · [Cleanup and retention](notes/CLEANUP_LEDGER.md) |
| Post-replay work | [Second ledger](CAMPAIGN_2.md) · [Check-in results](CHECKIN1_RESULTS.md) · [Synthesis](CHECKIN1_SYNTHESIS.md) | [Memory](directions/memory-and-harness/results/README.md) · [Self-training](directions/self-training/results/README.md) · [Optimizer](directions/optimizer-state/results/README.md) · [Transmission](directions/error-transmission/results/README.md) · [Verified calls](directions/verified-successes/results/README.md) |
| Assisted practice through V2 | [Assistance studies](directions/assisted-practice/results/README.md) · [Wave decisions](directions/assisted-practice/README.md) · [Paired collection](directions/assisted-practice/WAVE7.md) | [Program outputs](results/program/) · [V1 hashes](paper/selection/evidence.json) · [V2 hashes](paper/v2/evidence.json) · [V2 table bodies](paper/v2/tables/) |
| Oral campaign and V3 | [Plans](ORAL_EXPERIMENTAL_PROGRAM.md) · [Studies, replications, machine handoff and adverse results](RESULTS_LEDGER.md) | [Protocol files](prereg/) · [Oral outputs](results/oral/) · [V3 hashes](paper/v3/evidence.json) · [V3 calculations](paper/v3/README.md) |
| Allocation, whole-response and token credit | [V4 log](CAMPAIGN_V4.md) · [Study plan](PAPER_V4_PLAN.md) · [Evidence](results/v4/) | [Allocation](paper/v4/evidence.json) · [Whole-reply analyses](paper/credit/evidence.json) · [Token protocol](prereg/v4_token_credit.md) · [Runner](src/v4/token_credit.py) · [EvalPlus](prereg/v4_evalplus.md) · [Exchange](prereg/v4_redirection.md) · [Update matching](prereg/v4_step_control.md) |
| Calculation, D and E | [Calculation evidence](paper/calculation/README.md) · [Relay](paper/relay/README.md) · [D and its tag](paper/safe-submission/README.md) · [E corrections](reviews/v4/correct/CHECKS.md) | [Heading protocol](prereg/v4_heading.md) · [Credit sweep code](src/v4/moving_boundary.py) · [E inputs](paper/correct/inputs.json) · [E checks](paper/correct/verify.py) · [E+ source-to-claim hashes](paper/eplus/evidence_manifest.csv) |
| Later experiments | [Signed advice](results/v4/signed_advice/RESULTS.md) · [Forecast pilots and final decision](research/forecast/reports/decision.md) | [Student code](src/v4/signed_advice.py) · [Collection](research/forecast/collect.py) · [Training](research/forecast/student.py) · [Evaluation](research/forecast/evaluate.py) · [Forecast scoring](research/forecast/scorecard.py) |
| Execution records | [V4 job ledger](results/v4/jobs.csv) · [Forecast runs](research/forecast/reports/runs.csv) | The V4 snapshot has 6,364 rows, including 6,063 completed, 191 failed, 62 timed out and 48 cancelled. It includes parallel directions and retries. The 67 forecast attempts are a separate ledger. Do not treat Slurm completion as verification. |

The [E+ evidence manifest](paper/eplus/evidence_manifest.csv) identifies scripts, configuration, recovery commits, data splits, seeds, graders, units, intervals and caveats. H and H2 cover headings, Q the conditional prediction, D the paired error, M update matching, J teacher selection, S and B student sensitivity and controls, U utility, N rate and transfer tests, T verified transmission, L and R public lists and moved targets, F free explanations and I the original-parser interactions. These are claim IDs. D also happens to be a manuscript label.

### Related projects kept separate

The original V4 ledger interleaves training, audit and evaluation projects. Those results are searchable in the same records. They have separate units and distinct scientific questions.

| Branch | Main finding or boundary | Where to inspect |
|---|---|---|
| Preference tuning | The winning text alone leaves the rejected comparison undetermined. Team retraining and released-checkpoint associations have different causal status. The original H4 two-scale margin criterion failed. | [Implicit order paper and experiment map](paper/implicit/README.md) · [Sampler and version checks](results/v4/history/) · [Audit](demo/order/README.md) |
| Preference file audit | A contrast between two released 13B policies recovered the direction on 2,856/2,859 pairs labeled oppositely in two files. Conditioning on known conflicting pairs is much easier than finding conflicts in a broader candidate set. | [Which Answer Lost?](paper/trace/README.md) · [Expanded audit](demo/preference/REVIEW.md) · [Artifact map](paper/trace/evidence.json) |
| Ranking and answer pairing | Changing opponent assignments can change a ranking without changing the answers. Extreme attainable rankings and the probability of seeing them under random pairing are different outcomes. The independent second-opponent variance prediction failed. | [Original ranking evidence](paper/every-ranking/README.md) · [Later analysis](paper/matching/README.md) · [Variance test](prereg/v4_swap.md) |
| Shuffling and model choice | In a subject-balanced MMLU subset, Mistral Small 24B won outright about 3.3% of the time under independent shuffles versus 65.7% with a specified dependence across permutations. In the separate IFEval selection experiment, pairings changed the selected model 25.59% of the time. | [Shuffle study](paper/shuffle/README.md) · [Held-out selection and rescoring](reviews/v4/comparison/README.md) · [Review boundary](reviews/v4/VERSIONS.md) |

## Search and reproduce

**Search the local copy.** Run `python3 research/atlas/build.py` from the repository root with Python and the `Markdown` package, then open `research/atlas/build/index.html`. The page needs no server. It shows this master document and an index of source records. The generated page is private working material and is excluded from Git. A copy opened elsewhere retains its embedded text. Links to files need the checkout. Use the source-type filter to separate protocols, research notes, manuscript tables, reviews, run ledgers, code paths and output paths.

- Search `1219` or `1252` to move from a numbered study to its design and files. Search `v4_step_control`, `moving_boundary`, `signed_advice` or `B1_tables` for named experiments.
- Search `8175450` for an individual B1 attempt. The commands, flags and revisions in older ledgers can be historical. Use the experiment's matching snapshot when reproducing it.
- For pages with many minor studies, start with the relevant manuscript evidence guide. Generated table bodies have no column names. Check their enclosing TeX caption or the matching PDF before using a value.

**Checks on this edition.** From isolated copies, the E+ reconstruction regenerated 16 numerical TeX table bodies and the statistics JSON byte-for-byte. Five other TeX files provide layouts. The B1 scorecard reproduced its Markdown table file from saved grades and predictions. I also checked the advice schedules and paired changes in accuracy. To check the principal program counts, headings, rank-specific exact matches and the source index, run `python3 research/atlas/check.py` after building the reader. Add `--replay` for the isolated reconstructions with NumPy and Matplotlib installed.

**Verification boundary.** This compilation used no new training, inference or grading. It does not independently reproduce every study. The [E+ supplement](paper/eplus/supplement/README.md) reconstructs tables from available arrays and a few saved summaries. The [B1 analysis](research/forecast/scorecard.py) rebuilds the scorecard from binary grades and frozen predictions. Executable implementations, generated solutions, per-item outputs and model weights are different artifacts. Some older reports point to untracked scratch files. The [cleanup ledger](notes/CLEANUP_LEDGER.md) and [E+ reproduction guide](paper/eplus/README.md) document limits. Internal evidence paths and model-review records are unsuitable for an anonymous supplement.

**Maintenance.** Add the question and comparison first, then the eligible population, versions and grader, held-fixed inputs, estimate, uncertainty, negative controls, result status and link to the stored source. Mark revised parsers and changed populations separately. Preserve the first forecast, earlier result and failed checks. Record any change of submission choice in the [revision history](PAPER_1_REVISION_HISTORY.md) and [pin record](paper/safe-submission/README.md).
