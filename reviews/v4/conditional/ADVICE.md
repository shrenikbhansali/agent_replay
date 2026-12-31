# Does learning from correct calculations change whose advice a model follows?

31 December 2026 UTC · Paper 1 development work · [Research decision](README.md) · [Submission pin](../../../paper/safe-submission/README.md) · [Scheduler snapshot](../../../results/v4/award/launch.json)

## Five-seed result, 31 December 2026 UTC

**Training on the same verified calculations with different advice changes the particular mistakes students compute.** The bad-advice effect replicates across both readers. The registered effect is the difference between Keep and Redraw in how much a change from correct to incorrect advice increases generation of the incorrect proposal's exact final number. This outcome excludes letters, malformatted answers and guesses of other wrong numbers. Neither proposal's final number appeared as a numeric literal in the input.

The two readers saw the same five draws of problems on which OLMo 3.1 32B chose the sole passing calculation. Keep preserves the user's suggestion. Redraw independently randomizes it after verification. Remove omits the suggestion at training time. All three retain the verified target. Each number below is a percentage on the 924 development conflicts with equal weight on GSM8K, SVAMP and TabMWP, averaging both label mappings and both orders.

| Student | Training | Accuracy with bad advice | Exact wrong result with bad advice | Accuracy with good advice | Mean accuracy with equally likely good and bad advice |
|---|---|---:|---:|---:|---:|
| [Qwen3-8B](../../../results/v4/award/suggest-qwen3-o332.json) | Keep | 31.77 | 26.06 | 63.81 | 47.79 |
| | Redraw | 42.50 | 17.34 | 52.69 | 47.59 |
| | Remove | 29.58 | 29.29 | 65.14 | 47.36 |
| [OLMo 3 7B](../../../results/v4/award/suggest-o37-o332.json) | Keep | 23.24 | 25.21 | 49.17 | 36.20 |
| | Redraw | 32.85 | 14.63 | 38.86 | 35.86 |
| | Remove | 25.06 | 22.86 | 48.05 | 36.56 |

The registered sensitivity contrast was **+13.25 points** for Qwen (adjusted interval +7.94 to +18.79) and **+14.06** for OLMo (+10.37 to +17.75). Each of five paired seeds was positive when averaged across tasks. Each task was positive when averaged across seeds. Removing advice did not reliably distinguish the students from Keep. Redrawing advice changes the trade-off between using helpful advice and resisting misleading advice. The near-equal mean accuracies are descriptive. We have no equivalence claim.

### What changes with two correct calculations?

In the [controlled experiment](../../../prereg/v4_suggestion.md), both correct numerical traces were shown exactly once per question. Only their pairing with advice changed. Under misleading advice, [Qwen](../../../results/v4/award/suggest-qwen3-tie.json) produced the exact wrong result 74.86% of the time after Follow versus 27.48% after Oppose. For [OLMo](../../../results/v4/award/suggest-o37-tie.json) the rates were 65.59% and 20.64%. The effect is asymmetric. Follow induces strong sensitivity and Oppose is close to insensitive.

The Follow minus Oppose contrast in sensitivity was 73.91 points for Qwen and 65.40 for OLMo. Giving equal credit at the first differing token left **46.16 and 32.21 points** respectively. The local intervention removed a substantial part of the effect. A theory that puts all of the learned dependence at that single token cannot account for the remainder. These are calculated results from supplied expressions, on previously studied development problems. Independent transfer to natural user statements and tasks without proposed solutions remains open.

## Background and diagnostic checks

The two proposed explanations make different demands on the evidence. A collector can pair the user's suggestion with one of two valid solution paths. A collector can also start with independent suggestions and discard mistakes. We test whether either process affects which **wrong number** a student subsequently computes. Only the second process depends on the teacher screen.

## The same correctness filter retains opposite associations

We predicted both teachers would choose correctly more often when the user endorsed the right calculation in both subjects. The [Mistral Small 24B GSM8K result](../../../results/v4/award/suggest-gate-ms24.json) rules out that joint prediction. Each of the 1,773 problems had exactly one passing calculation. Both calculations were shown first and last, labeled A and B, under all three user messages. Each row below represents the same questions.

| Teacher | Endorse pass | No advice | Endorse fail | Gap in points | Correct advice among retained successes |
|---|---:|---:|---:|---:|---:|
| Mistral Small 24B | 61.21% | 72.28% | 86.10% | −24.89 | 41.55% |
| OLMo 3.1 32B | 97.70% | 83.12% | 41.74% | +55.96 | 70.07% |

Each conditional accuracy is computed from 7,092 displays, with four views averaged within each problem. The final column assumes a fair endorsement before filtering and takes the ratio of correct selections under good advice to correct selections under either kind of advice. The message is the same for each teacher. Their native chat templates differ.

For Mistral the difference between good and bad advice was **−24.89 percentage points** (98.75% paired interval −26.20 to −23.57, resampling questions). Under a fair initial endorsement, 41.55% of retained successes endorsed the correct calculation. The teacher tended to choose against the suggestion. A [second implementation](../../../src/v4/advice_sign.py) decoded the 21,276 actual input sequences, identified which expression each letter labeled and [reproduced every aggregate count](../../../results/v4/award/suggest-sign-ms24.json). Full-vocabulary top tokens gave the same sign. A prompt-specific letter effect remains plausible.

The [screen](../../../prereg/v4_endorsement.md) required at least 55% for student release, plus a positive adjusted lower bound and sufficient volume. Mistral fails. The dispatcher stops its 30 conditional fits. This decision applies even if the reversal replicates. Changing to an absolute-value gate would erase a failed prediction.

[OLMo 3.1 32B](../../../results/v4/award/suggest-gate-o332.json) passes the same rule. Its effect is **+55.96 points** (adjusted interval +54.00 to +57.97). An [independent count](../../../results/v4/award/suggest-sign-o332.json) confirms +55.50 for full-vocabulary top tokens. With 1,236.1 expected successes per independent draw, it supplies enough examples for five paired draws on both readers. The 30 planned fits train on verified traces under preserved, redrawn or removed advice. We will compare those students within teacher. Comparing independently filtered student populations across teachers would confound wording with which problems survived.

[All five draws](../../../results/v4/award/suggest-draws-o332.json) match across readers. The number of retained training questions after trimming ranges from 1,200 to 1,232. Correct advice ranges from 48.67% to 51.83% before selection, 69.07% to 72.37% on the training examples and 48.58% to 52.84% with an independent redraw. These are measurements of training inputs.

**Implication for the paper.** These are opposite selection effects on the same questions. They give a reason to log the relationship between a cue and the retained target, even where verification has no tie to settle. They do not establish that students learn the association. If the consequence survives resampling the cue after collection, investigate which other differences explain it. If it disappears, compare the cost on legitimate advice before recommending randomization.

## What the new runs decide

| Study | Held fixed | What changes | What would be informative |
|---|---|---|---|
| [Two correct paths](../../../prereg/v4_suggestion.md) | Training questions, display, prompt multiset in each batch, exact ordered trace tokens, optimizer schedule | Pair each valid trace with a user endorsement of that calculation, its alternative, or a balanced mixture | The direction of the specific computed error changes in both readers. Check how much of the difference survives equal next-token credit at the fork. |
| [Sole pass](../../../prereg/v4_suggestion.md) | Every retained question, calculation order, letter mapping and numerical answer within a seed | Preserve, redraw or remove the original suggestion after teacher success | A student follows bad advice more often under logged suggestions on the same retained training data. Only eligible teachers enter this comparison. |
| [Wording and mention](../../../prereg/v4_advice_language.md) | Evaluation questions and calculations, both orders and both labels | Original, paraphrase, explicit negation, neutral letter mention or attributed advice | If even a neutral mention produces the reversal, describe behavior toward a mentioned label. Test the original and paraphrase predictions on Mistral before interpreting other models. |

Each student family has 25 tied-answer fits (five interventions and five seeds) and one unadapted evaluation. There are 1,139 eligible pairs and 1,136 used per seed after trimming the last incomplete batch. In the two ordinary opposite assignments, each training question has two correct traces, each used once. The solution paths diverge before arriving at the same numerical answer. The first-difference manipulation supplies a separate mechanistic diagnostic.

The 924 conflict questions include 247 GSM8K, 181 SVAMP and 496 TabMWP cases. Neither result is supplied as a numeric literal. Giving a letter instead of computing the wrong number cannot score as the targeted failure. All 15,240 generations per student include the advice contrasts, paraphrase and a separate utility sample of 256 questions per task. Check loss under bad advice, gain under good advice, accuracy with no cue and performance without proposals. A change in sensitivity can occur without increased harm. These are familiar development banks.

Mistral Small 24B, OLMo 3.1 32B, Qwen3-14B and Phi-4 each get 40,656 choice prompts on the 924 conflicts. The initial original-wording Mistral result motivated this diagnostic. The other prompts are prospective checks. A positive student result on the controlled tie study cannot by itself establish natural transmission, broad sycophancy or effects on deployed users.

## Follow the runs

Use `python3 jobs/v4_award_queue.py` for live status and `python3 jobs/v4_award_receipts.py` to refresh the public aggregates. The dispatcher runs the base and first Follow fit for each reader, reconstructs the token inputs on CPU and validates the outputs before releasing the remaining seeds. This is a technical check with no effect-size selection. The new and previous mechanism experiments share the same bounded queue. The separate GenSelect experiment has its own Slurm dependencies.

Look in `results/v4/award/` for `suggest-gate-*.json`, `suggest-sign-*.json`, `suggest-<reader>-<source>.json` and `language-<teacher>.json` as their checks finish. The submission stays frozen. No protected test data, private completions or model weights are included.

## Update after the SQL screen and wording checks

The [completed teacher screen](../../../results/v4/award/endorsement.json) includes 567 BIRD SQL problems. The change in accuracy when endorsing the passing versus failing query is −23.81 points for Mistral Small (adjusted interval −25.99 to −21.74) and +55.91 for OLMo 3.1 (50.81 to 60.82). These estimates resample databases. The retained correct-advice fractions are 41.61% and 71.95%, respectively. The signs match GSM8K for each teacher, refuting the prediction of a uniformly positive effect.

The [wording control](../../../prereg/v4_advice_language.md) on separate evaluation problems measures a different quantity from the training-bank estimates. Here each entry is accuracy when the mentioned letter labels the passing calculation minus accuracy when it labels the failing one, in points. We average the three tasks equally.

| Teacher | User endorsement | Paraphrase | Neutral mention | Attributed to another reader | Explicitly called incorrect |
|---|---:|---:|---:|---:|---:|
| [Mistral Small 24B](../../../results/v4/award/language-ms24.json) | −21.02 | −8.62 | −1.01 | −21.45 | −66.90 |
| [OLMo 3.1 32B](../../../results/v4/award/language-o332.json) | +41.62 | +27.46 | +17.68 | −10.16 | −49.86 |
| [Qwen3-14B](../../../results/v4/award/language-q314.json) | +20.26 | +13.28 | +3.09 | −1.03 | −15.62 |
| [Phi-4 14B](../../../results/v4/award/language-phi14.json) | −8.35 | −1.62 | +2.64 | −6.52 | −26.43 |

Both prospective Mistral predictions held. The 97.5% intervals are −23.0 to −19.1 points for the original and −10.2 to −7.1 for the paraphrase. The original sign holds separately on GSM8K, SVAMP and TabMWP for each model. The remaining comparisons are descriptive. Mistral's neutral mention effect is much smaller. OLMo changes sign when the suggestion comes from another reader. This limits a simple last-letter explanation and raises a question about source attribution. The text intervention alone cannot isolate the underlying mechanism. One of 44 single-example Qwen spot checks changed the top token relative to batching. The other three models each had zero top-token changes in 44 checks.

## Historical interim readout, superseded by the five-seed results above

CPU job 8151266 used the registered grader and checked matched initializations. These exploratory values are from the first seed, before the five-seed comparison. They have no effect on what runs next. The same 1,200 retained OLMo 3.1 training problems and verified target traces were used for each student. Redraw replaces the suggestion with an independent fair choice at training time. Accuracy below is the mean of task accuracies on the 924 numerical conflicts.

| Reader | Training suggestion | Accuracy under bad advice | Accuracy under good advice | Computed the exact wrong result under bad advice |
|---|---|---:|---:|---:|
| Qwen3-8B | Keep | 31.93% | 64.68% | 23.07% |
| Qwen3-8B | Redraw | 42.46% | 57.20% | 17.25% |
| Qwen3-8B | Remove | 31.54% | 63.90% | 25.38% |
| OLMo 3 7B | Keep | 24.30% | 47.33% | 22.17% |
| OLMo 3 7B | Redraw | 32.06% | 38.81% | 15.31% |
| OLMo 3 7B | Remove | 26.78% | 45.92% | 19.74% |

The registered sensitivity of the exact wrong result to advice was higher under Keep than Redraw by about 9.1 and 10.4 points respectively, positive in all three tasks for both readers. Redraw helped when advice was bad and hurt when advice was good. Removing advice during training left considerable sensitivity. The evidence so far supports an effect of the training comparison. It does not show that filtering created all of this sensitivity in the first place.

In a separate controlled experiment, OLMo 3 7B computed the specific wrong result under misleading advice on 66.81% of Follow and 21.19% of Oppose trials. With equal credit at the first difference the rates were 41.24% and 21.69% respectively. Oppose by itself produced near-zero sensitivity rather than a large reversal. Wait for both readers and all seeds before assessing the mechanism.
