# Does learning from correct calculations change whose advice a model follows?

31 December 2026 UTC · Paper 1 development work · [Research decision](README.md) · [Submission pin](../../../paper/safe-submission/README.md) · [Scheduler snapshot](../../../results/v4/award/launch.json)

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
