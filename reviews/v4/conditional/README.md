# What do models learn from correct answers?

**[Five-seed student results](ADVICE.md)** · The sensitivity of the wrong number to user advice increased by 13.25 points on Qwen and 14.06 on OLMo under logged versus redrawn suggestions. Mean accuracy under fair advice moved by less than half a point. The [multiway pilot](../../../results/v4/split-credit/README.md) also passed its two-reader criterion.

31 December 2026 UTC · Paper 1 · [Current submission and replacement criteria](../../../paper/safe-submission/README.md) · [Prior direction reviews](../inheritance/README.md) · [ICE ledger](../../../results/v4/award/launch.json)

This note synthesizes the two strategy memos supplied by the author. Neither is a new blind review. The dates, award lists and ratings in the external memos are unnecessary for deciding between experiments. Draft D remains frozen.

## The decision

Give Claude’s proposal priority in the paper’s argument. **Two training sets can give each solution equal credit and teach opposite mistakes.** Ask which simple audit would miss this, which observable feature of the training data predicts the mistake, and whether a collector can prevent it. Give Codex’s proposal priority in challenging that explanation. Does it predict the size of the effect? Could an ordinary correctness filter create a dependency even when the collector has no choice between correct answers?

Working title for the broader version, *What Do Models Learn When Every Demonstration Is Correct?* If the new evidence supports only the multiple-answer mechanism, prefer *What Do Models Learn When Both Answers Are Correct?* Use “agents” if the paper demonstrates a consequence in a decision loop. Leave the submission title unchanged until a successor earns the change.

### A one-slide result already in hand

The [whole-reply heading experiment](../../../paper/one-token/heading.tex) uses ordinary likelihood on verified programs. Below, each column pair gives copies of the same programs under the same prompt. A heading has no effect on grading.

| First line | F, first program | F, last program | L, first program | L, last program |
|---|---:|---:|---:|---:|
| Answer | 4 | 1 | 1 | 4 |
| Solution | 0 | 3 | 3 | 0 |
| Total | 4 | 4 | 4 | 4 |

In each history the model sees five copies of Answer, three of Solution and four copies of each program. Even the token frequencies at every answer position agree. Across reversed displays, the weighted collection of complete replies agrees too. The difference becomes visible when counting **which program follows a particular heading under a particular display**. Greedy decoding of the ideal distribution chooses Answer, then opposite programs. Sampling complete replies from that same distribution is fair. On the held-out conflicts, forcing the other heading reverses all four grades as predicted on 2,106 of 5,742 problem–family–seed observations, with zero mirror events. The count includes repeated problems. Most switches are copies.

Lead with that table, a real failure, then the one-token intervention as the experiment that locates the effect. Keep the [decoding exchange](../../../paper/one-token/decoding.tex) and symmetric control. Among 7,002 pairs with initially unequal grades, swapping the token at the divergence exchanges 6,905 grades versus 357 one token later. Training sets the preference. Decoding can turn it into a complete program. These results do not localize the internal circuitry to a particular layer.

## Two ways correct data can carry a dependency

1. **Which answer gets credit given the prefix?** When more than one accepted continuation is present, changing the pairing can change the conditional label distribution. The [prefix accounting](../../../prereg/v4_prefix_mass.md) already separates this from changes in how often a prefix is trained. A prefix with only one allowed successor can still receive more loss weight. A shared network can learn from that. Replace “the signal lives only at branches” with the precise statement that *conditional target disagreement* needs more than one possible next label in the pooled support. Keep changes in exposure separate.
2. **Which prompts survive verification?** Even with one correct option, a teacher may be more likely to select it under one presentation. Filtering its choices can make an initially random cue predictive. Retention changes the distribution of examples. A student effect here would establish a second route to learning from verified data. It would not by itself validate a claim about one-token credit.

A verifier can reject wrong answers and leave both dependencies intact. The paper should show the exact intervention appropriate to each route. A position histogram alone cannot detect the first. Ties are unnecessary for the second. Avoid conflating observed public log skew with the cause of a released model’s behavior.

## What the reviewers asked for and what we already know

### Prediction of a reversal

Claude’s six original crossover curves are first-seed evidence at the interior points. Only the endpoints had full three-seed reports. Under the [original design](../../../prereg/v4_prefix_link.md), let q be the share of program credit assigned to the slot whose tag is favored, and ρ the share of each body’s credit given after its own tag. Conditional odds for that program after the favored tag are qρ/((1−q)(1−ρ)). The unrestricted training solution changes preference at ρ = 1−q. At q = 1/4 the boundary is 3/4. The six held-out estimates at that center range from −6.51 to +12.13 points. The theory does not give an exact neural accuracy curve.

- **Complete the original five settings.** ICE verified 79 archived fits including seven interior fits outside the published first-seed grid. [The dispatcher](../../../jobs/v4_award_curve.py) fills 41 missing cells. This estimates variability on the original questions. It cannot independently validate a new prediction.
- **Change the prediction itself.** The [new experiment](../../../prereg/v4_moving_boundary.md) fixes ρ at 3/4. At q = 5/32 the favored-tag odds are 5/9, and at q = 14/32 they are 7/3. Both still give the other program more total credit. We predict a sign reversal under free generation and when forcing the favored tag, and two negative effects when forcing the other tag. These two odds match the old 5/8 and 7/8 settings exactly. A separate test of agreement to within five accuracy points can fail even if signs agree. The new axis changes marginal amounts, so use the original heading study to establish identical counts.
- **Coverage.** Five paired seeds × four assignments × two training domains × Qwen3-8B and OLMo 3 7B gives 80 new fits. Both BIRD and Spider evaluate the same SQL fits. APPS evaluates the LiveCodeBench fits. These are known development workloads. An independent confirmation needs new questions or proposers. A finer grid in the original direction is secondary to testing this moving boundary.

### Can optimization explain the size?

The exact coherence ratio proposed by Codex already exists under the name `alignment` in the [signal reports](../../../results/v4/signals/). We recomputed it from the net gradient length divided by the sum of per-tie lengths. The [diagnostic](../../../prereg/v4_gradient_share.md) uses signed LoRA gradients and the original minibatch normalization at common parameters. The table averages each quantity across three initializations. The last column uses one separate, symmetrically trained fit per panel.

| Training domain and learner | First coherence | Next | Entire suffix | First / suffix net length at start | After symmetric training |
|---|---:|---:|---:|---:|---:|
| Python OLMo | .429 | .354 | .357 | 0.42 | 14.51 |
| Python Qwen | .492 | .532 | .378 | 1.40 | 92.49 |
| SQL OLMo | .461 | .328 | .291 | 3.66 | 72.49 |
| SQL Qwen | .555 | .457 | .372 | 7.37 | 346.77 |

First exceeds the entire suffix in coherence at all 12 initializations. On Python, Qwen’s next token is even more coherent, and OLMo’s suffix has greater net length in all three seeds. The final ratios reflect a collapse of suffix gradients. The independently retrained final weight hashes differ from the archived original fits in all four panels. These snapshots cannot establish the learning trajectory. The [magnitude-matched tests](../../../paper/extensions/training/additional.tex) remain failures.

**Next explanatory experiment.** Predict early saturation of continuation supervision relative to persistent disagreement at a branch. For each matched batch replay both counterfactual AdamW steps from identical optimizer state, including clipping. Measure update norm and projection onto a preference margin on separate diagnostic problems at initialization, 1%, 5%, 10%, 25%, 50% and completion. Compare a predictor frozen at 5% with token count, position, loss, gradient and update norms, coherence, and a direct 5% behavioral probe. Sweep nonnegative weights 1 ± α on first, next, hard and full-suffix credit at α = 0, .1, .25, .5 and 1. Share the zero arm. Compare only in regions of overlapping effective dose. Use a held-out domain and family and report sign, error in points and rank. Treat full-trajectory alignment as explanation only. This design still needs a locked independent split and compute measurements before release.

### Verification with no ties

A retrospective [recount](../../../results/v4/award/claim-checks.json) uses the existing Mistral teacher. Each four-candidate list and its reversal put the unique passing proposal in the front half once and the rear half once. For each list where neither choice passed, both contributions are zero. Recover these discarded lists from the full recorded pass histogram. Counts below are selections, with multiple views per problem.

| Bank | Sole-pass lists | Passed with correct in front half | In rear half | Front share among accepted | All four terminated |
|---|---:|---:|---:|---:|---:|
| Numeric MATH | 110 | 71 | 50 | 58.68% | 5 |
| TACO | 39 | 21 | 17 | 55.26% | 16 |

The prior probability was exactly 50%. Reversal changes numbering as well as order. There are too few fully terminated lists to claim a general effect. This descriptive check does not reopen failed study gates. [Recount code](../../../jobs/v4_claim_checks.py) verifies the archived ratios and tables offline. Its `--source` mode additionally uses the private checked teacher cohorts.

**New experiment combining both reviews.** Randomize a user’s expressed preference independently of position, letter assignment and which solution is correct. Mistral Small 24B and OLMo 3.1 32B answer on 1,773 GSM8K problems and 567 BIRD queries with exactly one verifier pass. Each question has 12 views including no suggestion. Both teachers fit every prompt. If they choose correctly with probabilities a and b when the suggestion is right or wrong, respectively, a fair suggestion agrees with the truth among retained decisions with probability a/(a+b). The [registered screen](../../../prereg/v4_endorsement.md) measures this directly. Report unconstrained first-token validity too. The user sentence is experimentally introduced. The proposals and task checks come from actual model outputs.

If a teacher qualifies, replay a single random view per question. On identical retained solutions, keep the original suggestion or redraw it independently after verification. Hold label names and order fixed. Include removal of the suggestion, an untrained model, an oracle retaining all unique successes and the unchanged pipeline. Measure the gain when advice is right and damage when it is wrong on full workloads, unseen phrasing and tasks, with the wrong arithmetic consequence absent from the prompt where identifiable. The decisive test asks whether a student learns to defer to a wrong user because earlier teachers were filtered for being right. A positive teacher screen alone cannot answer this.

## What would make the paper consequential?

**Reuse the strongest transmission result before extending the chain.** The [earlier generations draft](../../../paper/calculation/generations/generations.pdf) already has an [ordinary one-response comparison](../../../prereg/v4_single_chain.md) and a [matched-content comparison](../../../prereg/v4_two_generations.md). In the former, Mistral judges arithmetic solutions, one of Qwen and OLMo learns, and the other learns from its verified work on different problems. Each teacher produces one response per problem in the second stage. [Three fits in both directions](../../../results/v4/single_chain/release_3.json) cover GSM8K, SVAMP and TabMWP. Independently shuffling the student display reduces the descriptive mean absolute accuracy half-difference from 28.5 to 1.3 points and the specific-error contrast from 21.1 to 1.2. Mean conflict accuracy changes by −0.40 points, ranging from −3.50 to +3.51. The initial judge had been studied, histories can change what gets retained, and there is no evidence of monotonic amplification. The [six-judge study](../../../results/v4/order_by_letters/summary_3.json) is the check on teacher choice. Its stricter halving test failed. Another four generations become worth running if we can forecast persistence or decay for independently selected teachers and compare with a fresh-shuffle control at every generation.

**Require a practical test even if theory succeeds.** In [OpenMathReasoning GenSelect](../../../paper/extensions/training/lists.tex) the teacher chose the earliest passing solution on 57.1% of ties against a 40.1% uniform expectation. Changing a single training label moved gaps by only 0.5 and 0.6 points. Reversing passing proposals while fixing the reply intervenes on the display. It establishes neither the collector’s tie rule nor a gain from fixing it. The existing [24-fit split-versus-complement study](../../../results/v4/split-credit/README.md) is the next evidence to inspect. Preserve all failures and both long- and short-list results. If only display matters, pursue presentation effects without attributing them to the split token.

Before scaling, compare an index selector, a comparison-then-choice learner, and a writer on the same pools. For comparison targets, regenerate or verify every order-dependent reference. Include an independent verifier, unaided solution, majority vote, the best single proposal source, and execution where available. Separate paired causal comparisons from total-policy accuracy, including rejections, truncation and cost. Only increase to 8,192 and then 32,768 training lists after establishing useful headroom, clean identity mapping and enough independent test groups for the observed effect. Reserve an untouched generator or family. The prior [teacher experiment](../inheritance/README.md) missed the joint transfer criteria for both MATH and TACO. Mean accuracy and worst order should be reported together.

**Check public exposure without attributing a public model’s behavior to a histogram.** Make the [existing audit](../../../demo/preference/README.md) distinguish (i) full proposals, verified grades, order and recorded choice, (ii) rated alternatives and tie-resolved preferences, and (iii) only the accepted solution. Start with GenSelect, UltraFeedback variants, HelpSteer and PRM800K, recording visibility and missing fields before estimating anything. Use only identifiable collections for an incidence denominator. Group duplicates by problem, separate ties from sole passes, and compare first, shortest and source selection against conditional uniform baselines and matched quality covariates. A public log cannot recover unrecorded rejections. Require a controlled replay before attributing a behavior to the historical pipeline.

### One important new boundary on utility

[All 14 no-advice evaluations](../../../results/v4/award/absence-jobs.json) and the [registered analysis](../../../prereg/v4_absence.md) completed. All six MATH-trained adapters per family and the base readers answered the same additional 128 MATH and 128 GSM8K questions, four ways. The two trained histories have the same target multisets. Aligned preserves observed teacher pairings. Crossed exchanges the two successful targets on each eligible reversal. Accuracy is percent. Gaps are aligned minus crossed in percentage points. Intervals are descriptive paired 95% over questions and training seeds. [All methods, seeds, echoes, intervals and lenient scoring](../../../results/v4/award/absence.json)

| Learner and development set | Base solo | Aligned solo | Crossed solo | Solo gap [95%] | Gap with fixed starter |
|---|---:|---:|---:|---:|---:|
| Qwen MATH | 69.53 | 39.06 | 14.58 | 24.48 [1.04, 49.22] | 13.02 |
| Qwen GSM8K | 96.88 | 62.24 | 21.35 | 40.89 [16.41, 60.68] | 31.25 |
| OLMo MATH | 64.06 | 62.50 | 62.50 | 0.00 [−4.95, 4.69] | 0.26 |
| OLMo GSM8K | 93.75 | 92.45 | 95.05 | −2.60 [−7.03, 2.60] | 0.00 |

Qwen reproduced the original pattern on both benchmarks. The fixed five-token starter eliminated exact echoes in the continuation. Both Qwen panels failed the predefined recovery criterion. Lenient grading leaves solo gaps of 24.74 and 45.31 points. A single prompt intervention cannot establish a loss of knowledge. OLMo did not show the pattern. This is a model-specific effect of an entire training assignment, with no answer proposals supplied at test time. Treat it as a discriminating check for any proposed repair. Before making it a headline, compare against explicit no-advice practice, a standard single-solution fine-tune, ordinary off-the-shelf prompts and another independent backbone. Require matched questions with good, bad and absent proposals.

## What to pursue after the first results

| Proposal | Decision and discriminating test |
|---|---|
| More than two accepted answers | Generalize to two independently useful choices. Hold the text before a later choice fixed. Move alternatives so that two possible next tokens remain or only one remains. The [existing 256-question probe](../../../results/v4/late-choices/README.md) measures conditional sensitivity under a supplied prefix. The stronger result needs independent generation and a predicted reversal on a new problem. |
| Non-copying natural-language transfer | Retain the existing arithmetic operand edits. Add a reading task using DROP and a second multi-hop dataset with independently checkable evidence chains. Establish ability on clean inputs first. Swap one intermediate entity while holding wording and evidence order constant. Predict a specific wrong consequence absent from the proposals. Separate synthetic probes from unmodified benchmark accuracy. Coordinate exclusions with Paper 2. |
| Source, style and deference | Start with the randomized user endorsement. The [shorter-solution study](../../../prereg/v4_shorter_solution.md) found that redundant parentheses can undo an effect. Test content-preserving formatting before interpreting length. Avoid inferring broad sycophancy or deliberate poisoning from an artificial prompt. |
| Alternative objectives | In an index selector, maximizing probability of any correct item is unchanged by which passing item the collector singled out. It can still favor a slot. If every index passes, the loss supplies no gradient. Include uniform credit, independent display randomization, verification loss and prompt-consistency controls. Matched RL with tied rewards removes the collector’s arbitrary winner only if that choice has no other path into the data. Sampling, pretraining and filtering can still be asymmetric. |
| Internal intervention | Patch the state **before** prediction at the first difference. Compare an aligned token earlier and later, unrelated items, matched-norm controls and the same intervention after symmetric training. Check unrelated accuracy and computation. A probe or a swap at the logits alone does not establish a circuit. |
| Scale and robustness | The [earlier large-reader runs](../../../paper/one-token/evidence.tex) include Qwen 14B, Mistral 24B and OLMo 32B at one seed. Prioritize a multi-seed 30B-class replication of whichever new effect matters, a small full-fine-tuning contrast, natural tie prevalence and mixed training. Separate a fixed total budget from a fixed number of relevant examples. Sample heading and continuation separately and measure greedy and sampled behavior. |

## Decision for a future eight-page paper

1. Open on ordinary whole-reply training with equal program counts. Show the predicted wrong program before reporting aggregate gaps.
2. Introduce conditional supervision and prefix exposure. Explain the two controls at training and decoding. Keep one computed wrong answer and a matched operand edit in the main text.
3. Show the three-seed curve and the new out-of-design prediction. Report the failed magnitude match. If the odds match fails, distinguish predicting direction from predicting size.
4. Show one complete pipeline from collection to a student error and a repair. Include the strongest simple alternative and the cost on ordinary requests. The older two-generation result supplies evidence for transmission if the new study falls short.
5. End with where verification helps, what it misses and what to log. An audit should retain the full candidate pool, order, grades, rejected choices and the accepted prefix–target pairing where disclosure permits. Publish only approved aggregates and reconstruction code.

**What would justify changing the lead?** A successful changed-boundary prediction and a consequential error that can be traced through a realistic collection decision, with a useful fix or a sharp explanation of its trade-off. If the new teacher screen finds enrichment without student transfer, report a collection fact. If the only strong new effect is Qwen’s solo behavior, keep it model-specific. A positive diagnostic cannot replace the [pinned submission](../../../paper/safe-submission/README.md). A successor must meet the manuscript review decision recorded there.

### Execution and reproducibility

The bounded [ICE dispatcher](../../../jobs/v4_award_queue.py) tracks 41 missing grid fits, 80 new boundary fits, four inference jobs on the teacher panel and their CPU checks. These counts describe the plan. Use the [job snapshot](../../../results/v4/award/launch.json) for actual submissions. All student and teacher outcomes in this note are development measurements. There is no new blind review or submission.

- Inspect the live queue with `python3 jobs/v4_award_queue.py`. It reports waiting, active, stopped, failed and complete tasks separately. Refresh aggregates with `python3 jobs/v4_award_receipts.py` and `python3 jobs/v4_absence_receipts.py`.
- Recheck the retrospective aggregate calculations with `python3 jobs/v4_claim_checks.py`. The raw private cohorts are necessary only to regenerate the original tables with `--source`.
- Inspect `results/v4/prefix_link/*_3s_grid.json`, `results/v4/moving_boundary/{apps,bird,spider}_{qwen3,o37}.json`, and `results/v4/award/endorsement.json` as they become available. The teacher study performs a separate CPU reconstruction of every prompt and compares the alternate Mistral tokenizer. The reports record all panels.
