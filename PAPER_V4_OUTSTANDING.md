# Which mistakes can verified answers teach?

**Research decision · 29 December 2026 · ACL v4**

[Lead manuscript D](paper/extensions/training.pdf) · [Blind reviews](reviews/v4/extensions/README.md) · [Four-way comparison](reviews/v4/comparison/README.md) · [Claude’s strategy memo](reviews/v4/outstanding/claude.md) · [Codex’s strategy memo](reviews/v4/outstanding/codex.md) · [New checks on saved runs](reviews/v4/outstanding/README.md)

## Decision

Keep **One Token of Training Credit Can Decide When a Model Copies the Wrong Program** as the lead. Restore the inference-time demonstration and its symmetric control to the main text. Both readers independently asked for this in the comparison and renewed that recommendation in the strategy round. Preserve the arithmetic, transmission and public-data evidence. The draft already contains a memorable causal experiment. The outstanding-paper opportunity is to discover **when verification itself leaves a predictable source of future mistakes in otherwise correct demonstrations, and which change actually prevents them**.

The most promising hypothesis is that **the examples that teach the strongest preference can differ from the examples worth changing to prevent errors**. A teacher can favor an early solution when several pass. Even with a single possible correct target, a teacher that succeeds more often when it appears early will pass along disproportionately many early successes. Shuffling before selection and shuffling after acceptance do different things. An audit that checks only the retained answers and their grades misses both associations.

A [new retrospective comparison](reviews/v4/outstanding/README.md) makes this a testable bet. In our earlier arithmetic study, shuffling the display on ties removed most of the signed order dependence and gained just **0.07 percentage points** of accuracy. Shuffling only examples with one success removed much less dependence but gained **1.34 points**. Shuffling both lost **0.40 points**. The apparent advantage of singles depends on the instruction, uses a selected judge and covers conflicts only. **Test that discrepancy on complete independent workloads before recommending any policy.**

This is a research agenda. No new blind scores, confirmatory results or changes to the submitted versions are implied.

## What changed our judgment

| Stage | What we learned | What to carry forward |
|---|---|---|
| [Replay, assisted practice and verified successes](reviews/README.md) | Interfaces can shape later behavior even when the recorded outcome is correct. Simple conversion and fallback policies can erase an apparent advantage. | Change one association under tight controls. Include the cheap alternative in any claim of practical value. |
| [V2 selection](paper/v2/selection.pdf) and [v3 solver upgrades](paper/v3/upgrade.pdf) | The tie rule can change which slot benefits from the same upgrade. Static averages can hide opposite behavior. The [two strategic reviews](reviews/v3/README.md) called for a general principle, prediction, real exposure and competitive systems. | Keep the original question about learning from two correct answers. Make the prediction concern a future mistake or deployment decision. |
| [Original program manuscript B](paper/one-token/branch.pdf) | We could move training credit at one decision and redirect behavior at inference. | Keep the factorial intervention and the live demonstration. Explain why the two identify different things. |
| [Calculation](paper/calculation/anonymous.pdf) and [verified teaching](paper/relay/anonymous.pdf) | The model can compute absent wrong values and transmit a preference. [Claude](reviews/v4/branch/claude-calculation.md) favored anchoring the program result. [Codex](reviews/v4/branch/codex-calculation.md) saw the larger story in computed mistakes. | D joins the strengths. Keep the inherited preference and the filter mechanism as distinct studies. The teaching-only paper relies on a judge selected for sensitivity. |
| [Expanded D](reviews/v4/extensions/training/anonymous.pdf) | Both readers preferred the expansion, including its failures on real lists. The extra results compete for space with the best demonstration. | Preserve scientific scope. Organize the evidence around learning a choice, acting on it and preventing its consequences. |

Both readers ranked **D > A > B > C** with different presentation orders. A and C are the expanded and original versions of *Every Ranking from the Same Answers*. All four received **4/5 Codex and 3.5/5 Claude** on their independent blind reads. The intervening manuscripts with 4/3 scores are [separate versions](reviews/v4/VERSIONS.md). The target of at least 4 from each on a first read remains unmet. Simulated scores are noisy feedback. The comparative and strategy discussions have no standing as new scores or estimates of award chances.

* [Claude’s first read](reviews/v4/extensions/training/claude-initial.md) gave D soundness 4, excitement 3 and modest oral potential. A copier at a shared prefix faces one real choice. Many later tokens are easy once that choice has been made. The dense main text and weak practical evidence compound this concern. In the [comparison](reviews/v4/comparison/claude.md), Claude saw strong oral potential after clearer exposition.
* [Codex’s first read](reviews/v4/extensions/training/codex-initial.md) gave soundness 4, excitement 4.5 and high oral potential. The factorial contrast, predicted errors and transfer are compelling. The natural treatment is weak, the update comparison unresolved and the practical decision unclear. The [comparison](reviews/v4/comparison/codex.md) advocated oral presentation while withholding unqualified outstanding-paper support.
* Both [earlier](reviews/v4/DECISIONS.md) and comparative recommendations treated natural one-token efficacy as an important test. The new memos distinguish two contributions. **A token-specific remedy** would have to beat whole-reply redraw and a comparable difficult later update. **A discovery about data collection** can stand on a fixed-reply intervention if it explains and prevents real errors. It can succeed even if the single-label remedy fails. That distinction changes the next experiment.

### Keep the second paper independent

[Expanded A](paper/extensions/ranking.pdf) has the strongest theorem. With score access, all 13! rankings are attainable on the same GPQA answers. The runner-up overtakes the released leader with probability about 1.41 × 10⁻⁶ under the specified uniform re-pairing of fixed occurrences. On IFEval, varying opponents changes the selected model 25.59% of the time and changes the pass grade on 6.91% of held-out rows. The latter counts disagreements in either direction. Net loss is a separate quantity. [Resampling selection prompts](reviews/v4/extensions/README.md) yields 61.78% and 16.91%. A needs an independent archive, a prediction of when pairings matter relative to other uncertainties, and robust rescoring across judges and candidate fields. Restore C’s advice on reporting sampling rules and averaging over opponents. Keep the budget example secondary. The shared concern is what marginal counts omit. The two papers have different scientific questions.

## What D can defend today

**Training.** For two passing replies sharing a prefix, let j be the first differing token. The same four display–reply combinations occur in both histories. A 2/0 weight allocation at j favors a slot while preserving each target token’s total loss weight across orders. FIRST changes j alone. NEXT moves that change one step later. OPPOSED gives all subsequent tokens the opposite allocation. Let G be accuracy with the correct proposal first minus last. C is half the difference between the two histories’ G values. C measures a response to training. Accuracy gains need a separate analysis.

* [At fixed later credit](paper/branch/evidence.tex), changing j moves **G by 73.5–150.9 points** across Qwen3-8B and OLMo 3 7B on BIRD, Spider and APPS. Changing later credit at fixed j moves it by at most 15.8. The factorial reconstruction was post hoc. In APPS with OLMo at fixed first-slot continuation credit, G moves from +68.6 to −52.8. The surprising part is the transfer to *specific wrong answers*, given that different prefixes make continuation easy.
* FIRST yields 1,034 predicted paired errors in 5,742 opportunities and no mirror events. Both writers also solve the task unaided. That is **456/957 distinct problems at least once** across two families and three seeds, versus two problems for NEXT. [New proposers on HumanEval+ and MBPP+](paper/branch/transfer.tex) give 183/666 versus zero under NEXT in a prespecified transfer. The reader still trails the stronger proposer on the full workload. The larger 14B, 24B and 32B writer panels are single-fit evidence.
* The [heading experiment](paper/branch/heading.tex) preserves answer and heading counts. Changing which heading introduces each answer reverses four grades as predicted in 2,106/5,742 comparisons with zero mirrors. The conditional distribution matters. The prefix-tree identity describes target probabilities. It cannot establish a fitted network’s behavior by itself. [Matching gradient or optimizer-update size](paper/calculation/auditnotes.tex) established the planned advantage in 0/12 comparisons in each domain. A token can suffice at the tested strength. Exceptional influence per unit update remains open.

### Restore B’s inference experiment immediately after the factorial result

Use [B `5](paper/branch/decoding.tex) and [D’s existing appendix material](paper/branch/extended.tex). Show a single pair of programs in two orders. Highlight the first divergent token, exchange the two generated tokens there, then let each writer continue greedily in its own context. Retain no-ops. This requires both displays and no answer key. Put two small panels beside the example.

| What changed? | OPPOSED | Symmetric |
|---|---:|---:|
| Unequal grades with two exact copies, per free pair | 6,703/11,484 (58.4%) | 1,419/5,742 (24.7%) |
| Grades exchanged at j on common exact-copy disagreements | 2,196/2,221 (98.9%) | 2,202/2,221 (99.1%) |
| Same common comparisons one token later | 115/2,221 (5.2%) | 87/2,221 (3.9%) |

**Suggested main-text passage**

> Does a writer that starts down the other path return to its favored slot? We located the first difference between the proposals before generation. On the two display orders, we exchanged just the tokens the writer would emit there and let it continue. Of 11,484 pairs under opposing training credit, 7,002 initially had one success and one failure. The success moved to the other display in 6,905 cases (98.6%), compared with 357 (5.1%) one token later. Overall accuracy barely changed. Symmetric training produced fewer opposing exact copies, yet on the shared cases we redirected 2,202 of 2,221 symmetric pairs and 2,196 of 2,221 opposing pairs. Training affects which path the writer starts. The exchange shows how far that first choice can carry it.

Caption the second and third rows as selected after observing both histories. The same symmetric fit can appear twice. Five of six panels clear the prespecified ±5 percentage point criterion. Leave the eligible-token, replay and complete-string controls in the appendix. The exchange has no oracle for choosing which result to keep. It cannot by itself explain how a preference arose or identify an internal circuit.

**Beyond copying.** The [new audit](reviews/v4/outstanding/README.md) finds 49/50 grade exchanges even where neither free reply is an exact copy. Near copies remain possible. In the separate FIRST training study only **six** of 5,742 comparisons contain no exact proposal match across all four assisted replies. The credible evidence for computation comes from [GSM8K, SVAMP and TabMWP](paper/extensions/training/numbers.tex). Neither numerical answer appears in the input. We predict both opposite errors in 625/5,544 comparisons versus eight mirrors. Changing an operand moves the error. C ranges from 20.7 to 45.4 points with intermediate results and −0.8 to +3.9 for the answer alone. Selecting an expression and executing it suffices. Combining information remains unproven.

**Transmission.** In D’s matched experiment OLMo teaches Qwen through the same verified traces with different display assignments. The resulting students score 54.9% and 55.5% on all GSM8K questions, yet putting the passing expression first changes accuracy by +59.0 and −49.1 points on 247 conflicts. This is the clearest link to the original concern about hidden dependencies. It gives no evidence of broad knowledge collapse or of equivalence on all diagnostics.

### Which claims are still open?

| Existing test | What the next paper must respect |
|---|---|
| [Complete program workloads](paper/extensions/training/use.tex) | Sharing one label improves the lower of two order accuracies by 1.3–3.1 points under imposed conventions, with 4/6 joint successes. No panel establishes superiority to whole-target redraw. Visible checks are competitive. Define the absolute value **within fit** in Table 40 and signed averaging in Table 44. [All six reconcile](reviews/v4/extensions/README.md). |
| [Public GenSelect lists](paper/extensions/training/lists.tex) | Of 753 ties in 2,048 lists, the chosen token actually changes on 364–367 per fit. Logged minus Draw on G is +0.52 [−4.53, +5.47] for OLMo and +0.57 [−6.04, +6.20] for Qwen. Restore versus Whole is unresolved too. Artificial extremes show susceptibility. Equivalence at natural exposure remains untested. |
| [Fixed-reply reversal](paper/extensions/README.md) | The joint primary test failed. On 640 selected single-pass lists where the teacher chose correctly, the released-order gains are +3.23 pp Qwen and +0.83 OLMo, with retrospective emphasis and OLMo below base. On 256 other items the interaction is 26.17/30.47 points larger on full lists than reduced pairs while extreme-order mean accuracy **falls** 4.36/3.65 points. Reversal, independent display redraw and changing the chosen answer are three different treatments. |
| [Earlier judge forecast](prereg/v4_judge_forecast.md) and [teaching study](paper/relay/README.md) | Forecast MAE of 2.58 versus 4.47 pp covers 24 cells with four additional judges on familiar tasks. The [separate two-generation experiment](reviews/v4/relay/AFTER_REVIEW.md) changed 1,370/4,608 paired single-success acceptances. Our audit finds 1,248 aligned with the earlier lettering effect versus 122 opposed. Both channels were already manipulated. Their stronger joint ordering test failed. We still need transport to ordinary collection and predictions of consequential errors. |

## The decisive experiment

**Proposed question for the next title, if supported** · *Can Verification Teach the Wrong Lesson?*

An oral talk can already open with two correct programs, opposite future mistakes and a one-token intervention. An outstanding version would change the order in which researchers collect, verify and present data. It needs a natural source, a prospective prediction that could fail, and a consequential intervention. Here is how to decide whether that paper exists.

### 1. Observe the collector before training

- [ ] Build a new collection on ordinary math and code problems. Use disjoint training stems, for example MATH training and eligible APPS training problems after removing all prior campaign questions and near duplicates. Evaluate on reserved academic cohorts such as MATH-500 and CodeContests, with BigCodeBench or a dated LiveCodeBench partition as independent code transfer if eligible. Check overlap with every prior use, public examples, templates, solver development data and evaluation keys before calling anything untouched. Replace exposed cohorts before inspecting outcomes. Keep BIRD and Spider as structured execution checks.
- [ ] Use a fixed proposal budget, two independent candidates first and a separate longer-list replication. Assign display order independently of source and quality. Pick teachers by a declared capability and cost rule on separate development data. Preserve insensitive judges. Retain all attempts including rejections, duplicates, malformed outputs, timeouts and zero-pass lists. The teacher picks without hidden tests. Verify the chosen answer and retain one passing reply. Grade alternatives offline. The teacher never gets a second attempt in the training stream. Run both displays on a random diagnostic subset only.
- [ ] Keep a public anchor in [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning). Its retained lists here already require a successful teacher choice. Their first-slot skew cannot establish the original order was randomized. Separately compare a selector rewarded for any correct index, following the distinction in [Learning Generative Selection for Best-of-N](https://arxiv.org/pdf/2602.02143). Our experiment trains a writer on one verified reply. Each objective requires its own evidence.
- [ ] Quantify headroom on development data against the best single proposer selected on development, the base writer, visible-test fallback, solver priority, an independent verifier and majority where applicable. Report candidate coverage as a selector ceiling. Screen for strong candidate use and enough disagreements before paying for fits. Keep saturated settings as boundaries.

**Identification.** For a pair with exactly one pass, let Z be +1 if the success appears first, −1 otherwise. Let A indicate that the teacher’s choice passes. With a fair initial coin, the expected signed contribution ZA on that question is half the difference in acceptance probabilities across the two orders. A deterministic verifier can be perfectly consistent throughout. The selection and retention process creates the association.

Record **S₁ = Σ ZA / N** over singles, using all N incoming problems as denominator. For ties record **S₂ = Σ A × position(chosen) / N**, first +1 and last −1. Also report both per accepted row and rates after truncation or batching. On longer lists separate location of the passing set from preference within that set by subtracting the mean position of the passers. Track distinct successor tokens at each visited branch. Uniformly changing the chosen index can leave the label unchanged. A fixed-reply redraw has zero expected signed position association for each retained example if exchangeable orders render valid prompts. It leaves the composition of accepted examples intact. Log the rejected cases to study that remaining selection effect.

### 2. Separate the source of a preference from the source of preventable errors

Use ordinary whole-reply likelihood and the observed frequency of single and multiple successes. No tie enrichment or artificial label weights in the main comparison. Train matched Qwen3-8B and OLMo 3 7B students with paired seeds. Add an independent family such as Mistral or Gemma and a replicated larger writer once the pilot establishes headroom. Include a matched full-fine-tuning check where feasible. Reserve a teacher family and problem cohort that played no role in choosing the forecast.

| Arm | One success | Several successes | Interpretation |
|---|---|---|---|
| Logged | Original | Original | Ordinary collector |
| Singles | Fresh | Original | Break the position signal left by filtering |
| Ties | Original | Fresh | Break the position signal associated with the chosen valid target |
| Both | Fresh | Fresh | Independent training order without needing alternative grades |

A fresh order is an independent draw that can equal the original. Reuse the same coin wherever a row is redrawn. Match accepted questions, exact target bytes, initialization, minibatches, truncation and loss normalization. Validate references such as “option 2” under every order. Design position-independent reply formats before collection. Price the extra grading needed for selective policies.

**Discriminating controls.** Include a sham that moves as many comparable displays while preserving the signed association, a second Logged fit for retraining noise, uniform whole-target redraw, and a credible selector or verifier at comparable inference cost. After a positive result, test a dose curve by keeping a fixed fraction of logged displays. To claim localization in the natural pipeline, restore only the original branch label in an otherwise altered history, compare with a high-loss later label at matched update magnitude, and report how much of the original update remains. Include a manipulation check on changed tokens. A nearly extinguished update cannot resolve unique efficacy.

### 3. Predict the benefit before opening the new student results

- [ ] Fit one simple forecasting rule on development collections. Start with S₁ and S₂ separately, add the writer’s frozen order response and content margin, then test whether branch visitation improves predictions. Forecast the direction and size of the order-gap change, candidate identity or neither, and which policy yields the fewest expected errors. Preserve a version using logs alone. If new proposal grades or frozen writer calls are required, price and name that information.
- [ ] Freeze code, splits, teachers, verifier, seeds, checkpoint rule, temperatures, predictions and policy decisions before fitting the held-out students. Separately hold out collectors, domains and families. Include near-zero cases. A successful sign on one large contrast is insufficient.
- [ ] Compare with zero change, simple signed target counts, teacher pass rate, solver strength, task and list size, base position bias, and direct small-sample evaluation at matched cost. Score forecasts on all rows using a proper probability score for transitions and absolute error for aggregate changes. Report policy regret against the best arm, calibration and evaluation cost. Compare to always keeping Logged and always redrawing Both. A statistic invariant across arms supplies a useful negative control and a weak competitive benchmark.

**Primary utility comparison.** On the prespecified original test display, one observation per incoming evaluation problem, measure

> Δ = (errors corrected − new errors) / all evaluation problems.

Count every success configuration and all failures. Compare Singles with Logged and Both using paired, multiplicity-adjusted inference. Report Ties and the full factorial interaction. Also compare the frozen policy to the strongest practical baseline. Report each direction of change, absolute accuracy, per-order and worst-order accuracy, unaided performance, cost and uncertainty. Separately estimate order dependence over **all** one-pass conflicts using both displays. Never condition the primary test on student disagreement, exact copying, solo success or teacher acceptance. Ordering sensitivity and the net error rate answer different questions.

**What would be surprising?** In collections where the observed tie excess dominates, redrawing Ties alone may reduce the order gap more than redrawing Singles alone, while Singles prevents more net errors per incoming problem. A single-success display is informative about correctness. A tie can teach a positional choice without distinguishing good from bad. Test whether shuffling changes discrimination between passing and failing proposals or simply changes willingness to follow one. If this account is right, improvements should concentrate where content can resolve a conflict. Cross content difficulty with position using blind per-candidate verification and grade-preserving permutations. If the separation disappears, report that result. Do not select the best subgroup afterward.

### 4. Decide what to advance

1. **Pilot on ICE.** Parallelize independent collection and verification in math and code on H100/H200. Use development-only pilots for precision and cost. Run the four arms × two student families × three paired seeds in one domain first (24 fits). Use measured variation across independent collections, questions and fits to set the confirmation budget. Lock practical precision relative to the cost and performance of the strongest alternative before opening the reserve. Keep all seeds paired, cluster related tasks or databases, and show sensitivity to dropping a fit. Do not count repeated questions as independent evidence.
2. **Advance the collection claim** if the measured exposure survives randomization checks, predicts transfer beyond accessible baselines and supports an improvement in original-display utility across independent collections. Require evidence that singles matter before claiming a role for verification filtering. If only ties matter, lead with valid-target choice. If a forecast works but a simpler policy wins, retain the explanation and recommend the simpler policy.
3. **Switch the main bet** if ordinary effects cancel, the operational comparison only trades one error for another, or success requires selecting a sensitive judge. A narrow interval near zero establishes a boundary. A wide interval is inconclusive. Avoid rescuing the claim by enriching ties or promoting a secondary display.

## Independent route if natural exposure is weak

**Can the same distribution of correct solutions predictably change which wrong answer a writer generates when we change only how the solutions are expressed?** This would be a paper about autoregressive learning and decoding. The [heading construction](paper/branch/heading.tex) is a starting point.

Give three valid solutions masses 0.40, 0.35 and 0.25. When the latter two share a prefix, an ideal greedy learner enters the 0.60 branch and chooses the 0.35 solution. Regroup the 0.40 and 0.25 solutions and it chooses 0.40. Exact ancestral sampling from the target law preserves all three frequencies. That calculation is elementary. The scientific challenge is predicting **actual error curves on new conflicts** under unfamiliar, meaning-preserving representations, including where that idealization fails.

- [ ] Freeze predictions for several unseen mass distributions and prefix structures. Counterbalance surface length, lexical cues, tokenizer, position and solution identity. Compare greedy, genuine sampling and complete-reply scoring on the same fits. Measure probability outside the proposed set and vary training exposure. Benchmark against simple frequency, position and continuation-loss predictors.
- [ ] Build a serious test of generalization across code and math. Use executable repairs requiring complementary fragments and checked intermediate values whose combination produces a result absent from both proposals. Establish on development data that the model can perform the operation with correct ingredients. Assign credit at an early branch and independently at a later genuine choice. Grade new errors, fragment provenance, unaided performance and performance on intact proposals. Keep a copy-permitted control. Include every eligible case regardless of generated text.
- [ ] Promote this route if the theory predicts previously unseen reversals, magnitudes and failures across tasks and writers beyond those controls. If it works only for fixed heading templates, keep it as a clear counterexample in D. Neither equal answer counts nor a tendency to prefer a branch establishes knowledge collapse. A claim about homogenization needs repeated generations, changes in valid-solution diversity at fixed quality, and recovery tests with and without the original interface.

## Eight-page revision and release checklist

| Main pages | What the reader should see |
|---|---|
| 1 | One real error pair, the two correct training targets, the outcome we can predict and the central question. Use D’s current title until a different discovery is established. |
| 2–3 | Shared prefix, matched weights, one 2×2 table, absolute accuracy and transfer to new proposers. Restore the inference demonstration with symmetric incidence and conditional rates side by side. |
| 4 | One computed error and operand change, the direct-answer boundary, then the verified teaching comparison. Label the matched and naturally filtered cohorts separately. |
| 5–6 | Collector diagram including rejected rows, exposure and frozen forecasts. Show the public result with its failed primary comparison. Use the two strongest pages for independent collection evidence or the tested alternative theory. |
| 7 | Corrections versus regressions on the full workload, cost, strongest fallback and the outcome that limits the claim. Preserve the most informative negative control. |
| 8 | Prior work, what a lab should log or do differently, boundaries and limitations. Check the actual venue layout before freezing. |

- [ ] Preserve D and the earlier submissions byte for byte. Create the next manuscript separately. Remove repeated definitions and move secondary panels to linked appendices. Make every primary denominator, selection rule, interval and fit count visible. Use descriptive titles for the experiments.
- [ ] Release a small reproducible audit with an example, attempt-level schema, signed exposure, branch changes, paired gains and losses, second-fit noise, assertions for unchanged replies and a baseline report. Provide anonymous aggregate records where raw releases are restricted. Rebuild from a clean checkout.
- [ ] Freeze the new PDF and supplement. Request fresh independent first reads from Claude Opus 5.5 High and Codex with no prior scores, strategy notes, target rating or author response. Archive the packets and failures. Use the scores to check communication and strength. Judge the science by whether independent evidence changes what someone can predict or do.

**Decision at lock.** Submit the strongest supported version of D. The decisive advance would let a researcher inspect a new verified collection, predict which mistakes the student will make, and choose a training display that prevents more mistakes than it introduces. If that fails, the controlled learning and decoding experiments still support a compelling paper on their own terms.
