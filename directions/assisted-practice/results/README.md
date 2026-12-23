# Which decisions should an agent practice without help?

**23 December 2026 · Development evidence.** [Interactive ALFWorld results](explore.html) · [Every evaluated policy](runs.md) · [Reproduction](../experiments/README.md) · [Research rationale](../README.md) · [Next experiments](../NEXT.md).

**Lead with when to display help during practice.** An agent can collect better demonstrations using a location memory. A student trained on those successful actions can learn to work alone, depend on the hint, or do both reasonably well. On ALFWorld we changed which actions were practiced with the hint visible while keeping the number of hints fixed. OLMo's unaided success ranged from **38.6% to 87.5%** averaged over three training seeds. With the hint restored, the same three strategies all exceeded 91%. Phi showed a smaller difference. The evidence establishes a large interaction in this task. It leaves open how much the placement rule generalizes and whether it beats simply omitting every hint.

## 1 · Did an effective memory produce poorer demonstrations?

The initial [prior work proposal](../../PRIOR_WORK_FOR_NEXT_WAVE.md) suggested a possible tradeoff. A better helper might solve more problems while skipping the search that the next learner needs to practice. That prediction did poorly in the first [collection experiment](../../../notes/1153_results.md).

An ALFWorld script changed only how it ranked unexplored locations. The memory counts where objects were picked up in 112 earlier successful games. It improved success from 227 to 237 of 240 over a fixed hash order, while mean commands fell from 20.00 to 10.81 with failures charged 50. A hand-written prior already achieved 233 wins at 13.18 commands. These costs exclude acquiring the memory.

The three scripts solved 222 tasks in common. Train on eight commands per common task, without displaying the search hint. Score the resulting students on a separate 120-game development panel with free text and a limit of 50 commands. All reported ALFWorld model scores use simulator goal completion.

| Learner | Original weights | Hash demonstrations | Empirical memory demonstrations | Authored prior demonstrations |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 0 | 73 | 107 | 102 |
| Granite 3.3 8B | 3 | 73 | 110 | 111 |
| Phi-4 14B | 14 | 82 | 116 | 113 |
| Mistral Small 24B | 58 | 93 | 114 | 114 |

All four students benefited relative to hash. The authored prior is competitive. Collection changes the actions and histories themselves. This comparison estimates teaching value on common successes only. The collector is scripted and the full incoming stream has yet to be evaluated for student learning.

## 2 · Keeping those successful actions identical, what should the student see?

The [matched comparison](../../../notes/1154_pre.md) holds the empirical memory trajectories, all 1,776 supervised labels, order, per-example credit, initialization and 222 rank-8 LoRA updates fixed within each model and seed. One student never sees the suggestion during training. The other sees it on every example. At deployment we switch the hint on or off for the **same adapter**. It suggests an unchecked location based on the public goal, history and frozen counts. The model selects and executes its own command. This changes prompt length and can change what history fits. No correct test destination is supplied.

Each pair is **never shown / always shown** during practice. The gap is the unaided advantage of never showing it. Intervals resample 46 rooms, paired across students, conditional on one training seed. The final column shows the same gap after removing 15 games sharing a scenario directory with the earlier memory bank.

| Learner | No hint at deployment | With hint | Unaided gap in points (95% interval) | Gap on 105 |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 107 / 68 | 98 / 114 | +32.50 (22.03, 41.94) | +35.24 |
| Granite 3.3 8B | 110 / 65 | 104 / 114 | +37.50 (27.69, 46.88) | +37.14 |
| Gemma 4 12B IT | 114 / 86 | 116 / 117 | +23.33 (13.64, 32.81) | +24.76 |
| Phi-4 14B | 116 / 82 | 116 / 115 | +28.33 (20.80, 35.92) | +28.57 |
| Mistral Small 24B | 114 / 103 | 117 / 115 | +9.17 (3.57, 15.13) | +9.52 |
| OLMo 3 7B, second seed | 110 / 52 | 109 / 114 | +48.33 (39.37, 56.67) | +49.52 |

In the first OLMo pair, turning on memory costs the independently trained student nine games and gains the assisted student 46. That is a 45.83-point difference in the value of the same memory. On Granite the difference is also 45.83 points. Both reverse the ranking with assistance. The assisted comparisons are close on Gemma, Phi and Mistral. The Mistral tokenizer emitted a legacy regex warning. Retest with a corrected tokenizer before using it in a submission.

## 3 · Four hints per eight examples in every game

The [placement study](../../../notes/1160_pre.md) gives all students exactly 888 hints. For 670 sampled search decisions, the memory suggestion names the demonstrated destination. **Withhold first** preferentially hides the hint on matches. **Show first** preferentially reveals it on matches. The names refer to priority when assigning the budget, independent of time in the trajectory. Random uses a shuffled half of each episode. All use the same randomized tie order. Only the offline assignment consults the target. Each student practices all 1,776 answers.

Every pair below is **unaided / assisted** at deployment, in wins out of 120.

| Fit | Withhold first | Random | Show first |
|---|---:|---:|---:|
| OLMo 115401 | 107 / 110 | 91 / 114 | 42 / 112 |
| OLMo 115402 | 101 / 112 | 93 / 114 | 46 / 110 |
| OLMo 115403 | 107 / 112 | 98 / 112 | 51 / 109 |
| Phi 115401 | 114 / 117 | 112 / 117 | 104 / 116 |

[Exposure checks](../../../results/program/1160/placement_wave1.json) · [Deployment and sensitivity estimates](../../../results/program/1160/deployment_wave1.json). Over three OLMo seeds withholding beat random unaided by **9.17 points** (3.27, 15.73) and the opposite placement by **48.89** (37.50, 58.74). These exploratory intervals resample both seeds and rooms 10,000 times, preserving matched games. Three seeds cannot characterize the training distribution well. All seeds use the same games.

The matched hint counts are 62, 339 and 608 of the 670 on the first seed. The totals on random placement change to 337 and 332 on the others. Quantile sampling repeats short trajectories. There are 1,535 distinct supervised positions. On the first seed 83, 131 and 73 positions appear in both views. Labels and update counts match. The OLMo input totals were [1,043,850](../../../results/program/1154/7902625/bill.json), [1,043,872](../../../results/program/1154/7902562/bill.json) and [1,043,873](../../../results/program/1154/7902627/bill.json) tokens respectively. Individual prompt lengths, padding and the distribution of actions seen with hints differ.

**What a builder gains.** Let the two deployment settings occur equally often. The lower score is the smaller of the two mean success rates across fits. It describes a choice between these two settings, without a shift within a game. Values below are percentage-point differences for preferential withholding, with joint seed and room intervals.

| Comparison | No hint | With hint | Equal mix | Lower score |
|---|---:|---:|---:|---:|
| OLMo vs random, three seeds | +9.17 (3.27, 15.73) | −1.67 (−6.20, 3.23) | +3.75 (0.60, 6.90) | +9.17 (3.25, 15.69) |
| OLMo vs never showing hints, two shared seeds | −3.75 (−10.71, 2.19) | +6.25 (0.00, 15.32) | +1.25 (−4.37, 7.97) | +0.42 (−9.48, 12.61) |
| Phi vs random, one seed | +1.67 (−1.71, 4.72) | 0.00 (0.00, 0.00) | +0.83 (−0.85, 2.36) | +1.67 (−1.71, 4.67) |

On the 105-game sensitivity panel the OLMo advantage over random is +8.57 points unaided (2.13, 16.67) and +3.97 in the equal mix (0.37, 7.79). Do not select a method from the contrast against preferential showing. Hiding every suggestion is a strong, simple alternative. Phi's zero-width interval describes identical assisted wins on these tasks under a single fit.

**What the experiment cannot identify.** Of 688 sampled search decisions, 670 match. Prioritizing matches nearly selects search as a class. In the first seed, 617, 342 and 77 search decisions are practiced without help. The corresponding numbers of unaided travel commands are 710, 514 and 310. A claim about the special role of correct suggestions requires a stronger control for action type, trajectory phase and repetition.

## 4 · Which explanations survived?

The [empty-message experiment](../../../notes/1163_pre.md) keeps the precise masks, including their relation to the supervised actions. It replaces every hint with the same “No suggestion.” message. First-seed OLMo obtained **107 / 104 / 106** unaided, compared with **107 / 91 / 42** with real hints. On the 105-game subset the triples were 94 / 91 / 93 and 95 / 80 / 34. All six agents opened with legal travel commands on every game. Their distinct opening commands numbered 22 / 20 / 20 and 19 / 22 / 39 respectively. A presence marker by itself did little. The control also shortens the message and removes the destination vocabulary.

The [replacement experiment](../../../notes/1161_pre.md) changes only what the always-assisted student receives at deployment. An empty message rescues one game for each learner. Suggesting any unvisited location in a fixed hash order restores much more. That alternative still names the object, tracks visits and supplies a search action. Much of the value can come from access to a search procedure.

| Always-assisted student | No message | Empty | Hash search | Empirical memory |
|---|---:|---:|---:|---:|
| OLMo | 68 | 69 | 103 | 114 |
| Phi | 82 | 83 | 113 | 115 |

### Could the first action account for the effect?

The original three schedules let the agent practice the opening unaided 240, 129 and ten times respectively. The [matched-opening follow-up](../../../notes/1164_pre.md) fixes the exact training prompts for all 244 opening presentations, including repeats. Every schedule now has 129 openings without the hint, 115 with it and four displayed hints per episode. Only later slots change. The location suggestion matches the label on 166, 339 and 498 displayed slots respectively. All scores below use unaided OLMo, seed 115401.

| Later placement | Wins by 10 | Wins by 50 | Mean cost | Off-menu commands | Distinct opening commands |
|---|---:|---:|---:|---:|---:|
| Withhold on matches first | 89 | 108 | 12.88 | 156 | 25 |
| Random | 77 | 91 | 18.09 | 412 | 22 |
| Show on matches first | 57 | 65 | 27.30 | 1,576 | 21 |

All openings were legal. Withholding and showing produced the same first command on 69 games and won 63 and 39 of those respectively. That subset depends on the models' own outputs. It illustrates divergence after an identical start. Across all 120 games, switching from showing to withholding gained 45 and lost two. The remaining gap is **35.83 points** (26.67, 44.63) with opening exposure fixed. The schedules still differ in the actions and history lengths receiving later help. [Paired openings and family outcomes](../../../results/program/1160/opening_wave1.json).

| Wins out of 20 | Examine under light | Simple placement | Clean | Cool | Heat | Place two |
|---|---:|---:|---:|---:|---:|---:|
| Withhold later | 20 | 20 | 17 | 18 | 14 | 19 |
| Random | 18 | 19 | 12 | 13 | 14 | 15 |
| Show later | 7 | 16 | 11 | 10 | 11 | 10 |

### Can the action controller repair the loss?

Under [constrained decoding](../../../notes/1157_pre.md), each token must extend an available command. The repetition guard also blocks a previously tried command at the same public observation and menu whenever alternatives remain. Neither uses a hidden goal oracle. Controllers act on the same frozen OLMo adapters and the same 120 tasks, with hints absent. Seed 115401.

| Controller | Original weights | Trained without hints | Trained with hints | Gap in wins |
|---|---:|---:|---:|---:|
| Free generation | 0 | 107 | 68 | 39 |
| Only legal commands | 0 | 108 | 73 | 35 |
| Legal plus repetition guard | 8 | 110 | 92 | 18 |

Legal commands alone leave most of the difference. Adding the repetition rule to legal decoding preserved every opening command. It recovered 19 tasks for the hint-trained agent and two for the independent one, losing none in either case. Compared with free generation, the complete guard closed 21 of the original 39 games of separation, a 17.50-point interaction (7.90, 27.42). A 15.00-point difference remained (7.46, 21.83). The rule also changes the states the model reaches. A gain from switching controllers cannot identify the specific mistake that caused an individual failure. [Paired gains, losses and contrasts](../../../results/program/1165/recovery_wave1.json).

### Does the student learn to reproduce the search rule?

The [first-move check](../../../notes/1165_pre.md) reconstructs all 120 initial observations and compares each student's first command to the three public rules at the same state. A location type groups instances such as two different drawers. Each table entry is agreement out of 120, with **never shown / always shown** during training. Seed 115401. [All checked first commands](../../../results/program/1165/agreement_wave1.json) · [Other seeds and competing rules](../../../notes/1165_results.md).

| Model | Exact memory choice, unaided | Same type, unaided | Exact choice, assisted |
|---|---:|---:|---:|
| OLMo | 37 / 16 | 67 / 23 | 96 / 120 |
| Granite | 37 / 17 | 57 / 23 | 83 / 119 |
| Gemma | 29 / 6 | 55 / 9 | 43 / 120 |
| Phi | 35 / 10 | 62 / 18 | 81 / 120 |
| Mistral | 48 / 5 | 80 / 17 | 83 / 120 |

Following the displayed suggestion is nearly universal for the always-assisted students. On swapping in the hash rule, OLMo follows it on 119 openings and Phi on all 120. The independent students often succeed with different first moves. Across the 67 starts where the empirical memory and the hand-written prior suggest different location types, unaided OLMo trained without hints matches the former 24 times and the latter 30. The corresponding Granite counts are 11 and 45. These are descriptive agreements. The memory uses arbitrary tie breaks and its first choice need not be optimal.

## 5 · Did the frozen policy carry to a different task mix?

We [recorded a forecast](../../../notes/1166_pre.md) and ran the same seed 115401 adapters on a [separate collection stream](../../../notes/1166_results.md). These 120 scenarios are disjoint from the pickup bank, teaching set and earlier probe. All 20 rooms have been represented in development. The new stream includes 50 two-object goals, up from 20. We did not refit, tune or change the memory. Each pair below is unaided / assisted.

| Learner | Never | Always | Withhold first | Random half | Show first |
|---|---:|---:|---:|---:|---:|
| OLMo | 106 / 100 | 68 / 113 | 96 / 106 | 88 / 109 | 58 / 105 |
| Phi | 117 / 117 | 82 / 118 | 117 / 118 | 115 / 118 | 104 / 114 |

The primary forecast called for at least a five-point unaided advantage over random placement on OLMo and a positive advantage averaged across the two deployment settings. The observed differences were **+6.67 points** (0.00, 12.29) and **+2.08** (−2.83, 5.93). Both point estimates met the forecast. Both intervals include zero. Phi again gained two unaided games over random. The unaided spread between opposite placement strategies was 31.67 points for OLMo and 10.83 for Phi. With the aid restored the spreads narrowed to 0.83 and 3.33 points. The smaller OLMo spread was not explained by task-family proportions alone. Reweighting the original seed's six family differences to match this mix still predicts 52.17 points.

**The simplest alternative remains difficult to beat.** Compared with never showing hints, selective withholding lost ten unaided OLMo games and gained six assisted games, for an average difference of −1.67 points (−6.88, 3.39). Phi's corresponding average advantage was +0.42 (−1.42, 2.87). A forecast about the direction of a placement effect is different from a gain over the best simple alternative.

**What a successor could learn.** With the same helper available, the two OLMo specialists solved 95 tasks in common and took identical sequences of commands on 57. Without the helper they solved 62 in common and took identical sequences on just four. For Phi, the corresponding counts are 116 and 47 with help, 81 and two without. Success frequently masks different experience. The [archive counts and command totals](../../../notes/1166_results.md#what-a-common-success-comparison-would-keep) make it possible to separate differences in coverage from differences in behavior. The [next experiment](../NEXT.md) would train a common recipient from each archive and test on 212 scenarios set aside in 36 other rooms.

## 6 · Does this carry to shopping and tools?

[WebShop previews](../../../notes/1159_results.md) improved the relative success of preview-trained students when product options remained visible. The interactions were +4.43 points for OLMo and +6.51 for Granite. Removing all previews produced small and uncertain differences under matched direct deployment. The fixed XL buyer outperformed these trained choosers.

[WebShop recommendations](../../../notes/1162_results.md) separate raw evidence from a recommendation computed entirely from text the student already sees. Advice-trained OLMo won 121 versus 146 purchases for the evidence-trained student when only the recommendation disappeared. Reinstating it yielded 153 versus 152. The corresponding interactions were **+6.77 points for OLMo, −0.78 for Granite and +0.26 for Phi**. All three advice-trained models followed the suggestion on at least 380 of 384 tasks. A buyer that simply follows it won 152. Copying alone does not diagnose what the learner can still do.

These are native executed purchases under fixed search, preview and checkout procedures. The model makes one product choice. The ALFWorld placement intervention has yet to replicate in another environment. [AppWorld](../../../results/program/1155/7901951/checked.json) has verified reference execution for 90 training and 57 development tasks. There are no AppWorld learner scores here.

## Scope and decision

All results are exploratory and come from training-source panels or reference validation. The ALFWorld study uses the existing Study 518 TextWorld implementation with the Study 516 menu correction. The 120 tasks are balanced over six families. No original confirmation, new official test or blind transfer result is claimed. CPU replay checks actions, inputs and outcomes. It does not repeat the model computations. No Qwen learner was run. That remains required alongside OLMo. The old ACL manuscripts and their existing claims remain separate.

Continue the placement question and test it prospectively under controller changes and on new experience. Keep the negative findings about poorer teachers and universal advice costs. A strong continual-learning paper would also show that practice today changes what a later agent learns from tomorrow's successes. The current work is a first learning wave and [paper outline](../drafts/outline.md).
