# Does an adapted agent still use new evidence?

20 December 2026, first development result. [Design](469_pre.md) · [materials](../src/board469.py) · [first lock](../results/program/469/7/seal.json) · [graded comparisons](../results/program/469/7/all.csv) · [per draw](../results/program/469/7/seeds.csv) · [cross-model test](469_replication.md).

**Result.** The same OLMo-2 7B model trained on the same 2,271 approved question–program pairs behaved very differently on a task for which memory determines the answer. With direct prompts (D), it solved both counterfactual versions in 33.33% of family–draw pairs. With topically retrieved examples during training (M), it solved both in 0 of 360. With random training examples (X), it solved both in 2 of 360. This is a test of applying a previously unseen convention across domains after adaptation on a different archive. No storage or retrieval policy was learned in this experiment.

## Why the task is diagnostic

The current request always asks for the IDs qualifying for the Harbor report. It includes the same schema for every report in a domain. The model receives three worked examples from other tables. Each set defines a different local rule. Under U, the support SQL is the sole source of the rule. For each schema, the [audit](../src/audit472.py) checks that the current prompt has exactly one unique value and the 60 equiprobable targets have distinct 32-instance result signatures. A policy that cannot see the context and has no other signal about the rule achieves at most 1/60 (1.67%) in expectation, even allowing random guesses from an arbitrary fixed distribution. Greedy generation with a fixed execution order is stateless. The bound does not apply to the explicit prompts, ordered stateful agents, or one-world scoring. Passing an instance suite is operational evidence, not proof of semantic equivalence.

The implicit task uses **teacher** examples in schemas sharing a relational structure and many column names with the target. ID and relation names must be adapted. Cross-schema pattern copying can be effective. The report label itself never appears in the training intervention. E explicitly states the intended rule, paired either with supporting examples or with examples for the opposite rule. All tasks are controlled development probes.

## One greedy attempt, percentages

| Agent | U accurate | U executable | U both readings | L accurate | E agrees | E conflicts |
|---|---:|---:|---:|---:|---:|---:|
| Base, one run | 22.08 | 46.25 | 10.83 | 24.58 | 41.67 | 33.33 |
| D | 42.64 | 81.67 | 33.33 | 47.92 | 47.08 | 42.92 |
| M | 1.25 | 51.11 | 0.00 | 4.03 | 38.89 | 37.36 |
| X | 3.75 | 56.67 | 0.56 | 8.61 | 38.75 | 38.61 |

Each adapted agent uses three paired training draws. U, L and each E condition use two members in each of 120 families and four fixed schemas. U both scores one pair per family. The support in L includes a verbal description of the foreign-domain rule. The experiment comprises 9,600 generations, evaluated over 32 worlds. The following 95% percentile ranges use paired resampling over 30 underlying patterns, conditional on the draws, tasks and wording.

* U accuracy M minus D is −41.39 points [−52.64, −30.28]. U both is −33.33 [−43.89, −23.06]. Across draws, D scores 42.08, 43.75 and 42.08 on U. M scores 1.25, 1.67 and 0.83.
* The [additional validity audit](../results/program/469/7/audit/effects.csv) splits the 41.39-point D advantage into 23.33 [16.39, 30.83] points from cases where both programs execute on every state and 18.06 [11.80, 24.72] from unequal validity. On the jointly executable 327 of 720 comparisons, D gets 54.13% and M 2.75% [rates](../results/program/469/7/audit/rates.csv). That subset is selected by both treatments. The full-denominator contributions are the useful accounting.
* The accuracy penalty for swapping an agreeing demonstration for a conflicting one on E is 4.17 [0.42, 8.47] points in D and 1.53 [0.28, 3.06] in M. Their difference, −2.64 [−6.94, 1.11], is unresolved. M changes an executable output 10.42 points less often [−15.83, −5.14] but shows **no demonstrated advantage** on conflicting requests. D's absolute score there is higher by 5.56 points [−1.39, 13.06].

## Limits and decisions

The first prediction is supported. The second, a utility tradeoff between learning from examples and resisting bad ones, remains uncertain. X shows that selection of similar examples is unnecessary for most of this failure. With M, the demonstrations in the archive are often dispensable. The observed response could come from a learned convention about the particular prompt section, a general preference for self-contained tasks, or an effect of sequence length and training compute. M and D share supervised targets and order but use different numbers of input tokens. Training with a longer prompt is a real confound. This pilot has no direct test of global in-context learning loss.

A useful intervention should predict when a history is necessary, acquire skills from newly available feedback, and protect the ability to use that history **on the next task**. It must survive prompt changes, a new model family, noncopyable skill transfer, and a baseline that simply starts with D. Prior context-awareness work already covers the generic risk. An unqualified novelty claim about that phenomenon would be untenable.


## OLMo-2 1B on the same development cases

20 December 2026, 04:11 UTC. [Scores](../results/program/469/1/all.csv) · [draws](../results/program/469/1/seeds.csv) · [overlap](../results/program/469/1/audit/effects.csv).

| Agent | U accurate | U executable | U both readings | L accurate | E agrees | E conflicts |
|---|---:|---:|---:|---:|---:|---:|
| Base | 20.83 | 46.25 | 14.17 | 11.67 | 15.83 | 13.33 |
| D | 22.22 | 74.58 | 16.11 | 11.53 | 14.72 | 10.42 |
| M | 4.31 | 79.17 | 2.50 | 1.81 | 6.11 | 4.58 |
| X | 0.56 | 85.28 | 0.00 | 0.28 | 4.72 | 4.72 |

The U gap M minus D is −17.92 [−27.08, −9.58] pp. Both implicit variants drop by 13.61 [6.11, 22.22] pp. Validity now goes in the other direction numerically, +4.58 [−1.25, 10.69]. Of the 17.92-point D advantage, 15.56 [7.92, 24.03] points come from cases where both outputs execute. The remaining 2.36 [0.83, 4.03] points come from unequal validity. On the 468/720 jointly executable cases both policies are evaluated on exactly the same subset. D gets 30.56% and M 6.62%.

M is also worse on conflicting explicit requests by 5.83 [0.42, 11.67] points. The M minus D difference in accuracy penalty from a misleading demonstration remains unresolved at −2.78 [−6.81, 0.69]. Adding verbal explanations lowers U accuracy for the small D model, while increasing it for the larger D model. There is no universal gain from elaborating a memory. The smaller model is broadly weak on full explicit requests and should remain a diagnostic. The measured validity pattern across sizes argues against explaining the effect by invalidity alone.


## Zephyr-7B-beta

20 December 2026 at 04:39 UTC. [Three draws](../results/program/473/zd/seeds.csv) · [locked outputs](../results/program/473/zd/seal.json) · [contrasts](../results/program/473/zd/all.csv) · [second scoring loop](../src/verify481.py) · [joint support](../results/program/473/zd/audit/rates.csv).

| Practice | Implicit U | Valid U | Both U | L | Explicit aligned | Explicit conflict |
|---|---:|---:|---:|---:|---:|---:|
| D | 84.72 | 99.03 | 81.94 | 62.92 | 64.86 | 51.25 |
| M | 14.17 | 98.61 | 10.56 | 6.39 | 39.72 | 35.83 |
| Base, one run | 2.08 | 6.25 | 0.83 | 2.08 | 30.42 | 18.33 |

On the very same implicit requests, M minus D is −70.56 pp [−80.83, −59.44], with success on both versions changing by −71.39 [−82.50, −58.89]. D scores 87.08, 83.33 and 83.75 across draws. M scores 18.75, 8.75 and 15.00. The second iteration using the earlier 469 evaluation matched all 6,720 strict and first-instance codes. These implementations share the underlying execution library and worlds. Among 703 jointly executable implicit draw-requests D succeeds on 601 and M on 102. Thus 499 of the net 508 additional correct cases come from jointly executable responses. This is [69.31 pp on the full denominator](../results/program/473/zd/audit/effects.csv). Validity is very low for the base checkpoint and makes that particular baseline hard to interpret.

D suffers a larger alignment to conflict drop than M, 13.61 vs 3.89 points. The difference in losses M minus D is −9.72 [−17.36, −2.64], but D is still 15.42 points more accurate under conflict [7.64, 23.75]. This is no case for deploying M to resist misleading evidence. Nor does M completely ignore the examples. Its output denotations change under the two implicit histories on 48.06% of draws versus 88.61% for D. Changing an answer can be unhelpful. The direction of the application gap replicates across training lineages on this constructed rule task. Prompt transformations [481](481_pre.md) and natural histories [480](480_pre.md) test two major remaining alternatives.
