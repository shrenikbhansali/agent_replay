# A small early difference in replay disappears by the last release

20 December 2026 · [Fixed protocol](558_pre.md) · [Verified training](556_results.md) · [Repeated-measures analysis](../src/trend564.py) · [Means](../results/program/564/olmo7/bank1/I/UGEN/summary.csv) · [Paired differences](../results/program/564/olmo7/bank1/I/UGEN/effects.csv) · [Sensitivity](../results/program/564/olmo7/bank1/I/UGEN/sensitivity.csv) · [Receipts](../results/program/564/olmo7/bank1/I/UGEN/verified.json).

## Decision

There is evidence of improvement relative to the initial agent. **The joint replay rule does not clearly beat ordinary replay**, and it consumes more model inference to make its selection. Improvement over model-error sampling is promising but secondary. A strong paper cannot rest on that result, a selected boundary, or a static teacher left out of the comparison. The need for training on old actions depends on what external components already do. Test that dependence directly.

## Primary supervised comparison

OLMo 2 7B Instruct, interleaved stream, one initialization and one training draw. The complete variants were sealed before comparison. All used the same external demonstration histories. U rehearses uniformly, G accounts for the predictive model and the installed procedure, E uses the model alone to score training candidates and N uses fresh commands for the **weight update**. N can still use old cases in the external memory and rule fit. Teacher T generates the supervised training attempts. The frozen warm agent starts with the 531 experience. All agents are scored on the same 120 ALFWorld, 168 BabyAI and 240 WebShop training-source requests after each update, excluding them from training. Each environment receives one third of the weight.

| Six-boundary means | Warm | U | G | E | N | T |
|---|---:|---:|---:|---:|---:|---:|
| ALFWorld success (%) | 79.17 | 85.14 | 85.28 | 82.78 | 84.72 | 95.83 |
| BabyAI success (%) | 60.71 | 63.00 | 65.08 | 63.89 | 63.39 | 61.90 |
| WebShop full success (%) | 33.75 | 34.51 | 34.65 | 34.38 | 34.44 | 41.25 |
| Mean success (%) | 57.88 | 60.88 | 61.67 | 60.35 | 60.85 | 66.33 |
| Mean reward × 100 | 65.47 | 68.75 | 69.61 | 68.25 | 68.76 | 74.43 |
| Model calls per game | 5.77 | 5.07 | 5.00 | 5.23 | 4.98 | 0 |
| Actions per game | 9.82 | 9.21 | 9.04 | 9.30 | 9.11 | 7.58 |

G minus U averages **+0.79 percentage points** with a paired 95% interval [−0.18, +1.86]. G minus E is +1.32 [+0.27, +2.38]. U minus N is +0.03 [−0.83, +0.79]. G exceeds the warm system by +3.79 [+1.60, +5.99], yet trails T by 4.66 points [2.09, 7.34]. Both facts are important. T has environment-specific knowledge and no LLM calls at deployment. The stronger WebShop comparison X reaches 43.75% on this probe set, using 9.99 commands per game versus 4.01 for T.

| Release | U (%) | G (%) | E (%) | N (%) | G − U (points) |
|---:|---:|---:|---:|---:|---:|
| 1 | 59.84 | 58.53 | 57.26 | 58.10 | −1.31 |
| 2 | 59.42 | 62.60 | 59.19 | 59.72 | +3.17 |
| 3 | 58.49 | 62.26 | 60.04 | 59.56 | +3.77 |
| 4 | 62.64 | 61.96 | 62.48 | 62.36 | −0.67 |
| 5 | 61.41 | 61.33 | 61.53 | 61.29 | −0.08 |
| 6 | 63.49 | 63.33 | 61.59 | 64.09 | −0.16 |

At release six, G minus U is −0.16 [−2.26, +1.78]. Before seeing the results, the primary contrast was defined as the six-release average. Preserve that contrast.

## Which environment moves?

Across stages, ALFWorld and WebShop each contribute a within-environment difference of +0.14 points. BabyAI contributes +2.08 [0.30, 4.37] with clustering by six grid seeds, or [0.50, 3.87] when clustered by 28 levels. This is a secondary observation. WebShop under G averages 0.10 model calls and 3.90 case-based commands per game. That is little room for a change in the weights to influence behavior directly. A model can still affect which rules are fitted. Cross the components and disable retrieval before assigning a mechanism.

Intervals use 10,000 joint draws of paired observations clustered by room, grid seed and shopping query group. Multiple observations of the same game are collapsed before resampling. With grid levels as the alternative clusters, the primary interval is [−0.12, +1.73]. Various arms, environments and ablations are viewed together, so secondary intervals are descriptive. This is a single controlled history from one teacher. The 528 games are repeated probes, not 3,168 independent samples or an untouched benchmark test.

[Component interventions](565_pre.md) · [Cost controls](567_pre.md) · [Independent histories](560_pre.md) · [Changed interface](579_pre.md).

## Smaller-model sensitivity

The [1B summary](../results/program/564/olmo1/bank1/I/UG/summary.csv), [intervals](../results/program/564/olmo1/bank1/I/UG/effects.csv) and [verification](../results/program/564/olmo1/bank1/I/UG/verified.json) use the same schedules, equal domain weights and outcomes. CPU job 7848258. Across all six checkpoints U achieves 52.55% and G 52.19%, a difference of **−0.36 points [−2.11, +1.46]**. Their endpoint scores are 56.71% and 56.35%. Both have improved relative to the 48.43% initial system. G also uses 7.06 model calls per request versus 6.26 with U. G minus U by domain is −2.22 for ALFWorld, +0.99 for BabyAI and +0.14 for WebShop. All three intervals include zero.

A small increase for BabyAI occurs at both sizes, while the direction of the overall difference changes. Current evidence gives no reason to replace uniform replay with G as a general method. The [H200 practice comparison](569_results.md) also makes the cost of scoring historical decisions explicit. Development evidence here is conditional on shared demonstrations and a single order at each model size.

## Order changes the larger conclusion

20 December • [Allocation by order](547_pre.md) · [Blocked trajectories](../results/program/564/olmo7/bank1/B/UG/summary.csv) · [Reversed](../results/program/564/olmo7/bank1/R/UG/summary.csv) · [Joint analysis](../src/orders676.py) · [Averages](../results/program/676/averages.csv) · [Effects](../results/program/676/effects.csv) · [Proof](../results/program/676/checked.json)

All three schedules contain exactly the same 2,400 requests for the fixed teacher. Each stage contains the same domain mix. B takes household skills in blocks, groups the grid levels and sorts by hashed shopping query. R reverses the order of the six blocks. These conditions change all three domains together. We matched the 528 measurement requests and initial agents, averaged the six outcomes for each request and resampled the same rooms, grid seeds and query groups jointly across all policies and orders. The interval describes variation across the measurement population conditional on these runs. Curriculum and initialization are fixed effects. The level-based sensitivity is [here](../results/program/676/sensitivity.csv).

| 7B schedule | U success | G success | G minus U, points | G minus initial, points |
|---|---:|---:|---:|---:|
| Interleaved | 60.88 | 61.67 | +0.79 [−0.18, 1.86] | +3.79 [1.60, 5.99] |
| Blocked | 55.03 | 55.11 | +0.08 [−1.77, 1.98] | −2.77 [−5.68, 0.45] |
| Reverse blocked | 55.68 | 56.54 | +0.86 [−0.20, 1.94] | −1.33 [−3.59, 1.15] |
| Mean | 57.20 | 57.77 | +0.58 [−0.10, 1.31] | −0.10 [−2.33, 2.31] |

The household outcomes drive the shift. G scores 85.28%, 66.11% and 71.81%, respectively. BabyAI ranges from 64.29% to 65.08% and WebShop from 33.54% to 34.72%. Against the blocked order, interleaving gains G 6.56 points [3.91, 8.84] over the three environments. It gains U 5.86 [3.70, 7.68]. The blocked effect on the two learners is comparable. By the sixth release G wins 106, 75 and 94 on the same 120 household games. Probe coverage of a skill at a given checkpoint is different across orders even though all 2,400 intake requests match by the end. The next [intervention](677_pre.md) holds the corresponding weights fixed to see how much depends on the deployment history.

CPU jobs 7850824, 7851054 and 7851355. A slower earlier GPU allocation for the reversed uniform learner (7850271) and its dependent verifier (7850273) were superseded before grading. The successful restart was 7850467. These do not represent different draws.

