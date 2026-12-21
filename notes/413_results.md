# The update still depends on the procedure at 13B

[Scale protocol](413_scale_pre.md) · [Smaller models](390_results.md) · [Original scores](../results/skills/spider/learn348/refresh363/reps373/scale413/repeats_13/scores.csv) · [Per-seed contrasts](../results/skills/spider/learn348/refresh363/reps373/scale413/repeats_13/perseed.csv) · [Paired intervals](../results/skills/spider/learn348/refresh363/reps373/scale413/repeats_13/all.csv) · [Simultaneous intervals](../results/skills/spider/learn348/refresh363/reps373/scale413/repeats_13/simultaneous.csv)

Three paired training and generation draws on the same 2,271 approved programs, 1,436 earlier probe decisions and 1,244 development questions. Each estimate averages the three draws for each development question. The 13B model is OLMo-2-1124-13B-Instruct. The earlier agent that collected approvals and probe decisions was 7B. Decisions for the three-call procedures were frozen before their grades were computed. The numbers in square brackets are marginal 95% intervals from resampling the 28 development databases. They condition on the observed training records and draws.

**The effect on submitted accuracy changes by −3.48 points [−4.74, −2.27] when going from repeated retrieval to three different prompts.** This interaction has the same sign in all three runs and at the other two sizes. Training with demonstrations instead of directly reduced submitted accuracy by 2.14 points in the mixed procedure [−3.72, −0.45]. The increase of 1.34 points for repeated retrieval has a wider interpretation [−0.08, 2.73]. Two draws showed a reversal. The third showed losses for both procedures. On individual calls, the mixed procedure changed by +0.03 [−1.10, 1.33] and repeated retrieval by +1.05 [−0.25, 2.27]. Higher average individual accuracy under both procedures is not a general feature of the larger model.

| Draw | Mixed reach | Repeated reach | Difference | Mixed submitted | Repeated submitted | Difference |
|---:|---:|---:|---:|---:|---:|---:|
| 4131 | −2.73 | +1.85 | −4.58 | −1.93 | +2.33 | −4.26 |
| 4132 | −2.81 | +2.65 | −5.47 | −1.93 | +2.17 | −4.10 |
| 4133 | −4.02 | −0.40 | −3.62 | −2.57 | −0.48 | −2.09 |
| Mean | −3.19 | +1.37 | −4.56 | −2.14 | +1.34 | −3.48 |

Each row reports M training minus D training, in percentage points. Reach means that at least one of the three calls returns a correct answer. Its mixed effect was −3.19 [−4.52, −1.77], repeated effect +1.37 [0.23, 2.51], and interaction −4.56 [−5.93, −3.27]. The simultaneous sign-multiplier intervals for the two interactions and the two component effects on reach give −6.21 to −2.90 for the reach interaction and −4.99 to −1.97 for submitted accuracy. The repeated effect on reach alone spans −0.04 to +2.77 under this adjustment.

### Absolute accuracy and cost

D gives the question and typed schema, G omits schema types, M adds three retrieved solved examples and X adds three arbitrary solved examples. A and B are independent sampling calls under D, C and E are sampling calls under M. The other calls use greedy decoding. D or M in the training column denotes the input accompanying the same SQL targets in the weight update. Costs are summed across calls and averaged across questions. Each sample uses temperature 0.7. Earlier decisions teach the selector separately for each configuration.

| Calls | Training | Mean call % | Reach % | Vote % | Selected % | Prompt tokens | Output tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| DMX | D | 57.86 | 69.24 | 62.51 | 64.07 | 941 | 91 |
| DMX | M | 57.89 | 66.05 | 60.37 | 61.92 | 941 | 91 |
| MCE | D | 54.14 | 66.18 | 60.05 | 61.41 | 1,075 | 95 |
| MCE | M | 55.19 | 67.55 | 61.82 | 62.75 | 1,075 | 91 |
| DMG | D | 57.54 | 70.58 | 62.65 | 64.58 | 705 | 89 |
| DMG | M | 57.52 | 68.38 | 61.33 | 63.08 | 705 | 90 |
| DAB | D | 55.06 | 68.06 | 60.83 | 62.67 | 625 | 92 |
| DAB | M | 53.54 | 67.12 | 59.91 | 61.98 | 625 | 99 |
| DCE | D | 54.47 | 69.69 | 61.36 | 63.24 | 925 | 94 |
| DCE | M | 54.94 | 69.24 | 61.87 | 63.29 | 925 | 94 |
| MAB | D | 54.73 | 70.02 | 62.03 | 64.09 | 775 | 93 |
| MAB | M | 53.79 | 68.86 | 61.23 | 63.37 | 775 | 96 |
| DMC | D | 56.01 | 69.08 | 61.60 | 63.53 | 925 | 93 |
| DMC | M | 56.32 | 68.14 | 61.07 | 62.78 | 925 | 93 |
| DMA | D | 56.48 | 69.67 | 61.90 | 63.88 | 775 | 92 |
| DMA | M | 55.66 | 67.52 | 60.37 | 62.86 | 775 | 95 |

D training with DMX beats M training with MCE by 1.31 [−0.51, 3.02]. The largest observed mean here uses D training and DMG. Repeated sampling alone does not explain the interaction. DAB shows −0.70 [−1.98, 0.62] on submitted accuracy. The [controlled prompt intervention](414_prompt_pre.md) at 7B and 1B addresses this ambiguity more directly.

### Other uses of this log

* [Estimating the interaction](416_results.md) with [the 13B decisions](../results/skills/spider/learn348/refresh363/reps373/design416/summary_13/means.csv). For the primary contrast under the same learning constraints, the optimized single verdict and offset give 0.725 points RMS measurement error and a worst case of 0.768 points. This yields 63.34% correct submissions, compared to 65.25% if always choosing the incumbent with fallbacks. Maintaining at least 75% incumbent probability on every request raises expected service to 64.39%, while RMS rises to 1.339 and worst case 1.490. These are design calculations on fixed agent outputs with access to local executions of the alternatives. They do not validate a rule trained on those same new submissions.
* [Rescue after failure to produce any runnable output](417_results.md) with [the 13B summaries](../results/skills/spider/learn348/refresh363/reps373/fallback417/results_13/summary.csv). Starting from D training and DMX, an extra greedy G only on a complete invalidity raised 64.07% to 64.74%, at 3.04 calls on average. A longer cascade using the original weights gave 65.49%, at 3.14 calls. Using the other adapter for the cascade gave 65.78%, at 3.22 calls. These averages depend on allowing more than three calls on some requests and in one case having a second trained model. The controls merit inclusion before attributing any gains to a second weight update.

### Provenance

H200 generation and training jobs in [the paired ledger](../jobs/skill_post.json). Checks and frozen grades for 4131, 4132, 4133 used 7809820, 7810554, 7810510. Pooled [7810698](../logs/ed-s41313-7810698.log) and the independent [416 and 417 applications 7810723](../logs/ed-extra413-7810723.log) passed. The inner 7 labels on some log lines are the size of the original collector. The verified manifests and training command identify the 13B learner. All three model sizes are members of one family on the same development questions, with no sealed-split claim.

