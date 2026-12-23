# 938–939 · Changing the prompt that receives credit

Development results, 22 December 2026. [Parent protocol](938_pre.md) · [interventions](939_pre.md) · [paired report](../results/program/939/all18.json) · [subgroups](../results/program/949/api18.json). CPU jobs 7879135 and 7879137. These data refine the discovery. They have no role in the existing confirmatory validation.

## What repeated

Eighteen verified acquisitions, six models and three independent seeds each. The first update has three matched branches per acquisition. Each attempted the same 384 practice calls under D, F, R, L (no aid, list, retrieved examples, both). The report verifies attempts, same successful records, targets, order, steps, inputs, target-token counts and total mass within each triplet. All three branches evaluated on 256 other requests. T credits each prompt where the proposal succeeded. I replaces the four per-record weights with the independent distribution preserving each record's two marginal aid exposures. U splits each record's weight evenly among all four prompts. The optimizer still runs all four sequences even for zero-weight presentations.

| Model | Parent | T | I | U | I − T | U − T | U − T all four | U − T any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Olmo 3 7B | 81.12 | 84.38 | 85.81 | 88.02 | 1.43 | 3.65 | 6.25 | −0.39 |
| Granite 3.3 8B | 79.17 | 85.42 | 87.37 | 88.02 | 1.95 | 2.60 | 4.95 | −1.17 |
| OLMo 2 7B | 66.54 | 76.82 | 79.56 | 81.90 | 2.73 | 5.08 | 9.90 | −1.95 |
| OLMo 2 13B | 68.88 | 78.52 | 81.64 | 83.33 | 3.12 | 4.82 | 7.81 | −2.08 |
| Olmo 3.1 32B | 86.33 | 87.11 | 88.15 | 88.28 | 1.04 | 1.17 | 3.12 | −1.17 |
| Zephyr 7B | 81.64 | 83.33 | 86.20 | 88.15 | 2.86 | 4.82 | 7.03 | −1.56 |
| Equal models | 77.28 | 82.60 | 84.79 | 86.28 | 2.19 | 3.69 | 6.51 | −1.39 |

Levels are exact D calls in percent. Contrasts are percentage points. Last two columns are the intersection and union of success across the four fixed presentations. Per-model rows are averages over training histories. The paired 95% intervals below resample all 32 tool clusters with replacement. Questions, models and histories within a tool stay together. They condition on the fitted systems and do not establish precision for new model draws.

* **Primary I − T on D** was +2.19 [0.74, 3.75]. On 162 novel nonempty calls +1.92 [0.46, 3.49] and 74 novel multi-argument calls +3.53 [1.42, 5.98]. The individual-record aid frequencies alone cannot explain this gain.
* **U − T on D** was +3.69 [0.48, 6.64]. On novel calls +2.98 [−0.93, 6.34]. On novel multi-argument calls +6.01 [2.84, 9.48]. Method correctness rose 1.63 [−1.35, 4.45] and complete key-set correctness rose 3.84 [0.48, 7.03]. Do not generalize to unseen APIs.
* **Reliability.** U − T all four +6.51 [3.86, 9.51], average +1.78 [0.04, 3.59], any −1.39 [−3.91, 0.22]. All six models have the same point-estimate signs. Gains under F, R and L alone are +1.48, +1.22, +0.76 with intervals crossing zero. A union of four fixed presentations measures coverage only over these presentations.
* **Emergence fails.** T improves D by +5.32 [3.06, 7.77]. The practice-oriented interaction drops from +9.20 at the parent to +5.45 under T, +3.01 under I and +0.23 under U. T − parent −3.76 [−5.77, −1.71]. Credit reassignment further reduces an existing dependence. This panel contradicts claims of amplification by T.

## Who gains or loses?

The [949 split](949_pre.md) was designed using the first two APIGen histories. All three histories are shown as discovery data. Calls that failed D but passed an aided presentation before updating (706 of 4,608 model-history-call rows) gain +24.86 pp on D under U compared with T. Those that passed D but failed an aided presentation (366 rows) lose 8.12 pp. These are equal-fit effects. The contrast between them is +32.98 [17.65, 43.01]. Even for the latter subgroup, all-four reliability improves by +23.19 points. The change affects which prompts work, including regressions hidden by a positive aggregate. Test on the independent dialogue stream before giving this substantial weight.

## What remains unresolved

The 32B D contrast is modest. The signs on coverage could reflect adding one more kind of mistake on rare calls. These experiments alone cannot favor U over learning from one assisted success, D-only training, a fresh prompt, a simpler dropout, or response-conditioned weights. Test the one-attempt and tighter optimizer controls. T − parent and U − parent reflect additional optimization. Only comparisons within a matched collector hold this fixed. Pretraining exposure to public tools is unknown. No script execution is implied by this exact-call metric.
