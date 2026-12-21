# Keeping the initial runtime is a strong control

20 December 2026 · [Intervention plan](695_pre.md) · [Earlier result](680_results.md) · [Paired analysis](../src/memory706.py) · [Six deployment histories](../results/program/680/U/DR_DU_DF_OU_OR_OF/means.csv) · [Blocked and direct controls](../results/program/692/OR_OF/means.csv)

With trained 7B weights held fixed at each of six checkpoints, the unchanged combination of rules and memory gives 83.89% success on average over two blocked schedules. The fully updated agent achieves 68.19%. The unchanged runtime uses 40.7% fewer input tokens during execution. The largest contribution is from the rules. Evidence for a larger memory effect under changed rules is weaker.

## Paired task outcomes

Each condition uses the same 120 ALFWorld training-source games in 41 rooms after each update. Both blocked orders and the interleaved order use their own fitted checkpoints. Within an order and checkpoint only the agent's runtime changes. Starting memory contains 96 warm-start successes. Recent and sampled memory are computed from the allowed histories, with the same capacity. Starting rules include fallback to prior examples. The comparison does not require extra feedback during deployment.

| Rules | Memory | Mean blocked success | Final blocked success | Mean interleaved success | Blocked input tokens | Blocked model calls |
|---|---|---:|---:|---:|---:|---:|
| Updated | Most recent | 68.19 | 74.58 | 85.14 | 13,857 | 16.15 |
| Updated | Sampled | 75.28 | 87.50 | 85.00 | 11,861 | 14.13 |
| Updated | Initial | 76.46 | 86.67 | 84.72 | 11,354 | 13.64 |
| Initial | Most recent | 80.42 | 82.50 | 85.14 | 8,651 | 10.61 |
| Initial | Sampled | 83.33 | 87.50 | 85.42 | 8,290 | 10.22 |
| Initial | Initial | 83.89 | 90.83 | 84.86 | 8,215 | 10.21 |

Success is in percent. Costs average the six checkpoints within the blocked schedules. The fully updated runtime versus the initial runtime changes success by −15.69 points [−20.34, −9.79]. Using the initial rules alone with recent memory recovers 12.22 points [5.63, 17.54]. With initial memory in both cases, the initial rules still outperform updated rules by 7.43 points [3.48, 10.83]. The direct actor obtains 82.43% with 14,175 input tokens and 17.40 model calls per game. Its success difference from the initial runtime is −1.46 [−3.74, 1.51].

## The primary interaction

The question was whether replacing recent memory with a sample helps more under updated rules. It helps by 7.08 points [4.67, 9.26] with updated rules, and 2.92 [0.44, 6.11] with the initial rules. Their paired difference is **+4.17 [−0.24, 7.70]**, or +2.78 and +5.56 in the two schedules individually. The interval includes zero. The same interaction under interleaved training is −0.42 [−2.95, 1.98], leaving a blocked-minus-interleaved difference of +4.58 [0.00, 8.86]. Its lower endpoint rounds to zero and should be treated as such. With the initial memory as comparator instead of recent, the blocked interaction falls to −0.62 [−2.51, 1.28]. At the last blocked checkpoint the interactions are +7.92 [−3.06, 17.98] against recent and +4.17 [1.09, 7.92] against initial. All use 10,000 paired room draws across cases, conditions and orders. The supplementary analysis uses a separate resampling seed, accounting for small differences in interval endpoints from [the earlier table](680_results.md).

## Decision

This finding challenges any claim that always editing all three components benefits the agent. When deployment is blocked by skill, learned rules can act on a narrow recent archive. A warm, diverse initial runtime can outperform both updating strategies and match direct control with fewer model calls. Even in the paired analysis, success differences cannot identify which particular edits were responsible. The warm runtime had prior access to all six families. It cannot stand in for a frozen agent facing newly released capabilities. An effective prospective learner must earn its changes against this inexpensive baseline, pay for diagnosing the need for a change and demonstrate learning of genuinely new operations.

[Paired differences](../results/program/706/effects.csv) · [Release means](../results/program/706/means.csv) · [Additional paired controls](../results/program/692/OR_OF/effects.csv) · [Verification](../results/program/706/verified.json)

