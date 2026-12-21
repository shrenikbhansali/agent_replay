# What makes the update's value change?

December 17, 12:53 UTC. The [first paired comparisons](390_results.md) are on the same 1,244 development questions. We know the DMX and MCE scores of these six learned weight sets per size. Comparisons with the new procedures below are exploratory. None of their additional calls have been generated. Keep the single earlier training archive, the earlier feedback on 1,436 probe requests, the learned answer selection procedure and each of the six frozen adapters per size. Primary size 7B. Use 1B to assess whether the same account fits a smaller model.

## Controlled interventions

Each entry is three calls. D is greedy with just the question and typed schema. M is greedy with three retrieved solved cases and X greedy with three arbitrary solved cases. All examples come from other databases and from the approved prefix. Retain the exact original prompts and model outputs for D M X and C E. Compare two axes.

| First call | Sample two more at temperature 0.7 | Greedy on two cyclic shifts of the same examples | Greedy on two further sets |
|---|---|---|---|
| M | MCE | MPQ | MJK |
| X | XRS | XTW | XUV |

Rotate the three examples by one and two positions. For each of M and X, take two further triples from the same source with no database shared among the nine. Keep the original three intact. J and K use the next nearest eligible remaining examples by the original questions-only kernel, rounded to 12 decimals with ties by archive order. U and V continue the original seeded random permutation conditional on the exclusions. Within a temperature sample use the original full-vocabulary rule, matched batch seeds across the two training treatments. In all six cells the agent accesses three examples on every call. The effect of example content includes variation in their lengths. For mixed contexts also measure MX plus each of P, J, C, T, U or R. These spend the same number of calls and keep the two existing greedy memory calls. The original DMX, MCE anchor the comparison.

## Quantities

Use the procedure-specific M training minus D training effect. Primary decomposition of the difference between DMX and MCE at 7B, for reach and the submitted answer, in this order.

1. DMX minus MJK changes the sources of greedy prompts.
2. MJK minus MPQ changes which examples the extra calls read while keeping greedy decoding and the source.
3. MPQ minus MCE trades order diversity for token sampling using the same three cases.

This path is accounting. Its contributions may differ on other paths. The X cells measure how the last two contrasts depend on retrieval quality. Include XRS vs MCE and XUV vs MJK. Measure individual accuracy, redundant successes and missed available answers. Include paired comparisons with the strongest prior settings DMX and DMG. Pool all three optimization and sampling repetitions by question before database bootstrap. Show each seed and joint sensitivity for six primary differences. Report inputs, output lengths, number of distinct executable output classes, and invalid attempts. Each selector is solved anew, from the preexisting probe verdicts alone, then sealed before private evaluation. Opposite effects in absolute score and a change of relative effect are different claims. No result here selects a new held-out result for reporting.
