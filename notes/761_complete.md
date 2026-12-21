# The same worked examples can affect incoming and earlier skills separately

20 December 2026, 22:51 UTC · [Plan](759_pre.md) · [Initial analysis](761_results.md) · [7B complete](../results/program/761/olmo7/all/means.csv) · [1B complete](../results/program/761/olmo1/all/means.csv)

For each update in the STE sequence we copied the mixed-practice history immediately before training. A practice change can affect just one of these transitions. We evaluated the same displays as before. In addition to the earlier result, we can now ask what happens to learning a *new* tool when the agent is always given good demonstrations during its introduction.

## A change that follows the treated group

“Reassign” changes the recipient of the two nearest examples, preserving the examples, target calls and requests in every batch. Reassign within the eight new or eight earlier requests separately. All reported accuracy pairs are direct / retrieved, using identical assessments. There are 608 incoming and 1,184 earlier decisions. Results average within tool, over tools available in that age group, then equally over three transitions.

| 7B practice | Incoming exact (%) | Earlier exact (%) | All available exact (%) |
|---|---:|---:|---:|
| Nearest throughout (R) | 31.72 / 60.18 | 26.86 / 51.16 | 27.57 / 55.29 |
| Reassign earlier only (J) | 36.73 / 61.99 | 54.19 / 51.75 | 47.00 / 56.36 |
| Reassign incoming only (K) | 65.92 / 62.34 | 29.91 / 52.91 | 44.64 / 57.02 |
| Reassign both groups (P) | 66.55 / 62.17 | 54.09 / 54.49 | 59.73 / 57.97 |
| Mixed, each view once (B) | 64.17 / 63.07 | 52.35 / 54.06 | 57.43 / 58.04 |

The 7B R−K comparison changes the contribution of inference-time retrieval **32.04 points [23.05, 41.43] for incoming tools** and 1.29 [−1.81, 4.65] for earlier tools. The difference is 30.74 [21.34, 40.67]. At 1B the corresponding changes are 38.80 [28.55, 49.25] and −4.04 [−9.75, 2.09], a difference of 42.83 [30.61, 55.46]. The R−J comparison has the complementary pattern described in the [primary analysis](761_results.md). The full interaction between changing both groups is smaller. For all available skills it is +4.22 [0.54, 7.98] at 7B and −1.32 [−7.28, 3.95] at 1B. We cannot assume complete independence.

Among 1,824 incoming practice slots, the assigned two examples contain the target method in 1,338 under R and 124 under K. They supply the exact target in 606 versus 49. Every reassigned pair of demonstration IDs differs from the original. All four copies use 618,506 input tokens. Actual padded lengths range from 784,494 to 803,148. The [credit experiment](775_results.md) goes further by holding each prompt and padded shape fixed.

## What became of the examples the agent previously needed?

Condition once on a pre-update question for which retrieval succeeded and direct generation failed. This selection is shared by all copies. Count success in both views after the single update.

| Incoming sample | Before, retrieved only | Both after nearest R | Both after reassignment K | Both after mixed B |
|---|---:|---:|---:|---:|
| 7B | 169 | 43 | 158 | 158 |
| 7B with unseen nonempty calls | 21 | 5 | 18 | 18 |
| 1B | 148 | 17 | 140 | 137 |
| 1B with unseen nonempty calls | 18 | 5 | 18 | 17 |

At 7B under R, 117 of the original 169 still succeed only with examples. Under K, six do. A simpler mixed update leaves three. Equal totals do not require the same requests. In the full subset of 116 incoming unseen nonempty answers, 7B direct accuracy is 14.90% for R, 36.55% for K and 33.32% for B. The corresponding assisted values are 33.84%, 40.80% and 38.45%. The 21 cases above span three releases and concern a different population from [the last release only](743_results.md).

## Timing and budgets

| Practice | 7B direct / retrieval | 1B direct / retrieval | Logical inputs at 7B | Padded positions at 7B |
|---|---:|---:|---:|---:|
| Always direct (D) | 59.05 / 54.90 | 52.10 / 46.36 | 322,908 | 457,568 |
| Always with nearest examples (R) | 27.57 / 55.29 | 22.50 / 49.65 | 618,506 | 803,148 |
| Help incoming only (Q) | 43.43 / 53.82 | 34.25 / 49.15 | 473,428 | 778,774 |
| Help earlier only (E) | 41.57 / 54.55 | 34.66 / 45.28 | 467,986 | 780,260 |
| Reassign both (P) | 59.73 / 57.97 | 49.64 / 50.43 | 618,506 | 784,494 |
| Interleaved mixed practice (B) | 57.43 / 58.04 | 48.71 / 50.82 | 470,707 | 780,390 |
| Examples on first pass (RD) | 56.45 / 56.75 | 39.17 / 48.75 | 470,707 | 630,358 |
| Examples on second pass (DR) | 55.04 / 57.97 | 48.86 / 51.11 | 470,707 | 630,358 |

On the same logical exposures, putting retrieval first changes direct accuracy by +1.41 points [−1.54, 4.35] at 7B and −9.69 [−14.65, −5.52] at 1B versus retrieval second. The assisted differences are −1.23 [−2.89, 0.27] and −2.36 [−4.88, −0.03]. The lower of the two aggregate accuracies is highest among these rows under P at both sizes. It exceeds B by only 0.54 and 0.93 points. P reads 31% more input tokens than B. The added actual padding cost is small because B often mixes long and short prompts. DR remains a particularly relevant lower-cost comparator. We observed these choices on an exploratory panel, and have not established a robust practical advantage for P.

[7B paired contrasts](../results/program/761/olmo7/all/effects.csv) · [1B paired contrasts](../results/program/761/olmo1/all/effects.csv) · [7B switches](../results/program/761/olmo7/all/transitions.csv) · [1B switches](../results/program/761/olmo1/all/transitions.csv) · [Token use](../results/program/761/olmo7/all/fees.csv). Conditional intervals resample the same APIs within cohorts in all copies. No combination here is a chained training method or a new curriculum.
