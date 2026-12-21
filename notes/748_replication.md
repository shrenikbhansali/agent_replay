# Does dependence on the rehearsal interface repeat?

20 December 2026, 22:32 UTC · [Plan](745_pre.md) · [Seed 17745](748_first.md) · [Assessment repairs](748_checks.md) · [Main estimates](../results/program/748/olmo7/123_AO/effects.csv) · [Separate recount](../results/program/766/olmo7/123/means.csv)

The three planned 7B initializations agree to within 0.22 points for list access and 0.02 for order. The choice of which skills rehearse with which display matters much more than these adapter seeds. Both experiments have the same 36 earlier tools, 833 disjoint assessment requests, one training curriculum and three complementary assignments. Each of the 42 fits uses the same 66,834 target tokens. The two display interventions have different input costs.

| Display contrast | Matched | Conflicting | Balanced | Difference [paired 95% interval] | Positive pairs | Positive tools |
|---|---:|---:|---:|---:|---:|---:|
| Complete list or no list | 55.36 | 26.38 | 53.74 | +28.99 [19.71, 37.99] | 15/18 | 29/36 |
| Alphabetical or reverse | 54.87 | 39.80 | 52.76 | +15.08 [9.01, 21.54] | 16/18 | 27/36 |

| Contrast | Seed | Assignment 1 | Assignment 2 | Assignment 3 | Mean |
|---|---:|---:|---:|---:|---:|
| Access | 17745 | 31.04 | 25.91 | 29.63 | 28.86 |
| Access | 27745 | 31.54 | 25.93 | 29.63 | 29.03 |
| Access | 37745 | 30.73 | 27.14 | 29.34 | 29.07 |
| Order | 17745 | 18.81 | 11.23 | 15.16 | 15.07 |
| Order | 27745 | 19.68 | 10.76 | 14.81 | 15.08 |
| Order | 37745 | 18.75 | 11.46 | 15.05 | 15.08 |

Each cell is a difference in exact-call percentages, averaged over requests within API, then APIs equally. Paired intervals resample the 18 pairs within introduction cohort. The estimates across assignments and seeds share questions, labels, pairings and demonstrations. **The reported gap is not a routing improvement.** It uses the correct skill after both responses are collected.

On the 176 requests lacking a repeated answer and requiring nonempty arguments, access yields 28.41% versus 11.16%, order 27.64% versus 16.06%. The balanced controls give 28.43% and 26.85%. The subset covers 24 APIs. For order over all 833 questions the gap in correct tool alone is 26.32 points [16.16, 37.26], in arguments 10.42 [5.30, 16.21], and in well-formedness −0.04 [−0.33, 0.19]. The difference in exact-call effects between access and order is 13.91 [7.36, 20.86]. Swapping the whole order still moves the target. [A stricter experiment](768_pre.md) moves four other tools only.

## Verification

[Recount 766](../src/recount766.py) recovers treatment from each batch trace, verifies balanced introductions, reversals, prompts and costs, uses the same call parser and independently reconstructs the paired contrast without the stored assignment key. Omitting one tool at a time leaves 27.08–30.15 points on access and 13.57–15.63 on order. [Cost ledger](../results/program/766/olmo7/123/costs.csv). Across all 21 order fits the input count is 1,580,750 and the padded count 1,680,380. Across access fits input is 976,718 and padding varies. The 1B results in the earlier note remain one adapter initialization. The [model family extensions](745_pre.md) use one initialization each. No results here involve an official evaluation split.
