# A change in the value of memory on dialogue arguments

20 December 2026, 23:17 UTC · [Plan](763_pre.md) · [Order one scores](../results/program/765/olmo7/1_MLBP/levels.csv) · [Paired effects](../results/program/765/olmo7/1_MLBP/effects.csv) · [Between groups](../results/program/765/olmo7/1_MLBP/changes.csv) · [Training costs](../results/program/765/olmo7/1_MLBP/fees.csv)

**First of five published service orders.** OLMo 2 7B Instruct. This is a projection onto eight services in the SGD training partition. It scores a call given dialogue history. It cannot be compared as joint goal accuracy to full dialogue state tracking. Results are exploratory because these calls were used in earlier experiments. Seven service introductions give 2,273 assessments of 520 calls in 256 distinct dialogues. Each dialogue receives equal weight within service. Average services within release and the seven releases equally.

## Learning on new services

For 400 decisions in 219 dialogues the incoming service needs a nonempty call absent from its teaching set and all earlier teaching. They occur in the seven successive arrivals. F gives signatures alone. L adds two retrieved demonstrations. B practices each example once each way.

| Mixed learner on new calls (%) | Signatures before | Examples before | Signatures after | Examples after |
|---|---:|---:|---:|---:|
| Exact call | 21.45 | 48.39 | 67.68 | 70.24 |
| Method | 90.03 | 89.81 | 97.99 | 98.33 |
| Arguments | 21.91 | 48.86 | 68.64 | 70.39 |
| Valid syntax and payload | 96.48 | 100.00 | 99.77 | 99.55 |

The benefit of examples falls by 24.37 points [18.02, 30.84] on incoming calls and 2.54 [−0.21, 5.54] on earlier ones with the same novelty criterion. The difference is 21.83 [14.78, 28.87]. The large change here involves the **arguments**. The agent can often name the right service operation before learning. The full earlier and incoming panels give 2.70 and 22.40 points.

## Does the alignment intervention carry over?

Policies L and P see 1,181,460 input tokens in exactly the same batches. L gets the closest two demonstrations. P uses a reassignment that changes the recipients of 1,500 of 1,502 blocks. The target method is present in 1,382 slots under L and 327 under P. Complete copies fall from 64 to seven. Padding gives 1,373,017 positions for L and 1,345,714 for P. B has 922,413 input tokens and 1,130,941 positions. M, trained with signatures alone, uses 663,366 and 814,228 respectively.

| Earlier exact calls after practice (%) | F | L | Valid under F | Valid under L |
|---|---:|---:|---:|---:|
| M | 56.82 | 46.85 | 100.0 | 100.0 |
| L | 2.09 | 57.44 | 14.7 | 100.0 |
| B | 53.55 | 57.94 | 99.8 | 100.0 |
| P | 9.34 | 61.74 | 15.9 | 100.0 |

Reassigning examples changes the value of retrieval after practice on earlier calls by 2.95 points [−0.17, 6.05] in the L−P direction. This is inconclusive and much smaller than the single-update STE result. **Both always-assisted systems show severe format failures when deprived of examples.** This prevents interpreting their low F scores as evidence that they no longer know which skill to select. The analogous difference on incoming services is 13.69 points [8.85, 18.34]. These are full training histories, so they differ in more than the most recent update.

When examples stay on, P beats L by 4.30 points [1.90, 6.72] on earlier and by 2.68 points [0.56, 4.82] on all available calls after practice. This is an interesting secondary result for a fixed interface. Intervals condition on this fit and order. Keep the remaining four orders and the smaller model separate until the planned analysis.
