# Where in the wording choice do the two teachers diverge?

[Plan](1137_pre.md) · [paired input histories](../results/program/1137/locked.json) · [training code](../src/arrays1137.py) · [analysis](../src/report1137.py) · [five learners 7897927](../results/program/1137/bridge.json). Follow-up on the same evaluation and same five students as [1128](1128_pilot.md). The original 48.19-point contrast motivated these questions. This is a decomposition and a separate controlled manipulation.

## The intermediate log

Use M and O for the histories from Mistral and OLMo under the same preference rule. Each contains 512 verified responses with identical strings in identical order, chosen as pairs for 256 semantic questions. On 75 questions they choose different pairs of sentence orders. Eight are on questions with different clients and 67 on questions with the same client.

Take M's decisions on matching clients and O's on the changed clients. Both collectors have verified every exact input and response of this intermediate log B. A difference between B and O thus needs only decisions about sentence order on *matching* clients. Compare the probability of the student giving the opposite image on each group where one teacher made that error and the other solved the question. The first column is the first log minus the second, the second column uses the reverse sign, and the mean weights them equally.

| Path | M wrong (1,157) | O wrong (309) | Average | 95% conditional interval on average |
|---|---:|---:|---:|---:|
| M to O | 84.79 | 11.59 | 48.19 | [47.07, 49.30] |
| M to B, eight changes | −0.12 | −0.32 | −0.22 | [−0.43, −0.03] |
| B to O, 67 changes | 84.91 | 11.91 | 48.41 | [47.31, 49.51] |
| B to F, one whole step | 0.05 | −0.91 | −0.43 | [−0.79, −0.07] |
| B to S, ten whole steps | 55.66 | 8.87 | 32.26 | [31.21, 33.31] |
| S to O | 29.25 | 3.04 | 16.15 | [15.37, 16.90] |

**Virtually all of the effect lies on the second part of this path.** It is possible to teach the M pattern from a log made entirely of O's successful demonstrations. Selection on matching clients is consequential for this comparison. Other paths between the two histories need not give the same division.

## Same counts of sentence order combinations

In ten compatible updates B credits matching sentence orders when clients match and different orders when clients change. Reverse all four decisions in just those ten batches to make S. The first such step alone makes F. Every newly credited call is an OLMo success. The number of credits for each triple of the two client and two word-order fields remains fixed **in every update**, including all combinations of the two word orders. The four semantic questions in each update are different. The [fully crossed design](1138_pilot.md) additionally matches those counts separately per editing request.

B to S reduces student mistakes in the M group by **55.66 points [54.55, 56.76]**, with changes of 64.56, 45.46, 63.44, 90.84 and 14.00 points. Both criteria pass. The one-step effect is close to zero in this group, 0.05 [−0.43, 0.54]. On the 4,934 calls outside both teacher-disagreement groups, B to S lowers exact opposite images by 2.02 [1.68, 2.36].

| Log | Correct image | Opposite | Valid | All 32 | Equal clients correct | Changed clients correct |
|---|---:|---:|---:|---:|---:|---:|
| M | 74.71 | 22.64 | 98.08 | 0.20 | 53.33 | 96.09 |
| B | 74.63 | 22.72 | 98.12 | 0.20 | 53.08 | 96.17 |
| F | 74.87 | 22.42 | 98.11 | 0.00 | 53.53 | 96.21 |
| S | 85.73 | 11.53 | 97.99 | 20.60 | 79.15 | 92.32 |
| O | 93.27 | 4.27 | 98.23 | 59.00 | 94.83 | 91.71 |

The changes improve the matching-client cases and cost some correct responses on changed clients. The tests use 200 geographic pairs shared with the other wording studies. The error sets and exact question choices were informed by the earlier results.

