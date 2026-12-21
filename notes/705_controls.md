# Do we need to label new candidates when we revisit old requests?

20 December 2026 · [Plan](701_pre.md) · [Primary result](705_primary.md) · [7B estimates](../results/program/705/7/AMCNGPBZ/effects.csv) · [1B estimates](../results/program/705/1/AMCNGPBZ/effects.csv)

Expanding the replayed labels makes recently released tools less likely to be retrieved. That helps older requests with recorded answers and can hurt later requests with a real need for the new tools. The two measurements answer different questions. Many more labels are affected for requests whose roster grew the most.

## Test a fixed-label change and a candidate change separately

**A** replays with the original visible roster and candidate labels. **M** updates just the roster. **C** additionally scores all newly available candidates as negatives on old records. **N** and **G** are individual-candidate systems without a surrounding roster, using original and expanded labels respectively. **P** uses more examples from the current stage to fill the historical positions. **B** and **Z** use frozen weights with and without the roster. All readouts score every currently legal name. Each learned policy receives the same 762 optimizer steps. With the same requests, C supervises 68,156 decisions compared with 57,516 for M.

The following domain-weighted scores are percentages from the same split as before. In columns 2 and 3, evaluate the 161 earlier requests at the end. In columns 4 through 7, evaluate the 120 incoming requests at their own stage after learning from a disjoint set. The last column is complete-set coverage at 16. The other measures are at ten.

| Model and policy | Earlier recall | Slots for names released later | Incoming recall | Old names | New names | Complete at 16 |
|---|---:|---:|---:|---:|---:|---:|
| 7B A | 70.35 | 17.90 | 73.89 | 75.16 | 68.52 | 56.60 |
| 7B M | 72.01 | 18.00 | 74.56 | 75.62 | 70.59 | 55.98 |
| 7B C | 73.64 | 14.46 | 75.79 | 77.30 | 68.67 | 57.85 |
| 7B N | 71.54 | 17.86 | 72.92 | 74.13 | 69.09 | 40.95 |
| 7B G | 72.35 | 14.60 | 73.18 | 75.75 | 62.07 | 40.67 |
| 7B P | 68.82 | 17.90 | 72.80 | 74.18 | 68.26 | 54.52 |
| 7B B | 58.02 | 22.03 | 64.41 | 62.88 | 72.14 | 33.65 |
| 7B Z | 48.71 | 23.12 | 54.49 | 54.35 | 56.22 | 17.74 |

The strongest fixed training control C performs well. At the same supervision count and very similar packed training cost (1,159,398 for C versus 1,165,856 for P), C improves complete-set coverage of earlier requests at 16 by 10.73 points [4.23, 17.16] over P. On incoming requests this is +3.33 [−5.00, 13.40]. Removing the list also costs about 44% fewer packed scoring positions. M minus N gives only +0.47 [−0.72, 1.71] earlier recall but +15.03 [2.04, 31.14] complete coverage at sixteen on later arrivals. This latter estimate is strongly domain dependent, and C minus G in the 1B replication is +1.70 [−10.06, 16.51] on the same metric.

## A possible cost of expanding the label set

With the same request histories, C minus M changes the fraction of slots reserved for later names in earlier-request rankings by −3.54 [−4.75, −2.43] at 7B and −4.56 [−6.74, −2.39] at 1B. Earlier recall increases by +1.63 [0.35, 2.79] and +0.85 [−0.49, 2.17]. On new requests, recall of newly released tools drops by 1.92 [−4.81, 0.00] at 7B and 5.66 [−10.03, −1.28] at 1B. The 7B effect comes exclusively from customer service and HR. Treat this tradeoff as an exploratory hypothesis. Overall recall of the incoming requests increases by 1.23 [−0.09, 3.02] at 7B.

The earlier request cannot have used an unavailable tool. That fact does not tell us whether a new tool would be helpful now. In this benchmark an old recorded set is the scoring reference even after tool release. Assigning zero to all newer tools is therefore exactly correct for that label. Improving access to new tools in a real task also requires judging usefulness on current requests. The data do not show whether any rejected alternative could have solved an earlier request. A causal evaluation of that question requires execution.

The comparisons above were planned. The emphasis on the joint movement of the two scores and the resulting algorithm idea followed inspection of the results. All effects are conditional on the same eight domains and a single training seed, with no adjustment across secondary tests.
