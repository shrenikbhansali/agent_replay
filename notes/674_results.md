# When replay quietly identifies the skill

20 December 2026 • [Before fitting](663_pre.md) · [Primary language result](675_results.md) · [Execution](../src/behave666.py) · [Estimates](../results/program/675/all/averages.csv) · [Paired contrasts](../results/program/675/all/effects.csv) · [Order counts](../results/program/675/all/counts.csv) · [Practice ledger](../results/program/675/all/practice.csv)

**The interface shown during training can reverse the apparent ranking of replay policies.** On this training-source ALFWorld adaptation, updating the displayed repertoire with each rehearsal strongly improves final performance. The opposite ordering appears if evaluation follows the incoming behavior alone. This secondary comparison was in the [plan](663_pre.md). Its magnitude and the proposed explanation emerged on these development games.

## Same requests, responses and replay positions

Within each order, the only prompt change between VA and VM is which learned routine names are displayed when the model practices older requests. VA preserves the list in force at first exposure. VM reconstructs the list from all demonstrations available now. Plain training and plain deployment use no example retrieval. Each stage adds a new callable skill. All final policies execute with the same six legal procedures and the same displayed menu. The input is a human instruction and the initial visible locations. The model binds the procedure and its two arguments. A shared robot carries out the call in the simulator, capped at 50 commands.

Each fit has 704 slots, 320 of which replay earlier requests, two passes and 176 gradients at batch size eight. Both policies see 12,826 response tokens on average across the three orders. At 7B, old and refreshed lists use 611,131 and 616,423 training input tokens on average. Refreshing costs about 0.87% extra input tokens. These policies match updates, targets and training examples. They differ in the distribution of views and in the input cost.

| 7B training and deployment | New family on arrival | All families at end | Correct skill at end | Exact call at end |
|---|---:|---:|---:|---:|
| Current examples only, 64 slots (VS) | 71.43 | 25.07 | 37.37 | 25.26 |
| Current only, fill replay slots (VP) | 74.01 | 18.12 | 24.21 | 17.53 |
| Replay with original lists (VA) | 73.41 | 27.78 | 32.80 | 24.87 |
| Replay with current lists (VM) | 71.76 | 73.28 | 95.44 | 73.88 |
| Original lists and original examples, retrieve at test (VT) | 74.40 | 51.46 | 63.16 | 50.26 |
| Current lists and current examples, retrieve at test (VL) | 71.96 | 72.82 | 93.45 | 72.69 |
| Current lists, one pass with examples, plain test (VX) | 68.25 | 70.90 | 94.51 | 70.83 |

Percentages weight games equally within each of the three common projected behavior orders. Each arrival assessment uses only 84 new requests for that behavior, giving 504 in all. There are also 504 games at the final assessment. The last 84 contribute to both readings. There are 55 familiar rooms. The exact call comparison uses the annotated goal triple, a stricter criterion than success in some games. An agent asked to put away one object sometimes succeeds with a program for putting away two. In the third order alone, 42 VA completions classified as an incorrect triple have this property. Extra actions can still satisfy a terminal condition. Keep both measures.

| Paired effect on success, percentage points | OLMo 2 7B Instruct | OLMo 2 1B Instruct |
|---|---:|---:|
| Refresh list, incoming family | −1.65 [−3.19, −0.22] | −3.24 [−4.90, −1.59] |
| Refresh list, final | **+45.50 [41.18, 50.34]** | **+47.75 [40.68, 55.81]** |
| Refresh list, final on 237 new goal combinations | +39.66 [35.26, 44.69] | +43.18 [36.74, 50.88] |
| Refresh both list and retrieved context, final (VL vs VT) | +21.36 [18.49, 24.19] | +24.80 [22.16, 27.63] |
| Retrieve at test for VA | +30.69 [27.78, 33.76] | +7.80 [5.28, 10.40] |
| Retrieve at test for VM | −3.51 [−5.86, −1.18] | −1.85 [−3.92, 0.27] |
| Train and test with retrieval versus plain refreshed replay (VL vs VM) | −0.46 [−1.89, 0.98] | +0.40 [−1.78, 2.65] |

For 1B the original and refreshed policies finish at 21.43% and 69.18%. The 7B gains are 258, 225 and 205 wins per order, each out of 504. Intervals resample rooms jointly across the three orders 10,000 times. They describe variation over these games conditional on the fitted adapters. They omit training-seed uncertainty, order sampling beyond these curricula and adjustment for the other measured comparisons. One training initialization is used. The weaker measured gain with retrieval includes a large order sensitivity. The 7B VT policy gets 310, 126 and 342 successes while VL gets 363, 363 and 375.

## Why we are investigating the tool list

On the six full-menu readouts, VA selects the newest procedure on 380, 362 and 357 requests at 7B, and on 372, 414 and 487 at 1B. The latest procedure is cleaning, cooling and heating respectively. Exactly 84 requests require it. The plain VA policy selected the right skill on all 1,512 first assessments at each scale, which by construction demand the latest skill. This makes the incoming score alone especially easy to misinterpret.

The [prompt intervention](683_pre.md) holds weights and legal actions fixed. The [training intervention](685_pre.md) leaves all names exposed and changes how irrelevant context is paired with labels. One new skill per stage makes a version unusually predictive of that skill. Many simultaneous introductions, a realistic tool or service stream and a stable-library control are important. Re-rendering the current list is a strong, simple baseline. We have no evidence here that improving on it requires a complicated policy.

The programs [train664](../src/train664.py), [held665](../src/held665.py), [behave666](../src/behave666.py) and [pooled675](../src/pooled675.py) produce these records. All underlying cases are from the training source. These are restricted text-game experiments using a projection of [CL-ALFRED](https://arxiv.org/pdf/2403.07548). They do not estimate official benchmark performance.
