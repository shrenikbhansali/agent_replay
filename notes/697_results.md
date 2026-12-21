# A menu can teach the model which wrong tool to choose

20 December 2026 · [Design](696_pre.md) · [Training intervention](../src/couple696.py) · [Scoring](../src/coupled697.py) · [7B uncertainty](../results/program/697/7/123/BEHRFNA/effects.csv) · [1B uncertainty](../results/program/697/1/123/BEHRFNA/effects.csv)

The frequency of every requested routine, every visible list and every answer token can be fixed in each batch while changing their association. In the 7B model the difference between two intentionally wrong choices shifts by 28.84 points after this intervention. A balanced schedule removes most of the association. Showing the full current list works equally well on the main full-list deployment.

## Test of the mechanism

Use the same three orders of six skills, 96-record memory and 504 evaluation games in 55 rooms from the ALFWorld training source. At each stage the same optimizer batches recur across arms. Construct circular windows in order of introduction, then sort names alphabetically inside the displayed list. Each request is paired with a list containing its correct answer. B always makes this answer the first member in the **circular** order, E the last. H cycles uniformly through all offsets in a shuffled order. R samples a legal permutation independently for each replicate of a batch. [Verification](../results/program/697/7/123/BEHRFNA/fees.csv) checks identical list multisets and identical logical input counts for all four. There are 36 optimizer steps at each of the six stages. The control arms change the training interface. F shows all currently available tools. N shows none. A shows the list when the item arrived. All use the same underlying schedule.

At the end we give the model identical tasks and identical lists under all training arms. Consider the unique three-name window where the **middle** element in the circular definition is correct. Both endpoints are wrong. Compute the probability of choosing the first endpoint minus the probability of choosing the last, then halve the B minus E difference. No model sees the endpoint labels.

| Model | B chooses first | B chooses last | E chooses first | E chooses last | Half difference [95%] |
|---|---:|---:|---:|---:|---|
| 7B | 7.67 | 1.26 | 1.19 | 23.61 | +14.42 [12.75, 16.53] |
| 1B | 16.20 | 3.77 | 2.18 | 14.42 | +12.33 [10.44, 14.47] |

All entries are percentages or point differences computed before rounding. At 7B the half differences in orders one through three are +14.29, +22.62 and +6.35. At 1B they are +21.73, +10.71 and +4.56. Omitting any one routine leaves +12.58 to +16.59 at 7B, +10.79 to +14.48 at 1B. The paired room bootstrap shares draws across orders and conditions and does not estimate training-seed uncertainty. These are population shifts in preference. They need not represent a switch between the two wrong names on a particular example.

## Does the balancing scheme win?

| Policy at training | 7B exact calls with full current list | 1B exact calls with full current list |
|---|---:|---:|
| B, first | 60.71 | 55.69 |
| E, last | 54.56 | 57.08 |
| H, balance | 72.82 | 69.58 |
| R, random | 70.90 | 68.32 |
| F, full | 72.88 | 70.77 |
| N, omit | 71.23 | 66.87 |
| A, original | 33.00 | 29.63 |

At 7B, H minus R is +1.92 [0.98, 2.77] and H minus F is −0.07 [−1.91, 1.39]. At 1B these are +1.26 [0.06, 2.47] and −1.19 [−2.27, 0.00]. The top-three list from lexical retrieval covers the true skill in 94.25% of cases. Keeping all misses in the evaluation, H minus F is +0.13 [−1.06, 1.32] at 7B and −1.06 [−2.21, 0.09] at 1B. With the three lists per request that are guaranteed to contain the target, H minus F is +1.06 [0.10, 2.06] at 7B. That condition uses the reference to define eligibility and does not describe real retrieval. See all panels in the [7B](../results/program/697/7/123/BEHRFNA/summary.csv) and [1B](../results/program/697/1/123/BEHRFNA/summary.csv) tables.

The primary causal finding is useful even with the simple control competitive. The training association makes the wrong response predictable in a controlled setting. It does not establish a better method for operating a growing agent, or that the same process explains every failure on a real catalogue. The outcome here is a call match and excludes execution.
