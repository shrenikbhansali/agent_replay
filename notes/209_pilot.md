# Decision and likelihood access in matched service, first seed only

[Plan](209_greedy_pre.md) · [1B](../results/cl/visits/responses_olmo1_first/scores_mean.csv) · [7B](../results/cl/visits/responses_olmo7_first/scores_mean.csv). After primary training. GPU 7789045 and 7789046 collected eight sets of 1,600 greedy answers per size from the attention-only adapters of seed 101. CPU 7789024 verified the inputs and CPU 7789065 checked the calculations on successful synthetic panels. CPU 7789352 and 7789353 used all the new responses and the same blind score observations as [208](208_joint_pre.md). The parent pilot with full log scores is checked by CPU 7788938 and 7788927.

Mean number of rejected proposals per visit of 64 calls after Shuffle. The public inventory of unlinked but intact profiles is available to every row. Each model gets the same opportunities to adapt that assignment after receiving a bit of feedback. The exact anonymous optimum for this seed is 1.648. Full profile accuracy is measured without outcomes from other people in the last column.

| Evidence | 1B | 7B | 7B initial full profile (%) |
|---|---:|---:|---:|
| Implicit, exact greedy | 1.015 | 1.407 | 12.5 |
| Implicit, greedy fields | 0.717 | 1.070 | 25.0 |
| Also override probes, greedy fields | 0.696 | 1.006 | 32.5 |
| Best legal candidate | 1.135 | 1.275 | 17.5 |
| Best legal after centering | 0.212 | 0.344 | 62.5 |
| Rank legal candidates | 0.242 | 0.581 | 42.5 |
| Full scores, first probe only | 0.279 | 0.407 | 55.0 |
| Length-normalized scores | 0.101 | 0.194 | 67.5 |
| Full log scores | 0.038 | 0.174 | 67.5 |

Both the ordering over alternative answers and the differences between people can help the agent revise its memory. Even a single winner after centering has had access to likelihoods for all candidates and all people. The result is suggestive for graded evidence. It does not establish a limit for inference from hard answers or special status for full sequence log scores. This first-seed comparison was inspected during development. All six seeds and the seven-projection tests are outstanding.
