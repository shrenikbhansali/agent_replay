# Is it worth searching for the incumbent's mistakes?

[Protocol](389_rare_pre.md) · [Fixed-state price calculation](418_results.md) · [Pooled analysis](../src/repeat418.py) · [Retriever check](../src/use389.py) · [Retrieved examples](../results/skills/spider/learn348/teaching381/loop384/reads389.csv).

A database agent gets one verdict per training question. Suppose it wants demonstrations that solve cases its **whole previous selector** would have missed. Casting a wider net more than doubles the number of such demonstrations at 1B and increases it by 78% at 7B. We found no clear gain on new databases.

All three agents update an OLMo-2 Instruct rank-eight adapter, a retrieved collection of successful queries and the selector of one answer among three procedures. Their offer probabilities match on the same state. They can diverge after learning. Each block trains on the same budget of 128 accepted programs at 7B and 48 at 1B, with 24 or 12 positions for demonstrations. Separate continues trying alternative submissions for the benefit of the demonstration store until it fills or the block ends. Nested takes only the rescues found while collecting weight-training data. Blend fills out the latter list with other training approvals. No extra verdicts. The three assignments are paired permutations within blocks on the same tasks. Rates below are averages over the assignments.

### During 4,311 learning requests

Departures are commitments to a different outcome from the incumbent. Fixed counts successful departures. Lost counts departures that turn a correct incumbent into a failure. Stored includes fillers for Blend. The allowed program budgets, aside from the demonstration lists, are the same for all three policies. [7B totals](../results/skills/spider/learn348/teaching381/loop384/pooled418_389_7_3841_3842_3843/service.csv) · [1B totals](../results/skills/spider/learn348/teaching381/loop384/pooled418_389_1_3841_3842_3843/service.csv)

| Size | Policy | Departures | Fixed | Lost | Stored | Correct submissions |
|---|---|---:|---:|---:|---:|---:|
| 7B | Separate | 384.0 | 65.3 | 172.3 | 65.3 | 2,068.0 |
| 7B | Nested | 216.0 | 36.7 | 94.0 | 36.7 | 2,113.0 |
| 7B | Blend | 214.3 | 38.0 | 98.7 | 72.0 | 2,112.0 |
| 1B | Separate | 150.7 | 26.7 | 54.0 | 26.7 | 969.3 |
| 1B | Nested | 67.0 | 11.7 | 22.3 | 11.7 | 985.0 |
| 1B | Blend | 69.3 | 11.3 | 24.3 | 36.0 | 974.3 |

The 7B fixed-state calculation had predicted 390.7 versus 216.5 departures and 49.5 more immediate errors. The actual closed loops show 384 versus 216 and a difference of 45 correct answers. At 1B predicted excess errors were 15.4 and realized 15.7. The prediction conditions on starting states from a different agent. The comparison includes feedback on subsequent learning and its effect on future incumbents. The close aggregate counts do not imply the two histories match.

### Deployment on 1,244 other questions

Rates in percent. Reach means at least one of three generated programs is correct. Average covers all three updated generations. Other metrics are for the last generation. Input is the mean total prompt tokens for the three calls. The baseline used no judgments on these development questions. [7B stages](../results/skills/spider/learn348/teaching381/loop384/pooled418_389_7_3841_3842_3843/stages.csv) · [1B stages](../results/skills/spider/learn348/teaching381/loop384/pooled418_389_1_3841_3842_3843/stages.csv)

| Size | Policy | Per call | Reach | Vote | Selected | Average selected | Input |
|---|---|---:|---:|---:|---:|---:|---:|
| 7B | Separate | 44.26 | 58.74 | 52.47 | 54.10 | 52.58 | 737 |
| 7B | Nested | 44.56 | 59.14 | 52.20 | 54.53 | 52.69 | 737 |
| 7B | Blend | 43.82 | 58.74 | 51.50 | 53.91 | 52.25 | 733 |
| 1B | Separate | 25.26 | 35.74 | 31.86 | 33.49 | 29.86 | 684 |
| 1B | Nested | 25.88 | 36.33 | 32.45 | 33.79 | 30.09 | 693 |
| 1B | Blend | 25.36 | 35.32 | 31.81 | 33.04 | 29.63 | 687 |

After the final update, Separate minus Nested is **−0.43 points [−1.80, 0.99] at 7B** and **−0.29 [−1.15, 0.67] at 1B**. The three 7B differences are +0.64, −0.96, −0.96. At 1B they are −0.72, −0.72, +0.56. Average over generations gives −0.11 [−0.76, 0.55] and −0.23 [−0.63, 0.18]. The 95% paired intervals resample 28 databases after averaging per question. All data here are development data. Separate and Nested have no estimated positive final difference to amortize the observed extra collection cost. A positive gain remains plausible given the uncertainty.

Blend minus Nested is −0.62 [−1.77, 0.48] at 7B and −0.75 [−1.76, 0.17] at 1B. For Blend relative to Separate, Flat, Paired and Greedy the differences are −0.19, −0.43, −0.05, −0.38 at 7B and −0.46, −0.32, −0.24, +0.59 at 1B. Every corresponding interval contains zero. The higher-cost rule that learns from **every** incumbent approval beats Blend by 5.52 [3.77, 7.62] at 7B and 4.07 [2.37, 6.13] at 1B. It also trains for many more steps. [7B comparison table](../results/skills/spider/learn348/teaching381/loop384/pooled418_389_7_3841_3842_3843/dev.csv) · [1B comparison table](../results/skills/spider/learn348/teaching381/loop384/pooled418_389_1_3841_3842_3843/dev.csv)

**Was the smaller list unusable?** Across three generations each trajectory retrieves for 6,606 deployments including the next block and the repeated development tasks. At 7B every retrieval returned three eligible demonstrations. At 1B only Nested ever fell back to the illustrative one-shot prompt, 45 times over the three runs and only after the first update. The number of different items actually read in the final evaluation varied from 60 to 72 versus 32 to 43 at 7B for Separate versus Nested. At 1B the ranges were 21 to 28 and 6 to 10. A larger collection clearly changes what the model sees.

The final replay checked every historical decision, assignment, repeated training order, demonstration ID and public decoding record against the stored artifacts. The retrieval summary additionally checks the files serving the 54 deployment batches. [7B](../logs/ed-rep418p7-7810230.log) · [1B](../logs/ed-rep418p1-7810106.log) · [Usage](../logs/ed-reads389-7810274.log). The first attempt at the small usage report looked for receipts in the earlier agent's folder. The corrected path above refers to the verified 389 grades. No agent, outcome or receipt was changed.

