# Practice changes the same model's future decisions

15 December 2026 20:33 UTC. CPU 7775790 passed all checks on 96 history forks, six additional teacher jobs and 12,939 topic rows. Cost of study 140 is 12,022 GPU seconds, 51 H100 and 51 H200 jobs, plus CPU checks and reuse of 123/125/136 caches already billed. The main branch trains a single OLMo 2 1B decoder, with the entire A stream replayed alongside all observed B decisions. One additional hypothetical case per four observed B decisions, no extra optimizer steps. Cases are created using 768 distinct requests with an observed blank default. Only the senior model's reactions to varying values, the text of the logs, and exclusions by past decisions identify the key. See the [plan](140_pair_pre.md) and [preflight correction](140_check.md).

| Intervention | A J | B D | B F | B R | B J |
|---|---|---|---|---|---|
| Unrelated | 81.8 / 84.1 | 96.1 / 95.4 | 48.3 / 37.9 | 94.4 / 93.4 | 45.9 / 35.4 |
| Blank | 81.1 / 84.4 | 96.3 / 95.8 | 79.2 / 82.3 | 80.1 / 74.9 | 63.1 / 62.2 |
| Three changes with a review | 81.0 / 83.4 | 94.8 / 95.4 | 81.8 / 84.5 | 89.1 / 87.9 | 73.6 / 76.2 |
| Without review | 81.0 / 84.6 | 95.7 / 95.7 | 81.7 / 84.3 | 87.8 / 84.8 | 72.0 / 72.5 |
| Uniform live values | 81.2 / 83.8 | 96.0 / 95.9 | 76.8 / 78.3 | 90.8 / 88.6 | 70.3 / 70.0 |
| Random distractor values | 80.9 / 84.2 | 95.1 / 95.4 | 81.2 / 82.2 | 89.3 / 89.7 | 73.5 / 75.3 |
| Confirm the usual assignment | 82.2 / 82.7 | 96.1 / 96.2 | 45.8 / 34.2 | 95.3 / 95.2 | 44.0 / 32.8 |
| Teach default on the identical lists | 79.9 / 82.8 | 96.5 / 95.6 | 2.0 / 1.2 | 95.3 / 94.9 | 1.5 / 0.9 |
| Text overlap with exclusions | 80.9 / 83.4 | 95.8 / 95.2 | 78.9 / 80.1 | 88.8 / 89.6 | 70.6 / 72.6 |
| Chance from surviving keys | 80.8 / 84.1 | 95.2 / 95.1 | 62.9 / 63.3 | 84.8 / 82.9 | 52.5 / 52.5 |
| Repeat ordinary requests | 81.3 / 82.1 | 96.2 / 96.3 | 50.0 / 36.1 | 93.9 / 93.4 | 47.2 / 33.6 |
| Copy previous probabilities | 79.0 / 82.3 | 96.0 / 95.8 | 75.9 / 80.1 | 69.9 / 60.0 | 49.0 / 44.5 |
| Two-read fallback correction | 80.9 / 83.9 | 95.9 / 95.0 | 72.3 / 80.8 | 92.4 / 90.1 | 67.4 / 73.6 |
| Correct labels on the same hypothetical inputs | 81.4 / 83.7 | 96.0 / 96.0 | 79.9 / 83.7 | 92.6 / 92.6 | 74.4 / 78.5 |
| Insert true key | 81.2 / 84.5 | 96.0 / 95.4 | 85.0 / 86.1 | 92.6 / 92.0 | 79.7 / 80.2 |
| Three times as many requests | 82.1 / 84.6 | 95.9 / 95.1 | 85.2 / 83.1 | 89.3 / 90.1 | 77.1 / 76.0 |
| Entire customer text as key | 81.8 / 83.2 | 96.4 / 95.6 | 51.6 / 40.7 | 95.0 / 94.1 | 49.4 / 38.7 |
| Supervised Mixed, privileged | 81.5 / 83.5 | 95.7 / 94.1 | 89.8 / 92.5 | 89.6 / 86.9 | 81.0 / 81.1 |

CLINC / BANKING. Percentages average three split means. All new-service primary comparisons vs Unrelated pass at the planned dataset means. J increases by +27.73 [23.05,31.54] and +40.82 [19.34,64.26] points. F gains 33.43 and 46.65. D changes −1.33 and +0.03. R declines 5.37 and 5.50 while remaining above 84. The gain in J over Blank is +10.51 [8.50,12.79] and +13.96 [10.45,17.77]. The earlier J cost from Unrelated is under a point. Failure of the prespecified advantage over overlap (+2.99 [−1.37,7.52] and +3.58 [1.27,7.32]). Against no review, +1.56 and +3.74, failing on CLINC. Against all live with random values, +3.32 and +6.18. Against three times more requests, −3.52 and +0.20. Thus the 4-point tolerance passes on both averages but misses on a CLINC split. Same-input default targets wreck correction. Do not assume that seeing more paired lists alone is useful.

The hypothesized key is correct 77.6 / 77.6% of the time. Actual live labels are correct on 80.1 / 80.8% of generated records, including cases where the true key appears in another slot by chance. The overlap key is correct 57.5 / 71.1%. The large difference in key quality on CLINC does not carry through to a large difference in J. Reusing 136's panels for the main method requires access to 9,216 / 6,912 forward prompts, averaging 754,557 / 618,759 tokens. The three-times-larger alternative uses 27,648 / 20,736 prompts. Student token counts average 2,038,552 / 2,201,466 (Mixed 1,787,232 / 1,926,569). These are logical inference costs of selecting these examples. Physical read cost for alternatives and the original complete panel pass is charged to 136 and 140. No extra deployment call. All commands logs/cl_140*_commands.txt and logs/cl_eval_commands.txt. Sources src/cl_pair*.py, tables results/cl/pair_olmo1/{runs,paired,diff,labels,topics,distill,queries,costs}.csv. Continue the already planned 141 longitudinal comparison and hold off on a larger training sweep solely for this estimator.
