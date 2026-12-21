# Read the difference, test the student

2026-12-15 19:18 UTC. Studies 131 and 133, original forecasts in 131_transport_pre and 133_anchor_pre. All scored training targets use only the actual historical stage, an earlier adapter and independently assigned action values. The oracle comparator alone receives gold intent annotations through a separate file. The instructor reads, synthetic targets and student tests are different measurement levels.

## Paired results

Percentages CLINC / BANKING. Standard OLMo 2 1B decoder, final step, no score-time help. Student updates retain the 16 new and two old demonstrations per step. Except for baselines in the first and last two rows, add the exact same six prompts per step across methods. All five is denoted by J.

| Treatment | A J | B D | B F | B R | B J |
|---|---|---|---|---|---|
| Unrelated 123 | 56.1 / 55.3 | 97.0 / 96.1 | 37.1 / 28.2 | 92.3 / 94.1 | 32.3 / 26.4 |
| Keep observed default | 34.6 / 43.9 | 96.5 / 96.1 | 5.9 / 1.3 | 94.7 / 95.6 | 3.6 / 1.1 |
| One prior answer distribution | 62.9 / 66.3 | 96.2 / 94.5 | 76.5 / 80.1 | 78.0 / 80.0 | 58.4 / 64.4 |
| Filter by change from empty | 55.5 / 52.0 | 96.8 / 96.1 | 57.1 / 54.1 | 87.7 / 87.6 | 47.6 / 44.3 |
| Three rotations | 60.8 / 60.5 | 96.7 / 95.9 | 73.5 / 75.6 | 85.3 / 84.0 | 61.0 / 62.1 |
| Three calls recover all slots | 61.9 / 59.0 | 97.3 / 96.0 | 73.9 / 74.3 | 84.9 / 82.8 | 61.1 / 59.8 |
| Two calls on actual and unanimous | 59.6 / 63.1 | 96.7 / 96.1 | 73.7 / 73.9 | 83.6 / 86.1 | 59.6 / 63.0 |
| Two calls using empty reference | 52.4 / 51.7 | 97.2 / 96.4 | 37.2 / 40.1 | 92.3 / 89.6 | 31.8 / 32.0 |
| Two calls via log ratios | 61.7 / 61.2 | 97.1 / 96.2 | 72.3 / 76.6 | 85.9 / 83.8 | 60.6 / 63.2 |
| Two hard predictions | 58.4 / 57.4 | 96.9 / 95.5 | 78.9 / 77.1 | 79.1 / 80.0 | 60.6 / 60.0 |
| True target on these same lists | 58.4 / 48.1 | 96.6 / 96.3 | 68.1 / 79.9 | 90.1 / 71.5 | 60.7 / 53.4 |
| Blank 123 | 63.4 / 65.9 | 96.3 / 96.1 | 77.7 / 75.3 | 78.8 / 78.9 | 60.5 / 59.6 |
| Mixed labels 123 | 68.9 / 67.3 | 96.6 / 94.7 | 90.6 / 89.6 | 88.9 / 88.9 | 81.5 / 81.4 |

131 forecast fails on ≥5 gain over one call, ≥5 on Blank, old guard vs Blank on BANKING, and preference over cyclic. New F vs the same historical log rises by 36.8/46.1 points while retaining ordinary and A J. 133 matches the three-call results within three points, gains 27.8/31.0 J over the empty reference, and meets its ordinary, A J and R requirements. Neither score exceeds one call or Blank by five points in either dataset. The cheap empirical controls remain credible. No winning algorithm claim. The extra oracle answers here do not form a ceiling on the test objective. They are on a different distribution of irrelevant records, actions and roles from the mixed-use supervision. A follow-up must test what situations to generate.

## Target accuracy and compatibility

Of 13,824 generated rows per dataset across all training splits, 13,805/13,803 have an available earlier donor. Of these, 2,462/3,216 genuinely require a change. Always returning y is 82.2/76.7 accurate. The raw prior has 48.6/52.6 and the two-read target 81.8/85.1. Correctness of two reads on the changing subset is 84.7/81.0 but a new student can still generalize worse than the single raw teacher. The primary three-query inversion has 82.0/84.3 target accuracy. Its reconstructed previous answer predicts the previous model's own action for an unseen assignment 91.8/93.8% of the time, mean total variation 0.081/0.068. Projection changes 63.0/68.2% of inferred slot mass vectors at the diagnostic threshold.

In the additional compatibility test 133_specification, the minimum simultaneous total variation adjustment to fit some additive reader to each two-query transcript averages 0.0088/0.0102. Nonetheless accuracy on the 5,221/4,780 pairs with distance ≤1e−8 is only 75.3/78.4. Half the distance of the signed estimate to the allowable probability simplex equals this optimal radius. Numerical check 7774450, results/cl/anchor_olmo1/{spec,calibration}.csv, 37,848 constructive witnesses and 988 independent linear programs including real teacher pairs, maximum disagreement 1.25e−16. Closed form and lower bounds in paper/continual/proof.tex. The diagnostic is a test of the observation pair. It cannot establish that the model chose the right key.

## Accounting

Mean 1,438,961 student input tokens and 58.8 seconds training per augmented student (60 jobs, 89.4 s mean total, differing GPU models). Three-block read costs mean 1,184,791 tokens and 15.5 seconds before training. Two readings require about 789,860 tokens, one about 394,930. The unanimous call cost 5.7s on average. The raw target reused the first cyclic call, so no isolated latency measurement for it. All computation, including using all alternatives, charged to the ledger. CPU algebra checks 7773883 and 7774057, teacher verifications 7774058 and 7774310, 36-student check 7774230, 60-student check 7774457. Exact commands logs/cl_*_commands.txt with src/cl_{transport,anchor}_{read,train}.py. Pinned code and predictions runs/{teacher,anchorlog,transport}_*. Pairwise effects, fidelity, targets and costs in results/cl/{transport,anchor}_olmo1. A pre-submit lane-count guard caught a stale scheduling plan for the first two-call students (133anc1). The corrected 133anc1b submitted once. No GPU or outcome failed for these stages.
