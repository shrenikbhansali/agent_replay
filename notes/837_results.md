# How well can an agent do just by choosing better examples to keep?

21 December 2026, 01:51 UTC · [Analysis plan](837_pre.md) · [Which records acquire value?](821_results.md) · [Source](../src/landscape837.py) · [Receipt](../results/program/837/checked.json) · [All maxima](../results/program/837/summary.csv) · [Transfer](../results/program/837/transfer.csv) · [Calibration curves](../results/program/837/curve.csv)

**There is little headroom for memory selection at the last 7B checkpoint under these constraints.** Even giving the decision maker all 800 assessment answers, the best single bank in our family gets 479 correct. Direct training and direct serving get 480. At 1B the best gets 432 versus 404. These are in-sample upper bounds for a finite search. A one-call difference is well within the variation we see from numerical changes to generation. We make no claim that direct training dominates in the population.

## What is included

At each scale, fix one of the 13 completed training histories and one of two serving rules (always read or the shared gate). Score all 262,144 equal-capacity indices per choice. There are 18 independent binary choices between fixed pairs of earlier tools, two records per retained tool, and an additional 28 records fixed in every bank. Retrieval reranks demos within the remaining index. The same 64 records serve the whole population. This leaves out many alternative banks, retrievers, gates, training algorithms, times of deployment and task mixtures. We never optimize separately per request. The best 7B configuration in hindsight used history Y3 and always read. The best 1B configuration used the mixed E5 learner and the common gate.

| Mixed E5 and common gate | 7B | 1B |
|---|---:|---:|
| Mean score across banks (%) | 54.43 | 49.75 |
| Range (%) | 50.25–57.88 | 45.38–54.00 |
| Best minus mean (pp) | 3.45 | 4.25 |
| Banks beating direct-only | 0 | 72,959 |
| Banks tying direct-only | 0 | 8,154 |
| Queries whose correctness can change | 113 / 800 | 161 / 800 |
| Correlation, archive vs assessment | .337 | .468 |
| Tied archive maximizers | 512 | 160 |
| Assessment range across these ties (%) | 54.50–57.13 | 48.88–52.00 |
| Mean across ties (%) | 55.75 | 50.58 |
| Chosen by the specified tie break (%) | 54.75 | 49.50 |

There is signal in the archive scores. For 7B, even averaging over *all* archive maximizers buys just 1.32 points over random retention. The specified choice was a point below this average. The average among maximizers chosen by 1B reaches 55.56 at 7B. Its calibration scores correlate .444 with 7B assessment scores, versus .337 when scoring the archive with 7B itself. This exploratory transfer is not a reason to choose a new rule on the same data. The correlations describe uniform probability over the index family. They do not have 262,144 independent observations.

## Why evaluating changes one pair at a time can be misleading

Project the score onto a constant and 18 independent signs under the uniform distribution. First-order terms account for 26.07% of the variance of the 7B archive objective and 50.66% of the variance of its assessment objective. Their covariance divided by the two full standard deviations is −.135. Higher-order terms account for the positive overall correlation. At 1B the corresponding proportions are 9.47% and 46.16%, with normalized covariance −.038. In contrast, summing the variance *within each request* before taking the ratio gives first-order shares of 81.76% at 7B and 83.93% at 1B. Individual requests often appear simple because one tool matters, while different requests can prefer opposite values of that bit. These are properties of exact success on this panel. They do not establish statistical independence of the underlying abilities.

CPU 7858150 reproduced all prior chosen scores, uniform means, calibration maxima and per-request first moments from the original receipts. Synthetic additive, pure interaction, constant and mixed objectives and direct mask checks passed. This retrospective audit emits aggregate bounds and correlations only. Prospective decisions remain those recorded in [820–821](821_results.md). The early deployment test in [831](831_results.md) addresses a different question in which current requests can precede training and the budget limits reads.
