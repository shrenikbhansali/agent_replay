# Which baseline wins when the retriever improves?

21 December 2026, 01:16 UTC · [Design](807_pre.md) · [Ranker](801_results.md) · [Weaker baseline](741_results.md) · [7B model comparison](../results/program/809/olmo7/means.csv) · [1B](../results/program/809/olmo1/means.csv) · [Phase study](../src/phase824.py)

**Always practicing and serving with E5 examples sets the new reference on STE with the complete archive.** Earlier work with the lexical ranker made a switch from retrieval during rollout to direct answers after the weight update look promising. With a better retriever, E5 examples remain competitive after training. On the development distribution, the leader can perform poorly if examples become unavailable.

## Equal weight on pre-update and post-update assessments

At each of releases two through four install two records per API before the update, then assess the same requests on either side of it. The three releases receive equal weight, as do available APIs within a release, with 16 requests per API. This is 1,792 request and release pairs drawn from 800 requests. Values are percentage exact calls requiring both the method and typed arguments. The last column averages the preceding two equally. This share is an analysis choice. It does not estimate the fraction of real traffic in each phase.

| Training and serving | 7B before | 7B after | 7B mean | 1B before | 1B after | 1B mean |
|---|---:|---:|---:|---:|---:|---:|
| Direct throughout | 31.96 | 60.47 | 46.22 | 26.88 | 52.49 | 39.68 |
| Lexical examples throughout | 48.49 | 54.72 | 51.60 | 44.99 | 50.59 | 47.79 |
| Lexical practice, E5 serving | 55.54 | 58.58 | 57.06 | 52.50 | 55.24 | 53.87 |
| E5 examples throughout | 57.63 | 60.17 | **58.90** | 55.04 | 59.29 | **57.17** |
| Names and E5 throughout | 56.12 | 58.81 | 57.46 | 54.80 | 59.13 | 56.97 |
| Mixed lexical and direct, serve E5 | 52.67 | 60.05 | 56.36 | 47.32 | 52.56 | 49.94 |
| Mixed E5 and direct, serve E5 | 53.68 | 59.67 | 56.68 | 49.72 | 55.65 | 52.69 |
| Same mixed E5, switch to direct after | 53.68 | 57.60 | 55.64 | 49.72 | 48.18 | 48.95 |
| E5 specialist, then separate direct model | 57.63 | 60.47 | 59.05 | 55.04 | 52.49 | 53.76 |

Each single fit has 264 weight updates. The last row needs two fits. The specialist with examples, the same specialist with names added, and mixed practice use 939,290, 2,061,812 and 899,736 padded training positions respectively. At 7B serving averages about 187 model tokens for E5 assistance, 502 with names and 103 for a direct model. The ranker has a separate encoder. Switching after the update reduces this to about 145 tokens. Token counts alone omit ranker costs and possible latency effects.

The [7B paired estimates](../results/program/824/olmo7/effects.csv) for the E5 specialist are +7.30 points [4.89, 9.75] over always lexical, +2.22 [0.23, 4.11] over mixed E5 serving E5, and +1.43 [−0.18, 3.15] over also showing names. The separate direct adapter buys +0.15 [−1.08, 1.44]. The switch on one mixed adapter costs 3.26 [1.27, 5.24] versus the specialist. At [1B](../results/program/824/olmo1/effects.csv) the same specialist beats mixed E5 by 4.48 [1.97, 7.62]. These post-hoc policy summaries use shared 10,000 API resamples. The comparison depends on how often we ask before updating, the index being complete, and the relative cost of tokens and missing support. The [7B table](../results/program/824/olmo7/means.csv) and [1B table](../results/program/824/olmo1/means.csv) give five pre-update shares.

## What changes in the weights?

The **preselected** 7B comparison asks whether stronger demonstrations at training change the value of E5 assistance after practice on *earlier* APIs. Compare specialist RE to RW, serving the same E5 prompts and also assessing direct answers. RE obtains 2.70% direct and 54.82% assisted. RW obtains 6.57% and 54.89%. The difference of differences is +3.80 [−3.48, 13.40]. At 1B the analogous difference is +6.92 [−0.70, 16.13]. These intervals include zero. At 7B the unaided choice of method deteriorates 13.01 points [3.40, 24.79] but even assisted choice deteriorates 3.27 [0.42, 6.91]. The net effect on the need for assistance with method selection is +9.75 [−0.43, 21.55]. The corresponding difference for the mixed histories is −1.33 [−3.88, 1.12] on exact calls at 7B and +4.47 [0.53, 8.88] at 1B. We cannot infer a reliable change in dependence from upgrading the training retriever.

## Validity and scope

[Generate](../src/quality808.py) · [Check](../src/compare809.py) · [7B effects](../results/program/809/olmo7/effects.csv) · [1B effects](../results/program/809/olmo1/effects.csv). The lexical histories restored the full original series of adapters. Changed batching replicated 8,494, 8,585, 8,511 and 8,603 out of 8,748 original 7B generated sequences per history D, RW, LW and BW. At 1B these counts are 8,385, 8,501, 8,478 and 8,469. Compare within the new generation run. The 7B names-plus-examples pair used H200 for both training histories. Other comparisons used H100. These are one-fit comparisons on a single release order. STE is a tool invocation benchmark. The assistant does not receive execution feedback on these requests. The 64-record studies [811](811_pre.md) and [817](817_pre.md) pose different, stricter questions about the memory deployment.

