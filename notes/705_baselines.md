# Memory finds familiar tools and misses new ones

20 December 2026 · [Enrollment](701_pre.md) · [Scoring rules](705_pre.md) · [Implementation](../src/rank705.py) · [Source census](699_results.md)

Two retrieval methods average about 50% recall on the later-arriving requests of the eight enterprise streams. They identify different parts of the required plan. A lexical search through previously demonstrated requests has higher recall on old tools. Matching the query directly to names does much better on the new tools required by the same request.

## Later arrivals at their own stage

All 120 held-out tasks entering after the first stage include both old and newly introduced operations. We use only the [EvoHarnessBench adaptation files](https://huggingface.co/datasets/ZixuanKe/evovling_tools) and each request belongs to exactly one held-out fold. The archive contains fitting requests, including other examples from this stage where available. Each policy receives the current available names. An old name appeared on an earlier list and may or may not have been needed in a previous demonstration. Equal weighting of domains gives every domain one eighth of the final score.

| Retrieval method | Recall@10 | Old recall@10 | New recall@10 | All required in 10 | All required in 16 |
|---|---:|---:|---:|---:|---:|
| Random expectation | 23.89 | 23.89 | 23.89 | 0.06 | 0.94 |
| Frequency in archive | 46.86 | 55.83 | 7.80 | 2.50 | 6.94 |
| BM25 on names | 50.16 | 47.88 | 61.18 | 9.07 | 10.32 |
| Three neighbors in memory | 51.51 | 60.15 | 15.27 | 3.61 | 18.53 |
| Reciprocal rank fusion | 54.88 | 54.66 | 56.72 | 8.96 | 16.55 |

The neighbor list ranks each operation by the sum of query similarities of the three closest archive requests that required it, with a name-based tie break. It can return a new tool even when it has never been demonstrated. The difference between neighbors and BM25 on names is +1.35 points overall [−8.1, 11.7], +12.27 [1.7, 22.4] on old operations and **−45.91 [−61.0, −29.2]** on new ones. All eight domains have the latter sign. Equal weighting of requests gives 48.47% overall for neighbors against 50.01% on names. Under those weights, old recall is 56.36% versus 47.71% and new recall is 15.69% versus 60.49%. Resample the eight paired domains, not individual operation names or folds. Intervals are descriptive with so few clusters.

Reciprocal rank fusion improves domain-averaged recall over the name baseline by 4.72 points [0.7, 9.8]. At the ten-tool cutoff its complete coverage is almost identical to that baseline. Both cover exactly 12 out of 120 entire sets when pooling requests. The larger cutoff changes the ranking again. Report both outcomes. The highest feasible score at ten is below 100%, since 18 of these 120 tasks require more than ten operations.

## Earlier tasks after the last addition

For the 161 held-out tasks issued before the final stage, neighbors lead on both recall and complete coverage. With domain weighting, the top ten operations recall 59.77% for neighbors, 54.67% for frequency, 54.36% for fusion and 43.38% for names. Neighbors versus names is +16.39 points [5.41, 25.72]. The fraction of selected slots occupied by operations added after the request first became solvable is 7.68% for neighbors and 27.87% for names. A good system should spend these slots on newly added tools when the request actually requires them.

This shows a complementary pattern in an existing benchmark. It does not show learning in the weights or benefit to a caller in the actual simulator. A prospective method needs to identify which tools to promote without knowing the request's arrival stage, using the query and a permitted history only. A simple query-independent mixture is already a consequential control.

[Aggregate estimates](../results/program/705/7/baseline/means.csv) · [Paired differences](../results/program/705/7/baseline/effects.csv) · [Domain results](../results/program/705/7/baseline/domains.csv) · [Receipt](../results/program/705/7/baseline/verified.json). The folder 7 shares the reporting path of the model study. No language model was used by these five controls.

