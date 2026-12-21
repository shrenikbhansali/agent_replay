# Keep the 7B SuperNI comparison on one device type

20 December 2026. [Intervention](522_pre.md) · [implementation](../src/paired522.py) · [results](503_results.md).

The initial 7B runs mixed H100 for S/E/K and H200 for A/B/R. We stopped scoring the mixed groups. Differences arose even at the common start. The comparison of raw generations and stage-one parameters read no diagnostic labels. These were distinct runs and device groups, so the differences cannot be uniquely attributed to GPU type. They show why this comparison needed a matched rerun.

| Order | Different messages before training, of 360 | After one common stage, of 48 | Relative stage-one parameter difference | Largest absolute entry difference |
|---|---:|---:|---:|---:|
| [7](../results/program/522/compare7.json) | 1 | 9 | 0.001626 | 0.0003983 |
| [8](../results/program/522/compare8.json) | 1 | 0 | 0.00003584 | 0.00001953 |

Retain the original H200 A/B/R. Rerun six S/E/K learners, one per policy and order on H200. Both replacement comparisons passed exact agreement of the common stage-one adapter digest and all initial and common first-stage predictions before grading. The [order 7 lock](../results/program/522/503/olmo7/seal.json) and [order 8 lock](../results/program/522/503/olmo7/order8/seal.json) identify the evidence for grading. The original mixed-device outputs remain diagnostics only. Both sets of jobs count in the resource ledger.

