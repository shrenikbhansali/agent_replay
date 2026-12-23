# AppWorld training archive for the program-writing experiment

This is a check on the interface and reference program coverage. No language model predictions enter the counts. All 90 training tasks and their compiled solution bodies come from AppWorld 0.1.3.post1. We used the native goal tests in a local copy of the simulated applications.

| Revision | Accepted and successful | Accepted and failed | Rejected | Complete scenarios |
|---|---:|---:|---:|---:|
| [1177](../results/program/1177/7925951/checked.json) | 47 | 1 | 42 | 15 |
| [1178](../results/program/1178/7926030/checked.json) | 74 | 4 | 12 | 24 |
| [1180](../results/program/1180/7926309/checked.json) | 84 | 0 | 6 | 28 |

The first pass covered a small subset of Python. The second added ordinary calendar operations. The last added calendar fields, a limited set of string formats and the normal per-interaction API allowance. Of the six remaining rejections, three involved attributes and three involved formatting. Rejected references stay excluded. Each accepted program was executed on its own training state after syntax validation, with both native safety checks active. The 84 successes use 62 different endpoints across the 457 documented public APIs.

Study [1181](1181_pre.md) uses these 84 training examples and 57 development requests from 19 other scenarios. The development client was built from task requests and standard supervisor contact fields with ground truth loading disabled. The model receives a text-based document selection. The complete catalog stays available to validate attempted calls. All programs, task identifiers, simulated contact data and API outputs remain local. The receipts contain source and data digests.
