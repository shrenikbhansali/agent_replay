# 1179 · The loss of independent performance also appears on larger models

[Protocol](1179_pre.md) · [Results](../results/program/1179/full.json) · [Independent checks](../src/report1179.py). Batches bx034–036, analysis 7934572.

Each checkpoint saw 1,776 identical ALFWorld actions from 222 successful games. Practice displayed the retrieved place on no decisions, every decision or four of eight sampled decisions per game. In each cell, the three counts are in that order. Each evaluation contains 120 training-source goals. Panel 1 is the initial probe and panel 2 the separate stream. Both are development evaluations.

| Model | Panel | Solo wins, never / always / half | Assisted wins, never / always / half | Solo advantage of never over always, pp | Change in that advantage from assisted to solo, pp |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 7B | 1 | 114 / 83 / 108 | 110 / 115 / 114 | 25.83 [16.38, 34.96] | 30.00 [19.13, 40.29] |
| | 2 | 116 / 82 / 106 | 114 / 118 / 116 | 28.33 [20.51, 37.82] | 31.67 [23.44, 41.12] |
| Qwen2.5 14B | 1 | 114 / 98 / 115 | 114 / 115 / 117 | 13.33 [6.82, 20.31] | 14.17 [5.94, 22.73] |
| | 2 | 118 / 99 / 116 | 117 / 119 / 119 | 15.83 [9.65, 22.31] | 17.50 [8.93, 27.73] |
| Qwen3 14B | 1 | 114 / 94 / 113 | 118 / 115 / 116 | 16.67 [9.43, 24.37] | 14.17 [7.76, 20.93] |
| | 2 | 114 / 105 / 118 | 118 / 120 / 119 | 7.50 [2.70, 12.38] | 9.17 [4.81, 14.02] |
| OLMo 3.1 32B | 1 | 111 / 102 / 112 | 113 / 114 / 113 | 7.50 [1.64, 13.93] | 8.33 [0.75, 16.94] |
| | 2 | 117 / 99 / 118 | 107 / 119 / 119 | 15.00 [9.57, 20.87] | 25.00 [17.73, 32.98] |

Every checkpoint completes more games alone after practicing without suggestions. On panel 2 OLMo 3.1 32B gives up 12 assisted wins in exchange for 18 additional solo wins. Practicing on a random half achieves 118 alone and 119 with suggestions. This simple compromise does not win every comparison. On Qwen2.5 7B it gives up ten solo wins against practicing entirely alone on the same panel.

Each 95% interval resamples whole rooms, conditional on one seed and these trained agents. The two task panels share the adapters. This is a model-size sensitivity within one benchmark. The paired contrast across the two interactive benchmarks uses a separate experiment with matched model-generated successes. No size law or inference about other model families follows from these four checkpoints.
