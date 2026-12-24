# The tag effect generalizes to a second SQL dataset

[Protocol](1217_pre.md) · [First Spider read](1217_spider.md) · [Data](../results/program/1217/first.json) · 24 December 2026 UTC

The student learned which of two arbitrary source tags predicts keeping a draft. At training it saw a **single** suggestion. At test we swap tags between two real suggestions while keeping their contents and order fixed. The preferred tag can be A or B, depending on the training assignment. We average both training assignments and both orders. All eight jobs from bx267–bx270, bx276, bx277, bx286 and bx287 passed independent verification. Joint analysis 7946057 uses seed 119301, 10,000 paired draws of databases and local execution. The remaining seeds, balanced and untrained controls are pending.

## When exactly one of the two proposals passes

The first two accuracy columns give the preferred tag to the incorrect and correct solver, respectively. This contrast requires answer keys. Effects and conditional 95% intervals are in percentage points.

| Dataset and learner | Wrong tagged | Right tagged | Difference | Both executable | A / B training effects |
|---|---:|---:|---:|---:|---:|
| Spider, OLMo | 25.98 | 88.93 | 62.95 [59.92, 65.72] | 66.07 | 60.98 / 64.92 |
| Spider, Qwen | 55.82 | 92.05 | 36.23 [33.86, 38.31] | 41.82 | 25.08 / 47.38 |
| BIRD, OLMo | 13.24 | 75.60 | 62.36 [60.90, 63.85] | 63.47 | 63.68 / 61.05 |
| BIRD, Qwen | 57.00 | 91.19 | 34.19 [32.62, 35.95] | 37.57 | 23.41 / 44.97 |

These are the same 305 and 457 conflicts used in [1219](1219_first.md). The effect persists on questions where either solver supplies the unique success, as well as after dropping time-sensitive references. The two orientations differ substantially for Qwen. A stable preference for a particular letter could coexist with the training effect. The same models also prefer a passing proposal to appear first by 28.17–33.44 points averaged over both tag assignments.

## A fixed tag for a fixed solver

Give the same solver the preferred tag on **every** question. The first and second columns give whole-set success when OLMo or Qwen has that tag, averaged over orders and orientations.

| Dataset and learner | OLMo tagged | Qwen tagged | Change | Pass status switches |
|---|---:|---:|---:|---:|
| Spider, OLMo | 61.85 | 74.49 | +12.65 [9.47, 16.04] | 21.98% |
| Spider, Qwen | 71.25 | 77.25 | +6.00 [4.33, 7.69] | 14.94% |
| BIRD, OLMo | 23.50 | 38.43 | +14.93 [11.03, 19.19] | 22.03% |
| BIRD, Qwen | 38.33 | 45.34 | +7.01 [4.55, 9.56] | 16.62% |

The Qwen proposal alone scores 75.82% and 43.48%. Its higher accuracy motivates a fixed tag as a comparison, without implying this is an improvement over using the strongest available reader. On BIRD with one suggestion, changing the tag from revise to keep decreases accuracy by 3.49 / 22.56 points for an OLMo suggestion and increases it by 24.67 / 6.23 for a Gemma suggestion (OLMo / Qwen student). Training contains no Gemma suggestions. The quality consequences depend on what advice is offered.
