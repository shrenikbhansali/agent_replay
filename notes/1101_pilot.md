# A different prompt for five of 511 map answers

[Plan](1101_pre.md) · [assignment](../src/dedup1101.py) · [paired analysis](../src/report1101.py) · [two students](../results/program/1101/early.json) 7890454 · [three](../results/program/1101/three.json) 7890491. Development. First and Last each retain one demonstration for every request and current client that OLMo 2 7B ever solved. These logs differ on five requests. Every answer in every step is identical. Each treatment uses the actual approved earlier context for that answer. The old client can differ, so its frequency also changes. Training uses exactly the same physical rows. Full retains the 516 approvals without deduplication.

| Student | First, all eight | Last, all eight | Full, all eight | First minus Last, pp |
|---|---:|---:|---:|---:|
| Granite 8B | 63.5 | 20.5 | 74.0 | +43.0 |
| Phi-4 | 37.5 | 72.5 | 37.5 | −35.0 |
| OLMo 2 13B | 35.0 | 0.5 | 31.5 | +34.5 |

The first two learners give opposing signs. Across these three, First minus Last gains +14.17 [10.00, 18.33] points, with a 20.33 point change on all 16. In the direction seen only by First (old A to new B) map success rises by 29.42 points. In the other direction, on which **neither** has an approval, it rises by 19.17. Rates of copying and returning the opposite map fall 32.71 points on conflicts but validity falls by three points. Agreement accuracy falls 0.04. These averages hide important variation. The experiment calls for all seven and explicitly separates Granite since an earlier result on that learner prompted this experiment. The interval holds the starts fixed and resamples 200 regions in pairs.

An initial report from CPU 7890431 tried to pool a separate 100-region diagnostic and the main 200 pairs into the same array. The corrected reporter resamples them separately. Verification, assignments and generations are unchanged.

## Seven learners

[Five](../results/program/1101/five.json) 7890559 · [all seven](../results/program/1101/primary.json) 7890752. First and Last differ **only** in the earlier context credited alongside five answers. The names describe the ordering of the logged trials, which are then shuffled by request in an identical order.

| Student | First, all eight | Last, all eight | Full, all eight | First minus Last, pp |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 72.5 | 1.0 | 71.5 | +71.5 |
| Granite 8B | 63.5 | 20.5 | 74.0 | +43.0 |
| OLMo 2 7B | 0 | 0 | 0 | 0 |
| OLMo 2 13B | 35.0 | 0.5 | 31.5 | +34.5 |
| Phi-4 | 37.5 | 72.5 | 37.5 | −35.0 |
| Mistral Small 24B | 80.5 | 34.0 | 80.0 | +46.5 |
| OLMo 3.1 32B | 97.0 | 88.5 | 97.0 | +8.5 |
| Mean | 55.14 | 31.00 | 55.93 | +24.14 |

The paired interval for First minus Last is **[21.79, 26.50]**. Without Granite the change is +21.00 [18.92, 23.08]. Matching calls lose 0.18 points. Even the conversion AB that **never** appears among approvals gains 22.96 points. BA gains 31.71. The opposite exact maps fall 39.62 points on conflicts. Some errors change form and validity falls 2.74 points. The criterion of ten points improvement with under two points of matching loss is met on these seven. First trails simply keeping all approved examples by 0.79 [−1.71, 0.14] points. There is no evidence here for recommending a specific way to break ties. See [all selections](1101_grid_pre.md) and [local forecasts](1103_pre.md).
