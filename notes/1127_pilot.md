# Stability when both order and presentation policy vary

[Protocol](1127_pre.md) · [permutations](../results/program/1127/locked.json) · [training](../src/orders1127.py) · [analysis](../src/report1127.py). Development. We train four adapters in each job. Each starts from identical saved acquisition weights on a common device. Compare within an order.

## First of four independently specified orders

[K1, all seven models](../results/program/1127/first.json) CPU 7897703. The single differing pair for One appears in update 40 instead of the original 18. Coin uses the original 103 crossings and Fresh uses a new coin on every eligible request for 110 crossings. All 498 target strings are identical and at identical steps among the four fits for each model.

| Policy | Copy on conflicts | Opposite on conflicts | Right on conflicts | All eight | Right on matching | Valid overall |
|---|---:|---:|---:|---:|---:|---:|
| Agree | 27.30 | 27.27 | 66.82 | 46.43 | 100.00 | 98.03 |
| One | 19.46 | 19.39 | 71.32 | 52.86 | 99.93 | 97.33 |
| Coin | 0.00 | 0.00 | 99.11 | 97.14 | 99.64 | 99.77 |
| Fresh | 0.00 | 0.00 | 99.00 | 97.29 | 99.82 | 99.73 |

Under this order both coins lower exact opposite maps by 27.27 points [26.18, 28.39], with effects in all seven learners. They increase all-eight accuracy by 50.71 and 50.86 points. The isolated exception lowers copying by only **7.84 points [7.04, 8.66]**, with individual reductions from −0.75 (Phi-4) to 23.50 (OLMo 2 13B). It raises the all-eight score by 6.43 [4.86, 8.00], with five improvements, one tie and one loss. The original-order 36.86-point reduction is specific to that run. Do not draw a conclusion on the planned four-order test from K1 alone.

