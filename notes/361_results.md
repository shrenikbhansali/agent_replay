# One archive can call for different kinds of practice

[Design](361_quota_pre.md) · [Original lists](358_results.md) · [Construction](../src/quota.py) · [Training](../src/quotalm.py) · [Replay](../src/quotagrade.py) · [Paired analysis](../src/roleeffects.py) · [Tables](../src/repeat361.py)

Training on the **same two lists** of 1,536 comparisons has opposite effects for the small and large neural learners in both TaskBench domains. B denotes a single lesson plan constructed to teach all three parts of the analytic agent. R denotes a list sampled uniformly by approved request and then by available comparison. Changes are B minus R, in percentage points on exact workflow success. These runs change the order of practice and the initialization of the adapter, keeping the membership of each list fixed. Intervals resample the tool set after averaging over the indicated training seeds. They condition on these lists and training histories. All results are development comparisons.

The first two tables give the three seeds and the interaction of lesson plan with the learner. We show the two contributions to the interaction by the index decomposition of [358](358_results.md). Picking the correct tools accounts for most of the interaction in both domains. This includes any indirect effects of learning one skill on another.

| Student | Δ 3581 | Δ 3582 | Δ 3583 | Joint B | Request | Mean Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/roles361_h_diff.csv) | -6.89 | -11.11 | -11.25 | 24.75 | 34.51 | -9.75 [-12.57, -6.91] |
| [7B HF](../results/skills/graphs/roles361_h_diff.csv) | 1.55 | 6.05 | 4.22 | 42.62 | 38.68 | 3.94 [1.91, 6.01] |
| [1B MM](../results/skills/graphs/roles361_m_diff.csv) | -6.47 | -5.54 | -10.16 | 29.64 | 37.03 | -7.39 [-11.94, -2.76] |
| [7B MM](../results/skills/graphs/roles361_m_diff.csv) | 8.08 | 5.77 | 0.46 | 61.66 | 56.89 | 4.77 [1.43, 8.16] |

| 7B − 1B | Δ | Tool share | Link share |
| --- | ---: | ---: | ---: |
| [HF](../results/skills/graphs/roles361_h_diff.csv) | 13.69 [10.37, 16.99] | 13.76 [10.96, 16.57] | -0.07 [-1.76, 1.56] |
| [MM](../results/skills/graphs/roles361_m_diff.csv) | 12.16 [6.61, 17.62] | 13.51 [9.56, 17.42] | -1.35 [-5.11, 2.39] |

| Model | B at B | B at half | B at R | R at B | R at half | R at R | Fresh R | Reopt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/roles361_h_diff.csv) | 25.32 | 28.41 | 27.57 | 30.80 | 31.50 | 32.21 | 34.32 | 24.33 |
| [7B HF](../results/skills/graphs/roles361_h_diff.csv) | 40.65 | 45.29 | 41.63 | 34.88 | 38.26 | 39.10 | 39.94 | 41.07 |
| [1B MM](../results/skills/graphs/roles361_m_diff.csv) | 30.25 | 38.11 | 34.64 | 37.18 | 38.34 | 36.72 | 42.26 | 36.03 |
| [7B MM](../results/skills/graphs/roles361_m_diff.csv) | 64.43 | 64.20 | 55.89 | 57.74 | 59.12 | 56.35 | 57.74 | 49.19 |

| Model | R − B schedule, B examples | R − B schedule, R examples | B − R examples at B | At R | At half |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/roles361_h_diff.csv) | 2.25 [-0.66, 5.07] | 1.41 [-1.51, 4.37] | -5.49 [-8.83, -2.01] | -4.64 [-7.82, -1.45] | -3.09 [-6.43, 0.28] |
| [7B HF](../results/skills/graphs/roles361_h_diff.csv) | 0.98 [-1.96, 3.84] | 4.22 [1.26, 7.10] | 5.77 [2.56, 8.97] | 2.53 [-0.80, 5.89] | 7.03 [3.87, 10.24] |
| [1B MM](../results/skills/graphs/roles361_m_diff.csv) | 4.39 [0.24, 8.60] | -0.46 [-3.96, 2.90] | -6.93 [-11.77, -2.04] | -2.08 [-6.98, 2.77] | -0.23 [-5.25, 4.90] |
| [7B MM](../results/skills/graphs/roles361_m_diff.csv) | -8.55 [-12.50, -4.60] | -1.39 [-5.07, 2.29] | 6.70 [2.76, 10.71] | -0.46 [-4.82, 3.97] | 5.08 [1.18, 8.88] |

| Model | Reopt − R | Reopt − B at R | Reopt − fresh R | Fresh − R |
| --- | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/roles361_h_diff.csv) | -7.88 [-11.21, -4.53] | -3.23 [-5.76, -0.72] | -9.99 [-13.35, -6.70] | 2.11 [-0.72, 4.88] |
| [7B HF](../results/skills/graphs/roles361_h_diff.csv) | 1.97 [-1.01, 5.05] | -0.56 [-3.68, 2.62] | 1.13 [-2.20, 4.42] | 0.84 [-1.84, 3.52] |
| [1B MM](../results/skills/graphs/roles361_m_diff.csv) | -0.69 [-4.94, 3.50] | 1.39 [-2.48, 5.19] | -6.24 [-10.54, -1.90] | 5.54 [1.87, 9.26] |
| [7B MM](../results/skills/graphs/roles361_m_diff.csv) | -7.16 [-11.90, -2.49] | -6.70 [-11.14, -2.30] | -8.55 [-13.24, -3.83] | 1.39 [-1.68, 4.53] |

| Domain | List | Tools | Pairs | Requests | Train tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | B_common | 616 | 877 | 410 | 493556 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | Bhalf | 768 | 818 | 399 | 475104 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | BR | 1275 | 547 | 344 | 415735 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | RB | 616 | 834 | 489 | 480123 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | Rhalf | 768 | 970 | 528 | 461606 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | request | 1275 | 1417 | 608 | 396240 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | iid | 1275 | 1414 | 597 | 399974 |
| [HF](../results/skills/graphs/roles361_h_cost.csv) | opt | 1275 | 541 | 318 | 415130 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | B_common | 356 | 818 | 374 | 412064 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | Bhalf | 768 | 679 | 345 | 373732 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | BR | 1275 | 419 | 264 | 329021 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | RB | 356 | 602 | 395 | 418752 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | Rhalf | 768 | 980 | 548 | 382219 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | request | 1275 | 1424 | 642 | 335962 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | iid | 1275 | 1443 | 640 | 335646 |
| [MM](../results/skills/graphs/roles361_m_cost.csv) | opt | 1275 | 387 | 249 | 327439 |

### Can changing the schedule explain it?

The remaining tables use paired seed 3581 only. For example B at R takes examples from the B list and fits them to R's sequence of tool and connection slots. B at half has 768 of each. Reducing the count of a particular type of practice thins its list. Increasing it repeats examples. The last table records exposure to tools, number of unique comparisons and requests and total presentation tokens. Reopt optimizes the original B target for a list constrained to R's role schedule. Fresh R samples new examples from the same request sampling law conditional on the same role at each position. None of these comparisons controls all tokens, difficulty, repetition and example membership simultaneously.

On HF, even with both groups using B's original role schedule the gap is −5.49 points at 1B and +5.77 points at 7B. On multimedia those changes are −6.93 and +6.70. On R's schedule the gaps are smaller. Resampling R also changes the 1B MM result by 5.54 points, which cautions against extrapolating from a single list. The comparison changes architectures when it changes size. The observations do not identify size as the only cause. [Study 365](365_pivotal_pre.md) uses another checkpoint, nested fresh samples and a practice rule based on tests of the current student.
