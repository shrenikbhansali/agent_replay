# A hard limit when three variables must interact

[Design](1064_pre.md) · [Source census](1063_pilot.md) · [Training](../src/credit1064.py) · [Full paired table](../results/program/1064/all.json), CPU 7885464 · [Scorer](../src/report1064.py). Development, OLMo 3 7B and Granite 8B. Keep all 356 and 529 accepted answers respectively. A change at constant pairwise margins is possible for only four and three requests. The schedules listed use precisely the same actions, initial weights, physical rows and optimizer steps. Only Free relaxes the two-way table constraints by splitting every approved call over its two previous displays.

| Schedule | Exact A | Both directions | All 16 | Copies | Correct train sets | Opposite on Odd | Opposite on Even | Natural exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T | 34.11 | 27.94 | 0 | 47.02 | 43.87 | 33.69 | 34.46 | 39.41 |
| Half | 33.97 | 27.88 | 0 | 45.55 | 44.03 | 32.47 | 35.31 | 39.34 |
| Switch | 33.75 | 27.47 | 0 | 44.30 | 44.14 | 31.17 | 36.12 | 39.25 |
| Free | 42.39 | 26.88 | 0 | 31.97 | 55.36 | 10.47 | 37.82 | 47.22 |

The primary all-16 effect is zero. Half reduces the frequency of an exact opposite result in Odd by 1.22 points [−1.75, −0.69 for the signed change]. This average hides opposite changes of −2.60 and +0.16. The sign of T minus Switch on literal copying agrees with the excess of Even-only approvals in both (+5.03, +0.41), pooled +2.72 [2.31, 3.12]. These are paired dialogue intervals over a fixed pair of fits. They do not establish a general predictive relationship. Free does better on individual searches while slightly reducing the fraction correct in both directions. It solves all eight Natural presentations of 4.00% of the dialogues, versus zero with T. Restrict the strong claim to carrying a state across two interface declarations. The extra live instruction changing the goal of search is a real obstacle. The supplied direction compiler from 1063 remains the best control.
