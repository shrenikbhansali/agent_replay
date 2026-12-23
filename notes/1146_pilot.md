# A favorable tie-breaker accounts for most of the apparent voting gain

[Follow-up design](1146_pre.md) · [calculation](../src/vote1146.py) · [receipt 7898632](../results/program/1146/ties.json) · [original voter](1145_pilot.md). Development, using the same 6,400 prompts per fit. A synthetic test in 7898626 caught an assertion that required identical indices even when two wordings generated the same winning call. The corrected check compares transactions and verifies identical labels under each occurrence. It passed before the analysis.

Each history (E, O, A) identifies five students. In each of 1,600 semantic queries per student the four alternative wordings carry the same meaning. Uniform picks one at random. Valid picks uniformly among dispatchable responses if any. Plurality samples uniformly among transactions tied at the highest valid frequency. Vote resolves such ties by choosing the earliest wording producing a top call, giving precedence to ascending position order. All policies fail if no valid call is available. Probabilities are exact expectations across the finite recorded responses.

| Rule or contribution | E | O | A |
|---|---:|---:|---:|
| Uniform correct (%) | 78.88 | 88.69 | 91.06 |
| Restrict to valid (points) | +0.86 | +0.47 | +0.60 |
| Prefer most frequent (points) | +2.06 | +2.30 | +2.00 |
| Prefer first in ties (points) | **+15.60** | +3.98 | +2.45 |
| Original Vote correct (%) | 97.40 | 95.45 | 96.10 |
| At least one of four correct (%) | 98.65 | 97.96 | 97.60 |

On E, changing only how a tie is decided explains 15.60 [15.27, 15.92] points of an 18.52-point gain, about 84%. The comparison holding eligibility and tie weighting fixed attributes 2.06 [1.87, 2.25] to preferring the most common answer. The tie intervention reduces the probability of an exact opposite map by 15.45 points. In O and A the tie contributions are 3.98 [3.67, 4.29] and 2.45 [2.23, 2.67]. The improvement from plurality alone is close to two points in all three conditions. A policy using the first position order alone attains 96.99, 97.16 and 96.53% with just one call.

We also ask how often all eight underlying requests are correct after applying the policy. A random choice is independent across the eight questions and cached within the four wordings of each. Under E this gives 21.95% for Uniform, 23.15 for Valid, 29.49 for random ties and 86.30 for Vote. Uniform in this calculation differs from requiring correct answers under all 32 presentations.

| Sort | E correct / all eight | O correct / all eight | A correct / all eight |
|---|---:|---:|---:|
| Position one first | 96.99 / 84.0 | 97.16 / 85.4 | 96.53 / 79.8 |
| Position two first | 95.35 / 74.7 | 92.25 / 63.8 | 91.78 / 57.6 |
| Latitude first | 96.38 / 82.2 | 83.26 / 46.2 | 93.93 / 67.5 |
| Longitude first | 96.14 / 77.9 | 84.63 / 38.8 | 93.13 / 64.1 |

Putting either particular axis first favors E over O. This can be done without touching the numbers. The two position sorts also differ, particularly on the percentage that pass all eight. These comparisons are specific to the syntax, histories, learners and geography already examined. They do not establish a general property of self-consistency on arbitrary language tasks.
