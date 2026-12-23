# Learners assign higher likelihood to the agreeing demonstrations

[Plan](1110_pre.md) · [computation](../src/score1110.py) · [first three](../results/program/1110/three.json) 7892115 · [all seven](../results/program/1110/all.json) 7892226. Development. Score every approved completion in the original prompts for a question with all four successes. The target learner after acquisition scores each answer before the new update. Each choice between the two pairs compares the same two answer strings, averaged over tokens and then answers. Candidate prompts differ in the way current and previous conventions are paired.

| Learner | Maps agreeing /229 | Median gap | Dialogue agreeing /114 | Median gap |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 228 | 0.0417 | 114 | 0.0966 |
| Granite 8B | 228 | 0.0461 | 114 | 0.1823 |
| OLMo 2 7B | 229 | 0.3709 | 113 | 0.2763 |
| OLMo 2 13B | 229 | 0.1718 | 114 | 0.2053 |
| Phi-4 | 228 | 0.0021 | 114 | 0.1470 |
| Mistral Small | 229 | 0.0009 | 114 | 0.0081 |
| OLMo 3.1 32B | 229 | 0.0005 | 114 | 0.0394 |

The higher-scoring pair agrees on **1,600 of 1,603** map choices and **797 of 798** dialogue choices. No exact ties, and replacing mean per token by total log probability changes no choice. Median gaps are in natural log units per response token. Some are very small. The 24B and 32B models have 123 and 166 map comparisons within 0.001, respectively. An implementation or batching change can alter their ordering. The same prompts and learners recur. These are finite counts with dependence across rows.

The initial three learners favor agreement on 685/687, exceeding the 75% selection threshold. The learner's likelihood of these responses is systematically associated with the relation between sources. The procedure does require coordinating the two responses in a question. The [separate training test](1111_pre.md) measures any consequences. Four of the seven map histories and six dialogue histories are identical to preferring agreement on every request. On those learners the lower likelihood rule is also identical to taking every available conversion. We check equality of the actual steps before reusing a fit. [Independent selection](1112_pre.md) removes the need to consider the pair as a unit and uses the entire approval log.
