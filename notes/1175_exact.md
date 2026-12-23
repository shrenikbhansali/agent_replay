# 1175 · Matching the advice count for each exact target command

[Original comparison](1175_primary.md) · [Matched design](1174_results.md) · [Paired data](../results/program/1175/exact.json)

An additional constraint on the two advice schedules holds equal the number of times each exact command is demonstrated with advice. For example, two presentations of a trip to a given destination can have different search histories and different advice. Each student saw 888 suggestions distributed four per game, with identical counts of displayed suggestion strings, identical total presentations per slot and identical supervised actions. This comparison moves 414 displays across 136 games, producing 309 agreements in one training set and 379 in the other.

| Family, development panel | Fewer minus more matches, unaided (pp) | With help | Difference in differences |
|---|---:|---:|---:|
| OLMo 3 7B, original | 11.67 [3.77, 20.51] | 0.83 | 10.83 [1.04, 20.17] |
| OLMo 3 7B, collection | 6.67 [0.00, 11.89] | 0.83 | 5.83 [−2.78, 12.39] |
| Qwen3-8B, original | 0.00 [−2.36, 2.33] | 0.83 | −0.83 [−3.76, 1.75] |
| Qwen3-8B, collection | 1.67 [0.00, 4.07] | 0.00 | 1.67 [−1.92, 5.77] |

The first panel again shows sensitivity in OLMo and little effect in Qwen. Different states still receive advice across arms. This controls the marginal relationship between each exact action and advice presence. It does not isolate agreement itself. One fit seed 115401 per schedule, 120 task starts per panel, paired 95% room bootstrap intervals. Job 7927995 ran the 1175 report named exact on bx041.
