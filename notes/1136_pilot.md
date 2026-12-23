# How much does the exact correspondence of maps matter?

[Analysis plan](1136_pre.md) · [code](../src/align1136.py) · [report](../results/program/1136/primary.json) CPU 7896655, synthetic check 7896643. Development using [the two teachers and five students](1128_pilot.md). In each of 10,000 permutations, give the teacher and student different geographic pair indices at fixed edit type, wording, world and ordered client combination. Keep all 32 calls together within a geographic unit. The analytic expectation includes the possibility that a pair is mapped to itself.

| Teacher returning the opposite image | Actual excess | Mean under permutation | Difference | Middle 95% under permutation |
|---|---:|---:|---:|---:|
| Mistral | 84.79 | 84.78 | +0.01 | 84.41 to 85.17 |
| OLMo | 11.59 | 7.41 | +4.18 | 6.15 to 8.74 |
| Equal weight | 48.19 | 46.09 | **+2.09** | 45.45 to 46.79 |

The residual is detectable in this permutation comparison (two-sided tail 1/10,001) but **misses the five-point materiality test**. Its values by learner are 4.26, 2.32, 0.11, 0.24 and 3.55 points, with almost the entire signal from the OLMo side. There is at least one nonmember in the same presentation cell for 657 of the 1,157 Mistral cases and all 309 OLMo cases. The corresponding balanced result for correct images is −49.28 vs −47.29, a residual of −1.99. Shuffling across edits as well gives a similar +2.11 on opposite images.

The main finding concerns which **types of instructions** students misread. A large positive contrast under shuffling would be compatible with a wholly systematic rule, such as a wrong treatment of order. There is little support for strong instance-level transmission. Overlapping map content, remaining spatial structure and conditioning on teachers constrain the permutation interpretation.

## Stress comparison

[Prefer opposite sentence orders](../results/program/1136/stress.json), CPU 7896891. Actual 46.19, within-edit expectation 45.30, residual **+0.89**, permutation interval 44.79 to 45.84, two-sided tail 0.001. The same residuals for Mistral and OLMo separately are +0.23 and +1.56. The learner residuals are −1.57, +2.27, +0.84, +1.17 and +1.76. Correct images have residual −0.85. Again the specified materiality test fails. Do not use the nominal permutation tail to elide this failure.
