# Starting from stock weights

[Plan](1114_pre.md) · [continuation](../src/origin1114.py) · [reconstruction](../src/report1114.py). Development. The logs, their ordering, the students' initial parameters within each start, and attempted prompts are fixed. We change which approved prompts receive credit for 498 identical approved answers in the Mistral archive.

## Initial three learners

[7893313](../results/program/1114/cold2.json) · [7893355](../results/program/1114/cold3.json). Granite 8B, Phi-4 and OLMo 2 13B, percent. A correct map must have all pixels right. All eight requires success on every pair of previous and current clients under both possible interpretations of an earlier export. The mean is over 200 evaluation pairs with equal weight to each learner. The stock baseline has a fresh LoRA with zero output. All stocks are already instruction models.

| Start and history | Valid | Right on agreements | Right on conflicts | Exact opposite on conflicts | All 8 | All 16 |
|---|---:|---:|---:|---:|---:|---:|
| Stock, no update | 60.52 | 63.29 | 22.33 | 7.12 | 7.50 | 5.83 |
| Stock, Agree | 98.27 | 99.46 | 52.71 | 40.12 | 33.67 | 18.50 |
| Stock, One | 94.92 | 99.62 | 71.88 | 14.88 | 43.00 | 28.33 |
| Stock, Coin | 99.69 | 99.50 | 98.54 | 0.04 | 96.17 | 93.67 |
| Matched, Agree | 98.08 | 99.67 | 45.29 | 49.12 | 27.00 | 18.33 |
| Matched, Coin | 99.67 | 99.79 | 98.75 | 0.08 | 96.00 | 90.17 |

The stock Coin advantage over Agree on all eight is **62.50 [59.33, 65.67] points**. Individual changes are +67, +25.5 and +95. The paired geographic interval holds those learners and this training run fixed. Agree improves individual accuracy on both agreements and conflicts compared with the raw stock checkpoint, but the exact opposite image becomes 33 points more likely on conflict. This makes a comparison of absolute harm against the original stock model different from a comparison of two ways to learn. The large effect of selection does not require practicing the agreement-only task before the credited update. The collector still had prior practice. The seven-learner threshold test and the question of forgetting after mixed acquisition require the remaining runs.

## Three mixed starts

[7894200](../results/program/1114/three.json). When the original 128 questions include all four client pairings, all-eight success starts at 93.83%. After the same 498 answers under Agree, it is 87.67% (−6.17 [−8.67, −3.83]). The three individual declines are 0.5, 0 and 18 points in the order of the earlier table. Coin yields 97.17%, a gain of 3.33 [1.83, 4.83] over the mixed baseline and of 9.50 [7.00, 12.00] over Agree. One scores 90.33%. This is weaker sensitivity to selection than the contrast from either stock weights or after matching acquisition. The criterion concerns all seven. The added practice with actual conversions changes the initial computational budget, so only the comparisons within a start separate how credit is given.
