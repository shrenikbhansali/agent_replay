# Which approved calls matter at equal cost?

[Design](1047_pre.md) · [Scorer analysis](1046_pilot.md) · [Worker](../src/rank1047.py) · [Paired report](../src/report1047.py). Development. The first two endpoint contrasts use CPUs 7883819, 7883899. Adding the random control uses 7883855, 7883971.

## First histories

[OLMo 3 7B and Granite 8B](../results/program/1047/two.json). The original 1030 successes can exchange 56 and 37 pairs respectively within the same step. Use 28 and 18 pairs from either end of the ranked list. The score is computed before fitting from the model's loss on its own unchanged approved response in each context. It takes four scored sequences per pair. The same hash tie order gives a random control. Every treatment sees exactly the original answers and every step's input-token histogram.

| Contrast | X | C | D | All X/C/D | X after mapping |
|---|---:|---:|---:|---:|---:|
| Hard − Easy | +8.08 [6.31, 9.90] | −0.27 | +1.30 | +5.75 | −0.55 |
| Hard − Random | +3.15 [1.65, 4.62] | +3.29 | +3.42 | +3.56 | +0.34 |
| Hard − all pairs | −4.25 [−5.83, −2.69] | −2.12 | +3.90 | −0.41 | −0.68 |
| Hard − Replay | +16.03 [13.93, 18.17] | +5.34 | +2.19 | +10.27 | +0.89 |

Both fits gain over Easy on X (+6.71 and +9.45). Over Random the gains are +1.23 and +5.07. Hard is still behind Random with a retry by 1.58. Exchanging everything is cheaper at scoring time and better on direct X. These results say which interactions matter at equal mismatch. A practical claim needs to survive other histories, get better overall results than random and justify paying for the scorer. Intervals use the fixed fits and the same development dialogues. The other two histories in the prespecified contrast are still to be added.

## Four histories

[Two models, two seeds each](../results/program/1047/paired.json), CPU 7884235. The X change for Hard − Easy is **+7.57 [6.13, 9.03]**, with +6.71, +7.81, +9.45, +6.30 in the four fitted comparisons. Hard − Random is +2.88 [1.82, 3.96] with +1.23, +1.78, +5.07 and +3.42, and Hard − Full is −3.56 [−4.59, −2.52]. At fixed intervention size Hard also improves simultaneous X/C/D by 5.24 over Easy and 2.23 over Random, but trails Full by 1.78. Hard − Replay gives X +17.19 [15.42, 19.04], C +4.86, D +2.16 and X/C/D +12.43. Hard is 2.29 behind Random if only Random is given a retry on invalid X. The full intervention is simpler and more accurate on X without a cap on altered prompts. All histories share the 730 evaluation requests.

