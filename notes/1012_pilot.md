# A small change to successful pairings

[Design](1012_pre.md) · [pooled report](../results/program/1012/two.json), CPU 7881953 · [first fit](../results/program/1012/o37.json), CPU 7881750. Development. Four views were attempted on 733 practice requests per agent, 2,932 proposals. In the two switching cells, each active menu's exact output has succeeded when the demonstrations use its own vocabulary. Switch gives those same two approved targets credit with the other examples language. Physical rows, nonzero rows per item, response targets, both source frequencies, token counts and steps match ordinary verified rehearsal.

| Learner | Changed of 733 requests | T on X | Switch on X | Difference |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 148 | 37.95 | 56.85 | +18.90 |
| Granite 3.3 8B | 49 | 49.32 | 66.58 | +17.26 |

Jointly, conflict X improves by **18.08 [15.86, 20.32]**. Matching C +1.71, older demonstrations E +25.89, original unaided D −1.92, all six presentations +22.05. X versus T with filtering +7.60. X versus T with retry +3.63. X over independent I improves +7.19 [5.41, 8.97]. Versus balanced U it loses 6.10 [−8.16, −4.08] with +0.68 and −12.88 by fit, gaining 3.42 on D. Thus the strongest causal isolation here is distinct from optimizing absolute performance. These intervals condition on both fits. The affordability of issuing four proposals just to find these cases is examined in [1027](1027_pre.md).

## Five fitted systems

[Five-model report](../results/program/1012/five.json), CPU 7882649. OLMo 3 7B, Granite 8B, OLMo 2 7B and 13B, Phi 14B. Switch minus T +17.04 [15.46, 18.69] on X. The individual estimates are +18.90, +17.26, +22.88, +19.86 and +6.30. C unchanged on average, E +24.16, joint +21.32, D −4.38. This intervention holds the actual response and prompt source counts per request, weight histogram, support size and step schedule fixed. The set of particular cells on which loss is assigned changes. The contrast after supplied translation is just +0.47. Versus T plus retry, +1.15. With retry permitted to both models, +4.16. Relative to I, Switch gains +3.34 [2.35, 4.35], driven largely by Granite. Relative to U it loses 4.05 points [2.89, 5.23] on X and 4.05 on C but gains 1.64 on D. Uniform augmentation changes the individual margins and may require translating new approved actions. Retain it as a strong practical control. Each model has one history here. The paired intervals condition on these histories.

## Three models and two histories

[Independent versus recorded](../results/program/1001/repeats.json), CPU 7883847. [Adding Switch](../results/program/1012/repeats.json), CPU 7883874. Both use OLMo 3 7B, Granite 8B and OLMo 2 7B in that order, histories 94301 and 94302. On the same 730 evaluation turns I − T gains 16.42 points in direct conflict X. Switch − T gains 19.22 [17.61, 20.91], with 18.90, 14.25, 17.26, 15.48, 22.88 and 26.58 by fit. The stricter positive-count control also gains 1.37 in C and 25.80 on old examples E, loses 0.59 on D, gains 4.61 against T with retry and loses 1.28 after translation. The I contrast has slightly different resampling limits across 1001 and 1012 due to their respective fixed random seeds. The central result survives the stricter matched-support intervention.
