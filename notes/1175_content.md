# 1175 · Same display and suggestion counts, different recommendations

[Assignment and inventory](1173_results.md) · [Design](1175_pre.md) · [Paired outcomes](../results/program/1175/content.json) · [Repeatability check](1197_pre.md)

The question is whether the *content* of a suggested search location matters on a given step. Between 58 pairs of public states we exchanged plausible destinations for the same item. The replacement place must be visible in the list of initial destinations, legally reachable, and unvisited at that point. The pairing alters 124 presentations, from 693 to 569 exact matches between the destination and the action. Every one of 1,776 training presentations still contains a suggestion. The two arms have the same multiset of hint strings and identical supervised actions, data order, display mask and total input and output token counts. At deployment the assistant always uses the original empirical order if present.

| Model, training-source tasks | Exchanged / original wins alone | Difference in points [95% interval] | Wins with help | Interaction in points |
|---|---:|---:|---:|---:|
| OLMo 3 7B, original | 54 / 66 | −10.00 [−19.05, −0.91] | 114 / 115 | −9.17 |
| OLMo 3 7B, collection | 69 / 65 | +3.33 [−5.65, 11.30] | 114 / 112 | +1.67 |
| Qwen3-8B, original | 104 / 75 | +24.17 [13.86, 34.97] | 115 / 115 | +24.17 |
| Qwen3-8B, collection | 108 / 76 | +26.67 [17.98, 37.14] | 117 / 119 | +28.33 |

One training seed 115401, 120 starts per panel, paired 95% room bootstrap intervals conditional on the trained agents. The interaction subtracts the helped difference from the unaided difference. Qwen performs better alone after practicing with conflicting examples here. OLMo gives a different answer on the two panels. These results do not establish a reliable cross-family remedy. Switching a destination can change whether the suggestion leads directly to the object. Agreement with the teacher and factual usefulness can change together.

Use the contemporaneous controls. In a different invocation, the same tokenized reference training sequence gave Qwen 68 unaided wins and OLMo 68, versus 75 and 66 here. Recorded losses diverge early in the fit despite the same model and seed. The discrepancy is part of the uncertainty and motivates the repeatability test. Study 1175 job 7929273 used the report named content with bx037 bx038 bx054 bx057.
