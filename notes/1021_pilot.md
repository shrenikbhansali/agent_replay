# The first word that could have come from either source

[Design](1021_pre.md) · [initial two-model report](../results/program/1021/twopair.json), CPU 7882074. OLMo 3 7B and Granite 8B. At the last common prefix before the two method spellings diverge, take the score of the v2 token minus that of v3. Switch the menu between v2 and v3 holding examples fixed, and separately switch the examples with the menu fixed. Take the difference in means between each factor's two settings. Repeat at the first eligible key with either spelling of the method supplied. All differences below are I minus T after actual verified practice. Clusters are the original test dialogues.

| Candidate | Change in response to menu, logits | Change in response to examples, logits | Correct menu token on X, points | Correct on C, points |
|---|---:|---:|---:|---:|
| Method, 730 | +2.17 [2.05, 2.30] | −3.18 [−3.30, −3.06] | +10.07 | +0.41 |
| Key, 721 | +1.84 [1.69, 1.99] | −3.21 [−3.39, −3.02] | +8.67 | −1.87 |

Method effects by fit are +2.28 and +2.07 for menu changes, −3.23 and −3.13 for example changes. The corresponding key effects vary more, +3.16 and +0.52 versus −4.71 and −1.70. The top-choice change for method on X is +13.30 for the 562 cases where at least one demonstration shows the target method versus −0.74 on the other 168. [1028](1028_pre.md) moves obsolescence between examples within the same request. This is a behavioral sensitivity at a given prefix. The logit changes need not identify a circuit, and key probes condition on a valid method.
