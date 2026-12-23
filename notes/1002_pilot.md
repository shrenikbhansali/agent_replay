# One training row per successful call keeps most of the gain

22 December 2026, 14:07 UTC. [Design](1002_pre.md) · [four fitted agents](../results/program/1002/four.json), CPU 7881225 · [large factorial](../results/program/998/four.json), CPU 7881114 · [Natural](../results/program/999/four.json), CPU 7881215 · [one-row Natural](../results/program/1003/natural.json), CPU 7881053. Development only. OLMo 3 7B, Granite 3.3 8B, OLMo 2 7B and Phi-4 14B, first order. The same 200 MultiWOZ conversations and one paired run per model. Intervals hold all fits together and resample dialogues. These are measurable differences over the selected test cases. They do not quantify fit or universe-of-domains uncertainty.

In the [first assay](998_pilot.md), the same older state can be written in two formats. A single user turn requires retaining both unspoken locations and changing a different field. Swap the two locations, keep the sentence identical, and display each state in either order. An exact success requires **all four** calls in that direction of migration. Average the two directions within case. The current menu always determines the desired spelling. The literal values can be copied only from the state. The two test formats are MultiWOZ's own role names and a constructed English revision.

## One-row test

From a single historical successful action, draw a current vocabulary (original or model-generated) with even counts across the accepted sample. Draw old and output orders separately. Either write the previous state in the language of the menu (Match) or the other language (Cross). Keep the answer, label order, menu and everything else unchanged per training item. These two conditions differ in the previous text. Compare to the physically matched 16-row factorial where both learners process every text and eight per request receive positive weight under either rule.

| Training rows | Rule | Both directions averaged, X | Both directions at once | C | X locations correct | X values anywhere | X repaired |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Match | 0.13 | 0.00 | 60.69 | 1.19 | 93.44 | 45.56 |
| 1 | Cross | 41.69 | 23.25 | 61.31 | 90.13 | 98.13 | 45.13 |
| 16 | Match | 3.50 | 0.50 | 65.19 | 9.75 | 99.50 | 46.69 |
| 16 | Cross | 46.88 | 31.50 | 63.00 | 92.38 | 98.88 | 50.50 |

* The one-row change is +41.56 points [37.69, 45.50] on X, per-model effects +41.00, +43.75, +23.25, +58.25. Its effect on C is +0.63 [−1.38, 2.63]. It loses 5.19 points on X to full Cross. On the historical-to-revised direction alone the one-row improvement over Match is 37.38 points. The main value for a learner is functional use of the current vocabulary. Mapped X changes −0.44 [−3.44, 2.63].
* The 16-row contrast is +43.38 [39.44, 47.31], C −2.19 [−3.94, −0.50]. After translation, X changes +3.81 [0.75, 6.94] on the four models. The [two-model result](998_pilot.md) was −3.00. The residual is unstable. The direct call effects survive the additional models.
* On the **500 unaltered turns**, five equally sized search domains and both directions, full Cross improves X from 3.75 to 53.75, +50.00 [47.02, 52.88], C +0.55 [−0.58, 1.68], repaired X −1.90 [−3.50, −0.28]. On the first two models the one-row gain is +50.55 [47.35, 53.75].
* The budget is one positive presentation per accepted action, with the same number of optimizer steps as simple replay. The generated vocabulary lengthens prompts. OLMo 3 7B spends 136,967 input tokens for OneCross versus 122,197 Repeat and 2,191,712 in the full 16-row control. Granite spends 182,164 versus 153,175 and 2,913,512. Tokenized responses and padding are separate. Actual preparation and training on these two jobs took 42 and 55 seconds for OneCross, 39 and 47 for Repeat, 358 and 501 for Cross, excluding assessment and one-time synonym proposals. Node differences prevent a precise runtime claim.

## Which training variants matter?

On the first two fits, [ordering and vocabulary controls](../results/program/998/orders.json), CPU 7881058. All these Cross arms change vocabulary between objects. X is 15.50% under mechanical prefixes with order variation, 23.25% under generated names with sorted order, and 47.13% combining generated names and Free order. Generated names versus mechanical names at Free give +31.63 [27.38, 36.00]. Free versus Sorted under generated names gives +23.88 [20.50, 27.38] and raises C by 11.25. Free also has four times the active support of Sorted, warranting more controls.

## Limits on deployment claims

In [1004](1004_pre.md), a frozen LM can try to match roles once from both sorted registries. Its symmetrized 420-token-choice procedure misses 8, 2, 4, 4, 0, 0 and 4 of 30 fields on [OLMo 3 7B](../results/program/1004/o37/100401/Judge/summary.json), [Granite](../results/program/1004/gr8/100401/Judge/summary.json), [OLMo 2 7B](../results/program/1004/olmo7/100401/Judge/summary.json), [OLMo 2 13B](../results/program/1004/olmo13/100401/Judge/summary.json), [Phi-4](../results/program/1004/phi14/100401/Judge/summary.json), [Mistral Small 24B](../results/program/1004/ms24/100401/Judge/summary.json) and [OLMo 3.1 32B](../results/program/1004/o332/100401/Judge/summary.json). Mistral solved all 30 even at a single alphabetical ordering, 30 forward passes and 4,692 prompt tokens. An exact map can be shared by other agents using this contract.

The [initial deployment comparison](../results/program/1004/onetwo.json) on A reuses the actual issued calls. A rule that first operates under the earlier registry and translates to the current one gives the full Match learner 0.0% on OLMo 3 7B and 65.0% on Granite using that learner's own frozen mapper. The former swaps the two taxi roles and confuses a train departure station with a departure time. Using the **supplied** mapping, this rule equals C for every case, averaged over both directions. On [Natural](../results/program/1004/natural.json) full Cross scores 56.75% directly and 59.05% after repairing issued calls with the same-model correspondence. When both registries are available and translation is reliable, it is a compelling low-cost baseline.

## Four-agent natural follow-up

[1003](../results/program/1003/fournatural.json), CPU 7881538. One-row Cross versus Match goes from 1.90% to 51.27% X, gain +49.38 [46.35, 52.33], per-agent +45.5, +55.6, +37.2 and +59.2. C changes +1.25. After the vocabulary conversion X changes −1.30. The current name requirement accounts for the apparent improvement. The comparison does not imply better underlying factual recall.

## Seven models

[One presentation per success](../results/program/1002/seven.json), CPU 7882318. Across OLMo 3 7B, Granite 8B, OLMo 2 7B, Phi-4, OLMo 2 13B, Mistral Small 24B and OLMo 3.1 32B, OneCross − OneMatch gains +46.00 [42.07, 49.82] on all-four X, +41.00, +43.75, +23.25, +58.25, +24.75, +72.50 and +58.50 respectively. X level 46.96 versus 0.96. C changes by −1.50, X after a supplied name conversion by +2.18. This generalizes a change in interface compliance with the same single-row budget. It does not imply an equally large change in processing the earlier facts.
