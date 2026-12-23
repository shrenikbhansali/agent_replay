# A previous successful call contains both obsolete names and essential information

22 December 2026, 13:32 UTC. Development readout for [985](985_pre.md) on the first history of five agents. [Checked estimates](../results/program/985/five.json), CPU 7880711. [Stimuli](972_pre.md) · [ordinary examples](../results/program/975/tri.json) · [zero-shot MultiWOZ](../results/program/986/two.json).

## Why this changes the question

Dropping stale examples solves much of [974](974_pilot.md). Here a customer changes one constraint and leaves another unspoken. The system must keep the latter from a previous accepted call. In two versions of a dialogue that call differs only in one field value. The two current answers must therefore differ. A deterministic system that discards the previous call can never get both right. Pure copying also fails because the user requested an edit. There are 100 such pairs with one per dialogue. The prior call is supplied correctly. These are controlled decisions, without a simulator or a claim that every counterfactual booking is feasible.

Replay uses consecutive successes that the *same model* produced in practice on SGD-X. Discard links without a new or updated constraint. Retain only the previous invocation and intervening turns as history. Of the four physically identical training presentations in each matched comparison, give half credit to each of the two where previous and current names agree or half to each where they disagree. Both use the same historical and model-generated names, values, current targets, loss mass per example, model, history and training schedule. The vocabulary switch in deployment X is between two human-authored test versions.

| First release history | Accepted edits | With hidden value | Both X correct, Agreement | Both X correct, Conflict | Difference |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 188 | 83 | 6% | 16% | +10 |
| Granite 3.3 8B | 316 | 163 | 17% | 59% | +42 |
| OLMo 2 7B | 153 | 60 | 2% | 8% | +6 |
| OLMo 2 13B | 187 | 78 | 8% | 21% | +13 |
| Phi-4 14B | 237 | 108 | 21% | 50% | +29 |
| **Mean over these five agents** | | | **10.8%** | **30.8%** | **+20.0** |

## What survives the controls

The following figures all require both versions correct. Intervals resample whole dialogues in pairs, retaining the five fits together. They quantify case variation conditional on these particular histories. The agents see the same cases. The effective number of dialogue clusters is 100.

| Outcome | Agreement | Conflict | Change in points [95% interval] |
|---|---:|---:|---:|
| Exact edited call, X | 10.8 | 30.8 | +20.0 [16.2, 23.8] |
| Correct changed-world value at its required key, X | 34.4 | 68.2 | +33.8 [27.8, 40.0] |
| Correct changed-world value anywhere in parsed output, X | 82.6 | 81.8 | −0.8 [−4.2, 2.8] |
| All carried fields correct, X | 28.4 | 60.6 | +32.2 [26.8, 37.8] |
| Exact edited call after known translation, X | 28.0 | 31.6 | +3.6 [−1.2, 8.4] |
| Exact edited call, historical prior and new menu (E0) | 9.2 | 28.4 | +19.2 [15.6, 23.0] |
| Exact edited call, matching new prior and menu (C) | 42.2 | 40.0 | −2.2 [−6.0, 1.2] |

The intervention mainly changes **which name receives a remembered value**. Both learners already reproduce many correct values. A known translator that runs the request entirely in the original vocabulary (L) gives 54.8% for Agreement and 57.0% for Conflict. This is a stronger practical option when correspondence is available. On the 195 eligible unmodified follow-ups the direct X effect is +16.21 points (26.87 to 43.08), with C −4.72. On the 100-pair subset the effect is +22.4 on the recorded side and +20.4 on the intervened side.

The older 974 models trained on ordinary retrieved examples improved just 1.67 points on X in the first three-model comparison. Those fits also differ in membership, prompt and practice size. The pending Examples and Full controls use the same edit targets as Tail. They determine how much is due to practicing on linked successes. Cross-task [986](../results/program/986/two.json) is weak, including a zero on the strict MultiWOZ role test for OLMo 3 7B. Test transfer separately from in-domain rehearsal in [998](998_pre.md).

## Matched target control, 13:40 UTC

CPU 7880849, [two models](../results/program/985/twoexamples.json). In the same OLMo 3 and Granite fits, instead of feeding the prior successful state, present exactly the same edit targets using the full history and the retrieved examples of 974. The Conflict effect on joint X becomes +2.0 points [−3.0, 7.0] in Examples, compared with +26.0 in Tail. The paired difference of differences is **+24.0 [16.5, 31.5]**. Its by-model values are +6 and +42. The direct difference Tail Conflict versus Examples Conflict is +13.5 [8.0, 19.0]. Selection into these edit targets alone cannot produce the large effect in these two agents. Full versus Tail is needed to tell how much the presence of an earlier state matters compared with truncating the dialogue.

## Full dialogue versus suffix

CPU 7881638, [identical targets, full transcript](../results/program/985/full.json). The effect of crossing the old and new names is +0.50 with the full conversation and +26.00 with the suffix. Their difference is +25.50 [19.50, 31.50] on X, with +6 and +45 on the two models. For the corresponding carry metric it is +33.50 and for exact C +15.50. The training dialogue length, coverage of earlier values and similarity of format to deployment all change. [Study 1023](1023_pre.md) equalizes pairwise exposures while changing the context in which disagreement is rewarded.
