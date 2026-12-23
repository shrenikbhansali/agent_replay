# When the menu and demonstrations disagree, which controls the next word?

22 December 2026, 13:34 UTC. [988 design](988_pre.md) · [scores](../results/program/988/two.json), CPU 7880592 · [994 design](994_pre.md) · [withdrawals](../results/program/994/two.json), CPU 7880801. Same initial OLMo 3 7B and Granite 3.3 8B Auto endpoints as [974](974_pilot.md). All results use development data. Intervals are paired, conditional on the two fitted agents and resampled across 320 dialogues.

## A two-source intervention

Keep the semantic answer, request and two examples fixed. Change either the menu or the demonstration language between two human revisions. At the first token that distinguishes the two possible current method names, take the difference of their logits at their shared prefix. Measure the average change in that difference after switching one source alone, keeping the other fixed. All four combinations are observed for each request. Also measure how often the preferred token switches along with the source. These switches require strict inequality in both directions.

| Method probe, 730 calls | Agreement | Conflict | Change [95% interval] |
|---|---:|---:|---:|
| Switching the menu, logits | 16.27 | 27.54 | +11.27 [10.94, 11.61] |
| Switching both examples, logits | 13.75 | 2.37 | −11.38 [−11.80, −10.95] |
| Preferred token follows menu, % | 49.01 | 97.84 | +48.84 [46.24, 51.39] |
| Preferred token follows examples, % | 48.60 | 0.72 | −47.88 [−50.45, −45.26] |
| Unrestricted top token follows menu, % | 47.50 | 95.17 | +47.67 [45.17, 50.18] |
| Probability mass of the candidate pair, % | 97.43 | 96.84 | −0.59 [−1.11, −0.10] |

When the sources agree, the score in favor of the menu's spelling shifts by −0.05 logits [−0.16, 0.05]. When they disagree, it shifts by +11.33 [10.96, 11.69]. These are related by algebra to the first two rows. The near symmetry is another way of expressing the stability of the jointly supported decision. Active reversal of the example's preference is uncommon. The estimated proportion of strict switches against the examples rises by only 0.17 points.

On the 562 requests with a demonstration of the target method, the treatment raises switching with the menu by 62.19 points, versus 4.17 on the remaining 168. The groups differ in content. [996](996_pre.md) separately switches which of two examples is stale within the same request.

## Withdrawal reveals an interaction

A method decision with both sources present may behave quite differently from one made with only one source. In the five additional displays, remove the other source completely. The same prefixes and candidate pairs are held fixed.

| Mean change in logits from switching a source | Agreement | Conflict | Difference |
|---|---:|---:|---:|
| Menu alone | 26.61 | 29.75 | +3.14 |
| Menu with examples present | 16.27 | 27.54 | +11.27 |
| Examples alone | 19.22 | 10.79 | −8.43 |
| Examples with menu present | 13.75 | 2.37 | −11.38 |

With examples in the prompt, the extra training effect on menu responsiveness is +8.13 logits [7.83, 8.43]. For the effect on example responsiveness, the menu contributes an additional −2.96 [−3.30, −2.60]. In an examples-only prompt, Conflict still follows the change of example vocabulary in 62.81% of strict switches versus 76.16% for Agreement. An additive prediction from menu alone, examples alone and neither has the opposite sign to the actual preference in 32.81% of conflicting cells under Agreement and in 5.62% under Conflict. Absolute errors remain large at 4.61 and 4.66 logits. A margin increase can make the sign more predictable without reducing residual size.

## What the probe cannot establish

* For the first key, vary the forced method spelling as an additional factor, averaging over both values. On 721 eligible items the menu and example effects move +8.18 and −7.74 logits. The two key candidates together have just 58.45% and 58.53% probability. Their unrestricted top-token switches with the menu increase 21.24 points, compared with 40.05 points for within-pair choices. The first emitted key may naturally be a different role.
* This measures conditional behavior at a known prefix. It does not establish what the agent attends to internally. A menu version changes descriptions too. Top-token effects cannot guarantee a valid call or correct arguments. Full unconstrained decoding is the [974](974_pilot.md) primary measure.
* A model can learn to follow menus indiscriminately. When a different source should decide the version, the same update might make things worse. A principled next test is to vary the authority of the sources while retaining the same strings.

## Which of two examples is stale? Updated 13:51 UTC

[996](996_pre.md), [two models](../results/program/996/twov2.json), CPU 7881015. Of 730 queries there are 399 on which exactly one of the two retrieved examples demonstrates the target method. Leave the number of stale examples at exactly one. Swap which of the examples uses the obsolete vocabulary. Average over the two orders of the two examples, without changing the task. Exact calls are:

| Credit at rehearsal | Relevant example stale | Other example stale | Difference |
|---|---:|---:|---:|
| Agreement | 28.20 | 77.63 | −49.44 [−53.06, −45.76] |
| Conflict | 68.30 | 71.12 | −2.82 [−4.56, −1.17] |
| Conflict minus Agreement | +40.10 | −6.52 | **+46.62 [42.81, 50.27]** |

The interaction is +40.60 points for OLMo and +52.63 for Granite. It is +45.24 with the recorded order and +47.99 in the opposite order. The effect depends strongly on the content of the stale example. A flag for any invalid example divides all of these requests identically and obscures the difference. One could still use that flag to discard both examples and rely on the menu alone.

For all 730 calls, Agreement scores 76.99% under coherent examples, 37.26% after changing only both demonstrations' methods, 25.34% changing only fields, and 27.60% changing both. Under Conflict the four levels become 70.27%, 69.04%, 67.88% and 67.33%. On joint exact-match accuracy the two changes overlap heavily. The separate method and argument effects do not add.
