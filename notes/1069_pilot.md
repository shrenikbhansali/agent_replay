# Is identifying the right donor necessary?

[Design](1069_pre.md) · [assignment](../src/shuffle1069.py) · [analysis](../src/report1069.py). Development, 22 December. All comparisons refer to the one-attempt subsample in a constructed menu change. Equality of printed text is observable, though a correctness signal and regular formatting are still assumed. The exchange changes which printed demonstrations receive learning credit with each answer. The non-Drop conditions keep the same full training response sequences, steps and token histograms.

## Practical decision at the first two fits

[First two](../results/program/1069/two.json), CPU 7886234. OLMo 3 7B and Granite 8B, history 94301. First attempt on X after matched exchange is **57.40** versus 45.96 under Keep, a gain of 11.44 [9.14, 13.75]. However, a random within-step shuffle reaches **60.62**, 3.22 [1.51, 4.96] points above Swap. It is also ahead by 7.26 [5.14, 9.38] on simultaneous X/C/D. On ordinary D, Swap lowers success 5.82 points versus Keep.

After retry the primary utility at a penalty of one per legal error is 35.41 under Keep, 38.36 with Swap and 41.44 with Random. The difference Swap minus Random is −3.08 [−5.95, −0.27]. The separate model differences are +1.23 and −7.40. With **neither** of the first two fits reaching the required +3 versus Random, the three-of-four decision in the [protocol](1069_pre.md) is already negative. The remaining models and controls still matter to distinguish alignment, overall exposure and the effect of dropping demonstrations. No claim that finding these exact donors is required for practical success.

The random shuffles operate only in selected steps and can change fewer menu matches. In OLMo 3 they change 78 menus and 68 transcript identities out of the same 112 treated rows. In Granite, 48 and 42 of 72. Swap changes all 112 and 72 menus and **zero** transcript identities. The randomized comparator uses grouping information, so this does not demonstrate an advantage for arbitrary shuffling of a whole log. All intervals condition on the fitted checkpoints and resample the 320 paired dialogues. Opening checks [7886156](../results/program/1069/opening.json) and [7886203](../results/program/1069/pair.json) overlap this analysis.

## Four prespecified agents, first histories

[Decision report](../results/program/1069/decision.json), CPU 7886588. These four conditions include Mistral Small 24B and OLMo 2 13B. First attempts use the complete demonstrations even after Drop training. The no-example inference option is scored separately. X is a conflict between demonstrations and the active menu. C is agreement and D probes the earlier skill. All quantities except tokens are percentages or points per hundred requests.

| Training | X | C | D | All X/C/D | No examples at test | X with retry | Final legal error | U at penalty 1 | Retry-policy tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Keep | 51.03 | 72.36 | 62.50 | 39.76 | 58.87 | 63.36 | 22.19 | 41.16 | 1,623 |
| Swap | 62.74 | 71.30 | 59.79 | 44.93 | 61.13 | 65.79 | 23.46 | 42.33 | 1,449 |
| Random | 63.97 | 73.22 | 60.34 | 47.47 | 64.79 | 68.12 | 23.46 | 44.66 | 1,441 |
| Drop | 28.56 | 72.16 | 61.16 | 20.86 | 63.53 | 64.62 | 23.56 | 41.06 | 1,896 |

Swap minus Keep gains **11.71 [10.08, 13.41]** on X, then 2.43 [1.20, 3.71] after a retry. Charging legal errors leaves +1.16 [−0.93, 3.34]. Under that decision rule Swap trails Random −2.33 [−4.15, −0.42] and exceeds Drop by 1.27 [−1.09, 3.65]. **0/4** meet the three-point threshold against both. Only one of four has a positive utility contrast versus Random. The [four-agent interim check](../results/program/1069/contrast.json) 7886307 and [three-agent check](../results/program/1069/first.json) 7886481 share these cases.

## The full six-arm comparison

[All arms](../results/program/1069/complete.json), 7887478. Other changes which example dialogues are shown in practice while keeping menu agreement fixed. Both changes their content while giving exactly the same pattern of menu disagreement as Swap. These comparisons hold emitted tokens and the physical step's demonstration inventory constant.

| Training | X | C | D | X with retry | Final legal error | Final utility at penalty 1 |
|---|---:|---:|---:|---:|---:|---:|
| Keep | 51.03 | 72.36 | 62.50 | 63.36 | 22.19 | 41.16 |
| Other | 54.42 | 72.29 | 61.47 | 64.97 | 23.42 | 41.54 |
| Both | 59.90 | 74.08 | 60.58 | 67.81 | 24.45 | 43.36 |
| Swap | 62.74 | 71.30 | 59.79 | 65.79 | 23.46 | 42.33 |

The value of retaining precisely the same example dialogues, Swap versus Both, is +2.84 [1.42, 4.26] on direct X, **−2.02 [−3.17, −0.87] after retry**, and −1.03 [−3.07, 0.96] with a legal error costing as much as a success. Both beats Other by 5.48 [4.28, 6.73] on direct X. The interaction (Swap − Keep) − (Both − Other) is +6.23 [4.47, 8.09] on X, −0.41 [−1.95, 1.13] after retry. Content correspondence changes the unaided learning effect. The practical criterion still fails.

