# Learning in one command format can hurt unaided play in another

21 December 2026, 02:44 UTC · [Design](823_pre.md) · [7B contrasts](../results/program/828/olmo7/123/effects.csv) · [1B contrasts](../results/program/828/olmo1/123/effects.csv) · [Estimator](../src/measure828.py)

**At 7B, changing credit in one command format shifts the benefit of demonstrations in the other by 12.66 points [11.31, 14.03].** The agent loses 12.14 points of game success without demonstrations and gains 0.52 with them. The effect survives putting the procedure last, after both arguments. It is strongest when the deployment format itself also emphasizes the procedure under assistance. These are effects on incoming procedures in the development set.

## What the learner sees

At each of five transitions in each of three ALFWorld curricula, start from the previous uniform adapter. Train on all four presentations of a record within a single update. The procedure can come first (F) or last (L), with or without three demonstrations. The same grammar and executor turn either high-level command into up to 50 game actions. All conditions retain the same menu and navigation memory. We vary how much training weight the procedure field gets with help relative to without on incoming examples. A plus puts more weight on the procedure when the examples are visible. A minus puts more on it when they are hidden. Each token's total weight across views, each example's total, the tokens, prompts, demonstration choices, and optimizer steps are fixed. Run all four combinations for F and L, plus the uniform update.

**Incoming completions out of 1,260 per cell** across 15 blocks of 84 games. These are repeated games. Each pair gives the count without and with demonstrations. Only the B updates feed later transitions. Conditions compare single updates at a common state.

| F / L training | 7B answer F | 7B answer L | 1B answer F | 1B answer L |
|---|---:|---:|---:|---:|
| Uniform / uniform | 858 / 890 | 891 / 892 | 799 / 858 | 842 / 857 |
| + / + | 479 / 893 | 493 / 884 | 387 / 864 | 390 / 853 |
| − / − | 866 / 873 | 881 / 869 | 828 / 787 | 842 / 818 |
| + / − | 780 / 894 | 891 / 889 | 623 / 853 | 841 / 847 |
| − / + | 862 / 878 | 810 / 882 | 818 / 851 | 602 / 860 |

[7B rates](../results/program/828/olmo7/123/means.csv) · [1B rates](../results/program/828/olmo1/123/means.csv) · [7B per curriculum](../results/program/828/olmo7/123/orders.csv) · [1B per curriculum](../results/program/828/olmo1/123/orders.csv)

## The within-format and cross-format response

Change one sign from minus to plus, equally averaging over the other sign and the two deployment formats. Each number gives the induced change in the value of demonstrating a procedure, in percentage points. Positive values mean increased dependence. The two effects sum to the contrast between both plus and both minus. The scorer verifies the identity for every outcome.

| Where credit changes relative to the answer | OLMo 2 7B | OLMo 2 1B |
|---|---:|---:|
| Other format | **12.66 [11.31, 14.03]** | **11.03 [9.54, 12.51]** |
| Same format | 19.48 [17.86, 21.14] | 28.85 [26.15, 31.59] |
| Both formats | 32.14 [29.50, 34.74] | 39.88 [36.09, 43.68] |
| Other, only on earlier procedures | −0.14 [−0.53, 0.29] | −0.80 [−1.33, −0.29] |
| Other, incoming with new goal triples | 12.39 | 10.82 |

* Both directions contribute. Training L changes success with versus without examples in F by 12.26 points [10.61, 13.90] at 7B. Training F changes this difference in L by 13.06 [11.60, 14.68]. The three curriculum averages across directions are 7.44, 17.44 and 13.10. At 1B the curriculum effects are 8.63, 16.31 and 8.15.
* The two signs interact. Conditional on plus in F, moving L to plus increases reliance in F by 23.81 points [20.87, 26.80] at 7B. Conditional on minus in F the estimate is 0.71 [−0.86, 2.21]. The conditional responses for L are 25.32 and 0.79. A learner with even one format emphasizing direct selection looks less vulnerable in this comparison. Mixed signs still reduce unaided success relative to uniform training.
* At 7B the other-format effect on **procedure selection** is 17.30 [16.23, 18.38]. Effects on the object and destination are 0.04 [−0.52, 0.63] and −0.12 [−0.54, 0.26]. The exact-command response is 12.88 [11.52, 14.24]. Game outcomes are measured separately, since the environment can reward a different command or reject execution of a correct one.
* At 1B the other format changes unaided completion by −9.11 and assisted by +1.92 points. The procedure effect is 16.21 [15.06, 17.24], with the object and destination again below 0.3 points in magnitude.

## Limits

Resample the same 55 rooms jointly over games, curricula, transitions, formats, histories and evaluation conditions in 10,000 draws with seed 11756. Give releases and orders equal weight. There are 504 unique games on the incoming panel across the three orders and 237 with novel goal triples across 581 eligible observations. We condition on this learner and these curricula. This tests two trained serializations of the same commands. We have no evidence here about a new language or a previously unseen interface. The skill supervision is the intervention in this study. In [835](835_results.md) it is the pairing of assistance in rehearsal. A shared empirical pattern is that testing only the assisted agent hides most of the response. Neither experiment establishes that a particular learned strategy beats uniform training.
