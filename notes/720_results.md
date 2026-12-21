# Similar answers with incompatible ways of using the agent

20 December 2026 • [Planned contrasts](718_pre.md) · [Training](712_results.md) · [Reconstruction](../src/roster718.py) · [Reruns](../src/interface719.py) · [Planned analysis](../src/responses720.py) · [Additional paired analysis](../src/paired724.py)

## Which wrong skill becomes more attractive?

The primary 7B result is **inconclusive**. Use the same final adapter to answer requests for previously introduced tools. Present the repertoire up to release t and then add the next release. Ask whether the agent selects a wrong tool introduced in t more often when t is the last displayed cohort. Both the correct tool and all the wrong tools being tracked remain on the screen. The two comparisons use t = 2 and 3, numbering from one. They contain 192 and 400 queries, of which 192 occur twice. Average the two release comparisons equally, with equal API weights inside each.

| OLMo 2 | A shift | M shift | Primary A minus M shift [95%] | A minus M change in exact success |
|---|---:|---:|---:|---:|
| 7B | +7.14 | +2.66 | +4.48 [−0.69, 10.94] | +8.25 [3.20, 15.07] |
| 1B | +20.75 | +4.14 | +16.61 [5.85, 30.47] | +5.18 [−1.04, 12.27] |

The first column subtracts the longer-list choice rate from the shorter-list rate. A practices using the historical list during replay, M practices on the current list. A third system N learns with no list and was never taught to see an inventory. Its wrong-tool shifts are +1.79 at 7B and −17.41 at 1B. See [7B](../results/program/720/7/ste/0/display_effects.csv) and [1B](../results/program/720/1/ste/0/display_effects.csv). All intervals in this study resample APIs within their original cohorts, sharing draws across systems and list changes. They condition on one order, training draw and fitted adapter per method.

## Can the archive restore the old list?

Rank the 120 retained examples by lexical similarity and display the catalogue from the closest example’s date. Include no example in this Past prompt. Matched keeps all names from the same arrival cohort and fills the remaining places with uniformly hash-ordered names from the current catalogue. The lists have the same number of entries for every request, though tokens differ. The 800 held-out requests have 388 identical lists. The reference method is on both for 642 requests and on both **with distinct lists** for 316.

| Full-call accuracy (%) | Full | Past | Matched | Cohort | Single | Full + closest example | None |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B A | 40.63 | 43.75 | 43.38 | 38.13 | 30.25 | 40.50 | 0.75 |
| 7B M | 51.13 | 43.38 | 44.50 | 36.88 | 29.00 | 45.88 | 0.75 |
| 7B N | 17.50 | 18.75 | 19.25 | 23.38 | 34.88 | 33.25 | 51.88 |
| 1B A | 30.50 | 38.50 | 34.88 | 31.75 | 13.00 | 31.88 | 0.25 |
| 1B M | 40.13 | 37.25 | 36.88 | 31.25 | 10.50 | 40.50 | 0.25 |
| 1B N | 2.38 | 5.50 | 4.38 | 8.63 | 24.63 | 9.13 | 38.13 |

The planned A minus M interaction for Past minus Matched is **+1.50 [−0.50, 3.75]** at 7B and +3.25 [1.37, 5.50] at 1B. On the descriptive 316-request subset it is +4.53 and +8.62. The subset uses reference labels and contains 32 APIs. At 7B the original A with Past still trails ordinary M with Full by 7.38 points [2.37, 12.62]. The 7B live-replay learner loses 7.75 points [2.12, 13.63] if it uses Past. Reconstructing the earlier list does not look like a strong practical method.

## A large secondary contrast

The same 7B model M that can issue 409 exact calls with a list manages six when the list is removed at deployment. N makes 415 correct calls with no list and only 140 when given the list. A direct comparison of the two matched regimes, 409 against 415, hides this. This observation emerged while testing the earlier hypotheses. The interaction below is **post hoc**, even though both controls were included in the planned interventions.

| Model | Full minus None, M | Full minus None, N | Difference [95%] | M Full minus N None |
|---|---:|---:|---:|---:|
| 7B | +50.38 | −34.38 | +84.75 [67.38, 102.63] | −0.75 [−5.13, 3.63] |
| 1B | +39.88 | −35.75 | +75.63 [57.50, 94.25] | +2.00 [−4.13, 8.00] |

The interaction subtracts two changes, so its possible range is ±200 points. At 7B, adding the list to N repairs 27 calls and breaks 302. Adding it to M repairs 403 and breaks none. Of the two matched systems' wins, 55 belong only to M Full and 61 only to N None. [7B effects](../results/program/724/7/ste/0/effects.csv) · [1B effects](../results/program/724/1/ste/0/effects.csv).

**What failed?** At 7B, M with no list still produces a syntactically valid call 81.88% of the time, yet it predicts a legal method on only 16 requests. Those are all for a single API out of 50. With Full it predicts correct method names for 48 distinct APIs. N without a list covers 47. These are counts of names for which at least one prediction is right. [7B coverage](../results/program/724/7/ste/0/coverage.csv) · [1B coverage](../results/program/724/1/ste/0/coverage.csv). The instruction with a list includes a heading. Removing the list also changes the length, position of the user request and prompt structure. This is a test of deployment dependence. It does not isolate copying, prove erasure from the weights or establish the way to learn.

We reran every condition, including unchanged ones, after regrouping the prompts for efficient generation. For the 7B original prompts, response text and stop behavior agreed on 776, 782 and 777 of 800 for A, M and N. Method strings changed on seven, three and three. All three exact-call totals reproduced. At 1B totals changed by −3, −2 and +1 calls. Compare [7B reruns](../results/program/720/7/ste/0/checks.csv) and [1B reruns](../results/program/720/1/ste/0/checks.csv). Use rerun-to-rerun pairs for inference. The records contain 6,622 distinct prompts per system after grouping 8,000 view assignments. [Fees](../results/program/720/7/ste/0/fees.csv).

## Consequences for the paper

[PIPE](https://proceedings.mlr.press/v306/gu26g.html) and [CIPR](https://arxiv.org/abs/2610.20576) rule out a generic claim that post-training can teach interface dependence. A more specific prediction is that two skills learned under the **same interface distribution** can need different lists at deployment solely because the model practiced them with different list access. [Earlier controlled pairing](697_results.md) and the next crossed experiment should be evaluated against this prediction. In particular, an absent catalogue is a severe intervention. A result of equal interest would concern changes between realistic tools and lists that preserve all correct choices. No API calls were executed. Official validation and test data remain outside this study.

## Dialogue is a useful counterexample

On the five eight-service SGD orders, the same policy of displaying the catalogue from the nearest saved example **outperforms the refreshed learner on average**. All methods see the same 96 saved calls, weights fixed per policy and a registry of available declarations. Past presents no example. The policy cannot use the correct service ID. This is a transfer check using the same dialogue assessment panel as [693](693_results.md). Weights are equal across order, service, dialogue and then calls within a dialogue. Intervals resample the 256 dialogues within services with shared draws across conditions and orders.

| Full-call accuracy (%) | Full | Past | Matched | Cohort | Single | Full + closest example | None |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B A | 49.47 | **63.34** | 56.98 | 58.37 | 54.72 | 49.82 | 0.09 |
| 7B M | 60.54 | 60.35 | 58.73 | 56.08 | 53.32 | 56.18 | 0.20 |
| 7B N | 30.87 | 38.31 | 38.56 | 48.69 | 53.05 | 43.78 | 58.13 |
| 1B A | 26.56 | 45.05 | 36.84 | 36.01 | 34.20 | 29.30 | 0.00 |
| 1B M | 42.18 | 43.33 | 41.18 | 34.68 | 34.95 | 37.30 | 0.00 |
| 1B N | 13.07 | 18.11 | 17.43 | 27.52 | 28.96 | 27.30 | 45.30 |

* A with Past minus M with Full is **+2.80 [0.54, 4.99]** points at 7B and **+2.86 [0.40, 5.23]** at 1B. At 7B the differences by order are −4.82, +8.20, +5.73, −0.33 and +5.21. Relative to N with None the changes are +5.21 [1.95, 8.44] and −0.25 [−3.28, 2.63]. A with Past is also close on average to the 63.37% obtained by M with retrieval during both learning and deployment in [the earlier experiment](693_schedules.md). A comparison against M alone would overstate the method.
* For 7B A, Past gains 13.87 [11.24, 16.48] over Full. For M the same difference is −0.19 [−2.19, 1.78]. Past costs about 395 input tokens per call versus 527 for Full. Matched costs 390. The correct name is visible in 97.25% for Past and 97.62% for Matched. These matching controls do not guarantee equal coverage of signatures.
* The planned A minus M difference for Past minus Matched is **+4.74 [3.42, 6.05]** at 7B and **+6.05 [4.56, 7.58]** at 1B. Each of the five orders is positive at both sizes. In the 1,862 of 2,600 order-call instances with the right method visible in both, and different Past and Matched displays, this interaction is +6.31 and +8.34 descriptively. This subset uses gold outcomes. The full-panel 7B interaction is +5.53 on earlier services and −0.78 on the latest.
* The wrong-cohort contrast remains weak at 7B. It is +0.10 [−0.05, 0.27] points, versus +0.84 [0.38, 1.28] at 1B. Two hotel services share method names. The second introduces new signatures only. That release has no new wrong name to select. It occurs at positions 7, 8, 4, 7 and 8. Three of 30 interior comparisons therefore have a structural zero. The corresponding differences in exact-call change are +3.81 [2.84, 4.80] and +3.80 [2.89, 4.72].
* Removing the list from M costs 60.35 [56.92, 63.82] at 7B. Adding it to N costs 27.26 [23.90, 30.57]. This large contrast still involves an interface never seen in training. The next [crossed replay study](727_pre.md) keeps both interfaces in every training batch.

Each arm has 520 distinct calls evaluated in five orders. Regrouped responses reproduced text and stop state on 2,538, 2,542 and 2,539 of 2,600 for A, M and N at 7B. Net correct changes were +4, zero and −3. At 1B the net changes were −5, +7 and +4. We compare policies within the reruns. These data suggest that a harness can recover information through a past list under some conditions. The result reverses on STE. A deployable rule that resolves the reversal remains open.

[7B policy means](../results/program/720/7/sgd/12345/final_means.csv) · [1B policy means](../results/program/720/1/sgd/12345/final_means.csv) · [7B interactions](../results/program/720/7/sgd/12345/final_effects.csv) · [1B interactions](../results/program/720/1/sgd/12345/final_effects.csv) · [7B direct comparisons](../results/program/724/7/sgd/12345/effects.csv) · [1B direct comparisons](../results/program/724/1/sgd/12345/effects.csv).
