# Does updating a rehearsal prompt help outside household skills?

20 December 2026 · [Literature and source split](687_results.md) · [Training and scoring plan](689_pre.md) · [Trainer](../src/call690.py) · [Scorer](../src/answers693.py)

**Yes for this transfer test.** In a five-order experiment, 7B complete API calls rose from 49.26% when rehearsing the original prompt to 60.49% with the current signatures. The same systems were practically tied on first arrival. The strongest cheap alternative omits signatures entirely. Its 58.18% limits the case for requiring the list at deployment. At 1B the list-free system performs better.

## What was predicted

Google's original Schema-Guided Dialogue training data provide eight of the 15 services in a [common continual dialogue setup](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/mytrain.py#L95-L119). We projected all five published orders onto those services. The model gets the text of the conversation so far and knows that a call is due. It generates an unrestricted method name and JSON parameter map with greedy decoding. There is no service ID or forced schema. Complete credit requires the exact method and string-valued argument map, an end token and no extraneous text. We reject duplicate keys and ignore key order. The stricter canonical serialization check gives the same qualitative comparison.

All policies use 400 teaching calls from 192 dialogues, the same 96-entry archive, one earlier call per incoming call after the first service and two passes per update. We assess 520 calls from 256 separate dialogues, with 32 dialogues per service. These are held out from fitting **within the training source**. We average first within dialogue, then across dialogues, services and the five orders. At arrival evaluate the incoming service immediately after its update. At the end re-evaluate all eight services under the resulting weights. Each final service's own arrival is also its end assessment. The analysis treats the two panels separately.

## Main result

| Model | Rendering at practice and deployment | Complete on arrival | Complete at end | Right method at end | Valid syntax at end |
|---|---|---:|---:|---:|---:|
| 7B | A, original practice and current deployment | 63.29 | 49.26 | 86.13 | 99.62 |
| 7B | M, current at both | 63.31 | 60.49 | 96.84 | 99.86 |
| 7B | N, neither shows a catalogue | 57.96 | 58.18 | 91.91 | 99.90 |
| 1B | A | 47.92 | 26.74 | 67.26 | 99.75 |
| 1B | M | 47.66 | 42.12 | 89.90 | 99.62 |
| 1B | N | 45.18 | 45.18 | 90.35 | 99.36 |

These are percentages. Each order starts from OLMo 2 Instruct with a newly initialized rank-eight adapter. The 7B final M minus A difference is the registered primary outcome. Intervals use 10,000 paired resamples of dialogues within services with shared draws across orders, calls and arms. They describe sampling within these eight service cohorts, conditional on the fitted models.

| Contrast, percentage points | M − A at 7B | M − A at 1B |
|---|---:|---:|
| End complete call | **+11.23 [9.19, 13.27]** | +15.37 [13.40, 17.38] |
| On arrival | +0.02 [−0.92, 0.98] | −0.26 [−1.15, 0.65] |
| End method choice | +10.70 [9.38, 12.04] | +22.64 [20.81, 24.46] |
| End complete call absent from teaching set | +11.61 [9.4, 13.9] | +14.71 [12.6, 16.9] |
| End on all earlier services | +13.04 [10.7, 15.3] | +17.45 [15.2, 19.7] |
| Final service alone | −1.41 [−4.4, 1.7] | +0.83 [−1.6, 3.5] |

At 7B the five final M minus A effects are +19.4, +5.0, +18.1, +9.2 and +4.4 points. Removing any one service gives +10.0 to +12.8. Every individual service mean favors M, with rental cars close to tied. At 1B the order differences are +9.6, +11.5, +24.9, +14.7 and +16.1. Restricting to 469 of 520 calls with previously unseen method–parameter combinations retains the effect. Restricting to the first call of each dialogue gives +9.84 points at 7B. Direct call-weighted scores at 7B are 47.58%, 59.23%, 57.12% in A, M, N order. Canonical format scores under the main weighting are 48.42%, 59.71%, 57.71%.

## The inexpensive alternative

M minus N at the end is +2.32 [−0.42, 5.03] points at 7B and −3.06 [−5.51, −0.71] at 1B. The smaller reader favors N in every order. At 7B the two services with shared method names (both hotel services) favor N by 5.42 points, whereas services with distinct method names favor M by 4.90. This is a secondary contrast on only two shared-name services. It cannot establish that name collisions explain the difference.

The mean prompt size at the final readout for A and M is 527.9 tokens, compared with 194.9 for N. All use the same training examples, learning schedule and response token counts, averaging 195.2 optimizer steps and 44,478 supervised tokens per stream. A, M and N use 544,943, 614,175 and 300,630 training input tokens on average. M costs **12.7% more training input tokens than A**. Use length controls and report total inference costs. A mechanism test in which [length is held fixed](686_results.md) is available on household tasks.

The result shows a gain from changing rehearsal inputs, replicated across tasks whose answers are still valid. It does not establish that the whole effect is caused by a shortcut, that current rendering beats the strongest alternatives, or that showing a list is always worthwhile. These are generated calls. We neither executed a service nor measured dialogue state tracking or live interaction. The five orders share evaluation dialogues, each condition has one training seed and the service selection is dictated by the original training split.

[7B estimates](../results/program/693/7/12345/main/means.csv) · [7B paired effects](../results/program/693/7/12345/main/effects.csv) · [Service detail](../results/program/693/7/12345/main/strata.csv) · [Cost detail](../results/program/693/7/12345/main/budgets.csv) · [1B estimates](../results/program/693/1/12345/main/means.csv) · [1B paired effects](../results/program/693/1/12345/main/effects.csv)

