# Refreshing replay as 50 tools arrive

20 December 2026 · [Source and reconstruction](707_literature.md) · [Split](709_pre.md) · [Planned comparisons](710_pre.md) · [7B results](../results/program/712/7/A_M_N/effects.csv) · [1B results](../results/program/712/1/A_M_N/effects.csv) · [Scorer](../src/grade712.py)

On a four-round, 10% rehearsal adaptation of [STE, ACL 2024](https://aclanthology.org/2024.acl-long.570/), updating the tool list shown with the past example increases 7B complete calls on earlier tools from 195 to 279 of 592. The list-free model gets 286. The advantage of the list appears mainly on incoming tools. **Which interface to expose is a separate question from whether to update stored inputs.**

## What we measure

The original STE teaching source supplies four disjoint tool batches. Draw 24 teaching records and 16 disjoint evaluation records per API. All 50 original APIs remain. Their mixed-case names can include spaces and punctuation. Never expose the raw single-item list, per-row description or the observation to the agent. A and M see a catalogue of all tools available at the relevant stage. A shows the original catalogue during training on old examples. M shows the current one. Both use the current list in assessment. N omits the catalogue throughout. All receive only the request and the output specification apart from the list. There is no constrained decoding.

Every model uses identical teaching request IDs and answer strings. Apply the fixed 10% draw to each older teaching batch, following the sampling code. Present all selected items at every subsequent stage. The 29, 60 and 89 earlier records in rounds two to four give 178 rehearsal positions before the two passes. There are 176 optimizer steps and 44,164 training output tokens. The evaluation matrix contains 1,984 generation attempts per condition over four cumulative readouts. The same records occur at multiple stages, so we report each outcome at its relevant stage and treat 800 requests as the maximum panel.

Exact means the model stops normally with the exact case-sensitive API and typed JSON object. Object key order does not matter. Duplicate keys, extra output, incorrect types and malformed calls all fail. The [parser test](../logs/ed-test712-7852819.log) includes 12 hand-checked cases and round trips all 1,200 teacher calls. A single template and one adapter initialization are used. This is a train-source transfer experiment. We made no service requests, used no official evaluation files and omitted STE's generic Flan examples, final answers, new vocabulary entries and observation-conditioned response training.

## Complete calls as a percentage

| Model and rendering | Incoming batch immediately after training | Earlier 37 tools at end | All 50 tools at end | Right method on earlier tools | Latest-batch method on earlier requests |
|---|---:|---:|---:|---:|---:|
| 7B A | 60.00 | 32.94 | 40.63 | 58.28 | 23.82 |
| 7B M | 59.13 | 47.13 | 51.13 | 78.55 | 12.50 |
| 7B N | 50.13 | 48.31 | 51.88 | 77.87 | 10.14 |
| 1B A | 52.63 | 21.28 | 30.88 | 36.99 | 52.20 |
| 1B M | 52.50 | 34.46 | 40.38 | 65.71 | 21.28 |
| 1B N | 40.63 | 33.11 | 38.00 | 55.24 | 21.96 |

The primary change M minus A is +14.19 [5.07, 23.82] points on earlier tools at 7B and +13.18 [3.38, 23.31] at 1B. The 7B earlier condition improves on 19 APIs, declines on five and ties on 13. In arrival order, scores on the first three batches change from 24.48% to 35.94%, 42.31% to 62.02%, and 31.25% to 42.19% respectively. On the final batch both get 62.50%. The paired 10,000-draw interval resamples APIs within each arrival batch, conditional on the fit, the example draw, and these four batches. It cannot measure variation in the choice of tasks or training seed.

The 7B M minus N difference is −1.18 [−7.09, 4.90] on earlier tools and +9.00 [3.88, 14.13] on incoming tools. At 1B the same contrasts are +1.35 [−6.09, 8.61] and +11.88 [6.25, 17.75]. At the final 7B readout a request uses 498.63 input tokens with the catalogue and 87.63 without it. During training M consumes 997,646 input tokens against 937,006 in A and 241,158 in N. N therefore remains a meaningful and much cheaper control. The incoming score is obtained **after** seeing a separate set of new examples. It is not a zero-shot measure.

## A strong retrieval control and two cautions

The [one-neighbor baseline](../results/program/709/neighbors.csv) with all 1,200 demonstrations gets 394/800 (49.25%) at the end and 406/800 (50.75%) at arrival. The 7B M system gets 409/800 at the end. At 1B the high-storage lookup beats all three final aggregates. With just the fixed 120 retained records, nearest neighbor gets 220/800 (27.50%) at the end. The final fit has only rehearsed from the 89 records retained before the last stage. The lookup can use the new stage's retained records as well.

* Of 800 evaluation requests, 641 have previously demonstrated complete calls. Of 297 empty argument maps, 296 are in that group. On the **158 new, nonempty calls**, the 7B A, M and N scores are 34, 49 and 53 correct under request weighting. The corresponding rates averaged equally over the 31 represented APIs are 16.67%, 25.17% and 26.75%. The M minus A interval on that scale is +8.49 [1.47, 16.24]. A nearest-neighbor copy has zero chance of producing any of those unseen calls by construction.
* The sampled buffer misses three of the earlier APIs. In the 34 represented APIs M minus A is +17.28 [9.19, 26.47] at 7B. Among just 48 requests for the three missing APIs, A gets 16, M six and N zero. Selection into the sample was random and this small subgroup is descriptive. Each batch contains only one missing API. Its stratified bootstrap degenerates and cannot give a meaningful uncertainty interval. A natural next baseline is to preserve coverage of each tool at the same total capacity.

The findings transfer the original vs current comparison from household skills and dialogue to another published rehearsal schedule with simultaneous arrivals. A contribution about the best way for an agent to learn still needs a policy competitive with dropping the list and with high-coverage retrieval, and a test of interactive task success.

## The same archive can also teach through retrieval or extra practice

[7B ten systems](../results/program/712/7/A_M_N_S_P_T_L_AE_ME_NE/means.csv) · [1B ten systems](../results/program/712/1/A_M_N_S_P_T_L_AE_ME_NE/means.csv) · [7B paired contrasts](../results/program/712/7/A_M_N_S_P_T_L_AE_ME_NE/effects.csv) · [7B cost](../results/program/712/7/A_M_N_S_P_T_L_AE_ME_NE/budgets.csv)

We ran the remaining planned controls. T and L add the two closest eligible demonstrations to the prompt during practice and deployment. T reconstructs the old list and memory on earlier items, L refreshes both. AE, ME and NE cycle through the same 10% archive until prior and incoming counts match in each later update. S practices on the current material only. P adds incoming material to fill the same number of positions as standard rehearsal.

| System | 7B arrival | 7B final earlier | 7B final all | 7B new nonempty, successes / 158 | 1B final earlier | 1B final all |
|---|---:|---:|---:|---:|---:|---:|
| S | 57.88 | 22.97 | 33.00 | 30 | 17.74 | 26.38 |
| P | 59.50 | 25.34 | 34.13 | 27 | 16.39 | 27.50 |
| A | 60.00 | 32.94 | 40.63 | 34 | 21.28 | 30.88 |
| M | 59.13 | 47.13 | 51.13 | 49 | 34.46 | 40.38 |
| N | 50.13 | 48.31 | 51.88 | 53 | 33.11 | 38.00 |
| T | 59.88 | 52.53 | 55.25 | 59 | 40.03 | 44.00 |
| L | 59.63 | 56.42 | 58.13 | 64 | 46.28 | 48.63 |
| AE | 62.38 | 37.50 | 44.75 | 38 | 29.05 | 37.13 |
| ME | 62.38 | 56.25 | 58.13 | 61 | 51.18 | 53.63 |
| NE | 55.50 | 54.73 | 57.88 | 63 | 50.51 | 52.75 |

Values other than counts are complete-call percentages. The final earlier panel is 592 requests. The 158 new nonempty calls are a subset of the final 800 across all releases, weighted here by request. In the comparison with extra practice, ME−AE on earlier requests is +18.75 [10.81, 27.53] at 7B and +22.13 [14.02, 31.08] at 1B. ME−NE is +1.52 [−2.36, 5.74] at 7B and +0.68 [−1.86, 3.04] at 1B. L−T is +3.89 [0.84, 7.26] and +6.25 [2.70, 10.81], with two prompt changes at once. M exceeds P by 21.79 [10.81, 32.94] at 7B on earlier requests. Matching the number of updates does not recover this gain without replay.

**A tie with different answers.** At 7B, L and ME both solve 465 of 800. Their [request pairs](../results/program/712/7/A_M_N_S_P_T_L_AE_ME_NE/cases.csv) show 419 solved by both, 46 only by each, 289 by neither. NE solves 463. Knowing which of the three would work could cover 531, an oracle upper bound for choosing among these fixed responses. These systems need separate fitted weights, so this is motivation for an inexpensive single-adapter test of when memory helps. It would be misleading to report 531 as attainable without the cost of alternative responses or a way of knowing which one is right.

| 7B method | Earlier presentations, both passes | Steps | Padded training tokens | Mean final input tokens |
|---|---:|---:|---:|---:|
| M | 356 | 176 | 1,066,573 | 498.63 |
| N | 356 | 176 | 345,576 | 87.63 |
| L | 356 | 176 | 1,300,605 | 577.57 |
| ME | 1,824 | 264 | 1,679,919 | 498.63 |
| NE | 1,824 | 264 | 527,648 | 87.63 |

The simple list-free model with more practice is competitive on old calls and much cheaper in tokens. On incoming APIs it trails ME by 6.88 points. These are fixed fits and the same 50 APIs in the original order. This extra practice changes both update count and replay frequency. It uses no additional historical source records.

