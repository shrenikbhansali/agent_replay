# Tie conventions travel between two public collections

[Design](1232_pre.md) · [Choice of records](1232_inventory.md) · [Release audit](1231_results.md) · [All results](../results/program/1232/first.json) · [First source alone](1232_h4.md)

Exploratory first paired seed 119301. Each student was fit separately on 1,024 H4/UltraFeedback or 1,024 PRM800K phase 2 training questions. Each presented list and its reversal appear twice per optimizer step. First and Last assign the earliest and latest top-rated alternatives, respectively. All four presentations agree on a unique maximum. Every question retains the same exact target-token multiset in each update. The resulting label changes affect 286 H4 questions and 683 PRM questions. PRM includes human process ratings. Its first stored alternative never wins in this training sample. Thus a rule for accepting the earliest maximum can be learned even when it must skip an inferior proposal.

These are new aggregation tasks. H4 releases the chosen response as an SFT target. We also show the student all candidates. PRM records alternative ratings. We impose the selection rule. No claim about a downstream production model follows.

## Ranking two held-out alternatives

Compare the higher-rated and one lower-rated completion under both presentation orders, using the length-normalized conditional log probability of the complete answer. Replicate with summed log probability. Positive points mean a larger advantage for presenting the preferred response first after First than after Last, divided by two. Intervals use 10,000 paired draws over held-out question identities. Base is the original student. Average accuracy integrates both orders and is in percent.

| Training | Test | Student | Effect [95%] | Sum effect [95%] | Base / First / Last, mean % |
|---|---|---|---|---|---:|
| H4 | H4 (649) | OLMo | 25.65 [23.11, 28.20] | 25.50 [22.96, 28.04] | 65.87 / 61.63 / 61.40 |
| H4 | H4 | Qwen | 21.88 [19.26, 24.42] | 23.57 [20.88, 26.27] | 62.02 / 71.73 / 71.88 |
| H4 | PRM (294) | OLMo | 20.75 [17.69, 23.64] | 20.24 [17.35, 23.13] | 51.87 / 49.83 / 50.17 |
| H4 | PRM | Qwen | 25.17 [21.60, 28.74] | 29.59 [26.02, 33.16] | 49.66 / 58.33 / 55.27 |
| PRM | H4 | OLMo | 22.03 [19.65, 24.58] | 21.65 [19.26, 24.11] | 65.87 / 58.55 / 55.01 |
| PRM | H4 | Qwen | 34.67 [31.74, 37.67] | 34.36 [31.43, 37.37] | 62.02 / 62.40 / 63.48 |
| PRM | PRM | OLMo | 14.12 [10.20, 18.20] | 15.14 [11.22, 19.05] | 51.87 / 58.16 / 57.99 |
| PRM | PRM | Qwen | 30.10 [25.68, 34.52] | 28.23 [23.98, 32.65] | 49.66 / 67.69 / 64.46 |

The direction holds on both cross-source comparisons in each student. A large priority contrast can coexist with chance-level ranking. In particular OLMo trained on H4 scores 49.83% and 50.17% on PRM. A preference for one position leaks into the choice without improving the model's ability to recognize the better alternative.

## Free generation on separate public problems

We keep the very same trained weights and ask for new solutions under the SQL and math prompts. Each row conditions on both original proposals being available with one correct answer. Intervals resample databases or problems. Parentheses give point estimates with the strict column order or final-line grade.

| Test conflicts | H4 → OLMo | H4 → Qwen | PRM → OLMo | PRM → Qwen |
|---|---|---|---|---|
| Spider, 305 | 28.20 [22.87, 34.98] (26.89) | 15.57 [12.88, 18.01] (14.43) | 35.08 [29.32, 39.52] (32.62) | 29.51 [26.78, 32.19] (28.20) |
| BIRD, 457 | 23.85 [20.85, 27.19] (20.46) | 15.65 [13.18, 18.24] (13.68) | 31.40 [27.93, 34.23] (27.13) | 25.82 [23.35, 28.04] (22.76) |
| GSM8K, 87 | 55.17 [47.13, 63.22] (42.53) | 22.99 [16.67, 29.31] (16.67) | 50.57 [43.68, 57.47] (37.36) | 50.00 [41.95, 58.05] (36.78) |
| SVAMP, 42 | 42.86 [30.95, 55.95] (30.95) | 27.38 [17.86, 38.10] (20.24) | 47.62 [36.90, 58.33] (38.10) | 33.33 [23.81, 44.05] (26.19) |

All 16 conditional point effects are positive under either scoring. Every reader still receives two suggestions with a familiar header. A separate [three-panel study](1244_pre.md) varies the wording and changes ranking to an explicit judgment. The free-generation tasks reuse public questions and advisers from previous comparisons. The source-specific replication criteria each require three paired seeds.
