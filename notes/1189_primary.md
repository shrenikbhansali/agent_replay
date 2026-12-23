# 1189 · Changing 21 of 760 answers changes what a successor can do alone

[Prospective intervention](1189_pre.md) · [Inventory](../results/program/1189/inventory.json) · [Verified comparisons](../results/program/1189/primary.json) · [Analysis](../src/report1189.py) · [Original difference](1185_qrepeat.md)

The OLMo agents generated their own histories while receiving memory advice. Each solved 95 of the same tasks. Among their 760 sampled lessons, 504 pairs have identical complete observed histories and menus. On 21 of those the agents selected different commands and eventually succeeded. These are 20 distinct decisions in 20 games, including 16 initial presentations. The A collector, which had practiced with advice, took the suggested trip in 18 of 21. The I collector did so in three.

We exchanged these 21 commands at a time, both ways, for fresh Qwen3-8B students. In each fit the full sequence of prompts including advice and all 739 other answers remained fixed. Both commands were observed at exactly the same history and each had a successful continuation. The edited training data are individual lessons. Subsequent actions from the original history were retained. This does not establish that following the edited trajectory as a whole would succeed. The intervention changed output lengths by 22 tokens in opposite directions. Across the pair the target multiset is unchanged.

## Every outcome

Each pair of entries shows wins alone and wins with help out of the same 212 later ALFWorld tasks. I(A) uses I's contexts and A's command at the 21 selected positions. A(I) is the reverse. The policy sees no collector ID.

| Seed | I | A | I(A) | A(I) | Mean effect of I's command, alone (pp) |
|---|---:|---:|---:|---:|---:|
| 116801 | 120 / 185 | 56 / 192 | 83 / 187 | 103 / 196 | 19.81 |
| 116802 | 104 / 187 | 67 / 185 | 81 / 181 | 83 / 185 | 9.20 |
| 116803 | 91 / 182 | 53 / 191 | 83 / 181 | 65 / 190 | 4.72 |

The original I−A difference averaged +21.86 pp [13.08, 32.12] across these seeds. The exchanged I(A)−A(I) difference is −0.63 [−10.07, 10.19]. The ranking reverses in the first seed and the second by two games, but persists in the third. There is no reliable reversal on average.

The estimand B takes half the difference of these two gaps. In each context it asks how much better it would be to learn the I command at those 21 positions. The effect is **+11.24 points [3.84, 20.14] unaided** and **+0.63 [−1.65, 2.71] helped**. Their difference is +10.61 [2.46, 19.62]. Independently in A contexts, adopting I commands changes unaided performance by +11.79 [3.44, 22.11]. In I contexts, keeping the I commands is worth +10.69 [2.88, 19.70]. Paired wins gained / lost from editing A are 51 / 4, 21 / 5, 22 / 10 across seeds. The corresponding gains / losses from editing I are 12 / 49, 11 / 34, 11 / 19.

On the same unaided comparison, B for success in ten commands is +10.22 points, for capped cost −4.79 moves and for illegal responses −5.74. These counts suggest substantial changes in execution. They do not isolate the reasons why an action became illegal. All intervals resample 36 rooms and three fit seeds jointly, 10,000 draws, with the two collectors fixed. Differences in interval endpoints for unedited conditions from Study 1185 reflect the resampling seed.

## Remaining uncertainty

The complementary mean effect of all other history differences is +10.61 points [5.83, 16.36] on the same unaided outcome. A small set of answers is influential and substantial signal remains elsewhere. The design deliberately selects disagreements. Matching a recommendation and choosing a particular next destination both change together. Comparing the same exchanges with suggestions omitted during imitation and on the [shopping histories](1196_pre.md) is important. The [repeatability study](1197_pre.md) examines variation even at identical nominal seeds. These experiments are development studies.

The first report ran on job 7929156. The complete analysis ran on 7929642 with the original reports' bx001 bx002 bx020 bx021 bx025 bx026 bx050 bx051 bx052 bx053 and the exchange fits bx055 bx056 bx058 bx059 bx060 bx061.
