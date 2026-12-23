# 1175 · Where advice appears matters for OLMo more than Qwen

[Protocol](1175_pre.md) · [Matched design](1174_results.md) · [Paired data](../results/program/1175/primary.json) · [Analysis](../src/report1175.py)

Each learner practiced 1,776 commands with 888 displayed suggestions, four per training game. Between conditions, we held the complete multiset of suggestion strings constant, kept the verb histogram at each practice position constant, and used the exact same supervised commands, order, initial parameters, update count, and prompt and response token totals within each pair. The suggestion points to the demonstrated destination 296 times in one schedule and 411 times in the other. All suggestions come from the original empirical archive on the actual observed histories.

| Model and development panel | Fewer matches, alone | More matches, alone | Difference in percentage points [95% interval] | With help, fewer / more | Interaction [95% interval] |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B, original | 86.11% | 72.78% | +13.33 [4.39, 24.41] | 93.61 / 90.56% | +10.28 [0.88, 21.32] |
| Qwen3-8B, original | 94.17% | 95.00% | −0.83 [−3.41, 1.68] | 96.67 / 96.39% | −1.11 [−4.09, 1.82] |
| OLMo 3 7B, second | 80.28% | 66.67% | +13.61 [4.32, 23.43] | 94.44 / 91.11% | +10.28 [−1.50, 22.71] |
| Qwen3-8B, second | 97.22% | 95.56% | +1.67 [0.00, 4.62] | 97.22 / 98.06% | +2.50 [−0.50, 5.78] |

The original 120 games are primary. The further 120 are from Study 1166. Each interval uses 10,000 paired resamples of both rooms and training seeds. Three fits give limited information about seed uncertainty. The unaided differences by seed 115401, 115402, 115403 are +13.33, +5.83, +20.83 on OLMo and −1.67, −1.67, +0.83 on Qwen for the original panel. On the second they are +11.67, +6.67, +22.50 and +0.83, +3.33, +0.83 respectively. The interaction subtracts the assisted difference from the unaided difference.

On OLMo the low-match schedule cuts unaided cost by 5.60 moves and adds 8.89 points of success within ten on the original panel. On Qwen the same changes are −0.28 moves and zero points. The finding is heterogeneous. The near-ceiling success of both Qwen students leaves little headroom. This does not establish that a model learns every aspect of a skill equally well.

The matched design rules out simple changes in the amount of supervision, displayed suggestion vocabulary or broad action timing. It still places a hint on 309 search decisions in one arm and 398 in the other. The actual histories receiving the hint change. The result alone cannot establish that semantic agreement causes the difference. Compare the separately planned content exchange, exposure to exact commands and simple random masking before claiming a remedy.

Analysis job 7927115 used `src/report1175.py primary bx018 bx019 bx023 bx028 bx030 bx032`. The earlier one-seed bookkeeping check initially omitted the Qwen wrapper and thinking flag from the expected source record. Job 7926797 checked both after the correction. No score or hypothesis was changed by that correction. Each of the twelve independent fits was deployed four ways and then verified by a separate simulator replay. The resulting 5,760 episodes come from 240 task starts.
