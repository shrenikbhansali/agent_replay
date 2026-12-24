# Rewarding a solution outside the displayed pair restores some repairs

[Protocol](1241_pre.md) · [Three-answer population](1241_inventory.md) · [All paired flags and estimates](../results/program/1241/sql_first.json) · [Standalone analysis](../src/score1241.py)

Study 1241, Spider training, paired seed 119301. CPU jobs 7951543 and 7952353 reconstructed the original adapters and recomputed all estimates. The direction of the **conditional** effect is clear in this first seed. Full-task utility varies by student and benchmark. The original three-seed tests remain open.

Each of 512 Spider training problems has three distinct answers that pass the strict execution check. Present every ordered pair of them and supervise all three possible targets on the same teacher-forced sequences. For each displayed pair Visible gives weights (3, 3, 0) to first, last and absent answers, Hidden gives (0, 0, 6) and Independent gives (2, 2, 2). Every update has identical forward inputs including zero-weight rows. Each of the three correct targets receives the same total credit across treatments. Each ordered prompt preserves its own mass. The association between what is shown and what receives credit changes. Both proposals are correct throughout this training.

## Recovery on two failed proposals

K counts the original solvers' passing answers, before applying any student. Percent success below averages two orders. Differences are points. The last two columns compare Hidden against Visible with 10,000 paired database draws. The final column restricts to pairs that both execute and whose references are scorable.

| Task, K = 0 | Student | Base | Visible | Independent | Hidden | Gain [95%] | Executable pair gain [95%] |
|---|---|---:|---:|---:|---:|---|---|
| Spider, 202 | OLMo | 6.68 | 0.00 | 1.24 | 16.58 | 16.58 [11.59, 24.65] | 12.05 [7.02, 18.97] |
| Spider, 202 | Qwen | 8.17 | 0.00 | 0.99 | 25.00 | 25.00 [17.70, 35.92] | 28.12 [17.44, 40.71] |
| BIRD, 816 | OLMo | 2.57 | 0.00 | 0.43 | 5.09 | 5.09 [3.17, 7.49] | 7.68 [4.20, 12.37] |
| BIRD, 816 | Qwen | 6.68 | 0.00 | 0.55 | 11.58 | 11.58 [7.63, 16.25] | 18.42 [12.67, 24.73] |

The executable subgroup has 112 Spider and 228 BIRD questions. Hidden recovers some cases even when there is no obvious execution error to exploit. Independent is a revealing control. Conditional on each problem it assigns credit independently of the proposed answers. Yet its recovery rates are low. The exact identity between its loss and a weighted combination of the other two losses does not extend to generated answers.

## All problems

| Task | Student | Base % | Visible % | Independent % | Hidden % | Hidden − Visible [95%] | Exact copying V / I / H (%) |
|---|---|---:|---:|---:|---:|---|---|
| Spider | OLMo | 64.41 | 66.54 | 68.09 | 67.36 | 0.82 [−2.34, 4.31] | 99.76 / 88.68 / 2.47 |
| Spider | Qwen | 76.55 | 67.99 | 71.91 | 76.64 | 8.66 [5.59, 11.45] | 99.81 / 93.09 / 1.45 |
| BIRD | OLMo | 28.94 | 31.55 | 30.02 | 24.64 | −6.91 [−9.51, −4.25] | 95.70 / 82.66 / 2.18 |
| BIRD | Qwen | 46.54 | 32.56 | 35.98 | 39.31 | 6.75 [3.45, 10.52] | 95.24 / 91.26 / 1.34 |

The two OLMo policies illustrate why fewer copied answers alone is a poor objective. On BIRD the gain from rescues contributes +2.71 points to the whole task, but the change on single successes contributes −6.06 and the change on double successes −3.55. Even the Qwen improvement on BIRD leaves Hidden 7.23 points below Base. Simple solver selection with executable fallback scores 76.40% on Spider and 44.39% on BIRD. This result supports a causal effect of training credit on recovery and copying. It does not show that these students can tell **when** proposals are wrong, nor that training with Hidden always improves the system. Only the initial seed has been measured here.
