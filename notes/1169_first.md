# 1169 · Qwen3-8B learned the same successful actions in six conditions

[Protocol](1169_pre.md) · [Experimental worker](../src/qwen1169.py) · [First results](../results/program/1169/first.json) · [Paired analysis](../src/report1169.py) · [Benchmark checkpoint](../env/qwen3.json)

The unmodified instruction checkpoint and five fitted policies acted without the helper on the 120 development games from Study 1154. The five fits shared 222 successful games and all 1,776 target commands in identical order. All used H100, bfloat16, seed 115401, native nonthinking chat formatting and rank 8 LoRA. The full forward and the training readout agreed exactly on the logit check. Every model generated its own literal commands. Deployment cost counts a failure as 50 moves.

| Practice | Within 10 | Within 50 | Mean cost | Invalid / issued | GPU |
|---|---:|---:|---:|---:|---:|
| Unmodified instruction model | 14 | 21 | 42.63 | 1,571 / 5,116 | 7924671 |
| Never show hints | 84 | 113 | 12.43 | 23 / 1,491 | 7924667 |
| Always show hints | 31 | 68 | 29.67 | 1,268 / 3,560 | 7924669 |
| Hide on matching search decisions first | 90 | 113 | 11.55 | 24 / 1,386 | 7924675 |
| Random half | 88 | 112 | 11.44 | 20 / 1,373 | 7924673 |
| Show on matching search decisions first | 50 | 90 | 24.05 | 495 / 2,886 | 7924677 |

Never showing a hint during practice produced 46 wins the always-hinted student missed and cost one win in the other direction. The 37.50 percentage point gap has a 95% paired room interval of [26.96, 48.03]. The gap within ten moves is 44.17 points [31.36, 55.83]. Never showing hints saves 17.24 actions per task [12.83, 21.54]. Many of the mistakes are inadmissible commands, motivating the constrained-controller comparison.

The last three fits each displayed exactly 888 suggestions. Hiding help first where the suggestion matched the target search destination beat showing it there first by 19.17 points [9.84, 28.10], with 25 new wins and two losses. Against random placement it gained two wins and lost one, a difference of 0.83 points [−1.96, 3.47]. Random placement itself lost one net win against omitting all help, with mean cost 0.98 step lower [0.06, 2.05]. These data support a consequential role for the training context. They do not establish that identifying helpful steps beats the simple alternatives.

Each GPU result has an independent CPU replay of prompts, training receipts, action tokens, state transitions and final outcomes. Job 7925313 assembled the first report. Intervals resample the 46 rooms 10,000 times with paired outcomes at fixed fits. This is one seed, a reused training-source panel and a memory-guided expert. The full interaction requires restoring the helper to the same fitted agents.
