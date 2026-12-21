# A changing action ranking has little effect on the full-command agent

20 December 2026, 23:34 UTC · [Design](776_pre.md) · [Split and advice quality](776_results.md) · [7B](../results/program/780/olmo7/all/effects.csv) · [1B](../results/program/780/olmo1/all/effects.csv) · [Scoring code](../src/score780.py)

The tool-menu interaction does **not** transfer clearly to this BabyAI agent. The agent chooses a high-level command anew at every turn. A program learned from demonstrations moves a recommendation to the first line of its menu. The initial recommendation comes from a decision list, with a memory vote as fallback. Every command remains legal in both presentations. We verify every step in fresh simulator resets. No provided procedure chooses actions on behalf of a model that returns an invalid answer.

N is the neutral state-hash ordering. R is the current learned ranking. B alternates both in replay and S retains the earlier ranker. All four histories encounter both views in the same order on incoming demonstrations. Only the rehearsal of the 512 earlier decisions changes. Each row below gives game success as a percentage. The first letter in a column is the rehearsal policy and the second is deployment.

| Model and group | NN | NR | RN | RR | BR | SR | (RR − RN) − (NR − NN), pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B earlier, 224 | 91.1 | 90.6 | 90.6 | 91.5 | 92.4 | 92.9 | +1.34 [−1.34, 4.46] |
| 7B harder, 224 | 63.4 | 62.5 | 63.8 | 62.5 | 58.9 | 61.2 | −0.45 [−4.46, 2.68] |
| 7B untrained, 448 | 60.3 | 60.5 | 60.0 | 60.7 | 60.7 | 60.0 | +0.45 [−1.56, 2.46] |
| 7B all, 896 | 68.8 | 68.5 | 68.6 | 68.9 | 68.2 | 68.5 | +0.45 [−1.45, 2.23] |
| 1B earlier, 224 | 91.5 | 93.3 | 92.4 | 92.4 | 92.0 | 92.0 | −1.79 [−4.02, 0.00] |
| 1B harder, 224 | 62.1 | 62.1 | 63.4 | 62.5 | 60.7 | 60.7 | −0.89 [−4.46, 2.68] |
| 1B untrained, 448 | 58.7 | 58.5 | 58.7 | 58.7 | 58.5 | 58.7 | +0.22 [−0.45, 0.89] |
| 1B all, 896 | 67.7 | 68.1 | 68.3 | 68.1 | 67.4 | 67.5 | −0.56 [−1.56, 0.56] |

The first row was the primary test. The earlier minus harder contrast at 7B is +1.79 points [−1.79, 5.36]. At 1B it is −0.89 [−4.46, 3.12]. Intervals use 10,000 paired draws of the 32 seed indices and condition on the selected levels, demonstrations and fits. The 28 levels share goals and layouts across conditions. [Each 7B level](../results/program/780/olmo7/all/levels.csv) and [1B level](../results/program/780/olmo1/all/levels.csv) is retained.

## Did the agent even use the suggestion?

Across the 896 first decisions, the current ranking changes the first listed action on 412. The N and R learners at 7B change the command they actually send on just five and six layouts respectively. At 1B the counts are seven and twelve. On the 93 earlier layouts with a reordering at the start, neither primary 7B learner changes its command. At 1B each changes once. [7B command pairs](../results/program/780/olmo7/all/changes.csv) · [1B command pairs](../results/program/780/olmo1/all/changes.csv).

Of the 896 layouts, 220 have missions unseen in successful teaching episodes. The NN, NR, RN, RR scores on those are 55.9, 55.9, 55.5, 55.5% at 7B and 51.8, 52.3, 53.2, 53.6% at 1B. Only nine of these are from earlier levels and all nine succeed in each of the four conditions at both sizes. There is little information here about genuinely new instructions in the primary population.

## Practical scale

Always executing the first ranked command solves 56.8%. A fixed hand-coded policy solves 66.6%. At 7B, RR exceeds the latter by 2.23 points [0.78, 3.68] and NN by 2.12 [0.67, 3.57]. At 1B the corresponding differences are 1.45 [−0.56, 3.46] and 1.12 [−0.45, 2.68]. When R is rehearsed, using only rules or only the memory vote instead of the combination changes earlier success at 7B by −0.45 and 0 points respectively. The ranking's incremental value is uncertain. Many suggestions already agree with the language model.

[Complete 7B costs](../results/program/780/olmo7/all/means.csv) for RR average 2,530 input and output tokens, 21.05 interface actions including listing legal commands, and 26.59 native steps. A mean 99.5% of commands within the game are valid. Success within 12 commands is 61.5% and mean reward 0.638. [1B](../results/program/780/olmo1/all/means.csv) averages 2,584 tokens, 21.05 interface actions, 28.16 native steps, 99.1% valid, 61.7% solved within 12 commands and 0.632 reward. The action horizon still applies to failures apart from simulator truncation. The fixed policies consume no model tokens.

The [follow-up](794_pre.md) changes what the model learns to emit while keeping the displayed prompt and the commanded behavior identical at training time. A result that depends on the answer representation would narrow the conditions for generalization.
