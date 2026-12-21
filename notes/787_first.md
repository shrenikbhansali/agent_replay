# Changing the loss changes which household skills need examples

20 December 2026, 23:39 UTC · [Protocol](783_pre.md) · [Matched inputs](783_checks.md) · [1B, first order](../results/program/787/olmo1/1/means.csv) · [Intervals](../results/program/787/olmo1/1/effects.csv)

**Secondary model, first curriculum.** The primary test is 7B over three curricula. This look at the first smaller model uses all five transitions, 420 incoming assessments and 1,260 earlier assessments of 504 games. Each intervention starts from the same unmodified checkpoint at each transition. The grammar, available procedures, three demonstrations at assessment, navigation memory, instructions and controller are fixed. Weights in each row differ only through practice. The agent makes one high-level choice, after which the controller interacts with the game.

| Practice | Incoming without | Incoming with | Earlier without | Earlier with |
|---|---:|---:|---:|---:|
| Uniform mixed B | 65.24 | 64.29 | 77.02 | 79.04 |
| Method emphasized without help M | 64.76 | 62.86 | 74.09 | 78.66 |
| Method emphasized with help A | 40.95 | 62.38 | 77.19 | 79.09 |
| Always aligned F | 52.14 | 67.62 | 60.20 | 80.04 |
| Reassigned P | 63.81 | 64.52 | 71.26 | 75.02 |

All numbers are simulator success percentages. The A−M change in retrieval benefit is +23.33 points [19.21, 27.33] on incoming games. Both copies see **every prompt and target exactly the same number of times**, with equal total weight for each token and each presentation. Scoring only the procedure gives +35.00 points [32.43, 37.56]. Moving loss on arbitrary tokens produces +1.19 points [−2.78, 5.19] on completed games. The double difference is +22.14 [16.40, 27.56]. The A−M change on earlier games is −2.68 [−5.41, −0.27]. The increase on the incoming group is concentrated in the cost of withdrawing examples. Direct completion falls 23.81 points and assisted completion falls 0.48.

Displaying aligned rather than reassigned examples during both passes raises the difference between assisted and direct performance by 17.26 points [14.20, 20.31] on all available games. F has 76.04% assisted success compared with 74.07% for mixed practice and 71.84% for P. Its unassisted performance is 56.66%, compared with 72.95% and 69.71%. Taken together these findings support a tradeoff. They do not establish a superior policy.

The [repeat audit](../results/program/786/olmo1/1/repeat.csv) finds identical commands on 3,341 of 3,360 checks of the unweighted update against the earlier run on identical questions. The alternative arm comparisons use the same device class. All uncertainty intervals are conditional on these fitted agents, using paired resamples of the 55 development rooms. Do not treat recurring games as independent trials.
