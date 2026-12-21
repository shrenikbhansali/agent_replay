# Writing a successful BabyAI trajectory into three places

20 December 2026. [Protocol](510_pre.md) · [Earlier experience](507_results.md) · [Reader](../src/skill510.py) · [Verifier](../src/verify510.py) · [Fixed controllers](515_results.md).

Each of four agents starts from its **own** earlier F-controller successes on 448 games. F below means frozen weights and T means an adapter trained on those earlier decisions. P uses the ordinary menu, M shows two historical sequences, H binds and executes a learned rule and B uses both H and M. Each cell gives total wins in 336 new layouts, followed by wins in the subset of 41 with a mission string absent from all 448 earlier requests. The 28 task families are common across phases. Evaluating a new layout with familiar wording tests a different kind of transfer from receiving a new instruction.

| Model | FP | FM | FH | FB | TP | TM | TH | TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [OLMo 1B](../results/program/510/olmo1/summary.csv) | 107 / 15 | 122 / 14 | 107 / 15 | 118 / 14 | 99 / 13 | 118 / 14 | 98 / 13 | 110 / 14 |
| [OLMo 7B](../results/program/510/olmo7/summary.csv) | 172 / 20 | 175 / 21 | 174 / 20 | 175 / 21 | 179 / 21 | 175 / 22 | 180 / 21 | 176 / 22 |
| [OLMo 13B](../results/program/510/olmo13/summary.csv) | 159 / 20 | 157 / 20 | 157 / 20 | 153 / 20 | 156 / 20 | 151 / 18 | 154 / 20 | 149 / 18 |
| [Zephyr 7B](../results/program/510/zd/summary.csv) | 155 / 17 | 155 / 13 | 155 / 17 | 155 / 13 | 165 / 21 | 160 / 16 | 165 / 21 | 159 / 16 |

There is modest evidence for some individual changes. Direct supervised practice gives [OLMo 7B](../results/program/510/olmo7/contrasts.csv) +2.08 points [0.30, 3.87]. Showing earlier episodes helps [trained OLMo 1B](../results/program/510/olmo1/contrasts.csv) by +5.65 [0.89, 10.42]. These are among many exploratory comparisons. The effect of showing memory given direct practice versus no practice is +1.19, −2.08, −0.89 and −1.49 points in the order above. All four nominal 95% intervals include zero, resampling the same task families in all paired cells 10,000 times. Rules operate at most 0.61 times per game on average across these cells. This screen has little power to test an intervention on a rarely used operation.

No learned combination matches the hand-written [515](515_results.md) controller at 212 wins and 30 on changed wording. All 10,752 evaluated trajectories were reconstructed in the simulator. The 13B first run (7845629) exceeded memory. [Checkpointed recomputation](../src/recompute510.py) on H200 completed with jobs 7845827 and 7845828. The first 7B grade (7845507) hit a duplicate keyword in reporting. Job 7845555 replayed the same sealed outputs. One training draw per model, different history quality and a fixed menu limit inference about scale. The [common demonstrator study](531_pre.md) addresses the history issue.

