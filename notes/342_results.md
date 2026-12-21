# Other scores for a rejected graph

[Plan](342_scores_pre.md) · [Implementations](../src/properfit.py) · [Paired grades](../src/properstats.py) · [Tables](../src/afterorders.py)

Exact graph success in percent, using four blocks of one-attempt online collection for each learner. Every row is the original order on a TaskBench development domain. HF denotes Hugging Face, MM multimedia. P fits approvals and B fits the log probability of either outcome with a floor on rejections. Multipliers vary the prior variance, small changes the floor to 10⁻⁸. Linear and squared misses modify only the loss at a failure. Brier uses squared prediction error on both outcomes, the main related baseline from [CAPS](https://arxiv.org/abs/2611.15572). Its hypothesis class and training system here are ours.

| Collector | P | P ×¼ | P ×4 | B | B small | Linear | Squared misses | Brier | Brier ×4 | Brier ×16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/proper342_1_h_v1_summary.csv) | 31.36 | 30.10 | 33.19 | 40.65 | 40.79 | 38.82 | 40.23 | 38.96 | 40.93 | 41.77 |
| [7B HF](../results/skills/graphs/proper342_7_h_v1_summary.csv) | 38.40 | 38.40 | 38.54 | 45.57 | 45.57 | 45.15 | 45.99 | 46.69 | 45.15 | 46.84 |
| [1B MM](../results/skills/graphs/proper342_1_m_v1_summary.csv) | 57.04 | 56.35 | 57.74 | 59.12 | 58.43 | 58.66 | 59.12 | 59.35 | 58.20 | 56.58 |
| [7B MM](../results/skills/graphs/proper342_7_m_v1_summary.csv) | 62.12 | 62.59 | 61.89 | 66.74 | 66.74 | 65.59 | 65.36 | 66.05 | 66.74 | 66.05 |

Changes in the strength of the penalty on P are insufficient to reproduce the HF improvement over these settings. Several ways of learning from failures are effective. In particular Brier already obtains 46.69% for 7B HF with the original penalty. This undercuts a new-loss claim. The empirical question is which successes are discovered under each learning rule, what those teach a different learner and when weights and program benefit from learning together. There is selection bias in picking a winner among settings. All are shown.
