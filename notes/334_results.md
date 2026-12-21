# One approval suffices for practice, with domain-dependent gains

[Protocol](334_replan_pre.md) · [Repeated evaluations](../src/replanreps.py) · [Initial comparisons](../src/replanstats.py) · [Paired CPU check](../logs/ed-reps334-7804553.log)

Use exactly one full-plan check per stream request, with new tasks and new combinations of tools in development. The evolving agent learns program coefficients, writes keyed priorities and practices accepted tool and link comparisons inside the model. The frozen comparison uses the same external objective and changes its own proposals across blocks. Each updating agent takes 96 LoRA optimizer steps over four blocks. The table uses the first feasible plan, so it includes the planning procedure. Practice seeds 307, 317, 327 share requests and ordering. The frozen arm uses 307. The last two columns bootstrap the task-level mean over practice seeds against the frozen arm and compare a different jointly trained planner from 336 to this practice mean.

| Domain | Frozen | Practice by seed (%) | Practice mean | Gain [95%], pp | 336 full minus practice [95%], pp |
|---|---:|---|---:|---|---|
| [1B multimedia](../results/skills/graphs/repeated334_1_m_groups.csv) | 58.66 | 59.58, 59.58, 59.35 | 59.51 | +0.85 [−0.16, 1.93] | −0.38 [−3.67, 2.84] |
| [1B Hugging Face](../results/skills/graphs/repeated334_1_h_groups.csv) | 33.61 | 36.85, 37.41, 35.72 | 36.66 | +3.05 [1.33, 4.86] | +3.98 [1.19, 6.82] |
| [7B multimedia](../results/skills/graphs/repeated334_7_m_groups.csv) | 63.05 | 62.12, 62.82, 62.59 | 62.51 | −0.54 [−1.92, 0.86] | +4.23 [1.04, 7.57] |
| [7B Hugging Face](../results/skills/graphs/repeated334_7_h_groups.csv) | 38.26 | 39.66, 39.80, 40.93 | 40.13 | +1.88 [0.30, 3.52] | +5.44 [2.47, 8.52] |

Performance on unseen tool sets can improve with additional weight practice, especially on Hugging Face. Every size and domain also includes 45–77 successes per seed outside the eight-workflow slate of 333. The 336 comparison changes the optimizer, trainable parameters, solver, treatment of failures and compute budget. Only the within-336 comparisons can isolate its feedback intervention. Development intervals cluster by exact tool set. No new stream randomization, GPU timing matching or reserve testing.
