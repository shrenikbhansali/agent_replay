# Why different training for each component may not help the whole agent

[Theory](345_teach.md) · [Dictionary](355_space_pre.md) · [Projection protocol](356_projection_pre.md) · [Optimization](../src/practice.py) · [Independent replay](../src/practicecheck.py)

A user request in this experiment is a TaskBench task from either the Hugging Face (HF) or multimedia (MM) domain. We use the same successful workflows, found by the two-outcome collector, for both targets. P is the fit to successes from this one history. B is the fit that also learns from rejections. The 300-step fits in [346](341_results.md) supplied the two sets of parameters. In both, hold the grammar controls at their initial values in this experiment. Their other weights were jointly estimated with their respective grammar controls, so this changes the deployed agent. [357](357_results.md) tests this choice.

A teacher can choose how often to practice any comparison supported by an approved workflow. The recipient gets the verified example and two specified actions within its menu. At a shared practice step it adjusts the model readout, program features and request memory in the direction of the comparison. At separate practice it can repeat different actions in each of those components. Nonnegative real frequencies are allowed here. The linear objective in [345](345_teach.md) is used at the recipient. The teacher is selecting lessons using knowledge of the exact learning rule and the fitted target.

| Setting | Approvals | Lessons | Memory squared norm | Memory lower bound | % | Positive mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/lessons355_1_h.json) | 552 | 9228 | 131.12 | 25.57 | 19.50 | 192.97 |
| [7B HF](../results/skills/graphs/lessons355_7_h.json) | 667 | 10877 | 132.37 | 29.66 | 22.41 | 194.19 |
| [1B MM](../results/skills/graphs/lessons355_1_m.json) | 630 | 11302 | 91.43 | 24.17 | 26.43 | 130.07 |
| [7B MM](../results/skills/graphs/lessons355_7_m.json) | 714 | 12844 | 96.38 | 25.40 | 26.36 | 134.15 |

| Setting | Total squared norm | Common lower | Common upper | Separate upper | Gap at least | P common upper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/proj356_1_h_summary.csv) | 264.16 | 84.339 | 84.339 | 49.846 | 34.493 | 0.000001 |
| [7B HF](../results/skills/graphs/proj356_7_h_summary.csv) | 277.88 | 107.082 | 107.083 | 64.359 | 42.722 | 0.000003 |
| [1B MM](../results/skills/graphs/proj356_1_m_summary.csv) | 217.48 | 81.027 | 81.028 | 56.631 | 24.396 | 0.000001 |
| [7B MM](../results/skills/graphs/proj356_7_m_summary.csv) | 225.20 | 87.281 | 87.282 | 59.850 | 27.431 | 0.000004 |

| Setting | P | B | Common | Separate | Split M | Project M | Example | Common − P | Separate − common |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/proj356_1_h_groups.csv) | 36.43 | 38.40 | 37.97 | 38.68 | 38.68 | 38.68 | 29.11 | 1.55 [-0.40, 3.49] | 0.70 [-0.29, 1.80] |
| [7B HF](../results/skills/graphs/proj356_7_h_groups.csv) | 41.49 | 42.05 | 44.02 | 42.48 | 42.62 | 41.91 | 34.18 | 2.53 [0.57, 4.49] | -1.55 [-3.04, -0.14] |
| [1B MM](../results/skills/graphs/proj356_1_m_groups.csv) | 55.66 | 56.12 | 57.27 | 57.04 | 57.27 | 55.89 | 49.88 | 1.62 [-0.95, 4.28] | -0.23 [-1.61, 1.14] |
| [7B MM](../results/skills/graphs/proj356_7_m_groups.csv) | 59.82 | 63.28 | 63.97 | 63.51 | 63.28 | 63.28 | 51.73 | 4.16 [1.13, 7.24] | -0.46 [-2.12, 1.18] |

### Reading the tables

The first table shows the squared error incurred by a hypothetical memory that can place arbitrary credits at approved keys. It projects onto their span. Even with this relaxation, part of B cannot be recovered in the coordinates used by the negative log prior. Positive mass is the total positive balance at B's approved tools and links. It sets a scale for later discrete practice. Kernel jitter is 10⁻⁵ and is absent at development time.

The second table uses the same regularization units. We lower bound the squared parameter mismatch for **every common weighting** using a feasible polar witness. Compute one nonnegative set of weights with accelerated projected gradient on unit-length columns, then correct positive violations in the residual with the independent approved keys, as derived in [355](355_space_pre.md). We check the sign again on every comparison. We also produce a feasible common solution and one feasible set of three different component solutions. All four common lower bounds exceed the corresponding independent upper bounds. The reported lower and upper numbers use double precision cross-checked on CPU. They are numerical certificates, without interval arithmetic. Near-zero error for P checks the positive-gradient argument and the implementation. The separate upper bounds need no assertion about global convergence of that solver.

The final table uses exact workflow percentages. Split M allows memory its own frequencies while the other two components share a frequency. Project M changes only the B memory to its best signed approximation on accepted keys. Example uses one optimized amount of practice per accepted workflow and averages over its exchanges uniformly. The two differences are percentage points with paired 95% tool-set bootstrap intervals. These are conditional on selected histories with reuse of the same development set.

### Interpretation

There is a substantial residual in regularized parameter coordinates even for the best shared weighting of approved comparisons. The residual has little detectable cost on these new decisions. Projecting just the B memory alters average exact performance by less than 0.3 point in each cell. On 7B HF the common solution exceeds the separate one by 1.55 points even though the latter is significantly closer in the parameter metric by construction. This suggests that the constraints on what is teachable may regularize transfer. That explanation needs tests against other regularizers and under more task histories. These results do not imply that more faithful teaching hurts in general. Reporting just the projection error or just the best accuracy would miss the discrepancy.
