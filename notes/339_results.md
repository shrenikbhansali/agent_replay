# When can an archive alone teach model weights?

[Pre-analysis](339_deep_pre.md) · [Original paired protocol](317_results.md) · [Scores](../src/deepstats.py) · [Tables](../src/afterorders.py)

For each of 36 pairs of fresh LoRA learners we changed only the source of the accepted comparisons. Each branch trained on 1,536 comparisons in 96 steps, including 24 shared steps. The deployed recipient uses a fixed solver and its modified model weights. Each entry is the difference in percentage points for workflows approved by B versus P. B learns from approvals and rejections, P from approvals. The two digits denote the respective OLMo sizes in billions of parameters for the collector and recipient. HF denotes the Hugging Face domain and MM denotes multimedia in TaskBench. In the equal HF arm the collectors were restricted to balanced numbers of approvals across each of four blocks. The 12 pairs per row cross four size combinations with three optimizer seeds. The three equal-size draws were paired with the three seeds. The number of usable comparisons can differ. The average first collapses all 12 outcomes by task. Intervals resample tool sets and condition on these histories, draws and optimization seeds.

| Archive | 1→1 | 1→7 | 7→1 | 7→7 | Mean exact | Positive pairs | Mean node set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [HF all](../results/skills/graphs/reps339_h_all_full_groups.csv) | 1.97 | 0.94 | 0.28 | 0.98 | 1.04 [0.41, 1.68] | 11 / 12 | 2.00 [1.29, 2.74] |
| [HF equal](../results/skills/graphs/reps339_h_exclusive_full_groups.csv) | 0.56 | 0.28 | -0.05 | 0.38 | 0.29 [-0.32, 0.91] | 6 / 12 | 1.23 [0.59, 1.90] |
| [MM all](../results/skills/graphs/reps339_m_all_full_groups.csv) | -0.38 | -0.38 | 0.54 | 2.08 | 0.46 [-0.31, 1.24] | 6 / 12 | 0.52 [-0.24, 1.26] |

The full HF archive helps the weight recipient, modestly and across both directions. The equal volume comparison suggests a gain for picking the tools, but the exact graph result is inconclusive. This weakens any claim of broadly better examples for a deep recipient. Compare [structured recipients](338_results.md) trained jointly on successful plans. Changing the solver, loss, model update and use of the archived successes at once prevents assigning the difference to a single factor. The evidence is for a dependency on the learning procedure. The three seeds use the same two collector histories, and do not supply three independent runs of discovery.
