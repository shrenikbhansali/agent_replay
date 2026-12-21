# Which examples does replay make valuable?

21 December 2026, 01:45 UTC · [Plan](817_pre.md) · [Exact retrieval](817_checks.md) · [Selected memories](../src/choose820.py) · [Analysis](../src/value821.py) · [Six-bank contrast](814_results.md) · [Closest prior work](830_literature.md)

**Rehearsing with examples makes keeping a skill's records worth 15.30 additional points of exact tool-call accuracy at 7B [6.73, 24.13].** This is the preselected interaction between rehearsal and the decision to retain a skill's records instead of its partner's, averaged over every other decision. The effect survives on questions that require a new call. However, choosing a whole memory on the 100 archive calls did not yield a clear improvement over a random bank.

## Intervene on a single pair in every possible bank

We consider the 18 earlier pairs, with two examples for one tool in each pair and neither for the other. We always retain both examples for 14 additional tools. All 50 remain callable. For a given request we vary which of the two tools in its pair keeps its records, always showing a total of two retrieved examples under the primary read rule. The other 17 decisions take all 131,072 settings with equal probability. Every change reranks the retained bank. There is no dummy padding and no blank where an example would have been. The query's true tool is used only to define the contrast after generation.

For the same request we also vary which of two complementary weight histories we use. The tool in question saw examples on all or none of its replay presentations. Each demonstration was originally taught once in both forms. Training uses word-set similarity. The 64-entry deployment rule uses E5. This intervention changes assignments in matched pairs during rehearsal. Neither it nor the storage change isolates a single record independently of everything else. These agents, assignments and 800 development requests are shared with 814.

| Model, deployment | Rehearsed with help, records retained | Same, omitted | Rehearsed unaided, records retained | Same, omitted | Difference in value, pp |
|---|---:|---:|---:|---:|---:|
| 7B, always read | 56.76 | 21.89 | 57.24 | 37.69 | 15.30 [6.73, 24.13] |
| 1B, always read | 46.23 | 16.32 | 48.41 | 28.63 | 10.13 [2.81, 17.06] |
| 7B, shared gate | 53.76 | 22.38 | 56.98 | 47.82 | 22.21 [13.27, 31.57] |
| 1B, shared gate | 43.50 | 17.35 | 48.94 | 40.76 | 17.97 [8.96, 26.50] |

At 7B the three paired assignments give 15.27, 13.97 and 16.67 points under the primary rule, with 16 of 18 pairs positive when pooled. At 1B the three changes are 11.85, 6.55 and 11.99, with 12 positive pairs. Among 113 earlier requests with nonempty actions absent from teaching the 7B contrast is 14.27 [7.86, 20.36], and the 1B contrast is 7.92 [−1.03, 15.23]. The shared gate uses a single training-calibrated threshold of 0.818755 across all banks. That simplification permits exact reuse across indices returning the same ordered pair. The earlier six-index experiment used one threshold per index. Direct-only deployment has constant output across masks for each query and fixed training history, so by construction all its storage interactions are zero.

[7B mechanism estimates](../results/program/821/olmo7/mechanism.csv) · [1B](../results/program/821/olmo1/mechanism.csv) · [7B by pair](../results/program/821/olmo7/units.csv). We resample API pairs in their three introduction cohorts, and the latest APIs individually, as in study 814. The unpaired earlier API remains fixed. The 10,000 draws condition on the fits and development panel, using seed 11817.

## Interactions elsewhere

Consider the six complementary agents and both the matching and opposite bank for each, as in 814. Represent the assignment by signs $s_i\in\{-1,1\}$ and a given agent's utility by $U(s)$. Under a uniform distribution on all banks the first-order effect of reversing a sign is $2\mathbb{E}[s_i U(s)]$. Summing these signed contributions for alignment gives a first-order approximation of the difference between complementary deployments. On each request the contribution of its own bit is half the interaction above. It is zero for the 14 tools outside the pairs. Terms for other bits include changes to competing demonstrations. The residual contains higher odd orders. Even orders cancel in this comparison. A small residual cannot rule out effects of jointly changing two tools.

| All 800 requests, pp | Own pair | Other pairs | Higher odd orders | Whole alignment |
|---|---:|---:|---:|---:|
| 7B, always read | +5.51 | −0.81 | +0.07 | +4.77 |
| 1B, always read | +3.65 | −0.72 | +0.43 | +3.35 |
| 7B, gate | +8.00 | −1.45 | −0.11 | +6.44 |
| 1B, gate | +6.47 | −1.87 | +0.03 | +4.63 |

For the 7B gate the contribution of other pairs is −1.45 [−3.16, −0.21]. Under always reading the corresponding interval is [−2.69, 0.79]. The sign of these terms describes this paired assignment, not a universal cost of storing demonstrations. The gate is fixed here, and separate generation batches from 813 can lead to numerical differences. The main gated alignment estimate in 814 was +6.31.

## Choosing one complete memory

Use mixed E5 weights and the shared gate. Calibration sees the 100 prior examples as requests, leaving out any demonstration of that request. The same selected memory must serve every evaluation request. All proposed rules see the same calibration calls. The first plan is a fixed random mask. The uniform score is the expectation over random choices. The marginal rule uses independent choices from the average effect of reversing each bit. The one-change rule tests each bit from the first plan, then takes the beneficial changes together.

| Choice | 7B calibration | 7B assessment | 1B calibration | 1B assessment |
|---|---:|---:|---:|---:|
| Joint optimum | 91.00 | 54.75 | 82.00 | 49.50 |
| Marginal | 87.00 | 54.13 | 72.00 | 47.88 |
| One change | 88.00 | 54.88 | 78.00 | 50.25 |
| First | 84.00 | 55.63 | 74.00 | 50.25 |
| Uniform | 84.63 | 54.43 | 74.89 | 49.75 |

The primary utility contrast, joint minus uniform, is **+0.32 [−1.45, 2.24]** at 7B, and −0.25 [−2.04, 1.48] at 1B. The chosen 7B memory loses 5.25 points [2.88, 7.88] to the direct-only baseline. There are 512 joint maximizers of the 7B calibration objective and 160 at 1B. We used the specified random permutation to break ties. At 7B the chosen memory supplies examples on 53.25% of requests, versus 57.36% under uniform choice. The chosen bank averages 148.72 model tokens at deployment. Its gated selection requires 395 distinct calibration prompts with 68,099 model tokens plus embedding and planning costs. Under the gate our combined experiment also evaluated other prompts for mechanism analyses. Reused predictions make the decision tractable, without changing what the learner knows.

[7B policy scores](../results/program/821/olmo7/means.csv) · [Effects](../results/program/821/olmo7/effects.csv) · [Plan costs](../results/program/821/olmo7/plans.csv) · [1B scores](../results/program/821/olmo1/means.csv). The [follow-up](837_pre.md) asks how much assessment performance varies among the many calibration ties and how much variation is explained by first-order effects. It does not change the selected plan.
