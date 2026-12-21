# Rehearsal at the same prompt, answer and padding budget

20 December 2026 · [Plan](533_pre.md) · [Matching](../src/match533.py) · [Training](../src/paired533.py) · [Validation](../src/verify533.py) · [Analysis](../src/audit533.py). This is a controlled follow-up on training-source diagnostics. It uses the task orders from [FOREVER](https://aclanthology.org/2026.acl-long.1144/) and the same subset as [503](503_results.md). The calibrated scores apply to this local learner and training-source subset.

## Comparison

Use 100 learning examples and 24 separate training-source prompts for each of 15 SuperNI tasks. Sample a compact pair of distinct examples and a containing set of 16 different examples per task, under length constraints. At a replay update either present the pair eight times each or present each of the 16 once. Use a single update per earlier task at each phase (low) or four (high). Across a run this gives 105 or 420 replay updates and 1,680 or 6,720 presentations. Scores use the study's released-order task metrics. The primary outcome is the equally weighted average on the 14 earlier tasks after the last training stage. Both orders end with task 875.

| Outcome in percentage points, diverse minus compact | OLMo 2 1B | OLMo 2 7B |
|---|---:|---:|
| High, earlier tasks | **+3.98 [2.41, 5.58]** | **+2.94 [1.55, 4.30]** |
| Low, earlier tasks | +2.12 [0.66, 3.57] | +2.44 [0.53, 4.34] |
| Change in the difference with intensity | +1.86 [0.23, 3.50] | +0.50 [−0.89, 1.90] |
| High, all tasks at the end | +4.04 [2.48, 5.60] | +2.98 [1.55, 4.37] |
| High, current task immediately after its own stage | +0.34 [−0.72, 1.40] | −0.56 [−1.58, 0.44] |
| High, backward transfer | +3.97 [2.29, 5.60] | +3.79 [2.07, 5.49] |
| High, forward transfer | +0.91 [−0.19, 1.99] | +0.46 [−0.41, 1.33] |

[1B intervals](../results/program/533/olmo1/summary/intervals.csv) · [7B intervals](../results/program/533/olmo7/summary/intervals.csv). The 10,000 paired resamples are within task over prompt IDs, keeping the same resample across paired runs. These conditional intervals exclude uncertainty across new training draws, orders, task sets and models. The two orders share tasks and the two models use identical training IDs. The 7B change in the diversity gap with intensity remains uncertain.

| Earlier tasks at high intensity | Draw 1 | Draw 2 | Draw 3 | Order 7 mean | Order 8 mean |
|---|---:|---:|---:|---:|---:|
| [1B](../results/program/533/olmo1/summary/effects.csv) | +2.55 | +6.00 | +3.40 | +3.62 | +4.34 |
| [7B](../results/program/533/olmo7/summary/effects.csv) | +0.74 | +5.52 | +2.57 | +2.29 | +3.60 |

The gain is quite sensitive to which examples are retained. In the first 7B draw, order 8 differs by just +0.04 points. All six order-by-draw differences are positive within each model, with shared examples across models. A compact buffer can also be harmed by repeated training. High minus low intensity is −2.35 points on earlier tasks at 1B and −1.46 at 7B for the compact set. The corresponding estimates for the diverse set are −0.49 and −0.96.

## What was matched

All 12 matched pairs per model agree on total prompt tokens, target tokens and padded positions ([1B ledger](../results/program/533/olmo1/summary/costs.csv), [7B ledger](../results/program/533/olmo7/summary/costs.csv)). The same number of updates is used within each comparison. Retention differs substantially. Before the final task this is 28 versus 224 unique old examples. The diverse condition contains the compact examples and changes the distribution over IDs. Length matching limits which sets can be drawn. Hardware time remains a realized cost. Across the 7B jobs total training time was about 8% higher on the diverse side.

One 7B order 7 draw 2 high-intensity compact adapter from 7846434 failed the first-stage digest check before scoring. An exact rerun, 7847247, matched the other three policies in this cell before the first replay update. Only that replacement entered [the seal](../results/program/533/olmo7/order7/bank2/seal.json). The initial failure remains in the cost history. No primary test partition was evaluated.

**Implication.** Credible replay baselines must control the number of distinct historical examples as well as training exposures. Report what is saved, how often it is sampled and how many supervised token positions are actually consumed. This result motivates the agent test. It gives no evidence by itself that the right deployment choice depends on evolving procedures or episodic memory.
