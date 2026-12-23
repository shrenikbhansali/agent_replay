# 1156 and 1159 · What does practice with product previews teach?

[Collection plan](1156_pre.md) · [Learning plan](1159_pre.md) · [Order execution](../src/checkout1159.py) · [Independent binding checks](../src/report1162.py) · [OLMo receipt](../results/program/1159/paired_report_o37_7902697.json) · [Granite receipt](../results/program/1159/paired_report_gr8_7903179.json).

## Task and comparison

This is a controlled WebShop buyer on training data. The [Study 525](525_results.md) search and checkout procedure issues the query and selects variants. An instruction model chooses among the ten returned products. Its chosen listing is opened and purchased in the original offline server. We score the actual final state, including mismatches and price penalties. The model cannot generate its own queries or reconsider its chosen item. Treat these as component experiments with executed purchase outcomes.

[Collection receipts](../results/program/1156/). The fixed XL buyer inspected three lexical candidates and chose a product after seeing their variants. In the two allocated 384-task training blocks, 162 and 162 orders received full credit. Reissuing each query and the exact same purchase suffix without the inspections reproduced all 324 successful orders. On each one, direct and inspected views have identical purchase targets. The membership view shows which items were inspected, withholding option values and inspection order.

Training physically includes all three inputs on the same steps and changes only the loss weights. Both OLMo 3 7B and Granite 3.3 8B receive the same shuffled order of 324 purchases for 54 updates. The untrained comparison is identical across fits of the same model. All deployments use the same set of 384 probe requests across 154 query groups. Full success requires reward 1. Inspection takes six additional commands. The table shows full purchases out of 384 and mean reward. Student rows do not select the best controller post hoc.

| Learner | Practice | Direct | Membership alone | Inspected options |
|---|---|---:|---:|---:|
| OLMo | Untrained | 109 · .590 | 105 · .582 | 118 · .604 |
| OLMo | Direct | 132 · .639 | 128 · .630 | 130 · .639 |
| OLMo | Membership | 135 · .649 | 138 · .666 | 136 · .657 |
| OLMo | Inspected | 130 · .646 | 131 · .647 | 145 · .682 |
| Granite | Untrained | 138 · .660 | 140 · .664 | 139 · .657 |
| Granite | Direct | 131 · .638 | 135 · .644 | 129 · .640 |
| Granite | Inspected | 125 · .642 | 130 · .653 | 148 · .692 |
| Fixed procedure | No learned selection | 152 · .694 | — | 160 · .706 |

## What replicated

Comparing inspected practice against direct practice, the extra evidence at deployment raised the **relative** success of the inspected student by 4.43 percentage points on OLMo [1.08, 7.84] and 6.51 on Granite [3.14, 9.92]. The same interactions on mean reward were +.0352 [.0151, .0557] and +.0483 [.0208, .0762].

| Inspected practice minus direct practice | Full success with inspections | Full success without inspections |
|---|---:|---:|
| OLMo | +3.91 pp [1.60, 6.37] | −0.52 pp [−3.41, 2.37] |
| Granite | +4.95 pp [2.26, 7.74] | −1.56 pp [−4.09, 0.98] |

Intervals resample normalized query groups 10,000 times and condition on these fits. Both show a benefit of learning with evidence that remains available. Neither establishes a cost of removing it under matched direct deployment. The comparison with OLMo membership-only practice at full inspection was smaller, +2.34 points [−0.26, 4.94]. The fixed XL buyer has the highest success and reward. On Granite the direct student also trails untrained selection. There is no demonstrated new best buyer.

## Verification and limitations

OLMo used 1,730 distinct live checkouts and 12,870 actions. Granite used 1,409 and 10,333. Within a model, identical requests for the same listing and support reuse the same executed order. The verifier checks the selected index, query and preview prefix against the checked 1156 traces, terminal state, action cap, complete order set and published aggregates. The [server](../src/site521.py) separately recomputes checkout reward. Some queries repeat across training and probe. Products are held out within the Study 521 split. These are development results subject to selection and training variation.

An attempted 128-request shard layout removed some unexecuted entries while taking only the first 64 for a server call. The reports stopped on missing orders. Do not use the incomplete shards from jobs 7902938–7902940 or 7902975–7902977. The corrected scheduler uses six shards of 64, as in the original OLMo comparison. Granite rerun 7903179–7903184 and aggregation 7903185. The follow-up [1162](1162_pre.md) adds a recommendation computed from the already displayed text.
