# When practice helps the model more than the agent

[Long practice protocol](322_cycles_pre.md) · [Earlier short runs](321_results.md) · [Cycle comparison](../src/cycleeffects.py) · [Results with intervals](../results/skills/shop/cycles322_changes.csv)

Given the same stream and exploratory attempts in the constrained WebShop replay, compare 192 to 1,200 LoRA updates. The longer run covers essentially all eligible views twice with a different order and no inter-block rehearsal. Use the policy trained on the other family pool at evaluation, an analysis-time split requiring private family information. Four inspections allowed per request. There are 678 development requests in 221 target families. All entries below are success percentages or differences in percentage points, with paired 95% family bootstrap intervals. Each model sees only its own inspection inputs. At each schedule the harness and episodic memory are relearned using the corresponding model states.

| Model | Policy | 192 | 1,200 | Change [95%] |
|---|---|---:|---:|---|
| 1B | Neural only | 43.51 | 49.26 | +5.75 [2.90, 8.60] |
| 1B | Transfer | 53.24 | 51.33 | −1.92 [−3.87, 0.00] |
| 1B | Stack | 53.39 | 52.65 | −0.74 [−2.26, 0.81] |
| 1B | Arrival | 52.95 | 53.24 | +0.29 [−1.15, 1.85] |
| 7B | Neural only | 47.79 | 51.03 | +3.24 [0.85, 5.55] |
| 7B | Transfer | 51.18 | 50.44 | −0.74 [−2.70, 1.17] |
| 7B | Stack | 52.21 | 51.33 | −0.88 [−2.48, 0.67] |
| 7B | Arrival | 51.92 | 51.33 | −0.59 [−2.30, 1.08] |

Subtracting the change in the model alone from the change in Transfer gives −7.67 [−10.73, −4.68] at 1B and −3.98 [−6.83, −1.10] at 7B. This is evidence that better standalone performance may fail to reach the complete agent. Evidence for absolute agent harm is weak. A reference external-only policy succeeds on 52.80%. Headroom differs. The conclusion is conditional on our fixed options, pools, learner and development set.

The original 7B second pool job 7802957 timed out at 55 minutes after saving all four adapters. The complete repeat 7803542 used 36:02. All adapter files and all overlapping prediction arrays are byte-identical in [the audit](../logs/ed-weights322-7804392.log). Only the complete repeat supplies development predictions. [Checkpoints](326_path_pre.md) were scored separately. All costs include the partial run.
