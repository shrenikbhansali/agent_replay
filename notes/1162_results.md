# 1162 · Copying a recommendation does not reliably predict what survives its removal

23 December 2026. [Design](1162_pre.md) · [WebShop preview comparison](1159_results.md) · [OLMo](../results/program/1162/paired_report_o37_7903188.json) · [Granite](../results/program/1162/paired_report_gr8_7903313.json) · [Phi](../results/program/1162/paired_report_phi14_7903320.json) · [Copy control](../results/program/1162/7903330/checked.json) · [Paired switches](../results/program/1162/switches_wave1.json).

**Decision.** Keep the interaction on OLMo as a positive example and the other two models as limits. Every advice-trained model followed the recommendation on at least 380 of 384 requests. Only OLMo showed a clear relative drop in full purchases when given all of the product evidence without the recommendation. Copying is observable even when the model has retained a useful alternative.

## Controlled WebShop purchases

The same 324 successful orders, optimized for 54 steps with seed 115901, are each presented under three views. Direct displays the instruction and ten results. Evidence adds option values from inspecting three candidates. Advice adds one recommendation to the evidence view. The [lexical rule](../src/evidence1162.py) uses the goal, displayed portions of titles and prices, and rank. It uses no inspection results, target or reward. It agrees with 282 of 324 demonstrated purchases. The training arms move the loss among the three inputs, with the same digits, batches and exposures. The earlier 1159 comparison used a membership-only view in place of advice. Compare fits within a study.

All views use the same fixed search and option selectors. The model chooses one of ten digits. The original offline simulator executes the resulting order, charging six extra actions for the three previews and scoring the actual purchase. The recommendation itself takes no extra environment actions. The same 384 training-source probe tasks span 154 query groups. This is an executed subdecision inside a fixed procedure. It does not evaluate free search, reconsideration or official test performance.

Each cell gives full purchases out of 384 and mean reward. The last column counts agreement with the recommendation when shown.

| Learner | Practice | Direct | Evidence | Evidence + advice | Agrees |
|---|---|---:|---:|---:|---:|
| OLMo 3 7B | Untrained | 109 · .5917 | 117 · .6020 | 151 · .6941 | 370 |
| | Direct | 132 · .6362 | 130 · .6400 | 141 · .6694 | 324 |
| | Evidence | 128 · .6434 | 146 · .6830 | 152 · .6934 | 345 |
| | Advice | 128 · .6285 | 121 · .6211 | 153 · .6948 | 382 |
| Granite 3.3 8B | Untrained | 135 · .6524 | 137 · .6534 | 151 · .6895 | 367 |
| | Evidence | 126 · .6483 | 146 · .6892 | 153 · .6996 | 374 |
| | Advice | 137 · .6525 | 148 · .6685 | 152 · .6944 | 384 |
| Phi-4 14B | Untrained | 132 · .6653 | 140 · .6843 | 156 · .7097 | 226 |
| | Evidence | 141 · .6825 | 152 · .7021 | 156 · .7054 | 305 |
| | Advice | 141 · .6775 | 148 · .6924 | 153 · .6989 | 380 |

[Executing just the recommendation](../src/copy1162.py) won 152 purchases with .6944 mean reward. With previews skipped it won the same 152, saving six commands per order. All 768 executions agreed on the chosen product and purchase suffix within the pair. The fixed XL buyer that uses inspected options reached 160 and .706. The advice-trained models offer little over copying. The additional direct-practice fit in this study was run on OLMo only.

## Relative success and mean reward

The difference is advice-trained minus evidence-trained under identical evaluation support. The interaction measures how this difference changes when the recommendation returns to the evidence view. Parentheses contain 95% bootstrap intervals over 10,000 paired resamples of query groups. They condition on one fit per arm and do not correct for exploration.

| Full success in percentage points | Evidence alone | Advice restored | Interaction |
|---|---:|---:|---:|
| OLMo | −6.51 (−9.71, −3.41) | +0.26 (−1.30, 1.83) | +6.77 (3.25, 10.36) |
| Granite | +0.52 (−2.86, 3.92) | −0.26 (−0.83, 0.00) | −0.78 (−4.30, 2.71) |
| Phi | −1.04 (−2.59, 0.28) | −0.78 (−3.08, 1.42) | +0.26 (−2.29, 2.78) |

| Mean reward | Evidence alone | Advice restored | Interaction |
|---|---:|---:|---:|
| OLMo | −.0620 (−.0847, −.0406) | +.0014 (−.0102, .0123) | +.0633 (.0404, .0870) |
| Granite | −.0207 (−.0422, .0014) | −.0052 (−.0128, .0007) | +.0155 (−.0072, .0375) |
| Phi | −.0097 (−.0209, −.0004) | −.0065 (−.0236, .0091) | +.0032 (−.0146, .0199) |

Under evidence alone, OLMo changed 178 choices between students, gaining 17 full purchases and losing 42. Granite changed 179, gaining 27 and losing 25. Phi changed 37, gaining two and losing six. The small Granite effect conceals many different decisions. Phi's mean reward difference under evidence alone is small and negative. Restoring advice changes its relative reward very little. Without any previews the paired full-success differences are 0, +2.86 and 0 points respectively, all intervals including zero. OLMo's loss is specific to using available evidence.

## Checks

The [paired verifier](../src/report1162.py) checks the 1,644, 1,366 and 1,214 distinct executed orders for OLMo, Granite and Phi respectively, covering 11,849, 9,952 and 8,913 actions. Identical listings and procedures on the same request share an execution within a model. It binds network choices to stored scores, support, prefix observations and terminal outcomes. The [switch analysis](../src/switch1162.py) also checks that the recommendation digest agrees across all three panels and that purchases common to the copy buyer and each panel have the same reward. The first OLMo 128-task checkout shards were incomplete. Only the six corrected 64-task shards starting at 7903188 enter the OLMo results.
