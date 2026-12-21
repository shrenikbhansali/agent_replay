# Exposure to irrelevant records has both direct and spillover effects

2026-12-15 18:44 UTC. 24 matched fine-tunes and a full check of all four permutations. OLMo 2 1B with complete old rehearsal. The forecast of a dominant ≥10 point effect of key exposure fails. The signs of both main effects are consistent across all six splits. The mean effect of enabling a topic as an irrelevant key (K) is comparable to and smaller than that of attaching unrelated memos to its own requests (X). The drop also affects topics that receive neither treatment. The policy is randomized with interference, so these comparisons concern assignments under this allocation policy. They do not identify an isolated causal contribution from each seen token.

| Contrast in new group | CLINC F | BANKING F | CLINC R | BANKING R | CLINC all five | BANKING all five |
|---|---|---|---|---|---|---|
| Blank | 79.2 | 82.3 | 80.1 | 74.9 | 63.1 | 62.2 |
| X0 K0 | 70.4 | 64.4 | 86.8 | 80.6 | 60.5 | 51.0 |
| X0 K1 | 65.2 | 58.7 | 87.5 | 81.7 | 57.5 | 47.5 |
| X1 K0 | 64.5 | 57.3 | 91.8 | 91.2 | 58.9 | 51.4 |
| X1 K1 | 59.8 | 55.0 | 92.5 | 89.8 | 55.3 | 47.9 |
| All enabled in all services | 48.3 | 37.9 | 94.4 | 93.4 | 45.9 | 35.4 |
| K effect | −4.9 | −4.0 | +0.7 | −0.1 | −3.3 | −3.5 |
| X effect | −5.6 | −5.4 | +5.0 | +9.4 | −1.9 | +0.4 |
| Interaction | +0.4 | +3.5 | 0.0 | −2.5 | −0.5 | +0.1 |

Percentages or percentage point differences. Unrounded contrasts then averaged by request within each split and equally over three splits. K effect ranges −5.5 to −4.4 and −4.9 to −3.0. X ranges −6.4 to −4.3 and −7.4 to −3.0. K and X decrease F by 5.1/4.3 and 5.7/5.3 with equal-intent weighting. On boards whose other entries come from old services, K and X effects remain at −4.3/−4.4 and −4.2/−4.4. Ordinary accuracy shifts ≤1.2 points for either main effect. The mean change in the correct versus runner-up margin on the blank prompt is +0.02/−0.10 for K and +0.09/−0.36 for X. The logit contrast between the changed and listed assignments falls by 0.67/0.73 and 0.60/0.50, respectively. A simple increase in blank confidence is a poor description.

Even when X=K=0 within a partly treated service, F is 8.8/17.8 points below the wholly blank policy. Conversely when X=K=1 in these services, F is 11.5/17.2 higher than under unrestricted exposure. Same order and identity of supervised actions, same old replay, different allocations and total number and composition of unrelated records. This motivates isolating whether the spillover is concentrated in the same service. The wider effect of a fully treated log cannot be reconstructed by summing these main effects.

Per-run metrics, costs and intent-level comparisons under results/cl/factor_olmo1. Commands logs/cl_130{b,c}{11,23,47}_commands.txt. CPU 7773987 checked all parents and saved checkpoints, exposures, prompts, test IDs and answers and all 17136 per-intent rows with src/cl_factor_report.py. Design and prechecks in notes/130_factor_pre.md and src/cl_factor.py.
