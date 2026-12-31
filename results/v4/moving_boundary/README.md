# Can changing training credit move the crossover?

31 December 2026 · [Registered test](../../../prereg/v4_moving_boundary.md) · [Campaign snapshot](../award/launch.json)

The mean effect reversed in the predicted direction on all six panels. Five met the registered test across all seeds. OLMo on APPS missed because one high-credit seed gave −5.73 points. This also rules out the planned cross-domain claim for both families. No panel established magnitude equivalence within five points.

The two assignments keep the tag–program linkage at 3/4 and change the share of training credit for the program with the preferred tag. Each cell reports the effect on free generation in percentage points with its adjusted interval. The effect is half the difference between the two training histories in how much accuracy changes when the passing proposal is shown first versus last.

| Evaluation | Reader | Low credit (5/32) | High credit (14/32) | Reversal criterion |
|---|---|---:|---:|---|
| [APPS](apps_qwen3.json) | Qwen3-8B | -20.21 [-39.34, -6.06] | +41.67 [+29.46, +54.12] | Pass |
| [APPS](apps_o37.json) | OLMo 3 7B | -33.80 [-53.09, -19.31] | +25.10 [+2.40, +40.54] | Miss |
| [BIRD](bird_qwen3.json) | Qwen3-8B | -8.24 [-13.65, -2.24] | +29.15 [+21.28, +38.07] | Pass |
| [BIRD](bird_o37.json) | OLMo 3 7B | -17.80 [-26.39, -7.15] | +47.43 [+41.34, +52.96] | Pass |
| [Spider](spider_qwen3.json) | Qwen3-8B | -9.64 [-16.85, -3.24] | +41.21 [+30.05, +52.91] | Pass |
| [Spider](spider_o37.json) | OLMo 3 7B | -15.31 [-24.25, -5.33] | +55.21 [+47.44, +62.58] | Pass |

The 80 fits used five paired seeds. BIRD and Spider evaluate the same SQL fits. These are prospective changes to the training assignment on previously studied development questions. The result supports a directional prediction with a documented exception. It does not validate a numerical law of neural accuracy.
