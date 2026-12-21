# A clear interaction and almost no gain at deployment

20 December 2026 · [Practice design](535_pre.md) · [Matched command counts](535_results.md) · [Rollout protocol](536_pre.md) · [Analysis plan](538_pre.md) · [Means](../results/program/538/olmo7/bank1/UR_PH_all/means.csv) · [Paired intervals](../results/program/538/olmo7/bank1/UR_PH_all/comparisons.csv) · [Receipt](../results/program/538/olmo7/bank1/UR_PH_all/receipt.json).

The first OLMo 2 7B Instruct experiment used two training samples from the same 484 successful demonstrations. U rehearsed a uniform sample of actions. R rehearsed only actions left to the model by the cross-fitted procedure. Each fitted adapter then played all 840 development games alone (P) and with a shared executable procedure (H). All four conditions used the same base prompt, decoding and visible state. The action histories could diverge. No evaluation goal supplied training actions. A fresh simulator checked each saved trajectory.

| Game | Games | U alone | R alone | U with H | R with H | R minus U with H, points [95% interval] | Original demonstrator |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALFWorld | 120 | 101 | 23 | 99 | 95 | −3.33 [−11.32, 5.00] | 117 |
| BabyAI | 336 | 203 | 206 | 207 | 210 | +0.89 [−1.49, 2.98] | 192 |
| WebShop | 384 | 77 | 0 | 119 | 129 | +2.60 [0.27, 5.04] | 152 |

These are counts of wins. WebShop requires a perfect reward. There, R with H averaged 0.6244 against 0.6139 for U with H, a difference of 0.0105 [−0.0056, 0.0273]. A separate hand policy with product previews won 160 and averaged 0.7059 at 10.07 steps, against 4.20 steps for R with H. The two agents differ in their access to product details through those actions.

**Primary estimate.** Give each domain one third of the weight. The R minus U success difference moves from −28.05 points [−31.83, −23.70] alone to +0.05 [−2.78, 3.02] with the procedure. Their difference is +28.11 [24.09, 31.85]. We predicted a positive change before training. Almost all of it is explained by the penalty for removing the procedure from R. The assisted contrast supplies no convincing overall performance advantage. Its interval allows several points in either direction.

**Resource accounting.** In ALFWorld U required 16.83 model calls alone and 11.07 with the procedure, at 16.83 and 16.98 total actions respectively. WebShop U needed 6.53 calls alone and 1.00 with the procedure. BabyAI U used 6.62 and 6.19. Comparing the two assisted arms directly, R used an average of 0.54 more model calls [−0.38, 1.47] and 476 more input tokens [−318, 1,303] per episode with equal domain weights. The model can also benefit from delegation after ordinary training.

**Limits.** All scores use training-source development games. They are conditional on the learned procedures, one demonstration archive and one adapter seed. Intervals resample 46 rooms, 28 grid task families and 154 query groups with 10,000 paired draws, independently across environments. They omit variation from collection and model training. Action counts and update counts are matched in training. Token counts differ. Comparing U and R identifies the effect of changing the whole practice set, including spillovers across domains. The grid result also changes when the other domains are resampled. This is a poor setting for estimating a causal effect per covered command. [First differences](539_results.md) · [Tests of small mixtures](540_pre.md).

## Cross-model replication

The original two practice sets and the public decision interface were held fixed. One training draw, same 840 development games. The [OLMo 1B](../results/program/538/olmo1/bank1/UR_PH_all/comparisons.csv) and [Zephyr 7B](../results/program/538/zd/bank1/UR_PH_all/comparisons.csv) experiments extend the [OLMo 7B comparison](../results/program/538/olmo7/bank1/UR_PH_all/comparisons.csv). Equal-domain full success differences in points. R is practice of decisions left open by previously learned procedures. U is uniform practice over approved commands.

| Backbone | R minus U alone | R minus U assisted | Difference of the two effects, assisted minus alone |
|---|---:|---:|---:|
| OLMo 2 1B Instruct | −3.97 [−6.53, −1.51] | +2.88 [−0.50, 6.76] | +6.85 [3.37, 10.88] |
| OLMo 2 7B Instruct | −28.05 [−31.83, −23.70] | +0.05 [−2.78, 3.02] | +28.11 [24.09, 31.85] |
| Zephyr 7B | −19.98 [−24.02, −15.18] | −0.87 [−3.01, 1.36] | +19.11 [14.32, 23.32] |

The dependence on assistance reproduces across all three. Every assisted interval includes zero. An effect on the difference of two deployment conditions is insufficient evidence of a superior agent. The [small quota experiment](540_results.md) and [decision memory experiment](544_results.md) clarify two alternatives. The three models share requests and archive. Their intervals cannot be interpreted as three independent population replications.

## Verbal memory as a third component

The four deployment choices are the unassisted actor P, the same actor with historical examples M, the executable procedure H and the procedure with verbal examples supplied on remaining decisions B. The original history and prompt budget rule are held fixed. R changes what the actor practiced relative to uniform U. The table gives R minus U in success points. The final column reports the change in the procedure's interaction with training when memory is added, (B − M) − (H − P), applied to R minus U. This is a secondary analysis on the same 840 development requests.

| Backbone | Alone | With examples | With procedure | Both | Three-way interaction |
|---|---:|---:|---:|---:|---:|
| [OLMo 1B](../results/program/538/olmo1/bank1/UR_PMHB_all/comparisons.csv) | −3.97 | −6.55 | +2.88 | +2.94 | +2.64 [−1.65, +6.86] |
| [OLMo 7B](../results/program/538/olmo7/bank1/UR_PMHB_all/comparisons.csv) | −28.05 | −17.64 | +0.05 | +2.31 | −8.15 [−12.09, −4.03] |
| [Zephyr 7B](../results/program/538/zd/bank1/UR_PMHB_all/comparisons.csv) | −19.98 | −16.39 | −0.87 | +1.28 | −1.44 [−4.52, +1.59] |

Only OLMo 7B shows a clearly nonzero three-way effect under the chosen grouping. The more reproducible effect is the strong difference between practicing with and without external procedure support. The R versus U comparison when both external components are available includes zero for every model. Adding verbal examples behind an executable procedure has negative point estimates in all six actor conditions. For U these are −2.58, −4.06, −3.86 points in table order. For R the corresponding differences are −2.52, −1.81, −1.71. Most intervals include zero. Learned structured retrieval is a different intervention, examined in [544](544_results.md) and [580](580_results.md).

Verification jobs 7847601, 7846811 and 7847602. Source digests and result files for all three complete tables were checked on 20 December.
