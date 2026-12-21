# The sign of the coverage effect

December 17. [SQL study](440_results.md) · [Tool study](442_results.md) · [Code](../src/overlap445.py) · [Output](../results/skills/dependence445) · [Validity](446_validity.md). This is an explanation of existing comparisons using the graded development data. There is no new test set.

Fix the request and two distinct training draws. Let $L_D,L_M$ be the success bits of the first call with direct or demonstration training, and $R_D,R_M$ indicate whether either of the other two calls succeeds under each kind of training. The two draws serve the first and second block respectively. Run them together with a fair coin deciding which version of the first draw to use. Assign the other draw the same kind of training, or the opposite kind. Coverage for assigning $u$ then $v$ is $C_{uv}=L_u+R_v-L_u R_v$. Hence the effect of assigning opposite contexts is
$$
 \tfrac12(C_{DM}+C_{MD}-C_{DD}-C_{MM})=\tfrac12(L_D-L_M)(R_D-R_M).
$$
The marginal linear terms cancel. The right side is half a win if both blocks change in the same direction with training and half a loss if they change in opposite directions. Otherwise it is zero. This elementary identity is a way to locate the tasks responsible for a within-question dependence effect.

### When do both blocks change?

Percent of all (request, ordered pair of different draws) combinations. The D and M columns are the cases where only the indicated training works in **both** blocks. D/M means only D works on call one and only M works in the other block. M/D is the reverse. The change in reach is half of the sum of the first two columns less half the sum of the next two. The last column recomputes the formula under independent requests in each block, keeping the same pair of training draws. It is a diagnostic for how much average differences in competence would explain if the question did not tie the two calls together.

| Task | Size | Procedure | D | M | D/M | M/D | Δ reach | Independent requests |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SQL | 1B | Repeated retrieval | 1.37 | 3.99 | 0.59 | 0.44 | +2.16 | +0.15 |
| SQL | 1B | Different prompts | 0.90 | 0.74 | 1.50 | 0.38 | −0.12 | −0.04 |
| SQL | 7B | Repeated retrieval | 3.04 | 4.25 | 0.32 | 0.31 | +3.33 | +0.03 |
| SQL | 7B | Different prompts | 0.92 | 1.18 | 0.71 | 0.80 | +0.29 | −0.00 |
| SQL | 13B | Repeated retrieval | 1.57 | 2.02 | 0.52 | 0.39 | +1.34 | +0.00 |
| SQL | 13B | Different prompts | 0.68 | 0.55 | 0.36 | 0.76 | +0.05 | +0.02 |
| Tools | 1B | Repeated retrieval | 1.21 | 13.36 | 0.28 | 0.19 | +7.05 | +1.50 |
| Tools | 1B | Different prompts | 0.98 | 0.90 | 5.00 | 0.22 | −1.67 | −1.02 |
| Tools | 7B | Repeated retrieval | 2.23 | 4.66 | 0.35 | 0.28 | +3.13 | +0.08 |
| Tools | 7B | Different prompts | 1.63 | 0.42 | 1.95 | 0.25 | −0.07 | −0.02 |

At 7B on SQL the two recipes are closely matched on average. Which recipe helps varies considerably by request, and those differences line up across blocks when each retrieves the same memory. Pairing different recipes reduces the frequency of losing twice on the same request. At 1B on tools with different prompts the direct prompt works much better after direct training while the two demonstration prompts favor training with demonstrations. One of the opposite assignments is especially bad. Direct first with M on the other calls beats the reverse order by 8.96 points [6.95, 11.01] with different prompts. The direction reverses on SQL at 7B (−1.70 [−3.35, −0.01]) and 13B (−1.68 [−3.07, −0.41]). These comparisons drop the fixed marginal restriction.

### Where is the dependence effect strongest?

The effect of pairing different training contexts with repeated retrieval less its effect with three different prompts, in percentage points. Intervals use the same paired resampling as the parent studies. All independently trained draws contribute to each estimate, with their predictions held fixed for inference.

| Task | Size | Change in reach | Change in submitted accuracy |
|---|---|---|---|
| [SQL](../results/skills/dependence445/sql1/all.csv) | 1B | +2.28 [1.58, 3.15] | +1.57 [0.83, 2.46] |
| [SQL](../results/skills/dependence445/sql7/all.csv) | 7B | +3.03 [2.35, 3.82] | +1.97 [1.19, 2.86] |
| [SQL](../results/skills/dependence445/sql13/all.csv) | 13B | +1.29 [0.80, 1.83] | +0.85 [0.27, 1.54] |
| [Tools](../results/skills/dependence445/tool1/all.csv) | 1B | +8.72 [7.53, 9.94] | +8.88 [7.62, 10.13] |
| [Tools](../results/skills/dependence445/tool7/all.csv) | 7B | +3.21 [2.39, 4.04] | +2.99 [2.23, 3.78] |

These procedures also change decoding. The [forthcoming memory experiment](439_shared_memory_pre.md) holds decoding fixed. A learned selector can also change how many available wins are lost. The identity concerns only reach. Comparing to independent requests measures shared sensitivity to inputs, which could include validity, question difficulty or memorization. It cannot locate a cause inside the network.

[Job 7811547](../logs/ed-over445-7811547.log) verified the identity separately on every task and pair of draws, reproduced the five previous sets of matched effects, and computed the paired contrasts and results by draw. The comparison on repeated direct input (DAB) is also in each output.
