# How much do we learn from a quota of commitments?

Dec 17, 06:18 UTC. [Theory](325_budget.md). This is a finite-population replay experiment. For eight complete agents on each task, merge equal answers and target the four normalized ±1 interaction coefficients, including the triple term, averaged over tasks. One entry of a reward table is observable per selected task. All other rewards are used only to evaluate the estimator in this replay. Use the realized binary outcomes, midpoint-centered Horvitz–Thompson weighting and the same reverse splitting design for each comparator. RMSE here means 100 times the square root of the sum of the four variances. It is in percentage points. A smaller error need not improve task completion.

| Change | n | allowed | uniform task then version | disagreements then distinct answer | nonzero support | optimal bound design | its upper bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| m, 1B | 433 | 27 | 2.019 | 0.542 | 0.453 | 0.438 | 0.493 |
| h, 1B | 711 | 44 | 2.634 | 1.143 | 1.002 | 0.971 | 1.009 |
| m, 7B | 433 | 27 | 1.439 | 0.339 | 0.244 | 0.244 | 0.288 |
| h, 7B | 711 | 44 | 2.472 | 1.021 | 0.889 | 0.845 | 0.885 |
| Shop, 1B→7B, both at 192 | 678 | 42 | 3.304 | 1.867 | 1.587 | 1.556 | 1.579 |
| Shop, 1B 192→1200 | 678 | 42 | 3.607 | 2.209 | 1.913 | 1.862 | 1.887 |

For m and h the programs are the crossed changes in [324](324_results.md), averaged over three starts in **variance** units. For WebShop use paired opposite-family readers and the two corresponding fitted parts. Scores use independent, validated terminal outcomes. In this table an invalid graph is a distinct terminal result with a known zero which we still charge for. See the alternative pricing mode in the data. When fewer informative rows than budget remain, allow the method to leave slots unused. The support rule chooses uniformly among affected tasks and among the answers with nonzero coefficient. This rule captures much of the reduction. The minimax design proves a guarantee, with modest further gains over that simple rule on these data. This step alone is a weak practical case for changing a learner.

[Calculator](../src/estimaterisk.py) computes trace risk exactly using conditional variance with the selected reverse splits, including the conditional covariance across tasks. For the fraction 1/16, six methods on one start of each of the first four cells and both WebShop cells were also checked against 5,000 repeated lotteries each. All 180,000 draws passed the six Monte Carlo standard error check. [Planning](../results/skills/budget325_plan_summary.csv) and [WebShop](../results/skills/budget325_shopa_summary.csv) include all budgets, joint coefficients, Gini disagreement and a local allocation variant. CPU jobs 7803144 and 7803145. The [unit tests](../results/skills/check325.json) in [editbudget](../src/editbudget.py) verify the sampler with exact small enumerations. We have reused development data in this entire experiment.

