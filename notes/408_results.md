# How much of a learned procedure can one rule explain?

[Support control](406_support_pre.md) · [Exhaustive audit](408_reach_pre.md) · [Single-rule test](409_dominant_pre.md) · [Induction control](../src/mine406.py) · [Every edit](../src/all408.py) · [Rule interventions](../src/drop409.py)

December 17. We learned a useful family of edits with a narrow effect. Our strongest example is 7B M. Removing every operator that both changes selected columns and changes the order clause eliminates most of the gain in this example. A compact manual edit, written after observing this, is competitive when paired with the same learned score. Avoid claiming a generally superior code generator. The evidence is stronger for how useful corrections depend on which errors the learner makes.

## Matching the evidence

Use all 1,495 real errors in the first archive. Run all manual operations on each. Among 7,235 proposed transformations, 342 match the ordered result of the approval on 279 questions. Checking costs 7,009 additional executions beyond the original drafts and the full replay uses 9,592. Construct structural preconditions and transformations from the outputs of these manual edits exactly as for the learned library. This gives 50 different verified rules. Require that a fresh invocation of the fixed grammar actually contains the candidate before offering it. Rank the library with the same question comparison and database support as 396. The learned library had 135 rules from 284 successful source replays on 245 questions. Counts refer to pairs and may include multiple operations for a single error.

Each library gets its corresponding score trained from real and synthetic errors. **Both scores use the same actual mistakes.** A second control replaces question similarity by zero and uses only the number of supporting databases and number of parents, with text tie breaking. As elsewhere, report seeds 3732 and 3733 averaged before paired bootstrap resampling of databases. All limits are at most four added SQL executions per question, using the same log(5) margin. Confidence intervals are pointwise and the panel has been used in many earlier comparisons.

| Size and training | Gain with induced rules, points | Gain with manual rules | Difference | Induced history vs frequency |
|---|---:|---:|---:|---:|
| [7B M](../results/skills/spider/learn348/tree395/full408_7_M/repeats.csv) | 1.17 [0.44, 2.00] | 0.20 [−0.21, 0.62] | 0.96 [0.43, 1.62] | 0.12 [−0.25, 0.49] |
| [7B D](../results/skills/spider/learn348/tree395/full408_7_D/repeats.csv) | 0.36 [−0.11, 0.89] | −0.04 [−0.46, 0.39] | 0.40 [0.05, 0.96] | 0.28 [−0.08, 0.73] |
| [1B M](../results/skills/spider/learn348/tree395/full408_1_M/repeats.csv) | 0.68 [0.16, 1.33] | 0.40 [−0.10, 1.06] | 0.28 [−0.04, 0.61] | 0.04 [−0.30, 0.38] |
| [1B D](../results/skills/spider/learn348/tree395/full408_1_D/repeats.csv) | 0.36 [−0.12, 0.90] | 0.12 [−0.28, 0.58] | 0.24 [0.04, 0.52] | 0.12 [−0.20, 0.45] |

The matched-history manual agent uses a subset of the full fixed grammar. It previously gained 0.28 points at 7B M when allowed to use the score to order all manual candidates [401](401_results.md). A priority rule using question similarity barely changes submitted accuracy in the induced system relative to frequency. Exposure to relevant support questions as a separate ingredient remains inconclusive.

### What is reachable?

Check every single operation on every executable original parent after deduplication. A successful manual answer can have completely different syntax from the learned one. Both are judged on their actual execution. Count only questions beyond the union of the three original proposals. The last column is the subset of successful corrections by the induced system among its top four proposals whose correct answer is impossible using **any** manual edit here. Average counts per 1,244 questions.

| Model | All induced | All fixed | Both | Induced alone | Fixed alone | Chosen repairs outside fixed |
|---|---:|---:|---:|---:|---:|---:|
| 7B M | 81.5 | 85.5 | 55 | 26.5 | 30.5 | 13.5 |
| 7B D | 73 | 81.5 | 45 | 28 | 36.5 | 5 |
| 1B M | 54 | 60.5 | 39 | 15 | 21.5 | 2.5 |
| 1B D | 41 | 47 | 28.5 | 12.5 | 18.5 | 1.5 |

Full manual reach exceeds full induced reach in every setting, even though the latter generated more programs. In 7B M the [diagnostic](../results/skills/spider/learn348/tree395/full408_7_M/cost.csv) takes about 23 CPU wall seconds to construct both proposal sets and about 3.6 seconds to evaluate them on 1,244 questions on one shared node. This is an offline audit. It does not measure end-to-end latency of the deployed agent. At 7B M, the 27 exclusive corrections in two runs [cover 16 questions across eleven databases](../results/skills/spider/learn348/tree395/full408_7_M/fixes.csv). The contribution is concentrated, with 22 attributed to a single rule.

### Removal, substitution and a strong alternative

A frequent mistake is to return a group and its count when the question asks only for the group with the highest count. The induced rule takes a two-expression projection, a column and an aliased count, with an order clause. It returns just the column and orders by the count descending. A simple alternative drops the extra aliased count on grouped requests and sorts by the count with the original direction. This manual alternative was designed **after** examining the result. It is scored using the same prefix comparison learned from the induced grammar. Neither intervention retrains the comparison model. [All runs](../results/skills/spider/learn348/tree395/omit409/seeds.csv) · [Paired estimates](../results/skills/spider/learn348/tree395/omit409/repeats.csv)

| Model | Full gain | Attributed to this rule | Without this rule | Without family | Only this rule | Only this rule, take first | Targeted manual | Targeted, take first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B M | 14.5 | 11 | 15.5 | 3.5 | 11 | 4.5 | 12.5 | 5.5 |
| 7B D | 4.5 | 1.5 | 5 | 2.5 | 1.5 | −3.5 | 3 | −2 |
| 1B M | 8.5 | 2 | 7.5 | 6.5 | 2 | −0.5 | 2 | −0.5 |
| 1B D | 4.5 | 0.5 | 4.5 | 4 | 0.5 | −4.5 | 0.5 | −4.5 |

Gains are net additional correct submissions. Removing the rule allows other edits to substitute. At 7B M it has 11 net attributed successes yet removal **increases** accuracy by one answer. Removing the family of joint projection and ordering changes costs 11 answers, or 0.88 points [0.42, 1.47]. The full system's advantage over the targeted manual rule is just two answers, 0.16 points [−0.34, 0.70]. The targeted solution uses around 48 extra executions per 1,244 questions, compared with roughly 3,967 for the original four-proposal policy. As an after-the-fact diagnostic it is very strong. Counting attributed successes would have badly overstated the necessity of the single rule. A cost comparison should include this alternative.

### Interpretation

Repeatedly examining one panel can reveal simple ways to specialize to that panel. The most compelling result needs to survive unfamiliar data, varying procedures, and agents trained from their own early mistakes. [410](410_refresh_pre.md) tests how the solver, archive and correction system change over successive blocks. The underlying collector for 399 and 408 is held fixed. Nothing in this result establishes independent discovery across different streams.

