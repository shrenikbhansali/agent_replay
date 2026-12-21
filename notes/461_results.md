# Training changes how much a second memory helps

[Study design](461_pre.md) · [Frozen votes](../results/program/461/grid/seal.json) · [Graded outputs](../results/program/461/grid/graded.json) · [Sensitivity protocol](461_independent_pre.md) · [Accounting](467_pre.md)

**First panel, 20 December 2026 at 03:29 UTC.** Across 256 familiar Spider training-source development questions in 28 databases, choosing a different set of examples for each attempt instead of sharing one set increased three-call coverage in both conditions. It helped substantially more after training on direct prompts (D) than after training with demonstrations (M). These comparisons reuse exactly the same nine outputs, with the same slot marginals. Coverage means at least one answer matches the reference result. Submission uses a frozen vote. Reference comparisons are on a single database instance. This is development evidence.

## All four cells

Percent. Each number averages over the requested assignments and three paired training draws at OLMo-2 7B. CIs in the other tables are marginal 95% percentiles from 10,000 paired database bootstrap samples, conditional on these draws. There were no missing reference outcomes. The initial run uses common uniforms across rows within each sampling column.

| Decoder and related demonstrations | D shared | D split | M shared | M split | Interaction in points |
|---|---:|---:|---:|---:|---:|
| Ordinary, coverage | 54.64 | 59.31 | 59.33 | 60.74 | −3.26 [−4.73, −1.83] |
| Ordinary, submitted | 51.22 | 53.75 | 53.86 | 54.28 | −2.13 [−3.30, −1.04] |
| Constrained, coverage | 56.08 | 60.87 | 60.50 | 61.83 | −3.47 [−4.95, −2.04] |
| Constrained, submitted | 52.13 | 54.17 | 54.64 | 54.97 | −1.71 [−3.03, −0.50] |

Under the constraint, per-call accuracies were 47.66% (D) and 49.49% (M). The highest observed coverage here is still M with split rows. The negative sign describes how much split gains change after training. Coverage interactions were −4.10, −2.60 and −3.71 points across the three draws. [Ordinary](../results/program/461/grid/ON.csv) · [Constrained](../results/program/461/grid/CN.csv) · [By seed](../results/program/461/grid/seeds.csv)

## Which input changes matter?

| Decoder | Content | D split gain | M split gain | I coverage | I submitted | J coverage |
|---|---|---:|---:|---:|---:|---:|
| Ordinary | Related | +4.67 | +1.41 | −3.26 | −2.13 | −1.43 |
| Ordinary | Low overlap | +3.56 | +0.89 | −2.67 | −1.09 | −1.34 |
| Ordinary | Same SQL, reworded | +0.30 | +0.07 | −0.24 | +0.22 | −0.14 |
| Constrained | Related | +4.80 | +1.32 | −3.47 | −1.71 | −1.40 |
| Constrained | Low overlap | +3.65 | +0.87 | −2.78 | −1.22 | −1.33 |
| Constrained | Same SQL, reworded | +0.46 | +0.15 | −0.30 | +0.04 | −0.25 |

The constrained related contrast differs from the rewording control by −3.17 [−4.69, −1.72] points and from low overlap by −0.69 [−2.42, 1.08]. The difference from ordinary decoding is −0.22 [−0.59, +0.14]. The analogous change in the benefit of mixing independently trained versions (J) was −1.40 [−2.13, −0.77] on the constrained related grid. Each slot's marginal distribution is held fixed across those four cells. The J difference between related and low overlap was −0.07 [−1.05, +0.82]. [Paired contrasts](../results/program/461/grid/contrasts.csv)

Low-overlap examples were matched to the original examples within 0.063 tokens on average in absolute length per example. Lexical Jaccards averaged 0.196 and 0.004. This control still has solved SQL and familiar operations. The rewording control varies the demonstration question by a deterministic rephrasing or wrapper. Both tests leave the current instruction untouched. Matching first rows on N and P reproduced the same parsed queries and outcomes in the [control table](../results/program/461/grid/check.csv).

## Validity and concentration

Execution rates on related rows rose from 77.95% to 82.02% for D and from 81.89% to 84.98% for M. Under the mask, 1,200 of 6,912 D and 957 of 6,912 M calls still failed with column errors. A whitelist of schema identifiers cannot enforce scope, alias binding and all SQLite restrictions. The [decoder](../src/schema461.py) restricts SELECT statements, names, functions, aliases, subqueries and operators. It omits constructs including WITH and window functions. [Failure counts and mask interventions](../results/program/461/grid/status.csv)

The interaction in availability of at least one executable answer is −2.26 [−3.61, −0.90] under the constraint. On the 49.48% of request and draw pairs with all 18 calls executable under both versions, the contribution to the full-denominator coverage interaction is −1.00 [−2.20, −0.12]. This is a selected subset. In a separate [enumeration](../results/program/467/grid.csv) that keeps validity and column win totals and redistributes successes over valid rows independently, the reference interaction is −1.38 [−2.27, −0.55] and the residual is −2.09 [−3.37, −0.94]. The residual on the related panel differs from that on the low-overlap panel by −0.01 [−1.45, +1.47]. These accounting components do not isolate causal mechanisms. The historical unconstrained interaction on exactly these 256 questions was −3.58 [−5.19, −1.92].

Across all unordered call pairs the fraction with the same ordered **wrong** result fell from 21.54% to 15.83% with splitting for D, compared with 20.18% to 18.21% for M. That gives an interaction of +3.74 [2.41, 4.89]. Excluding empty and singleton-zero results while retaining the full denominator gives +3.15 [2.11, 4.12]. Repeated wrong output on one instance does not identify a wrong rule. [465](465_results.md) is designed to test this.

## Audit and scope

The first grid used 30,007,404 input and 2,666,913 output tokens in 12 jobs, with 2.99 GPU-hours in the measured run intervals before scheduler overhead. Exact receipt verification and [public execution](../logs/ed-seal461-7843169.log) locked 82,944 votes over 11,729 distinct parsed statement evaluations after within-question reuse. Hardware timing reruns on 384 matched calls had 27 differences in SQL or parse representation, six with different results or validity. The first scoring attempt hit a collision between the SQLite limit and generation length fields. Renaming the latter to “truncated” in the reporter kept the per-question data byte-identical. [Failed report](../logs/ed-grade461-7843185.log) · [Completed report](../logs/ed-grade461b-7843353.log)

**Decision.** Keep the matched search effect and test whether it survives independent sampling and execution on multiple states. At present there is no evidence of a specific dependence on related content over low-overlap examples, no general claim about meaning, and no demonstrated deployment advantage for a learning rule. A useful follow-up must distinguish program content and identifier copying from general prompt sensitivity, and must test utility against simple fallback procedures.

## Independent sampling sensitivity

20 December 2026 at 03:47 UTC. [Locked panel](../results/program/461/independent/seal.json) · [Graded](../results/program/461/independent/graded.json) · [Direct comparison](../results/program/467/sampling.csv). The second 82,944-call grid replaces shared random numbers within each stochastic column with independent streams for different rows. All 27,648 greedy outputs match the first panel in the [paired check](../results/program/467/greedy.csv). These are the same requests, training runs and example sets. This sensitivity cannot be counted as a second independent population.

| Constrained generation | Related | Low overlap | Reformatted common set |
|---|---:|---:|---:|
| Coverage interaction (pp) | −3.75 [−5.22, −2.31] | −3.58 [−4.91, −2.29] | −0.39 [−1.05, +0.30] |
| Expected at matched column success and validity | −1.29 | −1.05 | −0.16 |
| Residual (pp) | −2.47 [−3.75, −1.25] | −2.53 [−3.43, −1.68] | −0.24 [−0.76, +0.33] |

With related examples, the coverage gain is +4.90 [3.36, 6.52] after direct training and +1.15 [0.50, 1.84] after training with examples. The submitted interaction is −2.00 [−3.39, −0.81]. The coverage interaction changes by −0.28 [−1.33, +0.68] between panels. Changing the decoder from unconstrained to constrained shifts it by +0.11 [−0.42, +0.65] on the second panel. The contrast with low overlap is −0.17 [−2.09, +1.68], with formatting −3.36 [−5.14, −1.68]. The crossed learner assignment result J on related constrained coverage is −1.31 [−1.85, −0.75]. Repeated nontrivial wrong-result interaction is +3.31 [2.33, 4.15] pp. See [CN](../results/program/461/independent/CN.csv), [contrasts](../results/program/461/independent/contrasts.csv), [decomposition](../results/program/467/independent.csv).

The sampling dependence used to study how related examples change a decision does not drive the main interaction. Relatedness still fails to separate the effect from a low-overlap alternative. There is no equivalence test. Follow the demonstrator operation diagnosis in [468](468_results.md) and the direct counterfactual test in [469](469_pre.md) before attributing the finding to using specific evidence.

