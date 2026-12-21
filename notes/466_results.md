# When does a new attempt repeat the same wrong result?

20 December 2026. [Instructions and simulator](465_results.md) · [pre-analysis](466_pre.md) · [model replication plan](466_replication.md) · [locked 7B votes](../results/program/466/olmo7/seal.json) · [7B report](../results/program/466/olmo7/graded.json).

One generated program per attempt. A policy votes using results on the first instance, with no opportunity to revise after learning which instance was used. Evaluate the selected program on all 32 worlds. The split and shared policies use exactly the same pool with identical slot marginals. D saw direct prompts during training and M saw demonstrations. This experiment uses **explicit language requests** and examples from approved Spider solutions. [469](469_results.md) separately makes memory necessary. Both are constructed development environments.

## OLMo-2 7B

Three draws, 21,600 generated programs, 360 requests in 120 contrast families across four schemas. Percentages. Brackets give paired percentile ranges from 10,000 resamples of 30 language patterns, conditional on draws, domains and wording. Separate pointwise intervals, exploratory throughout.

| Endpoint | D shared | D split | M shared | M split | Interaction, pp |
|---|---:|---:|---:|---:|---:|
| [One world](../results/program/466/olmo7/single.csv), coverage | 48.80 | 52.52 | 50.80 | 51.76 | −2.76 [−4.10, −1.60] |
| One world, submission | 43.92 | 45.93 | 45.68 | 46.14 | −1.54 [−2.75, −0.51] |
| [All 32](../results/program/466/olmo7/multi.csv), coverage | 42.96 | 45.93 | 43.24 | 44.00 | −2.21 [−3.13, −1.37] |
| All 32, submission | 38.80 | 40.56 | 38.92 | 39.37 | −1.31 [−2.27, −0.46] |
| [Pair returns the same wrong multiset on all worlds](../results/program/466/olmo7/interpretation.csv) | 27.18 | 21.91 | 29.28 | 27.52 | +3.50 [2.17, 4.88] |
| Pair reproduces the authored opposite | 6.72 | 6.16 | 7.65 | 7.53 | +0.43 [0.09, 0.88] |

Per-attempt strict correctness is similar, 35.51% in D versus 35.22% in M. Among programs passing one world, 472/3,924 D and 573/3,996 M programs fail on some subsequent world. See [world curves](../results/program/466/olmo7/worlds.csv). A [strict minus single comparison](../results/program/466/olmo7/strict_change.csv) changes the coverage interaction by +0.56 [−0.20, +1.45] and submission by +0.23 [−0.11, +0.69]. The mixed training-draw contrast J on strict coverage is −0.91 [−1.33, −0.51] and submission −0.56 [−1.06, −0.11].

The directional interaction survives a stronger execution test. Its interpretation needs care. Most of the repeated-wrong-result interaction lies outside the one authored opposite. Conditioning on both programs being valid but wrong still leaves a [repeat interaction](../results/program/466/olmo7/conditional.csv) of +8.04 [4.79, 11.33] points. The comparable specific-opposite interaction is +0.66 [−0.18, +1.83]. Conditioning selects different subsets across arms. Output identity is also a coarse measurement of meaning. Degenerate results could coincide on every sampled state.

With split assignment, D solves both the primary and the alternate requirement in 20.00% of family comparisons, M in 19.68%. Both primary and paraphrase pass 28.47% and 25.14%. All three pass 13.84% and 12.31%. This leaves substantial room for better transfer. The interaction in solving both different requirements is unresolved at −0.60 [−1.90, +0.65] pp. A limited claim about error concentration is better supported than a general claim about instruction understanding.


## OLMo-2 1B

[Same paired design](../results/program/466/olmo1/graded.json). On [all states](../results/program/466/olmo1/multi.csv), D and M per-attempt accuracy falls to 6.33% and 5.56%. D coverage rises from 13.27% to 14.03% and M from 11.60% to 12.01%. The coverage interaction is −0.35 pp [−1.16, +0.42], submission −0.66 [−1.50, +0.12] and mixed-draw coverage −0.25 [−0.54, +0.01]. [One state](../results/program/466/olmo1/single.csv) gives −0.35 and −0.76 pp for coverage and submission. The [same wrong result interaction](../results/program/466/olmo1/interpretation.csv) is +1.05 [0.26, 1.86] and the named opposite +0.11 [−0.02, +0.28]. Weak strict accuracy and limited support for improvement make the coverage result inconclusive. We should not advertise a model-independent change of fixed size.

## Zephyr-7B-beta

[Execution and model receipt](../results/program/466/zd/graded.json). Three paired draws on the same explicit requests. The [single-world](../results/program/466/zd/single.csv) coverage interaction is −1.16 pp [−1.94, −0.37] and submission +0.23 [−0.69, +1.17]. For [all 32 worlds](../results/program/466/zd/multi.csv), per-attempt accuracy is D 34.29% and M 36.49%. D coverage rises from 50.65% to 52.48%, M from 53.24% to 53.36%. The interaction is −1.71 [−2.75, −0.74]. The mixed-draw J is −0.40 [−0.73, −0.10]. D submission changes from 37.99% to 37.79%, M from 41.82% to 42.36%, leaving +0.74 [−0.14, +1.62]. Zephyr confirms a smaller gain in coverage and a [repeat-error interaction](../results/program/466/zd/interpretation.csv) of +1.84 [0.86, 2.84]. Among wrong valid pairs the latter is [+3.25](../results/program/466/zd/conditional.csv) [1.20, 5.38]. The named opposite interaction +0.29 [−0.07, +0.76] is imprecise.

M has **higher absolute submission accuracy** on these explicit requests paired with earlier examples from unrelated databases. [On new local conventions](469_results.md#zephyr-7b-beta) it performs dramatically worse than D. This argues against general incapacity after practice with demonstrations. The different prompt distributions and support sources preclude attributing the entire reversal to the need for memory. The smaller search gain alone does not establish a loss in overall final-answer quality.
