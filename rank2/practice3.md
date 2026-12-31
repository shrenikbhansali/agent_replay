# Additional applications of sparse finite-pool reporting

The strongest exact interior-budget match in this screen is a text-to-image preprint. Two peer-reviewed math and code papers support a narrower question about random deletion from the largest published pool. I found no peer-reviewed NLP or code table in this screen documenting exact uniform-subset means at several interior budgets. The calculations below use public aggregates only. Run `python3 -B rank2/practice3.py` to reproduce them offline. All intervals allow a full final digit of display error. This is an explicit assumption, independent of uncertainty over new prompts.

## Can a reader exclude an unseen crossing?

[Salil Bhatnagar, 2026, Table 1](https://arxiv.org/pdf/2611.33232v1#page=6) compares selectors on a base generator with a single sample from its RL counterpart. Under the registered automatic correctness rule on 398 test prompts, base accuracy is 41.2%, the vision-language selector reaches 58.8% at 16, and a perfect selector reaches 75.6% there. One RL sample scores 68.0%. [§5.2](https://arxiv.org/pdf/2611.33232v1#page=7) adds 60.3% at 32 for the vision-language selector. [§4](https://arxiv.org/pdf/2611.33232v1#page=5) and [Appendix C](https://arxiv.org/pdf/2611.33232v1#page=20) give exact expectations over uniform subsets without replacement and uniform ties. The author computes all integers through 32 and reports no crossing. We check whether a reader can recover that conclusion from a few printed numbers. This comparison concerns the automatic rule. Human checks use different data and procedures.

**Yes, if the perfect selector is included.** Let $F_k$ denote the base model with the vision-language selector and $P_k$ the perfect selector. At ±0.1 percentage points (pp) on each input, the following bounds hold simultaneously for all 32 integer budgets. All maxima of the certified upper envelopes occur at K = 5.

| Inputs for the base model | Upper bound on every $F_k$ | Lower bound on one RL sample |
|---|---:|---:|
| $F_1,F_{16},F_{32},P_{16}$ | 67.791% | 67.9% |
| Also $P_{32}$ | 65.958% | 67.9% |
| Same five inputs coarsened to 41, 59, 60, 76, 81 and RL to 68, each ±0.6 pp | 67.290% | 67.4% |

[Table S17](https://arxiv.org/pdf/2611.33232v1#page=31) gives $P_{32}$ from 319 and 79 disjoint prompts as $(319\cdot84.6+79\cdot64.6)/398$ percent. The coarser release is our experiment. Its radius covers both rounding steps. Omitting both oracle inputs permits a synthetic example of 398 rows of 32 binary grades with rank counts 240, 69, twelve 398s, 162 and seventeen zeros. Its $F_1,F_{16},F_{32}$ agree within 0.1 pp and $F_5$ reaches 78.77%. This demonstrates ambiguity of three values alone.

**Selector choice.** Table 1 also gives CLIPScore at 47.2% and PickScore at 46.5% at 16. The vision-language selector beats each by at least 0.22 pp at every K from 13 through 19 using the original four inputs and these two cells. We chose this interval after screening. To check each competitor, for $k\le16$ delete uniformly from a random 16-list. Its winner survives with probability $k/16$, and any replacement can succeed only on a list with some correct item. Thus $F_k^{\rm comp}\le(k/16)F_{16}^{\rm comp}+(1-k/16)P_{16}$. For $k>16$ delete down to 16 to get $F_k^{\rm comp}\le(k/16)F_{16}^{\rm comp}$.

### How to verify the bounds

[§3](https://arxiv.org/pdf/2611.33232v1#page=4) gives all prompts 32 seeds and hard prompts more. These bounds require the same fixed pool per prompt for all inputs. Any such pool of width at least 32 works. Draw a uniform 32-subset first and then a uniform K-subset of it. The latter is uniform in the original pool. Average over the induced 32-slot binary rank words and tie priorities. A word with $c$ passes has oracle value $P_j(c)=1-\binom{32-c}{j}/\binom{32}{j}$.

For an upper bound on $\pm F_k$, subtract a linear combination of the reported $F$ and $P$ functionals. With $w_k$ the finite rank weights and $r=\pm w_k-\sum_i a_i w_i$, the largest residual in probability units is

$$\max_{0\le c\le32}\left(\sum_{\ell=1}^c r_{(\ell)}-\sum_j b_j P_j(c)\right),$$

where $r_{(\ell)}$ are sorted decreasingly. For each count the correct slots can occupy the largest residual coefficients. Add 100 times this maximum to the worst signed linear combination of the reported intervals in pp. [The checker](practice3.py) verifies rounded dual coefficients from column generation with exact rational arithmetic. Optimality is unnecessary.

## Peer-reviewed benchmarks with a full-pool endpoint

We propose capping each list at K by uniform deletion, freezing grades, scores and tie priority. If A and B are full-pool mean accuracies and each pool has at most T slots, their difference has lower bound $(K/T)(A-B)-(1-K/T)O$ at cap K, where $O$ is mean oracle accuracy. Apply the preceding survival argument to both judges. For shorter lists their survival probability only increases. These capped evaluations are ours.

- [Zhou et al., JETTS, ICML 2025](https://proceedings.mlr.press/v267/zhou25af.html). [§3.2](https://arxiv.org/pdf/2504.15253v2#page=3) generates one greedy and nine sampled responses. [Single-instance scoring](https://arxiv.org/pdf/2504.15253v2#page=4) averages tied grades. [Table 5](https://arxiv.org/pdf/2504.15253v2#page=23) on HumanEval+ with Llama 8B gives Skywork RM 27B 67.07%, Themis 8B 56.96%, oracle 79.88%. At cap nine the certified lead is **1.092 pp** with ±0.01 pp cells. On MATH with Qwen-M 7B, SFR-Judge 12B 67.42% versus Prometheus 7B 50.09%, oracle 80.14%, gives **7.564 pp**. The [README](https://github.com/SalesforceAIResearch/jetts-benchmark/blob/1b8c9539624e11252d91c47bbb0f8399ad754670/README.md#L63) permits shorter lists. The [public script](https://github.com/SalesforceAIResearch/jetts-benchmark/blob/1b8c9539624e11252d91c47bbb0f8399ad754670/scripts/reranking.py#L39-L45) counts the first ranked response. Use the tie convention behind the reported cells consistently. Exclude pairwise round robins, whose order can depend on the subset.
- [Guo et al., SWIFT, KDD 2026](https://doi.org/10.1145/3770854.3780302). On MATH with Llama-3.1-8B, [Table 1](https://arxiv.org/pdf/2505.12225v3#page=5) gives 62.6% at 64 versus at most 53.4% for all seven alternatives. With ±0.1 pp and $O\le100$%, SWIFT leads all seven by at least **0.484 pp** at caps 59 through 64. Define each full pool by the first up to 64 slots scored for that cell. [Evaluation code](https://github.com/aster2024/SWIFT/blob/4001264b36c96edfe7c316d25c1d8ea80440f0da/eval/bon_eval.py#L45-L76) uses fixed prefixes and a stable sort for scalar selectors, so its 4 and 16 results cannot supply exact random-subset anchors.

## Other exclusions

[Hassid et al., COLM 2024, Eq. 4](https://arxiv.org/pdf/2404.00725v2#page=7) give the exact forward rank formula. The [ranker comparisons](https://arxiv.org/pdf/2404.00725v2#page=8) show curves against normalized time without numerical levels. [Huang et al., ACL 2024, Appendix C](https://aclanthology.org/2024.acl-long.78.pdf#page=14) use a score-dependent eligible set, sample K from it and count any pass. That changes both the sampled population and the event. Neither paper supports a claim of faulty interpolation.
