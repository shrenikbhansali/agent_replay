# Which order does a benchmark certify?

**Best use case.** [Nguyen et al., LASeR, NeurIPS 2025, §4.1 and §4.2 Table 2](https://papers.neurips.cc/paper_files/paper/2025/file/a996037f92d46d9f5d1094d16b5f4549-Paper-Conference.pdf#page=7) define *Best RM* by taking the overall RewardBench leader among four candidates, Zephyr-7B-Alpha. They sample 30 responses per prompt and include this baseline in inference-only LongBench reranking. This is an explicit benchmark-to-reranker decision in published research. It changes tasks and uses log-likelihood rewards. Their comparison does not isolate the cost of using pairs. A defensible motivating question is whether even removing task shift and publishing results for every possible balanced pairing would suffice to justify picking a reranker.

**A credible affirmative prior.** [Malik et al., RewardBench 2, ICLR 2026, §5.1, Fig. 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/ea4fe0a56d02c93401902b5b4c6b12da-Paper-Conference.pdf#page=8) report Pearson .87 across 113 RMs between aggregate benchmark score and downstream best-of-16 performance on seven evaluations. The benchmark uses best-of-four among its formats. [Zhou et al., RMB, ICLR 2025, pp. 5–6, Fig. 22](https://proceedings.iclr.cc/paper_files/paper/2025/file/427f20d90386fd27804f1831d6a3d48f-Paper-Conference.pdf#page=5) rank by averaging pair and BoN subsets, finding high pair–BoN rank correlation for helpfulness. Pair filtering and winner–loser list construction differ. Strong empirical association can coexist with failure to logically determine the top choice.

**The concrete reader decision.** [AceMath, Findings ACL 2025, §4.3.1 Table 3](https://aclanthology.org/2025.findings-acl.206.pdf#page=8) compares reward models by rm@8 averaged over 100 random draws from 64 candidates. A demand for the same panel at 16 is a plausible *new* decision. The published averages alone supply neither exact subset means nor confidence intervals. Keep simulation error separate from rounding. A lab holding scores can cheaply publish the curve. The certification tool serves readers deciding which missing column to request.

## Strongest objections to novelty

- [Viola, 2026 preprint, Props. 4–5, App. D.3](https://arxiv.org/html/2611.41627v1) already optimizes evaluator regret on fixed outcome tables under a reported agreement constraint and applies this to PPE best-of-32. [Wang et al., 2026 preprint, App. A](https://arxiv.org/html/2612.02240v1) connect finite best-of-two to AUC and discuss failure at larger budgets. [Dorner et al., ICLR 2026, Props. 4, 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/f4d943fad13060f97dee47e5200367a8-Paper-Conference.pdf#page=7) give ROC-based i.i.d. formulas and opposite limits compatible with arbitrarily close small-budget observations. [Krichene and Rendle, KDD 2020](https://www.ijcai.org/proceedings/2021/651) already show sampling can reverse recommender comparisons in expectation.
- [Saari, 1986, §4](https://www.kellogg.northwestern.edu/research/math/papers/712.pdf#page=14) realizes arbitrary simultaneous rankings under linearly independent positional rules. [Saari and McIntee, 2013, introduction](https://doi.org/10.1016/j.mathsocsci.2013.02.002) allow different plurality orders at identical pair tallies for three alternatives. Here the alternatives ranked on the leaderboard are the evaluators. Each evaluator supplies a strict scalar ranking of responses per question. Assignment invariance and the graph rotation argument have classical precedents in [Ćustić and Klinz, p. 3](https://arxiv.org/pdf/1405.6096#page=3) and [Pretzel via Develin et al., Remark 4.3 and Prop. 4.4](https://www-users.cse.umn.edu/~reiner/Papers/toric-posets-offprint.pdf#page=13).
- I found no direct joint result under **all indexed matching totals**. Say *totals* consistently. Individual cross-grade outcomes identify the entire strict ranked-grade word from each pass's number of losses. Separate blocks could combine two weaker impossibilities. A stronger witness uses every row for both effects, with explicit margins.

## Same-row witness, synthetic

Fix $J\ge2$ judges, $p=2^r>J$ slots of each grade, $h=p/2$, and $R\ge\binom J2$ equally weighted prompts. Each judge's descending grade word on every prompt is $0^h1^{h+1}0^h1^{h-1}$. The two failure blocks are shared. Label passes by $\mathbb F_2^r$. Judge $j$ places $\{x:\ell_j(x)=1\}\cup\{0\}$ in its first pass block, using distinct nonzero linear forms.

**File choice.** To favor $j$ on a prompt, match its $\ell_j=1$ passes to the last failures and the others to the first. Judge $j$ gets $h$ wins, each rival $h/2$ by pairwise independence. Assign $0,\ldots,J-2$ favored prompts to the bottom judges in order, all others to the leader. Thus one common file realizes any strict order.

**Score choice.** Rotate the first $0^h1^h$ to the end, carrying identities, on any judge–prompt subset. The change in each prompt's total under *every* equally exposed assignment is zero because moved passes and failures cancel. The full-pool grade flips to one. At uniform subset size $K$ put $w_i=\binom{4h-i}{K-1}/\binom{4h}K$. The gain $w_1-w_{h+1}-w_{2h+1}+w_{3h+1}$ is strictly positive for all $3\le K\le4h$ since successive drops decrease weakly with a strict initial drop in their size. Assign rotation counts $0,\ldots,J-2,R$ for any second order simultaneously at every such $K$. All indexed totals stay fixed even locally. With $J=13,p=16,R=128$ the guaranteed leader gaps are $51/512$ in pair accuracy and $117/128$ in full-pool accuracy. These are existence margins for constructed scores. No trainability or typicality claim follows.

**Optional stronger statement for pooled reports.** To prescribe a different order independently at *each* $K\ge3$, append pairs of rows initially common to all judges. For $n=2p$ and $1\le i\le n-2$, take length-$n-1$ words $y,z$ with $p-1$ passes and $y-z=e_i-e_{i+1}$. Change $1y,z1$ to $y1,1z$ by moving one pass per row. The pooled shift vanishes on every file. The ranked-grade change sums to $e_i-2e_{i+1}+e_{i+2}$, adding $\binom{n-i-2}{K-3}$ successful size-$K$ subsets. This Pascal matrix is unimodular. Sufficiently many copies in both directions therefore realize any prescribed integer count changes independently per judge. Retain the file block unrotated. The construction may dilute margins severely and requires pooling.

## Additional BibTeX

The LASeR entry follows the [proceedings record](https://papers.neurips.cc/paper_files/paper/2025/hash/a996037f92d46d9f5d1094d16b5f4549-Abstract-Conference.html). Its PDF title uses “Multi-Armed.”

    @inproceedings{nguyen2025laser,
      author = {Nguyen, Duy M. H. and Prasad, Archiki and Stengel-Eskin, Elias and Bansal, Mohit},
      title = {{LASeR}: Learning to Adaptively Select Reward Models with Multi-Arm Bandits},
      booktitle = {Advances in Neural Information Processing Systems},
      volume = {38}, year = {2025}, doi = {10.52202/085713-3895},
      url = {https://papers.neurips.cc/paper_files/paper/2025/hash/a996037f92d46d9f5d1094d16b5f4549-Abstract-Conference.html}
    }
    @techreport{saari1986symmetry,
      author = {Saari, Donald G.}, title = {Symmetry, Voting, and Social Choice},
      institution = {Northwestern University}, type = {Discussion Paper},
      number = {712}, year = {1986},
      url = {https://www.kellogg.northwestern.edu/research/math/papers/712.pdf}
    }
