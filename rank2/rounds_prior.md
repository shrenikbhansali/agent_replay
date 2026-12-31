# What exact pair balance leaves undetermined

**Recommended claim.** A deployment rule chooses one answer from an available group by fixed scalar scores. Even if we know every candidate's score and grade and every indexed pair's co-occurrence rate on every item, a change in higher-order co-availability can change both the expected grade and which judge is best. With 16 candidates and groups of four, one judge's grade can move by at most 25 percentage points. Two judges can simultaneously exchange first place by that full margin in *each* direction, even with a correct answer in every group. The proof below and the paired history-to-assessment intervention in [rounds_study.md](rounds_study.md) address different questions. The first is a worst case. The second tests whether real differences are predictable.

## Closest prior claims and their boundaries

| Threat | What the primary source already supplies | What remains to distinguish |
|---|---|---|
| **Very close in form** | [Dedov, JointRank, ICTIR 2025, §§4.2–4.4, 5.1](https://arxiv.org/html/2506.22262v1#S4.SS3) explicitly casts LLM reranking as block design. §4.3 defines BIBDs and treats all-pairs ranking as block size two. §4.4 discusses rows and columns of a square. It compares several incomplete and randomized arrangements under oracle rankings. | JointRank uses local rankings to form pair comparisons and aggregate a single global ordering. With a consistent pointwise order and exact pair coverage, its pair matrix would be identical across our designs. We condition on the availability of one group and value that group's winner. Avoid claiming the first BIBD analysis for LLM ranking. |
| **Very close in objective design** | [Clavié et al., DealRank, §2, Props. 2.1–2.2 and §4](https://arxiv.org/html/2611.22392v1#S2) analyze which items are grouped, prove optimality of distributing high ranks across groups under a retriever model, and contrast schedules with a consistent ranker. Their loss counts top items eliminated by group quotas, with retrieval metrics measured separately. | They vary pair exposure and have a final ranking call. Their choice of schedule already affects useful downstream quantities. Here equal pair exposure is a constraint, and the output is one winner of one random block. A globally best answer wins its own group whenever available. |
| **Underlying mathematical nonidentification** | [Saari and McIntee, Mathematical Social Sciences 2013, abstract and introduction](https://doi.org/10.1016/j.mathsocsci.2013.02.002) characterize possible positional outcomes given pairwise tallies for three candidates. Plurality outcomes can vary at fixed tallies. | A broad claim that equal pairwise data can mask a different positional outcome is old. We have a *single consistent total ordering per judge and item*, complete once-only pair coverage in separate groups, fixed identities, and external grades. Only the grouping changes. |
| **Closest evaluator theory** | [Viola, §3, App. A.2, App. D.3](https://arxiv.org/html/2611.41627v1) derives sharp possible regret from reported evaluator statistics including pair accuracy, and evaluates reward models at best-of-32. [Wen et al., ICLR 2025, Finding 4, Figs. 6–7, App. 8.8](https://arxiv.org/html/2410.05584v5) vary responses per prompt under controlled budgets and study association with policy regret. | Viola varies the evaluator under a statistic constraint on fixed tasks. Wen et al. change evaluation sampling. We fix **all** evaluator outputs and vary the law of a menu of fixed size while preserving the complete pairwise record. |
| **Existing empirical evaluations** | [Zhou et al., RMB, p. 5, BoN construction](https://proceedings.iclr.cc/paper_files/paper/2025/file/427f20d90386fd27804f1831d6a3d48f-Paper-Conference.pdf#page=5) already evaluate both pairs and larger groups. [Landesberg, §§3–5](https://arxiv.org/html/2603.12520v1) treats within-question agreement, best-of-four decisions, ties and a matched pair audit. [Marjanovic et al., REALM 2026, pp. 4–5 and App. A.7](https://aclanthology.org/2026.realm-1.33.pdf#page=5) evaluate historical generator pools with a hierarchical LLM tournament. | The broad motivations of measuring decision utility, assessing multiple group sizes and choosing generator pools are occupied. The useful contrast is the *same* question, 16 scored answers and 120 pair records, with two historical schedules and crossed deployment decisions. |
| **Experimental-design precedent** | [Llobell and Jaeger, Food Quality and Preference, publisher abstract](https://www.sciencedirect.com/science/article/pii/S0950329326003083) evaluate BIBDs under perfectly consistent respondents, studying discrimination and error-variance stability. [Swartz and Tang, §§2–4, Table 1](https://www.sfu.ca/~tswartz/papers/pb_design.pdf#page=4) explicitly give the 16-player, five-round, twenty-quartet design with each pair together once. | The abstract of the first paper describes varying structural design parameters and best-minus-worst scores. The second studies partner/opponent assignments. Claim neither the incidence construction nor the observation that design can affect preference elicitation. The consumer-study comparison is abstract-level only. |
| **Sports and manipulation** | [Wessel et al., EJOR 2026, abstract and prologue](https://fspieksma.win.tue.nl/papers/EJOR2026paper.pdf#page=1) distinguish strength-aware fairness from simple round-robin balance under home advantage. [Kim and Vassilevska Williams, IJCAI 2015](https://ijcai.org/proceedings/2015/85) study seeding to make a preferred player win a single-elimination event given fixed pair outcomes. | The first varies conditions of paired matches. The second selects which comparisons occur. Our matched pairs have identical participants and outcomes, there is no bracket, and a judge's preference ordering can be perfectly transitive. A global single-elimination winner would be invariant under that order. |
| **Optimization and combinatorics** | [Barré et al., §2](https://arxiv.org/html/2307.13656v1#S2) optimize assortments subject to product visibility requirements under multinomial logit choice. After removing common blocks, the two sides of our design difference form a Steiner trade in the sense of [Gray and Ramsay, 2000, p. 133](https://combinatorialpress.com/jcmcc-articles/volume-034/on-the-spectrum-of-steiner-vkt-trades-1/). | Exposure-constrained menu optimization and replacements preserving pair incidences are established. The empirical search also resembles familiar exchange heuristics. Emphasize the payoff diameter, the joint reversal and the test of matching a judge to an availability law. |

I found no direct statement of the sharp diameter or simultaneous reversal below in these sources. The upper bound is elementary. The evidence for novelty is strongest for the combination of a tight construction with shared grades, recorded pointwise orders, and prediction on held-out items under exact pair balance.

## Sharp bound and its assumptions

Use fixed grades $y_i\in[0,1]$ and one total order per item and judge. Resolve score ties by a fixed priority before forming any group. For an order-$q$ plane the number of blocks is $b=q(q+1)$, each candidate appears $q+1$ times, and each pair once. These counts are forced by double-counting pairs. A uniformly sampled block has singleton mass $1/q$ and pair mass $1/b$. This differs from independent inclusion. Pairwise accuracy, including its entire curve over global tie thresholds, is fixed when computed with those exposures. Reweighting pairs conditional on other members or changing the score with the group would break the premise.

**Theorem.** Let $V_j(D)$ be expected winner grade for judge $j$ under block law $D$. For any two laws $A,B$ with those uniform singleton and pair probabilities, including arbitrary randomized laws,
$$
|V_j(A)-V_j(B)|\le d_q=\frac{q-2}{2q}.
$$
The result holds pointwise on each prompt and after any common averaging over prompts. If grades occupy $[a,b']$, multiply by $b'-a$.

**Proof.** Number candidates by their position $i$ in this judge's order, starting at one. Conditional on appearing, candidate $i$ can lose only to a predecessor. A union bound gives the following unconditional common mass under both laws.
$$
  p_i(D)=\Pr_D(i\text{ wins})\ge
  \left[\Pr_D(i\text{ appears})-\sum_{r<i}\Pr_D(i,r\text{ appear})\right]_+
  =\frac{(q+2-i)_+}{q(q+1)}.
$$
The lower bounds sum to $(q+2)/(2q)$. Subtract this same vector from each winner distribution. Each remainder is nonnegative with mass $d_q$. Hence the absolute gap for any bounded grades is at most $d_q$. For $q=4$ the common counts are $5,4,3,2,1$, leaving only five of twenty blocks free in this calculation.

For any fixed pair $j,k$, the two crossed losses $x=V_j(A)-V_k(A)$ and $z=V_k(B)-V_j(B)$ satisfy $x+z\le2d_q$. In particular $\min(x,z)$ and the **average** matched-minus-crossed benefit are at most $d_q$. No general $d_q$ cap follows for *one* crossed loss, or for the difference of a judge's increments over a second schedule-dependent policy. The latter admits the $2d_q$ bound. The same upper bounds apply when fitting uses history only and we condition on all fitted objects.

### A sharp 16-generator example with perfect opportunities

Use the [GF(4) schedule generator](rounds.py) and the following **one-based** labels. Let $A$ be the ordinary row-major plane. Apply the involution $\rho=(3\ 8)(4\ 12)(10\ 15)$ to its labels to obtain $B$. The grades are zero on $\{5,6,7,10,15\}$ and one elsewhere. Judge 1 ranks $1,\dots,16$, best first. Judge 2 ranks $\rho(1),\dots,\rho(16)$. Give both the same strictly decreasing score sequence by rank. Judge 1's winning multiplicities by identity are

| Design | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A |5|4|4|4|1|0|0|0|1|0|0|0|1|0|0|0|
| B |5|4|3|2|2|1|2|0|0|1|0|0|0|0|0|0|

The map preserves every grade. Thus corresponding blocks even have identical grade multisets. All twenty have a good answer on both sides. The payoffs for judges 1 and 2 are $(.95,.70)$ on A and $(.70,.95)$ on B. Each judge has the same grade-by-score sequence as the other and the same pooled pair accuracy at every threshold. Indexed comparisons for a given judge remain identical **across designs**. The two judges may disagree on particular pairs. The signed gap moves by 50 points and the matched choice beats the crossed choice by 25 on both schedules. If the deployment design is hidden and equally likely to be A or B, any rule restricted to choosing one of these judges from schedule-invariant information incurs mean regret 12.5 points. This argument does not require pairwise inconsistency, score ties, different oracle coverage or a change of candidate quality.

```python
import numpy as np
from rank2.rounds import rounds, validate

A = rounds(4)
rho = np.arange(16)
for i, j in ((3, 8), (4, 12), (10, 15)):
    rho[i-1], rho[j-1] = j-1, i-1
B = np.sort(rho[A], axis=-1)
good = ~np.isin(np.arange(1, 17), [5, 6, 7, 10, 15])
assert np.array_equal(good, good[rho])
for s, target in ((A, (19, 14)), (B, (14, 19))):
    assert validate(s) and good[s].any(-1).all()
    wins = s.min(-1), rho[rho[s].min(-1)]
    assert tuple(int(good[w].sum()) for w in wins) == target
```

### Simultaneous sharpness at every prime power

Take field elements $x_0=0,x_1=1,x_2,\ldots,x_{q-1}$. On A assign consecutive labels $kq+1,\ldots,kq+q$ to the line $x=x_k$, putting its parabola point $(x_k,x_k^2)$ first. Order line zero by $y=x_0,\ldots,x_{q-1}$. Use the involution
$$
 \rho=\prod_{k=1}^{q-1}(k+1,\ kq+1)
$$
to relabel A into B. Give grade one precisely to
$$
 G=\{3,\ldots,q\}\ \cup\ \{kq+1:2\le k\le q-1\}.
$$
Again use the identity and $\rho$ as the two priority orders. The grade set is invariant under $\rho$.

On A the first line supplies the winner of every nonvertical line. Every label $3,\ldots,q$ wins $q$ times. Each good first label on the later verticals wins its own vertical once. The first judge thus has $(q+1)(q-2)$ good wins. On B the first $q$ labels occupy the parabola. No three are collinear, since a line meets its graph at most twice. Thus $i\le q$ wins exactly $q+2-i$ times. By the first $2q$ labels every vertical has a point and $x=1$ is complete. This meets every line, so none of the remaining good labels wins. Good wins total $\sum_{i=3}^q(q+2-i)=(q+1)(q-2)/2$. The second judge exchanges those payoffs because $\rho^2$ is the identity. This gives $(2d_q,d_q)$ and $(d_q,2d_q)$ and proves sharpness for both objectives. The preceding four-way example additionally achieves perfect oracle coverage.

## Two useful refinements

**Which positional policies are immune?** Suppose a policy samples rank $r$ within its group with fixed probability $c_r$. Expected grade is unchanged under every plane relabeling for all rankings and grades iff $c_r$ is affine in $r$. For any candidate, the number of predecessors across incident blocks sums to its global rank minus one. This fixes the sum of affine weights. Conversely, the other points on the $q+1$ incident lines at a designated point partition the other candidates into bins of size $q-1$. Give just the designated candidate grade one. Put $2j$ higher-ranked labels on two lines in counts $(j,j)$ or $(j-1,j+1)$ and the remainder lower, for $1\le j\le q-2$. Invariance forces $2c_{j+1}=c_j+c_{j+2}$. The most top-heavy invariant rule has $c_r=2(q-r)/(q(q-1))$, equivalently taking the better of a random pair in the group. The top receives only $2/q$ probability. This is an exact implementation check. The `Borda` ensemble in [round_fit.py](round_fit.py) averages full-roster judge ranks before a deterministic maximum, so this positional-policy invariance does not apply to it.

**A sharper oracle control at q=4.** For binary grades with $m$ good labels let $U$ be the number of hit blocks. For $m=1,2$ this count is fixed. For $m=3,4$ the first good label hits five blocks and every extra one adds at most four. Also $U\ge5m-\binom m2$ by subtracting all overlaps. The resulting range is at most three. At $m=5,6$ the same lower bound gives 15 and $U\le19$. Indeed six points hitting everything would force, in every round, counts $(3,1,1,1)$ or $(2,2,1,1)$. The 15 pairs of good labels force the first pattern in every round. Each good label would then meet an even number of good rivals, contradicting its five distinct such rivals. For $m\ge7$ sum the line counts and their squares to get $5m$ and $m(m+4)$. Cauchy gives $U\ge25m/(m+4)>15$. The case $m=0$ is immediate. Thus the oracle can change by at most 4 of 20 blocks. This extends to general grades in $[0,1]$ by integrating hit indicators over grade thresholds. The blocking step also follows from [Brouwer and Schrijver 1978, p. 251](https://ir.cwi.nl/pub/9858/9858D.pdf#page=1).

This 20-point oracle bound is attained. Put the same six good identities in row-major positions $\{1,3,6,7,9,10\}$ versus $\{1,2,3,4,5,9\}$ to obtain 15 versus 19. I checked the witnesses above with synthetic labels on the implementation for $q=3,4,5$, and enumerated all $2^{16}$ binary grade subsets for the four-way oracle range.

## Reporting guardrails

* The law samples one group uniformly from twenty. A user allowed to choose the strongest of all 16 answers has a different decision. The 20 groups on a question are repeated uses of the very same 16 scores, so uncertainty belongs at the linked question level.
* Keep historical schedule optimization and matched-versus-crossed testing separate from extrema of realized outcomes. The search budget gives attainable examples and no exhaustive upper estimate. Random slot permutations identify a typical difference against this search, with the expected payoff of a uniform random quartet.
* Distinguish a reversal of a chosen pair, a change in the historical field winner, positive crossed losses on both assessment schedules, and a change of the assessment-best judge across the entire field. The code records different indicators for these. The matched-versus-crossed statistic is signed. Loss to the best judge in hindsight is a different quantity.
* The [development plan](rounds_study.md) follows earlier work on the same questions. This supports an in-archive sensitivity result. Reserve prospective claims for an independently specified assessment. No archive rows, ratings or unreported assessment outputs were used for this note.
