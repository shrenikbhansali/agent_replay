# A threshold that can count observed failures

December 17, 16:46 UTC. [Adaptive ranking](451_learn_failures.md) · [Household comparison](452_results.md). This is exploratory. The existing household outcomes are known. Keep the same policies and assignments. Evaluate the following refinement using a penalty of one vote for every eight failed assignments. Also report the fixed-sign comparison with the terminal correction below. Do not use these data to claim nominal significance for a method chosen after seeing them.

### Count only what the agent can observe

Use the same protocol as in 451. At the first $k$ committed switches, the observable signed vote is $S_k$ and the latent improvement on pending tasks is $G_k$. Let $F_k$ count the failed assignments to either of the two comparison solvers, regardless of which one. There can be many rows where both agents would succeed. On these neither the vote nor its error can move. The exact status of these rows is hidden. For example, on a deferred request no attempt reveals if either agent could solve it.

On step $i$ write $e=\Delta(S-G)$, $v=\Delta F$. Conditional on the successful release and previously opened marks, an active step has $e$ a fair sign. When the new solver alone is right, $v$ is one on the positive sign and zero on the negative. When the old one alone is right, $v$ is one on the negative sign and zero on the positive. When both fail, a nonzero error always has $v=1$. Inactive steps have $e=v=0$. A solver outside the compared pair can only contribute an inactive step. The sign is hidden in part, the value of $v$ is observable.

### A finite recursion

Fix a positive integer $L$ and a charge $b$ before opening any marks. Both can depend on the successes. Bound crossing of
$$
 L(S_k-G_k)-F_k\ge b
$$
at any of up to $D$ proposed switches. Define $U_0(x)=\mathbf 1_{\{x\le0\}}$ and $U_n(x)=1$ for $x\le0$. Otherwise set $2U_n(x)$ equal to the largest of
$$
 2U_{n-1}(x),\quad U_{n-1}(x-L+1)+U_{n-1}(x+L),
 \quad U_{n-1}(x-L)+U_{n-1}(x+L+1).
$$
Then the crossing probability is at most $U_D(b)$. At the first unused request the adversary can keep the current state or choose which error sign costs one failure. Both signs costing a failure can only reduce the result by monotonicity in $x$. An inactive step and mixtures of the four possibilities cannot exceed the maximum. Induction proves the result. In the general class where the rule can swap orientations before disclosing each request the bound is exact for **the error crossing**. Use a world with a singleton winner on each request, known to the worst-case rule. Pick the orientation to realize the dynamic choice. Omit the step or stop if the recursion stays. This does not prove sharpness for a false approval when the actual gain also has to be nonpositive, nor for a ranking against a fixed single reference.

Use the smallest positive $b$ giving risk at most $\alpha$. For all $k$ simultaneously, the lower prediction is
$$
 S_k-\left\lfloor (F_k+b-1)/L\right\rfloor.
$$
Take zero as the exact bound for the empty prefix. The calculation costs $O(LD^2)$ operations and $O(LD)$ working memory. Only states $1\le x\le nL$ need expansion. Integer upward rounding with denominator $2^{52}$ adds at most $D\,2^{-52}$ to any crossing probability. Failing to charge for the deliberate choice of orientation could make a test invalid. The hyperparameter $L=8$ is motivated by a typical few hundred failed comparisons in the household study. Its optimal value depends on where useful switches occur.

A simpler anytime alternative uses the product of $(2-\exp(-\lambda))$ per incumbent failure and $(2-\exp(\lambda))$ per alternative failure times $\exp(-\lambda G_k)$, with $0<\lambda<\log 2$. This is a nonnegative supermartingale. Each singleton row has conditional factor of mean one, and a tie gives at most one. Apply the maximal inequality with threshold $1/\alpha$. The finite recursion uses the known maximum horizon.

### A fixed subset

If all switched pairs are fixed from the successful release and no cutoff search follows, condition also on the set of active positions. If there are $n$, their sum of errors is $R_n$, a fair walk. Each active position independently consumes either a fair coin's worth of failed votes or always one. Thus $F$ stochastically dominates a binomial with $n$ trials and probability one half. The error and observed failure count need not be independent.

For an observed value $F=f$ upper bound the number active by the largest $n\le D$ with $\Pr(\mathrm{Bin}(n,1/2)\le f)>\eta$. If this limit is too small, the observed lower tail has probability at most $\eta$. On the complement use the fixed walk threshold of 431 with that upper bound on length and risk $\alpha-\eta$. To justify using the random upper length, the threshold is nondecreasing in length and the true length is fixed under the conditioning. Use $\alpha=.05,\eta=.005$ here. The ordinary exact walk bound can still be smaller if nearly all positions have a vote. The fixed-subset calculation does not apply to an order adapting to earlier rejections or maximization over cutoffs.

### Numerical checks and an exploratory sensitivity

[Recursion and independent enumeration](../src/observed453.py) in [7812284](../logs/ed-test453-7812284.log) checked 8,370 probabilities by an exhaustive maximization over all outcome pairs up to 14 stages. Fixed-set comparisons covered 294,912 paths and 270 probability checks up to length 12, using monotonicity to cover both-fail active steps. The [application](../src/power453.py) in [7812287](../logs/ed-power453-7812287.log) computed all [decisions](../results/skills/native435/adaptive452/charges/predictions.json) before checking them against the known study [452](452_results.md).

At 1,100 possible changes the 5% recursion with $L=8$ uses $b=211$. At 90 disclosed failed comparisons the correction to a score is 37. At 300 it is 63. [Summary](../results/skills/native435/adaptive452/charges/summary.csv) · [All decisions](../results/skills/native435/adaptive452/charges/trials.csv).

| Rule | 5% approvals out of 48 | Mean pending gain after test | Mean gain including trial |
|---|---:|---:|---:|
| 452 fixed ranking, flat | 1 | 0.81 | −7.73 |
| Fixed ranking with failure penalty | 17 | 11.96 | +3.42 |
| 452 updated ranking, flat | 0 | 0 | −8.54 |
| Updated ranking with failure penalty | 21 | 15.44 | +6.90 |
| Ranking from rejections only, with penalty | 5 | 3.44 | −5.10 |
| Positive initial margin, ordinary terminal test | 8 | 5.88 | −2.67 |
| Same fixed choices, terminal test with observed failures | 18 | 13.92 | +5.38 |

The 21 approved adaptive changes gained 19 to 46 pending completions apiece. The first two ranking comparisons change both the choice of prefix and the threshold. The last two hold the exact policy fixed. All lower predictions were met here. None passed the sensitivity at 5% divided by 48. These approvals are for pending work only. The average net gain also charges trials with no approval. There was no risk control on the cost of the trial in this comparison. The unconstrained fit in 452 still has higher average service. This retrospective analysis needs a prospective check.
