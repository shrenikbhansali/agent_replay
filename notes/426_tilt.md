# An incumbent can be favored without losing a valid test

December 17 at 14:00 UTC. [Conditional theorem](421_after_learning.md) · [Fair assignments](422_test.md) · [Executable calculation](../src/tilt426.py)

The universal unbiasedness requirement and the ability to **test a proposed improvement** impose different design costs. The former forces uniform exploration in our model. For a useful test of a deterministic revision against an incumbent it can be enough to flip a biased coin. The choice can have a large impact on the quality of service.

## Sharp weak null under heterogeneous propensities

Condition on the public archive. The compared policies have been frozen. On the $d$ failed pairs where they disagree, let $q_i$ be the probability that the comparator's choice would have been submitted in the no-winner world. Assume independent assignments there and $0<q_i<1$. Each policy can be designed after learning. The comparator need not be the policy initially favored. If the roles change across tasks, $q_i$ must follow the comparator. Rejected identities remain private.

On task $i$, a point is +1 if the logger rejected the comparator and $-1$ otherwise. Given the archive, the point is deterministic on an improvement or regression. An unsolved disagreement has chance $q_i$ of giving +1. Let $S$ be their sum, with realized $s$, and $\delta$ the true net improvement count on failed tasks. Suppose $-d\le k\le d$ and $s>k$. The largest conditional tail probability over all worlds with $\delta\le k$ equals
\[
 \max_{n\in\{d-|k|,d-|k|-2,\dots\},\,n\ge0}
 \Pr\left[\sum_{i=1}^n B_{(i)}\ge (n+s-k)/2\right],
 \qquad B_{(i)}\ \text{independent Bernoulli}(q_{(i)}),
\]
with the $q$ sorted from largest to smallest. For $s\le k$ use 1. For a null below $-d$ use zero. Use a forward probability recursion over the prefixes for a quadratic time, linear memory implementation. Reverse the comparator and replace the probabilities by their complements to test the other direction.

**Proof.** Any world with a smaller net gain can be made more favorable to the upper tail by replacing a deterministic minus with an unsolved disagreement, or in the absence of any minuses replacing an unsolved disagreement with a deterministic plus. Thus it suffices to consider $\delta=k$. Given $n$ unsolved cases there must be $(d-n+k)/2$ deterministic pluses. The event in the displayed formula follows. For each fixed $n$ the chance is maximal on the $n$ largest probabilities by stochastic ordering. Each assignment is attainable under the full product world class. For $s\le k$ take all signs deterministic and net $s$ as in 422.

**Constant incumbent preference.** Suppose assignment favors a known incumbent with constant probability $q\ge1/2$, and this is the comparator. Then one binomial tail suffices, using $n=d-|k|$. To see why, start with $n$ unsolved cases and replace a deterministic opposite pair by two independent Bernoulli draws. Set $h=(n+s-k)/2$ and let $X\sim\mathrm{Bin}(n,q)$. The change is
\[
 q^2\Pr(X=h-1)-(1-q)^2\Pr(X=h).
\]
It is nonnegative since $h\ge(n+1)/2$ and $q\ge1/2$. For $k=0$ this gives a one-sided binomial test calibrated at the actual incumbent probability. Tests that ignore this tilt can be arbitrarily anti-conservative. Even when each probability is at least a half, using all $d$ signs as random can fail for **unequal** probabilities. At $(.99,.99,.5,.5)$, $s=2$, $k=0$, the worst case is two unsolved high-probability cases and one deterministic improvement and regression. Its probability .9801 exceeds the all-unsolved tail.

**Interpretation for deployment.** Make the strictly stronger independent-request and protected-input assumptions of 422. Let $D$ indicate policy disagreement on a fresh request and $F$ a failure. Let $a$ and $b$ denote the old and new success probabilities given $D=1$ after fitting. If $q$ is constant and $\Pr(D=1,F)>0$, then
\[
 \Pr(+1\mid D=1,F)=
 \frac{q(1-a)}{q(1-a)+(1-q)(1-b)}.
\]
This fraction exceeds $q$ exactly when $b>a$. The gain on the whole population is $\Pr(D=1)(b-a)$. Conditional on the number of disagreements, the upper tail above therefore tests both no net realized residual gain and no future advantage in their respective models. Unequal propensities can complicate the second interpretation. Neither conclusion licenses a conditional unbiased point estimate on the fixed failed set when $q\ne .5$. For instance with $q=.8$ and no correct alternative, the mean sign is .6 despite zero true improvement.

The resulting contribution, if it proves useful, is a design option inside an agent learning loop. [Previous results on binary outcomes](425_update_prior.md) are close to the finite tail algebra, and a sign test against a biased coin is classical.


### Verification and power

[Job 7810199](../logs/ed-test426-7810199.log) expands every deterministic/unsolved pattern up to eight disagreements in ten designs at each size. All 5,250 upper-tail optimizations agreed with exact rational arithmetic. This includes 1,594 constant-probability cases at or above one half and 540 fair-tail comparisons. An interior number of unsolved cases was a maximizer in 572 tests.

In a hypothetical independent stream of 1,500 requests the two procedures always disagree. Exactly one or neither can be right. The old plan has 30% success, the new one has the rate in the first column. Entries are the probability the one-sided 5% test accepts the revision. We average the exact binomial power over the random count of failures. These are calculations, not measurements on an LLM.

| New plan | q = .5 | .6 | .7 | .8 | .9 | .95 |
|---|---:|---:|---:|---:|---:|---:|
| 30% | .047 | .047 | .047 | .046 | .045 | .043 |
| 35% | .309 | .300 | .273 | .226 | .158 | .111 |
| 40% | .766 | .750 | .698 | .590 | .391 | .242 |

When the challenger really is better, favoring the incumbent can reduce both power and service. Beneficial bias for immediate service requires a pool where the incumbent is generally effective. The goal of deployment is to discover useful exceptions.

