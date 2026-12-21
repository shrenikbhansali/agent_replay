# A sharper finite lower bound against arbitrarily many feedback batches

Parent 85 and 87–91. New proof after the finite certificates, before numerical comparison with all trees. Preserve old lower witness 88. Goal is to compare the n=50,000 design with any sequential procedure to within 1.1% in worst-case RMSE, and provide the short asymptotic sequential lower. No empirical positions in these arguments. Pricing information on a decision tree is related to the fixed-cap argument in 71–73. Here no growing prior concentration, differential inequality or asymptotic step is needed. Check by independent exact dynamic recursion. Also check 73's asymmetric pricing below. No GPU work. Short jobs as in 91.

## Construct the least favorable independent-row law

Let the errors Y be iid Bernoulli(p) and X_i=0 at Y=0, conditionally independent Bernoulli(q) on Y=1. Give coordinate i weight λ_i=w_i/W. Assume 0<p<1 and Wp<=1-pq, e.g. Wp<=1/2. Choose
  q=W p(1-p)/(1+W p(1-p)),    β=p(1-p)(1-q)^2.
Then q(1-q)=W β. Consider the weighted sum of conditional variances of each single-row regression indicator T_i, averaged over the leaves of any predetermined one-row tree of expected cost d. It is at least
  β(1+Wp−d).

Proof. With no observations the variance is p(1−q)(1−p+p q)=β+p q(1−q)=β(1+Wp). With Y first, the reduction is β and when Y=1 each next old bit removes exactly λ_i q(1−q)=β w_i, regardless of branching; on Y=0 the bit is useless. With some X_j first, if the tree continues after X_j=0, its expected cost is at least 1+P(X_j=0)=2−p q >=1+Wp. Otherwise consider the leaf X_j=0. The joint probability of that leaf and T_i=1 is at least p(1−q)^2, and with T_i=0 it is at least 1−p. Thus this single leaf contributes at least β/(1−pq) >=β, enough since d>=1 and Wp<=1. The argument allows all decision trees. Redundant probes can be removed or counted. Varying prices need only be at least one.

Given the transcript including seed, the posterior rows remain independent because each transcript event has product form for the original independent rows. To apply the expected per-row bound, condition the actions on all other full rows and on the random seed. This induces a deterministic tree on the remaining row. At any realized transcript its posterior given that extra information is unchanged, since the transcript restricts this row only by its revealed bits. Summing and integrating, the average posterior mean squared count error is at least β W np. The average of squared errors for any estimator is at least this Bayes value. Under this law R=max(1,m), with E R²=(np)²+np(1−p)+(1−p)^n. At M=np,
   D_seq / W >= (1−p)(1−q)^2 M² / [M²+M(1−p)+1].
Valid even for nonlinear biased estimators and all adaptive query costs at budget n. It suffices to choose any M→∞ with Wp→0 to obtain the asymptotic result. A near-optimal first-order choice is M≈sqrt(n/(1+2W)). At n=50,000 W=2 p=1/500 q=499/125499 the exact rational witness is 97460937500000/99429743693313 > .98019. A four-round upper <=1.00005 is therefore within a factor 1.021 in worst-case MSE of unrestricted sequential and 1.011 in worst-case RMSE. This comparison concerns the minimax risks, not paired empirical loss. No extension to stochastic grade noise.

## Test
Use rational arithmetic on every partial-input state and permit monetary stopping, include unequal prices, nonempty X-first and arbitrary X order. Verify tightness via Y first. Compare the witness to all small minimax problems. For the distinct fixed-cap tree in 71 and 73, use weighted energies and prices and a separate floating-point DP with asymmetric unit vectors, test every branch including old-first and complete profiles. Those calculations are for a supplement and should not be confused with this exact lower bound.
2026-12-15T11:00:44+00:00
