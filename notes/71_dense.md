# A closed-form price of feedback for a fixed error rate

Parents 67–70. Theory development. The old asymptotic is silent at nonvanishing prevalences (and the pilot reserve of 63 can fail badly). I derived a candidate *exact* extension for the main comparison against k predecessors. The corresponding practical two-batch recommendation can be tested on every existing panel. A prior adaptive derivation was motivated by the observed range of errors. I have seen 64's frozen estimates and partial 69 Y scheduling only, no 69 X results. Any evaluation of this new design on those studies is retrospective. First check the proof numerically (including exhaustive decision tree pricing by independent recursion) and study the strength of simpler alternatives. These tests are distinct from the existing plans. Preserve failures. CPU jobs under 30 min. Review prior cost-sensitive double sampling, screening, and optimal audit literature before a public claim.

## Candidate fixed-rate theorem

A benchmark of n rows, k>=1 predecessors. Binary grades as in 68. At most e n errors per checkpoint, with 0<e<=1/2 fixed. No restriction on overlaps. Hard budget M/n -> gamma in (0,1]. Target k regression fractions, minimax maximum marginal MSE V over all arrays. One batch means every prediction index is precommitted. Two batches can choose the second set from the first results. Sequential allows arbitrary interleaving and seeds. I get
    lim n V = min_{0<z<=a, a+h z=gamma} max_{0<=u<=1} P_e(a,z,u),
    P_m(a,z,u)=m(1-m)u^2(1/a-1)+m u(1-u)(1/z-1),
with h=k for one batch and h=k e for every policy class between two batches and sequential. Thus the only change in the sharp *worst-case* constant is the effective cost of each predecessor. No cache and no compulsory observation. The adaptive procedure may subsample even the positive stratum. This point is different from the quota procedure, which trades more batches for not needing an a priori bound and good performance on many fixed populations. A worst-case procedure on an overly wide class may lose substantially on low-error models.

Write r=z/a. At the optimum 0<r<1, a=gamma/(1+h r), and
    u = min(1,1/(2(1-(1-e)r(1-a)/(1-z)))) = 1/(1+h(1-e)r^2).
The first expression maximizes the concave quadratic. The second is the zero derivative in z at fixed u, D_Z=h D_Y where D_Y=e(1-e)u^2/a^2 and D_Z=e u(1-u)/z^2. The left increases from 1/2 to 1, the right decreases from 1 to below 1. Monotonicity follows since r increases, 1-a increases and 1-z decreases. Convexity in z gives a saddle. At e down to zero and gamma=1 the batch solution recovers 68. With h=k e it gives P_e~k e^2 at gamma=1. These checks are iterated limits. The triangular results in 67–68 are required to justify arbitrary vanishing sequences.

Upper, write m for actual Y prevalence and v for conditional T fraction. The one-batch nested estimator of 68 with coefficient u has n times asymptotic variance
    P_m(a,z,v)+(1/z-1/a)m(1-m)(v-u)^2 .
It increases with m up to e. At m=e it is a concave quadratic in v with derivative zero at u (coefficient -m^2(1/z-1)). For two batches observe Y on floor(an) rows. Uniformly sample up to floor((M-floor(an))/k) of the observed Y errors, verify each sampled case on all k predecessors and expand the sample mean on that stratum by its observed fraction among the first batch. A zero error count gives zero. Exact unbiasedness follows by conditioning on the first sample. The variance times n tends along any sequence m,v to
   (1/a-1)m v(1-m v) + (m/(e z)-1/a)_+ m v(1-v).
The second term is from the expected second-stage sample variance, by convergence of the screened error count divided by n to a m and hypergeometric moments. It vanishes if m=0 in the limit. This expression increases in m up to e, at which it is P_e(a,z,v). Integer rounding is immaterial. May set nominal fractions adjusted for M/n. This does not assume gamma is bounded away from 1.

Lower, risk in counts divided by n. For a fixed strictly interior one-row law p, use iid rows and a shrinking full-law prior as in 67. For any zero-mean tests w_i on a complete row and centered targets g_i=T_i-E T_i we may lower bound the limit for each by
    2 E[g_i w_i] - E[g_i^2] - average_tree E[E[w_i | leaf]^2].
The action mixture is common across scores and satisfies average cost <= gamma. In detail use full-data score direction w_i-g_i adjusted to stay normalized under the shrinking prior. Conditional on the other rows and seed the policy induces a deterministic one-row tree. Given the transcript the conditional law of the row at fixed parameter is the same restriction to its leaf, whether or not the other rows are fixed. Pass to limits on this finite family; take p on boundary caps by approximation (mix in a strictly feasible full-support law). Clipping loss to a bounded range suffices here by exponential concentration at fixed e. Need no exchange of optima.

Write Y for the new error bit, X_i for old. In all witnesses P(Y=1)=e and P(X_i=0|Y=1)=u on the tested coordinate. Use
   w_i=(u/a)(Y-e)+(T_i-uY)/z.
The components are orthogonal with energies D_Y and D_Z. For the batch lower use a predecessor with mean call frequency <=(gamma-A)/k, with A the Y frequency. This choice is possible before fixing the law. Ignore all other bits by fixing them to zero. Set P(X_i=1)=min(1-u,e). If 1-u<=e, X_i and Y are independent, and X_i alone has energy e D_Z. Otherwise the X_i-only energy divided by D_Z is
   (( (1/r-1)(1-u)+e )/(sqrt(h)(1-e)))^2
 = (sqrt(u(1-u)/(1-e))+(e-(1-u))/(sqrt(h)(1-e)))^2 <= 1.
Use h=k, FOC, nonnegative first numerator and 1-e>=1/2. A pair has energy D_Y+D_Z. Thus energy <= A D_Y + (gamma-A) D_Z/k = gamma D_Y.

For the adaptive lower, choose X_i conditionally iid given Y with P(X_i=1)=min(1-u,e), so each margin satisfies the cap and the fixed prior works simultaneously. Define for one deterministic local decision tree
    I=sum_i E[E[w_i | leaf]^2].
**Claim I <= k D_Y times expected calls for every tree.** Give the leaf the additionally revealed Y, even if not purchased. The new energy equals
    k D_Y + (D_Z/e) E[number of X probes times 1{Y=1}].
Indeed given Y=0 all w are constant and given Y=1 each purchased old bit resolves an independent centered residual of variance D_Z/e, even for adapted subset choices. D_Z/e=k D_Y. Write Q for the number of X probes, H for whether Y was purchased, L for the loss of energy by hiding Y divided by k D_Y. It suffices to prove
    E[Q(1-Y)+H]+L >= 1.
If no tests are made I=0. If Y first the bound is immediate. If some X is first, condition on this response. The conditional chance p of Y=1 is always at most 1/2. It is e in the independent case. Otherwise it is 1-u on an old error or e u/(1-e)<e on success. If the next test is Y, H=1. If a second old bit is queried instead, Q>=2 so the conditional expectation of Q(1-Y) is >=1. If we stop after a single X, the conditional contribution to L is
    p(1-p) [k-1+(1+((1-X)-u)/(u r))^2] / [k e(1-e)] .
For k>=2 this is at least p, since (1-p)(k-1)/k>=1/4>=e(1-e). Hence Q(1-Y) and this contribution suffice on each branch.
For k=1, h=e and u=1/(1+e(1-e)r^2)>1-e. Thus X and Y are independent. On an old success the last conditional bound still applies. If we stop on old errors only and buy Y on successes, expected cost 1+u>=1+e covers even the full energy D_Y+D_Z. If stopping on both outcomes, use the X-only energy e D_Z<=D_Y. This finishes the claim for k=1. Average over trees and divide by k, using the mean lower bound for marginal losses.

In each case with h corresponding, E[g_i w_i]=a D_Y+z D_Z=gamma D_Y, and E[g_i^2]=e u(1-e u). Subtraction gives P_e exactly. The proof only uses observations on individual bits and expected cost on the lower side. All upper sides have hard caps. This gives a natural paper focus if no collision is found, in addition to the general rare-pattern extension.

## Numerical and retrospective plans

Check the priced tree inequality independently over every deterministic tree via optimal stopping and dynamic programming at k<=6, varying e from .001 to .5 and gamma from .1 to 1. Compare with tree-free cone allocations for small k and direct finite risks. Evaluate the two-batch design at e=.05,.10,.25,.50 (public menu), at the true m as an oracle generalization, and also with plug-in from disjoint 64 DPO for the 69 study at 7B. This last proxy uses the wrong stage, so label it clearly. Use no 13B proxy purporting to be the same size. Include allocation safety, arbitrary cooccurrence, and strongest alternatives. Look for simpler exact fixed-population or no-prior guarantees. Large errors expose the distinction between known prevalence and a uniform cap. These tests have no standing as confirmation on prior studies.
2026-12-15T08:24:33+00:00
