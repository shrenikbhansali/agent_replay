# Which revisions survive partial disclosure?

December 17 at 14:02 UTC. [Universal case](421_after_learning.md) · [Biased test](426_tilt.md) · [Finite comparison with explicit matrix equations](../src/disclose427.py). Working theorem.

Suppose the agent wants the identity of *some* rejected plans to improve its next weight update or controller. The universal theorem says it cannot have a free choice of all later revisions while preserving unbiasedness. There is a more precise question. Given everything the agent did see, **which specific policy differences can still be credited**? In a restricted family the agent might be able to measure its gain across two tasks perfectly in expectation even though neither individual contrast has an unbiased estimate.

### Statement

Use the fixed-history assumptions and notation of 421. Fix the release and learner randomness and omit the known contributions on successes. Let $w(j)$ be the conditional joint probability in the reference world of the vector $j$ of rejected indices. For a fixed comparison write $c_t(a)$ for its action coefficients on task $t$, including any task weight, and $c_t(0)=0$ for the no-winner state. The coefficients sum to zero on each menu. Use $w_{-t}(j_{-t})$ for the marginal on all other tasks. Index 0 is never a submission.

**Theorem.** A given post-training contrast $\sum_t c_t(y_t)$ has an unbiased estimator conditional on this release for every possible world if and only if both of these conditions hold.

1. Each submitted coefficient has mean zero even conditional on every other private assignment in the reference world. That is, for every $t,j_{-t}$,
\[
 \sum_a w(a,j_{-t})c_t(a)=0.
\]
2. At every impossible joint submission $j$ with $w(j)=0$,
\[
 \sum_t c_t(j_t)w_{-t}(j_{-t})=0.
\]

The unique unbiased function of the assignments, on their support, is
\[
 Z(j)=-\sum_t c_t(j_t)
  \left[\frac{w_{-t}(j_{-t})}{w(j)}-1\right].
\]
Conditionally averaging out any other private randomness yields this function. Thus it has the smallest conditional variance simultaneously across worlds. All tests of the two conditions are **linear in the policy difference**. The result gives the entire estimable subspace for the realized archive.

### Proof

For any hidden assignment $y$ let $A_y(j)$ be the product of indicators that $j_t$ does not equal any specified winner $y_t$ on a failure. Put $W_y=\sum_j A_y(j)w(j)$. As in 421, the world restricts the reference law to these events. Define $g(j)=w(j)Z(j)$ on the support and zero elsewhere. Unbiasedness requires
\[
 \sum_j A_y(j)g(j)=W_y\sum_t c_t(y_t)
\]
for every world. The equation is automatically true when $W_y=0$, so it is valid on the full product.

Fix any coordinate $t$ and other hidden states. Sum the equations over its singleton worlds and subtract $m_t-1$ times its no-winner equation. The left side is zero, since a fixed submitted action avoids all but one of the singletons. On the right the terms from other coordinates cancel by the same argument. Using the zero-sum row, the remainder is
$-\sum_j A_{(0,y_{-t})}(j) w(j)c_t(j_t)$. It vanishes for every choice of $y_{-t}$. Those other-coordinate indicators span all functions, which gives condition 1.

Now temporarily allow a signed vector on **all** assignment cells. Set
\[
 g_*(j)=-\sum_t c_t(j_t)[w_{-t}(j_{-t})-w(j)].
\]
Fix $j_{-t}$. The $t$ summand of $g_*$ sums to zero over $j_t$ by condition 1 and the row sum. If $y_t=i\ne0$, summing over $j_t\ne i$ therefore gives $c_t(i)[w_{-t}(j_{-t})-w(i,j_{-t})]$. This is exactly the contribution required by the moment equation after summing with the remaining indicators. Hence $g_*$ solves the equations. It is unique by the invertible product of the singleton matrices in 421, without normalizing by the possibly vanishing $W_y$. It is representable as $wZ$ precisely if it vanishes wherever $w$ does. That is condition 2. Division on the support gives the result.

### Consequences for agent design

* **Binary disagreements.** Any task with a nonzero contrast must keep a fair coin independent of all other rejected tickets. The remaining tasks may disclose arbitrary information, including their rejected actions, subject to this independence. A revision can agree with the old agent on those disclosed tasks. It can still train on them.
* **A pair within a larger menu.** If an admitted comparison may differ only between two actions on one task, the two actions need equal conditional propensities, strictly positive on each nonempty slice. The rest of the menu can be used as desired. With a predetermined comparison graph the same condition along edges forces equality within each nontrivial connected component. One can favor an incumbent outside the comparison component.
* **Unrestricted revisions.** Apply the criterion to differences concentrated on individual tasks and pairs. Each full conditional must be uniform. This recovers the entire product law.
* **Dependence can survive.** On two three-action tasks use a law proportional to the matrix with rows $(1,1,3),(1,1,3),(2,2,9)$. The events of choosing the third options are dependent. Both comparisons between the first two actions remain estimable. Their scores use conditional, not marginal, propensities.
* **A joint improvement can be estimable when neither term is.** On two four-action tasks take probabilities proportional to
\[
 \begin{pmatrix}
 1&1&0&2\\1&1&2&0\\0&2&1&1\\2&0&1&1
 \end{pmatrix}.
\]
Compare randomizing equally between the first two actions and between the last two on both requests. The same vector $(1,1,-1,-1)/2$ passes condition 1 on every row and column. At each zero the two required contributions cancel since the marginals are uniform and the signs opposite. Isolating either task violates condition 2. This cancellation relies on correlated assignment and evaluating a single aggregate contrast.

This characterization addresses exact unbiasedness conditional on a release. It does not say that the proposed score is low-variance or that the remaining directions are the useful ones for new tasks. The binary test in 426 can remain useful outside this subspace.


[Job 7810199](../logs/ed-test426-7810199.log) compares the full conditional moment equations with this characterization for 3,457 finite laws of up to 27 joint assignments. The estimable subspaces and scores agreed in every case. Of these laws, 767 allow at least one nonzero contrast, and 565 lose dimensions if the support condition is enforced after conditional centering. The four-by-four example also passed independently. Its estimable subspace has dimension one, compared with two using centering alone.

