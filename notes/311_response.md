# 311 | When does improving every model margin improve the agent?

03:33 UTC, Dec 17. Motivation from the 299 reversals and 305 controls. If a model gets better after practicing an action, its harness can reduce the vote it used to assign. On a related task that might be a vote the agent still needs. We want to distinguish directly improving the model from the redistribution of work that the next external rewrite induces. This question concerns skill acquisition and transfer across requests.

### Setting

An archive contains n comparisons. Let m be the vector of language model margins including scale. The program and the store can contribute signed votes on those comparisons. In coordinates with quadratic cost (||w||²+||v||²)/2 write A and F for the contrasts and P=AAᵀ and M=FFᵀ for their positive semidefinite Gram matrices. An episodic RKHS is allowed. Scores with and without the store are

    l = m + A w + F v,         p = m + A w.

Refit w and v to both views by adding a convex differentiable separable loss of each margin. Examples include ½ c_i [r-l_i]₊² and ½ α c_i [r-p_i]₊² with a global α. This first result assumes quadratic costs without additional coupling. A later identity includes the price and sparse regularizer.

Call a pair of kernels order preserving if, for every subarchive, every vector of positive comparison weights, all α>0, and all m'≥m, exact refitting implies l'≥l **and** p'≥p. Inequalities are coordinatewise. We ask for a distribution-free guarantee over arbitrary margin vectors. When scores are bounded we assume the target margin is in the interior of the attainable interval, for instance r<2β with disjoint endpoints. Necessity need not extend to constrained neural outputs, fixed regularization strength or a single actual transcript.

### The two-comparison test

The kernels are order preserving if and only if for every ordered pair i≠j,

    M_ij ≤ 0,    P_ij ≤ 0,    M_ii P_ij ≤ P_ii M_ij.                    (1)

Sufficiency covers any separable convex C¹ losses, even with independently chosen weights and arbitrary finite changes of active sets. For necessity, squared hinges with shared r and tied exposures suffice. Any failure has a witness on **two comparisons**, with disjoint action occurrences, strictly positive improvement of both model margins and strictly positive weight on both exposures. Positive semidefinite, singular and zero Gram matrices are included. If M_ii>0, the second requirement is implied by the first and third.

**Proof of sufficiency.** Put x=Δl, y=Δp and d=Δm. Let C,B≥0 be diagonal secant slopes of the derivatives of the local and portable losses. If a margin is unchanged, any finite nonnegative slope works. Subtract the two first-order conditions to obtain

    y = d − P(Cx+By),            y = (I+MC)x.                           (2)

For now C is positive. Since M is positive semidefinite with nonpositive off-diagonal, S=(C⁻¹+M)⁻¹ is entrywise nonnegative. Also (I+MC)⁻¹=C⁻¹S. Write T for the diagonal with T_ii=P_ii/M_ii if M_ii>0, and 0 otherwise. Then P S has nonpositive off-diagonal, because for each nonzero M row

    PS = T − [T(C⁻¹+M) − P]S

and the corresponding bracket row is entrywise nonnegative by (1). For a zero M row, S has only a diagonal entry in its row and column, but the expression PS can involve other columns as well. In this case directly (PS)_ij = Σ_{k≠i}P_ik S_kj≤0 for j≠i. Thus I+P(S+B) has nonpositive off-diagonal and eigenvalues at least one by similarity to a symmetric positive definite matrix. Its inverse is nonnegative by the nonsingular M-matrix criterion. Equation (2) gives y=(I+P(S+B))⁻¹d≥0 and x=(I+MC)⁻¹y≥0. Continuity gives the result for zero slopes. These inverse-positivity facts are classical, see [Plemmons](https://doi.org/10.1016/0024-3795(77)90073-8).

**Proof of necessity.** Work on i,j and an all-active quadratic region, so C=diag(c_i,c_j), B=αC. The local margin response to d is H⁻¹d with

    H = I+(P+M)C + α PC(I+MC).

Its determinant is positive, by the same factorization into I+MC and I+P(S+B), which does not need signs. A positive H_ij implies a negative (i,j) entry of H⁻¹. If M_ij>0, fix c_j and α, then

    H_ij / c_j = M_ij + (1+α)P_ij + α P_ii c_i M_ij + α P_ij c_j M_jj

is positive for large c_i. If P_ii=0 then P_ij=0 and it is positive already. Suppose instead M_ij≤0. At α=0 the (i,j) portable response is

    [(I+MC)(I+(P+M)C)⁻¹]_ij
      = c_j [−P_ij + c_i (M_ij P_ii − M_ii P_ij)] / det(I+(P+M)C).

A positive P_ij makes it negative at small c_i and violation of the third inequality makes it negative at large c_i. Use continuity to take α>0, and add a sufficiently small positive i component to d=e_j.

These derivatives are attained by actual changes of a common-target hinge learner. Choose positive old local deficits b and portable deficits a=(I+MC)b>0. For positive M_ij use b=1, and for nonpositive M_ij use b=(I+MC)⁻¹1>0. Set the old bare deficit r1−m=H b. This gives the claimed strictly active fit, by the first-order equations. Scale b down to satisfy any bounds containing r in their interior. A sufficiently small finite improvement in the above direction keeps every hinge active and strictly lowers one deployed margin. This also proves necessity for the larger class.

**Why coupling matters.** Let P be the two-dimensional identity and M have diagonal ones and off-diagonal −1/2. Each kernel separately and their sum have the usual nonpositive off-diagonal test. Take C=I, α=.1. The tied two-exposure learner can still decrease a portable margin. Trying to repair this example by checking only the two kernels separately misses the third inequality of (1). Conversely, a zero M and a P with a positive off-diagonal suffices for an ordinary one-view substitution effect.

### A new request

Let a new target have program and memory cross-similarities p_* and m_* to the archive rows. When (1) holds internally, both target margins are nondecreasing for every improvement d_*≥0 and d≥0 iff p_*≤0 and p_*+m_*≤0. Indeed the change with both stores is d_*−(p_*+m_*)Cx−p_*By and the one without memory is d_*−p_*(Cx+By). Necessity follows by isolating one source and taking α positive and sufficiently small if the first condition holds and only the sum is positive.

This conflicts directly with positive transfer. For any **fixed** solution of the squared-hinge learner, the target boost over a bare model is the same expression with positive residual multipliers instead of −Cx,−By. A strictly positive boost implies a violation. Therefore a library capable of positive transfer cannot guarantee that improving every model margin improves every complete-agent margin after refitting. This statement concerns margin rankings. For near ties one can choose the target margin to make a decision actually flip. More generally, even without (1), if the learned boost is positive at some feasible bare scores and the bare margins can all reach r, increasing them to r collapses the external solution to zero. In evaluating an external rewrite, the direct model improvement has to be compared with this lost assistance. A simultaneous improvement in the underlying model is insufficient.

### Finite changes and measured counteraction

Stack the two sets of contrast rows in X=[(A,F);(A,0)], their secant slopes in W=diag(C,B) and the two copies of d in e. Let u=(Δw,Δv) and let G be the quadratic regularizer Hessian. Subtracting first-order conditions gives u=−(G+XᵀWX)⁻¹XᵀWe. This formula still holds after adding a twice continuously differentiable convex cost on the external state if its integrated Hessian is added to G. With separable absolute values, remove only coordinates identically zero at both ends and add the nonnegative subgradient secant on coordinates with nonzero change. Remaining coordinates with equal nonzero values have unchanged absolute-value derivative. There is no need for a common active set. For an arbitrary convex penalty monotonicity gives an inequality instead.

    ||e||_W² ≥ ||e+Xu||_W² + ||Xu||_W² + 2||u||_G²,
    ||u||_G ≤ ½||e||_W.

The first is equality for the adjusted G above, by multiplying the stationarity difference by u. The second follows from ||u||_G² ≤ −(Xu)ᵀW(e+Xu) ≤ ||e||_W²/4, with equality for a one-dimensional unit voted rule and unit-weight quadratic loss. A new contrast h can lose at most ||h||_{G⁻¹}||e||_W/2 of external assistance. These are standard regularized inverse problem identities, used here to account for the response of the other two components. Neither is a claim of novelty for implicit differentiation or stability of ridge regression.

For infinitesimal credit on a held-out group of earlier approvals use the same relation and the transpose linear solve. The intended new method should be tested against uniformly sampled practice, replay until the first exposure is settled, transfer-only loss holding external components frozen, and the full system after a rewrite. Estimate response on the archived training stream, never on reserved queries or answers. Score shifts induced by new calibrations count as model shifts in (2). A price or sparse penalty can alter this test. Label such cases explicitly.
