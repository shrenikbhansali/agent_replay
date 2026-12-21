# 294 | Different influence bounds for each action

17 Dec, 01:48 UTC. Heterogeneous case of 290. The two threshold extremes used below for acting are established by [Dürr et al.](https://arxiv.org/abs/2404.17214). We need the same quantity *at positive margin* to reproduce a teaching signal conditional on the chosen basis being approved.

For each action e let ℓ_e=u_e−b_e and h_e=u_e+b_e. At any v, let g_e(v) be the smallest incident exchange gap in the v-optimum D, positive for e in D, negated otherwise, infinite in magnitude for an empty neighborhood. For all e simultaneously compute

    d_e = max(−g_e(ℓ), g_e(h)) − 2b_e.

Query exactly the actions with d_e < r. This is the minimum batch to recover the winner, and for r>0 also all positive exchange violations and their derivatives. Only two greedy solutions and two passes over their incident exchanges are needed. A numerical implementation can enlarge the batch to guard against roundoff.

Proof. The best score of a basis containing e minus the best excluding e equals v_e−τ_e(v_{−e}), as in 291. Its value equals g_e(v), including when a different optimal basis reverses membership and the signed gap is zero. For e in D, take the best opposite basis. By symmetric exchange with D obtain a replacement j admissible in both directions. The basis replacing j by e in the opposite basis cannot beat D. Consequently its original deficit is at least the minimum D exchange gap and that gap itself is attainable. Argue identically for e outside D. By the greedy characterization, e enters every optimum exactly when e lies outside the span of strictly higher elements and all equal ones other than e. Raising scores of competitors can only enlarge that span at each fixed test level. Thus τ_e is nondecreasing in every other score, equivalently the maximal threshold level above which the competitors still span e. Constant membership gives infinite threshold and an empty neighborhood.

If the interval of v_e−τ_e straddles zero, then e is necessary to act. Its extremes are g_e(ℓ)+2b_e and g_e(h)−2b_e. At equality on a boundary the box is open. When membership cannot change, d_e is the infimum absolute deficit for switching membership. For d_e<r a strictly positive violation involving e is possible at an interior strict optimum. Changing the score of just e perturbs the loss and the incident gradient. Otherwise all the violations involving e are zero. The missing values in the latter event change all possible winners equally and can be replaced by centers. A nonadaptive query set is therefore obtained as stated.

Independent comparisons with exhaustive enumeration on 2,004 small matroids and margin choices agreed exactly (7797890). The simpler one-center test of 290 with threshold b_i+b_j+r remained sufficient, but strictly overqueried in 84 instances (8,476 rather than 8,381 endpoints in all). This distinction disappears at common width.

