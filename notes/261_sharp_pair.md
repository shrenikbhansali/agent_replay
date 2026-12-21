# 261 | Exact limit on co-observing a pair with every marginal fixed

16 December, 22:00 UTC. For a known singleton hit a and a future task requiring two particular other items b,c, compute the largest probability difference of having both in memory. Choose two static programs with identical latent prefix laws and identical marginal inspection probabilities at *each* stopping time for *every* singleton hit. This fixes every additive observation cost conditional on the time. Zero for n<5. In what follows m=n−4, n>=5. Two exact answers.

1. If each item's rank must be uniform, the answer is m/(2n).
2. Allowing the two programs to share nonuniform ranks, put H_t=m+2−2t−2^(1−t), with t from 0 through floor((m−1)/2). The answer is

    max_t  H_t / [ 2 H_t + 2 (1+2^(−t)) ].

The simple parity construction in 259 attains the t=0 value. It is optimal up through eight items, and strictly suboptimal already at nine. At n=9 the optimum is 4/11, confirmed independently by the unaggregated flow LP in 7793689. The sharp construction tapers the flow across the first and last layers. These are oracle bounds for a given task, not a guarantee that the unknown hit can be forecast.

### Aggregation

At depth k consider states (x,y) indicating whether a has been seen and the number seen from {b,c}. Name them A=00, B=01, C=02, D=10, E=11, F=12. The other k−x−y are ordinary calls. Each step adds a, a member of the pair, or an ordinary call. The last holds the state. Aggregate all edge laws by state transition. Conversely any proposed nonnegative transition flow lifts by dividing its entries equally across edges of each type (equivalent to choosing one uniformly inside the chosen type, for a set with uniform refinement). The universal prefix equality requires common incoming and outgoing marginals at each layer.

For the two programs P,Q, write d_k for the difference in the mass of C to F, success after seeing the pair. Conditional marginal matching for a makes the changes in the masses of adding a from A,B,C equal to d,−2d,d for d=d_k. These specify all transition differences. In units of d, positive entries are

    A>D, B>B, B>C, C>F, D>E, E>E,    with unit mass each.

Negative entries are

    A>B, B>E (twice), C>C, D>D, E>F.

Here X>Y denotes a transition. Subtract in this order to check row and column balance. Uniqueness follows since removing the a-edges leaves two chains with holds, whose lower bidiagonal flows are fixed by their margins. Under the symmetric lift these changes automatically preserve the inspection marginal of *each* tool for *every* singleton hit at this depth. For a use (1,−2,1) again. For b or c the changes for the pair transitions from A,B,D,E are (−1,1,1,−1). For an ordinary hit, the changes in the hold transitions from B,C,D,E are (1,−1,−1,1). Total, x, y and k−x−y moments cancel in each case. Conditional on the hit, other tools in any category have equal probability. Thus all first-order tests pass. The equality to zero outside k=2,...,n−3 also follows from #259. If a layer contributes a negative value, replace the two edge laws in the layer by their average. The margins are unchanged. Hence assume d_k>=0, extending by zero to all layers. Let the m active positions k=2,...,n−3 be numbered i=1,...,m. Write d_i for their values hereafter and S=sum d_i.

### Uniform individual ranks

Each active layer must spend at least 2d_i on choosing a in either arm, hence d_i<=1/(2n). This is attainable simultaneously. Use units of 1/(2n). At depth two put masses

    A=2m, B=C=D=E=2, F=0.

Realize these by sampling two items of that type uniformly without replacement, in random order. The expected counts are 4 units for a and 8 for the pair, so every item has uniform rank for each of the two positions. On every active layer add the unit positive moves above in P and the unit negative moves above in Q. On top of these, in both programs send one unit A>B and one E>F, holding all residual mass in the same state. B through E remain at two units and A loses two to F in aggregate. A is exhausted exactly at the last active step. All holding moves have enough ordinary calls left, including at the last active step when A cannot hold. Each active position selects a with two units and the pair with four units, uniform as required. At the end complete both programs uniformly within their last two items. This is the reversal of the entrance distribution up to complements and thus also uniform. Every marginal agrees by the aggregation argument. The value difference is m/(2n).

### Arbitrary common prefix law

Let Dstar=max d_i and put

    L=max_i (d_i − sum_{j<i} d_j),   R=max_i (d_i − sum_{j>i} d_j).

The least possible total path mass realizing these differences is exactly

    2S + 2 Dstar + L + R.

To see the lower bound, work under Q. At active position h maximizing d_h there must already be mass at least Dstar in state D, as Q needs that much D>D. For any i<=h count additionally the mass in E at position i (at least d_i) plus the mass that moved E>F before i (at least sum_{j<i} d_j). These three collections of paths are disjoint. Each must have chosen a strictly before position h. For the last two collections a was chosen strictly before i. Let q_j be the mass selecting a on layer j, extending notation to inactive layers. To avoid counting the compulsory mass 2d_j twice, also count all Q selections B>E of a on layers i,...,h−1, at least 2 sum_{j=i}^{h−1} d_j. None can reach D at h, E at i or F earlier. Thus

    sum_{j<h}(q_j−2d_j) >= Dstar + d_i − sum_{j<i}d_j.

Maximize over i<=h. A maximizer of L lies there because the terms after h are nonpositive. Now reverse the latent orders. At every rank prior sets become complements excluding the hit, preserving first-order constraints, and the reversed pair differences select a with neither pair member (also d_i in original time). The reversed program gives a disjoint lower bound Dstar+R on slack strictly after h. At h the slack is nonnegative. Adding proves necessity. For the zero vector the formula is immediate.

For sufficiency, start at depth two with

    A=S, B=S+R, C=D=Dstar, E=L, F=0.

Use the same initial distribution and uniform conditional orders in both programs. At active index i send d_i along the prescribed moves of each program, holding all residual mass. Just before that step A is the remaining sum including i, B is that sum plus R, C and D equal Dstar, E is the spent sum plus L, F is the spent sum. The definitions of R and L guarantee B>=2d_i and E>=d_i. A has no hold at the last step. Complete uniformly on the remaining items. This proves the formula.

Finally symmetrize d with its reversal. S is preserved, and the formula for total mass, being convex and invariant under reversal, cannot increase. Normalize max d_i=1, let L=R=l. The largest feasible sum is obtained at

    d_i = min(1, 2^(i−1) l, 2^(m−i) l).

Indeed the defining prefix bound implies the second upper bound by induction and its reversal implies the third. The proposed sequence attains both bounds up to its plateau. Its L and R equal l. Feasibility requires 2^(−floor((m−1)/2))<=l<=1. On each interval between consecutive powers of two the objective ratio is fractional linear, so it is enough to try l=2^(-t). Summing the sequence yields H_t and the claimed maximum. For a fixed n the required computations take O(n) time. Independent checks should test both reconstructed path pairs, the rank assertions and equality to direct LP for small n.
