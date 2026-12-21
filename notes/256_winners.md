# 256 | Exact freedom to choose which successful demonstration reaches the learner

16 December 21:35 UTC. Conditional upper bound for the actual winner on multi-solver tasks. The 1,820 direct flow optima through n=14 agree with the three cut bounds (CPU 7793279). Below is a constructive proof. This also covers the earlier two-location result with a prescribed *uniform prefix* law. Distinguish that requirement from matching two freely designed agents to one another.

Fix disjoint groups of a useful passes, b other passes and c failures, n=a+b+c. Phrases like useful mean any fixed binary property of a successful response that is valuable to this learner. Use a,b>0. If either is zero the winner property is fixed. All latent prefix sets at depth k are exactly uniform (the uniform-order service match). Let X_k be the joint probability of first success on the (k+1)st call and a useful winner, k=0,...,c. Write

    D = (n−k) C(n,k)
    w_j = C(b,j) C(c,k−j),   0<=j<=s=min(k,b).

The exact maximum of D X_k is

    U_k(a,b,c) = min{ (a+b) w_0,   a C(b+c,k),   a (k+1) w_0 }.

The exact minimum is (a+b) w_0 − U_k(b,a,c). The maxima at every k are attainable *simultaneously* and the same holds for the minima. Under uniform random orders the value is a w_0. Thus we can bound what fraction of first-accepted samples with an arbitrary binary property one can move into training by reordering proposals, even with perfect forecasts. These are fixed-world envelopes. A procedure with no access to the hidden outcomes generally cannot attain all such bounds on a diverse workload.

### Why the upper bounds hold

Each event requires (1) the first hit of either group at this time, (2) the first hit of the good group at this time, and (3) a (k+1)-set containing precisely one useful success and no other successful action. The three probabilities are fixed by the set marginals. Counting yields the three bounds. The additional source capacity (n−k)w_0 is redundant.

### Why no other cut binds

Aggregate the uniform flow between depths k and k+1 by counts (x,j) of good and other passes. The remaining k−x−j calls are failures. Uniform order in units of 1/D sends mass
    C(a,x) C(b,j) C(c,k−x−j) times (a−x, b−j, c−k+x+j)
to one more good, other or failed item. Any nonnegative aggregate flow with the prescribed type margins lifts to the original graph by symmetry, distributing each entry equally across all edges of that type. Within each type this gives equal row and equal column sums.

Define delta=U_k−a w_0 = min{b w_0, a k w_0, a sum_{j=1}^s w_j}. At k=0 there is no change. Otherwise let t_j = max{0, delta−a sum_{i=1}^j w_i} for j=0,...,s. We have t_0=delta and t_s=0. For each j<s make a six-cycle adjustment of size t_j:

* in row (0,j), add to good and subtract from other
* in row (1,j), add to other and subtract from failure
* in row (0,j+1), add to failure and subtract from good

The six entries conserve each endpoint. Good flow in (0,j) is a w_j + t_j − t_{j−1} for j>=1, hence nonnegative. The other possible deficits require t_j <= (b−j) w_j and t_j <= a(k−j) w_j. To prove these inequalities, the sequences

    G_j=a sum_{i=1}^j w_i + a(k−j) w_j
    H_j=a sum_{i=1}^j w_i + (b−j) w_j

each have their minimum at one of the endpoints. For G the successive difference is a(k−j)(w_{j+1}−w_j), which changes sign at most once from positive to negative by log concavity. For H, the sign is that of

    (a+b−j−1)(k−j) / ((j+1)(c−k+j+1)) − 1,

a decreasing expression. Both endpoints of each sequence are at least delta. All nonnegative constraints therefore hold and the desired mass increases by delta. The levels have independent margins, so assemble the solutions using 233. Swapping the two success groups gives the minimum.

### Corollaries

Exactly two distinct locations of interest yield a=1, b=1 and c=n−2. The maximum chance that one precedes the other is 1−floor(n²/4)/(n(n−1)), approaching 3/4. This is smaller than (n−1)/n, which is attainable if the pair of agents is free to choose a different shared distribution of unordered prefixes. Their individual ranks alone do not determine their freedom to teach. For 245/250 the same bound applies to the fraction of times the first verified solution is a calculator call, ends early, or has any fixed binary useful property. The repeated calculations with weights and memory removed are necessary to determine whether those properties actually predict transfer.

Do not confuse an implementation of the envelope with a deployed policy. The solver must not see the hidden distribution of hits. Compute the bounds for the observed pilots with the offline evaluation code only. Include a comparison against selection among all successful samples, which requires paying for additional calls.
