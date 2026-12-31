# Which errors can changing the system mix fix?

## Main message

On a finite aligned portfolio, separate a judge's loss into two terms. How much human quality is impossible at its observed system shares? How much more could it get by assigning those same shares to better prompts? The second term has an exact propagation law from pair comparisons. If it vanishes at width two it vanishes at every width. The first term can jump from zero at width two to the entire grade range at full width, even for a judge with near-perfect cross-grade pair accuracy.

I would foreground Theorems 1 and 2, the three never-good systems example, and one numerical primal-dual diagnostic. The rest gives implementation, calibration, alternative diagnostics and limits. These are finite-panel oracle comparisons. Implementing the human-optimal counterfactual on future inputs would require predictive information.

### Experiment and notation

One of \(n\) items has mass \(\alpha_i>0\), summing to one. All \(T\ge2\) systems have an output and a finite human grade \(Y_{is}\) for each item. Larger is better. Let \(\Delta=\max_i(\max_s Y_{is}-\min_s Y_{is})\). A width-\(k\) slate \(A\) is uniform over the \(k\)-subsets of the same \(T\) systems on each item. The judge selects \(R_i(A)\), the first available system in a ranking fixed before the draw. Rankings can be randomized independently of the slate. A scalar score \(Z\) with uniform top ties corresponds to drawing one uniform strict priority to refine the row, reused at every width. This coupling preserves the marginal estimand at each width. Different test populations, different generator sets, judge retraining across widths or slate-dependent rescoring can invalidate the propagation claim.

Write \(p_{ik,s}=\Pr(R_i(A)=s)\), \(q_k=\sum_i\alpha_i p_{ik}\), \(V_k=\sum_i\alpha_i p_{ik}\cdot Y_i\), and \(\mu_s=\sum_i\alpha_iY_{is}\). The rank masses, in best-first order, and row maximum value are
\[
 w_{kr}=\frac{\binom{T-r}{k-1}}{\binom Tk},\qquad
 H_k(z)=\mathbb E_A\max_{s\in A}z_s=\sum_{r=1}^T w_{kr}z_{(r)}.
\]
We take a binomial to be zero if its lower index exceeds its nonnegative upper index. Rank \(r\) wins exactly when the other \(k-1\) draws are lower ranked. For \(k\ge2\), \(w_k\) strictly decreases through its \(d=T-k+1\) positive entries and is zero afterward. For a score tie, each member gets the mean of its block's masses. Width one always selects uniformly and admits no routing gain, so assume \(2\le k\le T\) unless stated otherwise.

Use \(O_k=\sum_i\alpha_i H_k(Y_i)\) for unrestricted human-oracle value. Let \(A_k(q;Y)\), abbreviated \(A_k(q)\), maximize expected human grade over **all randomized choices among available systems** at aggregate winner shares \(q\). It allows human information and holds the slate distribution fixed. Then
\[
 O_k-V_k=\underbrace{O_k-A_k(q_k)}_{M_k\ {\rm share\ cost}}
          +\underbrace{A_k(q_k)-V_k}_{L_k\ {\rm targeting\ regret}} .
\]
Both terms are nonnegative. For a threshold \(B_k\), such as the value of an ordering by historical system means evaluated on these items, \(A_k(q_k)<B_k\) rules out matching it by any reassignment at the current shares. The hindsight best identity-only ordering has value \(H_k(\mu)\). An unconditional randomized ordering that reproduces shares \(q_k\) has value \(q_k\cdot\mu\). Thus \(q_k\cdot\mu\le A_k(q_k)\) and
\[
 V_k-B_k=(V_k-q_k\cdot\mu)-(B_k-q_k\cdot\mu).
\]
Here \(V_k-q_k\cdot\mu=\sum_s{\rm Cov}_i(p_{ik,s},Y_{is})\) can have either sign. A positive covariance alone need not offset the mix penalty relative to a persistent identity. At partial width an identity-only rule still needs a fallback ordering when its favorite is unavailable.

## Theorem 1. Exact propagation for the targeting term

For every \(2\le k\le m\le T\),
\[
 \boxed{\quad 0\le L_m\le\frac{\binom m2}{\binom k2}L_k .\quad} \tag{1}
\]
The constant is sharp simultaneously at every width, including with uniform ties. The same upper bound holds for total oracle regret. There is no finite uniform multiplicative factor for \(M_m\) in terms of \(M_k\) even for \(k=2,m=T\).

**Proof.** For any real system prices \(\lambda\), let
\[
 D_k(\lambda)=\mathbb E_{i,A,R}
 \left[\max_{t\in A}(Y_{it}-\lambda_t)
             -(Y_{i,R_i(A)}-\lambda_{R_i(A)})\right].
\]
A finite assignment LP with a simplex on each item-slate pair and \(T\) equalities on total shares has dual \(q\cdot\lambda+\sum_i\alpha_iH_k(Y_i-\lambda)\). Indeed, at fixed prices the simplex maximum is the largest adjusted grade, and feasible choices earn exactly \(q\cdot\lambda\) back. Strong LP duality applies as the observed rule is feasible and the primal is bounded. Subtracting \(V_k\) gives \(L_k=\min_\lambda D_k(\lambda)\). Theorem 2 removes the exponential LP.

Draw a uniform \(m\)-set \(B\), then a uniform \(k\)-subset \(A\subseteq B\). Marginally \(A\) has the prescribed law. Fix the item, ranking realization and \(B\). If the adjusted gap on \(B\) is positive, retain both the judge winner and one maximizing adjusted system. This event has conditional probability \(\binom k2/\binom m2\). On it the full adjusted gap survives. On the complement the gap is nonnegative. This also gives the inequality when the original gap is zero. Therefore \(D_m(\lambda)\le[\binom m2/\binom k2]D_k(\lambda)\) for each price vector. Plug in a minimizer for \(k\) and minimize at \(m\). Setting \(\lambda=0\) proves the total-regret claim. \(\square\)

**Pair interpretation.** At \(k=2\) each realized pair oriented \(s\) over \(t\) contributes \([Y_{it}-Y_{is}-(\lambda_t-\lambda_s)]_+\) to \(D_2\), with denominator \(\binom T2\) per item. Thus the exact quantity propagated is the smallest *grade-gap weighted pair error after subtracting system prices*, with the judge orientation held fixed. It is computable by a convex piecewise linear fit on \(T\) numbers. A single candidate price gives an upper certificate at every width. Plain unadjusted pair error certifies total regret. In binary rows with \(g_i\) good systems, \(D_2(0)\) equals the item average of \(g_i(T-g_i)(1-\text{cross-grade accuracy}_i)/\binom T2\) with zero for homogeneous rows. Ties count fractionally. This weighting can differ from a benchmark's macro pair accuracy.

**Equality and irreversibility.** Take \(T\) equally likely rows rotating all system identities cyclically through a strict order. The sole grade-one output is at judge rank two. At every width both judge and human winner shares are uniform, and the only lost slates contain the top two. Consequently \(M_k=0\) and \(L_k=\binom k2/\binom T2\) for all \(k\). Tying the first two in score halves every regret and preserves equality. Conversely, rotating the grade string \(1,\ldots,1,0,1\) through the same identities gives positive \(L_2\) and zero \(L_k\) for all \(k\ge3\). Thus later widths cannot certify earlier ones.

**Three never-good systems.** Take any even \(T\ge6\). Uniformly permute a set \(S\) of three systems into judge ranks \(1,T/2+2,T\). Independently permute the remaining identities into the other ranks. Use the resulting orders as equally weighted rows, with the only grade-one output always at rank two. It suffices to rotate within each group. Each \(s\in S\) has average pair wins
\[
 \big[(T-1)+(T/2-2)+0\big]/3=(T-2)/2,
\]
exactly its wins under the human ordering with uniform ties, since it ties \(T-2\) bad opponents. Symmetry within the other group and conservation of wins give identical \(q_2\) for judge and oracle. Thus \(M_2=0\), \(L_2=1/\binom T2\) and cross-grade accuracy is \(1-1/(T-1)\). At full width all judge share lies in \(S\). Every assignment with those shares earns zero. Hence \(L_T=0\), \(M_T=1\). Total regret also saturates (1). This example makes a distinction between where the width-two loss is incurred and which factor prevents improvement at deployment.

## Theorem 2. One transportation problem per width

Set \(w=w_k\), \(w_{T+1}=0\) and \(c_r=w_r-w_{r+1}\). Define \(P(w)\) as the convex hull of permutations of \(w\). For any finite grades, an aggregate \(q\) is feasible exactly when \(q\in P(w)\). The sharp attainable value interval at these shares is
\[
 [-A_k(q;-Y),\,A_k(q;Y)],\qquad
 A_k(q;Y)=\min_{\lambda\in\mathbb R^T}
       \left[q\cdot\lambda+\sum_i\alpha_i H_k(Y_i-\lambda)\right]. \tag{2}
\]
The upper endpoint is the following capacitated transportation value, with \(O(nTd)\) arcs. Its constraints and objective are
\[
 \max_x \sum_{i,r,s}Y_{is}x_{irs},\qquad
 \sum_s x_{irs}=\alpha_i r c_r,\qquad
 0\le x_{irs}\le\alpha_i c_r,\qquad
 \sum_{i,r}x_{irs}=q_s,\quad 1\le r\le d. \tag{3}
\]
Here \(x\) counts probability mass. Each \(r\)-node represents a fractional top-\(r\) set.

**Proof.** The support function of feasible winner probabilities on one row in direction \(z\) is \(H_k(z)\), by choosing a maximum on each slate. A fixed ordering by \(z\) already achieves it. The support function of \(P(w)\) is identical by rearrangement. Both feasible sets are compact and convex, so they coincide. Thus ex post random choice from slates gives exactly the same row marginals as a randomized ranking chosen before the slate. Aggregate feasibility follows by convexity and by assigning \(p_i=q\) to each row. The order-statistic test for membership is \(q\ge0,\sum_s q_s=1\) and
\[
 \sum_{s=1}^h q_{(s)}
 \le\sum_{r=1}^h w_r
 =1-\binom{T-h}k/\binom Tk\quad(1\le h<T).
\]
Necessity is the probability that any of those \(h\) systems is available. Sufficiency follows by summation by parts against every decreasing rearrangement of a test vector and separation.

The hypersimplex \(\mathcal D_r=\{v\in[0,1]^T:\sum_s v_s=r\}\) has support function equal to the sum of the \(r\) largest coordinates. Telescoping gives \(P(w)=\sum_r c_r\mathcal D_r\) as a Minkowski sum, since their support functions agree in every direction. Multiply by \(\alpha_i\) and impose aggregate demands to obtain (3). No consistency of the separate fractional top sets is required because their sum is in the row polytope. Equation (2) follows from the same LP duality as in Theorem 1. Convex combinations of endpoint policies attain the interval. \(\square\)

**Verification.** One can release row probabilities \(p_i\) and prices rather than the full flow. Check majorization rowwise and \(\sum_i\alpha_i p_i=q\). The value \(\sum_i\alpha_i p_i\cdot Y_i\) is then a lower bound. For any prices the right side of (2) before minimization is an upper bound. The difference equals \(\sum_i\alpha_i[H_k(Y_i-\lambda)-p_i\cdot(Y_i-\lambda)]\), a sum of nonnegative quantities. All checks cost \(O(nT\log T)\) arithmetic operations at one width, plus exact rational bit costs if applicable. A feasible flow or row table is essential for an exact lower certificate. With approximate equality of shares see Theorem 3. The observed policy itself supplies a feasible lower bound, and a short positive cycle below can improve it cheaply.

The same proof works for any convex combination \(v=\sum_k a_kw_k\) in place of \(w\) and its corresponding utility \(H_v(z)=\sum_r v_rz_{(r)}\). Now the random width is sampled with probabilities \(a_k\), and the sole constraint is on shares **averaged over widths**. Separate simultaneous constraints are stronger.

### Recovering dual prices exactly

Given an optimal flow, form edges \(s\to t\) for distinct systems with \(x_{irs}>0\) and \(x_{irt}<\alpha_i c_r\) on some common node. Give each edge the maximum witness weight \(h_{st}=Y_{it}-Y_{is}\) over these nodes. The entire minimizing set of (2) is
\[
 \lambda_t-\lambda_s\ge h_{st}\quad\text{on every edge}. \tag{4}
\]
Indeed, the flow must separately maximize adjusted reward at every node for primal and dual values to agree. If any displayed inequality fails, a local exchange increases that node's adjusted reward. If none fails, all positive entries have adjusted reward at least that of every unsaturated receiver, sufficient by pairing donor and receiver mass in any alternative node allocation. This proves both directions. Translate prices by a common constant at will. Integer grades imply an integer optimum by longest paths from a new zero source. In general (4) is feasible exactly when no directed cycle has positive total weight, by summing around cycles and by taking maximum path weights when all cycles have nonpositive weight.

For an exact relative-interior price, add auxiliary directed edges of weight \(-C\) between all pairs with \(C>T\Delta\), keeping stronger parallel constraints. A simple cycle using such an edge is strictly negative. For each starting system \(t\), compute longest-path distances \(a^{(t)}_s\) to every \(s\), allowing the empty path. These are feasible potentials. For each original \(s\to t\) we have strict slack at \(a^{(t)}\) unless a return path \(t\leadsto s\) has weight \(-h_{st}\). A zero cycle cannot use the auxiliary edges, so equality then holds at **every** original minimizer. Averaging the \(T\) potential vectors gives strict slack at every nonforced inequality, as required. The all-pairs step costs \(O(T^3)\) by max-plus Floyd–Warshall after building the graph. This avoids accidental extra tie faces from an arbitrary LP boundary solution.

## Theorem 3. Sharp sensitivity to moving shares

For feasible mixes \(q,q'\), write \({\rm TV}(q,q')=\|q-q'\|_1/2\). Then
\[
 |A_k(q)-A_k(q')|\le d\Delta\,{\rm TV}(q,q'),\qquad d=T-k+1. \tag{5}
\]
The constant is optimal for every \(T,k\), even for binary grades.

**Proof.** Take an optimal price and sort systems in increasing price. If an adjacent gap exceeds \(\Delta\), close it down to \(\Delta\) by lowering the entire costly suffix \(S\) equally. Throughout the move every system outside \(S\) weakly beats every member of \(S\) in adjusted grade. Thus for a reduction of \(u\), expected adjusted maximum increases by \(u\Pr(A\subseteq S)\), while the linear term drops by \(u q(S)\). Feasibility gives \(q(S)\ge\Pr(A\subseteq S)\), so optimality is preserved. Close the first \(d-1\) gaps. Finally cap every price at the \(d\)-th price plus \(\Delta\). Every slate contains at least one of the \(d\) cheapest identities since \(T-d=k-1\). No capped system can strictly beat that available identity after the change, so again the objective cannot increase. There is an optimal price with span at most \(d\Delta\), integer for binary grades by (4) and these operations. Evaluating at \(q'\) with the optimizer for \(q\) and reversing the roles gives (5), since any price of span \(b\) pairs with a difference of probability vectors by at most \(b\,{\rm TV}\).

For equality, give each row \(i=1,\ldots,T-1\) equal mass and sole grade one at system \(i+1\). Take \(q=w_k\) in common order \(1,\ldots,T\), an extreme point, so every row must use \(p_i=q\). In each row \(i\le d\), swap \(i,i+1\) with probability \(\epsilon/[\alpha_i(w_i-w_{i+1})]\) for sufficiently small positive \(\epsilon\). This changes its aggregate contribution by \(\epsilon(e_{i+1}-e_i)\) and improves value by \(\epsilon\). The net shift telescopes to \(\epsilon(e_{d+1}-e_1)\), giving total improvement \(d\epsilon\), exactly the upper bound. \(\square\)

If a feasible proposed policy has shares \(q'\) and value \(v'\), then \(v'-d\Delta\,{\rm TV}(q,q')\) still lower bounds \(A_k(q)\) at any feasible \(q\). Conversely, a price \(\lambda\) supplies the local upper bound
\[
 A_k(q')\le U_k(q,\lambda)+(q'-q)\cdot\lambda
 \le U_k(q,\lambda)+{\rm span}(\lambda)\,{\rm TV}(q,q'),
\]
where \(U_k\) is the dual objective in (2). Hence a positive shortfall \(B_k-U_k\) divided by positive price span lower bounds the share movement required to catch \(B_k\). If price span is zero, \(U_k=O_k\). These are exact oracle statements for feasible shares. A rounded or noisy vector outside the polytope must be handled via a feasible uncertainty set. Prices are supergradients of a concave value function. They can be nonunique, and a large price contrast alone need not guarantee a large attainable improvement in that direction.

### Binary endpoints as nested availability deficits

Let \(G_i=\{s:Y_{is}=1\}\) and \(B_i\) its complement for binary grades. An integral price in \([0,d]\) has nested level sets \(S_\ell=\{s:\lambda_s\ge\ell\}\) with \(S_0=[T]\), \(S_{d+1}=\varnothing\). Conversely every such chain gives a price. Then
\[
 1-A_k(q)=\max_{S_0\supseteq \cdots\supseteq S_{d+1}}
 \left\{\sum_{\ell=0}^d\sum_i\alpha_i
 \frac{\binom{|S_\ell\cap B_i|+|S_{\ell+1}\cap G_i|}{k}}{\binom Tk}
 -\sum_{\ell=1}^d q(S_\ell)\right\}. \tag{6}
\]
For \(M=\max_{s\in A}(Y_{is}-\lambda_s)\in\{-d,\ldots,1\}\), \(1-M=\sum_{\ell=0}^d{\bf1}\{M<1-\ell\}\). The event is exactly inclusion of \(A\) in \((S_\ell\cap B_i)\cup(S_{\ell+1}\cap G_i)\). Substitution in (2) proves (6).

At \(k=T\) this reduces to the familiar Hall deficiency \(\max_S[\Pr_i(G_i\subseteq S)-q(S)]\). Indeed the extra level-one term requires \(S=[T]\) and \(G_i=\varnothing\). For \(S=[T]\) the expression with this term equals \(\Pr_i(G_i=\varnothing)\), already achieved by \(S=\varnothing\). For smaller widths one level can fail. At \(T=3,k=2\) take two equally weighted rows, sole good systems two and three respectively, \(q=(2/3,1/3,0)\). Vertex feasibility forces \(A_2=1/6\). Tight prices must have \(\lambda_2-\lambda_1\ge1\) from row one and \(\lambda_3-\lambda_2\ge1\) from row two. The best binary-price upper bound is \(1/3\) by checking eight assignments. The sensitivity example forces all \(d\) levels in general.

Equation (6) can itself be solved by one cut. For integer \(0\le z\le T\), successive binomial differences give
\[
 \binom zk=\sum_{r=k-1}^{T-1}\binom{r-1}{k-2}(z-r)_+.
\]
Replace \((z-r)_+\) by \(\max_{h\in\{0,1\}}h(z-r)\), using a separate auxiliary indicator for each positive-weight summand. Each \(z\) is a sum of level indicators \(u\) and constants. For coefficient \(a\ge0\), rewrite \(ahu=ah-ah(1-u)\). Use membership on the source side to mean one, so the latter penalty is a directed cut arc \(h\to u\) of capacity \(a\). Positive unary reward \(b u\) becomes a source arc of capacity \(b\) and an additive constant \(b\) in reward minus cut, while negative reward uses a sink arc. Enforce nesting by \(u_{\ell+1,s}\to u_{\ell,s}\) arcs of capacity larger than the sum of all finite capacities. This uses \(O(Td+nd^2)\) nodes and \(O(Td+nTd^2)\) arcs. The simpler flow (3) is usually smaller. The chain formula explains the obstruction to a naive one-set availability diagnostic.

## Theorem 4. A short improving cycle or an exact price certificate

Use a scalar score with uniform ties or a fixed strict order per item. At width \(k\) put an edge \(s\to t\), \(s\ne t\), when some item \(i\) can select \(s\) with \(t\) also available. Use the strongest such weight \(h_{st}=\max_i(Y_{it}-Y_{is})\) and keep a witnessing item. Here the witness condition for uniform ties is
\[
 Z_{is}\ge Z_{it},\qquad \#\{u:Z_{iu}>Z_{is}\}\le T-k.
\]
The first inequality allows winning against \(t\). The second permits a slate containing both and avoiding every strictly higher system. These conditions are necessary and sufficient under uniform tie resolution.

Then \(L_k=0\) iff every directed cycle has nonpositive total weight. If \(L_k>0\) there is a simple cycle on at most \(T\) identities proving an improvement at fixed shares. More precisely, define
\[
 \rho_k=\max\left(0,\max_C\frac{\sum_{s\to t\in C}h_{st}}{|C|}\right)
\]
with an empty maximum ignored. Then \(L_k\le \rho_k\). Each positive simple cycle gives the lower certificate
\[
 L_k\ge \epsilon_C\sum_{s\to t\in C} h_{st},\qquad
 \epsilon_C=\min_{s\to t\in C}\alpha_{i(st)}
          \Pr(R_{i(st)}(A)=s,\ t\in A).
 \tag{7}
\]
The strict cyclic top-two example in Theorem 1 has \(\rho_k=1\) and (7) exactly tight for all widths using the directed cycle of top-to-second identities. At full width the upper bound is tight too. The tied version halves \(\epsilon_C\) and still saturates (7).

**Proof.** Adjusted regret is a nonnegative random variable. It is zero in expectation precisely when on every positive-probability witness \(Y_{it}-\lambda_t\le Y_{is}-\lambda_s\). Thus \(L_k=0\) exactly when the difference constraints (4) for this new graph are feasible. The cycle criterion follows. Replacing every weight by \(h_{st}-b\) makes the constraints feasible exactly when \(b\ge\rho_k\) for \(b\ge0\). Thus \(\rho_k\) equals the minimum possible worst adjusted gap over all events and upper bounds the minimum average gap. For the lower bound reroute \(\epsilon_C\) of probability mass on each witness from its selected system to the available successor. Conditional randomization can split each event. Distinct tails of a simple cycle concern disjoint winner events, so the reroutes are compatible even for a repeated item. All share changes cancel. The resulting expected gain is the right side of (7). Theorem 2 also realizes the new marginals by randomized rankings. \(\square\)

For strict \(s\) above \(t\) at rank \(r\), the probability in (7) conditional on the item is \(\binom{T-r-1}{k-2}/\binom Tk\) if \(r\le d\), zero otherwise. Choose both systems and the remaining \(k-2\) from below \(s\) other than \(t\). For a tie block \([a,b]\) of \(s\), average over ranks \(r=a,\ldots,b\) with factor \(1/(b-a+1)\). Multiply each nonzero summand by \((b-r)/(b-a)\) if \(t\) is in the same block, the conditional chance \(t\) is lower. For a strictly lower \(t\) no multiplier is needed. This avoids subset enumeration.

Build the graph in \(O(nT^2)\) comparisons and check for positive cycles in \(O(T^3)\). The witness graph only loses edges or lowers weights as \(k\) rises, so \(\rho_k\) is nonincreasing. A sweep over the active ranks identifies the first width with perfect targeting. Given a candidate mean, the transformed graph gives an exact feasibility test. A tight cycle plus feasible potentials at that mean certify the optimum.

### An exact repair radius and a limitation

Hold the observed judge orientations fixed. Allow one additive grade perturbation \(e_{is}\) per item and system, shared by every slate. The smallest \(\|e\|_\infty\) for which some system prices make every observed choice **a weak maximizer** of \(Y+e-\lambda\) is \(\rho_k/2\). This permits real grade changes, with no clipping to \([0,1]\). Independent uniform ties may still choose a different winner.

Necessity follows because every pair gap can fall by at most \(2\|e\|_\infty\). For sufficiency take prices with worst gap at most \(\rho_k\), write \(z_s=Y_{is}-\lambda_s\) within an item, and let \(s\succeq_i t\) mean a witness on this item or \(s=t\). For a scalar ordering with uniform ties this relation is transitive. An active winner weakly dominates every system at its score or below. Define
\[
 z'_s=\max_{t:s\succeq_i t}z_t-\rho_k/2.
\]
Reflexivity and the gap bound put \(z'_s\) within \(\rho_k/2\) of \(z_s\). Transitivity gives \(z'_s\ge z'_t\) on every required relation. Set \(e_{is}=z'_s-z_s\). For arbitrary randomized rankings the witness graph and cycle bounds still work, but this transitivity step can fail.

One may reverse roles. Fix a desired strict ordering, for example strict human grades, and build the same graph of desired choices with weights \(Z_{it}-Z_{is}\). Offsets alone reproduce it **strictly whenever the winner matters** exactly when every cycle is strictly negative. Strict inequalities imply this by summation. Conversely finitely many simple cycles allow a common positive margin on all edges when every cycle is negative, including the case of no cycles. The largest enforceable margin when cycles exist is minus the maximum cycle mean, possibly negative. With strict human grades, strict victory on all relevant slates is necessary for zero uniform-tie human regret. With human ties a chosen refinement can impose extraneous constraints. Weak feasibility alone is insufficient when uniform ties can also choose a human-worse option.

## Theorem 5. A frozen ranking across widths is a stronger constraint

Suppose the same ranking distribution per item must satisfy reported shares \(q_k\) for a collection \(K\). Let \(X_{i,sr}\) be the probability that system \(s\) has rank \(r\) on item \(i\), \(X_i\) doubly stochastic, and \(\bar X=\sum_i\alpha_i X_i\). The full feasibility test is one doubly stochastic matrix \(P\) satisfying
\[
 P w_k=q_k\quad(k\in K). \tag{8}
\]
Indeed ranking distributions imply (8) with \(P=\bar X\). Conversely set every \(X_i=P\) and decompose each doubly stochastic matrix into a distribution over permutations by Birkhoff's theorem. This describes randomized rankings. A solution need not use one strict ranking per item.

All widths recover the aggregate rank matrix uniquely. Append \(q_1={\bf1}/T\) if missing. Set \(b_{j,s}=\binom{T}{j+1}q_{j+1,s}\). Then
\[
 b_{j,s}=\sum_{h=j}^{T-1}\binom hj P_{s,T-h},
 \quad
 P_{s,T-h}=\sum_{j=h}^{T-1}(-1)^{j-h}\binom jh b_{j,s}.
\]
Substitution gives \(\binom uh\sum_{v=0}^{u-h}(-1)^v\binom{u-h}v={\bf1}\{u=h\}\), proving the inverse. With noisy shares solve (8) with uncertainty intervals. Alternating large binomial terms can amplify rounding badly. The same linear transform on \(V_k\) recovers the pooled mean grade by rank. Neither transform identifies the itemwise interaction between identities and grades.

For arbitrary signed coefficients \(a_k\), set \(v=\sum_k a_kw_k\). The sharp support function of the **joint attainable utility curves** conditional on the given shares is the LP
\[
 \max_{X_i\ {\rm doubly\ stochastic}}\sum_i\alpha_iY_i^\top X_i v
 \quad\text{subject to}\quad \bar X w_k=q_k\ (k\in K). \tag{9}
\]
For all widths present, replace the constraints by \(\bar X=P\) from inversion. Its dual is
\[
 \min_{\Gamma}\left\{\langle\Gamma,P\rangle+
 \sum_i\alpha_i\max_{\Pi\ {\rm permutation}}
 \langle Y_i v^\top-\Gamma,\Pi\rangle\right\}.
\]
The row optimum is a maximum weight assignment. For a partial collection \(K\), use \(\Gamma=\sum_{k\in K}\lambda_k w_k^\top\) and replace the linear term by \(\sum_{k\in K}q_k\cdot\lambda_k\), by direct Lagrange duality on those constraints. Row primal feasibility and row assignment duals again give verifiable bounds without subset enumeration. To minimize the maximum shortfall to independent ceilings introduce one variable \(b\) and linear constraints \(V_k\ge A_k(q_k)-b\) in the joint LP.

**Separate ceilings can conflict, even for binary grades.** Take two equiprobable rows, \(T=4\), and report all shares generated by the equally weighted orders \(P_0=1234\) and \(P_1=2341\) (strings list system identities). Then \(\bar X=(P_0+P_1)/2\) in permutation matrix notation. Its bipartite support is a single cycle with only two perfect matchings. At any one vertex, choosing either incident edge forces all others around the cycle. Nonnegativity therefore forces
\(X_1=tP_0+(1-t)P_1,\ X_2=(1-t)P_0+tP_1\) for \(0\le t\le1\).
With \(Y_1=(0,0,1,1)\), \(Y_2=(0,1,0,0)\) this gives
\[
 V_4=t/2,\qquad V_2=(5-t)/12.
\]
Even the two *jointly constrained* coordinate maxima require opposite \(t\). Independent ceilings are both \(1/2\). At width four the only available aggregate shares are \((1/2,1/2,0,0)\) for this report and \(t=1\) attains \(1/2\). At width two, \(q_2=(1/4,5/12,1/4,1/12)\). Row probabilities \((1,2,2,1)/6\) and \((2,3,1,0)/6\) are feasible and give \(1/2\). For optimality, the second row has \(p_{2,2}\le1/2\) and \(p_{2,1}+p_{2,2}\le5/6\). The first row therefore has \(p_{1,1}+p_{1,2}\ge2(q_{2,1}+q_{2,2})-5/6=1/2\), which bounds its good mass by \(1/2\).

There are three distinct comparators. The independent ceilings allow a fresh policy at each width. The joint LP respects the entire reported curve via common rankings. An additive correction of one observed score table is a further restriction.

A qualification for Theorem 1 is important. In the preceding example at \(t=0\), the observed policy has zero regret against the **jointly** constrained width-two maximum and positive regret against the jointly constrained width-four maximum. Propagation (1) concerns independent fixed-width ceilings.

### Exact discrepancy at a missing width

The entire multi-identity question of how far two possible share curves can differ has a scalar answer. Given constraints \({\rm TV}(q_k,q'_k)\le\epsilon_k\) at widths \(k\in K\), the largest possible \({\rm TV}(q_m,q'_m)\) over two common-ranking laws is exactly
\[
 B_m(K,\epsilon)=\max_z\left\{
 w_m^\top z:\ |z_r|\le1,\ \sum_r z_r=0,\ |w_k^\top z|\le\epsilon_k
 \ (k\in K)\right\}.
\]
This is also the diameter LP for two scalar grade curves in \([0,1]\) at equal known average grade, maximized over that average. A fixed value far from \(1/2\) may give a smaller scalar diameter. The vector diameter is **not automatically twice a minimax center radius**.

**Proof.** Let \(G\) be the identities where \(q_m-q'_m>0\), and \(z_r=\sum_{s\in G}(P_{sr}-P'_{sr})\). The two rank matrices are doubly stochastic, so \(|z_r|\le1\) and \(\sum_r z_r=0\). At each width \(w_k^\top z=q_k(G)-q'_k(G)\), bounded in magnitude by total variation, with equality at \(m\).

Conversely split the identities into two groups as equal in size as possible and let \(u\) be uniform on the first group minus uniform on the second. Set \(D=uz^\top\). Its positive and negative parts have identical row sums and identical column sums because the signed row and column sums vanish. The column sums of either part are \(|z_r|\le1\). The row sums are at most one because \(\|z\|_1/2\le\lfloor T/2\rfloor\), by bounding the positive and negative sums by their respective numbers of entries. Fill in the remaining equal row and column deficits of both matrices with a common nonnegative matrix. One choice is the outer product of the deficit vectors divided by their common total when positive, and zero when all deficits vanish. This gives two doubly stochastic matrices with difference \(D\), so the share discrepancies at every width are \(|w_k^\top z|\). Finally, scalar rank-grade vectors \(({\bf1}\pm z)/2\) realize the same scalar difference at equal average. \(\square\)

If only one width \(m\ge2\) is missing and all others agree exactly, inversion gives \(z=bv\) with \(b=w_m^\top z\) and
\[
 v_{T-h}=(-1)^{m-1-h}\binom Tm\binom{m-1}h\quad(0\le h<m),
 \qquad v_{T-h}=0\quad(h\ge m).
\]
Thus the sharp discrepancy is
\[
 B_m=\left[\binom Tm\binom{m-1}{\lfloor(m-1)/2\rfloor}\right]^{-1}.
\]
For example \(T=3\) with only \(q_2\) known has full-width diameter \(1/2\). If \(q_2\) is uniform, permuting the rows of the matrix with rows \((0,1,0),(1/2,0,1/2),(1/2,0,1/2)\) gives three possible \(q_3\) vectors. Every center has radius at least \(1/3\), since at least one identity has predicted mass at least \(1/3\) and could have zero actual mass.

If one ranking is human-optimal and the other is the observed policy, (5) gives \(M_m\le d\Delta B_m(K,\epsilon)\). This can be far stronger than (1) when many widths have measured share agreement. At full width the factor \(\Delta\) is best possible. Use the constructed rank matrices as human and judge laws, realize them on a common panel by independent permutation draws, and give only the first human-ranked identity grade \(\Delta\), with all others zero. The prescribed human ranking is an optimal tie refinement. Loss at the judge's full-width shares is exactly \(\Delta\,{\rm TV}(q_T,q'_T)\), since keeping the overlapping mass on its human winners is optimal and the rest can be assigned freely. If the human winner law at each width must use ordinary uniform ties, use strictly decreasing lower grades arbitrarily close to zero instead, keeping the bottom at zero. Every wrong full-width choice then loses at least \(\Delta-o(1)\). This proves the same supremum. The statement assumes a single common oracle ranking law at the measured widths. Separate equalities \(M_k=0\) at different widths can rely on incompatible choices among tied human winners.

## Theorem 6. Which system shares can score offsets implement?

Fix a finite score table \(Z\) and desired shares \(q_k\) at widths \(k\in K\subseteq\{2,\ldots,T\}\). Choose arbitrary positive weights \(a_k\) summing to one, \(v=\sum a_k w_k\), \(q=\sum a_k q_k\). Apply (3) and its dual to **scores** \(Z\) with weights \(v\) and demands \(q\). If infeasible, no common offsets exist. Otherwise take any relative-interior minimizing price \(\lambda^\circ\) as above.

* Rank \(Z_i-\lambda^\circ\) using ordinary uniform ties. The resulting shares match all requests iff **some** common system offsets with uniform ties implement them.
* For strict orders test the same condition and require no equal adjusted scores among positions that can compete for a win. Formally no equal consecutive scores at boundaries \(r,r+1\) where \(v_r>v_{r+1}\). Irrelevant tail ties can be perturbed away.
* For arbitrary tie refinement with one common randomized ranking per row, compare the optimum of (9) with grades replaced by \(Z\) and weights \(v\) to the single mixed-width score flow optimum. Implementation is possible iff the joint LP is feasible and its value equals the flow optimum.

**Proof.** Each \(v_r\) strictly exceeds \(v_{r+1}\) for \(r\le T-\min K+1\) and is zero on the remaining tail. A permutation maximizes adjusted score reward at \(v\) precisely when it respects all strictly different scores through the active ranks, with arbitrary tie ordering and irrelevant tail permutations. Its decisions at every requested width can be realized by a refinement of the adjusted scores. Conversely each refinement is maximizing.

Any common price with the requested shares must be dual optimal at the aggregate target. Its maximizing policies have zero primal-dual gap for the average objective. Conversely the mixed-width flow relaxes the joint constraints. If the two optima agree, a joint optimum decomposes rowwise into permutations maximizing adjusted score at any mixed-width minimizing price, since all individual gaps are nonnegative and item masses positive. Tail orders can be sorted freely. This proves the last claim.

For the uniform-tie rule, at a price implementing the targets the uniform distribution puts positive mass on every maximizing **active prefix** in every row. Arbitrary unused tail permutations may also be included without changing the choices. Every such row optimum must remain optimal at every dual minimizer, by zero gap. At a relative-interior minimizer no extra prefix can appear. To see this, write the mixed dual objective as a maximum of affine functions indexed by tuples of permutations, one per item. An affine piece active at a relative-interior minimizing point is constant at the optimum on the whole minimizing set. Otherwise the segment from some other minimizer to the relative-interior point can be extended slightly within that set, where the affine piece would exceed the optimal objective. For an active row permutation choose arbitrary maximizing permutations on all other items to form an active tuple. Thus each prefix at \(\lambda^\circ\) must also occur at the implementing price. The sets of maximizing prefixes coincide.

At a fixed score table uniform tie refinement is uniform over the maximizing active prefixes. Fully included blocks allow all permutations, and a boundary tie block permits all ordered selections of the prescribed size equally. Thus the request is reproduced at \(\lambda^\circ\). The reverse implication follows by using \(\lambda^\circ\) itself. The same support argument proves the strict criterion. With strict active boundaries a sufficiently small generic perturbation of the system prices breaks all remaining score ties simultaneously while preserving every relevant comparison. \(\square\)

**Limits.** Even one item, \(T=k=2\) and target \((1/4,3/4)\) require nonuniform tie refinement. The single flow always implements a feasible single target with some tie rule, but deterministic scoring or ordinary uniform ties can fail. In the two-row example of Theorem 5 set \(Z=Y\). Even arbitrary refinements cannot implement the entire profile with one offset. Positive weight on \(P_0\) in row one and \(P_1\) in row two would require \(Z_{11}-Z_{1s}\ge Z_{21}-Z_{2s}\) for each \(s\ne1\), since system one must be first versus last. This fails for \(s=3\). Positive weight on the opposite two permutations reverses the inequalities and fails for \(s=2\). At least one of these two paired weights is positive for every feasible \(t\).

## Theorem 7. Observed movement bounds offset-induced decision changes

Compare \(Z+b\) and \(Z+c\) using the same strict tie priority on every row in both policies and at every width. Denote changed-winner probability by \(F_k\), new shares by \(q'_k\) and old by \(q_k\). Let \(H\) be the number of distinct increments \(c_s-b_s\). For \(m\ge k\ge2\),
\[
 {\rm TV}(q'_k,q_k)\le F_k\le(H-1){\rm TV}(q'_k,q_k),
 \quad
 |V'_m-V_m|\le\Delta F_m
 \le \Delta\min\left(1,\frac{\binom m2}{\binom k2}(H-1){\rm TV}(q'_k,q_k)\right).
 \tag{10}
\]
The sharp worst-case factor at \(H=T\) is attained for every pair \(k,m\).

**Proof.** A changed winner \(s\to t\) strictly increases the increment. If the increments were equal or lower at \(t\), the first ranking's comparison, including a possible priority tie break, could not reverse. Assign scores \(g_s=0,\ldots,H-1\) in increasing order of distinct increments. Every change adds at least one unit, so
\(F_k\le g\cdot(q'_k-q_k)\le (H-1){\rm TV}(q'_k,q_k)\).
The reverse bound is the coupling inequality. Retaining both different winners under the nested slate coupling preserves the change, just as in Theorem 1. Human grade changes by at most \(\Delta\) per event.

For sharpness give \(T-1\) equal rows top identities \(i,i+1\) in row \(i\), separated by a score gap of \(1/2\). Put all other identities below them with consecutive gaps exceeding \(T\), including the next gap. Take \(b=0,c_s=s\). Only the first pair reverses. Its inclusion probability at width \(k\) is \(f_k=\binom k2/\binom T2\). Net share displacement telescopes to \(f_k(e_T-e_1)/(T-1)\). Give only system \(i+1\) grade one in row \(i\). Then value rises by exactly \(f_m\) at width \(m\), attaining (10). \(\square\)

Matching pair shares **within a single offset family** pins down all decisions at all widths up to null events under this coupling, even if many different offsets fit. Across unrelated score tables the statement fails maximally, as below.

## Theorem 8. What can historical means and anonymous row grades calibrate?

This section changes the target from winner shares to **system grade means**. It is useful when each calibration item has an unordered multiset of grades and the system means are known, or as a way to learn offsets from a labeled calibration panel. The row multisets are extra information. Means alone do not generally supply them. For binary grades these multisets reduce to the per-item good counts. If the good count is known to be constant, its value follows from \(\sum_s\mu_s\).

Let \(y_i^\downarrow\) be the sorted multiset of grades for item \(i\). For offsets \(b\), define \(Y_i^b\) by placing that list in order of \(Z_i+b\), breaking ties by a common fixed priority. Define
\[
 \mu^b=\sum_i\alpha_iY_i^b,\qquad
 D_b=\tfrac12\sum_i\alpha_i\|Y_i^b-Y_i\|_1,\qquad
 R_b=\tfrac12\|\mu^b-\mu\|_1.
\]
For uniform ties, couple priorities across offsets, average \(D_b\) over priorities and take \(\mu^b\) to be the mean after averaging. Let \(V_k^b\) be the actual grade of the winner under this offset.

**Identification.** If some \(b^\star\) ranks every unequal-grade pair strictly correctly on every row, then \(Y\) is the unique solution to
\[
 \max_{x_i\in P(y_i^\downarrow)}\sum_i\alpha_i Z_i\cdot x_i,
 \qquad \sum_i\alpha_i x_i=\mu . \tag{11}
\]
Here \(P\) takes arbitrary real vectors. Subtract the row minima to use the hypersimplex construction in (3), with row-specific rank weights and a corresponding subtraction from the column demands. For binary rows use just \(0\le x_{is}\le1,\ \sum_s x_{is}=g_i\). Thus no item-system label alignment is needed **under this realizability assumption**. One can extract strict separating offsets using the graph below.

**Proof.** Adding \(b^\star\cdot\mu\) to the objective is constant on the feasible set. Each row now uniquely maximizes the rearrangement objective at its true vector, because switching any strictly different grades out of order is strictly worse. Equal-grade swaps leave that vector unchanged. The true table is feasible, proving the claim.

For an exact implementation test, one can equivalently check whether (11) has a unique optimizer and each optimizer row is a permutation of its multiset. Necessity was just proved. For sufficiency put an edge \(s\to t\) whenever some row of the recovered table has \(x_{is}>x_{it}\), of weight \(\max_i(Z_{it}-Z_{is})\) over such rows. A nonnegative simple cycle would permit keeping the means and not decreasing the objective by moving a small common mass \(\epsilon\) from each tail to its successor. On an edge witnessed by \(i\), mix in the coordinate swap at probability \(\epsilon/[\alpha_i(x_{is}-x_{it})]\). On repeated rows mix the separate swaps with these probabilities and keep the original with the remaining probability. For small enough \(\epsilon\) this is feasible. The table must change, since on any used row the sum of the changes dotted with the old row vector is strictly negative. This contradicts uniqueness. The strict difference constraints of Theorem 4 therefore supply an offset. This tests whether **some** table with the supplied summaries is strictly realizable. It does not prove that the unobserved true table is that table.

**Sharp stability and misspecification.** For any \(b,c\), with \(H\) the number of distinct offset increments as in Theorem 7,
\[
 \begin{aligned}
 0\le O_k-V_k^b&\le (k/T)\,D_b,\\
 \tfrac12\mathbb E\sum_i\alpha_i\|Y_i^b-Y_i^c\|_1
     &\le (H-1)\tfrac12\|\mu^b-\mu^c\|_1,\\
 D_b&\le H D_c+(H-1)R_b
      \le T D_c+(T-1)R_b. \tag{12}
 \end{aligned}
\]
In particular, if the hidden ordering is realizable then \(O_k-V_k^b\le (k/T)(T-1)R_b\) at every width. Any exact mean match achieves the oracle. With imperfect orderability, the factor \(T\) on the residual in (12) is sharp. These norms involve grades and need not be distances of probability distributions.

**Proof.** First use a single binary grade layer with \(g\) positive systems, and condition on the priority. Let \(h\) be the number of those systems outside the first \(g\) positions of the offset order. There are also \(h\) false positives in the first \(g\). The worst arrangement puts these false positives first and the missed positives last because \(w_k\) is nonincreasing. Relative to the oracle order the exact worst loss is
\[
 \sum_{r=1}^h w_{kr}-\sum_{r=T-h+1}^T w_{kr}
 =1-\frac{\binom{T-h}k+\binom hk}{\binom Tk}\le \frac{kh}{T}.
 \tag{13}
\]
The last inequality is a union bound on hitting the first \(h\) positions. Here \(h=\|Y_i^b-Y_i\|_1/2\) for that layer. For real grades split the sorted multiset into the minimum plus the indicators of the top \(r\) positions weighted by \(y^\downarrow_{ir}-y^\downarrow_{i,r+1}\). Use only strictly positive gaps. This decomposition commutes with ranking and takes a coordinatewise absolute difference to the sum of the layer differences in absolute value. The indicators for any two grades differ in a single direction over the layers. Summing (13) proves the first inequality. In applications (13) itself can be considerably tighter.

Next compare the top \(r\) identities under \(c\) and \(b\) on each layer. Match identities leaving that set to identities entering it bijectively. Each transfer strictly increases the increment \(b_s-c_s\) by the shared priority argument. Dot their weighted net movement with the rank \(0,\ldots,H-1\) of that increment. As in (10), expected moved mass is bounded by \((H-1)\|\mu^b-\mu^c\|_1/2\). The same layer identity gives the left side of the second inequality. Finally triangle inequalities and \(R_c\le D_c\) yield the third. \(\square\)

**Sharp examples at every width.** Take \(T-1\) equally weighted rows indexed \(i=1,\ldots,T-1\). Let the true good identities on row \(i\) be \(1,\ldots,i\). Set \(c=0\), \(b_s=s\), and define the **adjusted** scores \(Z_{is}+b_s\) by
\[
 0\ (s=i),\qquad 3/4\ (s=i+1),\qquad
 1/2\ (s<i),\qquad 1/4\ (s>i+1).
\]
Subtracting \(b_s\) gives the raw order \(1,\ldots,T\), so \(D_c=0\). The corrected top \(i\) set replaces \(i\) by \(i+1\). That bad entrant is first, the sole missed good is last. Thus \(D_b=1\), \(R_b=1/(T-1)\) by telescoping, and \(O_k-V_k^b=k/T\) simultaneously for every \(k\ge2\). All relevant constants are attained.

Now add an equally weighted row \(T\) whose sole good identity is \(T\), with adjusted scores \(T-s\). Both raw and adjusted orders put system one first, \(T\) last. This closes the column-mean cycle. Then \(R_b=0\), \(D_c=1/T\), \(D_b=1\), and \(O_k-V_k^b=k/T\). No comparator can have \(D_c<1/T\) by (12). This realizes the worst amplification from small ordering misspecification.

A stronger caution for deployment uses a different closing row. Let its true good identities be \(2,\ldots,T\). Give it adjusted scores \(0\) for system one, \(-1\) for system \(T\) and \(T+1\) for all others. Both orders now put \(1,T\) last in that sequence. The same telescoping gives \(R_b=0,\ D_c=1/T,\ D_b=1\). The raw rule \(c\) is human-optimal at **every \(k\ge3\)**. The exactly mean-matching rule loses \((T-1)k/T^2\), nearly the full range at \(k=T\). Its inferred grade sets are unavoidable for any exact mean match by the second inequality in (12). The particular ordering *within* those sets can matter. This last example alone establishes a bad exact match.

**Forcing failure for every exact mean match.** Add \(2(T-1)\) rows of arbitrarily small total mass \(\tau>0\) to that last construction, multiplying the original masses by \(1-\tau\). For each \(j<T\) add two equal-mass rows. On both set adjusted scores of all systems other than \(j,j+1\) to \(T+2\). The remaining two scores are \(0,\epsilon\) on the first row and \(\epsilon,0\) on the second, with \(0<\epsilon<1/[4(T-1)]\). Let the sole bad identity be the higher scoring of these two on each row. The inferred and true bad identities are exchanged within a pair of rows, so the aggregate match stays exact. Both raw and adjusted rankings put these two identities last, keeping utility perfect on the added rows for \(k\ge3\).

By (12) every other exact mean match must give the same inferred grade sets on every row, almost surely even with ties. Write \(u=b'-b\) for its change from the displayed offset. The two added rows force \(|u_{j+1}-u_j|\le\epsilon\). Hence the span of \(u\) is less than \(1/4\), preserving the first and last identities on the original \(T-1\) chain rows. Thus **every** exact mean match loses at least \((1-\tau)(T-1)k/T^2\) for \(k\ge3\), while the raw rule remains perfect there. Matching all the available summaries does not necessarily optimize large-width decisions, even inside the offset family.

## Theorem 9. A near-realizable population can hide the entire routing gain

The most consequential caveat to summary-based calibration is an ambiguity across different worlds, even when each world admits **one offset with perfect decision quality at all relevant widths**. There is also a matching rate for full-width minimax decision risk.

Fix \(J\ge2\), \(T\ge 2J-1\), \(N=T-J+1\). There exist \(J\) binary panels on \(T\) equally weighted rows with identical raw scores, per-item grade multisets and system means. In panel \(j=0,\ldots,J-1\), one system offset reaches \(O_k\) for every \(k\ge3\) and has \(D_b=j/T\). The exact minimax regret over this family, at any \(k\ge3\), given only these summaries, is
\[
 \boxed{\qquad
 \frac NT\left[\frac kT-
 \frac{1-\binom{T-J}k/\binom Tk}{J}\right].
 \qquad} \tag{14}
\]
The lower bound allows an arbitrary randomized policy seeing the entire slate. A common ranking distribution attains the value simultaneously at all these widths. With \(J\) of order \(\sqrt{T}\), worst-case full-width regret approaches one even though every panel differs from an offset-realizable order on a vanishing fraction of rows. One panel is fully order-realizable.

**Construction.** Number systems \(1,\ldots,T\). For rows \(i=1,\ldots,N\) the only good identity is \(i+j\). Give them common raw scores \(Z_{is}=-(s-i)^2\). For each \(h=1,\ldots,J-1\) add one row whose only bad identity is \(h\) if \(h>j\), and \(N+h\) otherwise. On this row set the raw scores at \(h,N+h\) to \(-M-1,-M\), respectively, all others to zero, where \(M>2JT\). On the first \(N\) rows the good identities are exactly \(j+1,\ldots,N+j\), including all common identities \(J,\ldots,N\). In each pair \(h,N+h\) exactly one is good on the first block of rows, and precisely that identity is bad on the extra row for \(h\). Consequently column means are \(J/T\) on the common identities and \((J-1)/T\) elsewhere, independent of \(j\).

The offsets \(b_s^j=2js\) make the scores on row \(i\) a constant minus \((s-i-j)^2\), so the sole good identity is first. On an added row the pair \(h,N+h\) always sits last, in decreasing order \(N+h,h\). Thus all slates of size at least three are routed optimally, and sorted-grade assignment misplaces the single bad identity only on the \(j\) rows with \(h\le j\).

**Minimax proof.** Under a uniform random panel index, on row \(i\le N\) the sole good identity is uniform among \(i,\ldots,i+J-1\), independently of the observed slate. Conditional success is at most \(1/J\) if any of these candidates is present and zero otherwise. The oracle gets \(k/T\) on average. This proves (14) as a lower bound because the remaining rows cannot beat the oracle. Conversely put the \(J\) possibilities first in uniform random order on each of the first \(N\) rows, and use the common raw ranking on the extra rows. Every panel achieves the same expected success by symmetry. This proves equality. \(\square\)

For \(J=2\) the regret is \((T-1)\binom k2/[2T\binom T2]\). Moreover any exact mean match on the common summaries must put \(i\) first on row \(i\le N\), by (12) in panel zero. It therefore loses at least twice (14) in panel one. This version requires no rare extra rows. The preceding chain construction gives a stronger linear-in-\(k\) bound for forced mean matching.

**A matching full-width minimax rate.** Suppose the panel has grades in \([0,1]\), with the above summaries known, and there exists an offset \(c\) that orders all systems strictly on each item and has \(D_c\le\eta\). Strict order here concerns the scores, with no requirement of correctly ordering all unequal grades. Let \(\mathcal R_{T,k}(\eta)\) be minimax regret over all finite such panels with positive item weights, allowing randomized rankings conditional on the summaries. For \(T\ge3,\ k\ge3\),
\[
 \min(1,T\eta)\,\frac{T-1}{2T}\frac{\binom k2}{\binom T2}
 \ \le\ \mathcal R_{T,k}(\eta)\ \le\ \min(1,k\eta). \tag{15}
\]
In particular \(\mathcal R_{T,T}(\eta)=\Theta(\min(1,T\eta))\) with explicit finite constants. This rate also matches up to constants for \(k/T\) bounded away from zero. The small-width dependence is unresolved by (15).

For the lower bound use \(J=2\) above and give the family mass \(\theta=\min(1,T\eta)\), filling any remaining mass by a row of constant zero grades. Break irrelevant score ties by an arbitrarily small generic system perturbation in each comparator, preserving all relevant comparisons and every assigned grade. This leaves \(D_c\le\theta/T\) and scales the ambiguity by \(\theta\). The zero-mass case is trivial.

For the upper bound solve (11). By convex decomposition each optimizing row is a mixture of permutations of the known grades. All permutations of positive mass must maximize the score objective adjusted by a common dual offset, since all row gaps are nonnegative. Break ties between equal assigned grades in favor of larger adjusted scores so that each such permutation comes from a ranking of adjusted scores. Use that ranking distribution at **all** widths. This estimator may require capacity-aware, nonuniform tie refinement. Its expected assigned table has column means \(\mu\). Compare the ranking distribution to the strictly ordered comparator \(c\). A transfer into a grade layer's top set must still strictly increase the offset increment, because the comparison was strict under \(c\) and at worst tied in the LP realization. The proof of (12) therefore applies to this coupling with \(R_b=0\), giving expected \(D_b\le T\eta\). Equation (13) then gives regret at most \(k\eta\), also trivially at most one. This proves (15). The LP upper bound applies even when deterministic or ordinary uniform ties cannot achieve an exact mean match.

This analysis gives a sample-free caution. If human-grade summaries replace alignment, the relevant full-width tolerance on the hidden ordering error is of order \(1/T\). At \(k=T\), (14) provides more than a rate. Taking any \(J\le 1+T\eta\) with \(2J-1\le T\) yields the explicit lower bound \((T-J+1)(1-1/J)/T\), which tends to one whenever \(T\eta\to\infty\) by choosing a slowly growing \(J=o(T)\). These lower bounds concern information removed by unlinked summaries. They do not apply to methods seeing item-system human labels, informative extra features of the omitted alignment, or fresh human feedback during deployment.

### Theorem 10. Sharp small-width rate for one hidden swap

There is a stronger answer at **all** widths in the equimass binary model with one possible hidden swap. Suppose \(n\ge T\ge3\), the row counts \(g_i\) and column counts \(n\mu\) are known, and some strictly ordered score correction has \(D_c\le1/n\). Equivalently at most one row has one good identity replaced by a bad one among its corrected top \(g_i\). There is a deterministic summary-based **common ranking** with
\[
 O_k-V_k\ \le\ \frac{6T}{n}\frac{\binom k2}{\binom T2},
 \qquad 2\le k\le T .
\]
Conversely any rule can incur at least \((T-1)\binom k2/[2n\binom T2]\). In particular the minimax rate is \(\Theta(k(k-1)/(nT))\). The upper rule may be a different order per item from anything achievable by a single score offset. It does not need to know which row is misspecified. This result concerns a discrete tolerance regime much narrower than arbitrary \(\eta\) in (15).

**Reduction to shortest paths.** Solve the binary version of (11) with counts instead of masses to get a base binary assignment \(X\). Transportation integrality applies. Use infinitesimal generic perturbations of the scores, preserving every strict preference between assignments of unequal original objective, and distinguishing all simple path costs for fixed endpoints. Formally one can compare costs lexicographically, first by the original score and then by a fixed list of signed edge indicators. Hence each assignment optimum with a given count vector is unique. The surrogate \(Y^c\) is the unique optimizer at its own column counts by strict orderability, so remains unchanged. Those counts differ from the reported counts by at most a single unit transfer.

Use a directed residual graph with vertices for systems and rows. If \(X_{is}=1\), include \(s\to i\) of cost \(Z_{is}\) for dropping the assigned grade. If \(X_{it}=0\), include \(i\to t\) of cost \(-Z_{it}\) for adding one. Include the tie perturbations in these costs. Every directed simple cycle is strictly positive because a cycle can be flipped to produce another feasible base assignment. There is a unique shortest path for every reachable ordered pair. Each subpath of a shortest path is also the unique shortest path for its endpoints. The assignment difference for a change of one demand unit decomposes into a single directed path from the decreased to the increased system plus cycles. Positive cycles cannot occur in the new optimum because deleting them improves cost. Any simple residual path with these endpoints can be flipped, so the optimum uses exactly the shortest such path. When the counts agree the base is already the surrogate.

**One order for every possible path.** Give the row vertices positive weights \(w_i\) for this proof and systems zero weight. Write \(W(P)=\sum_{i\in P}w_i\). For every permissible two-edge hop \(s\to i\to t\), let
* \(a_{sit}\) be the total weight of rows \(j\) such that the unique shortest path \(s\leadsto j\) begins with this hop,
* \(b_{sit}\) be the total weight of rows \(j\) such that the unique shortest path \(j\leadsto t\) ends with this hop.

Ignore unreachable pairs. Partitioning by the first hop at fixed \(s\), or the last at fixed \(t\), gives \(\sum_{sit}a_{sit}\le T\sum_iw_i\) and \(\sum_{sit}b_{sit}\le T\sum_iw_i\). If a shortest path \(P\) from system to system contains this hop, uniqueness of subpaths gives
\[
 H_{sit}=a_{sit}+b_{sit}+w_i\ge W(P).
\]
Every row after \(i\) contributes to \(a\) and every row before it to \(b\).

Put all base goods first on row \(i\). Give each identity on either side the maximum \(H\) of a hop on this row touching that identity, or zero if none. Place the goods in **increasing** order of this number, the bads in **decreasing** order, resolving equalities deterministically. The sum of the numbers on the row is at most
\[
 S_i(w)=T w_i+2\sum_{s,t}(a_{sit}+b_{sit}).
\]
This defines a nonnegative linear operator with column sums at most \(5T\). Choose positive \(w\) solving \(w={\bf1}+S(w)/(5T+1)\). The inverse exists and is positive on \({\bf1}\) by the convergent Neumann series. Now \(S_i(w)<(5T+1)w_i\) on every row. All weights and orders can be computed by shortest paths and a linear system, without optimization over posterior distributions.

On a flipped row \(s\to i\to t\), count binary cross-grade inversions against the surrogate. Exactly the number of positions between \(s\) and \(t\), plus one, are lost pairs. This is the reverse position of \(s\) in the good block plus the forward position of \(t\) in the bad block minus one. All positions counted by either position measure have weight at least \(W(P)\) by the order construction. Consequently inversions on that row are at most \(S_i(w)/W(P)\). Summing over the rows of the path gives fewer than \(5T+1\) inversions, hence at most \(5T\) by integrality. Untouched rows have no inversions. Replacing one good by one bad in the surrogate to obtain the true table adds at most \(T-1\) more. Indeed the inversion count of a binary row with \(g\) good identities in fixed positions is the sum of their positions minus \(g(g+1)/2\). This proves the pair bound, and Theorem 1 at zero prices propagates it to every width.

The lower bound uses the two-panel construction in Theorem 9 with \(n-T\) extra homogeneous rows. In the first \(T-1\) informative rows a slate containing both possible sole good identities forces average loss \(1/2\) under the equally likely panels. This argument also covers \(k=2\). A generic small perturbation of each comparator breaks immaterial ties as before.

**Boundary of the argument.** With multiple demand changes the optimal difference can involve several paths whose shortest routes compete for the same residual arcs. Separate shortest paths in the original graph need not give the optimum. The first-hop and last-hop partitions above therefore cannot simply be applied to every changed path. The result also does not cover arbitrary real-grade errors rescaled to have mean \(1/n\).

**A finite alternative for \(r\) swaps.** For a small integer \(r\), enumerate nonnegative column-count vectors at most \(r\) unit transfers from \(n\mu\). There are at most \(\binom{T+r}r^2\), before deduplicating or rejecting infeasible counts. At each vector compute one generically perturbed maximizing assignment. These contain every strictly orderable surrogate consistent with the count radius. For each assignment enumerate up to \(r\) within-row good–bad swaps and retain precisely those resulting tables with the reported means. To require a strictly ordered offset on the unperturbed scores, check strict difference feasibility on the candidate surrogate first, by the criterion in Theorem 4 restricted to its good-over-bad comparisons. These comparisons imply a generic offset perturbation can sort the remaining ties without changing any grade assignment. Every retained true table is then possible and all possible tables are retained.

For the resulting finite family, the exact minimax common-ranking regret is a linear program on doubly stochastic \(X_i\), with one inequality \(n^{-1}\sum_iY_i^\top X_iw_k\ge O_k-b\) per world and requested width and objective to minimize \(b\). The oracle \(O_k\) is known from row counts. For a single width the same answer allows arbitrary slate policies by Theorem 2. For pure pair loss an equivalent dual maximizes the Bayes inversion count over priors on the retained worlds. With posterior good probabilities \(p_s\) on a given row, the optimal order sorts \(p\) and the Bayes inversion count is
\[
 \sum_{s<t}\min(p_s,p_t)-\binom{g_i}2
 =\tfrac12\operatorname{Var}_{U\sim{\rm Unif}[0,1]}
       \big|\{s:p_s\ge U\}\big|.
\]
The first expression subtracts the expected number of two-good pairs from the smaller marginal in each pair. The variance identity follows by integrating the first two factorial moments of the displayed count. Counting only pair conflicts between two independently drawn posterior worlds can be much smaller. With a uniformly random sole good identity, the Bayes inversion count is \((T-1)/2\) while the number of swapped identity pairs between two such draws is at most one.

### Theorem 11. Sharp rates for a scalar calibration family

This is a more practical way to close the small-width gap at arbitrary tolerance. Suppose grades are binary, item weights are arbitrary, and the unknown ordering is within \(D_c\le\eta\) of a strictly ordered member of a **known** family
\[
 Z_{is}+\beta b_s ,
\]
where the direction \(b\) is given, and only the coefficient \(\beta\) is unknown. An example is a common adjustable weight on a historical system feature. The estimator sees \(Z,b,\mu\) and the row counts. It may output an unrestricted ranking per item. Then there is a deterministic ranking rule common to all widths with
\[
 O_k-V_k\le
 \min\left\{1,\frac{9k(k-1)\eta}{T}\right\}
 \qquad (2\le k\le T).
\]
The worst-case minimax rate is
\(\Theta(\min\{1,k(k-1)\eta/T\})\)
uniformly over \(T\ge3,\ k\ge2,\ \eta\ge0\), with the lower bound allowing arbitrary slate policies. This also strengthens the lower bound in (15) at small widths, since the restricted family is a subset of the general model. The upper bound concerns a surrogate close to ordering **all** goods before all bads. Good performance of the best member on one deployment metric by itself is insufficient.

**Screening.** Index systems in increasing order of \(b_s\), and list distinct score orders as \(\beta\) increases. It suffices to sweep pair crossing points, taking one representative of every open interval with strict scores. Restrict to those orders whose assigned-good means \(\mu^\beta\) satisfy \(\|\mu^\beta-\mu\|_1/2\le\eta\). This retains the unknown comparator by \(R_c\le D_c\). Take the earliest and latest survivors. More generally the proof works for any known sequence of offsets such that the increment from any earlier to any later offset is nondecreasing in the same identity order. Only the two extreme survivors will be needed.

**Row rule.** Let \(A,B\) be the top-\(g_i\) sets under the first and last survivors on this item. For any two ordered survivors every identity leaving the top set precedes every identity entering it, because the latter strictly increases its advantage against every exiting identity. Define
\[
 d_u=|A\cap[1,u]|-|B\cap[1,u]|,\qquad
 E_i=\sum_{u=1}^{T-1}d_u
   =\sum_{s\in B}s-\sum_{s\in A}s .
\]
The sequence starts at \(d_0=0\), increases weakly up to a cut \(c\) between the exiting and entering identities, and decreases weakly to \(d_T=0\). If \(A=B\), every intermediate top set equals \(A\) by the nonincreasing prefix counts over survivors. Use any ranking that puts \(A\) first. Otherwise rank the identities of \(A\) first by **decreasing** distance \(a_s=|s-(c+1/2)|\) from the cut, then the other systems by **increasing** distance, with fixed arbitrary tie priority.

**Proof.** Let \(G\) be the top set of any surviving comparator. Its prefix count lies between those of \(A,B\) at every coordinate. Write \(F=A\triangle G\) and \(h=|F|/2\). On every prefix \([1,u]\) for \(u\le c\), at most \(2d_u\) identities are in \(F\). To see this, all exits from \(A\) to \(G\) precede all entries. The number of exits by \(u\) is the largest prefix deficit of \(G\) relative to \(A\) up to \(u\), bounded by \(\max_{v\le u}d_v=d_u\). The number of entries is at most that many. The same argument, from the right, gives \(|F\cap(u,T]|\le2d_u\) for \(u\ge c\). Also \(h\le d_c\) by bounding the largest prefix deficit. Summing the tail counts of the half-integer distances yields
\[
 \sum_{s\in F}a_s
 =h+\sum_{u<c}|F\cap[1,u]|+\sum_{u>c}|F\cap(u,T]|
 \le h+2(E_i-d_c)\le2E_i-h .
\]
The inversion count versus \(G\) of any order putting \(A\) first is the sum of reverse within-\(A\) positions of exiting identities and forward within-complement positions of entering identities, minus \(h\). This follows from the sum-of-good-positions identity above. Each such position in the proposed order is at most \(2a_s+1\), since this many identities at most lie within distance \(a_s\) of the cut. Hence the inversion count is at most \(2\sum_{s\in F}a_s+h\le4E_i\).

Averaging \(E_i\) gives the dot product of identity indices with the difference of the two extreme survivors' system means. The difference sums to zero and its half-\(\ell_1\) norm is at most \(2\eta\), so \(\sum_i\alpha_i E_i\le2(T-1)\eta\). Replacing the hidden surrogate by the actual grades adds at most \((T-1)\eta\) weighted inversions, by the same single-swap estimate as in Theorem 10 applied repeatedly. The resulting pair bound and (1) at zero prices prove the assertion. \(\square\)

**Lower bound for all tolerances.** The following construction uses the same scalar direction in two indistinguishable worlds. For \(\eta\ge1/T\) put
\[
 g=\max\{1,\lfloor\min(\sqrt{\eta T/2},T/(4k))\rfloor\},
 \qquad B=\lfloor T/g\rfloor\ge3 .
\]
Partition \(Bg\) identities into \(B\) blocks of \(g\), with any remaining identities kept aside. Use \(B\) equal rows. In row \(i=1,\ldots,B-1\) let the good set be block \(i\) in the first world and block \(i+1\) in the second. The closing row has one bad block, block one in the first world and block \(B\) in the second. Remaining identities are bad on the first \(B-1\) rows and good on the closing row. Each block's grade changes across the first rows are canceled on the closing row. Thus the system means and row counts agree.

On row \(i<B\), give block \(s\) score \(-(s-i)^2\) and direction \(2s\). Choose leftovers' scores sufficiently low there and their direction zero. Put blocks one and \(B\) last on the closing row with block one lowest, using scores \(-M-1,-M\) respectively, all others zero, with \(M>2T\). Add the same tiny distinct identity perturbations to raw scores to make every relevant order strict at \(\beta=0,1\). The first world has \(D_0=0\). In the second world \(\beta=1\) places the right block first on every row except the closing row, where it misassigns exactly \(g\) grades in each direction. Hence \(D_1=g/B\le\eta\), since \(g=1\) gives \(1/T\) and otherwise \(g/B\le2g^2/T\).

On an informative row every slate hitting both disputed blocks forces mean regret at least \(1/2\) under a uniform choice of world. The probability of sampling exactly one identity from each of them and no other member of either block is
\[
 g^2\frac{\binom k2}{\binom T2}
 \frac{\binom{T-2g}{k-2}}{\binom{T-2}{k-2}}
 \ \ge\ \frac{g^2}{2}\frac{\binom k2}{\binom T2}.
\]
For \(g=1\) the last ratio equals one. Otherwise the chance of hitting one of the other \(2g-2\) labels in the \(k-2\) remaining draws is at most \((2g-2)(k-2)/(T-2)\le1/2\) by the union bound. The informative rows have mass at least \(2/3\), and \(g\ge\frac18\min(\sqrt{\eta T},T/k)\), proving the rate with an absolute constant. For \(0<\eta<1/T\) use \(g=1\) and total mass \(T\eta\) on this construction with the remaining mass on an all-zero row. For \(\eta=0\) exact recovery follows from Theorem 8. \(\square\)

**What is still open.** For independently adjustable offsets there need not be one order in which all increments are nondecreasing. For example \((0,0,0),(1,0,0),(0,1,0),(0,0,1)\) cannot be put in such a chain in any identity order. The comparison between zero and the middle identity's unit vector is nonmonotone in either direction. The scalar argument uses the common order at the prefix-deficit step. In the unrestricted case (15) and the lower construction here leave a gap when \(k/T\) is small and the one-swap condition fails. The scalar-family guarantee is per finite panel under an orderability assumption. It does not imply that a fitted coefficient itself transfers from historical to future prompts.

### A finite bank of calibration directions

The rate in Theorem 11 holds up to a constant depending on \(R\) if the hidden comparator may instead belong to one of \(R\) prespecified scalar families on the same \(Z\). Each family may have its own fixed vector of intercepts as well as its own coefficient direction. This accommodates uncertainty over a small list of system features. It does require the direction list to be available to the estimator. The following deterministic ranking gives an upper bound \(\min(1,(32R+1)k(k-1)\eta/T)\). The lower bound already holds in a single family.

Screen each family as above and discard empty ones. On item \(i\) let \(A^\ell\) be the first survivor's good set in family \(\ell\). Write \(A=A^1\), \(h^\ell=|A\triangle A^\ell|/2\), and let \(E^\ell,a_s^\ell\) be its endpoint displacement and distances to the family-specific cut. Use any cut if the two endpoints agree. Give identity \(s\) a key equal to the smallest of the following numbers from all families.
* \(a_s^\ell+1/2\) on every family,
* \(h^\ell\) whenever \(s\in A\triangle A^\ell\).

Put \(A\) first by decreasing key and the other identities by increasing key. At most \(4R x\) identities have key at most \(x\), because each family contributes at most \(2x\) near its cut and at most \(2x\) in its symmetric difference. If the actual surrogate \(G\) is from family \(\ell\), then \(A\triangle G\) lies in the union of \(A\triangle A^\ell\) and \(A^\ell\triangle G\). Its total key is at most \(2(h^\ell)^2+2E^\ell\) by the half-integer distance bound of Theorem 11. Each within-block position used in the inversion sum is at most \(4R\) times the corresponding key. This bounds the row's surrogate inversion count by \(8R[(h^\ell)^2+E^\ell]\).

To control \(h^\ell\), compare the first surviving offsets in families 1 and \(\ell\). Order systems by their difference in offsets, breaking ties by identity. On every item all \(h^\ell\) entering identities have strictly larger increments than all \(h^\ell\) exiting identities. Thus the change in sum of system positions in the inferred good set is at least \((h^\ell)^2\), attained for two consecutive blocks of that size. Averaging gives \(\sum_i\alpha_i(h_i^\ell)^2\le2(T-1)\eta\) by the aggregate screening bounds. Combining this with the bound on \(E^\ell\), the final correction from surrogate to true grades, and (1) gives the stated guarantee.

This finite-family result uses one fixed family index across the entire panel. A row-dependent direction chosen after seeing its grades would remove the aggregate bound.

## Two operational calibration objectives and their limits

**Winner-share fit.** Let \(q_k^H\) be shares obtained by sorting historical human grades with uniform ties. Minimize over prices
\[
 \sum_i\alpha_i H_k(Z_i-\lambda)
   + q_k^H\cdot\lambda-\mathbb E Z_{i,R_i^H(A)}.
\]
The final term is constant and can be dropped. This objective is expected score margin of the best adjusted candidate over the human-selected one, a zero-margin multiclass hinge. It is the score dual (2) at human shares up to a constant. At width two this is average oriented pair hinge and requires only the human aggregate win vector for fitting. For binary grades it needs just the system means, since
\[
 q_{2,s}^H=\frac1T+\frac{\mu_s-\bar\mu}{T-1},
 \qquad \bar\mu=T^{-1}\sum_s\mu_s .
\]
Each opponent contributes \(1/2+(Y_{is}-Y_{it})/2\) expected wins. Sum over opponents and divide by \(\binom T2\). If every row has the same \(g\in(0,T)\) good outputs, then at any width
\[
 q_{k,s}^H=\mu_s\frac{1-\binom{T-g}k/\binom Tk}{g}
    +(1-\mu_s)\frac{\binom{T-g}k/\binom Tk}{T-g}.
\]
This follows by symmetry among the good outputs and among the bad outputs. At heterogeneous \(g_i\) this expression cannot simply substitute the mean count. For general ordinal grades, human pair winner shares require more than means.

**Grade-mean fit.** In contrast, use (11) when the row grade multisets are available. At the dual optimum the inferred grades assigned by corrected scores match the supplied system means with suitable tie treatment. It fits a different criterion from the preceding hinge. With full historical labels one should also compare supervised pair and width-targeted validation objectives. The conditions in Theorems 8–9 describe when a compressed summary can suffice and give a worst case for taking it literally.

**A transductive bound for either fit.** Suppose \(\widehat R\) ranks \(Z-\lambda\). On the population under evaluation let its shares be \(\widehat q\), and choose any system vector \(b\). Then
\[
 O_k-V_k(\widehat R)\le
 \sum_i\alpha_i\,{\rm osc}_s(Y_{is}-Z_{is}-b_s)
       +(b+\lambda)\cdot(q_k^H-\widehat q).
\]
Here \({\rm osc}\) denotes maximum minus minimum. Subtract the observed adjusted score at the winner from that at the human winner. This difference is nonpositive. The residual difference is at most its row oscillation, and the identity terms average to the displayed dot product. In particular an exact match of winner shares removes an additive system bias term. The bound is meaningful only if there is a suitable approximation of grades by scores plus identity and row constants. An unknown nonlinear scale can make it loose. Matching historical shares does not automatically match future shares.

**Maximal failure with every share right.** On \(T\) equally weighted cyclic identity rotations let \(g=\lfloor T/2\rfloor\) outputs be good. The raw judge puts every bad output strictly ahead of every good one. Human and raw aggregate rank matrices are both uniform, so shares agree at every width. Yet
\[
 V_k=\binom gk/\binom Tk,\qquad
 O_k=1-\binom{T-g}k/\binom Tk .
\]
This gap is maximal over all \([0,1]\) grade panels for each width. For a binary row with \(h\) good outputs, a winner must be good when all sampled outputs are good, and can be good only when at least one is good. The sum \(\binom hk+\binom{T-h}k\) is minimized at a middle integer by discrete convexity, since successive binomial differences are nondecreasing. Integrate over grade thresholds for the real-grade bound, using the same fixed winner in all layers.

No additive system correction of this score table can beat the identity-only value \(g/T\). Given any slate, pick one of its largest-offset identities using a fixed identity priority independent of the item. If that identity is bad then it strictly beats every good output after adjustment. Thus corrected success is at most its probability of being good, \(g/T\) over the cyclic items. Large separated offsets attain the bound by imposing an identity-only ordering. Even equal all-width shares, a fully aligned historical grade table and arbitrary choice of additive corrections cannot overcome this reversed within-item ordering.

A pure pair comparison failure is available at \(T=4\). Use four cyclically shifted true good sets of size two. Construct two judges by arranging true grades in best-first patterns \(1001\) and \(0110\), rotating the same identity assignments each time. Both have aggregate rank matrix uniform, \(V_2=1/2\), and cross-grade pair accuracy \(1/2\). Their full-width values are one and zero. Thus similar pair accuracy and similar shares across unrelated judges do not provide the offset-family guarantee in (10).

**Suggested experiment.** Estimate historical means, offsets and any tuning choices from the training side only. Compare a historical identity ordering, raw winner, a score with mean-based shifts or shrinkage, the pair hinge above, and a held-out width-targeted rule if supported. Log the pre-specified tie rule. On test items compute \(V_k,H_k(\mu),O_k\) and a verified interval for \(A_k(q_k)\), with \(q_k\cdot\mu\) for the shuffled counterfactual. Plot separately the share cost and targeting regret, and report how often an independent ceiling lies below the historical ordering. Never transfer the human-optimal shadow prices fitted on test outcomes into the deployed baseline. The pointwise ceiling uses information unavailable ex ante. A frozen-order implementation claim must use (9) or a direct common rule.

## What the literature already supplies

* **Ranking exposure and convex geometry.** [Singh and Joachims, KDD 2018](https://arxiv.org/pdf/1802.07281) already optimize exposure-constrained randomized rankings with doubly stochastic matrices. [Kletti, Renders and Loiseau, WSDM 2022, §4](https://arxiv.org/pdf/2202.03237#page=4) describe the exposure permutahedron, majorization and decomposition. [Postnikov, IMRN 2009](https://math.mit.edu/~apost/papers/permutohedron_full.pdf#page=2) uses the hypersimplex Minkowski representation. These facts and the support-function proof behind (3) are standard ingredients. Uniform-subset weights and pair-vs-best-of-two identities are already in the [rank-evaluation literature](https://arxiv.org/html/2612.02240v1). A generic ranking LP alone is a weak originality claim.
* **Prices, shares and assignment.** [Bonnet et al., ReStud 2022, §4.2](https://arxiv.org/pdf/2111.13744#page=19) use assignment LPs to invert additive choice shares. [Xian, Yin and Zhao, ICML 2023](https://proceedings.mlr.press/v202/xian23b/xian23b.pdf) treat postprocessing for fair classification by optimal transport. [Tai, Bailis and Valiant, ICML 2021](https://proceedings.mlr.press/v139/tai21a/tai21a.pdf#page=2) use classifier-driven optimal transport with label allocation constraints. Capacity prices in [routing work](https://arxiv.org/abs/2605.27999), [batch assignment](https://arxiv.org/abs/2603.26796) and [same-share shuffling](https://arxiv.org/abs/2612.09311) are especially close to the operational setup. Conditional value minus random allocation also has a direct analogue in [Imai and Li's population average prescriptive effect](https://imai.fas.harvard.edu/research/files/indtreat.pdf#page=4). Neither prices nor the shuffle decomposition should be claimed as discoveries here.
* **Cycles and stability.** [Ahuja and Orlin, Networks 2002](https://doi.org/10.1002/net.10048) already treat minimax inverse network flow through mean cycles. Our row-shared perturbation argument additionally needs transitivity. [Bansil and Kitagawa, IMRN 2022, Theorem 1.3 and Lemma 2.1](https://arxiv.org/pdf/2002.02022#page=3) derive cell stability in semidiscrete transport using acyclic assignment changes. The ordering of system increments behind (10) and (12) is very close. Absolute continuity in that paper differs from the present discrete menus and shared tie priorities. The most defensible additions here concern the *width dependence*, sharp constructions and information lost by summaries.
* **Open priority checks.** I have not established a literature-first claim for the normalized regret propagation (1), width-specific optimal constant (5), full-curve uniform-tie implementation test, or the near-realizable summary lower bound (14)–(15). Check independently against sampled ranking and shortlist regret bounds, availability-constrained transport, discrete demand inversion with multiple menus, and weak supervision with intersecting group marginals. The sharp example separating zero pair share cost from maximal full-width share cost and the explicit multi-panel ambiguity are more distinctive than a standalone LP or sensitivity algorithm. The latter ambiguity theorem addresses a separate information regime from a study using all aligned historical labels and should be omitted from the main text if it distracts from that study.

The separate bibliography in [transport.bib](transport.bib) complements the routing note. The examples in [transport_examples.py](transport_examples.py) are synthetic and deliberately enumerate tiny slates and winner assignments to test the claims against a different computational route.
