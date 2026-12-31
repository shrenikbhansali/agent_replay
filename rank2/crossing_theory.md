# When does a pairwise lead survive best-of-K selection?

**Main result.** Order the passing responses by the judge's score and count how many failures each beats. AUC tells us the sum of these counts. If judge A also leads on **every prefix of that list of counts**, then A wins or ties at every budget, even if the proportion of correct proposals changes arbitrarily. This assumes strict scores and uniform sampling within grade. The largest prefix deficit gives a sharp quantitative bound when dominance is approximate. A few extra prefix totals can certify the comparison without retaining a whole ranking.

A separate sign-change test applies directly to actual average grade profiles, including integrated ties. It distinguishes an inevitable single reversal from a case in which the two endpoint measurements can conceal several reversals.

## 1. A sign-change test for observed curves

Each prompt has T slots with binary grades and a scalar order for each judge. In a tied block, use its pass fraction at every occupied rank. This integrates a uniform tie order. Let \(d_t\) be the A-minus-B difference in expected grade at descending rank t, averaged over prompts with fixed nonnegative weights summing to one. The same labels are used for both judges, so \(\sum d_t=0\). Define

\[
S_j=\sum_{t\le j} d_t,\qquad H_j=\sum_{u\le j}S_u.
\]

Here S compares how many correct responses lie in the top j. H accumulates this advantage across all prefix lengths up to j. For a uniform size-K subset without replacement the grade gap is

\[
D_K=\binom TK^{-1}\sum_t d_t\binom{T-t}{K-1}.
\]

For K=2 its numerator is \(H_{T-1}\). On one prompt with P passes and N failures this is \(PN\,\Delta\mathrm{AUC}\), including half credit on raw ties. For K ≥ 3 two summations by parts give

\[
\binom TK D_K=\sum_{j=1}^{T-K+1} H_j\binom{T-j-2}{K-3}.
\]

Equivalently \(D_K=\alpha_K E[H_M]\), where \(\alpha_K=K(K-1)/(T(T-1))\) and M is the smallest of K−2 uniformly sampled positions in 1 through T−2. Take \(M=T-1\) for K=2. Larger slates emphasize performance closer to the top. For \(\rho=\max_{0\le j<T}(-H_j)\), with \(H_0=0\), the largest possible disadvantage satisfies \(-D_K\le\alpha_K\rho\). Equality at every K is possible by exchanging adjacent opposite grades at ranks one and two.

**Crossing rule.** Discard zeros when counting sign changes. The number of strict reversals as K runs from 2 to T is at most the number of sign changes of \(H_1,\ldots,H_{T-1}\). If \(D_2>0\), the first nonzero H is negative and H changes sign just once, the deployment gap switches from positive to negative **exactly once**. If H is everywhere nonnegative, reversal is impossible. The first nonzero H supplies the last nonzero deployment sign, even if the full-list grades tie.

**Proof.** Write \(x_i=H_{T-2-i}\) for \(0\le i\le T-3\). The numerators in order K=3 through T are the coefficients of \(\sum_i x_i(1+z)^i\). This Pascal transformation cannot increase sign changes. Starting with x, run s from its penultimate index down to zero. In each sweep run i from s up to the penultimate index and replace \(x_i\) by \(x_i+x_{i+1}\). Horner expansion gives precisely the required coefficients. A nearest-neighbor addition cannot create an extra sign change, including when either entry is zero. Leave the preceding coordinate \(H_{T-1}\) intact throughout. The last nonzero coefficient is the leading coefficient of the original polynomial. This proves both claims.

The same argument works from any budget h onward. Replace H by h repeated prefix sums of d truncated at position T−h+1. Its last entry is the numerator for h. The earlier entries, reversed and Pascal-transformed, give the remaining numerators. This is a direct variation-diminishing argument. If list lengths differ, reduce to a common length \(t\le\min_r T_r\) by averaging profiles over uniform size-t sublists of each prompt, then apply the result up to t. Subsampling twice gives a uniform final subset.

**Endpoint agreement can mislead.** With descending words 100110100 and 011100001 the successful-subset count differences for K=2 through 9 are \(1,-1,5,21,29,20,7,1\). The pair lead and the full-list lead conceal a loss at K=3. Conversely a negative intermediate H permits a reversal but need not produce one.

**First check the AUC weights.** When grade mixes vary, the correct pair contrast for a common T is \(E[PN\,\Delta\mathrm{AUC}]/\binom T2\). A uniform average of prompt AUC gaps can reverse its sign. Take 100000 against 000001 on one prompt and 001110 against 111000 on another. The average AUC lead is \(1/6\) but the deployment gap at K=2 is \(-1/30\). Homogeneous rows contribute zero contrast.

## 2. A certificate that survives changes in grade prevalence

For now fix one mixed prompt and strict orders. Write \(r_i\) for failures beaten by the i-th highest-scoring pass, \(R(h)=\sum_{i=1}^h r_i\), \(R(0)=0\). Each judge uses its own within-grade ordering. The win vector is nonincreasing and \(R(P)=PN\,\mathrm{AUC}\). This is a rank summary without candidate identities.

Let \(W_{ij}=1\{j>N-r_i\}\) compare pass rank i with failure rank j, both numbered from the best. Define the maximum cumulative shortfall \(\rho=\max_{0\le h\le P}(R_B(h)-R_A(h))\). The same number has three interpretations,

\[
\boxed{\rho=\max_{j<T}(-H_j)
=\max_{h,l}\sum_{i\le h,\,j\le l}(W^B_{ij}-W^A_{ij})
=\max_h(R_B(h)-R_A(h)).}
\]

Use zero prefixes as well. The first identity uses H on this individual prompt. The last maximum over rectangles includes every top-h-pass versus top-l-failure comparison grid.

**Proof.** The rank of pass i is \(t_i=i+N-r_i\). Write \(V(h)=\sum_{i\le h}t_i\) and \(G(c)=\sum_i(c-t_i)_+\). Then \(H_j=G_A(j+1)-G_B(j+1)\). The identities \(G(c)=\max_h(hc-V(h))\) and \(V(h)=\max_{1\le c\le T}(hc-G(c))\) follow by taking the last included pass, allowing a tie at the threshold. Therefore the smallest uniform upper bound on \(V_A-V_B\) is also the smallest on \(G_B-G_A\). For the second equality a judge's rectangle total is \(\sum_{i\le h}(r_i-N+l)_+=\max_{a\le h}(R(a)-a(N-l))\). The deficit cannot exceed \(\rho\) and taking \(l=N\) achieves equality.

### Conditional deployment bound

Suppose a slate contains a passes and b failures, drawn independently and uniformly without replacement within grade. For positive a,b its success probability is

\[
U_{a,b}(r)=\frac{\sum_{i=1}^P\binom{P-i}{a-1}\binom{r_i}{b}}
{\binom Pa\binom Nb}.
\]

The numerator counts choices by the best selected pass. Equivalently it is a weighted comparison matrix with independent best-rank distributions

\[
u_i=\binom{P-i}{a-1}/\binom Pa,\qquad
v_j=\binom{N-j}{b-1}/\binom Nb.
\]

Both weight vectors are nonincreasing. Expand each into indicators of prefixes using successive differences, with a trailing zero. The rectangle identity gives

\[
\boxed{U_{a,b}(A)-U_{a,b}(B)\ \ge\ -u_1v_1\rho
= -\frac{ab}{PN}\rho.}
\]

The coefficient is sharp. Give B one more win solely at the comparison of the best pass with the best failure by reversing the two leading opposite-grade candidates. For homogeneous slates the gap is zero. For an unknown composition average the bound under its law, or maximize ab over its support. Under uniform K-subsets \(E[ab]=PN\,\alpha_K\), recovering Section 1.

**Implications.**

* Nonnegative R differences, also called weak majorization of the win vectors, protect the ordering against every distribution of a,b, at every K. They also protect against any mixture of independent nonincreasing best-rank laws, including uniform within-grade draws with replacement under strict original scores. For this broader class the condition is necessary as well, since each prefix rectangle can be tested with uniform prefix weights.
* For ordinary uniform sampling within grade the exact necessary and sufficient test under arbitrary changes of composition is to check the individual \(U_{a,b}\) contrasts on its support. The prefix certificate can be conservative. Words 1000110 and 0110001 have win vectors \((4,1,1),(3,3,0)\). A trails at h=2 but dominates at every ordinary conditional composition.
* For multiple prompts and a specified shift, weight the conditional contrasts or their lower bounds by the new prompt law. A separate bound on each prompt survives arbitrary prompt reweighting. The aggregate H test from Section 1 alone need not survive a change of composition.

## 3. One extra integer can resolve a decision

A lab with complete within-prompt AUC and limited additional logging can retain **prefix totals of the strongest passes** at selected ranks. Sparse reporting has a sharp ambiguity calculation. It assumes strict rankings, integer wins and exact promptwise totals. It reduces disclosure, and requires no new model calls if scores already exist. It does not infer top-pass identities from a single observed matching.

Let adjacent reported knots give \(R(i),R(j)\), including 0 and P as mandatory endpoints. Set \(w=j-i\), \(s=R(j)-R(i)=wq+r\), \(0\le r<w\). At \(h=i+d\) the **smallest** possible cumulative count is

\[
L(h)=R(i)+dq+\min(d,r).
\]

Equalize the w nonincreasing integer counts, placing the larger ones first. This minimizes every prefix simultaneously. The **largest** possible value is

\[
U(h)=R(i)+\min(dM,\ s-(w-d)m),
\]

where M is the floor of the previous interval's mean, or N at the left boundary, and m is the ceiling of the next interval's mean, or zero at the right boundary. Indeed every current count must lie between these two limits. Equalize the other intervals, then allocate excess over m to the earliest positions up to M. Feasibility of the reports guarantees compatibility of neighboring equalized intervals. Every nonincreasing win vector is realizable by placing each pass with exactly its specified number of failures below it.

Consequently \(\max_h(U_B(h)-L_A(h))\) is the sharp worst-case \(\rho\) consistent with the logged anchors. A maximizing h identifies a useful place to request more resolution. Refining the reported knots cannot increase this bound. This resembles the complete-grid envelope in [identified.md](identified.md) but conditions on local cumulative measurements and protects against composition changes.

**Example.** On an 8+8 list let A have 58 and B have 48 pair wins. AUC alone permits the words 1101111110000000 and 1111110000000011. At K=4 the deployment gap is \(-111/1820\). With one pass and eight failures it is \(-1/2\). Now learn just that B's top two passes have 14 wins in total. The lower envelope for A is \(8,16,23,30,37,44,51,58\). B has at most eight on its first pass, 14 at the second, and at most seven per pass thereafter. Thus every compatible A dominates every compatible B at **all** budgets and under **every** composition mixture. No anchor from A is needed.

**Exact utility bounds when dominance is inconclusive.** The equalized vector minimizes every conditional success numerator. Each summand has decreasing weight in i and increasing discrete marginal gain in the number of wins. Transferring one win from a larger early entry to a smaller late entry can only reduce this sum. For a maximum choose an integer separating level between adjacent intervals, starting with N and ending at zero. For fixed successive levels M and m, all counts in that interval lie in \([m,M]\). Concentrate the excess above m as early as possible by reversing those transfers. Optimize over nonincreasing separator levels by dynamic programming, retaining the largest total for each current level. Every valid vector admits separators. This gives sharp bounds in \(O(P(N+1)^2)\) elementary operations per composition. The same calculation works for any **fixed nonnegative mixture** of these conditional numerators with their normalization factors. For an entirely unknown mixture, take the least favorable composition after computing bounds at each. The reference implementation in the synthetic checks includes envelopes and the conditional dynamic program.

## 4. A single reversal persists under a fixed odds tilt

On one strict prompt, suppose \(r_i^A-r_i^B\) has just one sign change, from negative for the strongest passes to positive farther down. All negative entries of \(W^A-W^B\) then have **both** indices smaller than all its positive entries. Indeed a negative cell in row i has \(j\le N-r_i^A\), while a later positive cell in row h has \(j'>N-r_h^A\ge N-r_i^A\).

Give each K-subset weight proportional to \(\lambda^a\) for its number a of passing slots, using the same \(\lambda>0\) at all K. This changes the odds of seeing a pass while keeping the within-grade choices uniform. Uniform sampling has \(\lambda=1\). If A leads on AUC, it starts ahead at K=2 and reverses **exactly once** for every fixed tilt. The switch location may depend on the tilt. If A is already behind at K=2 it can never win later. Reverse signs for the opposite shape.

**Proof.** Ignoring a positive common factor, cell \((i,j)\) contributes its signed difference times the coefficient of \(z^{K-2}\) in

\[
(1+\lambda z)^{P-i}(1+z)^{N-j}.
\]

Condition on the highest selected pass and failure. Every negative cell's polynomial is the polynomial of any positive cell times extra positive linear factors. Coefficients u of such a product are log-concave with contiguous support. To see this by induction, convolve with \((1,c)\). For \(v_t=u_t+cu_{t-1}\), the expression \(v_t^2-v_{t-1}v_{t+1}\) has the old nonnegative log-concavity differences at t and t−1 as constant and quadratic coefficients and \(u_tu_{t-1}-u_{t-2}u_{t+1}\ge0\) as linear coefficient. Thus \(v_t/u_t=1+cu_{t-1}/u_t\) increases weakly on the old support. Multiplying additional factors preserves the ordering. Sum the cross-product inequalities over all negative–positive cell pairs. The total negative mass relative to the positive mass can only increase with K. The negative polynomials also have strictly larger degrees, guaranteeing a final negative sign before any terminal zeros. The analogous fixed-composition argument uses the two binomial weights separately. Once A loses at a,b it cannot win at any \(a'\ge a,b'\ge b\).

**Why the shape matters.** Compare 10110010100 against 01111000001. A strictly wins every uniform K from 2 through 11. At K=3 the successful-subset count differences for one pass and two failures, and for two passes and one failure, are −1 and +2. The reweighted gap has sign \(\operatorname{sign}(-\lambda+2\lambda^2)\). At \(\lambda<1/2\) the K=3 winner reverses while the K=2 sign stays fixed.

## 5. Limits of transfer

**Raw ties.** Section 1 uses integrated profiles without change. For the composition calculation average the within-grade rank matrix W over uniform strict tie refinements. For a tied block of u passes and v failures, the entry for the i-th pass and j-th failure inside it is the probability of at least i passes in the first i+j−1 positions of a random block order, a hypergeometric tail. Independent selection of the two grade subsets has the same best-rank weights in every refinement. The rectangle bound therefore holds with the **two-dimensional** maximum prefix deficit of these averaged matrices. The one-dimensional equivalence to H and the integer anchor decoder require strict orders.

An all-tied 2+2 list and two successive mixed 1+1 tie blocks both have profile \(1/2\) at every rank. With two passes and one failure their success probabilities are \(2/3\) and \(3/4\). Thus even the entire uniform curve need not identify performance under composition change.

**Prompt averaging.** The same problem occurs without any ties. Average two strict prompts. Give A the words 1100 and 0011 and B the words 1010 and 0101. Both average rank profiles are constantly \(1/2\). Conditional on one pass and two failures A leads by \(1/4\). Conditional on two passes and one failure A trails by \(1/4\). Use per-prompt certificates or average the comparison matrices under a common fixed composition design.

**Changes within grade.** Concentrating on particular response identities can overturn even the strict majorization certificate. A's win vector \((2,1)\) dominates B's \((2,0)\), yet the weaker pass for A can be the strongest for B. Pairing it with A's highest failure gives B the win. To protect against arbitrary weighting over the same labeled subsets at all K including two, the necessary and sufficient condition is pointwise dominance of the **identity-aligned** pass–failure credits. Necessity tests each pair alone. For sufficiency a passing strict winner under B still beats every failure under A. For a mixed tie, every B-top pass weakly beats all failures under A and strictly beats each lower failure. Either A has a pure passing top, or at least those passes and at most the originally top failures form the mixed top. Unseen responses with unrestricted scores carry no such guarantee.

These are finite-population statements. A fitted sign pattern on sampled prompts needs separate uncertainty assessment before extrapolation. No empirical outcome was consulted in constructing the examples or proofs.

Run `python3 -B -m unittest rank2.test_crossing_theory -v` for small exhaustive and constructive checks. They verify the Pascal identities and sign bound, both deficit identities, conditional grade mixtures, fixed odds tilts, tie integration, exact anchor bounds and the main counterexamples.
