# What can small admission tests certify?

Set \(X=[m]\), \(1\le k\le m\). On each item fix the incumbent, candidate grades in \([0,1]\) and a strict judge order, including any fixed priority for tied scores. The order may vary across items and stays fixed as menus change. Write \(g(S)\) for the mean grade change from competing the incumbent with \(S\subseteq X\), and \(G=g(X)\). We have \(g(\varnothing)=0\). A globally fixed champion among the challengers would make \(G\) its singleton effect.

## Main conclusions

* Even if **every named subset** through size \(k\) weakly improves on the incumbent, the sharp loss is \(1-k/m\). Requiring **every marginal addition** through that size to help gives a sharper LP. Yet the worst loss still tends to one for \(k=o(m)\), and vanishes only if \(k/m\to1\).
* With **exact numbers** on every named subset, the worst uncertainty about \(G\) in arbitrary populations decays as \(\exp[-\Theta(k^2/m)]\). At one worst table, *every* local gain and every tested marginal is exactly zero. Two compatible populations require opposite decisions. A known incumbent scorecard and all comparison masks leave the exponential law intact up to constants.
* **Finite support changes the answer.** Given the rankings on \(n\) weighted rows, the exact numbers always determine \(G\) when
  \[
  n<\binom{k+1}{\lfloor(k+1)/2\rfloor}.
  \]
  This is sharp for every \(m>k\), even with equal row weights and binary grades. A rank-only algorithm finds at most \(nm\) small menus whose exact gains suffice. Arbitrarily many *candidate identities* are allowed. Without rankings the sharp sufficient condition replaces \(n\) by \(2n\). Splitting the same signed totals by winner raises the known-order threshold to \(n<2^k\). Exact recovery can be extremely sensitive to rounding for real grades.
* For \(N\) fresh items, one local winner-versus-incumbent grade comparison per item, no absolute scores or cross-menu identities of winners on the same item, the best worst-case decision regret is of order \(\exp[-\Theta((k/m)\min\{k,\log(N+1)\})]\), up to constant factors at fixed confidence. Adding **one retrospective bit** indicating whether that winner survived full competition changes the rate to \(\min\{1,\sqrt{m/(Nk)}\}\). With all scores known before choosing whom to grade, just grade the actual decision. The local experiment isolates the information lost in keeping only local results.

The finite-support theorem and the distinction between passing tests and releasing numbers are the most directly relevant to the [coalition study](../prereg/rank2_coalition_v1.md). The precision and sampling results concern other protocols. They make no distribution-shift claim. All sharp loss and rate statements below concern \(k<m\) unless indicated. Reporting \(G\) itself resolves exact recovery at \(k=m\).

## 1. Exact identification on a finite panel

For item \(i\) with weight \(p_i>0\), let \(a_{i1},\ldots,a_{iL_i}\) be just the challengers **above** the incumbent, best first. Define the active prefixes \(P_{ir}=\{a_{i1},\ldots,a_{ir}\}\) and the signed gains \(z_{ir}\) of those individual candidates relative to this incumbent. Set \(z_{i,L_i+1}=0\). For \(u_S(P)=\mathbf1\{P\cap S\ne\varnothing\}\),
\[
g(S)=\sum_{P\in\mathcal F^+}c_Pu_S(P),\qquad
c_P=\sum_{i,r:P_{ir}=P} p_i(z_{ir}-z_{i,r+1}).
\tag{1}
\]
Here \(\mathcal F^+\) is the set of distinct nonempty active prefixes and \(\mathcal F=\mathcal F^+\cup\{\varnothing\}\). This is telescoping from the first selected rank on each item. It allows arbitrary masking and dependence between grades.

**Exact criterion given rankings.** The full gain is identifiable for every grade assignment from \(\{g(S):1\le |S|\le k\}\) iff the constant-one vector on \(\mathcal F^+\) lies in the span of the corresponding \(u_S\). Equivalently, some multilinear polynomial of degree at most \(k\) in the \(m\) membership bits equals one at \(\varnothing\) and zero at all active prefixes.

Indeed (1) proves sufficiency. Conversely every sufficiently small vector \(c\) is attainable. Pick one occurrence per prefix and set the adjacent difference there to \(c_P/p_i\), all other differences to zero. Sum backwards. For sufficiently small scaling the resulting signed grades fit around an interior incumbent grade such as \(1/2\). Even for fixed endpoint incumbent grades, use differences of two grade tables around challenger grades \(1/2\). Any failure of span therefore gives two tables with identical local gains and different full gains. This necessity uses real grades. For binary grades it remains sufficient, and the sharp row threshold below has a binary witness. For the polynomial formulation use
\[
u_S(P)=1-\prod_{j\in S}(1-\mathbf1_{j\in P}).
\]
By triangular inversion these span all nonconstant monomials through the same degree with zero constant term.

**Row threshold.** Let \(B_h=\binom h{\lfloor h/2\rfloor}\). If \(n<B_{k+1}\) then (1) determines *all* menu values from the small ones. In fact a sufficient condition is that the prefixes shatter no \(k+1\) identities, meaning that on each set of that size some membership pattern is absent.

*Proof.* A failure of full column rank gives a nonzero signed vector \(d\) on \(\mathcal F\) with \(\sum_P d_P=0\) and
\[
H(A)=\sum_{P\supseteq A} d_P=0\quad (|A|\le k).
\]
Take the difference of prefix coefficient vectors, setting \(d_\varnothing\) to balance the sum. A nonzero vector has some nonzero upper sum by descending inclusion-exclusion. Pick a smallest \(T\) with \(H(T)\ne0\), so \(h=|T|\ge k+1\). On this set,
\[
\sum_{P:P\cap T=D}d_P
=\sum_{D\subseteq A\subseteq T}(-1)^{|A|-|D|}H(A)
=(-1)^{h-|D|}H(T)\ne0
\]
for every \(D\subseteq T\). Thus \(T\) is shattered. One item's prefixes trace a chain, meeting at most one of the \(B_h\) middle-layer patterns. So \(n\ge B_h\ge B_{k+1}\). This proves the claim. The same reasoning on the union of two possible panels proves uniqueness even when the rankings are unknown and \(2n<B_{k+1}\).

**Sharp witness.** Put \(h=k+1\) active candidates above the incumbent on every row, with the rest inactive. Partition the Boolean lattice of these \(h\) identities into \(B_h\) symmetric saturated chains. Each has one subset at each rank from \(r\) to \(h-r\). For completeness, start with the one chain at \(h=0\). When adding a coordinate, extend each old chain by its last member with the new bit set, and use the new-bit copies of the remaining members as a second chain whenever nonempty. The endpoint ranks still sum to the new dimension. Each chain contains exactly one central subset.

Extend each chain to a full permutation whose prefixes include it, and use one equally weighted row per chain. On the chain's nonempty assigned prefixes set the adjacent signed difference \(z_{ir}-z_{i,r+1}=(-1)^{r+1}\). Set every other difference to zero. Consecutive assigned differences alternate. Backward sums therefore take values in \(\{0,1\}\) or \(\{0,-1\}\) within each row, realized by binary grades and a suitable binary incumbent. For every \(S\),
\[
B_h g(S)=
\sum_{\emptyset\ne P\subseteq [h]}(-1)^{|P|+1}\mathbf1\{P\cap S\ne\varnothing\}
=\mathbf1\{[h]\subseteq S\}.
\]
Complementing all grades negates this answer with exactly the same rankings. Thus the two full effects are \(\pm1/B_h\), although every local test and marginal is zero. Extra rows with no active candidates preserve ambiguity. For the same binary incumbent grades in both worlds take incumbent zero and challenger grades \(z^+,z^-\), the positive and negative parts. The local reports then agree and the full effects differ by \(1/B_h\). Their common local values need not vanish.

If rankings are unknown, split the \(B_h\) chains between two panels with \(n=\lceil B_h/2\rceil\) equally weighted rows each, negating all gains on the second panel and padding any missing row with zeros. Their difference has the displayed identity scaled by \(1/n\). This reaches the threshold \(2n\ge B_h\). Unknown rankings can make reconstruction computationally harder.

**Choosing small menus before seeing grades.** Set \(D=|\mathcal F^+|\le\sum_i L_i\). Start with an independent basis of the singleton vectors on the prefixes. At degree \(r+1\) retain the basis, add every vector obtained by adjoining a single identity to one of its menus, and eliminate dependent vectors. If \(u_T=\sum_S a_Su_S\), the identity
\[
u_{T\cup\{j\}}=\sum_S a_Su_{S\cup\{j\}}+(1-\sum_Sa_S)u_{\{j\}}
\]
proves this really spans every tested vector through the new degree. Check for the all-ones vector at each stage. A solution expresses \(G\) as a linear combination of at most \(D\) actual menu gains. Arithmetic is polynomial in \(k,m,D\), and the algorithm can stop as soon as only \(G\) is identified. No grades enter the choice. Shattering is necessary for failure and by itself inconclusive. If the same challenger tops every active row then its singleton gives \(G\), even when the remaining prefixes shatter many identities.

Examples of strict sufficient row caps are \(34,125,461,1715\) for \(k=6,8,10,12\). A bound on rows can equally be a bound on the number of distinct active orders covering the prefixes by chains. Uniform random tie-breaking represented by additional orders can increase this count. The theorem assumes the same fixed order is used on every menu for a given row.

**Sensitivity on a known table.** Suppose each gain is known to within \(\epsilon\) with arbitrary errors. For coefficients \(a_S\) on the released menus define the residuals
\[
v_{ir}(a)=\mathbf1\{r=1\}-\sum_{S}a_S\mathbf1\{a_{ir}\text{ wins from }S\}.
\]
Use only active coordinates. With arbitrary real grades including unknown incumbent grades the exact worst-case absolute estimation radius is
\[
\boxed{\min_a\ \epsilon\|a\|_1+
\frac12\sum_i p_i\left(\|v_i(a)\|_1+\left|\sum_r v_{ir}(a)\right|\right).}
\tag{2}
\]
To prove it, take the maximum possible full effect over symmetric gains with \(|g(S)|\le\epsilon\). The all-zero report is compatible with both this and its negative by grade complementation. LP duality yields (2), since the support function of a vector of grades minus one common unknown incumbent grade is half the displayed sum. The linear predictor with those coefficients achieves that bound at every report. With incumbent grades given per item omit the absolute-sum term and center around challenger grades \(1/2\) using the known masks. The same argument applies after centering. Extra shape constraints or grid restrictions can improve these bounds.

Sensitivity can be exponential. Take all nonempty proper prefixes available and no row with all \(m\) candidates active. Release all nonempty proper menus. The identity
\[
G=\sum_{\emptyset\ne S\subsetneq X}(-1)^{m-|S|+1}g(S)
\]
follows by applying inclusion-exclusion to (1). These \(2^m-2\) vectors span by the no-shattering argument, hence form a basis. The noise multiplier \(2^m-2\) is necessary for all sufficiently small \(\epsilon\) on this support. Arbitrary small local reports are attainable by the basis and adjacent differences, including the perturbation aligned with these alternating coefficients.

### A stronger and practical release by winner identity

Keep the same small menus and, in each, split the signed total by **which challenger won**. Write
\[
g_j(S)=E[\mathbf1\{W_S=j\}(Y_j-Y_{\rm base})],\qquad j\in S.
\]
These contributions sum to \(g(S)\). They can be tabulated from the same local grade observations if the winner is logged. They do not require knowing which winners survive the full menu.

With known orders the sharp sufficient bound becomes **\(n<2^k\)** for every \(m>k\). More precisely, for each \(j\), consider just the distinct sets \(P\) of challengers preceding \(j\) on items where \(j\) is active. Let \(x_{jP}\) be the weighted sum of \(j\)'s gains on such items with that particular predecessor set. For \(T\) excluding \(j\),
\[
g_j(T\cup\{j\})=\sum_{P:P\cap T=\emptyset}x_{jP},\qquad G=\sum_j x_{j,\emptyset}.
\]
Thus the tests through size \(k\) span products \(\prod_{t\in T}(1-\mathbf1_{t\in P})\) through degree \(k-1\), including the constant. The exact criterion for real grades is that for every \(j\), the function \(\mathbf1\{P=\emptyset\}\) on its predecessor sets has polynomial degree at most \(k-1\). The same perturbation argument works because the individual challenger grades can be varied independently. In particular identities that never win globally need no estimate.

A failure requires shattering at least \(k\) members by those predecessor sets, by the same minimal-upper-sum proof. That needs at least \(2^k\) distinct sets for a single \(j\), each on a separate item. This proves the bound even with duplicate orders, or when each potential global winner has fewer than \(2^k\) distinct predecessor masks. If the orders are unavailable, \(2n<2^k\) suffices by taking the union of supports.

For sharpness use \(k\) ordinary active challengers and one special \(j\). In one equally weighted row per subset \(P\) of ordinary challengers, put those in \(P\) before \(j\), the others after it, sorting inside each part by a common order. Extra identities can be inactive. Set all gains to zero except \(j\)'s gain \((-1)^{|P|}\), with binary grades and suitable incumbent. For every tested \(j\)-menu at least one ordinary challenger is absent. Toggling it pairs opposite contributions. Thus all released gains vanish and \(G=2^{-k}\). Complement all grades for the opposite effect. As before splitting this witness in half between panels proves sharpness for unknown orders when reporting just these signed totals.

For known rankings one can even keep the whole distribution of local orders and **every observed grade** on each small menu, with no cross-menu linkage. Use incumbent grade zero and all other grades zero except \(j\), whose binary grade is parity of \(P\) in one world and its complement in the other. Whenever \(j\) is present, the unseen toggle preserves the local order, so every local table agrees. Nevertheless \(G\) differs by \(2^{-k}\). Setting the common incumbent and the corresponding ordinary grades to \(1/2\) instead gives opposite full effects with the same local tables. If linked grades for individual items are available, direct evaluation can bypass the obstruction.

### Why named menus differ from a width curve

On a **single row**, all singleton gains determine every other gain given the rankings. Yet if only the mean at each size \(1,\ldots,k\) is released and \(m\ge2^k\), even one binary row and known strict rankings can leave the entire unit range uncertain. Make the first \(2^k\) ranks active. Assign grade one on ranks \(r+1\) where the number of set bits of \(r\) is even. Complement these grades in the other world. The difference polynomial
\[
\sum_{r=0}^{2^k-1}(-1)^{\operatorname{popcount}(r)}x^r
=\prod_{\ell=0}^{k-1}(1-x^{2^\ell})
\]
has a zero of order \(k\) at one. Thus every difference against rank polynomials of degree less than \(k\) vanishes, including the weights in (3). The first grades differ by one. A common binary incumbent works. This is the elementary Thue–Morse moment construction. The example separates keeping menu identities from keeping an entire prefix of the original reporting curve.

Conversely equal-weight binary panels have a precision advantage. Each signed gain or its identity contribution lies on the grid \(\mathbb Z/n\), so absolute errors strictly less than \(1/(2n)\) can be removed before exact reconstruction. The exponential sensitivity example concerns arbitrary real grades.

## 2. What survives with no limit on items?

For rank \(r\) among the challengers, replace the grade by the incumbent's if this challenger is inactive. Let \(y_r\) be the mean of this virtual grade and \(b\) the mean incumbent grade. The uniform average over all size-\(t\) menus is
\[
f_0=0,\qquad f_t=w_ty-b,\qquad
w_t(r)=\frac{\binom{m-r}{t-1}}{\binom mt},\qquad G=f_m=y_1-b.
\tag{3}
\]
Any \(y\in[0,1]^m,b\in[0,1]\) is feasible, with all challengers active and uniformly permuted on each row. Give rank \(r\) a Bernoulli grade of mean \(y_r\) and the incumbent an independent Bernoulli grade of mean \(b\). Now **every** named size-\(t\) menu has gain \(f_t\). Thus all upper bounds derived only from averages below are sharp over arbitrary populations, even when every named subset is checked. Correlations of ranks and identities in a particular finite panel can give much tighter bounds as above.

Write \(z=y-b\mathbf1\) and \(C=\{z:\operatorname{osc}(z,0)\le1\}\), with osc the maximum minus minimum of the entries including zero. This is exactly the feasible set when \(b\) is unknown. The rank weights \(w_t\) are the same ones as in [the reporting problem](design_theory.md). Here the widths are restricted to a prefix and the estimand is the endpoint, with the option of knowing labels of all small menus. 

### Passing all small tests

If all \(k\)-sets are weakly beneficial then
\[
b\le w_k y\le(k/m)y_1+1-k/m.
\]
At a given \(b\), the sharp loss is \(\min\{b,(m-k)(1-b)/k\}\). Take \(y_1=\max(0,1-m(1-b)/k)\), all other \(y_r=1\). This passes **all sizes through \(k\)**, as \(f_t=1-b-(1-y_1)t/m\) for \(t\ge1\). Maximizing over \(b\) gives \(1-k/m\).

The proposed two-type example is correct. Writing \(s=k/m\), on mass \(1-s\) only a random bad challenger beats a good incumbent. On mass \(s\) every challenger beats a bad incumbent, with one random bad challenger ranked first and all others good. For each named nonempty menu of size \(t\), \(g(S)=s-t/m\). This passes at every size through \(k\). From size one onwards each further addition costs \(1/m\). A small mixture with an always-helpful policy makes all local comparisons to baseline strictly positive when strict signs are desired.

### Passing every marginal test

Require \(g(S\cup\{j\})\ge g(S)\) for all \(j\notin S,\ |S|<k\), including \(S=\varnothing\). To test additions *to* sets of size at most \(k\) use \(k+1\) throughout, capped at \(m\). Averaging a uniform edge between successive layers yields \(0=f_0\le f_1\le\ldots\le f_k\). The permutation construction realizes the converse in worst case. Put \(B_t=w_t-w_{t-1}\) for \(2\le t\le k\). At the worst incumbent value \(b=w_1y\), the exact maximum loss is
\[
L^\uparrow_{m,k}
=\max_{0\le y\le1,\ By\ge0}(w_1-w_m)y
=\tfrac12\min_{\lambda\ge0}\|w_1-w_m+\lambda^\top B\|_1.
\tag{4}
\]
The equality follows from LP duality and the zero sum of the residual vector. For a given \(b\) add \(w_1y\ge b\) and maximize \(b-y_1\). With unrestricted incumbent grades, strictly positive increments give the same supremum by mixing with one uniformly selected good entrant beating a bad incumbent while all other challengers are inactive. This adds a component \(f_t=t/m\).

Equality with \(1-k/m\) holds at \(k=1,2\). For \(k=2\) take \(y_1=y_m=0\), other grades one. Equality is impossible at \(3\le k<m\). It would force \(b=1-k/m,\ y_1=0,\ y_2=\cdots=y_{m-k+1}=1\), and every \(f_1,\ldots,f_k\) zero. Yet
\[
w_{k-1}y\ge 1-(k-1)/m-1/\binom m{k-1}>b.
\]
For \(m=8,k=4\), the exact answer is \(19/56\), attained at \(y=(0,1,1/2,0,0,0,1,3/14)\) with dual \(\lambda=(1,0,5)\). The corresponding all-zero release can hide \(1/3\). Thus knowing only monotonicity can leave more loss than knowing all values.

**Uniform rate.** For absolute constants, with \(s=k/m\),
\[
\boxed{L^\uparrow_{m,k}=\exp\left[-\Theta\left(\frac{s}{\sqrt{1-s}}\right)\right].}
\tag{5}
\]
In particular testing any fixed fraction short of all widths leaves a nonvanishing possible loss, even when every marginal is weakly helpful. The rate for testing all but the final addition is \(\exp[-\Theta(\sqrt m)]\). See [the proofs](admission_rates.md).

### Keeping every numerical value

Let \(W\) stack \(w_1,\ldots,w_k\), and let \(e_1=w_m\). Each released gain may have arbitrary error at most \(\epsilon\). The exact minimax absolute estimation radius, and also the deterministic minimax regret of deciding whether to admit all or retain the incumbent, is
\[
\boxed{ R_\epsilon
=\max_{z\in C,\ \|Wz\|_\infty\le\epsilon} z_1
=\min_c\frac{\|e_1-c^\top W\|_1+|1-\mathbf1^\top c|}{2}
 +\epsilon\|c\|_1 .}
\tag{6}
\]
Use a linear combination of the reported layer averages, then threshold at zero to decide. Duality gives the equality as in (2). For a lower bound the two profiles \(z,-z\) built by (3) have a common report of zero on **every** named menu. For exact reports the hard pair therefore also satisfies true nonnegative gains and nonnegative increments at every tested edge. This last implication requires exactness.

If \(b\) is given, the estimation radius is instead
\[
R_\epsilon^{\rm known}
=\tfrac12\max_{\|v\|_\infty\le1,\ \|Wv\|_\infty\le2\epsilon}v_1
\in[R_\epsilon/2,\min(R_\epsilon,1/2)].
\]
Use profiles \(y=\mathbf1/2\pm v/2\) and center the reports. The hard pair can have identical rankings and identical binary incumbent grades across worlds by coupling the items. At \(b=1/2\) this lower bound also applies to admission regret. At general \(b\) it bounds estimation, and extreme \(b\) can make the decision immediate. With exact reports these symmetric examples hide the distinction even if local results include the individually ranked winner's identity and all local order frequencies, jointly tabulated with winner and incumbent binary grades on each menu. In a uniform permutation the local order is independent of the best absolute rank in the menu. They require withholding the link to global ranks and the ability to join grade observations across menus on each item.

**Exact versus bounded precision.** For \(s=k/m<1\), the proofs give
\[
R_0=\exp[-\Theta(k^2/m)],\qquad
R_\epsilon=\exp[-\Theta(s\min\{k,\log_2(s/\epsilon)\})]\quad(0<\epsilon\le s/2).
\tag{7}
\]
In fact \(R_\epsilon=1-s+\epsilon\) for \((k-1)/(2m)\le\epsilon\le s\), then \(R_\epsilon=1\). Use the width-\(k\) report alone for the upper bound, and \(z_1=1-s+\epsilon,\ z_{r>1}=-s+\epsilon\) for the lower. For \(\epsilon\ge s\) take \(z=e_1\). When \(k^2\le m/2\), even \(R_0^{\rm known}=1/2\) exactly. At \(k=m-1\), \(R_0=1/B_m\).

**Using the number of active candidates.** Suppose the fraction of items with exactly \(\ell\) active candidates is \(p_\ell\). Replace \(C\) in (6) by the weighted sum \(\sum_\ell p_\ell C_\ell\), where \(C_\ell\) has its last \(m-\ell\) coordinates zero. Each \(C_\ell\) restricts the leading \(\ell\) coordinates to oscillation at most one including zero. Replace the residual penalty for \(v=e_1-c^\top W\) by
\[
\tfrac12\sum_\ell p_\ell\bigg(\sum_{j\le\ell}|v_j|+\Big|\sum_{j\le\ell}v_j\Big|\bigg).
\]
This is sharp given only these counts by conditioning (3) on \(\ell\). It is an upper bound with given masks. If only a cap \(d\) on active counts is given, use \(C_d\). With exact reports, \(k<d\), the resulting radius is exactly (6) with \(m\) replaced by \(d\), since both sets of weights on the first \(d\) ranks span the same degree-\(<k\) polynomials there. At \(k\ge d\) recovery is exact. Applying this substitution to noisy reports without transforming errors would generally be invalid.

### Decision with noisy numerical gains and a promise

For any of the convex sets \(K=C\), \(C\cap\{(Wz)_t\ge0\}\) or \(C\cap\{0\le (Wz)_1\le\cdots\le(Wz)_k\}\), impose the corresponding promise on the *true* named gains. Define
\[
A_\epsilon(K)=\max_{\substack{z^\pm\in K\\ \|W(z^+-z^-)\|_\infty\le2\epsilon}}
       \min(z^+_1,-z^-_1).
\tag{8}
\]
Here and below regret is the loss relative to the better of retaining the incumbent and admitting all. The LP is exactly the deterministic worst-case regret under bounded error. A pair attaining it has a common midpoint report by (3). Conversely no single report allows both opposite regrets larger than this value. For \(K=C\) it equals \(R_\epsilon\). At \(\epsilon=0\) all three equal \(R_0\).

There is a single affine decision rule. Let \(h_K\) denote the support function. By LP duality (8) equals
\[
\min_{0\le\lambda\le1,c}\{
\underbrace{h_K(\lambda e_1-c^\top W)}_{a}
+\underbrace{h_K(c^\top W-(1-\lambda)e_1)}_{b'}
+2\epsilon\|c\|_1\}.
\]
For minimizing coefficients admit if the estimated \(c^\top Wz\) exceeds \(\lambda A_\epsilon-a-\epsilon\|c\|_1\). At equality admit if \(\lambda=0\), retain if \(\lambda=1\), and either otherwise. Indeed the threshold also equals \(b'-(1-\lambda)A_\epsilon+\epsilon\|c\|_1\). If the scalar error is at most \(\epsilon\|c\|_1\), the two support inequalities guarantee regret at most \(A_\epsilon\).

For the strongest monotone promise \(K^\uparrow\) the matching exponent is
\[
\boxed{ A_\epsilon(K^\uparrow)=
\exp\!\left[-\Theta\left(
\frac{s}{\sqrt{1-s}}+
s\min\{k,[\log_2(s/\epsilon)]_+\}\right)\right].}
\tag{9}
\]
Interpret the logarithm as infinite at exact precision. This compares two restrictions often conflated in a local audit. For \(k\approx m/2\), signs alone leave constant possible loss. Exact values leave exponentially little. Preserving only polynomial precision can protect to polynomial accuracy there. For \(k=m^{2/3}\), polynomial precision can still be compatible with nearly maximal opposite regrets despite true monotone local gains. The proofs give explicit constructions.

## 3. A local observation experiment and a minimal extra signal

Consider independent fresh items from one law. Before seeing the current item, select a named menu of size at most \(k\), possibly using all previous observations. Observe the incumbent and local winner grades, local ranking and identities. No global rank, absolute scores, predictive features, extra grades, or repeated measurements on the same item are available. Let \(Q_\alpha(N,K)\) be the smallest regret guaranteed with probability at least \(1-\alpha\) uniformly over the corresponding population class. For \(0<\alpha\le1/8\), \(h=\sqrt{\log(1/\alpha)/N}\),
\[
\boxed{\tfrac18 A_h(K)\ \le Q_\alpha(N,K)\ \le 2A_h(K).}
\tag{10}
\]

*Upper bound.* Use the affine rule at \(\epsilon=\sqrt{2\log(2/\alpha)/N}\le2h\). For nonzero coefficients, draw a size with probability \(|c_t|/\|c\|_1\) and a uniform menu of that size. The winner-minus-incumbent grade multiplied by \(\operatorname{sign}(c_t)\|c\|_1\) estimates \(c^\top Wz\) without bias. Hoeffding bounds the error of its \(N\)-item average by \(\epsilon\|c\|_1\) at the required probability. Zero coefficients give a constant decision. Scaling both profiles towards zero in (8) gives \(A_{2h}\le2A_h\).

*Lower bound.* Take the pair in (8) at \(\epsilon=\min(1,h/2)\). In both worlds use uniform independent rankings, all active, fair independent incumbent grade, and independent Bernoulli rank grades with means \(1/2+z^\pm_r/4\). The promises are preserved and opposite regrets are at least \(A_\epsilon/4\). For each fixed menu of size \(t\), conditional on the local order the winner is Bernoulli with mean \(1/2+w_tz^\pm/4\), in \([1/4,3/4]\). The probability difference is at most \(\epsilon/2\). Hence the affinity \(\sum\sqrt{pq}\) of the one-step laws is at least \(1-\epsilon^2/4\) by bounding squared differences of square roots. Integrating the last observation first iterates this bound for any adaptive protocol. The equal-prior testing error is at least one quarter the squared affinity by Cauchy–Schwarz. Thus it is at least \(e^{-N\epsilon^2}/4\ge\alpha^{1/4}/4>\alpha\). Finally \(A_\epsilon\ge A_h/2\) by scaling, since the LP saturates at \(\epsilon=1\).

In the unrestricted case this also gives expected absolute estimation and expected decision regret of order \(R_{1/\sqrt N}\). The upper bound uses (6) and mean absolute sampling error at most \(\|c\|_1/\sqrt N\), the lower uses (10) at constant confidence. By (7) it has the exponential rate in the introduction. Replacing \(\log(s\sqrt N)\) by \(\tfrac12\log N\) changes the exponent by at most \(s\log(1/s)\), a bounded constant. In this local experiment even infinitely many samples can leave an identification floor.

### Record whether the local winner survives

Suppose that *after* choosing and grading a menu the logger can also record the bit \(I_S=\mathbf1\{W_S=W_X\}\) for the incumbent-inclusive winners. This can require additional scoring but no additional grade if the comparison is already available. Then
\[
a(S)=E[I_S(Y_{W_S}-Y_{\rm base})]
=\sum_{j\in S}E[\mathbf1\{W_X=j\}(Y_j-Y_{\rm base})].
\]
This identity uses only consistency of the choice order. Thus \(\lceil m/k\rceil\) disjoint blocks suffice to recover \(G\) from aggregate signed surviving gains, and every worst-case design of this kind must cover all identities. With one missed challenger make it always win and vary just its grade. Even adaptive exact queries along a zero transcript have this obstruction. Survival frequencies alone do not achieve this, since the low-order numerical hard pairs share the entire score law.

Under the fresh-item protocol use uniform size \(k\) menus and average \(I_S(Y_{W_S}-Y_{\rm base})/s\). The expectation is \(G\), the variance at most \(1/(Ns)\) for the average. At fixed confidence this gives minimax rate \(\min(1,1/\sqrt{Ns})\) for estimation and decision. For necessity place one uniform random challenger at the top on every item, with Bernoulli grade mean \(1/2\pm c\min(1,1/\sqrt{Ns})\). Use fair independent grades everywhere else. A menu contains this identity with probability at most \(s\). Even revealing its identity after the query gives per-item affinity at least \(1-O(c^2/N)\). The same testing argument with small constant \(c\) proves the lower bound. This models a retrospective logger. If the global winner is observable before the menu is chosen, evaluating that winner and the incumbent directly has no such \(1/s\) cost.

### Prior-method cautions

* Equation (1) is a signed instance of the coverage basis in [Chakrabarty and Huang, §1.1](https://arxiv.org/pdf/1205.1587). The VC dimension bound on polynomial interpolation is classical, see [Moran and Rashtchian, Theorem 7](https://drops.dagstuhl.de/storage/00lipics/lipics-vol058-mfcs2016/LIPIcs.MFCS.2016.70/LIPIcs.MFCS.2016.70.pdf). The middle-binomial threshold for shattering by increasing prefixes along coordinates is already [Gey, Lemma 1](https://arxiv.org/pdf/1203.0193). The additional steps here are the active-prefix reduction, realizing the obstruction with actual binary gains at exactly the threshold, and comparing releases by what they reveal about the winner.
* The square-root transition immediately recalls [approximate inclusion-exclusion](https://doi.org/10.1007/BF01271266). Nonnegative coverage is a special case when all active gains coincide and are nonnegative. Signed adjacent differences of arbitrary rank grades can have total absolute mass of order \(m\), so a generic coverage approximation with a mass penalty loses precision here. The slope constraint and decision modulus are separate questions.
* The use of a linear predictor and a compatible two-point witness has precedent in [Polyanskiy, Suresh and Wu on population recovery](https://arxiv.org/abs/1702.05574). Their polling channels and target differ from selecting and observing a single local winner. Treat the LP argument as methodology and check priority separately before any claim of a first rate or first reconstruction theorem.

## Scope and checks

The support theorem concerns exact arithmetic on an existing finite panel. Estimating its menus with real noise can be expensive and direct joint evaluation often cheaper. The fresh-item result concerns a different observation model. Historical estimates on a shifted population require separate assumptions. These results use elementary LP duality, Boolean-lattice inversion, chain decomposition, orthogonal polynomials and two-point testing. No literature priority is asserted.

Run the small synthetic checks with `python3 -B -m rank2.admission` from the ranking checkout. [Proofs of the rate statements](admission_rates.md) include constants for verification, without optimizing them.
