# Independent mathematical audit of small-menu admission

## Verdict

I found no counterexample to the stated finite-support, population or sampling theorems of [admission.md](admission.md) under their stated measurement models. The most useful addition for the [coalition study](../prereg/rank2_coalition_v1.md) is a **sharp test conditional on the observed rankings**. It applies directly at \(k=1\), works with very unequal row weights and needs no exchangeability. Weak signs can have a much smaller worst loss than the population bound \(1-k/m\). The relevant inputs are the identities that actually win and when those same identities are masked.

My recommendations are to lead with this fixed-panel question, distinguish exactly measured signs from history used for forecasting, and illustrate what storing more information would buy. The precision and sampling theorems address a separate experiment. I used no archive rows, numerical grades or empirical estimates here.

## 1. A graph criterion for passing every small test

Use strictly positive weights \(p_i\) summing to one and a fixed order per row, after consistent tie-breaking. Ignore rows with no challenger above the incumbent in sums below, retaining the original weights. Write \(A_i\) for the active set, \(w_i\) for its top identity, \(H=\{w_i\}\), \(b_i\) for the incumbent grade and \(Y_{ij}\) for challenger grades. Restrict all these definitions to the actual roster under evaluation.

**Theorem.** Join \(w_i\) to each other member of \(A_i\cap H\) by an undirected edge, ignoring multiplicity. The following are equivalent.

1. For every assignment of real grades in \([0,1]\), \(g(S)\ge0\) on every menu of at most \(k\) challengers implies \(G\ge0\).
2. Every connected component has at most \(k\) vertices.
3. Some partition of \(H\) into blocks of size at most \(k\) gives \(G=\sum_C g(C)\) identically.

**Short proof.** On each active row, exactly one connected component is active and it contains the winner. This gives 2 ⇒ 3 ⇒ 1. For the converse use (1) of the main note. Every sufficiently small signed prefix vector is attainable. By finite-dimensional separation, 1 forces the constant-one vector on nonempty prefixes to be a nonnegative combination \(\sum_S a_S u_S\). Indeed a separating vector would scale to feasible grades passing the tests with \(G<0\). A singleton prefix forces unit total menu weight containing its name, for every name in \(H\). On a row won by \(w\), comparing \(\{w\}\) with the full active prefix shows that no positive-weight menu may contain another active name without \(w\). If that name also belongs to \(H\), equal unit inclusion forces the reverse implication on the positive support. Membership coincides throughout each component, hence its size is at most \(k\).

This necessity holds for freely variable grades and also when the incumbent grades are fixed strictly in the interior. Sufficiency holds for binary grades and all incumbent grades. The necessity proof can fail under a fixed endpoint incumbent or discrete constraints. For example an all-zero incumbent cannot be harmed.

At \(k=1\), the graph must have no edges. This also characterizes exact numerical identification for unrestricted real grades at \(k=1\). Any exact singleton formula needs coefficient one for each global winner by its singleton prefix. If that name ever comes later on another active list, the difference of two consecutive prefix equations requires its coefficient to be zero. Thus it is safe to ignore an identity that **never** wins globally even when it frequently beats the incumbent in isolation. Counting rows with two or more active challengers misses this distinction.

## 2. Sharp weighted loss and why fractional menus help

For nonnegative weights \(a_S\) on nonempty menus through size \(k\), put
\[
d_i=\sum_{S\ni w_i}a_S,\qquad h_i=\sum_{S\cap A_i\ne\emptyset}a_S,\qquad
\Phi(a)=\sum_i p_i\{\max(1,h_i)-\min(1,d_i)\}.
\]
Then for **any** grades
\[
G\ \ge\ \sum_S a_Sg(S)-\Phi(a).
\tag{A}
\]
Moreover, over real grade tables with all tested gains nonnegative,
\[
\boxed{\ \max(-G)=\min_{a\ge0}\Phi(a).\ }
\tag{B}
\]

**Proof.** The row contribution to \(\sum a_Sg(S)-G\), before multiplying by \(p_i\), has winner coefficient \(d_i-1\), other active grade coefficients nonnegative summing to \(h_i-d_i\), and incumbent coefficient \(1-h_i\). Its exact maximum is \((d_i-1)_++h_i-d_i+(1-h_i)_+\), giving (A). The maxima are independently feasible across rows. Dualize the constraints \(g(S)\ge0\) in the bounded feasible LP maximizing \(-G\). The inner maximum is precisely the expression just computed, proving (B). If the only promises are \(g(S)\ge-\eta\), add \(\eta\sum a_S\) to the penalty. Exact numerical equality constraints instead allow signed multipliers and need the full support function as in the main note.

For (B) one may drop all names outside \(H\) from every menu and discard empty menus. This preserves \(d_i\) and never increases \(h_i\). One can also impose \(\sum_{S\ni j}a_S\le1\) for each \(j\in H\). Move excess mass from menus containing \(j\) to those same menus with \(j\) deleted. Every other inclusion total stays fixed, and all hit totals weakly decrease. Thus (B) is a fractional packing LP with row penalties \(\max(1,h_i)-d_i\). These reductions use availability of all smaller menus and a common zero or nonpositive lower bound. They need not optimize (A) with arbitrary observed lower bounds.

* Partition \(H\) into blocks of size at most \(k\) and take unit weights. Then \(d_i=1\) and the penalty is the mean number of **extra active blocks**. The error of this estimator in either direction is bounded by that same penalty since each extra block adds one signed grade difference.
* Allow fractional exact covers, still requiring unit inclusion. The same formula holds. Their optimum can strictly improve on every partition, including when the measured block gains enter the bound.
* For one menu \(K\subseteq H\) of size at most \(k\), the error in either direction is at most the weight of rows with \(w_i\notin K\). Choosing the \(k\) winners of largest total weight minimizes this bound. This can already certify \(G>0\) from one sufficiently positive gain.
* Uniformly sample a single size-\(k\) menu from \(H\) when \(k<|H|\). Then \(h_i\le1\) and \(d_i=k/|H|\). If all these menus pass, the loss is at most the active row mass times \(1-k/|H|\). It vanishes when \(k\ge|H|\).

**Strict example.** Take three equal rows with active lists \((1,2),(2,3),(3,1)\) and \(k=2\). A partition separates at least two edges, so its minimum penalty is \(2/3\). Weight \(1/2\) on each pair gives an exact fractional cover of penalty \(1/2\). This is optimal among exact covers because every pair touches every row, each singleton touches two, and the three unit inclusion equations force total pair weight at most \(3/2\). Weight \(1/3\) on each pair instead gives \(d_i=2/3,h_i=1\) and penalty \(1/3\). This last bound is sharp. On every row take incumbent \(1/3\), winner zero, and second active candidate one. Each singleton gain is \(1/9\), each pair gain zero, and \(G=-1/3\). The best partition lower bound in (A) is \(-5/9\), compared with \(-1/2\) for the half-weight pairs and \(-1/3\) for the third-weight pairs. A binary witness for the same sign-only loss sets only the first incumbent to one, the others to zero, leaving challenger grades unchanged. Pair gains still vanish and singletons are nonnegative.

Here exact numerical reconstruction is possible with signed coefficients, \(G=\sum_{|S|=2}g(S)-\sum_{|S|=1}g(S)\), since each row has only two active challengers. Exact reconstruction and certification from passing signs are genuinely different.

## 3. Fixed incumbent grades, especially the singleton experiment

With \(b_i\) observed, replace the row objective in (B) by
\[
(d_i-1)_++h_i-d_i+(1-h_i)b_i.
\]
Both reductions still hold. After capping inclusion at one, the objective is
\[
\Phi_b(a)=\sum_i p_i\{b_i(1-d_i)+(1-b_i)(h_i-d_i)\}.
\tag{C}
\]
For partitions this charges extra active blocks only where there is room above the incumbent. With binary incumbents only rows where the incumbent fails are charged.

**Endpoint refinement.** Draw directed edges \(j\to w_i\) for \(j\in (A_i\cap H)\setminus\{w_i\}\) only on rows with \(b_i<1\). Let \(U\) be the forward closure of \(\{w_i:b_i>0\}\). All small signs certify \(G\ge0\) for all real challenger grades with these fixed incumbents iff every weakly connected component of the graph induced by \(U\) has size at most \(k\).

To see necessity, (C) must be zero. Winners with any positive incumbent require unit inclusion, and an edge forces every positive-weight menu containing the tail also to include its head since \(h_i=d_i\) there. Unit inclusion propagates forward and equal inclusion forces identical membership within each component. Conversely use just the components of \(U\) as unit-weight menus. Every row with \(b_i>0\) has its winner covered. If \(b_i<1\), hitting any covered name on that row puts the winner in the same block. Both terms in (C) vanish.

**Singleton formula.** For each name define the capacity for loss when selected and for gain when masked,
\[
B_j=\sum_{w_i=j}p_i b_i,\qquad
F_j=\sum_{j\in A_i,\ w_i\ne j}p_i(1-b_i).
\]
For \(k=1\) the worst loss under weak singleton signs with fixed \(b\) is exactly
\[
\sum_{j\in H}\min(B_j,F_j).
\tag{D}
\]
Indeed with singleton weight \(a_j\in[0,1]\), (C) sums \(B_j(1-a_j)+F_j a_j\). With exact feasible singleton gains \(g_j\) the sharp lower endpoint becomes \(\sum_j\max(-B_j,g_j-F_j)\). Each winner contribution must meet both lower bounds. They are attainable simultaneously because, for each name, its weighted challenger grades on winning and masked rows can be filled independently through their continuous intervals. With equally weighted rows and binary incumbent grades, (D) is also attainable by binary challenger grades by matching the indicated counts per name. This last assertion uses equal weights.

In particular, the worst loss under all singleton signs is achieved with **all singleton gains exactly zero**, even conditional on \(b\). With unknown incumbent grades, maximize (D) over \(b\in[0,1]^n\). Equivalently negate the lower endpoint of `calibrated_bounds` in [coalition.py](coalition.py) with a zero singleton vector. This supplies a sharp rank-only stress test on each frozen roster using the existing LP. The formula with actual \(g_j\) and observed \(b_i\) coincides algebraically with `known_base` there. The stressed table describes ambiguity from the coarse reports. Its entries are hypothetical and should never be substituted for historical or assessment grades.

## 4. Other testable conditions, in decreasing order of practical simplicity

**Marginal tests with a short history.** Order the names of \(H\). For each \(j\), let \(D_j\) be the earlier names in this order. On rows where \(j\) is active, record the identity winning from \(D_j\) if any earlier name beats the incumbent. Let \(T_j\subseteq D_j\) retain the at most \(k-1\) most frequent such names by row weight. Let \(\delta_j\) be the total weight of those rows where an earlier challenger wins but its identity was omitted. Then
\[
\left|G-\sum_{j\in H}\{g(T_j\cup\{j\})-g(T_j)\}\right|\le\sum_{j\in H}\delta_j.
\]
Telescope over \(D_j\). Outside the omitted events the short and long marginals agree. On an omitted event, either \(j\) loses the longer comparison, so its true marginal is zero, or it wins both, so the two marginals differ only by two previous grades. Either error is at most one. Thus the displayed small marginals suffice without assuming every other marginal passes. The cost vanishes if the undirected graph joining any two coactive names in \(H\) admits an ordering with at most \(k-1\) earlier neighbors per vertex. This can be checked by repeatedly removing a vertex of degree below \(k\), then reversing the removal order.

**Exact characterization for at most two active challengers per row.** For every assignment of real grades, nonnegative tested marginals through size \(k\) imply \(G\ge0\) iff the undirected graph of Section 1 admits an orientation with outdegree at most \(k-1\). Equivalently every \(U\subseteq H\) spans at most \((k-1)|U|\) edges.

For sufficiency let \(T_j\) be the out-neighbors of \(j\). The basis vector of the marginal for adding \(j\) to \(T_j\) on prefix \(P\) is \(\mathbf1\{j\in P,\ T_j\cap P=\emptyset\}\). Every nonempty prefix contains a winner from \(H\), and its intersection with \(H\) consists of one vertex or one oriented edge. Exactly one marginal vector contributes, giving constant one. More generally any blocker sets of size below \(k\) giving exactly one such contribution on **each** prefix suffice.

Conversely separation as in Section 1 gives a nonnegative combination of marginal vectors equal to one. The singleton prefix of each \(j\in H\) gives unit weight for marginals adding \(j\). For each edge \(\{j,l\}\), the two-element prefix requires that the weight adding \(j\) with \(l\) among its blockers plus the weight adding \(l\) with \(j\) among its blockers be one. Summing over edges internal to \(U\) proves the stated inequality since each unit of weight pays for at most \(k-1\) edges. By Hall's theorem assign each edge to one of \(k-1\) slots at an endpoint and orient away from that endpoint. The condition on vertex subsets implies Hall's condition for every edge subset by taking all its endpoints. The \(k=1\) case requires no edges. At \(k=2\) this permits forests and components with one cycle, including the triangle where the weaker menu signs failed. Necessity here uses genuine two-element prefixes. A later winner preceded by extra active nonwinners can have other blockers.

**Signs split by winning identity.** Suppose every \(g_j(S)\) in the winner-split report of the main note is nonnegative through size \(k\). These signs certify \(G\ge0\) for arbitrary real grades iff each \(j\in H\) admits a set \(T_j\) of at most \(k-1\) other identities hitting every nonempty predecessor set on rows where \(j\) is active. The blockers can include nonwinners. With such sets \(G=\sum_{j\in H}g_j(T_j\cup\{j\})\). Necessity follows by separation on the independent coordinates \(x_{jP}\) in the main note. For each \(j\in H\), a nonnegative combination of \(\mathbf1\{P\cap T=\emptyset\}\) must equal \(\mathbf1\{P=\emptyset\}\). Its weights sum to one at the empty predecessor set, and each positive term must vanish on every nonempty predecessor set. If exact hitting is impossible, the same estimator has error at most the sum over \(j\) of the row mass of unhit nonempty predecessor sets.

## 5. Main proofs and qualifications to preserve in the paper

| Claim | Independent assessment |
| --- | --- |
| Prefix representation, exact rank and algorithm | Telescoping and realizability by backward adjacent differences work including duplicated prefixes. With a fixed endpoint incumbent use **differences** of two nearby challenger tables for exact numerical identification. That argument alone would be invalid for sign implications. The adjoining identity preserves spans by pointwise multiplication \(u_{T\cup j}=u_T+u_j-u_Tu_j\). The pivot order in `admission_coefficients` is valid because each new pivot column vanishes at every earlier pivot. It assumes integer \(k\) and hashable, mutually sortable names. The \(nm\) menu bound applies when identification succeeds. |
| Row thresholds and sharp witnesses | The minimal nonzero upper sum implies all patterns on that set. Each chain visits at most one central pattern. Equality cases of the chain construction give legitimate binary incumbents because nonzero differences are consecutive and alternating. The two-panel unknown-order split proves numerical ambiguity for some panels, without guaranteeing opposite decisions or ambiguity for every prescribed weight vector. Shattering alone does not imply failure for \(G\). |
| Additional information | Winner-specific parity toggles preserve the restricted order when \(j\) occurs, and the unchanged other grades suffice when it is absent. The lower bounds with menu-level histograms need the stated lack of item linkage. Linking grades to global ranks or joining across menus can destroy the witness. In the one-row width example the rank weights are polynomials in rank of degree below \(k\), annihilated by the Thue–Morse construction. The grid rounding guarantee requires a known lattice such as equal weights and binary grades. |
| (2), (3), (6) | The extra absolute-sum term accounts for one common baseline per row. With known baselines centering is necessary. Substitution of the incumbent for inactive ranks preserves the gain for every averaged width. Permutation symmetrization proves sharpness over unrestricted populations and cannot generally be imposed on a particular ranked panel. Substituting an active cap \(d\) for \(m\) preserves a polynomial span, hence exact recovery properties, but arbitrary coordinate errors need transformation. |
| (4), (5) | The optimal variable-incumbent choice is \(b=w_1y\). Dualizing \(By\ge0\) gives the displayed plus sign and half the residual norm. For \(3\le k<m\), \(\binom m{k-1}>m\), so the strict improvement argument works. I checked the falling-factorial truncation, the grid argument including \(d=0\), the Chebyshev lower construction and the degree exceeding \(m\) case via (11)–(12). Constants support the claimed uniform exponent. The fixed-fraction and near-full regimes should be distinguished. |
| (7), (9) | Projection leverage and endpoint values agree with the norm telescoping. The longer-subinterval leverage estimate in (14) is sufficient. The explicit noisy lower profile gives \(w_t z=\epsilon-(k-t)/m\) on the stated interval. For the rate proof, block compression preserves menu availability, and the two hypergeometric truncation errors include the required factor \(d\) for exactly one predecessor. The common slope profile preserves the true marginal promises. These exponent constants are loose for finite forecasts. |
| (8), (10) | The two-profile modulus is for deterministic decisions at bounded error. At the affine threshold the endpoint conventions on \(\lambda\) are necessary. The one-step affinity bound follows since the Bernoulli means lie in \([1/4,3/4]\) and differ by at most \(\epsilon/2\). Iteration conditions on identical past transcripts and uses the same randomized querying kernel. The stated confidence range makes \(\alpha^{1/4}/4>\alpha\). The survival estimator has second moment at most \(1/s\) before averaging. Describe the survival flag as **one sufficient extra bit**. Minimality would need a specified message class. |

## 6. Empirical interpretation and checks

[coalition.py](coalition.py) implements the right fixed order for these arguments. Incumbents precede challengers on score ties, and ties between challengers follow the same historical index order for every restriction. Recompute \(H\), masks and winning identities **after** each historical screening rule, independently on each evaluation panel. A positive `Single` is an average. The all-singleton hypothesis needs the individual signs, and the code's tolerance is \(10^{-10}\), which can be carried in (A). The historical sequential rule tests just one path. None of these observations supplies all marginal comparisons through size \(k>1\). Future score patterns can diagnose exposure on the target panel, while a historical gain cannot be inserted into (A) without a transport assumption or a simultaneous error bound. Binary tied labels, duplicated outputs and constraints across rows can only reduce the feasible real-grade class. The LP may overstate possible harm there.

The earlier [sharp game](sharp_game.md) holds the pair law fixed while varying a distribution over quartets and compares strategies over judges. This problem holds the judge and menu policy fixed, varies feasible grades, and asks what smaller releases imply about the full gain. Neither sharp loss is a bound for the other's empirical estimand. With complete linked grades already in hand, directly evaluating the joint winner is cheaper than reconstructing the same number from many menu means. The realistic contribution is explaining the failure of compressed screens and certifying particular exceptions.

I ran `python3 -B -m rank2.admission` successfully. Separately I checked 45 small synthetic panels with 2–5 identities, both freely varying and fixed incumbents, against a direct LP with one variable per row and grade. The graph tests, weighted penalties and singleton endpoints agreed. I also checked the marginal orientation criterion where at most two names were active. These checks used no empirical inputs. The proofs above are independent of the numerical experiments.
