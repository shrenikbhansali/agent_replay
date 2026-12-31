# Can paired audits tell whether evidence makes expansion worthwhile?

Fix a shortlist \(S\), challengers \(B\), and two score arrays \(Q,E\) on the same items and answers. A row has fixed grades \(Y_j\in[0,1]\) and a strict priority in each condition, including deterministic tie resolution. Write \(w_z(C)\) for the winner of \(S\cup C\) under \(z\). Define the row's evidence effect and the population interaction by
\[
d(C)=Y_{w_E(C)}-Y_{w_Q(C)},\qquad
I(C)=\mathbb E[d(C)-d(\varnothing)].
\]
The latter is also expansion under E minus expansion under Q. These are the two crossed changes in the [passage design](../prereg/rank2_helm_design.md). They allow the question-only and evidence judges to prefer different incumbents.

**The distinction that matters is whether grades can be linked to the competition on the same item.** Even exact joint score and grade distributions on every small named menu can leave the sign completely unresolved. With the linkage, every evidence effect is a comparison involving at most two admitted challengers. The results below separate the cost of knowing which answers compete from the cost of grading them.

## 1. Extreme ambiguity despite complete paired score statistics

Give the analyst the complete indexed Q and E score arrays. Additionally, for **each** named \(C\) of size at most \(k\), release the population distribution of the entire vector of raw scores in both conditions and grades on \(S\cup C\), with all names retained. Each record pairs both conditions on the same item. These distributions have no item keys linking grades to the larger score arrays. Also release the distribution of the full *named grade vector* alone.

**Theorem.** For any fixed \(k\ge 2\), there are two finite, equally weighted binary-grade populations giving identical releases, with the same itemwise Q and E rankings and winners on every menu. Both selectors choose the same incumbent on \(S\). Yet \(I(B)\) is arbitrarily close to \(+1\) in one and \(-1\) in the other. These are the limiting extremes under a common incumbent. With **four incumbents, 27 challengers and every pair observed**, the construction below attains \(I(B)=\pm8/13\). The Q and E expansion gains are opposite, each of magnitude \(4/13\). All individual systems have mean grade \(1/2\), and the full menu contains a success on every item.

This strengthens a failure of low-order *means* in [admission.md](admission.md) for a different target. It fixes the actual deployment menu and both judges. It varies the linkage of grades to score rows. The construction does not change pair frequencies as in a schedule intervention.

### Construction

Partition challengers into ordered layers \(1,\ldots,L\), with \(R_t\) cells per layer. Each cell in layer 1 contains one answer. Every other cell contains a pair \(a,b\). Take \(R_L=1\). A random index \(T\) starts the active layers. Earlier layers are empty and every layer from \(T\) onward independently activates a nonempty subset of its cells. The last cell is always active.

Give active answers scores above the shortlist, inactive answers scores below. Earlier active layers beat later ones, with a fixed cell priority within layer. Q and E rank the two members of an active cell in opposite orders, E preferring \(a\) and Q preferring \(b\). The score of each answer depends only on its name, condition and its own activation bit. For instance, assign distinct positive scores to all active positions according to the specified priorities, zero to the highest incumbent and distinct lower scores to other incumbents and inactive answers. On the full menu both selectors choose from the same cell in layer \(T\).

Give every incumbent and layer-1 answer a fair binary grade independent of activations, fixed across the two worlds. In each layer \(t\ge2\), use one sign \(s_t\) to grade every pair in that layer by \(((1+s_t)/2,(1-s_t)/2)\), including inactive pairs. The other world negates all these signs. We want \(s_T=1\) when \(T\ge2\), yet every small release invariant under negation.

For the pair example, in each active layer \(r<L\) choose uniformly among the \(R_r\) singleton subsets and the one full subset. Give this draw a mark \(\xi_r=-1\) for a singleton and \(+1\) for the full subset. Write \(\rho_r=(R_r-1)/(R_r+1)\). For any function \(f\) of **one** named activation bit \(X\) in this layer,
\[
\mathbb E[\xi_r f(X)\mid r\text{ active}]=-\rho_r f(0).
\tag{1}
\]
The singleton containing that bit and the full subset cancel. Set \(p_t=\Pr(T=t)\) proportional to \(1,\rho_1,\rho_1\rho_2,\ldots\), so \(p_t=\rho_{t-1}p_{t-1}\). For \(t\ge2\) use
\[
s_t=
\begin{cases}
+1 & T=t,\\
\xi_{t-1} & T=t-1,\\
\text{independent fair sign} & \text{otherwise}.
\end{cases}
\]

**Why the release agrees.** If a pair queries a grade in layer \(t\), it observes at most one bit in layer \(t-1\). The contribution of \(T=t\) to the signed mass for any observed bit pattern cancels that of \(T=t-1\) by (1). All earlier layers are empty in both cases, and all later draws have the same independent laws. Thus the conditional mean of each observed sign is zero. For two signs this already implies invariance to simultaneous negation, including any dependence between the signs. For the full grade vector without scores, every odd product of distinct signs has expectation zero. Single signs obey (1) with constant \(f\), and products of three or more contain a fair independent sign conditional on \(T\) and all activations. A sign distribution is determined by its product moments, by expanding \(\prod_t(1+x_ts_t)/2\) for each possible sign vector \(x\). This proves every asserted equality of releases.

**Why deployment differs.** Only layer 1 gives the same full answer under both conditions. Else the E winner passes and Q fails in the first world, with the reverse in the second. Shortlist accuracy is \(1/2\), so \(I(B)=\pm(1-p_1)\). Taking \(R=(9,5,3,1)\) uses \(9+2(5+3+1)=27\) challengers. The starting weights are proportional to \(1,4/5,8/15,4/15\), giving \(p_1=5/13\). Every probability is rational, so finite replication gives exact equally weighted tables.

**Higher orders.** In each layer \(r<L\), choose \(k\) distinct possible active counts \(z_1,\ldots,z_k\) between 1 and \(R_r\). Let \(\lambda_i=\prod_{j\ne i}z_j/(z_j-z_i)\) be the Lagrange coefficients evaluating degree-\((k-1)\) polynomials at zero. With \(A=\sum_i|\lambda_i|\), select count \(z_i\) with probability \(|\lambda_i|/A\), activate a uniform subset of that size and set \(\xi_r=-\operatorname{sign}\lambda_i\). Equation (1) now holds with \(\rho_r=1/A\) for functions of up to \(k-1\) bits. Indeed products of \(d\) distinct bits have conditional expectation \(\binom{z_i}{d}/\binom{R_r}{d}\), a polynomial, and these products span the functions. A release seeing a grade in layer \(t\) can see at most \(k-1\) bits in layer \(t-1\). The same cancellation holds. Odd products of three or more observed signs still include a fair independent sign even conditional on the activation bits. For each fixed \(L\), take \(z_i=n^{i-1}\) and \(R_r=n^{k-1}\). As \(n\) grows, \(\lambda_1\to1\) and all others tend to zero, so \(p_1\to1/L\). Taking \(L\) large proves the claim.

Even knowing **every indexed Q payoff** need not fix the sign. Keep this construction but have Q always select the incumbent. Its indexed decisions and grades are identical in both worlds. The E expansion effect remains \(\pm(1-p_1)/2\), and equals the new interaction.

**One practical release.** For a fixed target menu, the curator can attach the sign
\[
\mathbf1\{j=w_E(B)\}-\mathbf1\{j=w_E(\varnothing)\}
-\mathbf1\{j=w_Q(B)\}+\mathbf1\{j=w_Q(\varnothing)\}
\]
to each item–answer grade before discarding item keys. This takes values in \(\{-1,0,1\}\). An incumbent can only lose a win as the menu expands and a challenger can only gain one. The difference of the two nonzero strata's weighted **grade totals**, using the original item weights once per slot, recovers \(I(B)\). This needs the full score linkage at aggregation time and only serves that specified comparison. A reusable release for many possible menus has a different cost.

## 2. A sharp repair using indexed grade differences

Suppose instead a record returns the exact signed grade difference between E's and Q's choices on one specified item and menu. This is a cardinal difference, or win/tie/loss for binary grades. Assume the shortlist difference is already linked for each item. The comparison count below treats each such record as one query. When the two endpoint grades are returned separately, one may need fewer records.

**Two entrants suffice.** On any item and menu, retain only the challengers that win under Q or E. Both winners remain the same because each remains available and removing other answers cannot change a fixed ordering. Thus at most two challengers witness the entire effect. One alone can fail even with all indexed singleton effects. Place two challengers above a common incumbent in both conditions and reverse their order. All singleton differences vanish, but the joint difference can have either sign.

**Exact minimum for all menus.** Per item make a graph on answers, joining the two different winners on each menu with at most two challengers. Contract any already recorded comparison edges, including the shortlist edge. A spanning forest of what remains gives the fewest further comparison records sufficient in the worst case to recover every menu's interaction. Each edge stores its signed difference, so path sums recover all effects. Conversely follow an adaptive algorithm on zero answers. If any possible winner pair is still disconnected, raise all grades of one endpoint's observed component from zero to one. This preserves every reply and changes that menu's effect, including its population average when every other item is unchanged. Thus the forest count is necessary even on binary grades. Sum the counts across items. For several judges the same argument applies to the union graph when all individual effects are required.

**A cheaper single decision.** For one interaction, including a weighted mean over judges sharing grades, write the target as \(\sum_v c_vY_v\) on item–answer vertices. Add weight to the full E and short Q winners and subtract it from the full Q and short E winners. Cancel repeated terms first. On the connected components \(D\) of the *observed* comparison graph define \(c(D)=\sum_{v\in D}c_v\). The exact worst-case absolute estimation radius is
\[
R=\tfrac12\sum_D|c(D)|.
\]
Within each component all grades are known up to one additive constant of range at most one. The all-zero comparison transcript attains this uncertainty independently on every component, even with binary endpoints. For realized consistent replies replace the unit range by one minus the range of reconstructed within-component potentials. This gives the exact conditional interval width after multiplying by \(|c(D)|\) and summing.

With a budget of \(b\) additional comparisons the sharp guaranteed radius is the minimum of \(R\) after adding at most \(b\) available edges. Choosing those edges first suffices, and the zero transcript proves the matching lower bound for adaptive rules under worst-case absolute error. For one judge a full target needs just one further edge per unresolved item. Query the \(b\) heaviest such items. For three equally weighted judges one can compute the optimum for each item at budgets 0, 1, 2 and 3, then allocate globally by a small knapsack. At most six components carry nonzero coefficients after the shortlist comparisons. With two edges, it suffices to test edges between these components and two-edge paths through a common neighbor. A branch incident to only one nonzero component cannot help. Three direct edges always suffice. If individual absolute grade reads are available instead, one read anchors a component. Pick the \(b\) largest \(|c(D)|\), with the same sharp lower bound.

**Scope.** This gives a score-only calculation of which comparisons could matter and an exact census guarantee. It does not predict the observed passage result, establish a psychological mechanism, or address noisy raters. In particular the [HELM assessment](evidence/helm_assessment.json) did not pass its registered information gate. A full score signature may already identify an item in a real archive. The impossibility concerns anonymous pooled statistics and free grades, while the repair assumes identical grades for a given answer across all menus and interventions. If linkage and absolute grades already exist, calculate the intended interaction directly. The new operational question is which links or grade reads must survive when building a cheaper audit.
