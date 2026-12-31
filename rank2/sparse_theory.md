# How few scalar edits suffice to preserve every matching total?

**Main findings.** In a balanced strict panel, changing at most one score per prompt cannot change a locally reported grade. With pooled reporting, at most half as many net grade flips as edited scores are possible. The bound is sharp. Two orders can initially make exactly the same deployment choices, then disagree on **every** prompt after one edit per prompt per judge, with a perfectly constant and maximally misleading pairwise lead. For a stronger requirement, both judges can independently realize **every** deployment vector while preserving every indexed total. The largest possible guaranteed lead in that case is $1-3/m$ for $m$ slots per grade, $m\ge4$.

These are finite counterfactuals around a specified score table. They measure what fixed-margin totals leave uncertain. They do not establish that an actual retraining, calibration change or prompt intervention would realize the edits.

## 1. Characterization of one edited score

Rows have known binary grades. Each candidate has a pointwise score. All feasible assignments of $L$ comparison edges with equal degree $L/P$ per pass and $L/N$ per failure are available in a row with $P,N>0$. Assume positive margins and feasible file differences spanning rectangle contrasts as in the [unequal panel note](unequal.md). File choices are independent across rows. Every judge must preserve its own total on every indexed file. The grades, identities, assignment constraints and report weights stay fixed. Each score can vary independently. If the same text must share a score across prompts, the feasible edits may be fewer.

Changing one score affects just one row or column of the pass-by-failure credit matrix. Let $D$ be the matrix of new minus old credits. Constancy of the change across all assignments forces every rectangle difference of $D$ to vanish, by varying one prompt at a time. Therefore, **if there is at least one other candidate of the edited grade, all credits incident to the edited candidate must change by one common amount** $\delta$. This condition is sufficient. The prompt shift is the edited candidate's degree times $\delta$. Preserve the weighted sum of shifts in each reported stratum, or each prompt separately if reported locally.

* With strict keys, possibly including a known tie priority, a nonzero change crosses **every** opposite-grade key, from below all to above all or conversely. The sign is positive for raising a pass or lowering a failure. Any movement crossing no opposite key is invisible and preserves the winning grade.
* With half credit, let the changed raw score go from $a$ to $b\ne a$. A full unit requires all opposite scores strictly between $a,b$. A half unit requires every opposite score in $\{a,b\}$, including the case where only one endpoint occurs. Zero requires that none are in the closed interval. This follows by considering a single comparison. Three distinct opposite values preclude a nonzero half step.
* If the edited candidate is the **only** member of its grade, all assignments have the same incidence counts for its edges. Any move is permitted at the contrast stage. Its actual shift is the sum of incident credit changes times the common opposite degree. This exception matters for one-reference benchmarks.
* Under any of these rules, all affected credits move in the same weak direction. A zero local shift therefore preserves every individual credit. This fixes the winning grade for strict keys or the exact uniform tie average for ternary comparisons. Use the **same tie convention** in the two tasks. A pass winning ties by priority can move from tied to strictly above a failure without changing their binary credit, yet an integrated deployment grade can move from $1/2$ to one.

For consistent same-grade duplicates, editing one text changes all its occurrences. With half credit and another distinct text of that grade, the same rectangle argument holds and the degree is multiplied by the number of copies. For a slot-dependent tie priority use the actual matrix. Different copies can have different priority relationships.

**Numerical restrictions.** Intersect each candidate's permitted score interval with the old opponents' score levels and intervening open intervals. Keep one representative per nonempty cell including exact levels. This enumerates every possible incident credit pattern and winning grade. Include same-grade levels if charging rank changes. An arbitrary discrete grid can be handled by intersection. In a strict, tie-free upward crossing the infimal displacement is the largest opposite score minus the old score. Equality needs the relevant tie decision. In particular the required displacement is at least the opposite score range. Log this in the actual judge's units. An unrestricted monotone rescaling can compress any finite example into an arbitrarily small interval.

## 2. Sharp sparse interval in a balanced strict stratum

Assume $m\ge2$ passes, $m$ failures, degree one per slot and equal prompt weights. The rule applies after a common rescaling to equal per-slot exposures. In descending order let the binary grade word be $y_1,\ldots,y_{2m}$. The complete set of nontrivial options $(d,\Delta y)$ with unrestricted new scores is
$$
(1-2y_1,\ y_2-y_1),\qquad (2y_{2m}-1,\ y_{2m}-y_1).
$$
Move a member of the leading run down across all opponents or a member of the trailing run up across all opponents. A shift of $+1$ has grade effect zero or $+1$, and similarly for $-1$. Apply numerical, eligible-slot or rank restrictions before using the next result. For a single movably ranked identity the Kendall cost equals its absolute rank displacement. Minimum cost for a full crossing from rank $i$ is the distance to its farthest opposite. This is at least $m$. A cap strictly below $m$ on each edited score's rank displacement precludes every nonzero shift.

For direction $s=\pm1$ define $I_s$ as rows admitting $(s,s)$ and $J_s$ as rows admitting $(-s,0)$. With an edit budget $E$ and initial passing count $T_0$, the possible counts are all integers in $[T_0-M_-,T_0+M_+]$ where
$$
M_s=\min\left\{|I_s|,\ |J_s|,\ \lfloor|I_s\cup J_s|/2\rfloor,\ \lfloor E/2\rfloor\right\}.
$$
Pair positive and negative shifts arbitrarily. Retain only pairs helping the desired direction. Each such pair uses one row of each set, with distinct rows throughout. Conversely selecting $k$ disjoint representatives of each type is possible exactly under the first three constraints by Hall's condition on two demand types. Use the chosen edits and leave all other rows alone. Every intermediate count follows by deleting pairs. The minimum edits for a feasible net change of size $k$ is $2k$. Sum bounds independently within strata if each has its own edit cap. With one shared cap, sum uncapped directional capacities and truncate by $\lfloor E/2\rfloor$.

**A stronger test.** Every desired binary vector is possible in a nonempty even-size stratum with one edit per row iff initially half the rows pass, every leading run has length at least two and every word ends opposite its first grade. Necessity follows by requiring both extreme vectors. To reach all passes every failing row needs a gain and every initially passing row must supply negative neutral shifts. Reverse the roles for all failures. The two requirements force equal counts and both options on every row, as the displayed moves show. For a target with $G$ gains and $D$ losses, pair opposite flips and balance remaining shifts with unchanged-grade rows. Exactly $2\max(G,D)$ edits suffice. In contrast, repeated copies of 011001 are locally ambiguous under unrestricted rotations, yet one-score edits cannot change any pooled grade because all nontrivial shifts have the same sign.

**Unequal or fractional steps.** Enumerate options per row, including doing nothing, and add by dynamic programming on cumulative report shift and optionally edit cost, keeping minimum and maximum utility. Clear rational denominators or store exact fractions. No interval claim follows in general. For strict rows of one composition $P,N\ge2$, with equal weights, the fraction of edited rows yielding net improvement is at most $\max(P,N)/(P+N)$. Each improving edit requires a positive step of at least $L/\max(P,N)$ and each compensator cancels at most $L/\min(P,N)$. Equality is possible in blocks of $(P+N)/\gcd(P,N)$ rows. Use gains on the larger grade and neutral opposite shifts on the smaller grade.

**Integrated ties can exceed one half.** For $m\ge2$ with half credit and uniform tie averaging, a half-step can improve expected grade by at most $m/(m+1)$. If a pass is raised, it can go from below a top failure to tied with at least one failure, or leave an initial top tie in which it already had probability at least $1/(m+1)$. The failure case follows by reversing the change and complementing grades. If $x$ positive full and $z$ positive half steps occur, at least $x+z/2$ negative edits are needed. The gain per edit is thus bounded by
$$
\max\{1/2,\ 2m/[3(m+1)]\}.
$$
Both constructions exist. For the second, take two rows each with a lone top pass tied with all $m$ failures, other passes lower. Raise the tied pass in each. On a third perfectly ranked row lower one pass beneath all failures, leaving the top grade unchanged. The pooled shift is zero. For $m=16$ the gain is $32/51$ per edited row.

## 3. Two extremal constructions

Use strict descending grade words. Each pattern can be repeated as a stratum of two prompts. Distinct slot identities can be assigned arbitrarily within grade. Judges act independently while facing a common file.

### Flat totals at the sharp wrong-over-right margin

| Prompt | Judge A before | Judge B before |
|---|---|---|
| 1 | $1^m0^m$ | $1^2 0^m1^{m-2}$ |
| 2 | $0^2 1^m0^{m-2}$ | $0^m1^m$ |

Initially both deploy grades $(1,0)$. A wins exactly $2m-2$ pairs and B exactly two in **every** file. On prompt 1, promote A's first failure across all passes and demote B's second pass across all failures. On prompt 2, demote A's second failure across all passes and promote B's first pass across all failures. Both judges shift by $(-1,+1)$ across prompts. Every indexed total survives. A now fails both and B passes both, with lead $1-2/m$ for A, sharp since every failure at the top costs a loss and every passing top guarantees a win. Each edit crosses exactly $m$ slots. The Hamming fraction of changed scores is $1/(2m)$ per judge. The construction needs only $m\ge2$.

### Sharp guaranteed lead when both fields permit every vector

For $m\ge4$, again use two prompts.

| Prompt | Judge A before | Judge B before |
|---|---|---|
| 1 | $1^m0^m$ | $1^2 0^{m-1}1^{m-2}0$ |
| 2 | $0^2 1^{m-1}0^{m-2}1$ | $0^m1^m$ |

Both judges meet the stronger test above. The rowwise lead is always at least $m-3$ wins. Thus even with every binary deployment vector independently available to each, the guaranteed lead reaches $1-3/m$, or 81.25 points at $m=16$.

For sharpness, in each originally failing A row the top two failures force two losses. Assign the final pass outside those two to force a third loss. In each originally passing B row assign its last failure outside its first two passes to force a third win. If both restrictions occur on one prompt they can be met simultaneously. Each specified vertex has at least two allowed neighbors, so avoid the other specified vertex on each side and complete the matching. Each requirement occurs on half the rows. The common file therefore limits the lead to $1-3/m$. Under the stronger test a perfectly flat indexed total instead forces a stratum accuracy of $1/2$. Indeed any nonconstant binary matrix with zero rectangle contrasts depends on just one side and its grade word begins and ends alike. Only all-win and all-loss rows remain.

## 4. Sharp bounds at every subset size

Let $\bar F_k$ denote the mean top grade over $R$ prompts and all uniform size-$k$ subsets of each prompt. Work with $T=2m$, $m\ge2$, strict orders, one scalar edit per prompt and an overall limit of $E\le R$ edits. Set $q=\lfloor E/2\rfloor$, and for $2\le k\le T$ define
$$
A_k=\frac kT\left(1-\frac{\binom{m-1}{k-1}}{\binom{T-1}{k-1}}\right),
\qquad
B_k=\frac kT\frac{\binom m{k-1}}{\binom{T-1}{k-1}}.
$$
The sharp absolute change in $\bar F_k$ is at most $q(A_k-B_k)/R$. The sharp probability that the selected grade changes on a common prompt and subset is at most $2q A_k/R$. Each bound is attained simultaneously across all sizes by its own construction.

Indeed, an edited item crossing all opponents changes the chosen grade iff included and the highest remaining member is opposite. The conditional probability of that event is maximized when every opposite ranks above all remaining members of the edited grade, and minimized under the reverse order. Multiplying by inclusion probability gives $A_k,B_k$. The change has the same direction as the file shift, so shifts of opposite signs in a canceling pair yield net change at most $A_k-B_k$. Edits crossing no opponents make no difference.

For signed gain promote one pass from an all-failures-first word, and demote one pass from an all-passes-first word. Both original pair tests are flat and the shifts cancel. For maximal disagreement instead promote a failure on the second word. Now even **the entire pooled deployment curve is unchanged**, yet at full size all edited rows flip. At $k=2$ the signed bound vanishes because the pooled matching average determines the full cross-pair accuracy. At $k=T$ the signed bound returns $q/R$. Size one is fixed by the labels.

## 5. Beyond one score per row

On balanced strict panels let $H$ count changed scalar entries, $C$ changed cross-grade comparisons on the full grids, and $K$ total Kendall inversions of labeled orders. With pooled totals fixed, even allowing **arbitrarily many edits in a prompt**,
$$
H\ge 2\max(G,D),\qquad K\ge C\ge m(G+D)+(m-2)|G-D|.
$$
For the first bound choose a common file pairing the old top failure with the new top pass on every gain row. At least $G$ pair decisions improve, requiring as many declines. Each score participates in only one comparison. Repeat for loss rows. This part needs only the simultaneous availability of the indicated edges.

For the second, a gain row with constant matching shift $d$ has a distinguished changed edge $+1$ from the old to the new top. Averaging over matchings containing it, the sum of changes off its incident row and column is $(m-1)(d-1)$. Over the full grid the sum is $md$, so incident changes total $m-1+d$. The count of changed entries is at least
$$
m-1+d+(m-1)|d-1|\ge m+(m-2)|d-1|.
$$
Negate shifts for losses. Neutral rows cost at least $m|d|$. Sum and use $\sum d=0$. Both bounds are jointly sharp. Opposite flips pair off at cost one edit and $m$ inversions per row, starting with opposite perfectly separated orders. For each leftover flip take $1\,0^m1^{m-1}$ or its complement. Move the leading pass to just after the first $m-1$ failures and place the last failure last, preserving the order of the remaining identities. This realizes $0^{m-1}1^m0$ with two edits, $2(m-1)$ inversions and zero local shift. With the one-score limit the stronger $C\ge2m\max(G,D)$ follows directly.

### Minimum distances for a general strict cut

By the [rotation lemma](theory.md#rotation-lemma) and [circular-run characterization](unequal.md), admissible changes select a circular cut, allowing identities to permute within monochromatic circular runs. Let $T=P+N$. For a cut after $d=i+j$ slots ($i$ passes and $j$ failures), the shift at $L=PN$ is $Pj-Ni$. The minimum changed cross-grade comparisons is $i(N-j)+(P-i)j$. For a move inside the original wrap run use only the necessary one-way transfers. Multiple cuts can represent the same grade word, so minimize over the eligible cuts.

Let the old leading run contain $a$ slots and its same-grade wrap extension $b$ trailing slots ($b=0$ when the ends differ). Suppose the new cut starts in a different circular run of length $r$, leaving $c$ of its members before the cut and $r-c$ after. Minimum score edits and minimum labeled Kendall distance are
$$
H_{\min}=\min\{d,T-d,T-a-b,T-r\},\qquad
K_{\min}=d(T-d)-ab-c(r-c).
$$
Write the old order as $A\,U\,R\,V\,B$, the letters $A,B$ being the two ends of the wrap run. Choose $R_1$ to be the earliest $r-c$ identities of $R$, with $R_2$ the rest. The stable target is $R_1\,V\,A\,B\,U\,R_2$. This undoes precisely the two avoidable inversion rectangles of a literal rotation. The longest preservable subsequence is the largest of $A U R_2$, $R_1 V B$, $A B$, and $R_1 R_2$. No other assignment can preserve a larger subsequence by the same block order constraints. Its complement can be assigned fresh real scores in the gaps. Thus both minima hold simultaneously. If both cuts start in the same circular run, $e$ slots change ends ($e=d$ inside the leading part, $e=T-d$ in the trailing part). Then $H_{\min}=\min(e,T-a-b)$ and $K_{\min}=e(T-a-b)$.

Rank-position Hamming distance is different. For circular run sizes $r_j$, keep every identity whose old and new positions belong to the same circular run. This gives minimum $T-\sum_j[(r_j-d)_++(r_j+d-T)_+]$, attained by arbitrary filling of unassigned positions. The minimizer can differ from the Kendall minimizer.

**Sharp local floor.** Set $g=\gcd(P,N)$. A local top flip requires $g>1$ and a cut after $(i,j)=k(P/g,N/g)$ for $1\le k<g$. Across all starting orders the minimum edits and minimum inversions for a local flip are
$$
\min\{T/g,P,N\},\qquad 2(P/g)(N/g)(g-1).
$$
The first follows from the score formula and the second from the cross-grade count. Both are attained with $1^{P/g}0^N1^{P-P/g}$ cut after $T/g$ slots. For a specific row, there may be no such eligible cut.

## Scope and checks

Classical ingredients are the [constant-assignment characterization](https://arxiv.org/pdf/1405.6096), [source-to-sink equivalence](https://doi.org/10.1007/BF00390104), [Ulam distance as a longest common subsequence deficit](https://epubs.siam.org/doi/10.1137/1.9781611974782.131) and [Kendall distance](https://arxiv.org/abs/1905.02752). [Oyarhoseini, Lin and Karimi](https://arxiv.org/abs/2605.15761) study perturbing matches to change Bradley–Terry leaderboard outputs. The inverse question here fixes every indexed total and changes latent deployment. I found no direct statement of the sparse interval or extremal margins in this targeted search.

[Reference formulas](sparse_theory.py) and [synthetic tests](test_sparse_theory.py) cover strict labeled permutations through six slots, local minima through nine, small pooled action sets, half-credit switches and sharp constructions. Run python3 -B -m unittest rank2.test_sparse_theory. No experiment outcomes or review reports enter these arguments.
