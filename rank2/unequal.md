# Unequal grade counts in the inverse experiment

**Result.** Within a stratum with equal per-pass and equal per-failure exposures across rows, the exact identified set of passing-top counts is still an integer interval. Every choice of the successful rows of a feasible size works. Three one-dimensional sumsets suffice even with unbalanced rows. Pooling different compositions can leave holes, including the set $\{0,2\}$. If each edge occurs exactly once, a simpler and generally weaker experiment results.

## Observations and units

Retain [the original assumptions](theory.md) of strict latent orders, independent rows, independent file choices by row, binary credits, labeled candidates and exact totals indexed by file. Homogeneous rows contribute a known top grade and need no comparisons. For a mixed row with $P$ passes and $N$ failures, each assignment has $L$ comparisons with constant degrees $L/P$ on passes and $L/N$ on failures. All nonnegative integer assignments with these margins are available. Repeated edges are allowed, even when $L=PN$. Deployment uses the original list.

It suffices that feasible file differences span all rectangle contrasts. [A compressed alternative](stratum_audit.md#2-a-short-proof-of-the-rotation-lemma) can recover the same set of grade words without spanning the rectangle space. At $L=PN$ perturbing the all-ones assignment by any unit rectangle works. For arbitrary positive integer degrees arrange the endpoint copies in a bijection with two specified disjoint pairs and swap them. If repeats are forbidden but the uniform degrees are positive and strictly below full, the same conclusion holds. A regular simple design has two different equal-size neighborhoods and hence a swappable rectangle. Relabeling gives every rectangle. There is no such proper simple design for coprime counts.

For a ranked grade word, label each cut by the following grade $y$ and by
$$
d=(L/N)j-(L/P)i
$$
for $i$ passes and $j$ failures preceding it. Include the empty cut and omit the final cut. By the [rotation lemma](theory.md#rotation-lemma) these pairs $(d,y)$ are exactly the possible constant shifts in every file's win count and corresponding new top grades. The proof uses vanishing rectangle contrasts for differences of two binary credit matrices. A prefix rotation attains each option. The input ranking is one compatible witness, as in a retrospective audit. These calculations do not require every possible file to be enumerated.

* **Local totals.** Keep only $d=0$. Writing $g=\gcd(P,N)$, the only potential cuts are after $k(P/g,N/g)$ passes and failures respectively for $0\le k<g$. The top is ambiguous exactly when both next grades occur there. Coprime counts fix the entire grade word. For lists of 32 this holds for every odd pass count. For a fixed common list length $K$, the same simplification applies when $\gcd(P,K)=1$.
* **Stratified totals.** Impose zero shift separately within each stratum. A stratum with common degrees can be solved by the theorem below. Add its endpoints across strata. Feasibility of a particular vector requires respecting each stratum's bounds.
* **Pooled total.** Impose only $\sum_r w_r d_r=0$ where $w_r=1$ for raw totals or $1/L_r$ for sums of row accuracies. For arbitrary degrees, multiply the row polynomials $\sum_{(d,y)}x^{w_rd}z^y$, clearing rational denominators. The exponents in $[x^0]$ give exactly the attainable counts. Restrict factors to requested grades to test a vector. Thus two ordinary sumsets test whether all rows can simultaneously pass or fail. Other counts can have gaps.

## Stratum theorem

Suppose all rows have the same two step sizes after applying any report weights and scaling by one common factor. Let a failure step be $+p$ and a pass step $-n$, with $p,n$ positive and coprime. Each row then has $(P_r,N_r)=g_r(p,n)$. This includes equal compositions, and also proportional compositions with appropriate lengths. Use these scaled units for every offset below.

Let $A_r,B_r$ be the sets of offsets just before a pass and a failure. Form three ordinary Minkowski sums, so each term contributes one member of its set,
$$
A=\sum_r A_r,\qquad B=\sum_r B_r,\qquad D=\sum_r(A_r\cup B_r).
$$
With $R$ rows and prescribed aggregate shift $d$ (typically zero), the following tests are necessary and sufficient.

| Number $t$ of passing tops | Test |
|---|---|
| $0$ | $d\in B$ |
| $0<t<R$ | $d-tn\in D$ and $d+(R-t)p\in D$ |
| $R$ | $d\in A$ |

Feasible counts form an interval whenever nonempty. Every binary vector of each feasible size occurs. Even the number of cut tuples per vector is identical at fixed $d,t$, including multiplicities of repeated offsets. This last statement concerns cut tuples, with no distributional claim about latent rankings.

**Quick bounds.** Write $D_- = \min D$, $D_+ = \max D$ and $w$ for the narrowest individual row height range. A necessary condition is
$$
R-(D_+-d)/p\le t\le(d-D_-)/n.
$$
For interior sizes it suffices to shrink this interval by $w/p$ on the left and $w/n$ on the right. Indeed, holding all other cuts at minima or maxima and adjusting the narrowest row spans every residue, within $w$ of the respective extreme. Apply the geometry below. At $p=n=1$ every unrestricted single-row height range is filled. The exact tests then recover the balanced bounds, including endpoints since a closed unit-step walk departs downward from every level except its minimum and upward from every level except its maximum.

**Exchangeability.** Let $a_r(x),b_r(x)$ sum $x^d$ over cuts just before passes and failures respectively, counting multiplicity. Summing the one-step changes around the closed walk gives
$$
(1-x^{-n})a_r=(x^p-1)b_r.
$$
Thus $a_r/b_r$ is independent of $r$. In the product choosing one polynomial per row, only the number of chosen $a_r$ matters. Necessity of both interior tests follows by advancing all pass cuts, or all failure cuts, one step.

**Geometry of the unrestricted sum.** Set $M=p+n$. For any sum $E$ of at least two unrestricted row sets, every residue modulo $M$ occurs, since both steps equal $p$ modulo $M$. Each residue is filled from its minimum to maximum in steps of $M$. Indeed, advance one cut and retreat another. This preserves the residue and changes the total height by $0,\pm M$. Such transfers connect all index tuples with the same index sum modulo the gcd of the row lengths. To see this, lift the desired displacements to integers totaling zero using integer multiples of the lengths and then transfer units. To connect the remaining components within a residue, a single row can also jump by $M$ indices at zero height change somewhere on its cycle. A sliding window of $M$ grades averages $p$ passes and changes by at most one, hence some window has exactly $p$. Transfers can bring that row to the start of such a window using a second row. Repeated jumps connect all index sums congruent modulo $M$. This proves the claim.

Write $\ell_E(x),h_E(x)$ for the minimum and maximum in the residue of $x$. The condition $x\ge\ell_E(x)$ persists upon adding either $p$ or $n$, by advancing or retreating one cut respectively. Likewise $x\le h_E(x)$ persists upon subtracting either step magnitude. Combining these two properties gives exact membership.

**Sufficiency for two rows.** The heights $d+p$ and $d-n$ are neighboring levels of the same residue. A connecting path must cross downward between them. This transfer advances a pass and retreats across a failure. The old pass cut and new failure cut have total $d$, giving one top of each grade.

**Induction for $R\ge3$.** By interchanging grades and negating offsets if necessary take $2\le t<R$. Single out one row for a passing top. In the other $r=R-1$ rows let $E$ be their unrestricted sum, $a=t-1$, $b=R-t$ (both positive). At a pass cut of height $v$ in the singled-out row define
$$
l=d-v-an,\qquad u=d-v+bp.
$$
By induction the remaining rows work if $l\ge\ell_E(l)$ and $u\le h_E(u)$. Indeed $u-l=an+bp$, so the persistence properties give the other sides of both membership tests.

Some pass cut meets the lower test. Start at a representation of $d-tn$ and retreat in the singled-out row until immediately after a pass. For each retreated failure, advance another row. The total never increases and its residue stays fixed. The preceding pass starts at a height $v$ with $\ell_E(l)\le l$. Symmetrically, start at $d+bp$ and advance through failures to a pass, retreating another row at each step. This gives some pass cut meeting the upper test.

Assume no cut meets both. In cyclic pass order find a cut satisfying the upper test whose successor fails it. If $k$ failures intervene then $v'=v-n+kp$, $u'=u+n-kp$. Retreating $k+1$ steps from a maximizing tuple shows $h_E(u')\ge h_E(u)-(k+1)p$. Thus $u'-h_E(u')\le u-h_E(u)+M$. Both differences are multiples of $M$, so $u=h_E(u)$. The lower test fails there, yielding
$$
h_E(u)-\ell_E(l)\le an+bp-M\le(r-2)(M-1).
$$
For the remaining rows let $\lambda_j$ denote their individual height ranges, each at least $M-1$ because all residues occur. In maximizing or minimizing with a fixed residue, use the unconstrained extrema in every row except one of smallest range, then adjust that row to the required residue. Hence
$$
h_E(u)-\ell_E(l)\ge\sum_j\lambda_j-2\min_j\lambda_j\ge(r-2)(M-1).
$$
Equality throughout forces a maximizing tuple for $u$ with the adjusting row at its minimum. Retreat that row $k+1$ steps. Its first retreat increases height by $n$ and the rest lose at most $kp$. This attains at least $u'$ in its residue, contradicting failure of the upper test. This proves sufficiency.

**No gaps.** Given two feasible sizes, both unrestricted membership tests hold at each endpoint, even for sizes zero or $R$. For every intermediate size each tested height lies between the corresponding endpoints in increments of $n$ or $p$. Persistence from both sides proves membership. For $R=1$ the interval claim is immediate.

## Limits and variants

* **Extrema alone can fail.** The single rows 1010001 and 0110001 both have $P=3,N=4,L=12$. Their minimum and maximum assignment totals are 5 and 8, from the prefix minimum and maximum by the matching argument on expanded copies. Their locally identified tops are opposite.
* **Pooling can create holes.** Rows 10001 and 11001 have $L=6$ each. Their pass-offset sets are $\{0,3\},\{0,-2\}$, and failure sets $\{-3,-1,1\},\{-4,-1,2\}$. Both tops pass locally. Pooled, both can fail by shifts $1,-1$, but exactly one cannot fail.
* **Every edge exactly once.** This is just one complete grid per row. For distinct slots and specified tops $y_r$, a pooled raw win total $C$ is feasible exactly when
$$
\sum_r N_r y_r\le C\le\sum_r [P_rN_r-P_r(1-y_r)].
$$
The leading item fixes its incident wins or losses. On the remaining rectangle adjacent opposite-grade swaps attain every integer from zero to its area. At a common total length, choosing the $t$ smallest $N_r$ simultaneously minimizes the lower bound and maximizes the upper bound. The [interval property](stratum_audit.md#4-complete-simple-grids-have-an-interval-at-arbitrary-lengths) also holds under raw pooling at arbitrary lengths. In contrast, when all repeated-edge assignments are indexed at $L=PN$, the complete grid is already included. A pooled grid total adds no information there.
* **Full credit matrix.** On every subset the top passes iff some included pass beats all included failures. Thus all subset grades are known even though within-grade order can remain unresolved. For the grade word and every uniform-subset curve alone, the win counts of all passes suffice by placing each after the number of failures it loses to. With a ternary matrix of wins, losses and explicit ties, a mixed top tie consists of all items with no strict opposite-grade loss when both grades have such items. These counts give the fractional top grade. The inverse theorem itself assumes strict orders.
* **Repeated texts.** Collapse identical same-grade copies into single atoms with their multiplicities and one shared score. Assume distinct atom scores and full slot-level design differences. In a circular ranked word, join adjacent same-grade atoms into runs, including across the wrap. Start at a run boundary, recording its offset from the original start. In each run allow any subset of whole atoms to move past the cut, using total multiplicity in the offset. Put the rest first, the intervening runs next, and the moved subset last. This is exact. In the mixed rectangle-difference case of the rotation lemma, a prefix up to commutations suffices. In a row-only difference, all changed passes lie above every failure or below every failure. These two ends form a single circular run whose partition can be changed arbitrarily. The column case is symmetric. Conversely every split is attainable by rotations and within-run permutations. A weight-two leading pass and weight-three trailing pass around three failures can exchange ends with shift $+3$ under $L=15$, absent from ordinary whole-prefix cuts. Use the general sumset recurrence here. The stratum proof assumes free unit steps. Conflicting labels, ties between unlike grades and scores shared across rows require separate constraints.

## Implementation

[unequal.py](unequal.py) accepts binary words or Row objects with per-text copies and an optional length. The default length is $PN$. The functions options, stratum, pooled, extremes, witness and grid_counts implement the corresponding experiments. The stratum recurrence uses three bitsets spanning at most the sum of row ranges plus one. General pooling packs shift and success count together and is intended for smaller panels. Rational row weights can produce very large supports even after common-factor reduction. The witness routine takes a requested grade vector and returns permutations of the original atom indices.

Run `python3 -B -m unittest rank2.test_unequal` from the checkout. [Tests](test_unequal.py) use synthetic orders only. They compare all shift levels and multiplicities on small necklaces, check different lengths and common step sizes, verify labeled duplicate classes by all strict permutations through five atoms, and check grid, weighted and heterogeneous examples.
