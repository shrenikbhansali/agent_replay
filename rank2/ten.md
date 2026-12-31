# Certifying the best finite reporting grid

With the pass rate $F_1$ supplied exactly, **ten additional budgets at width 32 and eleven at width 64 are necessary and sufficient** for uniform error at most $0.05$ percentage points when displayed accuracies can err by $0.005$ percentage points. The verification is global over all placements of each size. The [certificates](evidence/reporting/) establish that each listed placement is unique. Only the displayed radii are rounded here.

| Width | Reports beyond $F_1$ | Optimal budgets | Worst $K$ | Minimax error in percentage points | Certified boxes |
|---:|---:|---|---:|---:|---:|
| 32 | 5 | 2, 5, 10, 20, 30 | 32 | 1.581762727 | 70 |
| 32 | 9 | 2, 3, 5, 7, 10, 16, 21, 28, 32 | 4 | 0.053710261 | 247 |
| 32 | 10 | 2, 3, 4, 6, 9, 13, 18, 24, 29, 32 | 7 | 0.022236818 | 34 |
| 64 | 10 | 2, 3, 5, 7, 12, 19, 29, 42, 54, 63 | 9 | 0.050427039 | 497 |
| 64 | 11 | 2, 3, 4, 7, 9, 15, 22, 32, 44, 56, 63 | 5 | 0.030804858 | 1,582 |

At width 64 the ten-site certificate covers all $\binom{63}{10}=127{,}805{,}525{,}001$ choices. The eleven-site search improves the earlier local exchange placement, whose certified error was $0.031074107$ percentage points. At the other four sizes the placement from the local search was already optimal. The [right-inverse bound](width.py) ruled out nine arbitrary exact linear measurements at width 64. The sharper count here concerns noisy measurements of individual budget accuracies.

## Model and reduction

Rank $T$ candidates by score on each prompt, with uniform averaging inside tie blocks or a fixed tie order. For the mean grade profile $x\in[0,1]^T$ in **reverse** rank order, write $w_{k,j}=\binom{j}{k-1}/\binom{T}{k}$ for $j=0,\ldots,T-1$. Then $F_k=w_kx$ is expected success of the top scorer in a uniform $k$-subset without replacement. Use one common prompt law for all budgets. Let $S$ be $m$ distinct report budgets among $2,\ldots,T$, with additional free exact observation $F_1$. Write $D=\{1\}\cup S$.

The fixed-grid minimax radius for predicting $F_k$ at display tolerance $e$ is

$$
 r_e(k,S)=\max\{w_k z:\ \|z\|_\infty\le1/2,\ w_1z=0,\ |w_sz|\le e\ (s\in S)\}
 =\min_c\left(\tfrac12\|w_k-\sum_{s\in D}c_sw_s\|_1+e\sum_{s\in S}|c_s|\right).
$$

The equality follows by LP duality. An upper predictor is $1/2+\sum_s c_s(\widehat F_s-1/2)$. For the lower bound, $x^\pm=1/2\pm z$ give the same all-half transcript with suitable bounded errors. For literal rounding to a grid of step $2e$ containing $1/2$, replace $z$ by $(1-\xi)z$ and let $\xi\downarrow0$ to avoid dependence on tie handling. The exact radius is a supremum. This also proves the lower bound for deterministic adaptive queries by following the all-half path. It excludes a publisher transmitting extra information through an outcome-dependent placement. Average risk under randomized choices is a different criterion.

The lower bound holds at pass rate $1/2$. For even $T$, one can keep exactly $T/2$ successes on every prompt because the vertices of the cube with this fixed sum are binary. Any two fractional coordinates admit opposite small perturbations, and the sum excludes a single fractional coordinate. Strict rankings realize those vertices. Arbitrarily large mixtures are allowed. A particular fixed pass rate away from $1/2$, a fixed finite panel size, constraints on profile shape, or extra published measurements can change the optimal grid.

## Moving a noiseless observation inward

**Lemma.** Fix target $k\notin D$. Replacing one node $s$ by an integer $s'$ strictly between $s$ and $k$, without crossing any other node, cannot increase $r_0(k,S)$. Consequently, among ordered designs separated into a fixed number of nodes on each side of $k$, moving every node weakly inward while preserving its side and order cannot increase the noiseless radius.

**Proof.** The weight matrix $W$ is invertible and totally nonnegative, meaning every minor on increasing row and column indices is nonnegative. Removing the positive row scaling gives $P_{ij}=\binom ji$ on zero-based indices. Write $P=\exp U$ for the upper bidiagonal shift with $U_{i,i+1}=i+1$ and all other entries zero. Every minor of $I+U/n$ is nonnegative since only the ordered matching can contribute. Apply Cauchy–Binet to $(I+U/n)^n$ and take the limit.

Fix $D$ of size $q$. For any row $v$ the minimum of $\|v-\sum_{s\in D} c_sw_s\|_1$ can be attained by interpolating $v$ on $q$ columns $J$ with $\det W_{D,J}>0$. Indeed the minimizers form a nonempty compact polytope by full row rank. At an extreme minimizer, if fewer than $q$ independent residual coordinates vanish, perturb the coefficients in a nonzero direction preserving these zeros. The objective is affine for sufficiently small displacements of either sign. Optimality forces both displacements to be optimal, contradicting extremality.

Write $R_J(v)$ for the residual after interpolation on $J$, a linear map of $v$. Set $\sigma_D(u)=(-1)^{\#\{d\in D:d>u\}}$. For $u\notin D$ and $j\notin J$, a bordered determinant gives
$$
 (R_J(w_u))_j=\frac{\det W_{(D,u),(J,j)}}{\det W_{D,J}}.
$$
Here $u,j$ are appended last in the numerator. Sorting shows that $\sigma_D(u)(R_J(w_u))_j$ has weak sign $(-1)^{\#\{v\in J:v>j\}}$ independent of $u$. This permits zero minors.

Now choose a minimizing $J$ for the **sum** $v=\sum_{u\notin D}\sigma_D(u) w_u$. The same weak signs imply
$$
 \max_{\|z\|_\infty\le1/2,\ W_Dz=0} vz
 =\tfrac12\|R_J(v)\|_1
 =\tfrac12\sum_{u\notin D}\|R_J(w_u)\|_1
 \ge \sum_{u\notin D} r_0(u,S).
$$
The first equality is LP duality. The reverse inequality follows by maximizing each summand separately. Thus a common witness attains all signed maxima. Negate it if needed to maximize $w_kz$. Then $w_uz$ has weak sign $\sigma_D(u)\sigma_D(k)$, the parity of the number of nodes strictly between $u$ and $k$.

Apply the common-witness result to the **new** design $D'=(D\setminus\{s\})\cup\{s'\}$ and choose $z'$ maximizing $w_kz'$. In the old design, take an optimal coefficient vector interpolating $w_k$ on its own minimizing columns. Cramer's rule gives $c_s$ the weak sign $(-1)^{\#\{d\in D:\min(s,k)<d<\max(s,k)\}}$ by replacing row $s$ with row $k$ and sorting. The new design has one more node strictly between $s$ and $k$, so $c_sw_sz'\le0$. Consequently
$$
 r_0(k,S)=\tfrac12\|w_k-\sum_{d\in D}c_dw_d\|_1
 \ \ge\ (w_k-\sum_{d\in D}c_dw_d)z'
 =r_0(k,S')-c_sw_sz'\ge r_0(k,S').
$$
Move the innermost nodes first on each side to obtain the ordered extension. $\square$

**Noise caveat.** The lemma can fail at the actual display tolerance. At $T=15$, $e=1/20000$, predict $K=11$ from every other budget except one. Omitting 6 gives radius $28624961/260988000000$. Moving the observation at 5 to 6, thereby omitting 5, increases it to $34775239/316725500000$. The synthetic tests verify both numbers with exact primal and dual certificates. Our pruning rule uses the lemma only at zero noise.

## One inequality for an entire box

A box is the set of strictly increasing integer tuples with coordinate bounds $a_i\le s_i\le b_i$, both endpoint vectors strictly increasing. With sentinels $b_0=1$ and $a_{m+1}=T+1$, take any $b_i<k<a_{i+1}$. Throughout the box the target is omitted. Its closest ordered grid is
$$
 C=(b_1,\ldots,b_i,a_{i+1},\ldots,a_m).
$$
The lemma gives $r_0(k,S)\ge r_0(k,C)$ for every design in the box. Any centered vector $z^0$ in the cube of radius $1/2$ annihilating the rows at $C$ and 1 provides the common lower bound $R=|w_kz^0|$.

Let $h$ be a second centered vector with $w_1h=0$, $\|h\|_\infty\le1/2$, and $|w_s h|\le e$ for **every** possible position in $\bigcup_i [a_i,b_i]$. Then

$$
 \boxed{\qquad r_e(k,S)\ge |w_k h|+(1-2\|h\|_\infty)R.\qquad}
$$

For each design, add to $h$ its own noiseless extremizer scaled by $1-2\|h\|_\infty$ and signed to align at $k$. The cube and every observation constraint hold. This avoids assuming that a particular witness for the nearest design works for the other designs.

The checker accepts three variants.

* A balanced step $h$ taking $+e$ on the top half and $-e$ on the bottom half, with a zero center for odd $T$, gives $|w_k h|=e[1-(\binom{\lfloor T/2\rfloor}{k}+\binom{\lceil T/2\rceil}{k})/\binom Tk]$.
* An arbitrary integer direction and a positive denominator specify $h$. The checker increases the denominator as needed for the cube and every possible report position.
* A direct witness uses the same check with $R=0$. At a singleton grid this can attain the exact noisy radius.

For the second variant and a threshold $\delta$, search over $p\ge1$ and $u=ph$ with constraints $2\|u\|_\infty\le p-1$, $|w_su|\le pe$, $w_1u=0$. Minimize $p\delta-w_ku$. Any objective below $R$ suffices, since $1-2\|h\|_\infty\ge1/p$ gives $w_kh+(1-2\|h\|_\infty)R\ge (w_ku+R)/p>\delta$. The implementation caps $p$ and can constrain all positions outside the chosen gap to reuse proposals. Both are heuristic restrictions on witness search. They cannot remove a legitimate grid.

## Replay and global optimization

A binary split partitions a box at $s_j\le v$ versus $s_j\ge v+1$. Strict ordering imposes $s_i\le v+i-j$ on earlier positions in the left child and $s_i\ge v+1+i-j$ on later positions in the right child. The initial endpoints are $(2,\ldots,m+1)$ and $(T+1-m,\ldots,T)$. Every internal split is checked and both children must close. The leaf proof consists of the gap, the omitted target, an optional null vector encoding, and an optional auxiliary direction. For the null vector, fix nonpivot entries to signs and solve for the pivot entries with integer determinant scaling. The checker recomputes the null identities and normalizes by twice the maximum absolute entry. No optimal-basis claim is required for this vector.

The search alternates coordinate tightening with bisection. The floating LP and numerical ordering heuristics propose certificates only. The noisy bound need not be monotone under those proposals. Each discarded box gets its own verified inequality. If pruning fails the search splits further, ultimately reaching singleton grids.

For exact optimization the initial exchange grid supplies an upper bound. At an unresolved singleton the exact LP in `shape.py` gives a rational lower witness and an attainable predictor bound for that grid. The final upper certificate comprises the rational coefficient vector for each target on the best grid. The verifier recomputes all errors from the dual formula. Every lower leaf must be at least the largest such upper error. If only the selected singleton attains equality among lower bounds, the optimal placement is unique. The reported lower bound for the other boxes need not be their exact second-best value.

The six synthetic tests include exhaustive tiny comparisons against `shape.py`, a deliberately suboptimal seed, the noise reversal, and altered certificate rejection. The checker uses only the Python standard library. The search uses NumPy and SciPy. From the repository root run

```sh
python3 -B -m unittest rank2.test_ten -v
python3 -B -m rank2.ten_exact --verify rank2/evidence/reporting/optimum_*.json.gz
```

For regeneration write to the directory designated by `RANK_PRIVATE` and use

```sh
python3 -B -m rank2.ten_exact --t 64 --m 10 11 --workers 8 --depth 3
python3 -B -m rank2.ten_exact --t 32 --m 5 9 10 --workers 8 --depth 3
```

The threshold-only version uses `python3 -B -m rank2.ten_search --workers 8 --depth 5` and `python3 -B -m rank2.ten ten_64_10.json.gz`. A threshold witness strictly above $1/2000$ proves that ten noisy sites cannot suffice. Any smaller design could be padded with unused sites, so it fails as well. The threshold and exact-optimization files have different schemas. The exact verifier compares rational numbers through the final equality. Percentage-point displays are only for convenience.
