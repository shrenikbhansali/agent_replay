# Independent audit of the all-file characterization

I found no counterexample to [the characterization](identified.md) under its stated assumptions of strict orders, positive exposure and independent assignment choices across rows. The opposite rotations need just two prompts. At $T=2$ the affine-weight condition is automatic. At $P=1$ or $N=1$ every word has the same circle, so the positive statement reduces to pooled grid wins. With ties, averaging over uniform strict refinements preserves the positive affine-weight claim. The full rotation equivalence and the integer sample thresholds below require strict orders. In particular, rounded averages or fractional ties do not obey the integer argument.

Three points sharpen its interpretation.

* Measuring every other budget makes the hidden gap an integer multiple of a known unit. For $k=8$, **35 rows are necessary and sufficient** for a nonzero gap when both grades have at least two slots. With a single minority slot the threshold is 64.
* Four neighboring budgets give a deterministic interpolation error below 0.024 percentage points at $k=8,T\in\{32,64\}$. This holds for arbitrary grade mixtures and integrated ties.
* For $P,N>1$, the two grid extremal curves can share every file exactly at residues $0,\pm1$ modulo $\operatorname{lcm}(P,N)$. This extends the original divisibility condition.

These are worst-case statements over pairs of arrays. Each pair may have its own observed file table. None establishes the width at a particular table.

## 1. Necessity and size of a hidden budget

Index ranks from the bottom by $j=0,\ldots,T-1$. Let $x_j$ be the signed difference in the number of passing slots at rank $j$ over $R$ rows. Write $U_l$ for mean utility of a uniform $l$-subset. The governing identity is

$$
\sum_{j=0}^{T-1}x_j(1+z)^j
=\sum_{l=1}^T R\binom Tl\,\Delta U_l\, z^{l-1}.
$$

If all other budgets agree, the right side is $m z^{k-1}$. Comparing coefficients after substituting $z=w-1$ forces $x_j=m(-1)^{k-1-j}\binom{k-1}j$ for $j<k$, zero elsewhere, with **integer** $m=x_{k-1}$. Interchange the two worlds to take $m\ge0$. Define

$$
 A=2^{k-3},\qquad B=\binom{k-1}{\lfloor(k-1)/2\rfloor},\qquad D=\min(P,N).
$$

The largest absolute change is $mB$, and the total positive change is $2mA$. Each prompt can supply at most one unit per rank and $D$ units overall. Consequently

$$
 R\ge mB,\qquad RD\ge 2mA,\qquad
 \Delta U_k = \frac{m}{R\binom Tk}.
$$

The first inequality uses only a common list size and binary ranked grades. The second holds with $\sum_i D_i$ on the left for varying grade counts. Thus, even in a heterogeneous panel, $R<184{,}756$ rules out hiding any $k\ge21$. For $R=1043,T=64$, the gap at $k=8$ cannot exceed $6.29\cdot10^{-12}$ in probability units. For $R=320,T=32$ the corresponding bound is $2.68\cdot10^{-9}$. These calculations concern exact measurements of all other budgets on the same arrays, a much stronger observation model than typical deployments.

**If the only additional observation is the pooled grid count, these two inequalities suffice for any $k$.** Put the positive and negative parts of $x$ into two column-sum vectors. Fill both with the same nonnegative integers until each sums to $RP$, using at most $R-|x_j|$ extra at column $j$. The bounds ensure enough capacity. To realize any resulting vector, allocate each column's occurrences consecutively around a cyclic list of $R$ row indices, continuing where the previous column stopped. Each column has at most one occurrence per row and each row receives $P$. Equality at budget 2 forces equal grid counts.

**The extra parity restriction for all indexed files.** Assume $T/\gcd(P,N)$ is even, as it always is for power-of-two $T$ and mixed grades. Compatible words differ by rotations $d_i$. The pooled first rank moment is unchanged, hence $P\sum_i d_i\equiv0\bmod T$ and an even number of rotations have odd length. Only odd rotations can change the number of passes on alternating ranks. All positive coordinates of $x$ have one parity and all negative ones the other. Thus $2mA\le 2D\lfloor R/2\rfloor$.

## 2. Sharp all-file bound

**Theorem.** For $3\le k\le\min(T,64)$, a hidden integer $m>0$ is attainable with

$$
 R_*(m)=\max\left(mB,\;2\left\lceil\frac{mA}{D}\right\rceil\right)
$$

rows, with arbitrary unchanged rows added. This is the minimum if $T/\gcd(P,N)$ is even. For arbitrary $T$, the criterion $R\ge R_*(m)$ is also exact if $R$ is even, $D\le2$, or $k\le20$. Else the general lower bound $\max(mB,\lceil2mA/D\rceil)$ is at most one row smaller. No necessity claim is made in that remaining case.

Accordingly, in the exact regimes the sharp maximum absolute gap is

$$
 \frac{1}{R\binom Tk}
 \min\left(\left\lfloor\frac{R}{B}\right\rfloor,
 \left\lfloor\frac{D\lfloor R/2\rfloor}{A}\right\rfloor\right).
$$

For $k\le20$ the second constraint can bind only for $D=1,2$, since $2A/B<3$ throughout this range. For those counts $2A/D$ is even except at $k=3,D=2$ where $B=2$ dominates. Thus for all $T$ through budget 20 the minimum simplifies to $m\max(B,2A/D)$. For example, at $k=8$ the threshold is 35 or 64 according to the minority count. At $k=4$ the thresholds are 3 and 4 respectively.

### Construction

Use descending ranks on a circle and write $Se_i=e_{i+1}$. Treat the minority as passes by complementation, which can only reverse the sign of the gap. Up to an overall sign, the target difference is $(I-S)a$ where the last $k-1$ positions **before the final rank** have alternating coefficients $m\binom{k-2}j$ for $j=0,\dots,k-2$, and all other entries vanish. In particular $\sum a_i=0$ and $Q(a)=\sum_i\max(a_i,0)=mA$. Realizing this vector by rotated pairs suffices. One rotates the actual labeled rankings, retaining identities, so each indexed file changes in proportion to the grid difference. That total difference vanishes by equality at budget 2.

**Signed steps.** If $\|a\|_\infty\le r$ and $Q(a)\le rD$, apply the common-fill and cyclic allocation argument of §1 to $a$ with $r$ rows on either side and $D$ passes per row. Use $y$ versus $Sy$ on the first batch, $Sy$ versus $y$ on the second. Their aggregate is $(I-S)a$ with $2r$ rows. More generally two words $x,y$ differing by $v$ give a two-row contribution $(I-S^d)v$ at any stride $d$. This works whenever $v$ has equally many $+1$ and $-1$ entries, at most $D$ of each, and other entries zero.

For odd $k$, $\max|a_i|=mB/2$ and $B$ is even, so signed steps suffice. They also suffice whenever $R_*(m)\ge2\|a\|_\infty$, including the single-minority case.

**Two minority slots, even $k$.** Reflect the final $k$ ranks. The target $x=(I-S)a$ changes sign under this reflection. Start with the positive counts $x^+$ in a single column-sum vector. Add the same amount at each member of each mirror pair until the sum is $2R_*(m)$. Each pair has spare capacity $R_*(m)-|x_i|$ on both sides. The sum of these capacities over pairs is $kR_*(m)/2-2mA$, enough for the required $R_*(m)-mA$ because $R_*(m)\ge mA$ and $k\ge4$. Pack the vector into rows with two minority slots each. Comparing each row to its reflection gives the target. Reflection of any two occupied positions is a rotation of the set, swapping the correspondence of the two positions. All occupied positions are in the final $k$ ranks.

**At least three minority slots, even $k=2u+2$.** Center the nonzero antiderivative at index 0, choosing its sign so $a_i=m(-1)^i\binom{2u}{u+i}$ for $|i|\le u$. Put $b=\binom{2u}u$, $c=\binom{2u}{u-1}$, and $\gamma=b-c$. Then $B=b+c$ and $A=2^{2u-1}$. We need to reduce the central peak.

* A two-row contribution can remove $2e_0-e_{-2}-e_2$ from the antiderivative. Apply the stride-two observation to $v=(I-S^{-2})(e_0-e_1)$ and use $(I-S^2)(I-S^{-2})=2I-S^2-S^{-2}$.
* Three rows can remove $h=2e_0-e_{-1}-e_1$. Choose a word $z$ with slots $0,3$ passing and $1,2$ failing. The vector $h+(S^{-1}+S^{-2})z$ has entries in $\{0,1,2\}$ summing to $2D$, so it is a sum of two words. Rotate these by one step and $z$ by minus two. Since $(I-S)(S^{-1}+S^{-2})=S^{-2}-I$, the aggregate difference is exactly $(I-S)h$.

When $Dc\ge A$, write $m\gamma=2j+e$ with $e\in\{0,1\}$. Use $j$ copies of the two-row construction and $e$ of the three-row construction. The residual has maximum absolute value $r=mc-e$, achieved at 0 and its neighbors. Indeed $c-\binom{2u}{u-2}\ge\gamma$, taking a negative lower binomial index as zero. Its positive mass is $mA-2e$, at most $Dr$. For the latter inequality only odd $\gamma$ needs checking, at $k=4,8,16,32,64$ in this range, where $A-2\le D(c-1)$ whenever $D\ge3$ and $Dc\ge A$. Signed steps finish in $2r$ more rows, for exactly $mB$. **This completes the proof through $k=20$.**

### Extension through budget 64

If $Db\le A$, signed steps suffice directly. The remaining range $Dc<A<Db$ for $D\ge3$ consists of six integer pairs $(k,D)$, namely $(22,3),(24,3),(40,4),(42,4),(62,5),(64,5)$. Here $R_*(m)=2r$ is even. For the only odd $B$ on this list, at $k=64$, the mass constraint dominates.

Write $\epsilon=D\bmod 2$. Take $v_i=(-1)^i$ on the interval $[-D-1+\epsilon,D-1+\epsilon]$ except at $-1$, with zeros elsewhere. There are $D$ of each sign. A pair of stride-three rotations thus supplies $(I-S)h$ with $h=(I+S+S^2)v$. The center of $h$ is 2, the neighbors vanish, and every other nonzero coordinate has magnitude one with the sign of $a_i$. Also $Q(h)=D$.

Use $H=mb-r$ copies of this pair. Since $H\le m\gamma/2$ and $2\binom{2u}{u-D-1-\epsilon}\ge\gamma$ in all six cases, subtraction does not reverse any sign. The residual has maximum $mb-2H=r-H\ge mc$ and positive mass $mA-DH\le D(r-H)$. Signed steps with $r-H$ rows of each orientation finish the construction.

[The compressed synthetic certificates](test_identified_audit.py) verify the capacity conditions with integer arithmetic and construct witnesses without enumerating all words or materializing exponentially many rows. For the finite case checks it suffices to test $3\le D<100$, since $A<100c$ for $1\le u\le31$ and $D(c-1)$ is nondecreasing. Run `python3 -B -m unittest rank2.test_identified_audit`.

## 3. Stable interpolation from a few neighboring budgets

For $1\le h\le\min(k-1,T-k)$, define

$$
 \widehat U_k =
 \sum_{j=1}^h(-1)^{j+1}
 \frac{\binom{2h}{h+j}}{\binom{2h}h}(U_{k-j}+U_{k+j}).
$$

For arbitrary binary words, any number of prompts of common length $T$, and uniform tie priorities, the sharp worst-case absolute error of **this estimator** is

$$
 E(T,k,h)=
 \max_{0\le r\le T}
 \frac{\binom r{2h}\binom{T-r}{k-h}}
 {\binom T{2h}\binom{T-2h}{k-h}\binom{2h}h}.
$$

This is unconditional over grade counts. When $P$ is fixed, the bound holds but the maximizing word may be unavailable. If the reported neighbors have absolute errors at most $\eta$, add $(4^h/\binom{2h}h-1)\eta$ by the triangle inequality.

**Proof.** Treat $U_k-\widehat U_k$ as a linear form in the ranked grades. Its first $r$ coefficients sum to its value on the word with a passing prefix of length $r$. The failure probability for that word is the chance the first draws of a uniform permutation avoid the prefix. Applying the centered $2h$-th difference to this probability gives, by inclusion-exclusion, the probability the first $k-h$ draws avoid the prefix and the next $2h$ all lie inside it. Up to a common sign and the normalization $\binom{2h}h$, this is the displayed expression. As a function of $r$ the numerator is unimodal, peaking at $r=\lceil(2hT-k+h)/(k+h)\rceil$ by the successive ratio. The partial sums start and finish at zero. Therefore the total positive coefficient mass and total negative magnitude each equal the peak. A passing prefix at the peak attains the bound. Integrating strict refinements or averaging prompts preserves it.

| $T$, target 8 | Neighbors 7, 9 | Add 6, 10 | Add 5, 11 |
|---|---:|---:|---:|
| 32 | 0.49986 pp | 0.02387 pp | 0.00312 pp |
| 64 | 0.45839 pp | 0.02162 pp | 0.00281 pp |
| Multiplier on neighbor error | 1 | 5/3 | 11/5 |

For $h=2$ the estimate is $\tfrac23(U_7+U_9)-\tfrac16(U_6+U_{10})$. Two arrays agreeing on those four budgets differ at budget 8 by at most twice the exact error bound. The table rounds to five decimal places. There is no need to observe comparison files for this bound. A fixed judge's interpolated utility does not recover the outcomes of an adaptive policy trained with a different slate size.

## 4. When the two grid extrema can share all reports

For $P,N>1$, the **two entire extremal curves** for a fixed integer grid count $C$ can have identical indexed comparison totals iff

$$
 C\equiv 0,\,1,\,-1\pmod{\operatorname{lcm}(P,N)}.
$$

Necessity already holds for attaining both grid endpoints at budget 3. For one minority slot all words have the same circle, so the condition is unnecessary.

**Proof.** At budget 3 the summand $\binom{P-j+w}2$ is strictly discretely convex in the wins $w$. In the relaxed maximization any two interior counts can be improved at one of the transfer endpoints. Strict increasing differences force the sorted allocation across pass positions, up to choices between rows with the same index. The greedy construction is feasible, hence every maximizing array has its counts in this form. The lower endpoint follows by complementing.

At the upper endpoint every row has circle $1^P0^N$, except for one when $r=C\bmod N\ne0$. The exceptional circle is $1^{P-1}0^{N-r}10^r$. At the lower endpoint the exception, if $s=(-C)\bmod P\ne0$, is $0^{N-1}1^{P-s}01^s$. One exception alone cannot match. Matching the two ordered pairs of run lengths gives $(r,s)=(1,P-1)$ or $(N-1,1)$. Together with the case of no exceptions this proves the residue criterion. In each qualifying case align the exceptional rows, rotate the labeled rankings, and use equal pooled wins to certify equality of every total. The same constructions optimize every budget.

The restriction can matter even for top grade. Set $P,N>1$, $P\nmid N$ and $C=N$. At most one row can have a passing top. If a row passes at the top it consumes every win, forcing every circle to be $1^P0^N$. A compatible all-failing-top alternative would have every row's wins divisible by $P$, impossible. Hence each complete table of that grid count identifies the passing-top count, although the grid count by itself permits zero or one.
