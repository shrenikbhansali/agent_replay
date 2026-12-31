# Independent audit of the unequal-count experiment

Audited [the extension](unequal.md), [implementation](unequal.py), and [rotation lemma](theory.md#rotation-lemma) at the version introduced in ececd113. I found no counterexample to the stated stratum tests with distinct slots, strict scalar ranks, unrestricted assignment choices by row, and the same two effective step sizes. I found one overstatement about necessity, two useful scope counterexamples, and simpler proofs and stronger variants below. All examples are synthetic.

## 1. Essential qualifications

**Rectangle span is sufficient.** Replace “The necessary property is that feasible file differences span all rectangle contrasts” with “It suffices that feasible file differences span all rectangle contrasts.” Full span is necessary for identifying the interaction part of an arbitrary real credit matrix with its additive terms unknown. The finite binary problem is different. With two passes and two failures, one file with multiplicity matrix $\left(\begin{smallmatrix}3&1\\1&3\end{smallmatrix}\right)$ gives $3D+O$, where $D,O$ count correct diagonal and off-diagonal pairs. Both digits are at most two. One file recovers both counts, hence every total at these margins, although there are no file differences.

The complete families used in the theorem do span the contrasts.

* With repetitions, positive integer degrees suffice. Reserve any two pairs on distinct rows and columns and match the remaining copies arbitrarily. Swap the reserved endpoints.
* Without repetitions, the full family of simple biregular designs with proper positive degrees suffices. Any such design has two different pass neighborhoods. Otherwise each failure has degree either zero or the number of passes. Equal neighborhood sizes give two columns in opposite set differences. Swap that rectangle and relabel to obtain every other rectangle. A proper design exists exactly when $L$ is a positive common multiple strictly below $PN$. To construct one, assign consecutive segments of the cyclic list of failure IDs to the passes, each segment of length $L/P<N$. This covers each failure $L/N$ times.
* At $L=PN$ prohibiting repeated edges leaves one grid. The strict words 10001 and 01010 have two passes, three failures, and three grid wins but opposite top grades. In contrast, each word's local top grade is identified under the **full repeated-edge family**. Thus the coprimality corollary needs the reporting design stated alongside it.

**The step pair must actually agree.** Equal grade proportions alone are insufficient. Three rows 10 with $L=1$ and one row 01 with $L=3$ all have the same candidate counts. The pooled raw totals permit one or three successes, with a hole at two. Keeping the initial grades gives three successes. Changing the fourth row requires all three others to change as well. Weighting each row by $1/L$ instead fixes the count at three. The implementation correctly rejects the unscaled rows as a common stratum. When weights make the effective steps equal, use one common scaling and reset each row length to $\operatorname{lcm}(P_r,N_r)$ to call the unweighted stratum routine in reduced units. The target offset must be scaled by the same factor. An offset outside the resulting integer lattice is impossible.

**The tie rule matters even with coprime counts.** Give the two passes scores 5 and 1 and the three failures 4, 3 and 2. Exactly half the comparisons in every uniform-exposure file are wins. Give all five slots score zero instead and award half credit to ties. Every file still reports one half, but the uniform-priority top pass rate changes from one to $2/5$. A common fixed strict priority used consistently for both pair decisions and deployment avoids this counterexample. Integrating pair credits before the inverse analysis does not. Mixed-grade ties and protected duplicate atoms need separate handling. The circular-run treatment of same-grade duplicate atoms in the note is consistent with the additive-difference argument.

## 2. A short proof of the rotation lemma

For distinct slots, only the **circular grade word** is needed. Let $W$ be the binary matrix of pass wins, and $w_i=\sum_j W_{ij}$. The sum over $\ell$ of rectangle contrasts with fixed pass pair $i,h$ and failure $j$ is

$$
\sum_\ell(W_{ij}-W_{i\ell}-W_{hj}+W_{h\ell})
=N(W_{ij}-W_{hj})-(w_i-w_h).
$$

The reports therefore fix $w_i-w_h$ modulo $N$. In the sorted list the number of failures preceding pass $i$ is $N-w_i$. In the circle these residues locate every pass in the gaps between consecutive failures, up to a common choice of origin. The gap counts determine the circular grade word. This proof handles the possibility that some passes move from the front to the end and others move back. Their identities can change even if the grade word does not.

Fix the true, unobserved labeled rankings. Every cut of a circular grade word is realized by rotating that true ranking with its identities. The change in every assignment total is $L(j/N-i/P)$ for $i$ passes and $j$ failures moved. Conversely, any compatible ranking has the same circular word, and its constant shift is forced by the change in **mean** file total. The mean is $L/(PN)$ times the grid win count, determined by the grade word. This proves exactness for utility calculations without classifying labeled matrices. Retain the longer case split for unequal multiplicities and questions about labeled probes.

### A smaller observable suffices

At $L=PN$ with repeated edges allowed, one can recover the same feasible **vectors of grade words** as with every indexed file from at most

$$
2+\sum_{r:\min(P_r,N_r)>1}(\max(P_r,N_r)-1)
$$

pooled totals shared across the judges. This is a constructive upper bound on reports. It counts neither scalar calls nor candidate presentations.

Use the all-ones grid once. For the second file, put the larger grade group of size $a$ on the rows and the smaller of size $b$ on columns, transposing back if necessary. In the first row reserve $b-1$ copies of column zero. In every other row reserve one copy of each column except zero. Fill the one unused slot per row with each nonzero column once in all, and the remaining $a-b+1$ slots with zero. Every row has degree $b$ and every column degree $a$. For each nonanchor row, request one new file exchanging just its reserved slots with the first row, leaving every other prompt untouched.

The change in pooled total isolates the sum of rectangles above, with modulus $b$. Its residue is the relative gap of that row if the larger group passes. Negate it if the larger group fails. With $b=1$ there is only one circular word already. For a weighted report first divide the change by the known row weight.

Choose any representative linearization of each recovered circle. The first report fixes the target aggregate offset from those representatives by subtracting their weighted grid scores. Any set of cuts meeting that target is simultaneously attainable by rotating the true labeled lists. Necessity follows from the probe differences and the grid total, so the reduced observations give exactly the same answer for grade-word functionals. They need not recover all labeled comparison outcomes. The two-group construction is implemented in the audit tests as probes and circle.

## 3. The stratum proof

The polynomial identity is correct with cut multiplicities. It gives exchangeability of grade vectors at each count and shift. Replacing the polynomials by indicators of distinct heights would generally lose the multiplicity claim. The code correctly uses distinct heights only for feasibility.

**Shorter proof of the geometry.** Put $M=p+n$ for the reduced coprime steps $+p,-n$. Extend each walk periodically to every integer index. For an exact integer sum of cut indices $k$, the tuples are connected by transfers of a unit between two indices. Every transfer changes total height by $0,\pm M$, so attainable heights form one interval in residue $kp$ modulo $M$. There is an $M$-step window on one walk with zero displacement, since the number of passes in such a window has mean $p$ and changes by at most one when the window slides. Start that walk at the window and use a second index to obtain any prescribed sum $k$. Advancing by the window connects $k$ to $k+M$ at the same height. The intervals in this residue overlap successively. Coprimality now gives the full claim. No separate argument about the gcd of the walk lengths is needed.

The two-row crossing and the induction in the note then work as written. In the last contradiction there is a minor shortening. At an upper-good pass immediately followed in pass order by an upper-bad one, we have $u=h_E(u)$. No maximizing tuple can have a coordinate at its individual minimum. Otherwise retreating that coordinate $k+1$ times gains $n$ first and loses at most $kp$ afterward, satisfying the next upper test. Thus $h_E(u)$ strictly exceeds the sum of individual maxima minus the narrowest range. Indeed, a construction fixing all but a narrowest row at maxima meets that lower bound, and equality at the optimum would put the adjusting row at its minimum in a maximizing tuple. Consequently $h_E(u)-\ell_E(l)>(r-2)(M-1)$, contradicting the previous upper bound. This skips the equality case.

### Two modular extrema settle all interior counts

There is a more direct way to state the interior tests. Let $D$ be the sum of all unrestricted height sets, $R\ge2$, and assume $d\in D$. Write

$$
L=\min\{x\in D:x\equiv d\pmod n\},\qquad
H=\max\{x\in D:x\equiv d\pmod p\}.
$$

For $1\le t\le R-1$, **the exact condition is**

$$
R-(H-d)/p\le t\le(d-L)/n.
$$

Indeed, the note's persistence argument implies that the whole progression from $L$ to $d$ in steps of $n$ lies in $D$. The corresponding progression from $d$ to $H$ in steps of $p$ also lies in $D$. Apply the proved two-membership test. For the original rankings $d=0$ automatically belongs to $D$. For another target check $d\in D$ first. The two extrema can be computed by dynamic programming retaining a minimum per residue modulo $n$ and a maximum per residue modulo $p$. Test the pure endpoints separately. Rows 00110 and 11000 with $L_r=6$ have both $-6$ and zero in $D$ but cannot both pass, since their pass-offset sets are $\{1,4\}$ and $\{0,-3\}$.

**Sharpened size-independent correction.** Put $D_-=\min D$ and $D_+=\max D$. The modular extrema satisfy

$$
0\le L-D_-\le p(n-1),\qquad 0\le D_+-H\le n(p-1).
$$

Start all rows at their minima. To reach residue $d$ modulo $n$, advance one row until the $k$-th failure, where $0\le k<n$ solves $D_-+kp\equiv d\pmod n$. The intervening passes do not change this residue and can only reduce the displacement. Every row has at least $n$ failures. The analogous construction from the maxima uses at most $p-1$ passes. Thus the upper interior count bound moves inward by at most $p-1$ integer units relative to rounding the ordinary extrema, and the lower by at most $n-1$, regardless of repeated proportional lengths. The earlier narrowest-range bound can be used as well. Neither ordinary bound alone is sufficient.

## 4. Complete simple grids have an interval at arbitrary lengths

The complete-grid result extends beyond equal total candidate counts. Suppose all lists are mixed, each opposite-grade pair is counted exactly once, and the pooled score is the **raw** win total $C$. Put $Q=\sum_r P_rN_r$. Let $N_{(i)}$ and $P_{(i)}$ be the two separately sorted lists of counts in ascending order. The feasible number of passing tops is every integer between

$$
R-\max\{k:\textstyle\sum_{i\le k} P_{(i)}\le Q-C\}
\quad\text{and}\quad
\max\{k:\textstyle\sum_{i\le k} N_{(i)}\le C\}.
$$

For a proposed set $S$ of passing rows define $a(S)=\sum_{r\in S}N_r$ and $b(S)=\sum_{r\notin S}P_r$. As in the note, feasibility is equivalent to $a(S)\le C$ and $b(S)\le Q-C$. At any size between the displayed endpoints one can satisfy each inequality separately. Connect a set satisfying the first to one satisfying the second by single exchanges. At the first set $T$ satisfying the second, either it was the starting set or its predecessor $S$ violated the second. In the latter case $a(T)+b(S)\le Q$. A row entering the set contributes $P_r+N_r\le P_rN_r+1$, the row leaving contributes zero and saves at least one, and all others contribute at most their area. Therefore $a(T)<C$. This proves joint feasibility and yields a constructive proof. Weighted averages require separate analysis.

## Reproduction

Run the [audit checks](test_stratum_audit.py) with the following command.

~~~sh
python3 -B -m unittest rank2.test_stratum_audit -v
~~~

Seven tests passed. The checks use explicit integer and simple assignment matrices, labeled rank permutations, reduced observations, direct cut convolutions, variable-size simple grids and counterexamples involving ties and unequal multiplicative steps. No archive data were used.
