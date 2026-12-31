# Audit of the ordering lemma and identification theorem

**Verdict.** The [ordering lemma](ten.md) and the proof in [the appendix](../paper/ranking-reports/supplement.tex) hold for noiseless observations, including zero minors. The proof can omit the common extremizer entirely. [Theorem 1](../paper/ranking-reports/identification.tex) holds with the stated equal question weights, common grade counts, equal exposure within each grade and independent assignment choices. These assumptions matter in different ways. I checked the mathematics and small synthetic examples only.

## Shorter ordering proof

Let $D$ be the reported row set, $k\notin D$, and
$$
 d_D(v)=\min_c\|v-\sum_{i\in D}c_iw_i\|_1,\qquad b_D(k)=d_D(w_k)/2.
$$
In reverse rank order, $W$ is the upper Pascal matrix $P_T=(\binom ji)_{0\le i,j<T}$ with positive row scalings. Pascal’s identity gives
$$
 P_T=(I+S_T)\operatorname{diag}(1,P_{T-1}),\qquad (S_T)_{i,i+1}=1
$$
with all other entries of $S_T$ zero. Every minor of the bidiagonal factor is nonnegative since only the ordered matching can contribute. Induction and Cauchy–Binet give **total nonnegativity**. This finite proof avoids the exponential limit. The diagonal gives invertibility.

For any $v$ choose minimizing coefficients with the most zero residual coordinates. A minimum exists by full row rank and coercivity. If the columns with zero residual did not span $\mathbb R^{|D|}$, perturb the coefficients along a nonzero direction preserving those zeros. The objective is locally affine, hence flat by optimality. Continue in one sign until a new residual first vanishes, possible by full row rank. This contradicts maximality. Thus a minimizing interpolant exists on increasing columns $J$ with $\det W_{D,J}>0$.

Write $R_{D,J}(v)$ for the residual interpolating on any such nonsingular basis. This map is linear. For $u\notin D$, $j\notin J$, append $u,j$ last to obtain
$$
 R_{D,J}(w_u)_j=\frac{\det W_{(D,u),(J,j)}}{\det W_{D,J}}.
$$
Sorting both indices gives weak sign $(-1)^{\#\{d\in D:d>u\}+\#\{i\in J:i>j\}}$. Coordinates in $J$ vanish. “Weak sign $\eta$” means $\eta x\ge0$.

Replace a reported row $s$ by an **unoccupied** $s'$ strictly between $s$ and $k$, obtaining $D'$. Let $p$ count old reports strictly between $s$ and $k$. In an old minimizing interpolant of $w_k$, the coefficient $c_s$ has weak sign $(-1)^p$ by replacing row $s$ by $k$ in Cramer’s rule. Put $v=w_k-c_sw_s$. Choose a **fresh** minimizing interpolation basis $J$ for $v$ against $D'$, and abbreviate $R=R_{D',J}$. In each coordinate the product $R(w_k)_jR(w_s)_j$ has weak sign $(-1)^{p+1}$, since $D'$ contains one additional row between $s$ and $k$. Thus $R(w_k)$ and $-c_sR(w_s)$ add without cancellation, including when any factor vanishes. Consequently
$$
 \begin{aligned}
 2b_D(k)&\ge d_{D'}(v)\\
 &=\|R(w_k)\|_1+|c_s|\|R(w_s)\|_1\\
 &\ge 2b_{D'}(k)+2|c_s|b_{D'}(s).
 \end{aligned}
$$
The first inequality uses the old coefficients on the retained rows and zero on $s'$. The last minimizes each residual separately. This proves the claim. The old basis may be singular for $D'$, which is why the new basis is chosen independently.

The proof only uses the number of reports **between $s$ and $k$**. Crossing other reports en route to $s'$ is harmless. Moving the innermost nodes first remains a simple way to avoid collisions in a whole box. A move onto an occupied location would delete information and is excluded. A move to the target itself trivially yields zero error. No step here transfers the ordering to nonzero noise.

## Equality and edge cases

* Put $D_0=D\setminus\{s\}$. **Equality holds if and only if $b_{D'}(k)=b_{D_0}(k)$**, equivalently some optimal new predictor can ignore $s'$. Indeed $b_{D'}(s)>0$ by independence of the rows. Equality forces $c_s=0$ in the old minimizing interpolant, giving $b_D(k)=b_{D_0}(k)$. Conversely $b_{D_0}(k)\ge b_D(k)\ge b_{D'}(k)$. An old zero coefficient alone is insufficient.
* There is always strict improvement for $s>k$. A Pascal minor on increasing zero-based indices $I,J$ is positive exactly when $i_r\le j_r$ for all $r$. Necessity follows by upper triangularity. For sufficiency use the finite factorization above and the intermediate indices $h_r=\min(i_r+1,j_r)$. They increase strictly. The bidiagonal minor is positive, and the second minor is positive by induction after removing the initial index 0 if present in both lists and reindexing. Here $h_1=0$ iff $j_1=0$. Replacing row $s$ by the smaller $k$ weakly lowers each sorted row index of a positive minor. Thus the old $c_s$ is nonzero.
* Equality really occurs for $T=6,k=6$ and $\{1,2\}\to\{1,3\}$. In reverse order, the old and new feasible witnesses $2z$ are $(0,0,1,-1,-1,1)$ and $(1,1,-1,-1,-1,1)$ respectively. Both attain the trivial upper bound $1/2$. At $T=5,k=5$ the same move improves strictly despite an old optimal zero predictor. The old witness $2z=(0,1,-1,-1,1)$ attains $1/2$. The new coefficient $c_3=5/3$ alone gives error at most $1/3$.
* If retaining the existing proof, emphasize the **common** signed witness. The signed-sum argument is valid because every signed summand is individually bounded above, and equality in their total forces simultaneous attainment. An arbitrary target maximizer can have the wrong sign. For $T=8,D'=\{1,3\},k=8,s=2$, take $2z=(-1,0,1,1,0,-1,-1,1)$. It annihilates the two reported rows and gives $w_8z=1/2$, yet $w_2z=1/56>0$, opposite to the desired weak sign. The appendix correctly specifies the common witness. The last step of the proof in `ten.md` could state this choice more explicitly.
* The optimization certificate’s uniqueness claim uses a different equality condition. Every leaf outside the proposed design must have its certified lower bound strictly above the attained upper bound, or otherwise separately rule out a tie. Equality of the nearest-grid inequality by itself proves no uniqueness.

## A four-slot example for the main text

Let passes be $p,q$ and failures $a,b$. In descending score order rotate $p,a,b,q$ to $b,q,p,a$. The pass-by-failure win tables and grade words are
$$
 \begin{pmatrix}1&1\\0&0\end{pmatrix}\ (1001)
 \quad\longrightarrow\quad
 \begin{pmatrix}1&0\\1&0\end{pmatrix}\ (0110).
$$
Before the cut, all wins come from $p$. Afterwards they all come against $a$. **Every equally exposed file gives $L/2$ wins either way**, even with the pair identities fixed. Yet
$$
 (F_1,F_2,F_3,F_4)=(1/2,1/2,3/4,1)
 \quad\longrightarrow\quad (1/2,1/2,1/4,0).
$$
Apply the same move to each question. The ambiguity persists even if each question’s total is disclosed separately and regardless of the question weights. In both orders $C=2$.

This example forces $w_1+w_4=w_2+w_3$ for an identifiable linear rank rule. A second example supplies the remaining restriction. Change the two words $(1100,0101)$ to $(1001,1010)$ by moving the top pass to the bottom on the first question and the bottom pass to the top on the second. Each indexed file changes by $-L/2$ and $+L/2$. Invariance implies $2w_2=w_1+w_3$. Together these imply equal successive differences.

## What unequal weights change

**Rank weights.** Theorem 1 already permits arbitrary real weights on ranks. When $T\ge3$, choose a leading grade with multiplicity at least two. The remaining $T-1$ positions admit both grades in any chosen two positions. Comparing increments under interchanging those positions forces $w_{i-1}-w_i$ constant for $i=2,\ldots,T$. At $T=2$ every vector is affine. A singleton grade class causes no gap.

**Question weights.** Let $\lambda_i>0$ weight the disclosed totals and $\tau_i>0$ weight the target. Keep uniform within-grade exposure and common $P,N,L$. The individual rectangle differences can still be divided by $\lambda_i$, so each circle is known. The complete count that is known is now $\lambda\cdot C$. A prefix with $a$ passes and $b$ failures changes the grid count by $\delta=Pb-Na$. Thus the exact test is invariance under all tuples of word rotations with $\lambda\cdot\delta=0$. Each entry can range over
$$
 \Delta=\{Pb-Na:0\le a\le P,\ 0\le b\le N,\ a,b\text{ integers}\}
$$
when words may vary. Every such shift has a realizing prefix. A specific fixed word may admit fewer cuts.

* With equal report weights but unequal target weights, the identifiable common functions are exactly the rotation-invariant ones. Use opposite steps of the **same word** on two questions with different target weights. Their weighted change is the difference of the weights times the single-step increment. Thus every increment must vanish. Only constant rank weights survive. For example swap the two grade words $1100$ and $0110$ between two questions. Their equal-weight file total stays $3L/2$ for any assignment, but a 2:1 weighted $F_2$ changes from $13/18$ to $11/18$.
* With identical weights in both places, $f=aC+b([y])$ remains sufficient. Necessity can fail. For $P=N=2$, $\Delta=\{-4,-2,0,2,4\}$. With weights 3:1 no nonzero admissible shift vector has weighted sum zero. Each row’s count and circle are therefore identified. Only $1001$ and $0110$ are distinct words sharing both. The nonaffine rule $f=y_1+y_2$ is then identified. This uses exact arithmetic in the disclosure.
* More generally at $P=N=2$, if **any** nonzero allowable zero-sum shift tuple exists, the original iff holds for identical weights. Divide the tuple by two if all nonzero shifts have size four, and choose its sign to obtain an entry $-2$. Hold all other rows fixed. That entry permits every rotation of a leading pass by one position, so their increments in $f$ must agree. Negate the tuple to get the corresponding failure result. The circle argument finishes the proof. Weights 2:1 admit the tuple $(-2,4)$.

**Unequal exposures within a grade.** Even the affirmative $F_2$ conclusion can fail. Give passes $p,q$ exposures $1,2$ and failures $a,b$ exposures $2,1$ on both questions. Rotate
$$
 (pqab,\ pabq)\longrightarrow(qabp,\ bqpa).
$$
The first file contribution changes by $-1$ and the second by $-1+2=1$, for every pairing. But the pooled complete count drops from 6 to 4, so mean $F_2$ drops from $2/3$ to $1/2$. This is distinct from changing question weights.

## Checks

Run `python3 -B rank2/test_lemma_audit.py -v`. Five independent synthetic tests passed. The first mathematical check enumerates primal cube vertices and optimal interpolation coefficients for every admissible move through $T=6$, including crossings, and verifies the strengthened inequality and equality criterion. The others check the arbitrary-witness counterexample, the four-slot utilities, all pairs of labeled strict orders for three reporting weight choices, and every assignment of the unequal-exposure example. Only standard-library rational arithmetic is used.
