# Sharp edit bound without a per-question cap

The [one-score analysis](sparse_theory.md#4-sharp-bounds-at-every-subset-size) extends to arbitrary concentrations of changed scores. All indexed totals are essential to the argument. This bound uses the number of changed scalar entries, irrespective of how far they move.

**Theorem.** Take $R$ rows with $m$ passes and $m$ failures each, $T=2m$, $m\ge2$. Consider two scalar score arrays with strict orders, identical grades and identities, and exactly the same total for every file that independently pairs the two grades within each row. They differ on at most $H$ entries across the $TR$ candidates. Let $U_k$ be mean success at the maximum of a uniform $k$-subset of each row. At every $k\ge2$,
$$
|U'_k-U_k|\ \le\ \frac{\lfloor H/2\rfloor}{R}\,
\frac{\binom{2m-1}{k-1}-\binom{m-1}{k-1}-\binom{m}{k-1}}
{\binom{2m}{k}} .
$$
This is simultaneously sharp for **all** $k$ when $H\le R$. At $k=T$ the bound clipped at one is sharp for **every** $H$. The upper bounds also hold when ties are preserved and credits on tied pairs are half points, with deployment integrated over uniform tie priorities. For $k=1$ the grade cannot change.

**Proof.** It suffices to show that the new *grade word* on any row can be obtained by at most $h$ single-position rotations, where $h$ is the actual number of changed scores on that row. The final labels of individual identities need not occupy the same positions as in the original change. A grade word alone determines both the expected utility and the total number of cross-grade wins on the complete grid.

If $h\ge m$, the rotation lemma gives the claim by taking the shorter direction. Otherwise there is an unedited pass and an unedited failure. The change matrix $D$ on this row has zero rectangle differences. Subtract the contributions of the unedited anchor pair to write $D_{ij}=a_i+b_j$. Here $a_i$ measures the change versus the unedited failure, $b_j$ the change versus the unedited pass. Both are zero on every unedited item of their respective grades.

If both vectors have nonzero entries, all nonzero entries of $a$ have the same sign, opposite those of $b$ since no change can have magnitude two. When $a$ is negative, all its affected passes precede all unaffected failures in the original order. The affected failures precede all unaffected passes. Hence, ignoring within-grade identity permutations, the affected items form a prefix. Move it to the end. The shift in every entry of the matrix is exactly $a_i+b_j$. The positive case moves a suffix to the beginning. The number moved is the support size of both vectors together, at most $h$. When only one vector has nonzero entries, these items travel between the two ends of the order across the whole opposite grade. Balance opposite-direction travelers by swapping identities on that grade. The remaining net move is a one-grade prefix or suffix of size at most $h$. This proves the row claim.

Perform the rotations one element at a time. Each moves a pass or failure across the full opposite grade. The number of complete-grid cross wins changes by $+m$ or $-m$ at each step. Since averaging all indexed totals fixes their pooled sum, there must be equal numbers of positive and negative steps, at most $\lfloor H/2\rfloor$ of each. The expected change on the row per positive step lies in $[B_k,A_k]$, and per negative step in $[-A_k,-B_k]$, for
$$
A_k=\frac{\binom{2m-1}{k-1}-\binom{m-1}{k-1}}{\binom{2m}{k}},
\qquad B_k=\frac{\binom m{k-1}}{\binom{2m}{k}} .
$$
Indeed the slate must contain the moved item and the highest of the remaining $k-1$ slots must have the opposite grade. At most all subsets with an opposite item work, and at least all subsets of opposite items work. The result follows by summing. If the same cross-grade pairs tie before and after, resolve them by any common strict priority. Each indexed difference is unchanged since each tied edge contributes the same amount before and after. Apply the strict bound and average the priorities.

**Attainment.** Pair $\lfloor H/2\rfloor$ disjoint pairs of rows when $H\le R$. In the first of each pair start with all failures before all passes, then promote one pass to the top. In the second start with all passes before all failures, then demote one pass below them all. The matching shifts cancel exactly, giving $A_k-B_k$ additional mean successes per row pair summed before normalizing, simultaneously for every budget. For full-list sharpness at any $H$ one may instead flip $\min(R,\lfloor H/2\rfloor)$ rows separately. On each use the original word $01\,1^{m-1}0^{m-1}$ and rotate past the first two, moving the first two scores below all others. Every local matching is preserved and the top changes from fail to pass.

**What the bound measures.** With at most $H$ changes per judge, twice the bound is a sufficient margin for a two-model order to survive every allowed change. This robustness guarantee is conditional on an edit constraint. Even if the reports match exactly, that constraint cannot be read off the reports. In particular a small *fraction* of edited slots can change the top grade almost everywhere for large $T$. The guarantee is for original balanced lists with full exposure, not for every discretization or unbalanced real panel.
