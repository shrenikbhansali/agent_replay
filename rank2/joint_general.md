# Which pairing result can coexist with which deployment result?

This note uses strict, prompt-specific scalar orders. A row has $P$ passes, $N$ failures, $T=P+N$. A test pairs each pass with failures so each pass has the same degree and each failure has the same degree. Every row uses the same positive number of edges. The target $F_k$ is the expected grade at the highest score of a uniformly selected subset of $k$ distinct slots, averaged over rows.

## Independent rankings with identical calibration

Fix $J\ge2$. There is a single panel of $2(J-1)$ rows with $p=J+1$ passes and as many failures per row on which the following choices can be made independently.

* Choose **any** strict order of $J$ judges by changing the common perfect matching on each row.
* Choose **any** second strict order, shared by **every** $F_k$ from 3 through $2p$, by swapping scalar scores between slots of the same grade. These swaps leave **every indexed matching total on every individual row** exactly unchanged, including on the matching just chosen. For each judge even the empirical joint distribution of all scores and grades is identical.

The second choice specifies a possible hidden scoring rule. The same order need not hold for the original scoring rule. The two permutations need not agree. Repetition permits larger panels. This is a worst case with synthetic scores. One disclosed row total for each matching is weaker than disclosing the itemwise outcomes of those edges.

### Construction

Use $J-1$ pairs of rows with each pair consisting of a focal row and a companion. Index both grades on a focal row by $1,\ldots,p$. Give judge $j$ the descending grade word
$$1\,0^{p-1}1^{p-1}0,$$
with pass $j$ first and failure $j$ last. A perfect matching earns one point if it pairs $j$ with $j$ and two otherwise. Break any desired subset of the $J$ diagonals by cycling exactly those indices and the spare index $p$, keeping all others fixed. A judge can thus get $0,\ldots,J-1$ extra wins across the focal rows independently of the others. All judges have identical scores within each companion row, with descending grade word $(10)^p$. Use the same companion matchings for every order.

Now move the initial $10$ of a focal row to its bottom. Each edge from that pass loses one unless it meets the moved failure. Each edge into that failure gains one unless it meets the moved pass. The two moved slots have equal degrees so these changes cancel. The inverse operation on the companion's last $10$ has the same property. These two moves require only two same-grade swaps. Use distinct interior scores in $(0,1)$ on both rows, scores 3 and 2 for the initial pair on the focal row and scores $-1,-2$ for the final pair on the companion. Swap the scores on the two passes across rows, and likewise on the two failures. Each swap preserves the full empirical score distribution separately by grade.

Write $w_i=\binom{2p-i}{k-1}/\binom{2p}k$. The companion word is unchanged. The focal word loses
$$
w_1-w_{p-1}-w_p+w_{2p-2}>0\qquad(3\le k\le 2p).
$$
Indeed $w_i-w_{i+1}$ is nonincreasing with a strict first drop. Compare the first $p-2$ differences with the $p-2$ differences starting at $p$. All judges start with the same grade words. Choose distinct counts of moved row pairs from zero through $J-1$ to set the second order. At $k=2$ the decrement vanishes. This proof is based on the diagonal construction in [the prior-work note](joint_prior.md), adding companion rows to keep calibration fixed.

## If the entire report is released row by row

Let $g=\gcd(P,N)$ and $m=T/g$. A **local** report gives the result for every balanced assignment separately for each row. A **pooled** report gives the sum over rows for every combination of assignments. Assignments allow repeated edges, known slot identities, and independently variable rows. For the pooled statement assume at least two rows. The complete numerical multiset of scalar scores for each grade over all rows may also be disclosed.

**Claim.** The average of a linear function of the descending grade word with weights $w_i$ is universally identified by local reports precisely when
$$
w_{i+m}-w_i \ \text{is constant over } i=1,\ldots,T-m.
$$
Equivalently, the weights are a linear trend plus an arbitrary function of rank modulo $m$. For $g=1$ all weights work. For $g>1$ exactly $m+1$ dimensions work. For pooled reports only affine weights work, even with the extra numerical disclosure.

**Proof for local reports.** The [rotation lemma](stratum_audit.md) identifies each circular grade word. Preserving the single row's grid count forces the rotated prefix to contain equal proportions of the two grades as the full row. Its length is a multiple of $m$. Thus the counts of passes in each rank residue class are fixed. The grid count also fixes the sum of the pass ranks. This proves sufficiency.

If $g>1$, take any prefix of length $m$ with $P/g$ passes and $N/g$ failures. Move it to the end. Use a companion consisting of $g$ repeats of this prefix, moving its final copy to the front by swapping its scores with the prefix as above. Degrees cancel, and the companion word is unchanged. To have invariance, the change
$\sum_{i=1}^{T-m}(w_i-w_{i+m})y_{i+m}$ from the suffix must be independent of the arrangement of that suffix. Both grades occur. Swapping any two positions proves necessity. This uses at least two rows only for the numerical disclosure.

**Proof for pooled reports.** The proof of [the pooled characterization](identified.md) rotates one leading pass down and one trailing pass up in equal composition rows to compare two arbitrary tails. Choose those scores above and below all remaining scores and swap them. This preserves the score histogram by grade. The same works for two failures. The proof then goes through without alteration.

**Consequence for curves.** When $g>1$, no single $F_k$ for $k\ge3$ is universally determined even locally. For these weights $w_1-w_{1+m}$ is strictly larger than $w_2-w_{2+m}$. But the additional $m-1$ linear relations are real. For $P=N$, one can recover the sum of the grades in the odd ranks. In particular, holding every other budget exact would then identify the last missing budget. With $z=-2$ the polynomial identity
$$
\sum_{i=1}^T \bar y_i(1+z)^{T-i}
=\sum_{k=1}^T \binom Tk F_k z^{k-1}
$$
has known left side and all coefficients on the right are nonzero. The same holds for general $m$ using any nontrivial $m$-th root of unity for $1+z$. These are exact identities and can be badly conditioned under rounding. The corresponding pooled statement fails as [an isolated missing-budget construction](identified.md) shows.

The circular-word necessity statement uses strict scores. The direct swap witnesses can be checked under ties by verifying the original and changed tie blocks. See [the empirical paired swaps](evidence/joint_result.json).
