# What a five-pair file adds to the entire balanced table

[Small decoder and exact checks](test_joint_theory.py) · [Earlier identification result](identified.md) · [Sparse edits](sparse_theory.md)

**Recommendation.** The clearest contrast is between *rematching* the same five occurrences and *drawing new occurrences*. Under a common tie convention, every rematching together carries at most one more integer once the complete indexed balanced table is known. Yet even a perfect short-file result and a 91.18% complete-grid AUC can coexist with opposite pure top grades on a single 32-answer row. That example uses raw ties. With strict ranks the very same composition identifies the deployment grade without any short file. I would use this distinction if both tie conventions are material empirically.

## Experiment

A row contains $P$ passing and $N$ failing slots, $T=P+N$, both grades present. A deterministic scalar per slot is shared across every file. Deployment uses all $T$ slots and gives the mean grade of those attaining the top score. Work either with a strict order throughout or with raw scores, half credit for pair ties and a uniform draw among tied maxima. We also handle actual short files awarding ties to the displayed right answer. A homogeneous row needs no analysis. The results assume freely assignable slot scores, without cross-row or duplicate-text equality constraints.

Observe exact totals for every indexed assignment giving each pass the same positive degree and each failure the same positive degree. The family must span rectangle exchanges, as do all such multigraph assignments with repetitions. A single complete grid alone does not suffice. Also observe each legal short rematching, including the original, holding its $s=5$ pass and failure occurrences and their sides fixed. Write $a_i,b_j$ for the incidence counts of pass $i$ and failure $j$ in this short file.

Let $W_{ij}$ be a pass's credit against a failure in the full table, doubled for half credit, and let $S=\sum W_{ij}$. The full indexed reports locally fix precisely the rectangle contrasts
\[
 C_{ij}=W_{ij}-W_{i0}-W_{0j}+W_{00}
\]
and $S$. A rectangle exchange reads one contrast. Averaging uniformly over full assignments gives a known multiple of $S$. Conversely two matrices with the same contrasts differ by
\[
 D_{ij}=W'_{ij}-W_{ij}=x_i-z_j .
\]
Integer potentials suffice by anchoring one column. The change in any full file of length $L$ is $L\Delta S/(PN)$. **The change in every short rematching is**
\[
 a^\top x-b^\top z.
\]
It cannot depend on the pair-repeat or side restrictions once these margins are fixed. Thus the whole short table supplies only the original short total beyond the full indexed reports. This holds for strict scores and for matched half credit. A side-dependent tie rule confined to the short files can convey extra information. Section 3 handles that case.

## 1. Strict scores. Exact ambiguity conditional on AUC

Use undoubled binary credits here. Put $g=\gcd(P,N)$. Find the smallest $r\in\{1,\ldots,\lfloor g/2\rfloor\}$ for which some $p=rP/g$ passes and $n=rN/g$ failures have equal total short exposure. If none exists, the joint table identifies the top grade for **every** score array. Otherwise set $X=p(N-n)=(P-p)n$.

**Sharp interval.** Among all possible joint tables with the specified incidence counts and complete-grid win count $S$, some table admits both top grades if and only if
\[
                  X+n\le S\le PN-X-p.
\]
This is worst-case ambiguity given $S$ and the exposure design. A particular observed table can identify more.

**Proof.** If the old winner is a pass $i$ and the new winner a failure $j$, then $x_i-z_j=-1$. Every entry of row $i$ and column $j$ in $D$ is nonpositive. Combined with $|D|\le1$ this confines all potentials to the interval $[x_i,z_j]$. Translate it to $\{0,1\}$. Let $I,J$ be the zero sets on the two sides. Writing $p=|I|,n=|J|$, full agreement requires $Np=Pn$, and short agreement requires $a(I)=b(J)$. Both sets are nonempty and proper.

Originally every pass of $I$ beats every failure outside $J$, and each failure of $J$ beats every pass outside $I$. One can put the block $(I,J)$ first and the complementary block second, preserving both internal orders. Interchanging these blocks gives the new cross-grade decisions. The first block begins with a pass and the second with a failure. Their free internal win counts run from $n$ through $pn$, and zero through $(P-p)(N-n-1)$ respectively. Adjacent swaps of opposite grades among the remaining slots fill every integer. Adding the fixed cross wins $X$ gives the interval.

Complementing both subsets is equally feasible. The two intervals overlap or touch since
$PN-2X-(P-p)-(N-n)+1=pn+(P-p-1)(N-n-1)\ge0$.
Together they fill the displayed range when $r\le g/2$. All larger feasible $r$ through $g/2$ have weakly larger $X,p,n$, proving the claim.

At $P=N=16$, any five pairs leave at least one untouched slot of each grade. The interval is $16\le S\le240$ out of 256. At $P=15,N=17$, the interval is empty by coprimality.

**A single extra total can repair every strict row.** For $g>1$ and $m=\min(P,N)$ the shortest universally identifying extra file has $m-m/g+1$ pairs. Fewer leave enough untouched vertices on both sides for $r=1$. For sufficiency, use that many distinct members of the smaller side against a single opponent. Any nonempty proper proportional subset on the smaller side receives strictly between zero and all the exposure. On the opposite side it receives zero or all. Only the **sum** is needed, extending the [individual comparison argument](repair.md). The same test rules out all proper word-changing rotations, so all uniform subset utilities are then fixed. This is a new occurrence design, which may reuse an opponent. If no occurrence can repeat within either side, no single such short total universally repairs $g>1$. The attainable exposure counts of a subset of fraction $r/g$ on either side are integer intervals containing the common mean $sr/g$, so they intersect.

**Probability for a fixed pair of alternatives.** Draw a fresh list of $s$ independent uniform pass–failure pairs with replacement. For a fixed opposite-top pair above, put $t=|I|/P=|J|/N$. The probability that the fresh total and every rematching still agree is exactly
\[
 \rho_s(t)=\sum_{k=0}^s\binom{s}{k}^2t^{2k}(1-t)^{2(s-k)} .
\]
Indeed the two subset occurrence counts are independent binomials. The constant coefficient of $[(1-t+tu)(1-t+t/u)]^s$ is the same quantity, equivalently the average of $[1-4t(1-t)\sin^2(\theta/2)]^s$ over a uniform angle. Hence the largest miss probability over feasible subset fractions is at the smallest feasible $r$ above. With 16 of each grade and five pairs the largest value is 0.58377. Ten independent fresh lists miss that fixed difference with probability at most 0.00460. This is an audit design, with no assumption that a released list was sampled this way. An adversary choosing both arrays after seeing the lists faces a different problem.

## 2. Uniform ties. Sharp AUC endpoints for a pure reversal

Use doubled credits $W_{ij}\in\{0,1,2\}$. First suppose the short reports also award half credit. Again compare an old pure passing top to a new pure failing top. The same incident-row argument now gives potentials in $\{0,1,2\}$, with some $x_i=0$ and some $z_j=2$. Full and short agreement require
\[
 N\sum_i x_i=P\sum_j z_j,\qquad a^\top x=b^\top z.
\]
For each such pair of potential vectors put $\Gamma=\sum_{ij}(x_i-z_j)_+$ and $u=\sum_i x_i,\ v=\sum_j z_j$. The **smallest and largest** attainable doubled grid counts for this difference are
\[
 S_{\min}=\Gamma+2N-v,\qquad S_{\max}=2PN-\Gamma-u .
\]
Taking extrema over admissible potentials is sharp. No interval-filling claim is needed. Enumerate potential **counts** on each side and assign their values only on the at most five exposed identities per side. Identities elsewhere are interchangeable for these constraints.

**Proof.** To stay below two in the new matrix the old matrix must lose at least $(x_i-z_j)_+$ doubled units in every cell. In the column of a new top failure $j_*$ with $z_{j_*}=2$, it must lose exactly $x_i$ in each cell, an additional $u$ units. Equality is attainable. Give each pass old and new scores $(3-x_i,x_i)$. Give each failure other than $j_*$ scores $(2-z_j,z_j-1)$ and give $j_*$ scores $(2,3)$. The old entries are $2-(x_i-z_j)_+$ off the designated column and $2-x_i$ on it. The new entries add precisely $x_i-z_j$ and the tops are pure and opposite. Exchanging the two worlds, complementing grades and using potentials $(2-z,2-x)$ gives the lower endpoint because the sums of positive and negative differences coincide.

**Sharp coprime consequence.** When $g=1$, the common potential mean is an integer, necessarily one. Let $r$ passes have potential zero and $r$ have potential two. Likewise let $s'$ failures have each extreme potential. Both counts are positive, and
\[
 \Gamma=(P-2r)s'+rN\ \ge\ P+N-2.
\]
The expression is nondecreasing in each count over its allowed range. Consequently
\[
 \operatorname{AUC}=\frac{S}{2PN}
 \ \le\ 1-\frac{2P+N-2}{2PN}.
\]
When two identities on **each** side are untouched by the short file, assign each pair the extreme potentials and everyone else one. This attains the upper bound. Every possible edge among the short-file identities is a **strict win** in both worlds. The bound remains sharp even if the official right-side rule is used on the short file or every one of its individual decisions is observed. For 15 passes and 17 failures this gives $465/510=91.176\ldots\%$ and a perfect short score with opposite certain outcomes on deployment. The construction requires ties on the full grid and permits changes to many scalar scores. It is a statement of nonidentification under these observations, without claims about the prevalence of such scores. Rows with only one slot of either grade cannot have a pure reversal at coprime counts, though mixed top grades can remain ambiguous.

### A single tie count can eliminate this ambiguity

Let $P,N$ be odd and coprime, as when $P+N=32$ and $P$ is odd. Write $H,H'$ for the numbers of tied cross-grade cells in the two full grids. If the complete local tables agree and any rank-grade profile differs, then
\[
                     H+H'\ge 2\min(P,N).
\]
This bound on the sum is sharp when the larger side has two slots absent from the short file. It holds regardless of the short rule.

**Proof.** Subtract the common potential mean from all $x_i,z_j$. That mean is an integer by coprimality. The two potential sums now vanish separately. Thus the numbers $r,s'$ of odd potentials on the respective sides are both even. A ternary credit is odd exactly at a tie. The number of changed tie indicators is therefore
\[
          r(N-s')+s'(P-r)\le H+H'.
\]
If just one of $r,s'$ is positive the lower bound follows at once. If both are positive, odd side sizes imply that $N-s'$ and $P-r$ are positive as well. Using $ab\ge a+b-1$ twice gives at least $P+N-2\ge2\min(P,N)$, since the odd sizes differ by at least two in this case.

Otherwise all credit differences are even. Divide the additive difference by two. It again has integer potentials centered at zero on each side, with all cross differences at most one in magnitude. If both sides were nonconstant, each would contain a positive and a negative integer, impossible across the two sides. One side is therefore constant zero. The other has equally many $+1$ and $-1$ entries. These exchange all-win and all-loss rows or columns, which only permutes identities and leaves the profile fixed.

For sharpness, take $P<N$ and give all passes score zero. Two unobserved failures have scores $+1,-1$ in one world and $0,0$ in the other. All other failures stay at $-2$. The two full tables and all individual short decisions coincide. The tie counts are zero and $2P$, and the top grades are zero and $P/(P+2)$. Exchange grades for $P>N$.

**Practical repair.** If the local full-grid tie count is also reported and $H<\min(P,N)$, the *entire* uniform-tie curve is identified. A count of ties in the five-pair file cannot substitute. With only a pooled tie count over many such rows but full indexed totals still reported locally, the sum of $\min(P_i,N_i)$ over rows with changed profiles cannot exceed that pooled count. Thus one can bound the number of affected rows by packing the smallest grade counts first. This reasoning neither asserts sharpness for equal tie counts nor applies without the local grid means.

## 3. Sharp bounds for the actual observed table

The preceding worst-case examples vary the observed totals. To solve **a given** set of reports with raw ties, enumerate a small family of compatible matrices up to relabeling. Here is an exact extension of the [extreme-anchor decoder](repair.md) to short files with named slots, even under the official short-file tie rule. It does not require observing the anchors. Use doubled full-grid credits throughout and exclude entries equal to one in the strict case.

Partition the pass slots into classes of identical rows of $C$, and the failures into classes of identical columns. Inside a class any two credit rows or columns differ by a constant, so there are at most three types. Permuting labels within classes preserves $C$.

* **Passing top.** Guess a class containing an all-win row $a$. Subtract its contrast row from each row, then subtract each resulting row minimum. This gives $D_i=W_i-\min W_i$. The flat rows are exactly the guessed class. Guess the number $u>0$ of those with minimum two and the number $v$ of all rows with minimum one. If all rows are flat, assign these minima arbitrarily subject to counts. Otherwise put the ones on the $v$ largest supports among rows with $\max D_i=1$. Indeed a row with minimum one ties the highest failures and beats the rest. A row with minimum zero and height one ties the lowest failures and loses to the rest. Its support is contained in the former support. Equal-size choices differ only in labels of identical rows of $C$. Set all remaining minima to zero.
* **Failing top.** Transpose and complement the credits, using $-C^\top$ as contrasts. Apply the preceding rule and transform back.
* **Mixed top.** Guess one class per side containing a top pass $a$ and a top failure $b$. Recenter the contrasts at these two anchors to get $D_{ij}=C_{ij}-C_{ib}-C_{aj}+C_{ab}$. Guess positive top counts $u,v$ in the respective classes. For any chosen subsets of those sizes with indicators $g_i,h_j$, take $W_{ij}=D_{ij}+1+g_i-h_j$. This identity follows from the actual comparisons with the two top anchors. Every other choice within those same classes merely relabels the representative.

Discard invalid credits, incorrect contrasts and nonscalar matrices. To test scalar consistency peel all-win rows or all-loss columns. If neither exists the proposed top must be mixed. Take the passes and failures with no strict cross-grade loss. Require both sides nonempty, all ties between them and strict victories against every remaining opposite-grade slot. Peel that block and repeat. These conditions also suffice by assigning descending scores to the successive blocks. They determine the deployment grade, including the top pass fraction in a mixed block.

There are at most $P^2+PN+N^2$ representative attempts. On the passing branch, the number of guesses of class and $u$ is $P$, with at most $P$ choices of $v$ for each. The failing branch is symmetric. The mixed branch sums products of class sizes. If $S$ is supplied, it prunes the guesses further.

Enumerate assignments of types within classes for identities touched by the short file only, respecting multiplicities. There are at most $3^{2s}$ assignments per representative. A label choice outside these identities cannot affect the short reports or the deployment profile. Evaluate the entire given short support on each choice with its actual display sides and tie rule. Collect the triples $(S,\text{short totals},\text{rank profile})$. Keeping the triples that match the observations and taking extrema gives sharp endpoints. Every feasible order generates a retained representative and every retained representative has a scalar realization. This also gives every uniform-subset utility through the usual rank weights.

**Pooled reports.** If each family is pooled separately over independent file choices across rows in a stratum, one still knows each row's $C$ and differences of its short totals from its original short file. Filter the triples by those differences. Then use a dynamic program over rows keyed by two cumulative sums. The first is the full report mean, adding $L_i S_i/(P_iN_i)$ per row in doubled units. The second adds the original short-file total for that row. Apply any known report weights before addition. At each key retain minimum and maximum weighted sums of deployment grades. Evaluate at the two reported sums, then add across independent strata. Sharpness follows by concatenating row realizations. Use exact rational keys or clear denominators. State counts may be large with heterogeneous weights. If one report family is local, filter by its realized level instead of pooling that coordinate.

Run `python3 -B -m unittest rank2.test_joint_theory`. The checks compare the strict interval and half-credit extrema to complete enumeration on small lists. They recover the full set of joint records under both short tie rules from the contrast matrix alone and verify the 32-slot examples. The decoder `records(c, files, right=False, strict=False)` expects one full contrast matrix and a list of short files encoded by triples of pass index, failure index and whether the pass is on the left. It is a reference implementation for small cases. No archived scores are read.
