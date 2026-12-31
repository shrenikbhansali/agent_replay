# The same pairs can reverse the decision

For a fixed question take \(t\) named systems, one answer each, grades in \([0,1]\), and a strict judge order including historical priority for ties. A design draws \(k\) distinct systems independently of this question. The judge returns the first available in its order. Denote by \(V_D\) the average grade of this answer, by \(V_*\) the grade averaged over full-menu winners, and by \(G_D=V_*-V_D\) the gain from scaling. A learned design can be fixed on history. Its distribution must then be common to all evaluation items. Results concern averages over the design, as when enumerating all its groups.

**Main result for 16 systems.** Choose a group of four uniformly from the 20 groups of an affine plane. There are five rounds, each a partition into four groups, with every unordered pair meeting exactly once. Changing only the assignment of system names to positions can move a judge's accuracy by **25 percentage points**, and no more. The following reversal is attainable simultaneously with two fixed judges.

| Policy or effect | Layout D | Layout E | Uniform four | All 16 |
|---|---:|---:|---:|---:|
| Judge A accuracy | 62.5 | 37.5 | 50 | 50 |
| Judge B accuracy | 37.5 | 62.5 | 50 | 50 |
| A minus B | 25 | −25 | 0 | 0 |
| Gain from scaling for A | −12.5 | 12.5 | 0 | 0 |
| Gain from scaling for B | 12.5 | −12.5 | 0 | 0 |

The example needs only four equally weighted binary questions. Every question has eight successes, the two judges choose the **same full winner**, and their entire ranked grade sequences agree item by item. Every system succeeds half the time. The two judges even have identical counts of **both grades and the chosen name jointly**, separately for every named pair evaluated by itself. Uniform sampling gives exactly 50% at every width. By repeating with translated names on 64 questions, each system is also chosen equally often by each judge in every column of the table. Thus the reversal can arise entirely from which questions the winners handle, with identical aggregate selection shares.

## 1. Which decisions can the design change?

Let \(p=k/t\) be each system's exposure. On every item the full winner survives with probability \(p\) under every design. Hence
\[
G_D=(1-p)\left(V_*-E[Y_{\rm replacement}\mid \text{full winner absent}]\right).
\]
The distribution of questions in that conditional expectation is unchanged. All ambiguity comes from replacements, even when the marginal exposure of every potential replacement is fixed.

Suppose in addition every pair meets with the same probability \(b=k(k-1)/(t(t-1))\) as under uniform sampling. Index systems by descending rank \(r\) on the current item. The probability \(w_D(r)\) of returning rank \(r\) obeys
\[
w_D(r)\ge [p-(r-1)b]_+.
\tag{1}
\]
Indeed the probability of including it and any higher-ranked candidate is at most \((r-1)b\) by a union bound. The first two probabilities are exactly \(p,p-b\). Write \(m=\lceil(t-1)/(k-1)\rceil\) for \(2\le k<t\). Any two pair-balanced designs must share at least the mass in (1), so
\[
|V_D-V_E|\le \tau(t,k)=1-mp+\binom m2 b
\le (1-p)\frac{k-2}{2(k-1)} .
\tag{2}
\]
For the last inequality set \(u=p/b\) and \(\delta=m-u\). The exact expression is the right side minus \(b\delta(1-\delta)/2\). This is a bound on the difference *between designs*, with no accuracy assumption on the judge. In particular less than half the replacement mass can be redistributed. The bound uses balanced pairs across the roster. Two designs agreeing on some other common, nonuniform pair matrix need the rank-specific bound \([p-\sum_{j<r} b_{jr}]_+\) instead.

### Affine planes attain the bound

For \(t=q^2,\ k=q\), let \(M=q(q+1)\). Every system belongs to \(q+1\) groups and every pair to one group. In counts the common mass by rank is
\[
(q+1,q,\ldots,1,0,\ldots)/M,\qquad
\tau(q^2,q)=\boxed{\frac{q-2}{2q}}.
\]
For \(q=4\) this fixes at least \((5+4+3+2+1)/20=75\%\) of the winner distribution. Only five of the twenty units of mass remain movable. Since \(V_*\) stays fixed, a scaling sign reversal of magnitudes at least \(a\) in both directions requires \(2a\le\tau\). Reversing two judges by at least \(a\) on each side requires \(2a\le2\tau\).

Here is a one-question construction attaining (2) for every finite field of order \(q\ge3\). The points are \((x,y)\) and the groups are the ordinary affine lines, including the verticals. Assign the same ranked list of named systems to two different layouts.

* In D put the ranks in horizontal rows, one full row after another. The first point wins \(q+1\) groups and ranks 2 through \(q\) win \(q\) each. Every nonhorizontal line is now hit. Thereafter only the first point in each later row wins a group, namely its own horizontal. The **excess above (1)** is on ranks \(3,\ldots,q\) and \(2q+1,3q+1,\ldots,(q-1)q+1\).
* In E put the first \(q\) ranks on \(y=x^2\). No three lie on one line, so these ranks attain the lower counts exactly. Next put the remaining \(q-1\) points of one vertical line, in any order. Every nonvertical line now meets that vertical and every vertical already met the parabola. Thus E's excess is confined to \(q+1,\ldots,2q-1\).

The excess supports are disjoint. Put grade one on D's excess ranks and zero elsewhere to obtain \(V_D-V_E=\tau\). For a centered scaling reversal, let \(\eta\) be the probability under E of the positive ranks. Change only rank one's mean grade to \((\eta+\tau/2)/(1-p)\) by mixing binary rows in that proportion. This is feasible since \(\eta+\tau\le1-p\). It gives \(G_D=-\tau/2,\ G_E=\tau/2\).

## 2. Exact 16-system witness

Name the systems \(0,\ldots,15\). Use the following five rounds for D. Each four-character entry is a group, in hexadecimal. Permute every name by \(\sigma\) for E.

~~~text
0123 4567 89ab cdef
05af 41eb 8d27 c963
09e7 4da3 816f c52b
0d6b 492f 85e3 c1a7
048c 159d 26ae 37bf

sigma = (2 4)(3 5)(8 9)(a d)(b c)(e f)
rho   = 0 1 2 9 7 b 3 e d 4 c f 8 5 a 6
P     = {1,2,3,4,5,7,e,f}
~~~

Here \(\rho\) ranks best first. \(P\) is the passing set, invariant under the involution \(\sigma\), which also fixes both endpoints of \(\rho\). Write \(\rho^R\) for the reversed order. These orders can be implemented by assigning distinct scores. There are no judge ties.

| Item | Pass set | Judge A | Judge B | A in D | A in E | B in D | B in E |
|---|---|---|---|---:|---:|---:|---:|
| 1 | \(P\) | \(\rho\) | \(\sigma\rho\) | 13 | 8 | 8 | 13 |
| 2 | \(P\) | \(\rho^R\) | \(\sigma\rho^R\) | 9 | 4 | 4 | 9 |
| 3 | \(P^c\) | \(\sigma\rho\) | \(\rho\) | 12 | 7 | 7 | 12 |
| 4 | \(P^c\) | \(\sigma\rho^R\) | \(\rho^R\) | 16 | 11 | 11 | 16 |

Entries are numbers of correct answers out of 20 groups. To verify them, the first two A orders have these counts of groups won in rank order, with trailing zeroes suppressed.

~~~text
rho      D  5 4 4 2 2 0 2 1
         E  5 4 3 3 1 3 0 0 1
reverse  D  5 4 3 2 3 0 1 0 1 1
         E  5 4 3 3 1 1 0 2 0 0 1
~~~

Take the dot product with the grade string 0110101101010100 or its reverse. Applying \(\sigma\) to the order swaps D and E payoffs since it preserves grades. Complementing grades subtracts each count from 20. No response, score or judge order changes **between layouts**.

### What exactly is held fixed, and how many questions?

* **One item**, row 1 alone, gives the sharp ranking reversal. A beats B by \(5/20\) under D and loses by \(5/20\) under E. The judges have identical grade strings by rank. The sign of the scaling gain for one judge cannot reverse with one binary item since its full winner is either correct or incorrect.
* **Two items**, rows 1 and 3, give the first table, both reversals at their sharp magnitudes and identical 50% standalone means. The rank grade strings complement across the two items and agree across judges on each. Thus uniform sampling of any width returns 50% for each judge. These facts remain true on all four items.
* **Four items** add identical pair contingencies **between judges**. Fix any two names \(i,j\). In the two items with grade vector \(P\) each judge prefers \(i\) exactly once, \(j\) exactly once. The same holds with \(P^c\). Thus the joint table of \((Y_i,Y_j,\text{winner of the two})\) agrees, even conditional on the full grade vector. This does not require the judges to agree on each comparison on each item. Separately, **between layouts** the numbers of co-occurrences of every pair agree on each item because each pair meets exactly once. All pair evaluations in isolation are unchanged when switching layout for a fixed judge.
* Four is minimal for a strict **judge** reversal with identical named-pair contingencies and equal individual means on equal-weight binary items. With at most three items each system has the same integer pass count, hence either all are constant or each system has just one pass or just one failure. For any pair, each of the two mixed-grade patterns can occur at most once. Identical contingencies force agreement on every mixed-grade comparison itemwise. A menu whose two winners differed in grade would contradict that pair's agreement.
* **64 items suffice** to also make every named winner share uniform, including at full width. Repeat the four rows for each of the 16 relabelings \(j\mapsto j\mathbin{\mathrm{xor}}a\), applying it to grades and both rankings, with the same D and E throughout. Each relabeling preserves each layout as a set of groups. This follows by inspecting the group lists, or because D consists of cosets of binary subspaces and \(\sigma\) is binary linear. Each winner is carried to every identity exactly once over the translations, and all prior agreements are preserved. Uniform full shares alone would require a multiple of 16 equally weighted items. No minimality claim for 64.

The four rows are enough for the ranking and scaling statements. The translated version makes the intervention especially stark. Each judge's selected-system frequencies match across layouts and its targeting of questions changes. No statistical sample-size claim follows from these finite constructions.

**Above-chance variant.** Mix the translated example equally with 64 easy items. On each, have both judges rank the passing set \(\{0,1,2,3,4,5,8,e\}\) above the rest, with the same strict order, and translate this construction evenly over the 16 names. The set meets every group in both layouts. Now each judge ranks a correct answer over an incorrect one 75% of the time, every system still has mean 50%, full accuracy is 75%, the two layouts yield 81.25% and 68.75% for A and the reverse for B, and uniform-four accuracy is \(19/26\). The named-pair and winner-share agreements remain exact.

### Three or two candidates per group

For \(q=3\) there are nine systems in twelve triples. The exact diameter is \(1/6\), allowing opposite scaling gains of \(1/12\) and opposite judge advantages of \(1/6\). Here is a smaller check using coordinates in \(\mathbb F_3\), with name \(3y+x\). Use all lines in D, permute by \(\sigma=(1\ 4)(2\ 5)(7\ 3)\) for E, take \(\rho=(0,1,2,6,7,8,4,3,5)\) and \(P=\{1,2,4,5\}\). Use the two-item construction above. For \(q=2\) the six groups are precisely all pairs. No layout can change payoff.

If instead **16 names remain fixed**, a once-per-pair partition into triples is impossible, both because 16 is not divisible by 3 and because each name needs 15 partners, two per appearance. For fractional pair-balanced triples (2) is exactly \(1/5\). Designate a band of eight names. Draw \(0,1,2,3\) from that band with probabilities \((2,1,7,0)/10\) or \((0,7,1,2)/10\), filling uniformly inside and outside. These laws match the uniform first two factorial moments of the count, hence every singleton and pair exposure. Put the band first in judge order and give all its non-leading answers grade one and all outside grade zero. The only difference is the \(1/5\) probability of missing the band. For pairs, a uniform-pair design is always unique.

## 3. A diagnostic computable before seeing grades

Let \(p_{ij}^D\) be the probability that the judge under schedule D returns name \(j\) on item \(i\), always holding the judge fixed when comparing schedules. For affine layouts, count groups won and divide by \(M\). With normalized item weights \(\lambda_i\), put
\[
d_{ij}=p_{ij}^D-p_{ij}^E,\qquad
T=\sum_i\lambda_i\sum_j[d_{ij}]_+.
\]
This \(T\) is average total variation of the two winner distributions, bounded by (2). It is the sharp grade-free bound on \(|G_E-G_D|\), obtained by assigning grade one precisely where \(d_{ij}>0\). This assumes freely variable binary grades. Restrictions such as identical grades for duplicate answers can tighten the bound by pooling \(d\) within grade-linked classes before taking positive parts.

For \(T>0\) let \(\mu_+,\mu_-\) be mean grades weighted by \(\lambda_i[d_{ij}]_+\) and \(\lambda_i[-d_{ij}]_+\), respectively, both normalized by \(T\). Then
\[
G_E-G_D=V_D-V_E=T(\mu_+-\mu_-).
\tag{3}
\]
The layout can move substantial mass with little effect if the replaced and replacing choices are equally good. Conversely small \(T\) rules out large payoffs before grade access. Do this after averaging winner probabilities over any prescribed judge mixture, to allow cancellation for the same answers. For the interaction comparing judges A and B, replace \(d\) by \(d^A-d^B\) before taking positive parts, yielding a sharp bound of at most \(2\tau\).

For a mechanism check, decompose \(T\) and the numerator of (3) by winner rank. A group is won by rank \(r\) unless its group contains a better answer. In an affine layout the exact excess above (1) at ranks \(r\le q+2\) is
\[
\#\text{higher-ranked systems}-
\#\text{distinct groups in which they meet rank }r .
\]
Beyond \(q+2\) the excess is just the number of wins. Grouping several superior rivals together can free an otherwise blocked answer to win elsewhere. This explains why the first two ranks have identical exposure as winners and why looking only at the highest scores can miss the entire mechanism.

**Operational comparison.** Freeze a high-payoff and a low-payoff permutation on history, using the same groups before renaming. Interpret the low one as a stress case. The uniform mean over all permutations is exactly the uniform \(k\)-subset value, since each fixed group becomes a uniform subset. Include this reference and historical-selection-independent layouts. On assessment report both scaling gains and the paired difference, separating \(T\) from the replacement quality gap. Paired improvement over the uniform reference and a sign reversal answer different questions. Even if the historical extremes fail to transfer, (3) shows whether the experiment could move enough choices to matter. Treat the question, or linked group, as the unit of uncertainty. The twenty groups are an exact integration over design choices for that question.

## 4. Intrinsic immunity and a local intervention

An exact test explains when *every* layout change is powerless. Let \(f(S)\) be the mean payoff from the fixed \(k\)-set \(S\). The same result applies to a difference of judges. For \(k=q\ge3,t=q^2\) these conditions are equivalent.

1. Every permutation of one fixed finite-field affine plane gives the same mean payoff.
2. Every distribution on \(k\)-sets with uniform pair exposures gives the same payoff.
3. On the \(k\)-sets \(f\) is a sum of fixed singleton and fixed pair terms plus a constant.
4. For any three disjoint pairs of names and any \(k-3\) other fixed names \(F\), the alternating sum over the eight menus choosing one from each pair satisfies
   \[
   C=\sum_{e\in\{0,1\}^3}(-1)^{|e|}
     f(F\cup\{x_{1e_1},x_{2e_2},x_{3e_3}\})=0 .
   \tag{4}
   \]

**Specialization to winners.** On each item mark the better endpoint of each pair. The contribution to (4) vanishes unless all three marked names precede every unmarked one and all of \(F\). To see this, consider the worst marked name \(u\). If one of the other pairs has both endpoints above it, or the fixed group has a superior answer, changing its pair has no effect. In the surviving case let \(v\) be the best among the unmarked names and \(F\). Cancellation over \(u\)'s pair kills all terms with another marked name present. What remains is \(Y_v-Y_u\) times the parity sign of the all-unmarked choice. Average these contributions with the usual item weights.

For one fixed item, intrinsic immunity therefore holds **iff all grades at ranks \(3,\ldots,t-k+1\) are equal**. Sufficiency follows from the first two fixed winner weights. For necessity take adjacent ranks \(r,r+1\) in this interval as the third pair, use two better names each paired with one worse than \(r+1\), and choose the \(k-3\) fixed names also below \(r+1\). Enough lower ranks exist since \(r\le t-k\). Then (4) is exactly the adjacent difference up to sign. For multiple items, cancellations are possible. Grading every tail answer equally on each item is sufficient and in general stronger than necessary.

**Proof and eight-layout intervention.** Conditions 3, 2 and 1 follow in that order by averaging. To prove \(1\Rightarrow4\), place \(F\) and the first member of each pair on the line \(y=0\) with the three pair positions at abscissas \(0,1,c\), \(c\ne0,1\). Place the corresponding partners at \((0,1),(1,1),(0,c)\). Only the original line meets all three pairs. Two original endpoints determine it. The line through the first two partners is parallel to it. The first and third partners determine the vertical at zero, missing the second original endpoint. The second and third partners determine a line missing the first original endpoint. The partners are noncollinear. Complete the layout arbitrarily. Take all eight permutations that swap within any subset of the three pairs. In the alternating sum of layout payoffs every other line cancels because it misses a pair. The result is exactly \(C/M\). Hence a nonzero contrast can always be witnessed by two layouts in this small intervention. The even-minus-odd average of the eight equals \(C/(4M)\). The intervention is explanatory, with limited amplitude on its own.

For \(4\Rightarrow3\), the following elementary proof also covers other exposure orders. Form the matrix with columns indexed by \(k\)-sets and rows by subsets of size through \(d\), marking inclusion. Its nullspace consists of signed menu masses preserving those exposures. It is spanned by alternating choices on \(d+1\) disjoint pairs with \(k-d-1\) fixed names. Each such choice cancels against every row. To prove spanning, induct on the universe size. At \(d=0\) use differences along paths of single replacements between \(k\)-sets. If \(k\le d\) the matrix includes singleton cells for each \(k\)-set. If \(t-k\le d\) exclusion of a \(t-k\) set isolates a cell by inclusion-exclusion. Otherwise restrict null masses to the cells containing name \(t\) and delete that name. This restriction preserves moments through \(d-1\) on \((k-1)\)-sets. Expand it by induction. Each resulting trade uses \(k-1+d\le t-2\) of the \(t-1\) remaining names, so an unused name is available. Use that name and \(t\) as one more pair to lift the trade. Subtract these lifts, leaving only cells excluding \(t\). Apply induction on those cells. Hence orthogonality to (4) puts \(f\) in the row span at \(d=2\), as required.

The general design-space spanning results have prior art. [Ghorbani, Kamali and Khosrovshahi, Theorem 4](https://www.sciencedirect.com/science/article/abs/pii/S0097316524001080) covers the affine case since \(q^2\ge5(q-3)+6\), and describes classical minimal-trade bases. The direct eight-layout cancellation above is useful for construction. The application is the changed winner mass, its sharp diameter and the reversals under simultaneous controls. No priority claim is made for the linear span result.

## 5. Marginals alone and a second pair-balanced intervention

**Same individual exposure alone.** Let \(t=k^2\) and put names in a square in historical order. Design D samples one row uniformly. Design E independently samples one name from each row. Both include each system with probability \(1/k\). On an item where the judge orders answers row by row, D's winner is uniform on the first column, E's on the first row. They overlap only at the full winner. Give the rest of the first column grade one and the rest of the first row grade zero. Let the first position's grade be zero and one on two equally weighted items. Then \(G_D=-(1-1/k)/2\), \(G_E=(1-1/k)/2\), the largest simultaneous reversal possible with only individual balance since the leading rank has mass \(1/k\) in both. This works even for groups of two. Randomizing the judge's row order and the common within-row column order across items, with the grades carried along, makes every named system equally good and equally often chosen under both designs. The two menu distributions remain fixed.

**A strength-two alternative without an affine plane.** Let \(u=(t-1)/(k-1)\) be integral with \(k\ge3,\ t-k\ge3\), \(s=u+1\), \(l=\min(s,k)\), \(\mu=sk/t\). Mark a historical band of \(s\) names before deployment. Draw \(N\) names uniformly within it and \(k-N\) uniformly outside, independently given \(N\). The following count laws both have \(E N=E[N(N-1)]=\mu\), exactly the first two factorial moments under a uniform menu. Hence all singleton and pair exposures are correct, including mixed pairs by fixed size.

* The first law uses \(N=0,2\), with \(\Pr(N=2)=\mu/2\).
* The second uses \(N=1,2,l\), with probabilities \(l(2-\mu)/(l-1),\ ((l-1)\mu-l)/(l-2),\ (2-\mu)/[(l-1)(l-2)]\).

These are feasible since \(l\ge3,\ l/(l-1)\le\mu\le2\) and \(t-s\ge k\), by substitution of \(t=(k-1)u+1\). If the band is top-ranked on an item, the laws differ in the chance of missing it by \(1-\mu/2=\tau(t,k)\), attaining (2) by making exactly that band good. For \(t=31,k=4\) this uses an 11-system band with count probabilities \((9,0,22,0,0)/31\) and \((0,24,4,0,3)/31\). The diameter is \(9/31\). For actual varying orders, the exact winner probability of name \(j\) conditional on \(N=n\) is
\[
\frac{\binom{h_j}{n-c_j}\binom{l_j}{k-n-1+c_j}}
{\binom{s}{n}\binom{t-s}{k-n}},
\]
where \(c_j\) marks band membership, \(h_j,l_j\) count **lower-ranked** names inside and outside it, and infeasible binomials vanish. This takes a single reverse pass per count and needs no menu enumeration.

## 6. Exact layout variance and transfer from history

For \(t=16,k=4\), let \(f,g\) be arbitrary real payoffs indexed by the \(N=1820\) four-name menus. They can be history and assessment averages of a fixed judge or two contrasts. In the same coordinate system, let \(F,G\) denote their means on the 20 groups of one common uniform random permutation of the affine plane. Let \(W_j f\) give the sums of \(f\) over menus containing each fixed \(j\)-subset, including \(W_4=I\). Write \(h_f,h_g\) for residuals after projection off the span of all pair indicators. This span contains constants and singleton indicators.

**Exact covariance.**
\[
\boxed{\operatorname{Cov}(F,G)=
\frac{154\langle h_f,h_g\rangle+
 8\langle W_3h_f,W_3h_g\rangle}{3300N}.}
\tag{5}
\]
Inner products are sums. This gives the useful bounds
\[
\frac{7}{150}\operatorname{mean}(h_f^2)
\le \operatorname{Var} F
\le\frac{39}{550}\operatorname{mean}(h_f^2).
\tag{6}
\]
Both constants are sharp over arbitrary menu payoffs. This quantifies the immunity result. Variation that survives removing all pair and singleton effects leads to a comparably scaled schedule sensitivity.

*Proof.* The deleted components have fixed schedule means. Given one uniformly random group in a uniformly relabeled plane, of the twenty groups one is itself, three are disjoint and sixteen intersect it once. The corresponding categories have \(1,495,880\) possible menus, respectively, by direct counting. Within each category symmetry makes the other group uniform. Let \(R_i\) be the sum of \(h_f(S)h_g(T)\) over ordered menu pairs with intersection size \(i\). Then
\[
20N\operatorname{Cov}(F,G)=R_4+3R_0/495+16R_1/880.
\]
Writing \(M_j=\langle W_jh_f,W_jh_g\rangle=\sum_i\binom ijR_i\), the first three \(M_0,M_1,M_2\) vanish. Binomial inversion gives \(R_4=M_4,\ R_1=3M_3-4M_4,\ R_0=M_4-M_3\), proving (5). Alternatively for centered inputs without projection the numerator uses \(154M_4+8M_3-5M_2+2M_1\).

The triple loads \(v=W_3h_f\) sum to zero over triples containing any pair, since each quartet containing that pair contributes twice. Then \(W_3W_3^\top v=10v\). Its diagonal contributes \(13v\), and the other triples meeting any given triple in a pair contribute \(-3v\). Hence \(\|v\|^2=\langle W_3^\top v,h_f\rangle\le\sqrt{10}\|v\|\|h_f\|\), giving (6). A product of three disjoint differences of membership indicators attains the upper constant. It is orthogonal to pair terms by swapping an untouched pair, and is in the triple span by expansion. A product of four such differences attains the lower constant as all its triple sums vanish. For three-name groups in the nine-system plane the analogous coefficient is exactly \(1/8\). Indeed the same count gives \(1/12\) times \(1-2/20+3\cdot9/45\).

For a centered \(f\), the coefficients of the pair projection in the executable are \(c_{ij}=((W_2f)_{ij}-12(C_i+C_j))/66\), \(C_i=(W_1 f)_i/78\). The pair Gram matrix has entries \(91,13,1\) for identical, intersecting and disjoint pairs. Summing the equations first over all pairs, then over each star, gives \(\sum c_{ij}=0\), \(\sum_{j\ne i}c_{ij}=C_i\) and the formula above.

**Implications.** A nonzero layout SD \(\sigma\) guarantees a gap of at least \(2\sigma\) between some layouts. For winner payoffs in fractions write \(\tau=1/4\), \(\bar F=E F\), and define \(a=\bar F-\min F,\ b=\max F-\bar F\). Then \(a+b\le\tau\) and \(ab\ge\sigma^2\) by averaging \((F-\min F)(\max F-F)\ge0\). Hence both \(a,b\) are at least \((\tau-\sqrt{\tau^2-4\sigma^2})/2\). A full-roster utility strictly closer than that to the uniform-quartet mean certifies existence of opposite scaling signs. These statements concern the finite table being analyzed.

For a simple history-only rule draw two independent layouts and deploy the first with probability \(1/2+(F_1-F_2)/(2B)\), where \(B\) is any known upper bound on historical layout differences. Use the second otherwise. Deployment's expected improvement over a random layout is **exactly** \(\operatorname{Cov}(F,G)/B\), by expanding the expectation of \((F_1-F_2)(G_1-G_2)/(2B)\). For payoffs on a 100-point scale \(B=25\) suffices, and 50 for differences of two judges. Identity labels must be aligned across history and assessment. A positive covariance predicts benefit for this specific randomized rule. It need not predict success of a deterministic extreme search.

**Implementation.** In [exposure.py](exposure.py), layout_covariance and layout_variance take vectors in lexicographic order on the 1,820 groups. The results are analytic population moments evaluated in double precision. For per-item variances sort grades by each item's fixed judge order first. Random layout symmetry makes names irrelevant for a single item's variance. The first two ranks have fixed mass, ranks after 13 never win, and centering the remaining grades on rank 13 leaves a fixed ten-dimensional quadratic form. The item_variances helper evaluates it without grouping repeated grade words. For a whole panel compute variance from its weighted mean menu vector. Averaging individual variances loses cross-item covariance. The item_covariances helper keeps names aligned to compare individual outcomes with a fixed menu vector.

These constructions prove sharpness in the stated regimes. Equation (2) is only asserted as an upper bound for remaining sizes. The finite calculations are reproduced with `python3 -B -m rank2.exposure` from the ranking checkout, using no external inputs.
