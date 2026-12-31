# What extra information repairs a pair leaderboard?

**A practical release.** If the lab already has an indexed pair table, append two small counts and at most two within-prompt candidate indices per judge and prompt. This identifies every uniform best-of-K accuracy even with raw ties and pooled reporting. If fixed candidate identities must be chosen in advance, a sharp alternative on a prompt with 16 passes and 16 failures is to append 15 pass totals and the tie count of one of those passes, provided the prompt mean is already known. With only combined half-credit totals, 30 candidate totals are necessary and sufficient. With only prespecified individual pair outcomes, the sharp number is 28. All three lower bounds hold separately for **every K from 3 through 32**.

These are conditional reporting costs. If starting from cached scalar scores, directly reporting the desired utility or a ranked grade profile is simpler. No inverse calculation is needed in that case.

## Observation model

Use the [indexed experiment](unequal.md) with independent file choices across prompts, uniform positive exposure per grade, and file differences spanning rectangle contrasts. For P passes and N failures let \(T=P+N\). A homogeneous list is free. Scores are scalar and common to all files on that prompt. Write \(W_{ij}=2,1,0\) when pass i beats, ties or loses to failure j. Doubled credits avoid fractions. The indexed reports determine

\[
C_{ij}=W_{ij}-W_{i0}-W_{0j}+W_{00}.
\]

For example, at grid margins use the all-ones file and a unit swap for each nonanchor rectangle, varying one prompt at a time. This costs at most \(1+\sum_r(P_r-1)(N_r-1)\) pooled totals. A local report, or a promptwise full-grid accuracy in addition, determines \(S=\sum W_{ij}\). A pooled report alone need only determine a weighted sum of the S values. The repairs below explicitly indicate where S is needed. A single complete grid total without rectangle information is a different experiment.

Deployment samples K slots uniformly without replacement and averages uniformly among tied maximum-score slots. The expected grade at rank t under uniform tie ordering is \(y_t\), the pass fraction of the score block containing t. Then

\[
F_K=\frac{\sum_{t=1}^T y_t\binom{T-t}{K-1}}{\binom TK}.
\]

All \(F_K\) and the profile y determine each other by triangular inversion starting at \(K=T\). Mixed blocks matter. Averaging two opposite deterministic grade orderings of a block generally gives the wrong tie profile. At K=1 labels suffice and at K=2 the numerator is \(\binom P2+S/2\). The lower bounds concern K ≥ 3. They allow arbitrary latent orders. Sharing scores across repeated texts can restrict the adverse examples. The upper bounds still apply with multiplicities.

### A useful separation test

Suppose two profiles have equal S and labels. Their difference d has zero sum and zero first moment. If its nonzero signs are \(+,-,+\) and \(d_1>0\), the first profile has strictly higher accuracy at **every** K ≥ 3. Indeed the first prefix sums can change from positive to negative only once and have sum zero. Their own prefix sums \(H_j\) are nonnegative, \(H_1>0\), \(H_{T-1}=0\). Twice summing by parts gives numerator difference

\[
\sum_{j=1}^{T-2}H_j\binom{T-j-2}{K-3}>0.
\]

The argument works with sums of profiles on equal-length lists. At K=3 any nonzero H suffices.

## 1. Two counts with data-dependent references

This compact repair needs only C, even if S is hidden. Use an index of a highest-scoring pass a and a highest-scoring failure b. Report the comparison of a with b as a three-way flag. Give indices relative to the labeled candidate table. A maximum row sum and minimum column sum furnish valid representatives if only the pair matrix remains.

* **Pass strictly wins.** Give a, the number u of passes strictly above b, and the number v tied with b. Omit b.
* **Failure strictly wins.** Reverse the grades and give b and the symmetric two counts.
* **Tie.** Give a and b, the number u of passes tied with b and the number v of failures tied with a.

**Proof for a strict pass win.** Row a is all twos. Subtract its contrast row from each row of C, then subtract each resulting row's minimum. This recovers \(D_{ij}=W_{ij}-\min_j W_{ij}\). The u rows with minimum two have all-zero D. Choose any u such rows including a. If every D row is zero, v other rows have minimum one, the rest zero. Otherwise rows with minimum one have maximum D equal to one and support precisely on the failures strictly below b. Every other row with maximum D one has its support inside this set, since it ties only the lowest failures. Consequently choose v maximum-support rows among those with maximum D one. Equal-size tied choices are identical D rows by scalar monotonicity. Set remaining minima to zero. This reconstructs W up to relabeling within grade.

**Proof for a tie.** Recenter C at a,b to obtain \(D_{ij}=W_{ij}-W_{ib}-W_{aj}+W_{ab}\). Every top pass has a zero D row and every top failure a zero D column. Mark any u zero rows and v zero columns including a,b. With indicators \(g_i,h_j\) for these marks, reconstruct \(W_{ij}=D_{ij}+1+g_i-h_j\). Different choices permute identical D rows and columns. No candidate identities below the anchors are required in the message.

**Storage order is sharp.** This takes \(O(\log T)\) additional bits per prompt. Even with S known, at least \(\lfloor\max(P,N)/2\rfloor+1\) symbols can be needed at K=3. Take P ≥ N by reversing grades if necessary. Score a passes above all failures, a below them and the other passes tied with every failure. Vary a from zero through \(\lfloor P/2\rfloor\). Every file has accuracy one half. Increasing a raises the K=3 accuracy strictly by the separation test. Thus logarithmic storage is necessary even with coprime counts. This bit bound concerns a single prompt and the K=3 or all-budget target. Releasing just a single desired aggregate accuracy is always an option.

## 2. Sharp costs for prespecified candidate marginals

A **combined** record gives the doubled sum of all credits incident to a designated candidate. A **split** record also reports the number of its raw ties, equivalently its separate strict wins and ties. For each mixed prompt write \(s=\min(P,N)\).

| Permitted reports | Sharp number with S already known | Sufficient for |
| --- | ---: | --- |
| Combined records only | \(P+N-2\) | Labeled W |
| Combined or split records, \(s\ge2\) | \(s-1\) records, just one split | Every uniform K |
| Combined or split records, \(s=1,T\ge3\) | 1 split | Every uniform K |

All counts are for **prespecified identities**. Measurements of a designated subset may be selected after seeing the labels, before the judge outcomes. The proof of necessity even permits all queried records to be split in the second and third rows.

### Combined records

With S known add back the one missing marginal on either side. Double-centering C yields the double-centered W, and the marginals give back its additive terms. **Even pooled reports suffice at the same cost for P,N ≥ 2.** Between compatible matrices write \(\delta=\Delta S/(PN)\). At each measured row and measured column their cell difference is \(-\delta\), so \(\delta\) is integral. At the missing row and column intersection the difference is \((P+N-1)\delta\), which must have absolute value at most two. Thus \(\delta=0\).

Conversely if two passes are unreported, compare an all-tied order with one in which just those passes are moved respectively above and below all failures. Every indexed total, every failure marginal and every other pass marginal agrees. The separation test applies. Reverse grades for two missing failures. This explains the failure of one-sided half-credit margins, even if all rows' pair accuracies are supplied.

### A single tie count changes the answer

Take the smaller grade as passes, complementing and transposing the matrix if necessary. Report \(P-1\) pass totals, with a tie count at pass zero, and obtain the last total from S. With \(r_i=\sum_j W_{ij}\),

\[
W_{ij}-W_{0j}=C_{ij}+\frac{r_i-r_0-\sum_h C_{ih}}N.
\]

Hence each column profile \(D_{ij}=W_{ij}-\min_i W_{ij}\) is known. So is the histogram of credits at pass zero.

To recover the missing column minima, columns of height two have minimum zero. Height-one columns have one of two forms. A column of minimum zero ties the highest passes and beats all others. A column of minimum one ties the lowest passes and loses to all others. Their D supports are respectively the set of highest passes and the complement of the lowest passes. If two distinct supports occur the smaller has minimum zero and the larger minimum one. If only one support occurs, the number of each orientation follows from the remaining tie count at pass zero, because exactly one orientation ties that pass. Flat columns can be constant one only when every column is flat. Otherwise flat columns are all zeros or all twos, with their counts determined by the remaining strict wins at pass zero. When every column is flat the anchor histogram already solves the problem. Arbitrary choices among identical D columns only permute labels.

**Fixed star alternative.** Instead of pass totals, retain the P individual outcomes at one fixed failure. They give \(W_{i0}-W_{00}\) directly and hence the same relative column profiles. S recovers \(r_0\) by summing those differences across the matrix. One tie count at a fixed pass again suffices. For N ≥ 3 the star alone can fail by changing two unobserved failures around an otherwise all-tied list.

**Sharpness with split records.** If at least two passes and two failures are unmeasured, reserve the final two of each. In the following matrices repeat the first row and first column \(P-2,N-2\) times respectively, including zero copies. The other rows and columns appear once.

\[
A=\begin{pmatrix}0&0&1\\1&2&2\\0&0&1\end{pmatrix},
\qquad
B=\begin{pmatrix}0&1&0\\0&2&0\\1&2&1\end{pmatrix}.
\]

Scalar scores for the three pass types and three failure types are respectively \((0,2,0),(2,1,0)\) for A and \((0,1,2),(2,0,2)\) for B. Both matrices give the same split records for every measured candidate. Their difference is additive, with zero grid sum. The profiles are

\[
\begin{aligned}
y_A&=((1/(N-1))^{N-1},0,((P-1)/P)^P),\\
y_B&=((1/N)^N,1,((P-2)/(P-1))^{P-1}).
\end{aligned}
\]

Superscripts denote repetitions. The separation test gives a strict gap at every K ≥ 3. In particular a prespecified pass and failure with both split totals do **not** resolve general raw ties. For singleton grades use the all-tied example with two unmeasured opposite slots.

**Pooled split-record cost.** For R equal-weight prompts of common composition with \(s\ge2\) the sharp total is \(Rs-1\) records. Supply all s on the smaller side except on the last prompt, where its S follows by subtraction. For necessity every prompt needs at least \(s-1\). A prompt with exactly that many must use them all on one smaller side, leaving one candidate there unmeasured. If two prompts are this cheap, use one gain and one compensating loss on those unmeasured candidates. When both are passes, move a pass from below all failures to the front on a failures-first list, and another from the front to the end on a passes-first list. The aggregate grade-profile change is \(e_1+e_T-e_{N+1}-e_P\), with \(e_t\) a unit vector. All measured split records agree, shifts cancel, and the separation test applies. Reverse grades for two failures. Opposite measured sides require P=N. For the compensating failure move use \(0^{N-1}1^P0\) changed to \(0^N1^P\), giving the same aggregate difference.

### What if there is no indexed table?

Both complete, even **anonymous**, histograms of combined candidate margins suffice on their own. Peel one pass if its row sum is 2N and subtract two from every column. Peel a failure if its column sum is zero. Otherwise the top is mixed with \(\min_j c_j\) passes and \(2N-\max_i r_i\) failures, where c denotes column sums. Remove those maximum rows and minimum columns and update the remaining column sums. This reconstructs the grade profile. Also, split records on every pass alone assign each pass its number of strictly higher and tied failures. Sort these pairs of counts by pass score, using strict comparisons then tie information, to recover all mixed blocks and pure runs. These alternatives need no assignment file. They help distinguish what the indexed table actually contributes.

## 3. Sharp costs for prespecified individual comparisons

Let G be the bipartite graph of measured ternary outcomes. Include all vertices, even isolated ones. For each connected component h with \(p_h,n_h\) slots of each grade put \(d_h=Np_h-Pn_h\).

**Local criterion.** Every fixed K ≥ 3 has the same sharp condition for identification. All subset sums of the d values must be distinct, except that the empty and full sets both sum to zero. When the test holds the entire labeled W is identified. When it fails, two compatible matrices strictly disagree at every K ≥ 3 simultaneously.

**Proof.** Between compatible matrices the difference is additive by C. A zero difference on each edge gives an integer potential \(z_h\) per component, with differences \(z_{h(i)}-z_{h(j)}\) between pass i and failure j. Local agreement requires \(\sum_h d_h z_h=0\). If the potential range exceeds two, both extreme components must be isolated vertices on the same side, since every opposite-side difference is at most two. These two equal weights already violate the test. Otherwise translate to potentials in \(\{0,1,2\}\). A nonconstant solution is exactly a nontrivial equal-sum relation by subtracting one and using the negative and positive supports. Conversely any collision gives such a solution by subtracting the two subset indicators and adding one.

For a nonconstant ternary solution give pass i score \(1-z_{h(i)}\) and every failure zero in the first world. Give every pass zero and failure j score \(z_{h(j)}-1\) in the second. The matrices have entries \(2-z_{h(i)}\) and \(2-z_{h(j)}\). They agree on every probe and every indexed total. Let \(p_v,n_v\) denote counts at potential v. The first profile is one outside a middle interval with \(p_0\) leading and \(p_2\) trailing passes, and \(p_1/(p_1+N)\) inside. The second is zero outside a middle interval with \(n_2\) leading and \(n_0\) trailing failures, and \(P/(P+n_1)\) inside. The difference can be negative only on the overlap, where it is constant. It is strictly positive at rank one. Indeed \(Np_0-Pn_0=Np_2-Pn_2\) forces at least one of \(p_0,n_2\) positive, and if just one is positive the other profile cannot meet it at that endpoint without all potentials being equal. The separation test finishes the proof.

### Closed form for balanced prompts

For \(P=N=m\ge2\) the sharp minimum number of probes is

\[
\boxed{2m-c_*,\qquad c_*=\max\{c\ge2:2^{c-1}+c-2\le m\}.}
\]

Divide the weights by m. For c components write D for the sum of positive weights. The \(2^c-1\) distinct sums lie in \([-D,D]\), giving \(D\ge2^{c-1}-1\). There can be at most one isolated vertex. Two on the same side give identical weights and two opposite ones a proper zero-sum subset. Thus at least c−1 mixed components contribute at least one slot per grade beyond the weight imbalances. Hence \(m\ge D+c-1\). Connecting c components needs \(2m-c\) edges.

Attain equality with positive weights \(1,2,4,\ldots,2^{c-2}\) and one negative compensator of magnitude \(2^{c-1}-1\). Make weight one an isolated pass, realize each other positive weight w with \(w+1\) passes and one failure, and put the remaining slots into the negative component. Connect each component by a tree. Ordinary binary uniqueness gives the criterion. In particular at m=16 only four components are possible, attained with 28 edges.

### Pooled balanced prompts

For equal weights and common \(m\ge2\), form the subset sums in each prompt with its full subset omitted. **Every tuple of these choices must have a distinct pooled sum.** Necessity and sufficiency follow by the same potential argument. To check separation of the pooled witness, first handle any local collision on that prompt alone. Otherwise every prompt has an edge. Each middle interval above has length at least m, so the profile difference decreases weakly on ranks 1 through m and increases weakly on ranks m+1 through 2m. This holds after summing over prompts. If the aggregate were identically zero, every contributing interval indicator would have to be constant on each half. Then each grade has a single potential per prompt, and its measured edge equates the two. This contradicts a nontrivial collision. The zero sum and first moment therefore force signs \(+,-,+\) with positive first entry. The separation test applies.

A repeated graph on at least two prompts must be connected, since otherwise one can exchange two subset choices between prompts. Even allowing a different graph per prompt, nearly a full spanning tree is necessary on every prompt. With q disconnected prompts and \(E=\sum_r(c_r-1)\) total edge savings below one tree per prompt, uniqueness requires

\[
2^E(3/2)^q\le\prod_{r:c_r>1}(2^{c_r}-1)
\le 2q(m-1)+1.
\]

Here the last bound uses the sum of the individual D ranges. For q positive this implies \(2^E<16m/9\) by maximizing \(2q(2/3)^q\). A forest from the local construction on one prompt and trees elsewhere comes within two edges of this bound over the **entire panel**.

At m=16 the exact minimum is \(31R-3\). The range bound permits at most four savings. The short exhaustive integer check in test_sixteen_pooled_optimum rules out four. The possible lists of disconnected component counts are (5), (4,2), (3,3), (3,2,2), (2,2,2,2). For each c enumerate distinct positive weights and distinct magnitudes of negative weights with equal sum D. They must obey \(D+c-\mathbf1_{\{\text{a unit weight occurs}\}}\le16\). Keep only the sets with \(2^c-1\) distinct sums and test whether adding the next set multiplies cardinalities. None of the five lists works. This proof uses synthetic integer enumeration only.

## 4. The difference under strict comparisons

With a common strict order for pair decisions and deployment let \(g=\gcd(P,N)\). Local indexed observations restrict possible grade words to cuts after blocks of \(P/g\) passes and \(N/g\) failures by the [rotation lemma](theory.md). One fixed pass beating w failures can report the single bucket

\[
\left\lfloor\frac{w\bmod N}{N/g}\right\rfloor.
\]

This has g values. A nontrivial admissible cut shifts every pass's residue by a nonzero multiple of \(N/g\). Equivalently, rectangle contrasts already give relative pass residues, so one bucket distinguishes any remaining word changes. The alphabet is sharp even for K=3. Repeat the block \(1^{P/g}0^{N/g}\) exactly g times and replace one block by the word swapping its middle pass–failure boundary. The g rotations by whole blocks preserve all local totals, and each defect location changes the successful-subset numerator by a different \(\binom{T-t-1}{1}\) at K=3, with t its first swapped position.

For strict individual probes the local sharp cost is zero if g=1, otherwise \(s-s/g+1\). Use a star touching that many members of the smaller grade. Any proper balanced union of components would need at least \(s/g\) slots both inside and outside on that side, which the star precludes. The binary rotation proof shows any word change needs such a union. Conversely fewer edges leave \(P/g,N/g\) untouched slots respectively. Mark those slots. Give the marked passes all wins and the others none, then give all passes wins only against marked failures. All probes and local totals agree. Their profile difference passes the same separation test for every K ≥ 3. At 16+16 this is 16 individual probes compared with 28 under raw ties.

**Adaptive caveat.** If the next edge can depend on the indexed table and earlier answers, the graph optimum above is an upper bound. Under raw ties even a fully adaptive, always-exact rule needs at least \(\max(P,N)-1\) probes on an all-tied prompt. Otherwise at least two vertices on the larger side remain untouched. Moving those two above and below every opposite candidate preserves that entire transcript and the indexed reports while changing every K ≥ 3. This leaves a gap between the adaptive lower and upper bounds.

## 5. Code and scope

[repair.py](repair.py) implements all three decoders, an anonymous-margin decoder, a fixed-star variant, the sharp balanced forest, and constructive collision tests for local and balanced pooled graphs. Recovered matrices are representatives up to within-grade relabeling except where explicit labeled recovery is stated. The decoders assume exact, scalar-consistent inputs. The sharp tables assume prespecified probes. Joint preference judges and noisy rounded margins require separate analysis.

Run `python3 -B -m unittest rank2.test_repair -v` from the checkout. The synthetic tests cover every labeled weak order through six slots up to agreement in W, compare all K values with explicit subsets, check all graphs on several small compositions, enumerate pairs of balanced probe graphs, validate the pooled integer obstruction at 16+16, and check strict sharpness examples. No outcome archive is used.
