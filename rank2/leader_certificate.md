# How many scores certify a leaderboard winner?

The choice is which of $M$ models wins a specified best-of-$K$ evaluation on a fixed panel. There are two distinct costs.

* A **certificate** lists the scores a skeptical reader must check to establish the outcome against every completion of the omitted scores. A reader who knows the entire table can find a cheapest such list.
* A **search** must find sufficient evidence as scores arrive, with no access to the unread entries. Even a best possible search can cost much more than the shortest certificate.

[The solver](leader_certificate.py) computes both a minimum certificate and a query policy. For equal grade counts across prompts, the policy has the **exact optimal deterministic worst-case ratio** to the minimum certificate. Section 4 gives a matching order of growth even for randomized policies. [Synthetic checks](test_leader_certificate.py) include a small minimax game and explicit adversarial scalar responses. These results concern a finite decision. They do not bound the prompts needed to choose a better model on future data.

## 1. What a query proves

All models see the same labeled list on each prompt. A query $(j,r,i)$ reveals model $j$'s arbitrary finite scalar score for slot $i$ on prompt $r$. All unobserved values can vary independently. A common, fixed slot permutation breaks ties on each prompt, with earlier slots winning. Model utility counts prompts whose highest-ranked slot passes. Model IDs begin at zero and earlier IDs win ties. Permute the model axis before the audit to impose a different priority.

Homogeneous lists have known outcomes for every model. Subtract their common contribution and write $n$ for the number of mixed lists. All formulas in the text count only mixed lists. The code adds the known successes back to thresholds and endpoints.

A cell is one judge and one list. Its grade is fixed exactly if there is a queried winner and every unread slot has that winner's grade, or if the labels alone settle it. Otherwise the two grades are both possible by lowering all unread scores or raising an unread slot of the opposite grade. Therefore a cheapest certificate for a mixed cell consists of every opposite-grade score plus one cheapest decisive witness of the winning grade. A witness must strictly beat the best opposing slot in the order with ties resolved. This follows also from the [single-list result](exact_grade.md).

With unit prices a successful cell costs $s_r=1+\#\text{failures on list }r$, a failed cell $f_r=1+\#\text{passes on list }r$. With positive query prices take the sum of the opposite prices plus the least witness price. A lower-ranked witness can be cheaper than the actual top slot.

Let $L_j$ count confirmed successes and $U_j=n-\#\text{confirmed failures}$. The possible model totals are every integer in $[L_j,U_j]$, independently across models. Thus $w$ is certified as the canonical winner exactly when $(L_w,-w)>(U_j,-j)$ for every $j\ne w$. Any partially observed cell that has not fixed its grade can be dropped from the certificate.

## 2. A cheapest certificate in hindsight

For model $j$ let $P_j(t)$ be the cost of the $t$ cheapest successful cells and $F_j(k)$ that of its $k$ cheapest failed cells. Define the empty prefix as zero and unavailable prefixes as infinite. Let $S_j$ be the actual number of successes, $w$ the actual winner and $\beta_j=1_{\{j<w\}}$.

**Theorem 1.** The minimum certificate cost is

$$
C^*=\min_{0\le t\le n}\left[P_w(t)+
  \sum_{j\ne w} F_j(n-t+\beta_j)\right].
$$

**Proof.** Set $t=L_w$. Each rival needs at least $n-t+\beta_j$ fixed failures, including the extra failure for an earlier rival. The cheapest cell certificates give the lower bound. Conversely these prefixes jointly certify the result. The costs add because cells share no query. Feasible $t$ run from $\max_{j\ne w}(S_j+\beta_j)$ through $S_w$, with lower endpoint zero for a sole model. Prefix costs have nondecreasing increments, so the objective is discretely convex. Sorting followed by a scan suffices.

For a common composition of $p$ passes and $K-p$ failures per mixed prompt and unit prices, put $s=K-p+1$ and $f=p+1$. The objective simplifies to

$$
s t+ f\big[(M-1)(n-t)+w\big].
$$

If $s\le (M-1)f$, take $t=S_w$. Otherwise take the lowest feasible threshold. Thus the economical strategy can change with the number of alternatives, even on an unchanged winner and runner-up. For example, on one pass and seven failures, confirming a success costs eight calls and confirming a failure costs two. At five models all feasible thresholds cost the same.

### Shortlists and approximate recommendations

**Exact top set.** Let $A$ be the actual set of the first $k$ models. A certificate must separate the weakest lower endpoint inside $A$ from the strongest upper endpoint outside $A$. For a cutoff $(t,-h)$, require each $j\in A$ to have $t+1_{\{j>h\}}$ confirmed successes and each $j\notin A$ to have $n-t+1_{\{j\le h\}}$ confirmed failures. Minimize their total prefix costs over $t$ and $h\in A$. Taking the weakest selected lower endpoint proves necessity. These inequalities imply sufficiency. The certificate only fixes membership. To require the complete ranking, sum the minimum two-model costs for consecutive models in that order. An intermediate model's successful cells support its comparison below and its failed cells support its comparison above. The cells are disjoint and the adjacent inequalities imply all the others.

**One model within $d$ successes of the best.** For nonnegative integer $d$, minimize over recommendations $a$ and thresholds $t$ the sum

$$
P_a(t)+\sum_{j\ne a}F_j\big(\max(0,n-t-d)\big).
$$

Indeed $U_j\le L_a+d$ for every rival is necessary and sufficient. At $d=0$ this allows any tied leader and can cost less than recovering the canonical winner.

The implementation uses positive integer query prices. Finding cell costs takes time linear in the score array. For $M$ models and $n$ mixed rows the additional sorting and scans take $O(Mn\log(n+1)+M\log M)$. For fixed $t$ sweep the shortlist pivot in model-ID order, updating one prefix at a time. For the tolerated recommendation sum the failure prefixes once per $t$, dropping each putative winner's term in turn. Both scans count unavailable terms separately to avoid subtracting infinities.

## 3. The sharp price of searching

Assume unit query cost, $n\ge1$, $M\ge2$, and a fixed composition of $p$ passes per list, $1\le p<K$. Compare always-correct deterministic procedures using their worst ratio of calls to $C^*$, over every possible assignment of scalar scores. There are no assumptions on the distribution of scores.

**Theorem 2.** The smallest possible worst ratio is

$$
\rho =
\begin{cases}
K\max\left\{\dfrac1s,\dfrac{nM}{(n-1)s+(M-1)f}\right\},
 &s\le(M-1)f,\\[6pt]
K\max\left\{\dfrac1f,\dfrac{nM}{s+(n-1)(M-1)f}\right\},
 &s>(M-1)f.
\end{cases}
$$

On balanced lists $s=f=K/2+1$ this is $\frac{K}{K/2+1}\frac{nM}{n+M-2}$. A large gap between hindsight and feasible search can persist even if a local grade certificate is straightforward.

### Achieving the bound

Use the following rule. Resolve a requested cell exactly with the [grade-only procedure](exact_grade.py), using at most $K$ queries.

1. When $s>(M-1)f$, test rivals of model zero until some rival succeeds or every rival fails on every list. In the latter case model zero wins without being queried.
2. Otherwise, or after the first rival success, take the judge with largest $(U_j,-j)$. If its lower endpoint beats every other upper endpoint, return it. Else resolve one new cell of that judge and repeat.

In step 2 the chosen judge has an unresolved cell whenever the stopping check fails. The implementation uses a heap, retaining all previously observed grades.

**First case.** Write $a=n-S_w$ and $h=w$. A rival $j$ can never be chosen once its upper endpoint trails the true winner. This occurs as soon as the rival has $a+\beta_j$ confirmed failures. If $a=0$, only the winner and $h$ earlier rivals can be queried. The ratio is at most $Kn(h+1)/(sn+fh)$. As a function of $h$ it is monotone and its endpoint values are bounded by the first expression for $\rho$. If $a\ge1$ the optimum is

$$
C^* = s(n-a)+f((M-1)a+h)\ge s(n-1)+(M-1)f.
$$

Full scoring costs at most $KnM$, as required.

**Second case.** If every rival fails, the ratio is at most $K/f$ by the threshold-zero certificate, which is optimal here. Otherwise every feasible threshold is at least one. If model zero wins there is a successful rival. If another model wins it must strictly beat model zero. The positive slope gives $C^*\ge s+(n-1)(M-1)f$. Even full scoring from scratch would meet the second bound.

### No deterministic policy can improve it

**Within a cell**, an adversary can keep both grades possible until all $K$ slots are queried. While neither grade is exhausted, give distinct low scores. When the first grade is exhausted, give the slot completing it a high score. Give subsequent slots lower scores until just one remains. Its value can force either outcome because it has the opposite grade to the current maximum. This works for arbitrary interleaving of cells. For a deterministic search, the replies can be fixed afterward as one ordinary scalar array. No ties are necessary.

**The two individual lower bounds.** On an all-success panel a certificate must resolve every cell of model zero, since a rival can score $n$. The optimum there is $ns$, giving ratio at least $K/s$ against the adversary. On an all-failure panel all $(M-1)n$ rival cells must resolve and the optimum is $(M-1)nf$, giving $K/f$.

**A joint adversary.** Choose a common bit $z$. For each judge, the first $n-1$ cells to finish return $z$. On each judge's last cell, including when $n=1$, use these rules.

* If model zero finishes before all rivals, give it a failure and give every rival a failure on its last cell.
* If the last rival finishes before model zero, give that rival one success on its last cell. Give every other rival a failure on its last cell. Give model zero a success on its last cell.

The rule is implementable online. Before either event above all finishing rivals receive failures on their last cells. To see that **all $Mn$ cells must finish**, let $u=(n-1)z$. Every unfinished judge can still score both $u$ and $u+1$ under unrestricted completions. While model zero and some rival are unfinished, either model zero can win or a rival can strictly beat it. If model zero finishes first with $u$, any remaining rival can still beat it. If all rivals finish first, one has $u+1$ and model zero must finish to settle whether it wins the tie. The search has to pay $KnM$.

In the first outcome all models score $u$ and the only feasible threshold is $u$. In the second, model zero and the last rival tie at $u+1$, forcing threshold $u+1$. For $s\le(M-1)f$ take $z=1$. The larger certificate cost across the two outcomes is $(n-1)s+(M-1)f$. For $s>(M-1)f$ take $z=0$. The larger cost is $s+(n-1)(M-1)f$. These give the remaining lower bounds, proving the theorem.

## 4. Variable grade mixes and randomized algorithms

For this section each mixed list still has size $K$, but its pass count can vary. The online policy uses step 2 with each judge's rows ordered by increasing number of passes, except on the uniform panels where Section 3 applies. This makes potentially cheap failure certificates available first.

**Upper bound.** The worst ratio is at most

$$
\min\left\{\frac{KnM}{2(n+M-2)},
\frac K2+\max(2n,2(M-1),K/2)\right\}.
$$

For the first term, each fixed cell costs at least two. If the winner is perfect, only $h+1$ models can be queried and $C^*\ge2(n+h)$. Otherwise every feasible threshold is at most $n-1$ and $C^*\ge2(n+M-2)$. The special uniform rule also satisfies both bounds directly from Theorem 2.

For the second term let $t$ be a minimizing threshold, $C_w$ the winner's certificate cost and $C_j$ each rival's. Set $H=(K+2)/2$. The winner costs at most $Kn\le (K/2)C^*$. A queried rival $j$ needs $a+\beta_j\ge1$ failures to trail the true winner. Consider the $(a+\beta_j)$-th actual failure in its processing order, whether reached or not.

* If that failure costs at least $H$ to certify, every certificate for the leaderboard spends at least $H$ on that rival, since $n-t+\beta_j\ge a+\beta_j$. Its search costs at most $Kn\le2n C_j$.
* Otherwise every list searched for that rival has $f_r<H$, hence $s_r>H$. At most $n-t$ such lists are outside the winner's certified successes, and at most $C_w/H$ lie inside. This rival costs at most $K(n-t)+2C_w\le (K/2)C_j+2C_w$.

Sum the rival bounds and use $C^*=C_w+\sum_{j\ne w}C_j$.

### Randomization cannot remove the gap

For a fixed composition define

$$
\Gamma=\max\left\{\frac{K}{\min(s,f)},\frac{KnM}{ns+Mf}\right\}.
$$

The optimal worst-case **expected** ratio of an always-correct randomized policy lies between $\Gamma/16$ and $2\Gamma$. The upper bound follows from Theorem 2. In its first case use $n-1\ge n/2$ when $n\ge2$ and treat $n=1$ with the $K/f$ term. In its second case $s+(n-1)(M-1)f\ge n(M-1)f$.

For the lower bound, write $P=p,\ F=K-p$. The following distributions over fixed input arrays work for every deterministic procedure. The bounds therefore persist after averaging over policy randomness, so some fixed input realizes at least the resulting expected ratio. Every denominator below is an upper bound on $C^*$ on that distribution. Hidden locations are uniform and independent. Publicly fixed low scores can all be distinct, separated from the higher witness scores.

**The $K/\min(s,f)$ term.**

* If $P\ge F$, model zero passes every list because of one hidden decisive pass among its $P$ passes. Other models always fail. A transcript confirming $t$ model-zero successes must find their hidden witnesses and establish at least $n-t$ failures for a fixed rival. Let $J_r$ be the position of each witness in the order of pass queries, extending incomplete orders arbitrarily. Each has mean $(P+1)/2$ by sampling without replacement. The rival's failures cost $P+1$ each, covering even the unqueried $J_r$ values. Thus total calls are at least $\sum_r J_r$ and $C^*\le ns$.
* If $F>P$, make every judge fail every row owing to a single hidden decisive failure among $F$ slots. Each rival must be verified to fail every row. This costs at least $(M-1)n(F+1)/2$ in expectation and $C^*\le (M-1)nf$.

**The $KnM/(ns+Mf)$ term.** Make the last judge perfect and every earlier rival fail on precisely one hidden list. Every rival's unique failure must be verified. The threshold $n$ shows $C^*\le ns+(M-1)f$.

* If $F\ge P$, hide a single high failure among each rival's $nF$ failures with all other failures below all passes. Each rival needs at least $(nF+1)/2$ expected queries.
* If $P>F$, give each rival one hidden high pass per list with other passes below every failure. In one uniformly chosen list remove that high pass by setting its score low. To lower bound the search for this empty list, fix the other judges and run the policy in the auxiliary world where this one rival still has all $n$ high passes. It wins the tie with the last judge and must prove all $n$ successes. Let $T_r$ count this rival's pass queries through finding the high pass on row $r$. The transcript with a removed pass is identical until querying that slot, so expected cost for this rival is at least $\mathbb E[\sum_r T_r]/n$.

  Each row contributes $(P+1)/2$ expected queries on itself through its hit. Each unordered pair of rows contributes at least another $(P+1)/2$ in expectation to the sum of completion times, counting queries in that pair through its first hit. These charges fit since each query up to the first hit on its own row is counted once for that row and once for every other row still waiting. For a pair, before the first hit, condition on the other rows and follow the path of low responses. If the first $k\le P$ probes of this pair allot $x$ to one side, the probability of missing both marks is $(1-x/P)(1-(k-x)/P)\ge1-k/P$. Summing tails proves the claimed contribution. Hence a rival costs at least $(n+1)(P+1)/4$ expected calls.

Combining the cases, using $M-1\ge M/2$, gives the stated lower bound. Fixed worst-case constants leave open substantial gains on any specific score distribution.

Over arbitrary grade mixes the same arguments give a tight order of growth. With $u=\min(n,M)$ and $v=\max(n,M)$ it is $\Theta(\max(K,\min(Ku,v)))$. The first upper bound controls $Ku$, the second controls $\max(K,v)$. For the lower bound choose a common composition with one pass per row when $M\ge n$ or one failure per row when $n>M$. Then $ns+Mf=Ku+2v$.

## 5. Robust use of advice

A cheap proxy can suggest a certificate, for example by optimizing on its predicted score arrays. Feed only its ordered query triples to the real procedure and verify them on the true scores. Never accept the proxy's claimed outcome directly.

Interleave up to $b\ge1$ new advice queries with one new query requested by the robust policy. Cache all replies, replaying shared ones to the robust policy without further cost. When the advisory list is exhausted, apply the endpoint check and stop if the decision is settled. Let $R$ be the calls the robust policy would have used by itself. For any advice the total is at most $(b+1)R$. If the $H\ge1$ distinct relevant queries in the advice suffice to certify a winner, the total is also at most $H+\lfloor (H-1)/b\rfloor$. Every fresh robust call before certification follows $b$ fresh advisory calls. Perfect minimum-certificate advice therefore costs at most $(1+1/b)C^*$ to verify or supersede. Acquisition of the advice itself is **additional** if it requires scores. The bound counts scalar queries and does not assume that partially filled accelerator batches are efficient.

## 6. Implementation and checks

~~~python
from rank2.leader_certificate import minimum_certificate, online, verify

labels = [[0, 0, 1], [1, 0, 1], [1, 1]]
scores = [[[1, 2, 3], [3, 2, 1], [2, 2]],
          [[2, 3, 1], [1, 2, 0], [1, 1]]]
fetch = lambda j, r, i: scores[j][r][i]
certificate = minimum_certificate(labels, scores)
assert certificate.members == (0,) and certificate.cost == 4
assert verify(labels, 2, certificate, fetch)
run = online(labels, 2, fetch)
assert run.winner == 0 and run.calls == 5
~~~

The full matrix is used only by the offline solver. The search and verifier use callbacks. Model IDs are in priority order. The optional priority array contains a permutation of slot IDs per row, common to every judge. The default is slot order. In a randomized tie experiment record the realized permutations. An unordered top set can be requested with the top argument. A tolerated loss in number of solved prompts is available with tolerance. The verifier checks the stated threshold, decision and price using only the certificate queries. When accepting a certificate from another source also check that its requested target and tie rules match the experiment. Sufficiency can be checked from a transcript. The minimum price generally requires access to the other scores.

Known exact duplicate inputs within one slate can be collapsed into a single scoring unit when they must share a score. Keep the grade and priority of the earliest occurrence in each equivalence class, since no later occurrence can win. This reduction is valid for a fixed strict priority. If scores can be reused across prompts or models, the disjoint-cell cost proof needs a different information model. Continuous tie-averaged utility, unequal prompt weights, joint nontransitive judging, and unknown labels are also outside these guarantees.

Run the lightweight checks from the repository root.

~~~sh
python3 -m unittest rank2.test_leader_certificate -v
~~~

The tests enumerate observation masks, extreme score completions, and possible decision sets independently of the threshold optimization. They include unequal costs, raw ties, co-leader versus canonical decisions, corrupted certificates and zero-query panels. A separate Bellman recursion minimizes the worst ratio over every adaptive next-cell choice on small panels. A scalar adversary checks attainment on the implemented policy. Additional tests check mixed compositions, feedback from incorrect hints and hidden failures. These are mathematical and synthetic checks only.

### Prior work and claim boundary

The competitive comparison to a cheapest proof follows [Charikar et al., Query Strategies for Priced Information](https://doi.org/10.1006/jcss.2002.1828). See also [Cicalese et al., Competitive Boolean Function Evaluation](https://doi.org/10.1016/j.dam.2010.05.016). Trading consistency with robustness under untrusted advice is an established objective, as in [Angelopoulos et al., Online Computation with Untrusted Advice](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ITCS.2020.52). The claims developed here are specific to the scalar reveal model, composition-dependent cell costs and the outer leaderboard decision. No empirical speedup or exhaustive literature priority claim follows from these proofs.
