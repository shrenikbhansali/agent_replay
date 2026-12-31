# Exact evaluation of the winning grade with fewer scalar scores

## What is observed

A labeled list has $K$ slots and known binary grades. A scalar reward model would pick a slot with highest score. We need the **grade** of its choice. Returning the winning text, evaluating a nontransitive joint judge, producing new responses, or learning hidden grades calls for other procedures. For best-of-$K$ on a larger archive, first draw the specified subset of $K$ slots. This algorithm operates on that subset. Averaging over every possible subset is a different calculation.

One query reveals one slot's fixed finite real score. The policy must work on **every** assignment of unknown scores. There is no usable score ceiling, deterministic relationship between slots, or side channel certifying a score without a query. If identical inputs have known identical scores, account for caching and assess the bound on the appropriate distinct units. We count unique queried slots per judge. Number of batches, tokens, accelerator time and the cost of obtaining the grades should be reported separately.

Fix one of two targets.

* In **strict mode**, draw one common permutation of the slot IDs before scoring. Higher score wins and an earlier position breaks ties. Use this same priority for all judges on the row. The result is the exact binary grade under that realized priority.
* In **integrated mode**, return the mean grade among all maximum-score slots. This equals the exact expected grade under a uniform random priority. No simulation is required, even for the paired disagreement in Section 5.

## 1. The small certificate

Homogeneous labels give the answer with zero calls. On a mixed list first query one slot of each grade. While the best seen grade is $g$, query another slot of grade $1-g$. Stop when that grade is exhausted. For integrated evaluation a top tie containing both grades is unresolved while any slots remain. Continue on either available side until a strict grade lead appears or the list is exhausted.

More generally let $p$ be the answer on the observed slots, computed with the chosen tie convention. The sharp lower and upper grades after **any** query transcript are the minimum and maximum of

$$
\{p\ \text{if any score was observed}\}\ \cup\
\{g:\text{an unqueried slot of grade }g\text{ remains}\}.
$$

Leaving every unseen score strictly below the observed maximum gives $p$. Raising a single unseen score above all others gives its grade. A tie with the current maximum can only average these possibilities. Thus equal endpoints are necessary and sufficient to stop. A mixed-grade maximum tie in integrated mode forces full scoring.

Suppose the final winning grade is unique under the chosen convention. There are $W$ slots of that grade and $L=K-W$ of the other. Call a winning-grade slot **decisive** if it beats the best opposite slot. Use the strict keys in strict mode or a strict raw-score inequality in integrated mode. Let $b\ge1$ count decisive slots and $J$ be the position of the first one in the within-grade query order.

In a strict rank list, $b$ is the length of the first consecutive run of the same grade. Equivalently, it is the fewest leading candidates that must be removed to change the winning grade. This links query cost to the rank strings in the [identification theorem](theory.md).

**Exact count.** The sequential procedure spends $L+J$ calls. Any exact procedure must query every losing-grade slot, since otherwise one could be raised above the winner. It also needs a witness that beats the best loser. Without it, lowering every unseen score changes the answer. Once the first witness appears, only losing-grade slots can be queried by the sequential rule. The order of discovering earlier tentative leaders therefore has no effect on the count. On a mixed list $L+1$ is the size of a smallest certificate with a witness already known.

**Uniform random order.** Fix the entire score array and strict priority, if any. Randomize the order within the grades independently of this information. Then

$$
\Pr(J>k)=\frac{\binom{W-b}{k}}{\binom Wk},\qquad
\mathbb E[C]=L+\frac{W+1}{b+1},\qquad
\mathbb E[K-C]=\frac{bW-1}{b+1}.
$$

The tail counts subsets with no decisive slot. Equivalently, $W-b$ ordinary slots occupy $b+1$ exchangeable gaps around the decisive positions, so the initial gap has mean $(W-b)/(b+1)$. These equalities require neither iid scores nor random prompts. In integrated mode with a mixed maximum the cost is $K$.

For 16 slots of each grade and one decisive winner the expected cost is 24.5 out of 32. A winning singleton requires every score. Thus for one designated reference and three distractors, a successful reference offers no saving. If a distractor wins and only one distractor beats the reference, the expected cost is three of four. A homogeneous row is free for **every** evaluation design that can infer its contribution from the grades.

## 2. When is this optimal?

The preceding fixed-array expectation is for a randomized search. A lower bound requires a separate assumption about what the evaluator knows. Consider first strict, distinct scores. Fix the two multisets of scores and assign the scores independently and uniformly to the slots of their respective grades. The same argument applies to integrated evaluation with repeated scores. This is an averaging distribution for checking always-correct policies. It does not restrict the possible completions that a policy must handle.

**Sharp expected lower bound.** An adaptive policy querying unrevealed slots without informative side information sees a sample without replacement from each grade's multiset. Even after conditioning on the opposite side, query order cannot alter the distribution of the first decisive position. Extend any stopped order arbitrarily to a permutation for this argument. Every correct policy needs all $L$ losing slots and a witness. Consequently its mean cost under these random placements is at least $L+(W+1)/(b+1)$, attained by the sequential rule. For an integrated mixed maximum all $K$ are necessary. For distinct scores the same result is minimax over assignments of the two multisets. The randomized order has constant expected cost across assignments and their uniform average lower bounds the worst assignment.

**Known unequal costs.** Under the same uniform placement model, suppose slot costs are fixed, additive, known in advance and independent of the hidden placement. Query each grade in order of increasing cost. Conditional on either side's multiset, the first witness position has the same distribution for any adaptive ordering. Any policy reaching the $j$-th query in a grade must have paid at least the sum of that grade's $j$ cheapest costs. The sorted order reaches this lower bound at every $j$. This argument applies to distinct scores or integrated ties. Token counts can be informative about reward and batched runtime can be nonadditive, so neither satisfies these assumptions automatically.

### Known priority and tied scores

When raw scores can tie, a public priority provides information in strict mode. Applying the preceding bound blindly can overstate the cost. For example, take grades $(1,0,1,1)$, all equal scores and priority in slot order. Querying the earliest pass and the failure suffices. Uniform search independent of priority costs three calls in expectation, and integrating the tie needs all four.

There is a sharper result. With exchangeable raw-score placements within each grade, **query each grade in priority order**. The sequential rule then minimizes expected calls among all universally exact adaptive policies, including policies exploiting that public priority.

To prove it, fix all scores of the opposite grade and the raw multiset of the current grade. Let $n$ be its size, $a$ the number strictly above the opposite maximum, $e$ the number equal to it, and $h$ the number of current slots earlier than the highest-priority opposite maximum. A score equal to the threshold is decisive only in those $h$ slots. Let $J_g$ be the first decisive index in this grade, or $n$ if none occurs. For $0\le k<n$, querying in priority order gives

$$
\Pr(J_g>k)=
\frac{\binom{n-a}{k}}{\binom nk}
\frac{\binom{n-a-e}{r}}{\binom{n-a}{r}},\qquad
r=\min(k,h),
$$

with probability zero if $k>n-a$. The first factor excludes strictly higher scores. Conditional on that event, the second excludes ties in the $r$ eligible slots.

No policy can decrease this tail. Conditional on the first event, the first $k$ reveals are a uniform ordered sample of the scores at or below the threshold. At most $r$ of their positions can be eligible. The decision to query an eligible position is made before its score is observed. For an upper bound on success, pad the eligible positions to exactly $r$ by marking every remaining step once the number still needed equals the number of steps left. This never discards an originally eligible step. Under sampling without replacement, any such predictable selection of exactly $r$ reveals gives a uniform sample of size $r$. To see this, fix the policy's coins and label repeated scores distinctly. Separate the $k$ reveals into the marked and unmarked subsequences. Given those two sequences, reconstruct their interleaving uniquely by replaying the marking rule. Hence all pairs of disjoint subsequences of the prescribed lengths are equally likely. The probability of missing all ties among the marked reveals is the second factor. The priority order attains it.

Any exact policy must query at least $J_g$ on each side. The sequential procedure attains the two bounds simultaneously. Average the tail sum over the other grade's placement and add both grades. If the other side has $v$ slots and $d$ tied maxima, its earliest maximum is at position $j$ within its own priority order with probability $\binom{v-j}{d-1}/\binom vd$ for $1\le j\le v-d+1$. The function named exchangeable_calls performs this finite average. The function named expected_calls instead holds the scores fixed and randomizes queries independently of priority. These two expectations need not agree.

A score predictor, another judge's ranking, or informative candidate metadata can change the search cost. Any such ordering leaves exactness intact. Charge the extra observations and do not invoke an exchangeability lower bound when giving the policy informative side information.

## 3. Batching with a finite guarantee

Partition each grade's query order into successive chunks. In round one query the first chunk on each side together. Thereafter query one whole chunk on the chosen side. Each round can process many prompts and judges at once. With $q_0,q_1$ chunks the list uses at most $q_0+q_1-1$ rounds. This bound concerns dependencies within one list. It does not predict throughput.

On a unique winning grade let $e(j)$ be the end of the chunk containing position $j$. The cost is exactly $L+e(J)$. Thus rounding up loses at most the largest winning chunk size minus one calls relative to sequential search in the same order. For a chunk $c$ of size $s_c$ starting after $t_c$ positions, its expected cost is $s_c\Pr(J_g>t_c)$ using the appropriate tails from Sections 1–2, with all chunks of a losing grade charged. The result covers ties as well.

**Sharp guarantee for fixed partitions.** On a winning grade of size $n\ge2$, make $q$ chunks as equal as possible, smaller chunks first. Denote the chunk sizes by $s_1,\ldots,s_q$. Under independent uniform query order, the fraction of sequential expected savings retained is at least

$$
r(n,q)=\frac{n^2-\sum_i s_i^2}{n(n-1)}.
$$

This bound is attained when $b=1$. Among fixed $q$-chunk partitions the choice is minimax for that fraction. For $q$ dividing $n$ it is $n(1-1/q)/(n-1)$. Applying three chunks per grade therefore retains at least two thirds of sequential expected savings in at most five rounds. For $16+16$ slots this gives chunks $(5,5,6)$ on each side and a fraction $170/240$. A singleton has no avoidable calls.

**Proof.** Write $p_j=\Pr(J=j)$ for the first witness. These masses are nonincreasing because they are proportional to $\binom{n-j}{b-1}$. The lost fraction is $\sum_j p_j(e(j)-j)/\sum_j p_j(n-j)$. For uniform masses this is the fraction of pairs of positions in a common chunk, $\sum_i s_i(s_i-1)/(n(n-1))$. For any prefix of starting positions the corresponding within-chunk fraction is no larger. Indeed, deleting the first position from the smallest remaining chunk of size $s$ removes a fraction $(s-1)/(n-1)$ of within-chunk partners among the pairs removed. This is no larger than the current overall within-chunk fraction since $s-1$ is at most the size-weighted mean of all chunk sizes minus one. The suffix fraction can therefore only rise. The same argument iterates because the chunks are nondecreasing. If fewer than two positions remain, the prefix already accounts for every pair. Decompose any decreasing mass sequence into nonnegative multiples of prefix indicators to obtain the bound. Uniform masses arise at $b=1$, and equalizing chunk sizes minimizes the sum of squares.

The same guarantee holds for the priority-ordered exchangeable model of Section 2 after averaging over placements. Conditional on the opposite threshold, the first-witness masses decrease within the first $h$ steps and again thereafter by the same without-replacement calculation. They cannot jump up at $h+1$ because entering that step removes the equal-score successes from the remaining eligible set. More explicitly, if the first $h-1$ positions miss, the probabilities of first hitting at $h$ and $h+1$ are $(a+e)/(n-h+1)$ and $(n-h+1-a-e)a/((n-h+1)(n-h))$. The latter is no larger for $1\le h<n$ whenever a hit is possible. No-hit paths have zero savings under both methods.

### Why two rounds are different

For an always-correct policy with at most two synchronous batches, a useful first batch **must exhaust one entire grade**. If both grades have unseen slots, every remaining slot is necessary in the second batch. For any omitted slot, an unseen opposite could exceed the first batch, and the omitted score could lie either below or above that new maximum. The second batch must be chosen before its results are known. If one grade is exhausted, the first batch either certifies the result or every remaining slot must be scored. The latter also follows from the interval rule by setting all other unknown scores low.

A two-round policy therefore probes one grade $g$ in $k$ positions while fully scoring the other. For a unique winning grade $g$ of size $n$, with independently randomized order, its expected saving is

$$
(n-k)\left[1-\frac{\binom{n-b}{k}}{\binom nk}\right].
$$

For the other winner or a mixed integrated maximum the saving is zero. A distinct pilot can choose $g,k$ by maximizing mean predicted savings in each prespecified stratum. Score lengths and batch overhead are legitimate separate objectives. A pilot method must be charged for obtaining its information.

**No pilot.** Let $r_g=r(n_g,2)$ for each grade of size at least two. Probe grade zero with probability $r_1/(r_0+r_1)$ and grade one otherwise, splitting the probed grade in half with the smaller chunk first. The guaranteed fraction of sequential expected savings is $r_0r_1/(r_0+r_1)\ge1/4$. If only one grade can save calls, probe that one with probability one. If neither can, full scoring is necessary. This randomized rule is minimax for the fraction over unknown winning grade and decisive count under the uninformative assignment model. To see sharpness, take distinct scores with $b=1$ on either winning side and uniform hidden placements. Conditional on probing the right grade, no first-batch size beats the half split since $k(n-k)$ is maximized there. Equalizing the two probability-weighted bounds is optimal. The denominator of this guarantee is the number of **avoidable calls** under sequential search.

## 4. Stop once the model decision is known

For each model sum the lower and upper grade endpoints on the target prompt lists with fixed nonnegative weights. Suppose the resulting interval is $[\ell_i,u_i]$. If the first model in a fixed order wins ties, model $i$ can still win exactly when $(u_i,-i)$ is at least the lexicographic maximum of $(\ell_j,-j)$ across judges. Give $i$ its upper endpoint and all competitors their lower endpoints. These are jointly attainable for independent unconstrained scalar arrays. A single remaining possible winner certifies the decision on the full finite panel, potentially before every grade is known. The function named possible_winners implements this check.

This certificate can remove judges from further queries. It is exact for that finite panel and has no claim about generalization to unseen prompts. Known score dependencies across rows can make the interval conservative. Under a hard budget, simply discarding an unfinished row can distort the evaluated prompt mix because evaluation cost depends on the winner and its margin. Track unfinished intervals and spent calls. The within-grade stopping rule can also bias a pair-accuracy estimate formed by simply crossing the queried slots. Compare against selection on fixed completed cohorts and report the effect of random stopping.

## 5. Paired measurements with integrated ties

Two independent marginal tie averages do not determine the probability that two judges disagree under a shared priority. If either judge has a pure winning grade, disagreement is the absolute difference of their expected grades. Otherwise both have mixed top ties, so both lists were fully queried. Let $A,B$ be their maximum-score slot sets and $\mu_A,\mu_B$ the corresponding pass rates. Under a common uniform permutation,

$$
\Pr(\text{grades differ})=
\frac{\sum_{i\in A\setminus B}|y_i-\mu_B|
+\sum_{i\in B\setminus A}|y_i-\mu_A|}
{|A\cup B|}.
$$

Condition on the earliest member of the union as in the [existing cross-fit calculation](../paper/extensions/ranking/selection-details.tex). Thus the same partial queries suffice for exact signed accuracy, two-sided disagreement and the paired second moment. For binary grades the second moment of the difference is the disagreement probability.

## 6. Reference implementation and checks

[exact_grade.py](exact_grade.py) uses the Python standard library. The callback receives slot IDs and returns the corresponding fixed scalar scores in that order. The state class exposes each next batch and the current interval for scheduling across rows. No hidden score vector is passed to the algorithm.

~~~python
from rank2.exact_grade import evaluate, partition

labels = [0, 1, 1, 1]
scores = [0.1, 0.4, 0.2, 0.8]  # Synthetic oracle
fetch = lambda ids: [scores[i] for i in ids]
priority = (1, 0, 2, 3)
blocks = (partition(1, 1), partition(3, 2))
result = evaluate(labels, fetch, priority=priority, blocks=blocks)
assert (result.grade, result.calls, result.rounds) == (1, 2, 1)
~~~

The queried pass certifies the grade even though the highest-scoring response remains unqueried. Omitting priority integrates ties. Omitting blocks gives sequential search. To test the uniform-query cost formula pass a separately randomized order even when a priority is supplied. If omitted, query order defaults to priority, or slot order when integrating.

Run the [synthetic tests](test_exact_grade.py) from the repository root.

~~~sh
python3 -m unittest rank2.test_exact_grade -v
~~~

The tests include exhaustive small lists and priority orders, a Bellman search over all adaptive next queries on small hidden multisets, checks of per-transcript endpoints, paired common-priority disagreement, chunk and two-round guarantees, and malformed inputs. They do not establish GPU speedups or a population improvement in model selection.

### Related problems

Always-correct query policies are central to [stochastic score classification](https://www.sci.brooklyn.cuny.edu/~kletenik/publications/ESA2018.pdf) and [stochastic Boolean function evaluation](https://arxiv.org/abs/2208.03810). Our query reveals a scalar used to compare maxima of two known sets. The initial-gap calculation is elementary sampling without replacement. [Speculative Rejection](https://openreview.net/pdf?id=dRp8tAIPhj) uses partial generation scores to terminate unlikely candidates during inference. Here all candidates and labels must already exist and the grade is exact. A broader literature search would be needed to claim priority for a query-complexity result.
