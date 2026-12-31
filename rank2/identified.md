# What can every comparison report identify?

## Observation model

Fix $R\ge2$ prompts with $P$ passing and $N$ failing slots each, $T=P+N$, $PN>0$. Fix all grades and identities, permit arbitrary distinct scalar orders per prompt. Each indexed file pairs the two grades with constant exposure on each side, independently by row. Use all possible assignments including repeated edges, with $L$ pairs per row divisible by $P$ and $N$. Observe one sum over prompts for each file. Utility averages a common function of each descending *grade word*, independent of identities. Uniform within-grade exposure is necessary for the rotation argument. The statements of failure apply as well with fewer files.

The [rotation lemma](stratum_audit.md#2-a-short-proof-of-the-rotation-lemma) gives a constructive sufficient statistic, the circular grade word on every prompt together with the pooled count $C$ of passing wins in the complete $P\times N$ grids. For grade-word functionals, feasible alternative words are exactly the independent rotations preserving $C$. One step rotating a leading pass to the end reduces $C$ by $N$, one moving a failure increases $C$ by $P$. Each step shifts each indexed report by $L/(PN)$ times its change in $C$.

## Characterization

**Theorem.** A real-valued grade-word function $f$ has an identifiable average for every array exactly when
$$f(y)=a\,C(y)+b([y]),$$
where $C(y)$ is the single-row grid count, $[y]$ is the circular grade word and $b$ is arbitrary.

**Proof.** Sufficiency follows from the sufficient statistic. For necessity, take any two words beginning with a pass. On row one rotate the first word forward by one. On row two begin with the forward rotation of the second word and reverse its rotation. Every indexed report is unchanged. Thus the increment in $f$ under a step beginning with a pass is some constant $d_1$. Likewise a step beginning with a failure has constant increment $d_0$. Around one circle $Pd_1+Nd_0=0$, so setting $a=d_0/P=-d_1/N$ makes $f-aC$ rotation invariant. Extra rows need no changes.

**Corollary.** Among rank-linear rules $f(y)=\sum_{i=1}^T w_i y_i$, precisely the affine weights $w_i=u+vi$ work. For $T=2$ this is automatic. Otherwise move a leading member of a grade with at least two slots. Its fixed contribution to the increment leaves
$\sum_{j=2}^T (w_{j-1}-w_j)y_j$ constant over all tails of the given composition. Those tails contain both grades. Swapping a pass with a failure in any two tail positions shows all successive differences coincide. Conversely $C(y)=\sum_i(T-i)y_i-\binom{P}{2}$. The proof of necessity uses only two changed scalars across the entire dataset, one in each of two rows. With identical grades per row, averaging $C$ suffices for the positive claim even if cross-grade ties receive half credit and deployment integrates uniform tie priorities.

**Best-of-K.** The expected grade for a uniform size-$k$ subset is rank-linear with weights
$w_i^{(k)}=\binom{T-i}{k-1}/\binom Tk$
as in [Wang et al.](https://arxiv.org/html/2612.02240v1) and [Gui et al.](https://arxiv.org/html/2610.34375v1). These $T$ vectors are independent by triangularity. Only budgets 1 and 2 have affine weights. No nonzero linear combination of budgets $3,\ldots,T$ is universally determined. The assertion is about pooled reports. Observing every row's totals separately changes the experiment.

## Hiding exactly one budget

For each $3\le k\le T$ there are two arrays with identical comparison totals on every indexed file and identical average utility at **all other budgets**, but different average utility at $k$. The number of prompts in this stronger result may be very large.

At two rows perform the opposite one-step moves from the proof, choosing two tails that differ by exchanging adjacent slots $i+1,i+2$ with distinct grades. In the sum of rank grades this realizes a signed second difference $e_i-2e_{i+1}+e_{i+2}$, for any $1\le i\le T-2$. Interchanging the two worlds reverses its sign. The corresponding change in total utility at budget $l\ge3$ is
$\binom{T-i-2}{l-3}/\binom Tl$ by Pascal's identity. At $l=1,2$ it is zero.

Let $s=k-3$. For $j=0,\ldots,s$ take $\binom sj$ copies with $i=T-2-j$ and sign $(-1)^{s-j}$. Since
$$
\sum_{j=0}^s(-1)^{s-j}\binom sj\binom j{l-3}=\mathbf 1_{\{l=k\}},
$$
the arrays differ only at the target budget. This uses $R=2^{k-2}$ rows and the difference in mean utility is $1/[R\binom Tk]$. Every row changes a single scalar by moving one slot between the two ends of its order. This is an exact failure of identification, often negligible in magnitude. It says nothing about approximation error after measuring neighboring budgets.

## Sharp bounds with a single comparison summary

Keep $R,P,N$ fixed and suppose we know only the total complete-grid wins $C$, an integer between zero and $RPN$. For each $k$ the same arrays maximize and minimize mean best-of-$k$. Ties in this result are excluded. A simple construction suffices.

For the upper endpoint distribute wins among $RP$ passes. Order passes first by position among passes (best first) and then by row. Give each pass as many of the remaining wins as possible up to $N$. The resulting counts are nonincreasing on each row and realized by placing a pass with $w$ wins immediately before the last $w$ failures. For the lower endpoint exchange grades, give the failures $RPN-C$ wins by the same rule, then complement utility.

**Proof.** On a row the $j$-th pass beats $w$ failures and $P-j$ other passes. Its contribution before normalization is $\binom{P-j+w}{k-1}$. This is discretely convex in $w$ and has increasing differences in $P-j$ and $w$. First relax the within-row order constraint. With two counts strictly inside their allowed ranges, transfer wins between them at fixed total. The sum is convex along the transfer, so one endpoint is at least as good. Continue until at most one count is partial. Rearrangement puts the largest counts at the smallest $j$ for all $k$. This satisfies the original ordering constraint. For $k=1$ all grades contribute their fixed mass. Complementing proves the lower endpoint.

**What even all files can miss.** If $C$ is divisible by $P$ and by $N$, these two extremal arrays have *the same total on every indexed file*. In the upper endpoint every pass beats all failures or none. In the lower endpoint each failure beats all passes or none. Every file gives the same scaled grid count. Thus at any rational AUC $C/(RPN)$ the worst-case ambiguity over complete file tables of that AUC, allowing enough prompts, equals the sharp ambiguity from the AUC alone. The statement is about the worst indexed report, not the feasible set for each observed table.

With average AUC $q$, an alternative normalized description of the upper envelope interpolates between words $1^a0^N1^{P-a}$ at $a=\lfloor qP\rfloor,\lceil qP\rceil$ to average $qP$. The lower envelope interpolates similarly after swapping grades and replacing $q$ by $1-q$. This gives outer bounds for arbitrary $R$ and integrated ties by convexification. A single ordinary file total does not necessarily supply $q$.
