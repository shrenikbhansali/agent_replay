# Who should read the retrieved paragraphs?

**Prospective proposal, before any answer or grade inspection.** The most useful
comparison gives the same BM25 pair either to every generator or to the selector
scoring their answers. The cleanest new experiment then changes **which readers
get the evidence together**, holding even the distribution of the four-reader
decision fixed. Both use the same score bank.

## Main decision

On [HotpotQA distractor validation](https://aclanthology.org/D18-1259/), generate
one short answer with no context and one with the question's BM25 top two,
for each of eight fixed systems. Rank systems by equal-weight historical answer
EM across the two modes, ties by roster index. Freeze the first four as incumbents
and the rest as entrants. Use that priority at both widths, without identifying
the generator or generation mode to the judge. Score every candidate separately
by each of three frozen judges given Q (question), R (same BM25 paragraphs)
or A (the annotated document pair). Integrate **payoffs** over a uniform judge,
retaining the same judge across paired conditions. Use the official answer EM
and separately F1. Neither is a supporting-fact score.

Let $V_{gz}(k)$ be selection EM when all generators use mode $g$ (0 cold,
1 retrieved), the judge uses $z$, and $k$ is 4 or 8. Write $\Delta_{gz}$ for
eight minus four. My prediction is that retrieval at selection makes the
additional four systems **more useful** than retrieval at generation,

$$
I=\Delta_{0R}-\Delta_{1Q}>0.
$$

The rationale is that giving every entrant the same imperfect paragraphs can
duplicate incumbent successes and mistakes. A selector with the paragraphs
may instead distinguish plausible alternatives. The contrary prediction is
credible on bridge questions requiring an entity that cold models cannot
supply. Report all four deployable cells. Decompose
$I=(\Delta_{0R}-\Delta_{0Q})-(\Delta_{1Q}-\Delta_{0Q})$ and also report
$\Delta_{1R}-\Delta_{1Q}$. This separates a benefit of selection evidence from
a drop in early-only expansion. The candidates change across generation modes.
Only contrasts holding $g$ fixed isolate information for a fixed answer bank.

Predeclare a claim sequence. First require $I>0$, then positive
$\Delta_{0R}$ and $\Delta_{0R}-\Delta_{0Q}$, then require
$V_{0R}(8)>V_{1Q}(8)$ before recommending the late allocation. A large first
effect can arise solely from a weak four-system starting point. Report the
cold oracle upper bound $U_0(8)-V_{1Q}(8)$ for the last contrast. For each
mode, expansion equals new oracle coverage plus shortlist selection loss
minus full selection loss, where loss is oracle minus realized EM.

Both policies use $k$ generator calls and $k$ verdicts, with $k$ contextualized
inputs. This matches logical exposures. Model sizes, decoding, token counts
and judge prefix caching can change cost substantially. Report these separately,
including direct solving by each judge with R, the history-picked single generator
and generation mode, normalized voting, cheap lexical reranking and a
history-fit one-verdict veto. A claim of operational superiority needs the
stronger baselines and measured costs.

## Keep every four-reader outcome distribution unchanged

Here is the stronger intervention at a **hard** budget. In each cohort of four,
give exactly two generators R and two Q. Each of the six possible masks must
be uniformly distributed within its cohort on **each question**. Draw the
incumbent mask $a$ uniformly. Couple the entrant mask as $b=\pi(a)$ for a
permutation of the six masks. This changes no reader's marginal input or
answer law, neither cohort's joint law, and no statistic of either cohort
evaluated in isolation. Every deployment spends exactly four contextualized
generation calls, with one answer per system. Only the meetings change.

For fixed judge condition $z$, construct the $6\times6$ table $F^z_{ab}$ of
eight-reader mean grades on history. One call bank suffices. Each cell compares
the two independently ranked cohort winners. Among **all** couplings with
these uniform marginals, a best one maximizes
$\sum_a F^z_{a,\pi(a)}/6$ over 720 permutations, by doubly stochastic
decomposition. Learn one maximizing permutation under R, breaking ties
lexicographically. Freeze it. Compare to independent uniform masks (all 36
cells) on assessment. Their entire four-reader laws agree, so their level
difference equals their expansion difference exactly. Compare this advantage
under R versus Q with the **same** permutation. Include same and complementary
masks by historical rank as simple controls. Integrate every lottery exactly.
This secondary test may have little power. A historical max–min spread would
greatly overstate evidence of a deployable improvement.

**Sharp diagnostic.** For a single item and judge, sort the twelve cohort
winners by the common score order, keeping separate copies for repeated
winners with arbitrary fixed copy ties. In prefix $r$, let $h_r$ be the larger
of the two cohort counts and $c_r$ the number of EM successes. Include the
empty prefix. The attainable interval over couplings is exactly

$$
\frac{1}{6}\left[
\max_r\{h_r-(r-c_r)\},\quad 6-\max_r\{h_r-c_r\}
\right].
$$

Proof. A permutation pairs six incumbents with six entrants. A proposed set
of six winners is feasible iff it includes at least $h_r$ winners in each
prefix. Every prefix loser needs a distinct earlier winner from the other
cohort. Conversely scan in order, assigning each loser an unused such winner.
The prefix inequalities guarantee availability in each direction. For a
proposed total $s$ correct, choose the earliest $s$ successes and earliest
$6-s$ failures. This maximizes all prefix counts simultaneously, attaining
$\min(s,c_r)+\min(6-s,r-c_r)$. Requiring this to exceed or equal $h_r$ gives
the two bounds, including availability at $r=12$. Mixtures fill the interval.
Itemwise endpoints allow hindsight separately by question and judge. For a
single common law, optimize the averaged table instead.

A useful visual proof uses a swap of partners on two rows. Sort the four
participating cohort winners. The strongest wins under either pairing. If the
top two belong to the same cohort both win either way. Otherwise one pairing
puts them together, returning ranks 1 and 3, and the other returns ranks 1 and
2. The entire difference is the grade of rank 2 minus that of rank 3, divided
by six. Repeated answers and grade ties erase effects.

## A simpler mechanism check with larger exposure contrasts

Give each entire cohort either cold or retrieved generation. Compare a fair
coin over $(0,1),(1,0)$ with a fair coin over $(0,0),(1,1)$. These also agree
on the four-reader law. Here the context budget agrees only in expectation.
The same swap identity applies with denominator two. For binary oracle
coverage let $C_g,D_g$ indicate whether each cohort contains any correct
answer in mode $g$. The split-minus-synchronized gain per item is exactly
$(C_1-C_0)(D_1-D_0)/2$, by expanding the OR of the two coverage indicators.
If both cohorts succeed only with retrieval, splitting gains half a point
on the unit scale. If one works only cold and the other only with retrieval,
splitting loses half. Compare observed winner and coverage effects side by
side to distinguish opportunities created from opportunities exploited.

**Broader backup principle.** If only each system's half exposure and a
complement-closed mask constraint are fixed (e.g., exactly four of eight), the
top of all sixteen slots wins with probability one half for each item and
judge. The entire remaining half can be placed on *any* slot reachable when
the top is absent. Pair its realizing mask with the complementary mask
uniformly. Mixtures give every distribution on these backups. Reachability
requires selecting the target and suppressing every higher slot without
conflicting assignments or exceeding the cap of four in either mode. This
construction need not preserve uniform mask probabilities **within** each
cohort, hence the stronger prefix calculation above.

## Guardrails

* Freeze sampling, decoding, prompts, BM25 tie order, split and enrollment
  before grading. Use the same title and paragraph formatting and canonical
  ordering for R and A, without sentence tags or support flags. When the
  pairs coincide, the judge inputs and actions must coincide. Use A only
  as privileged information. Report R–A discrepancies by document overlap
  without calling them randomized retrieval effects. See [Yang et al.,
  Table 7](https://aclanthology.org/D18-1259.pdf#page=8) for earlier
  gold-context ablations.
* Before grading assessment, seal decisions. For any frozen EM contrast,
  collapse the signed lottery masses on identical normalized answers within
  each item. With one reference string, the true contribution equals the
  coefficient of its class, or zero. The minimum and maximum including zero
  give a sharp grade-free range for arbitrary reference strings. Average
  with the target weights. A ceiling below a practical threshold rules out
  a substantial effect before testing. A larger ceiling gives no assurance.
* Use one paired observation per question, cluster linked questions and
  report sensitivity to repeated source documents. Keep test labels out of
  splitting and fitting. The three judges and the 36 allocations are repeated
  measurements. Report paired intervals and apply the main sequence only
  to predetermined EM contrasts.
* Combining retrieved and parametric information and pairing passages have
  precedents in [COMBO](https://aclanthology.org/2023.emnlp-main.286/) and
  [Astute RAG](https://arxiv.org/abs/2410.07176). The stronger distinction
  here is a controlled allocation of the same retrieval to fixed readers
  and selectors, including a deployment effect that **cannot be due to
  any change in either constituent cohort's performance**. The assignment
  algorithm alone is standard.
