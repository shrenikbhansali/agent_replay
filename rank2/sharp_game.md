# How costly is missing information about which systems compete?

Consider pointwise judges with strict rankings after a fixed tie rule and grades in $[0,1]$. Each chooses its highest-ranked member of an available quartet. The future question distribution is fixed. A schedule draws a quartet independently of the question, giving **each pair of 16 systems probability 1/20 of appearing together**. One implementation uses five rounds of four disjoint groups each, with every pair meeting exactly once. Any such schedule is feasible. The bound below also holds for all fractional distributions with these pair probabilities.

Write $V_j(d)$ for expected grade under judge $j$ and schedule $d$. A deployer knows all pointwise scores and grades in the target population but sees only pair probabilities for the schedule. A fixed strategy draws a judge independently of the quartet. The comparator knows the schedule and uses one judge throughout it. Neither can choose the best judge after learning which quartet or question arrived.

**Theorem.** For any $J\ge1$ the minimum worst-case regret of a fixed mixture satisfies
\[
R=\min_{\pi}\sup_d\{\max_j V_j(d)-\pi^\top V(d)\}
\ \le\ \tfrac14(1-1/J).
\]
For each $J\le 7$ equality is possible with binary grades and five-round schedules. Every judge can have the same per-question ranked grade sequence. For $J\le4$ the construction additionally equalizes the joint histogram of grade pairs and decisions on every named pair and the histogram of the rank of each named system. It does so without making any grades depend on the schedule. These are existence statements. They give no lower bound for any particular task.

**Proof.** Each name appears with probability $1/4$, since it meets 15 partners with probability $1/20$ each and meets three at once. For a fixed judge and question, the name at global rank $r$ wins with probability at least $\max\{0, (6-r)/20\}$ by a union bound over outranking names. The first five guaranteed masses sum to $3/4$. Only the other quarter of winner mass can change. Thus $\sup_d V_j(d)-\inf_d V_j(d)\le1/4$, also after averaging over questions. This argument works for general roster size and width as [derived here](exposure.md).

Set $a_j=\inf_d V_j(d)$ and $\Delta=1/4$. If $J>1$, choose $c$ with $\sum_j(a_j-c)_+=\Delta$ and use $\pi_j=(a_j-c)_+/\Delta$. For comparator $j$, the regret is bounded by
\[
a_j-\pi^\top a+\Delta(1-\pi_j)
\le c+\Delta-\pi^\top a
=\Delta(1-\|\pi\|_2^2)\le \Delta(1-1/J).
\]
The same argument gives a data-dependent bound if the individual extrema are available. For $J=1$ regret is zero. A uniform mixture need not have the worst-case guarantee for an arbitrary field.

**Attainment.** Use hexadecimal names $0,\ldots,\mathrm f$, with $0,\ldots,\mathrm b$ good and $\mathrm c,\ldots,\mathrm f$ bad. Lay out a permutation in four rows of four cells each. A schedule consists of its four rows, then its 16 nonhorizontal transversals in the affine plane over the four-element field. The last row is always the four failures. All schedules have an oracle ceiling of $19/20$. The following strings describe the three other rows, left to right.

~~~text
four-judge family      seven-judge family
0123 4576 b89a         0123 4a68 795b
0148 2596 b37a         267a 04b8 9135
024a 1597 b368         0245 1a68 937b
0679 12b4 a385         1247 08b6 a359
                       0367 14ba 9285
                       0469 1b57 823a
                       236b 04a8 7195
~~~

Judge $j$ starts with the first row of layout $j$, then ranks the four failures, then the remaining eight successes. On schedule $j$ this occurs in 17 groups plus two unhit good rows with no failure, giving 19 good choices. More generally it is correct if the group has no failure or contains a top-four success. On each other schedule those four first choices meet all three good rows, have no three on a line, and therefore hit $4\cdot5-\binom42=14$ distinct groups. Every unhit group contains a failure, giving exactly 14 good choices. Thus for any fixed mixture, choosing the schedule of a least-weighted judge forces regret at least $(1-\min_j\pi_j)/4$. Retaining any desired number of judges and corresponding schedules preserves the construction. All the judges also have identical expected utility when the menu is uniform at any width because their ranked grade words coincide.

In the four-judge family one can start with **any** good row of the judge's layout. Every such row meets all three good rows of every other layout, with no collinear triple. For 24 questions, cycle through the three possible starting rows, use all four cyclic shifts within rows and take both orders of each of the three groups of ranks (top four, failures, remaining eight) by reversing each group simultaneously. In the last eight ranks initially place the next two rows in cyclic succession. Each good name appears in the first group on a third of questions. Each good-good pair is ordered equally often both ways, as is each bad-bad pair. Mixed pairs put the good name first a third of the time. All named rank histograms are equal across judges as well. This example has artificial grade structure, with many perfectly good systems and a trivial historical policy. The regret claim is explicitly among the given judges.

The [standard-library checker](sharp_game.py) reconstructs the schedules, verifies every coincidence, pair record and rank histogram, and evaluates the lower and upper bound with rational arithmetic. Run `python3 -B -m rank2.sharp_game`. Discovery code is in [field_search.py](field_search.py) and [field_family.py](field_family.py). The examples require no reliance on the search or a linear programming solver.

## What a history-based test can and cannot show

Write $u_{Sj}$ for the expected grade of judge $j$ on set $S$. For a candidate mixture $\pi$ one linear program per judge maximizes $w^\top(u_j-u\pi)$ subject to $w\ge0$ and all pair frequencies $Aw=b$. This gives an upper bound on $R$. For any mix of schedule-recommendation pairs $(w_\ell,j_\ell)$ with probabilities $p_\ell$,
\[
\min_c\sum_\ell p_\ell w_\ell^\top (u_{j_\ell}-u_c)\ \le\ R.
\]
To see this, play the minimizing strategy against that mix. Its expected regret is at most its worst regret, and the best single judge in expectation against a fixed mix does at least as well as any randomized fixed strategy. Maximizing this lower bound gives equality by finite minimax on the vertices of the schedule polytope. [The solver](gap_game.py) generates schedules as needed and saves sparse primal witnesses and dual majorants whose feasibility and gap can be checked directly.

A frozen history-based mixture of recommendations need not be optimal on future questions. Its **population** advantage against every fixed judge remains a lower bound. A negative held-out advantage is evidence of poor transfer of that witness and does not certify a small population $R$. A post-hoc optimization over a finite test set can bound regret on those realized items without identifying the population value. A useful comparison can keep the schedules and recommendations fixed and deploy a simple within-group priority rule or a score adjustment using historical system rates.
