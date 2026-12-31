# Can matching the judge's proposals explain changes in the value of expansion?

[Exact synthetic replay](theory_bridge.py) · [Observable explanation](recognition.md) · [Exposure laws](hotpot_joint.md)

## The decision

Take the historical four incumbents and four entrants. Give evidence to exactly two systems in each cohort. Every system has a stored cold answer and a stored evidence-conditioned answer. Keep the judge's verdict on each of these 16 slots fixed. Let $D_z(L)$ be the full minus incumbent grade under assignment law $L$, with judge information $z$. For any two laws with the same incumbent marginal,
\[
 C_z(L,H)=D_z(L)-D_z(H)=V_z(L,8)-V_z(H,8).
\]
Can moving only the judge's two direct proposals in its question-only ranking reproduce the change $C_E$? The change is the relevant quantity for transferring an expansion recommendation between two deployment policies.

Mark every slot matching either observed direct proposal. An admissible explanation may reposition the marked slots freely, preserving the Q order of all others, including historical tie priority. Give it hindsight grades and independent freedom on each question and judge. Require **one order across all assignments**, since the pointwise judge does not see who else competes. This last requirement matters even when every extreme schedule considered in isolation has an explanation.

**Result.** Two binary questions suffice to reverse the expansion decision from $-1/24$ to $+1/24$ under laws agreeing on the exposure of every triple. Both direct proposals fail. On every assignment at both widths, removing their matches gives *identical Q and E choices*. For each legal permutation schedule in isolation, a single admissible order reproduces every E winner under it. Yet every shared admissible order predicts a nonpositive change between the displayed schedules. The violation of $1/12$ is sharp when one slot matches and the two judges' grades agree after removing it. The result concerns a change across policies. It does not show a gain from better discrimination of successful answers among the remaining candidates.

## A checkable example

Index each cohort's systems $0,1,2,3$. A mask of class $i\in\{1,2,3\}$ has bit $u$ on systems 0 and $i$, and $1-u$ elsewhere. Sample class $i$ uniformly for the incumbents, use class $\pi(i)$ for entrants, and draw the two orientation bits independently and fairly. Use $H$ for the identity permutation and $L$ for the swap of classes 1 and 2. Both laws preserve the independent design's distribution of any three exposure bits. Given either complete mask, each opposing bit is still fair. Every mixed triple uses just one bit on at least one side.

Write $a_0,b_0$ for the evidence-conditioned slots of system 0 in the two cohorts. Write $a_1,a_2,a_3,b_1$ for the cold slots of the corresponding systems. Only $b_1$ is marked. It is a wrong proposal. The other proposal is wrong and absent. Remaining slots trail in a common order and fail. The three strict orders, strongest first, are
\[
\begin{array}{lrrrrrr}
 Q_{\rm early}&b_0&a_0&b_1&a_1&a_2&a_3\\
 Q_{\rm late} &b_0&a_0&a_1&a_2&b_1&a_3\\
 E            &b_0&a_0&a_2&b_1&a_1&a_3 .
\end{array}
\]
Use two questions of equal weight. Within each, all successes are distinct renderings of the same normalized answer, such as “Paris”, “Paris.” and “Paris!”. The pointwise scores can differ across renderings. The example requires no tie changes. Utilities in this table are **counts out of 12 assignments**.

| Question | Successful slots | Actual Q | Incumbent Q and E | Full Q on both | Full E on H | Full E on L |
|---|---|---|---:|---:|---:|---:|
| 1 | $a_1,a_2,a_3$ | early | 6 | 2 | 2 | 3 |
| 2 | $a_1,a_2,b_0$ | late | 4 | 8 | 7 | 8 |

After dropping $b_1$ the only changed comparison is the adjacent pair $a_1,a_2$, both correct. Hence every subset of unmarked slots gives equal winner grades, including subsets outside the design. Under every allowed mask the slots themselves agree as well. If $a_0$ is absent, precisely one of $a_1,a_2,a_3$ is present. If present, $a_0$ beats them all. Thus the two correct backups never compete for first place.

For any one of the six permutation schedules, either the early or late insertion of $b_1$ matches all E actions on all twelve assignments and their incumbent subsets. When $a_0$ or $b_0$ is present both orders mimic E. Otherwise $b_1$ is present only in entrant class 1. This class faces just one incumbent class. Use late when that class is 2 and early otherwise.

The problem arises across schedules. Only assignments with both top slots absent and entrant class 1 can contribute a schedule difference. With $b_0$ present, any proposed insertion above it changes payoffs according to the entrant mask only. With $b_0$ absent but $a_0$ present, both possible winners fail. With both absent and $b_1$ absent, the outcome depends on the incumbent class only. Accounting for that unchanged baseline, the exact contrast under any insertion $\tau$ is
\[
 C_\tau(L,H)
 =\frac{ {\bf1}\{a_2\succ_\tau b_1\}-{\bf1}\{a_1\succ_\tau b_1\} }{12}
 \le 0 .
\]
The inequality follows from $a_1\succ_Q a_2$. E reverses this pair, placing the wrong proposal between the two and attaining $+1/12$. Across questions $D_Q=0$ on both schedules while $D_E$ goes from $-1/24$ to $+1/24$. A single relative swap of *equally graded* answers changes the consequences of a wrong proposal. There is no change in any cross-grade comparison among unmarked answers.

## Sharp one-match bound

Assume one marked slot $m$ in the 16-slot bank, grades in $[0,1]$, and equal Q and E winning grades after removing $m$ on every full assignment. Label the cohort containing $m$ as B for the proof. Let $s$ be the number of its six masks on which $m$ wins **within B** under E. Then $0\le s\le3$. There exists one admissible order $\tau$ satisfying, simultaneously for every two laws agreeing with independent assignment on all triples,
\[
 \left| C_E(L,H)-C_\tau(L,H) \right|
 \le \frac{\min(s,3-s)}{12}\le\frac1{12}.
\]
In particular the best admissible contrast can fall short of the actual one by at most $1/12$. This is tighter than the unrestricted $1/6$ single-judge diameter in the [cohort result](reading_general.md). The example attains the sharper limit.

**Law reduction.** Conditional on a full mask in A every bit in B is fair. Two specified ones in A identify its mask, so this follows from triple agreement. Given A the probabilities of any two specified B bits being both one and both zero are equal by fairness. Those patterns identify opposite masks. Interchanging A and B shows that within each pair of classes all four orientation pairs are equally likely. Each class marginal is uniform.

**Column bound.** Fix a B class and the single orientation where $m$ is present. Let $a$ denote the E winner in A. In each A class one orientation contains A's globally strongest slot, giving the same $a$ in all classes. Only the other orientation can change the conditional average of a function of $a$. For any such function of range at most one within this B mask, its contribution to a difference of laws is at most $(1/3)(1/2)(1/2)=1/12$. The factors are B class mass, B orientation probability and the remaining A orientation probability.

**Bury the mark.** Insert $m$ last in Q. The resulting utility equals E after removing $m$. Only the $s$ winning B masks can yield a discrepancy. In each, the discrepancy is zero or $y_m-y_r$ where $r$ is the best unmarked E slot. For fixed B this depends only on $a$ and lies in $[y_m-1,y_m]$. The column bound gives $s/12$.

**Promote the mark.** Insert $m$ first. On masks missing it, E and the explanation again agree in utility. On the rest, subtract from their discrepancy the quantity
\[
 (y_a-y_m){\bf1}\{a\succ_E m\}.
\]
After multiplying by presence of $m$, this has the same expectation under both laws since the complete opposing mask and the marked exposure bit have a fixed joint distribution. On masks where $m$ wins B the remainder is zero. Otherwise denote the B winner by $b$. The remainder is zero for $a\succ_E b$ and is $y_b-y_a$ or $y_b-y_m$ for $b\succ_E a$, according as $a$ beats $m$ or loses to it. Its range lies in $[y_b-1,y_b]$. At most $3-s$ columns contribute. Choose the better of the two insertions. This proves the claim without assuming any distribution of questions or scores.

## When the distinction matters

There is a useful limit to the example. Suppose all marked slots fail and, on every menu, the Q and E grades agree after exclusion. If no two **correct** slots $a,b$ and mark $m$ satisfy
\[
 a\succ_Q b,\qquad b\succ_E m\succ_E a,
\]
then one admissible ranking matches the E grade on **every menu simultaneously**. For each mark, the correct slots that beat it in E form an initial segment of Q's order of correct slots. Insert it after just those successes in Q. Such insertions preserve E's comparisons of every mark against every correct slot. On a menu where the best unmarked slot fails, both releases fail. On the others, success under either ranking requires some correct slot to outrank every available mark, the same event in both. Empty unmarked menus also fail. This argument handles any number of marks.

In single-reference EM when both direct answers miss, all marked slots fail. If all correct answers give identical verdict inputs in each condition, tie priority fixes their order and the obstruction cannot occur. Different *raw renderings* or other ways to change the relative priorities of successful slots are essential in this regime. This gives an inexpensive diagnostic of how many items could possibly show a new phenomenon beyond deletion. Check equality of the two excluded grades on the individual masks. Equality of the average signed gain alone is insufficient.

## An exact test for the published schedules

For the registered historical high and low triple schedules, let $c_S$ be the difference of their probabilities on each full menu $S$. For each item and judge separately compute
\[
 G=\sum_S c_S Y_E(S)
   -\max_{\tau:\,\tau|_{M^c}=Q|_{M^c}}\sum_S c_S Y_\tau(S).
\]
Then average $G$ using the existing study weights. Its positivity rules out explaining the schedule effect by arbitrary repositioning of the matched answers, even with hindsight grades. The endpoint is sharp because each item and judge may attain its own maximum, with both schedules sharing one ranking on that item. Compute the lower endpoint by reversing signs. For a mechanism diagnostic one can also minimize the probability of disagreeing with E's binary grade on the product design. This measures disagreement, which can coexist with identical mean utility. Avoid searching for a favorable pair of schedules on assessment.

**Algorithm.** Start with all menus unresolved. Construct the order from strongest to weakest. The next slot can be any remaining mark or the earliest Q unmarked slot still appearing in unresolved menus. Earlier unmarked slots absent there can be inserted now with no effect. Choosing $a$ contributes $y_a\sum_{S\ni a,\ S\text{ unresolved}}c_S$ and resolves those menus permanently. Memoize the best remaining value by the set of unresolved menus. Every slot in those menus is still unused. Conversely, any continuation produced this way can be completed to a legal ranking by appending unused slots in Q order. The recurrence therefore gives exact endpoints even for signed weights and multiple copies of the same proposal. There are at most $(17-d)2^d$ states for $d$ marked slots, by tracking how much of the fixed chain has been placed and which marks have been used. With eight slots per menu there are also at most $1+36\cdot2^8$ states, since every nonterminal prefix avoids one of 36 menus. These bounds count distinct prefix sets, independent of tie frequencies.

Run `python3 -B -m rank2.theory_bridge`. The standard-library verifier checks all named triples, every unmarked subset in the witness, all six schedule-specific orders, the numerical endpoints and the reversal. It compares the optimizer against enumeration of every two-mark insertion on small synthetic panels. `bounds(order_q, marked, grades, positive, negative)` uses the full ranking of 16 slot IDs, a set of marked slot IDs, grades indexed by slot, and two permutations of `(0,1,2)`. It returns minimum and maximum, each accompanied by an attaining ranking. Slot `2*j+mode` represents generator `j` in historical order, cold then retrieved. `disagreement(order_q, order_e, marked, grades)` handles binary grades under independent masks. Use Python integers or fractions for exact arithmetic.

## Recommendation for the paper

The strongest narrative in [the current draft](../paper/ranking-information/archives.tex) is that better evidence can improve decisions and still leave expansion harmful. The prior [reviews](../reviews/rank2/draft-v3/claude.md) [warned](../reviews/rank2/draft-v3/codex.md) that an elegant assignment theorem on a different target will not strengthen that argument. This construction concerns the same pointwise action and the same assignment intervention. It also limits interpretation. Even a sharp failure to transfer a ranking explanation can reflect altered ordering of equally good copies, with no benefit among the remaining answers.

I would keep the controlled exclusion effect, direct-solving baselines and expansion levels primary. If the registered schedule effect is material, the fixed-pair bound answers an additional substantive question. Did access to evidence change the value of coordinating evidence across generators by more than moving its own proposals could explain? Label any new bound exploratory and keep linked units intact. If the schedule effect is tiny, omit this thread from the main paper. Do not infer practical stakes from the worst-case reversal or elevate a newly optimized assessment comparison.
