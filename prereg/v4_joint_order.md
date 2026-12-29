# When does a pairwise audit of the two shuffles miss the dependency?

**29 December 2026, 11:59 UTC.** This test was motivated by the earlier lettering and display effects. We have seen choices in both orders and early student outcomes for the separate letterings, including some reversed displays. No student in this test has been prepared or fit. This is a new training intervention on familiar judges, students and test problems. The simple forecast is also a transfer test from one intervention to another on familiar data.

## A pairwise blind spot

Let J indicate the order in which the judge sees two solver proposals, L whether A or B is on top for the judge, and S the proposal order at the student. Use signs ±1 throughout. Put the first solver first for J=+1 and S=+1. Put A on top for L=+1. Suppose each variable is balanced and every pair is independent. The joint law necessarily has the form

$$P(J=j,L=l,S=s)=(1+\theta jls)/8,\qquad -1\le\theta\le 1.$$

Indeed in the product expansion of the three binary event indicators the individual and pair means vanish. If a judge selects letter sign H (+1 for A), the chosen solver identity is JLH. Its position in the student's prompt is JLSH (+1 for first). For a randomized assignment of triples, independent of the problem and of the judge's potential choices, the expected imbalance in training targets is therefore $\theta E[H]$. Averaging over J and L, the term $E[H]$ equals the judge's frequency of picking the top solution under AB minus that under BA. The two extremes are attainable by sorting the student's proposals by their hidden letter or in reverse letter order. The judge sees the same cases, labels and proposals in both. All two-variable tables of J, L and S agree even though the marginal position of the demonstrated solution can reverse. An audit including the selected solution or the full triple can distinguish them. An audit of *all* possible metadata is not claimed to fail.

## Intervention

Use the same 5,088 training questions, test questions, candidate proposals and fixed judgments as the [display crossing](v4_order_by_letters.md). Keep 1,136 of the 1,139 distinct ties by increasing hash of `["joint-keep", id]`. Fix the remaining three to the first solution under AB in the sense of the judge's actual choice on solver order 0, and leave their student order at 0. The 3,949 unambiguous cases use the established single-display practice. Randomize the 1,136 retained ties by increasing hash of `["joint-order", seed, id]`. Assign successive rows the eight binary triples of orientation (0 for first solver first), lettering (0 for A first), and an independent bit (0 for first solver first) in lexicographic order, repeated 142 times. Assign the very same judge decisions in all three arms.

- **A first** sorts the student's solutions by the letters that were on them, without printing the labels. In bit notation student orientation is orientation XOR lettering.
- **B first** gives the student the reverse display.
- **Independent** uses the third bit.

These are constructed display rules. Randomization is balanced over the 1,136 cases, with no subgroup guarantee. Each pair of bits among judge orientation, lettering and student orientation has four cells of 284 in *every* arm. Require an independent enumeration from the solver IDs and the actual tokenized schedules. Require exact equality of training targets by problem, update order, loss denominators and initialization across arms, plus identical evaluation prompts. Hold display assignments constant across all judges in each fit. Record the empirical position of the chosen reply, the triple count and the imbalance conditional on the chosen letter. The letters do not enter the student's input.

Use Mistral Small 24B, OLMo 3.1 32B, Phi-4, Granite 3.3 8B, Qwen3 14B and Gemma 4 12B as judges. Fit OLMo 3 7B and Qwen3 8B students on the numerical teaching task, in all three assignments with new seeds 198001, 198002 and 198003. Use the same single-display optimization and evaluation as the previous test (318 updates, rank 16, 16 questions per update). Commit to all 108 fits irrespective of the first results. Accumulate one complete fit per cell before reporting an interim aggregate.

## Outcomes and decision

Use the existing 247 GSM8K, 181 SVAMP and 496 TabMWP conflicts. Write G for first-correct minus second-correct accuracy in points. For the specific computed mistake flip the sign. For each endpoint report G for all three arms. The primary contrast is (G for A first minus G for B first)/2. Also test whether A first exceeds Independent and Independent exceeds B first. Average the six judges and three tests equally for each student, giving twelve primary comparisons (three contrasts by two endpoints by two students). Require all twelve to have a positive adjusted lower endpoint and positive direction in each of the three fits for the full result. A positive half-difference alone establishes a weaker result. A sign reversal of G is separate and must be shown explicitly. Do not infer the effects hold for every judge.

Use 10,000 paired crossed bootstrap draws with seed 198904, synchronized fit draws across tasks, preserving each entire question across assignments, students, judges, and outcomes. Report 95% two-sided percentile intervals, and for the twelve primary comparisons also use two-sided percentile intervals at $1-0.05/12$. Report all cells, all fits and both order-specific full-workload accuracies with the changes when moving to Independent. No decision on utility based only on a decrease in order effects. Three fits cannot resolve training variability well. The intervals condition on the selected tasks, judges, student families and previous exploration.

Compare the original frozen $d C_{\max}$ forecasts with the new half-differences. Give MAE over 36 cells per endpoint against zero, a common d and the original measured single-display lettering effect under a shared shuffle. This is secondary. Do not fit parameters to this intervention. Preserve the previous prospective validation separately. Absence of predictive advantage does not negate identification of a hidden association.
