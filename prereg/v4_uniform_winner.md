# Can a different model actually win with every row kept uniform?

**28 December 2026, 14:08 UTC.** We know all recorded scores, the deterministic ranking constructions and the [separate pairwise probabilities](v4_row_randomness.md). In particular, the GPQA and IFEval published runners-up can beat the leader up to 83.6856% and 91.2365% of the time respectively. These bounds concern one comparison and need not be attainable for first place. The two simple shared draws show no such winner changes. This follow-up is a score-aware construction. It is a test of the logical sufficiency of a benchmark design condition, with no prevalence claim.

## Target

Use each of the five PPE tasks and 13 original reward models exactly as in the previous calculation. Assess the probability that the released runner-up beats **all twelve** rivals strictly under a common file with each row exactly uniform on legal assignments, allowing arbitrary dependence across rows. The primary target is the same GPQA test as in the sharp deterministic result. Include all tasks, especially failures. Require at least one decision of margin versus every rival. Also test at least 0.5, 1 and 2 percentage points over the whole task, rounding up in decision units. These sensitivities address the cost of avoiding knife-edge orders. Explore other contenders only as a secondary analysis. Compare against existing independent probabilities or bounds. Also explicitly check which models can win with rank-blind sharing of a draw.

## Upper certificate

For any fixed distribution over the twelve rivals, a champion with minimum margin $k$ beats their weighted average by at least $k$. Apply the previous upper-tail integral bound to this new surplus. A linear program can seek strong weights. For every reported bound, verify the weights as nonnegative rationals summing to one and the inequality with exact arithmetic, independently of floating-point solver status. Include the special case with unit mass on the released winner. Never label this relaxation exact without a realizing construction.

## Lower certificate

Supply a set of successful full files with nonnegative rational probabilities whose sum is the claimed lower bound. Check each file for legal assignments, side, exact exposure and repeat counts, and test against all twelve rivals using the original tie rule. The sum of the weights using any particular assignment on row $r$ must be at most $1/n_r$ if $n_r$ choices are available. Fill the remaining probability independently using the unused masses on each row normalized by their common total. This certifies a full joint law even if the completion also allows more wins.

Possible search algorithms include weighted collections of schedules that share capacities, integral quotas, flow or mixed-integer allocation and margin balancing via swaps. For a bound attained on exactly one binding rival, use the two neighboring integer schedule sizes at a common denominator. Transfer enough favorable surplus from one to the other to balance the scores exactly across both schedules. Search and verification should be separate programs. Record timeouts as unresolved. A gap to an upper bound is not proof that higher values are impossible.

Any release should permit checking the winning files directly from the public score data without repeating the search. Give exact denominators, cohort, ordering, probability thresholds, code, data hashes and tests for corrupted witnesses. Never combine different maximizing laws into one distribution.
