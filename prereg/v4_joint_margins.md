# How large can the gaps be if every published score has to match?

28 December 2026, 08:29 UTC. Exploratory strengthening of [exact reference calibration](v4_incumbents.md). We have seen the GPQA switch certificate for all six-judge rankings with all 13 reward-model totals fixed, the failed IFEval single-switch search and the margin results for one requested reversal per dataset. No searches for margins on the other complete rankings have been run with the reference constraints. Evidence is from the same frozen grids linked in that plan. No extra data or model use.

For **every** permutation of the six paired judges on each of GPQA and IFEval, ask two questions while preserving all 13 reference scores, the same labels, side exposure and per-question pair multiplicity profiles.

1. Can one common assignment per order put the winner ahead by a substantial margin, with all other gaps strictly positive?
2. Can one common assignment per order put a substantial margin between **each** successive pair of judges?

Work in the integer unit, 1/10,240 of total score, including ties. A strict gap is at least one unit. Seek the largest **guaranteed** margin attainable for every requested permutation, separately for both questions. A lower bound needs an integral witness for each of the 720 orders, reconstructed independently. A matching upper bound needs only one requested order that cannot be attained with a larger gap. Use a continuous relaxation to locate tight orders, retaining integer dual weights so exclusions can be checked without trusting the optimizer. Search from the smallest of these upper bounds downward. Report any unresolved bounds and the fraction covered. If even a strict ranking is impossible identify a concrete excluded order and bound. Measure how many rows and opponent slots change. Distinguish attainability, including how closely the remaining scores are separated, from the probability under any score-blind distribution.

The calculations are finite, conditional on scored answers and the stored scoring rule. Do not release local assignments. Publish aggregate integer bounds, digests, protocols and independent checks. On each side of the comparison study use the existing ordering of the six judges in the frozen grids. For exploratory descriptions round towards lower guarantees.
