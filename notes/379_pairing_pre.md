# Pairing controls for allocating prompt exposure

17 December at 10:39 UTC. [Assignment hypothesis](378_assignment_pre.md) · [Source of original approvals](363_refresh_pre.md) · [First results](368_results.md). Before the teacher-forced score summaries.

For each model size choose the memory-bearing training prompts separately. Pair approvals *within the same database* by proximity in log target length, log direct input length, log number of added context tokens and log of (0.05 plus the original mean D negative log likelihood). Standardize those four coordinates and take remaining pairs with the smallest squared distance first. Match the odd leftovers across databases in the same way, leaving one direct-only example. This greedy pairing is a blocking device. No guarantee of perfect marginal balance follows from it. Report how many pairs cross databases, balance in training tokens and differences in average treatment score. Ignore repeated presentations after assigning each record once.

- **Help** assigns the memory context to the member with larger b. The other member uses D.
- **Hinder** does the reverse.
- **Coin** uses a fixed, seeded fair assignment within each pair.
- **Shuffled** uses the Coin assignment, breaking only the association between exemplar questions and SQL via a cyclic shift within each triplet. No other target or demonstration changes. This tests the training value of the actual associations. It is a negative control and is never put into deployment prompts.

There are 1,135 unique records with demonstrations per intervention. Optimizer seed 3631, rank eight LoRA, the original 144 steps of 16 records and identical target tokens throughout. Account for different prompt lengths. Use D/M/X/G calls on the same 1,436 old records and 1,244 development questions. Fit selectors on the earlier one-submission log following 374, then compare performance on 28 development databases with 10,000 paired cluster bootstrap draws. Primary comparison is Help minus Hinder at 7B on DMX coverage, successful selected answers, and mean success over the three procedures. Check the 1B sign, the two other ternary panels with G replacing M or X where available, and all four procedures. Include the simpler D, M, X and DM training controls on the shared three-call panel. Track shifts in distinct results per task, duplicate successes and selection misses. Compare the four interventions to the same-seed controls descriptively. An isolated positive result on one of many diagnostics remains exploratory.

Scoring the six contexts in 378 incurs an extra forward-pass cost. Three of the four interventions can be defined using just the scores of U.D and U.M. The implementation also uses U.D for blocking in the random controls. An additional intervention that explicitly uses past results from the current trained agent would have to justify the extra cost.

