# Empty-list sensitivity and fallback accounting

31 December 2026 UTC. Secondary checks added after the direction review by Claude, before any new decodes. The [locked prompt experiment](v4_absence.md) retains its primary decisions. This is a smaller exploratory test of the reviewer's suggestion. Evaluate the frozen MATH models in the new prompt experiment and use all 24 trained adapters and the four matching base evaluations in the retrospective analysis.

## Secondary decoding criterion

In addition to the original numeric-box grading, accept a single exact numeric final line or an explicit final answer of the form “The answer is ...” or “Final answer: ...” at the end of a terminated response when there is no parseable last box. Strip one layer of math delimiters and an optional final period. Never select among multiple numbers using the key. Reject verbatim copies, capped answers and code-like expressions. This test is specific to format failures. An unchanged gap cannot establish loss of internal knowledge.

## Retrospective fallback

Reconstruct the 384 problems per domain from the frozen transfer study. Validate the matching grades, outputs and identities and the per-step checks across histories. In each display count cases with zero, one and multiple available passes. Keep both upgraded orders within the same problem. Annotate the subgroup where all candidates terminated and no proposal passes. Count task success, exact wrong copies, cases where a copied capped proposal becomes a success after a terminated reply, nontermination, and success alone. In MATH count exact question-only and full user-message echoes among solo replies. Compare each arm with the unadapted reader and compare the two trained histories, reporting seed-wise results and a paired 95% interval on accuracy.

The composition of the no-pass group is endogenous to the proposals. Do not infer from a difference between these subsets that giving a model wrong advice caused it to fail. The support for a stronger claim must come from a new within-question manipulation. No diagnostic result changes the failed transfer or composition decisions.
