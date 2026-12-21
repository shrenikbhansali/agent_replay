# Is a single counting convention doing the work?

December 17 at 12:32 UTC. After inspecting [408](408_reach_pre.md). In the repeated 7B M runs, 22 of the 27 successful repairs beyond the entire fixed grammar arose from one induced rule, index 1 in the original bank. The input projects a column and an aliased count and has an ordering. The output projects only the first column and orders by the count descending. This is a plausible transferable procedure for questions asking for the largest group. The calibrated importance of this convention is also an obvious source of benchmark specificity.

Hold the historical scores and base decisions fixed. Before considering grades, produce the following policies on the 7B and 1B demonstrations and direct contexts using the same learner seeds and questions.

1. The original library and priority rule with four possible executions and the prefix scorer. Require exact recovery of the submitted actions in 406.
2. Remove this operator before generating the priority list, allowing other operators to use any freed execution slots. Keep a separate result removing every operator that jointly changes the projection and ordering.
3. Keep only the operator, ranking its results and accepting them with the shared score under the same margin. Compare a version that instead accepts its first valid novel result, dispensing with learned comparisons.
4. A compact manually specified baseline. Always inline the last projected count into ORDER BY and drop the last projection on a two-column SELECT with an aliased count, an ordered result and grouping. Keep the original direction. Try the same score on this candidate set. The two descending count conventions could be identical. This baseline uses information learned by inspecting earlier results.

An exact decomposition of existing submissions counts each changed decision's attributed recoveries and damage, using the same priority and operator tie-break as 396. A different diagnosis reruns the program without these edits. The two quantities may disagree when another edit can substitute. Dose or grade interaction with the weight learner remains exploratory. This study isolates the role of a learned operation at inference. It leaves counterexamples from those operations in the training set and thus does not remove the operation from learning. We cannot establish general transfer of entire libraries from these results.

