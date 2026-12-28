# How far can the order move with meaningful score margins?

28 December 2026, 04:02 UTC. This extension follows the [constructive result](v4_rank_space.md). I have seen the original 13-model GPQA certificate, a full reversal with consecutive gaps of one decision in 2,560, and the obstruction to full reversal on IFEval. The original 13-model worst pairwise gaps and minimum edits for winners are known. The ordered-margin and budget tests below have not been run. The new Skywork PPE scores have not been linked.

A one-comparison win may be scientifically negligible. Keep the earlier matching constraints and models. Distinguish what ranks are mathematically attainable from what score gaps are substantial or typical. Labels, candidates and questions stay fixed. Inferences only concern that finite population.

## Ordered margin

For a requested permutation $\pi$ from best to worst, maximize the smallest adjacent margin. Use the original order reversed as the primary example, breaking original ties by index before reversing. Require the same comparison file for the entire ranking. Report an integer witness and a separate upper bound from nonnegative integer prices of the adjacent margins. Keep a gap between the bounds visible. Where feasible minimize the number of edited rows for the reversal, and show the budget curve.

Run GPQA and IFEval first. Include the other three tasks, the pooled mean and both credit conventions. Report full reversal at the smallest positive margin, 0.10, 0.25, 0.50 and 1.00 pp per adjacent pair. With 13 models, 0.50 pp per adjacent pair means at least 6 pp from first to last. Under the original rule all gaps for GPQA are multiples of 1/2,560. Round a threshold up when testing feasibility. As secondary checks sample 128 permutations from a fixed generator (NumPy PCG64, seed 221149) on GPQA. These are random desired rankings with score-informed matchups. The original score-blind experiment has random matchups, an entirely different distribution.

## Headline margins

Compute analogues for winners. At what winning margins (0.10, 0.25, 0.50, 1.00, 2.00 or 5.00 pp ahead of every rival) are there still multiple possible winners? What is the smallest number of row changes for any challenger to lead by that much? Reuse existing certificates. Refine estimates with integer optimization when a decision remains unresolved. In plots and text use separate visual marks for feasible and unexcluded cases.

## Positive controls and limits

Check whether common positive-margin gaps can be guaranteed for every ordering on GPQA. Allow disjoint binary score increments, multiple increments on a single row, two-model choice blocks and multi-row constructions. Retain the whole-order certificate at one decision if stronger searches fail. Offer bounds from impossible orderings or weighted inequalities even if most orderings tested are possible. A constructive proof gives a worst-case guarantee only for the chosen model list and exact finite design. Include the new models only after the prespecified comparison on the frozen 13-model witnesses. Compare with a simple remedy that removes dependence on arbitrary pair assignments by averaging valid opponents at fixed weights and discuss when that would change the intended measurement.
