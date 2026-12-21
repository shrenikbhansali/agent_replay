# Joint choice of weights and retrieval

December 17, 09:43 UTC. [Prompt intervention](366_prompt_pre.md) · [Logic](367_retests_pre.md). No new 366 programs have been graded. The direct-only, standard voting and re-fitting results in 364 are known at both sizes.

At each size cross the original model U and the four training conditions D, M, X and DM with the three deployment prompts D, M, X. All prompts on a given request agree across model versions. We denote a cell by training condition then deployment prompt. The primary 366 contrast is

    (M.M − M.D) − (D.M − D.D).

Also report the change in M versus X as a function of weight condition, the analogue under X training and the matched diagonal M.M against X.X and D.D. DM tests whether splitting prompts during teaching removes a possible specialization. A successful interaction can arise entirely from degrading mismatched cells. No superiority claim without absolute comparison.

For each model version also run the same three-way D, M, X selector as in 364, recalibrating on the old 7B B log. The changed policy chooses among new proposals after training. Use one-call fixed-procedure selectors, a single extra version formed by sharing a single prompt across three trained weights (D, M, X) and a three-way diagonal D.D, M.M, X.X. Expose no program from the 7B collector for deployment. If the harness can make three calls, assess whether variation in prompts, weight versions or both helps. Deployment cost includes access to every version used by that strategy. Use identical execution and aggregation choices with a fixed order for breaking ties. Compare the calibrated set loss, independent known labels, vote, and one call with the largest number of guaranteed wins. Use the previously collected calibration feedback to estimate coverage, solve for a constrained selection rule, then seal actions before evaluation on 28 separate databases. Report all contrasts with means and paired by-database uncertainty conditional on these learners. No adaptation to the new scores in this experiment.

Assess whether the memory-by-weight interaction can be measured more cheaply than the separate effects. Count judgments required for exact calibration and development comparisons in a separate audit. No additional answer may enter the 364 or 368 training pipeline. Keep diagnostic checks separate, including those on failed or ambiguous tasks.
