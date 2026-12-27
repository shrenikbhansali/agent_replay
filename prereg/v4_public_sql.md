# Can a reader benefit from swapping two solvers tied on a complete benchmark?

27 December 2026. The observation that motivates this test is **exploratory**. The following forecasts for previously unmeasured reader calls are prospective. Both the problem sets and the old solver grades are known. No additional exposure of any prior lockbox is needed.

## Starting point

[Study 1209](../notes/1209_pre.md) enrolled every question on the two public development sets with a local executor. The primary Spider grade is tolerant execution and BIRD uses result sets. Strict execution, multiset equality, and scoring only executable references are sensitivity checks. Count the 18 rejected BIRD references as zero under every policy. Keep the same three frozen proposal banks, including incomplete queries. The [read-only audit](../src/v4/published.py) checks the original receipts. No database is shared with the 21 BIRD training databases or the 10 BIRD development databases used in E8.1.

[Initial comparison](../results/v4/recoverability.json). On Spider, Qwen3-8B and Gemma 4 12B each get 784 of 1,034. With OLMo 3 7B as a backup, using it only if the primary query does not run increases these scores to 790 and 831. The backup could have rescued 48 and 64 questions under perfect choice, of which 6 and 47 were visible to this rule. Each rule is feasible. Choosing one after seeing these grades would be retrospective. Under strict grading, the two standalone scores are 731 and 745. Under the original BIRD grade, Qwen gets 667 and Gemma 781 of 1,534.

## New test

Replace Qwen by Gemma while keeping OLMo unchanged and testing each slot. Take all E8.1 Qwen and OLMo First, Last and Equal histories (three replicas each) and untrained readers. Use the E8.1 SQL reader prompt with the complete Study 1209 catalog and question including its evidence, the original labeling of positions and no source names. Allow complete prompts up to 8,192 tokens and use 224 new tokens. Keep full samples, malformed outputs and timeouts. Grade by the same Study 1209 CPU executor, with an additional E8.1-style extraction sensitivity. If technical issues require a change, log the reason before calling it a replication.

**Do static component scores omit something a learned reader exploits?** Learn a table of reader accuracies from *only* the original E8.1 pair on 934 already exposed development questions in both orders. Using the public proposal grades, predict the absolute before and after accuracy and hence paired gain under each ordering.

- The four-state model conditions on the two displayed correctness indicators. Same formula as [the initial lock](v4_forecasts.md). An unsupported cell backs off to perfect behavior on ties or 50% on conflicts.
- The nine-state model splits each failure by whether the proposed query executes. Fit each cell with four pseudo-observations at the four-state prediction to limit sparse-cell excursions. Changes in the mix of detectable and undetectable errors can affect this prediction even when two standalone scores coincide.
- Compete with no change, full and half standalone gain, position sensitivity times the standalone change, change in coverage, and change in execution fallback. The last is an important rival on Spider.

**Primary estimand.** Mean absolute error of predicted end-to-end gains across the two positions, histories and readers after averaging seeds within a history. Score Spider and BIRD separately. Report sign of the best slot for placement, slot-specific regret of switching versus retaining the current component, and raw accuracy. Compare the 4-state and 9-state forecasts, including where the latter loses. Break ties toward retaining the old solver. Also compare with direct evaluations on fixed sets of 32, 64 and 128 shared problems. Report calibration error under shifted domains, by cell, without refitting on the public outcomes.

**History.** Measure half the difference between First and Last in the gain difference across the two slots, analogously to v3. Include per-reader results, Equal and unadapted references. No prediction that the Spider interaction has a given sign. The exact equality in the main standalone grade makes a null valuable here. Sample databases with replacement within each benchmark and paired training seeds jointly. Report missing or unstable cases and leave-one-database checks. Forecast success requires a smaller error than the strongest cheap alternative on both tasks. This exercise alone cannot support a general forecasting law.

**Other studies.** Additional new solvers, learned index readers, post-hoc models, and counterfactual analysis of failure observability are exploratory. Keep them outside this comparison. The public score above does not establish an equivalence in underlying solver quality or an effect of learning. It is a fixed-benchmark example with a transparent fallback.

### Technical note · 09:42 UTC

The preliminary CPU replay (8024023) stopped when a BIRD reference returned a different row count on the current date. Apply the existing [1209 clock amendment](../notes/1209_time.md) for that same enrolled executor. Use its process-local SQLite time source at 23:11:59 UTC on 23 December 2026. Require exact replication of the original three proposal scores on all 2,568 questions before grading new readers. Report exclusion of the 40 flagged BIRD references as sensitivity. No change to the population, hypotheses or estimates. No new reader outputs have been scored.
