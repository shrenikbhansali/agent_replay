# Replay and archive calibration

[All directions](../README.md) · [Drafts](drafts/README.md) · [Experiments and code](experiments/README.md) · [Results](results/README.md) · [Proposed benchmark comparison](../BENCHMARK_PLAN.md)

**Question.** When an agent rehearses the same tasks with different combinations of aids, what does it learn to rely on? The original [paper](drafts/replay.pdf) distinguishes a shift in the accessibility of a skill from the ability to discriminate requests. [Executive brief](../../PAPER_STATUS.md) · [Last review](../../reviews/early/ACL_REVIEW.md).

## Evidence to retain

* [Matched replay](../../notes/835_results.md) and [game execution](../../notes/859_results.md) control how often each aid appears. The joint presentation changes unaided tool calls and single-plan household outcomes. The [display decomposition](../../notes/915_results.md) asks which part of the prediction changes.
* [Locality](../../notes/899_results.md), [archive projection](../../notes/916_results.md), [household calibration](../../notes/917_results.md) and [prefix updates](../../notes/918_results.md) explain and attempt to repair the error.
* [Locked design](../../notes/919_confirmatory_pre.md) and [report](../../notes/919_confirmatory_results.md) cover the completed evaluation of 2,307 STE requests and 352 household games. All five hypotheses passed for those tests. Use the report for citation. The reserves are closed.
* [Interactive boundary](../../notes/889_results.md) matters to the decision. In three environments the 7B equal-domain win gap was 1.16 points. The 7B ALFWorld component was 2.85 points and BabyAI was close to zero. The larger [single-plan effect](../../notes/859_results.md) has a different action interface and denominator.

## Return if

Calibration improves native, closed-loop task completion compared with a caller given the same metadata, memory and retry budget. Check inference overhead, accuracy on previously mastered tasks, and the full procedure with Qwen and OLMo. Retain the original confirmatory claim even if this additional transfer test fails.
