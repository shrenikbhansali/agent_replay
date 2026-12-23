# What should change after a success?

[Direction guide](../README.md) · [Experiments](../experiments/README.md) · [Results](../results/README.md)

## Where does an agent keep what it learned?

[First successor paper](../../earlier/drafts/handoff.pdf) · [Early trial draft](../../../paper/revisions.tex) · [Memory section](../../../paper/replay/memory.tex) · [New paper's checkpoint comparison](../../../paper/verified/dynamics.tex) · [Benchmark proposal](../../BENCHMARK_PLAN.md)

These earlier drafts address related questions. The combined standard-benchmark proposal has no standalone manuscript yet.

**Proposed opening.** A controller helps an agent finish a task. It can save the trace, teach the model from the trace, or revise the rule for offering help. On tomorrow's requests, how much of the benefit travels with the model? Swap each component independently at deployment. Measure next-task success, retention of older tasks, and the price of restoring a benefit that disappears. A result that changes which component should be updated would support a stronger paper than a table of improvements with all components enabled.
