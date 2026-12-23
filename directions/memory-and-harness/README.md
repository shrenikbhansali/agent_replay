# What should change after a success?

[All directions](../README.md) · [Drafts](drafts/README.md) · [Experiments and code](experiments/README.md) · [Results](results/README.md) · [Proposed benchmark comparison](../BENCHMARK_PLAN.md)

**Recommendation.** Take this question to the standard benchmarks first. A successful trajectory can be rehearsed in the model, retrieved as memory, or used to change how the controller chooses a prompt, checks a call and retries. The core question is which gains still help after the agent's support changes.

## Evidence to retain

* [Early research program](../../EXPERIMENTAL_PROGRAM.md), [household macro actions](../../notes/674_results.md), [dialogue](../../notes/693_results.md) and [retrieval leakage audit](../../notes/691_results.md). A stored trajectory must be retrieved using only information available by the current turn.
* [Memory and weight updates](../../notes/927_results.md) disentangle discovery from retention. With frozen 7B weights, growing the verified bank from 64 to 686 entries improved retrieval hit rate from 86.7% to 93.2%. Unaided accuracy with no retrieved context was 76.95% in both systems. The identical unaided result is expected with fixed weights. The informative comparison is how later updates use the bank.
* [Closed-loop play](../../notes/889_results.md) and [ALFWorld recovery](../../notes/924_results.md) measure the role of feedback and second chances. [Learning from recovery](../../notes/1061_pilot.md) finds that better first calls need not imply better outcomes after a validity-triggered retry. The direct gain, retry rate, undetected errors and total work all matter.
* [Two initializations × two success logs](../../notes/1118_pilot.md) show how to separate the effect of a changed archive from the model that produced it. The map test yielded a 10.64-point gain in joint success from exchanging the later log, averaged over initializations. This test updates the weights from each log. It does not measure retrieval at inference.

## Return if

A fixed experience budget lets a learner benefit after its memory or procedure changes, or two components that look good alone reliably hurt each other together. Require a **learned** controller to demonstrate an advantage over strong fixed rules before making a harness-learning claim. The earlier retry and translation rules are fixed policies.
