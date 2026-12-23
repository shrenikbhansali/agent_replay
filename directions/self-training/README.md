# Self-training and distillation

[All directions](../README.md) · [Drafts](drafts/README.md) · [Experiments and code](experiments/README.md) · [Results](results/README.md) · [Proposed benchmark comparison](../BENCHMARK_PLAN.md)

**Question.** Can the same successful action teach more when a model practices it with less assistance? Start with [the first review synthesis](../../CHECKIN1_SYNTHESIS.md), [the initial decision](../../CHECKIN1_DIRECTION.md) and [completed comparison](../../CHECKIN1_RESULTS.md).

## Evidence to retain

* [Study 910](../../notes/910_results.md) separates the effect of assigning credit on a fixed set of successes from the total value of a policy collecting its own experience. [STE](../../notes/921_922_ste_results.md) and [APIGen](../../notes/921_apigen_results.md) distinguish tool selection from generation of the payload.
* [Study 927](../../notes/927_results.md) gives the closest link to the original goal. At 7B with two seeds and 768 verifier calls, distilling successful assisted actions into less assisted prompts reaches 86.13% unaided against 79.69% for ordinary replay with refreshed memory. The two policies collected different histories. Equal verifier calls need not mean equal total compute.
* [Regimes and search](../../notes/928_932_results.md), [adaptation capacity](../../notes/929_results.md) and [later single attempts](../../notes/1049_pilot.md) supply alternatives. The [field hint check](../../notes/937_results.md) was inconclusive and the [BFCL transfer test](../../notes/940_results.md) found little separation between two earlier replay rules.

## Return if

An advantage survives at fixed experience, under ordinary benchmark evaluation, and after a further wave of collecting the agent's own successes. Compare training against spending the same serving budget on retry and retrieval.
