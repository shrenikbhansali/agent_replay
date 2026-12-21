# How much of a change in exact calls is a change of format?

20 December 2026, 23:18 UTC · [Reassigned examples](761_complete.md) · [Display order](748_replication.md) · [Target locations](775_results.md) · [SGD first order](765_first.md)

This is a follow-up after inspecting the first SGD order. The assisted-only policies often return an invalid argument object when the prompt omits demonstrations. Earlier single-update STE policies have much higher valid syntax rates. Determine what went wrong on the full population before interpreting the exact-call differences. Retain the scoring rules for each dataset. No new model prompts, labels or task selection are needed.

Classify each output into one of four mutually exclusive events.

* J. The method and arguments are both correct.
* I. The strict parser rejects the result, including extra text, malformed arguments and truncation.
* M. The call parses but names the wrong method.
* A. The call parses and names the right method but gives incorrect arguments.

For each signed difference of two or more means, estimate the original exact contrast and the decrease in each of I, M and A. Check that the latter three add to the former on every evaluation and every paired bootstrap draw. These quantities can be negative. They are an error accounting identity, without a causal ordering between method and argument errors.

Report the weight of request comparisons where **all four outputs are valid**, the contribution of these comparisons to the unconditional exact contrast and the remaining contribution. This is a sensitivity analysis. Conditioning on post-treatment success or validity introduces selection. Keep the original denominator and avoid interpreting a selected subgroup as a separate population.

* Fresh STE panel. At each assignment, seed and request compare the two matching outputs with the two conflicting ones. Use the same 18 paired clusters and nested means as study 748. Keep the paired panel primary.
* Common STE checkpoint. Compute retrieval benefit under R minus J for earlier requests and R minus K for incoming. Also decompose A minus M from the loss study. Reproduce the original stratified API resampling and compare with published internal means and limits.
* SGD. Decompose the effect of practice on retrieval benefit under mixed B on incoming requests with new nonempty arguments, and L minus P after practice on earlier and incoming services. Analyze order one before pooling. Reproduce the dialogue bootstrap. If a difference is carried by invalid strings, isolate the failure in a separate parser audit using predictions only.

Keep tests exploratory. Do not alter any existing labels or selection thresholds.
