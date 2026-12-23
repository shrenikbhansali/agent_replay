# 1209 · Enrollment and reference execution

[Plan](1209_pre.md) · [Amendment](1209_amendment.md) · [Enrollment](../results/program/1209/enrollment.json) · [Second check](../results/program/1209/verified.json) · [Reference diagnostics](../results/program/1209/references.json) · [Denied functions](../results/program/1209/denials.json)

Jobs 7935682 and 7935692 independently reconstructed the complete public development populations, catalog inputs and reference outcomes. SQLite version 3.52.0. Both runs agree on the public and private file digests. The amended training set contains none of the 31 evaluation database names. One Spider request repeats normalized question wording from a different training database. We keep that request and avoid claiming text-disjointness.

| Corpus | Questions | Databases | Reference ran | Empty reference | Ordered reference | Matching question text |
|---|---:|---:|---:|---:|---:|---:|
| Spider | 1,034 | 20 | 1,034 | 49 | 237 | 1 |
| BIRD | 1,534 | 11 | 1,516 | 0 | 373 | 0 |

The twelve reference rejections on BIRD involve clock-dependent operations. Eleven call `CURRENT_TIMESTAMP` and one calls `CURRENT_DATE`. The same evaluator declines those operations on generated SQL. Of the other six resource-limited cases, four reach the instruction cap and two exceed the result budget. Jobs 7936064 and 7936288 inspected the original evaluator's status and authorization decisions, without permitting any rejected operation or changing any outputs. The source package is intact. These diagnostics were made after enrollment and after the first generation jobs were submitted.

A model returning every released query verbatim could therefore score at most 1,516/1,534 or 98.83% on the full BIRD primary measure. All 18 remain in the denominator and receive zero in every policy. Scorable-only comparisons are secondary. Neither execution guard is intended as an exact reproduction of the benchmark server. The full data sources and metrics are specified in the plan.
