# Checkpoint 0 · Supplied diagnostic

## Question and prior

The role-aware comparator already reaches 183/192 joint at depth 144 and the task has an exact executable baseline. The scope manuscript studies within-context switching in §3–6 and App. H/L. This check only validates a development prediction in program.md. A repeated prior is absent in the NumPy experiment. The external literature on contextual reliance (Goyal et al., ICLR 2025) and knowledge conflict makes the broader directional claim inadequate without an additional test.

## Prediction before candidate construction

* Parent autoresearch/runs/dev/both/001, control 002. Keep plans/dev.json, protected.json and the 3 training seeds fixed. No new estimator tuning. Analyst has already seen the bundled evidence and 001–003.
* Predict that halving invariant-pair loss and derivatives with unit flip weight yields at least +1 percentage point on query_paired edited joint @144 vs 001 without losing more than 1 point on any stable, invariant_both, flip_both, audit, veto or replay measure. Reject if any condition fails. Compare both 001 and 002. The ratio equals 002, global scale is half. No attribution to selectivity from this contrast alone. Fixed interpreter is the scientific ceiling. Check query_mixed is unchanged.
* Inspect the distribution of edited error counts and the overlap of errors on the shared natural arm @0 versus @144. Predict more one-error workflows after training even if marginal accuracy rises. Reject if that count fails to increase.
* One bounded implementation check, 90 worker seconds, serial. No GPU or paid service. Stop the proxy search after this check. Keep the baseline candidate intact via --candidate.
2026-12-15T02:16:55Z
