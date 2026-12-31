# Audit a sparse best-of-K table

A printed table can sometimes determine a winner at an omitted budget. This tool computes accuracy intervals, the cost of choosing a model, and a certificate that another reader can check offline.

## Try the synthetic example

Use Python 3.10 or newer. Only [table_audit.py](table_audit.py) and [shape.py](shape.py) are needed. Keep them together. From their directory run

```sh
python3 table_audit.py verify examples/table.json examples/certificate.json
python3 table_audit.py audit examples/table.json audit.json --markdown audit.md
```

The [example input](examples/table.json) reports only K = 2, 4, 6, 8. The [report](examples/report.md) certifies Aster at K = 3 and Birch at K = 7. At K = 5 Aster has the smaller worst-case loss, bounded by 0.2447 percentage points. The requested tolerance is 0.10, so the tool abstains and suggests measuring K = 5.

For your own table, copy the input JSON and change its values. Give reviewers both the original input and the generated certificate. Omit `--markdown` for standard output. The audit command writes its output paths, and verification reads the two JSON files without running the optimizer.

## Check the evaluation protocol first

All prompts have the same number `t` of slots. The reported accuracy must be the mean grade of the highest-scoring slot in a uniformly drawn K-subset **without replacement**. Grades lie in [0,1]. Per-slot scores and grades stay fixed across subsets, and prompt weights stay fixed across K. Use a fixed total order or uniform random priority to resolve ties. Repeated texts retain their separate slots.

These assumptions exclude majority votes, subset-dependent rescoring, arbitrary fixed prefixes and sampling with replacement. The tool makes no claim about new prompts, newly generated pools or budgets above `t`.

## Describe the table

| Field | Meaning |
|---|---|
| `t` | Integer pool width of at least two. |
| `scope` | `"exact"` for exact finite-pool means before rounding. Use `"bounds"` for estimates with supplied uncertainty intervals. |
| `models` | One or more named rows, each mapping reported K values from 2 through `t` to cells. Rows may have different budgets. |
| `f1` | Optional **exact** common mean grade across slots, e.g. `"1/2"`. A greedy rollout generally does not give this quantity. If omitted, each model's mean is unconstrained by the others. |
| `targets` | Optional distinct budgets, e.g. `[3,5,7]`. The default checks every K from 2 through `t`. |
| `max_loss_pp` | Optional allowed loss in percentage points, default zero. |
| `suggest` | Optional number of missing budgets to prioritize, default zero. |
| `shape_cap` | Optional bound on total upward variation in the mean rank profile, in probability units. Omit for unrestricted profiles. Zero assumes a nonincreasing profile. |

Use quoted decimals or fractions to keep arithmetic exact. Under `"exact"`, `"70.0%"` means nearest rounding with the closed range 69.95% through 70.05%. Trailing zeros matter. Under either scope `["69.8%", "70.2%"]` gives inclusive endpoints, and `["7/10", "7/10"]` gives an exact value.

For Monte Carlo replays, use `"bounds"` with intervals covering all exact subset expectations simultaneously, including display error. Marginal confidence intervals alone give no specified simultaneous coverage. The verifier checks arithmetic conditional on the supplied intervals. It cannot establish their statistical calibration or the source protocol.

## Read the certificate

Let $x_i$ be the mean grade at rank $i$, best first. The tool bounds

$$
F_K=\sum_{i=1}^t\frac{\binom{t-i}{K-1}}{\binom{t}{K}}x_i,\qquad 0\le x_i\le1.
$$

A requested shape cap bounds $\sum_i\max(0,x_{i+1}-x_i)$. Use it only as an explicit sensitivity assumption. The [certificate](examples/certificate.json) contains a feasible profile and matching dual bound for each endpoint, or a contradiction for incompatible reports. Incompatibility withholds every decision. A successful verification can certify incompatibility.

At a given K, model $j$ has lower and upper bounds $L_j,U_j$. The candidate minimizes $\max(0,\max_{i\ne j}U_i-L_j)$ with exact ties broken alphabetically by case-sensitive Unicode order. This bound can be conservative because it ignores cross-model restrictions. A positive bound above tolerance triggers abstention. Suggestions rank unresolved missing budgets by this bound, or by interval width for one model. They do not predict the value of collecting new measurements.

From the repository root run `python3 -B -m unittest rank2.test_table_audit -v` for synthetic tests.
