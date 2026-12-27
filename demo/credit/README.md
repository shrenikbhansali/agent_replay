# Which mistakes did the two writers share?

Open [index.html](index.html) from a checkout in any modern browser. It works offline. GitHub's code view shows the file contents, so download the file to use the controls. The [manuscript](../../paper/credit/credit.pdf) defines the training comparison and the [verification guide](../../paper/credit/README.md) links the evidence.

## Try the BIRD example

On the first panel both writers solve the same question unaided in 581 of 867 conflict observations. A writer matches its column if it succeeds alone, succeeds when the correct proposal occupies the slot that received credit in training, and fails in the other order.

1. Select **Minimum**, then **Maximum**. Each writer keeps 251 matches, yet the number matching on the same observation moves from 0 to 228. **Observed** gives 169.
2. Open **Inspect the complete pairing**. Row 110 and column 110 retain their totals. Their intersection is the count of interest. Each square in the display represents a count, without a persistent question identity.
3. Keep all pairs of grades instead. Every compatible pairing now contains more forward than reverse cases. The signed difference has its own bounds. An endpoint for the count need not optimize the difference.

Each observation is a question crossed with a pair of fits. Repeated observations, replacement panels and models share data. These are sharp identification bounds for a fixed collection of grades. They give neither confidence intervals nor achievable changes from retraining. Matching an error pattern establishes no literal copying on its own.

## Reproduce

From the repository root, with Python 3 and NumPy, run the following. The published build reads [the aggregate report](../../results/v4/joint_information.json). The independent checker validates every extremizing table and certificate before export.

```sh
python3 demo/credit/build.py --check
```

Omit `--check` to regenerate. To analyze your own data, install SciPy with `scipy.optimize.milp`. This exercise uses the [synthetic example](example.csv) with five conflicts and one agreement across two fits.

```sh
python3 demo/credit/build.py --csv demo/credit/example.csv --output my-results.html
```

| CSV field | Meaning |
|---|---|
| `id`, `rep` | Stable question identifier and paired fit identifier |
| `x_pass`, `y_pass` | Verifier outcome for proposal X and proposal Y |
| `first_solo`, `last_solo` | Each writer's unaided outcome |
| `first_xy`, `first_yx` | First writer's outcomes with X then Y, then Y then X |
| `last_xy`, `last_yx` | Last writer's outcomes under those same two orders |

Use all ten column names. Each outcome must be `0` or `1`. Supply the same proposals and question IDs once per fit, with the same grading rule. Input checks enforce identical IDs and proposal grades across fits. The analyst must check the underlying texts. Agreements are excluded from the calculation. The code reorients the columns using the passing proposal, then solves separate 64-cell problems within each fit and passing source. It includes only aggregate counts in the page. Review those counts for sensitivity before sharing, especially for small groups.

For new inputs the solver checks the feasible witnesses and optimality gap. The independent certificates bundled with the publication apply to the ten published analyses. The [implementation](../../src/tiebench/joint.py) includes the certificate routine for further use.
