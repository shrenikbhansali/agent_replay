# Does a preference model reflect an order it never saw?

Reproduce the headline comparison in the [order paper](../../paper/implicit/implicit.pdf) with Python 3.10 or later. Two files suffice, [audit.py](audit.py) and the [anonymous example](h4.json). There are no dependencies, network requests or model calls.

```bash
python3 demo/order/audit.py
```

On 7,185 uniquely aligned training ties with distinct answers and matching scores, the earlier answer always receives credit. The example then compares three pairs of policies that differ in how those training labels were assigned. Higher means better agreement with the strict test grades.

| Position of better test answer | Comparisons × fits | Original | Reversed | Difference, pp |
| --- | ---: | ---: | ---: | ---: |
| Earlier | 881 × 3 | 77.60% | 73.48% | +4.12 |
| Later | 806 × 3 | 77.30% | 82.05% | −4.76 |
| Pooled | 1,687 × 3 | 77.46% | 77.57% | −0.12 |

The last column uses the unrounded rates. These are choices under the DPO implicit reward. Each model sees each answer alone. These are the matched Zephyr adaptations in the paper. The released model is a separate historical comparison.

## Try a new collection

Retain the original list order and a stable source key for each candidate before converting to binary preferences. Use only comparisons whose two sources differ. If a response maps to multiple possible list positions, omit it and keep a count of exclusions. For each pair, `first` is the earlier of the two responses in the original list, even when a grader or model saw them in the other order. The key can be anonymous. Higher numeric grades must be better.

A training CSV can be audited on its own. Include one row per comparison. The following toy rows give two ties credited to the earlier answer and one strict comparison credited to the lower grade.

```csv
first,second,grade_first,grade_second,chosen
A,B,8,8,first
A,C,7,7,first
C,B,5,7,first
```

```bash
python3 demo/order/audit.py --train train.csv --json
```

The balance for each source is its wins minus losses divided by its appearances on ties. A nonzero value can also reflect the opponent mix. A grade tie need not mean that the candidates deserve identical treatment. Preserve the actual policy and any additional signal that motivated it.

The optional evaluation file compares matched models on pairs with **unequal** grades. Use the same held-out comparisons in each paired fit. Record each policy's score for the earlier answer minus its score for the later one. Each score should use the same scale. A DPO example is β times the difference in total response log probability between a policy and its reference. Keep the reference and strict training comparisons fixed. Change only the labels on the training ties, matching batches, initialization and order. Use a distinct `fit` for each paired run. The tool also works with a single paired run.

```csv
fit,first,second,grade_first,grade_second,original,reversed
1,A,B,8,6,1,-1
1,A,B,5,7,-2,2
```

```bash
python3 demo/order/audit.py --test test.csv
```

In the toy example, the two policies differ on both pairs. One offset per source pair could fix either disagreement, never both. No raw prompts or responses are needed. The two CSV options can be combined.

## What a correction can and cannot do

Let the two margins be `x` and `y` in the same canonical source order. Allow an arbitrary constant `c` per unordered source pair and fit. The corrected margins `x − c` and `y + c` can agree precisely when `c` lies between `x` and `−y`, inclusive. For this bound only, a zero can agree with either sign. The accuracy table instead gives zeros half credit.

* To maximize agreements, sweep these closed intervals in endpoint order, counting starts before ends at the same position. The greatest overlap is the most agreements any such offset can achieve. Subtract from the comparison count to obtain the minimum disagreements.
* A second calculation restricts the sweep to points covered by every interval containing zero. It keeps every original agreement. On the H4 example the original 546 disagreements can fall no lower than 274 with unrestricted corrections and 286 under this additional restriction.

These are in-sample lower bounds on the remaining **number** of disagreements under symmetric fixed corrections. They do not identify particular errors, bound adjustments depending on the question, or imply that one policy is correct. Fits share prompts. Use the paper's paired, clustered analysis for uncertainty. The tool reports exact descriptive arithmetic and pools rows with their observed counts.

## Verification

```bash
(cd demo/order && python3 -m unittest test_audit)
```

The [example](h4.json) stores training totals by generator, evaluation sign counts and multiplicities of anonymous interval sweeps. Each sweep records the rank of zero and counts of starts and ends at successive endpoints for all intervals and for those covering zero. It has no prompt IDs, response text, test generator identities, actual margins or individual pair records. The tests include exhaustive comparisons to direct decisions on tiny problems, a display reversal and output checks against the paper.

With the experiment's private evaluation caches installed, `PYTHONPATH=src python3 demo/order/example.py` reconstructs this file and checks its bytes. The [source audit](../../results/v4/hidden/training_sources.json) and the [independent interval calculation](../../results/v4/neutral/offset_archive_3.json) are public. The latter additionally partitions intervals into disjoint chains to certify the optimum.
