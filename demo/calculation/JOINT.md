# Test the relation between two displays and the judge's lettering

## Audit your own order log

Use one record per judged problem with two acceptable proposals and different teaching replies. Use the same stable solver identifiers for both displays and across examples. Judge and student arrays give the displayed order. Letters are in the judge's display order. Chosen is the solver identifier of the selected demonstration. Exclude question text and generated answers.

```json
{"judge":["x","y"],"letters":"BA","student":["y","x"],"chosen":"y"}
```

Run `python triple_audit.py example.jsonl` or pipe records on standard input. No external packages are required. Run `python triple_audit.py --test` for three balanced examples.

The coordinates J and S are positive if the lexicographically first identifier appears first for the judge and the student respectively. L is positive if A appears first. H is positive when the selected solver has label A. Negative signs code the other outcomes. The script tabulates counts in lexicographic order with positive first and the last coordinate changing fastest.

- `balanced` tests whether **all three** pair tables have four exactly equal counts. Small deviations are expected in a finite random sample. This is an equality check.
- `triple` is the mean of JLS. Sorting by label gives +1, sorting in reverse gives −1, and a fresh shuffle gives zero in expectation.
- `letter` is the mean of H. `demonstrated` is the mean of JLSH, the selected solution's signed position in the student's prompt.
- `residual` is the difference between that mean and the product of the first two means. Nonzero covariance can reflect assignment choices, different mixtures of problems or sampling error.

This audit concerns the teaching log. It cannot tell you what a student learned. Repeat within important subgroups. If you sort by hidden labels after shuffling, logging only the two proposal orders may miss that dependence.

## Reproduce the paper

Unpack the archive and run `python joint_check.py --write report.json` with Python 3.10+ and NumPy. The program verifies file hashes, reconstructs order counts without example IDs, and recalculates aggregate and individual effects with paired intervals. It runs the same generic audit on the count data. The reference file includes frozen forecasts and measured effects from the earlier shared-display comparison. Full-workload order columns give the two solver orders. Conflict columns instead place the correct calculation first or second. For specified mistakes, a positive signed gap means more mistakes when the wrong calculation comes first.

The archive contains grades and integer tables. Verifying raw responses, the construction of inputs and the original training runs requires additional data. The number of judged cases in the balanced design is 1,136. Three remaining ties are fixed throughout. A comparison across the six judges describes this finite set.
