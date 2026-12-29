# Does the student's display change the effect of a judge's letters?

Use Python 3.11+ with NumPy and assertions enabled. Extract the files together in a new directory. No network or model is needed. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Run the following commands in the extracted directory.

* `python order_letter_metrics.py` tests known treatment effects, cancellation, sign conventions and the cost requirement.
* `python order_check.py --fast` checks the file signatures and returns point estimates. Ignore intervals in this mode.
* `python order_check.py --write results.json` produces all paired estimates and 10,000 bootstrap draws summarized by intervals. Numeric grades are sufficient to reproduce these calculations. The archive does not repeat generation or the parse from decoded text.

The three pairs of binary arrays in `outcomes.npz` contain all 247, 181 and 496 conflicts (gsm, svamp, tab) and full tests of 1,319, 1,000 and 5,710 problems (suffix _full). We permute rows within each set to remove problem identifiers, consistently across all arms. There is no public linkage between a conflict row and its full-set row. The resampling treats the two sets separately. Judges, students, letterings and display rules have the orders given by JUDGES, WRITERS, ARMS and VIEWS in the analysis code.

* Conflict axes are question, fit, judge, student, lettering, display rule, outcome (correct, particular predicted mistake), position of the correct calculation (first, second).
* Full axes are question, fit, judge, student, lettering, display rule and display order. Full grades are accuracy indicators averaged over both orders.
* Shared, Crossed and Independent correspond to Same, Reverse and Fresh. The judge always makes one choice. The display rule determines how the student sees the two expressions. Only the order of those expressions changes across the three rules for a fixed lettering and teaching problem.
* For each display rule the effect is half the AB minus BA difference of order gaps. Positive effects support substitution toward the position that held A. We reverse the gap for the specified wrong number.
* The decision uses the 12 simultaneous directional comparisons in the pooled analysis. For reductions, average the fits within a cell before taking absolute values. Treat the two judge groups, student breakdowns and fit-level values as descriptive diagnostics. The first two judges and their three display rules with AB already informed the design, along with the first Same fits for all six judges under both letterings. The numerical forecasts were specified before the original Same fits on the four additional judges. The prediction about reversal is a later extension.

## Audit your own training log before fitting a student

For each teaching example with **two different acceptable solutions**, log two ordered pairs of opaque identifiers and the identity of the chosen demonstration. Use the judge's display when choosing the target and the student's display when training on that target. For a paired design, trace each target back to the decision that supplied it. Use one row per teaching example, including repeats. The identifiers need only agree within a row. This audit assumes equal row weights. Check validity, duplicates and sample weights upstream.

```sh
python pairing.py <<'JSONL'
{"judge":["x","y"],"student":["x","y"],"chosen":"x"}
{"judge":["x","y"],"student":["y","x"],"chosen":"y"}
JSONL
```

Here the judge selects first 50% of the time, and the display flips 50% of the time. The student's target is first **100%** of the time. The keys `judge_imbalance` and `student_imbalance` are the fractions first minus last in the two displays. The 2 by 2 counts use judge position for rows and student position for columns, first then last. If B is +1 for selecting first and −1 for last, and R is +1 for preserving the display and −1 for flipping, the student's imbalance is the sample mean of RB. The independent benchmark multiplies the means of R and B. Their covariance is the observed difference from that benchmark. It can be nonzero by chance.

Check subsets separately when the rule or population changes. A small aggregate imbalance can conceal large local effects. These are measurements of the assignments. To test their effect on a model, keep every target, redraw the student order independently of the choice, retrain and check accuracy on both displays and the full workload.

`python pairing.py --test` checks illustrative and invalid logs. With NumPy, `python pairing.py --check-release /path/to/chooser.zip` compares the calculation to both letterings for all six judges and to all 18 single-display AB assignments. The audit itself uses only the Python standard library.
