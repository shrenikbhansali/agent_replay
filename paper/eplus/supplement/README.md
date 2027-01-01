# Reproducing the two assignments

From the extracted archive root, use Python 3.10 or later, NumPy and Matplotlib. The reference reconstruction used NumPy 1.24. First check the package, then run the two checks and regenerate the displays.

```sh
sha256sum -c SHA256SUMS
python3 supplement/arithmetic.py
python3 supplement/transitions.py
OPENBLAS_NUM_THREADS=1 python3 supplement/exhibits.py
sha256sum -c TABLES
```

The first command checks the distribution. TABLES checks the numerical rows and the machine-readable statistics. PDF metadata, random-number libraries and rendering can vary across environments. Numeric comparisons should precede any diagnosis of a changed figure. The table shells and paper source are included for interpreting the rows. With a local copy of the official ACL style files and TeX Live, use `ACL_DIR=/path/to/acl-style-files DATA=no bash make.sh review` to build the manuscript. No model or network access is needed for the numerical checks.

## Files and matching

* The heading arrays use the same question axis throughout each task. Winner is proposal identity. WholeF and WholeL give per-seed grades and exact-copy identities by display. The first two views are free, followed by the two Answer and two Solution views. The full joint grade event uses the last four views under both histories. The strict event additionally checks free views and exact proposal identities. The token arrays encode separate paired fits. Their events are not additional heading observations. Read the separate definitions in exhibits.py before counting.
* Advice arrays are fit by question after averaging matched presentations within question. The sample and conflict populations are separate. Training keys train_270101 through train_270105 are ordered rows of six integers. The columns are row in the single-success pool, first solver, reversed lettering, retained suggestion, fresh suggestion and correct solver. The first solver is zero for the first proposer in the stored pair. Letter A is zero. XOR of the first solver, lettering and correct solver gives the helpful letter. The ordinal ID connects the same training row across arms. The target is the result sequence of that row's unique passing solver. The raw question is omitted. arithmetic.py supplies the prompts, assignment, exact rational parser and score for user-provided examples. Its check verifies matched schedules across learners and rejection of malformed or unterminated traces.
* displays files contain binary grades by fit, question, order/letter view, suggestion (absent, helpful, misleading) and grade (correct, specified wrong value, wrong trace, last number correct, valid). transitions.py checks their averages against the primary arrays. It prints Keep-to-Redraw corrections, regressions, total changes and disagreement across all ten pairs of Keep fits, each averaged over tasks. The ten pairs share fits.
* chain/ contains the two transitions and its own key. See CHANNELS.md. The main result takes absolute values per fit. exhibits.py also reports the other order of averaging. summaries.json and secondary.json contain reported statistics for supplementary checks. These support table reconstruction, not new per-example estimation for the checks.
* methods/ contains previous implementation extracts for program schedules, list operations and verified transitions. Each README describes its original experiment. Use the main paper for the scope of each result. Implementation code is distinct from generated candidate programs. Do not execute arbitrary generated code.
* This is a results and analysis package. It does not distribute training prompts, benchmark content, generated programs, private database snapshots or checkpoints. It does not provide complete end-to-end regeneration. See the paper's Supplementary methods for splits, algorithms, eligibility and decoding. The raw grades cannot establish semantic equivalence of programs. For the primary advice estimates resample questions within tasks and paired seeds across tasks. The same test questions recur across seeds and methods.
