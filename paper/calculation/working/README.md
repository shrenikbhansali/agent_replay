# Working draft of 29 December 2026

[Read the PDF](working.pdf). Eight pages of main text through limitations and ethics. Two pages of references and eleven pages of methods, results and checks. This is a dated research snapshot. Do not use it as the frozen blind submission.

## What the evidence supports

* Sections 3 and 4 are the core. Three paired training fits per model, independent grading and explicit controls support the difference between requests for every result and the final answer. The effect shrinks with matched training practice. The paired-instruction and one-operation summaries include both target histories from all three fits. Other arms have separate records.
* Section 5 limits the mechanism. The first matched-update fit of OLMo gives no consistent advantage to the earlier token. The public collection comparison misses its criterion in both families. The deliberate control is still a first fit.
* Section 6 separates answers, calculations and student behavior. OLMo has three fits for the joint analysis. The student comparison has one pair per family. Repetition and reassigning identical responses to opposite displays are open tests. Correct final answers in training can coexist with erroneous earlier calculations. The experiment cannot establish transmission through error-free reasoning.

## Build and verify

The 24 tables and three figures are generated or drawn in [render.py](render.py). The [manifest](evidence.json) records SHA-256 checksums for 36 input reports under [results/v4](../../../results/v4) and all generated exhibits. Append `.json` to each input name. Rebuild from this snapshot's commit if a report changes in a future experiment.

```bash
cd paper/calculation/working
bash make.sh verify
```

This checks every generated exhibit and its sources against the saved bytes, then runs LaTeX and checks the main page count, references and warnings. The original environment used Python 3.10.13, NumPy 1.24.3 and Matplotlib 3.7.1 with the bundled DejaVu Sans fonts. PDF bytes can differ with other font and library versions. `bash make.sh pdf` uses the checked-in exhibits directly. Set `ACL_DIR` to the directory containing `acl.sty` and `acl_natbib.bst` when using a separate copy of the ACL style. A TeX distribution with pdflatex and bibtex, and Poppler's pdftotext and pdfinfo, must be on the path.

The build checks the summarized evidence. Independent grading of model outputs and resampling are separate procedures in [src/v4](../../../src/v4) and [demo/calculation](../../../demo/calculation). The [campaign ledger](../../../CAMPAIGN_V4.md) and [protocols](../../../prereg) document which interventions followed earlier observations.

PDF SHA-256 is `af6f9d4b1429e52f543a9daf80c4ab3b52ab74d9beb26266833f8927cc410843`.
