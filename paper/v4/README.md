# Breaking Ties in Training Can Reverse Where a Better Solver Helps Most

[Working manuscript](allocation.pdf) · [Research plan](../../PAPER_V4_PLAN.md) · [Live evidence log](../../CAMPAIGN_V4.md) · [Audit demonstration](../../demo/upgrade/README.md) · [Earlier manuscript](../v3/upgrade.pdf)

**Working version, 27 December 2026.** The strongest current result is a causal contrast on development data. The two readers see the same training prompts and receive identical numbers of credits per solution. The assignment of those credits to positions within each service changes. A team choosing which service gets a better solver can prefer opposite allocations under these two histories. For the two OLMo readers, 1,594 out of 2,802 BIRD question–seed pairs agree on every old grade and on how often each solver was selected by format and by position. Allocating the upgrade to Markdown instead of XML gains 11.64 points for A and loses 9.94 points for B on this subset. The two full logs are distinguishable. On the full bank the 210 questions where both original proposals failed and the replacement passes are especially informative.

This version does not establish that deployments use these exact conventions, that trained selectors beat the best fallback, or that forecasts pick better solvers than simple validation. The paired arithmetic study, joint reader, four-proposal and public-index experiments include one-seed results. The first format seed and initial public pilot have reconstructed receipts. The old generated Python result came from an earlier chronological confirmation, with no reopening of the held-out generation files. Read the evidence log for new experiments that are still being checked. Keep development and transfer separate.

## New evidence on exact matches

[Section 3](allocation_test.tex) and [Appendix H](four.tex) use the [four-choice analysis](../../prereg/v4_four_choices.md), its [decoder](../../src/tiebench/four_choices.py), [six pilot panels](../../results/v4/four/) and [paired training-seed calculations](../../results/v4/symmetry/index.json). Matching is a descriptive test using both histories' prior behavior, before considering replacement outcomes. The bounds on retained choices are exact for the specified information. Actual readers can switch. The first figure reports a repeated eight-choice pattern on both proposal pairs. TabMWP supplies a failure case.

## Rebuild from aggregate results

The repository contains the aggregate data behind the exhibits, including the older program-writing comparisons. No checkpoint, GPU, private answer text, network or remote execution service is required for the numerical checks.

```sh
python3 paper/v4/audit.py
bash paper/v4/make.sh verify
bash paper/v4/make.sh check
```

- [audit.py](audit.py) uses the Python standard library. It reconciles published questions, per-seed differences, sign decisions, sharp ranges, costs and forecast losses from separate aggregate files. It does not re-execute generated programs.
- [exhibits.py](exhibits.py) rebuilds tables and figures. [evidence.json](evidence.json) tracks inputs and outputs by SHA-256. Byte comparisons of the figures use the build environment's Matplotlib, fonts and FreeType. The initial build uses Python 3.10, NumPy 1.24.3 and Matplotlib 3.7.1. A different rendering stack may change the binary PDF even when the numbers agree.
- [make.sh](make.sh) runs the figure check in `verify` mode. Mode `check` also builds the PDF and checks references, layout warnings and main-text length. The TeX build needs pdfLaTeX, BibTeX, the [ACL style files](https://github.com/acl-org/acl-style-files), `pdfinfo` and `pdftotext`. Set `ACL_DIR` to the directory containing `acl.sty` and `acl_natbib.bst` when using a different installation. Mode `pdf` reuses the existing exhibits. The default mode regenerates all exhibits and the PDF.
- Use `PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_v4*.py'` from the repository root to run the study tests. The audit demo checks a practical call loop, including how to resume from partially graded batches.

## Evidence guide

| Question | Primary material |
|---|---|
| Can a decision reverse? | [SQL and Python panels](../../results/v4/pair/pilot), [training code](../../src/v4/paired.py), [paired resampling](../../src/v4/report_pair.py) |
| What explains the sign? | [Information bounds](../../prereg/v4_agreements.md), [transition contributions](../../results/v4/agreements), [exhaustive tests](../../tests/test_v4_agreements.py) |
| Can this happen with one reader? | [Common renderer](../../prereg/v4_dual.md), [development results](../../results/v4/dual/main), [common replacement test](../../prereg/v4_crosswork.md) |
| How much must be evaluated? | [Ungraded choices](../../results/v4/small_audit), [incremental test](../../prereg/v4_incremental.md), [replacement costs](../../results/v4/incremental), [graded bank alternative](../../prereg/v4_certification.md), [replays](../../results/v4/certify) |
| What about generated answers? | [Earlier evidence](../v3/README.md), [development decompositions](../../results/v4/writers), [forecast design](../../prereg/v4_forecasts.md), [replacement studies](../../results/v4/forecast) |
| Is the system competitive? | [Baselines](../../prereg/v4_competition.md), [reliability comparisons](../../results/v4/reliability), [public-data pilot](../../results/v4/gs/pilot) |
