# How Successful Demonstrations Teach Agents to Defer

[Read the manuscript](assistance.pdf) · [Research decisions and earlier work](../../directions/assisted-practice/WAVE4.md) · [Frozen source index](evidence.json) · [Rendered exhibit hashes](figures/data_hashes.json)

This is a working manuscript for the new research direction. It preserves the [original paper](../replay/replay.pdf) as a separate study. The source index specifies the evidence in this version, even as new experiments finish. The public-split evaluations have separate prospective criteria. They are not results in this first version.

## What the comparisons mean

The main comparison exchanges the association between two presentations of one decision and two actions. Both presentations and both actions occur in one optimizer step of one model. There is also a separate, earlier transfer test that preserves answers over two complementary fits. Only the first rules out a difference in which answers an individual student sees.

| Evidence | Intervention | Outcome and scope |
|---|---|---|
| [ALFWorld and WebShop](../../notes/1207_first.md) | Exchange successful choices at the same history | Paired responses to conflicting advice and whole episodes on training-source development tasks |
| [Spider and BIRD](../../notes/1208_first.md) | Exchange programs within each optimizer update | Paired copying, correctness and losses on the two training-source panels |
| [Paired accuracy under conflicting advice](../../notes/1213_pre.md) | Show a passing or failing draft on the same question | Conditional effects of exchange for each student and database population |
| [Transfer across five advisers](../../notes/1205_transfer.md) | Complementary pairs of students | Forecasts, accuracy and copying under Granite, OLMo, Phi, Mistral and Gemma |
| [Experience from one log](../../notes/1198_qrepeat.md) | Change collector deployment and student display separately | Three Qwen fits per condition, with a [failed sampling prediction](../../notes/1204_initial.md) and [error bounds](../../notes/1211_pre.md) |
| [ScienceWorld](../../notes/1195_first.md) and [AppWorld](../../notes/1181_results.md) | Show or omit memory at training and deployment | Further interfaces, including a weak-competence result |
| [Interactive plan](../../notes/1202_design.md) and [SQL plan](../../notes/1209_pre.md) | Public splits and additional controls | Fixed inclusion and analysis rules. Read the [SQL amendment](../../notes/1209_amendment.md) and [reference check](../../notes/1209_population.md). |

## Reproduce with public numerical data

Run these commands from the repository root. The first verification requires Python 3.10+ and NumPy. The figures require Matplotlib. We used Python 3.12, NumPy 1.26.4 and Matplotlib 3.10.8. The public tables and paired effect checks need no model files, benchmark transcripts or Slurm access.

```bash
export OPENBLAS_NUM_THREADS=1
python3 paper/assistance/evidence.py
python3 paper/assistance/exhibits.py --verify
```

The first command checks all source digests and independently calculates central effects and confidence intervals from task-level outcomes. The second checks the already generated exhibits without redrawing them. The main tests resample task groups and paired student seeds independently. These checks cannot reconstruct a simulator or prove that model generations were correct. The original CPU validators verified actions and scores using private benchmark state. Their job IDs and source hashes are included in the study summaries. We release no private application state, raw benchmark logs or model weights.

## Rebuild the manuscript

Use TeX Live with pdfLaTeX and BibTeX, Poppler's `pdftotext` and `pdfinfo`, and [the ACL style files](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409). Place the files `acl.sty` and `acl_natbib.bst` in the TeX search path or at `external/cl-code/acl-org--acl-style-files/`. The following two commands produce the figures, tables and final PDF, then check the generated files.

```bash
bash paper/assistance/make.sh
python3 paper/assistance/exhibits.py --verify
```

Use `bash paper/assistance/make.sh fast` to typeset from the frozen exhibits. PDF byte hashes may vary across graphics and TeX library versions. The script checks the source hashes on every build and records hashes for generated files. All intermediate TeX files go to the ignored local build directory.

The LaTeX manuscript is split into [question](opening.tex), [identification](design.tex), [interactive evidence](interactive.tex), [programs and advisers](programs.tex), [experience transfer](consequences.tex), [discussion](discussion.tex), [limitations](limitations.tex) and [appendices](appendix.tex). The [public evidence script](evidence.py) is independent of the GPU training code.
