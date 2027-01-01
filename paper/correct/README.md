# What Do Models Learn When Every Demonstration Is Correct?

[Reading PDF](correct.pdf) · [Anonymous PDF with line numbers](review.pdf) · [LaTeX](correct.tex) · [Frozen submission candidate](../safe-submission/README.md)

This is a new Paper 1 manuscript. The main argument concludes on page 8, with limitations beginning on that page. References begin on page 9 and appendices on page 11. The 22 pages contain three figures and 29 tables. The [blind and historical reviews](../../reviews/v4/correct/README.md) apply to the [archived anonymous manuscript](../../reviews/v4/correct/anonymous.pdf). This reading copy corrects one sentence in Section 2. Table 1 counts 1,998 SQL and 108 APPS switches. The 1,764 SQL and 90 APPS exact-copy switches are a subset. Neither aggregate nor any experiment changed. This draft has not replaced the frozen submission candidate.

## What changed

Two decisions about verified data can change future errors. With multiple passing answers, the pairing of an answer and a prefix can matter even when every displayed program gets exactly half of the credit. With a single passing answer, retaining a teacher's successful choices can make a random suggestion informative. We hold accepted calculations fixed to test whether the students learn that association.

The new paper treats the first differing token as an experiment that tests this account. It distinguishes changing a label, changing prefix exposure, changing the prompt and redirecting a generated token. The student evidence supports a trade-off. Redrawing advice helped on misleading advice and hurt on useful advice. There is no established improvement over simple alternatives on the full workload.

| Source of direction | Decision in the manuscript |
|---|---|
| [Four-manuscript comparison](../../reviews/v4/comparison/README.md) | Build from the expanded training paper. Restore the decoding exchange with the symmetric training control in Section 4. |
| [Original strategy](../../PAPER_V4_OUTSTANDING.md) | Separate which passing answer receives credit from which prompts survive. Report errors with good, bad and absent advice, then evaluate a broader sample. |
| [Outstanding Paper criteria](../../reviews/v4/branches/outstanding/README.md) | Compare with whole-answer draws and stronger proposers. Keep the unfulfilled utility and independent replication criteria visible. |
| [Final synthesis](../../reviews/v4/conditional/README.md) and [advice readout](../../reviews/v4/conditional/ADVICE.md) | Open with matched counts, test the moving boundary, then follow a teacher choice to an error whose numerical result was absent from the input. |

The strategy notes and prior simulated reviews inform presentation only. Do not send them with the anonymous paper for a blind first read. The repository and its history identify the authors.

## Evidence map

The base evidence was on branch `acl-v4` at `50ba75a73afcdb81788a8e5e6bee2882b5671ad7`. Earlier exploratory runs, prospective interventions on familiar development questions, and the two post-hoc analyses below have different evidential status. No protected confirmation split was opened for this draft.

| Sections | Design and evidence |
|---|---|
| 2 | [Whole replies](../../prereg/v4_heading.md), [absolute rates](../branch/tables/hd_scores.tex), [joint outcomes](../branch/tables/hd_switch.tex) |
| 3 | [Tag experiment](../../prereg/v4_prefix_link.md), [three-seed results](../../results/v4/prefix_link/), [new prediction](../../prereg/v4_moving_boundary.md), [five-seed test](../../results/v4/moving_boundary/README.md) |
| 4, A–B | [Token assignment](../../prereg/v4_token_credit.md), [opposition](../../prereg/v4_opposition.md), [gradient snapshots](../../results/v4/signals/), [inference exchange](../../prereg/v4_decode_exchange.md), [earlier exhibits](../branch/tables/), [magnitude controls](../extensions/training/additional.tex) |
| 4, C | [Released math solutions](../extensions/training/lists.tex), [later decisions](../../results/v4/late-choices/README.md), [reversed contexts](../../results/v4/split-credit/README.md) |
| 5–6, D | [Teacher screen](../../prereg/v4_endorsement.md), [teacher results](../../results/v4/award/endorsement.json), [wording](../../prereg/v4_advice_language.md), [student plan](../../prereg/v4_suggestion.md), [Qwen](../../results/v4/award/suggest-qwen3-o332.json), [OLMo](../../results/v4/award/suggest-o37-o332.json), [Qwen ties](../../results/v4/award/suggest-qwen3-tie.json), [OLMo ties](../../results/v4/award/suggest-o37-tie.json) |
| 6, E | [Paired outcomes](paired.json) and [comparison across seeds](repeat.json), newly computed from previously saved generations |
| F | [Operand edits and matched transmission](../extensions/training/math-details.tex), [solver replacement](../../results/v4/award/replacement.json), [no proposals](../../results/v4/award/absence.json) |

**What is new in the retrospective analysis.** Job 8154550 ran [paired.py](paired.py) on ICE. It checked the archived output hashes, the number of unique responses, and the original student rates by task before computing grade changes and the paired bootstrap. Job 8154579 ran [repeat.py](repeat.py). It computes the difference between cross-policy and within-policy disagreement on different seeds, checks the binary identity per trial, and repeats the comparison after omitting each seed pair. Neither job trained a model. The two scripts require the original private enrollments, generation archives and ICE environment. Only aggregate results are committed here.

## Rebuild

Run from this directory. The standard-library example checks the counts, greedy predictions, boundary odds and acceptance calculation without any model files.

```sh
python3 example.py
```

Use pdfLaTeX, BibTeX, the ACL style package with `acl_natbib.bst`, Poppler's `pdftotext` and Python 3. Set `ACL_DIR` to the directory containing the ACL style files if they are not on the TeX search path. The build can also use the sibling research checkout's TinyTeX and ACL style installation on ICE.

```sh
# Build both PDFs from the included figures, rows and bibliography.
DATA=no bash make.sh

# In the full repository, regenerate the exhibits using NumPy and Matplotlib.
bash make.sh
python3 verify.py
```

[exhibits.py](exhibits.py) regenerates the charts and the table rows from existing public aggregates and the local paired summaries. It reuses selected archived LaTeX rows for the earlier experiments. [inputs.json](inputs.json) records SHA-256 digests of those inputs and selected supporting reports. Run [verify.py](verify.py) before refreshing if checking the committed digests against the checkout. It also checks the build logs, page boundaries, figure and table labels, main paired counts, reversal decisions and the retrospective arithmetic. The manuscript prose is edited by hand. These checks do not reconstruct every historical run.

The reading and review files use the same source. The second build switches the ACL package to review mode to add line numbers. Build logs and rendered page previews stay under the ignored `build/` directory.
