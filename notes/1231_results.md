# A first-maximum decision changes more than one in four targets

[Plan](1231_pre.md) · [All denominators and data pins](../results/program/1231/release.json) · [Independent replay](../results/program/1231/checked.json) · 24 December 2026 UTC

## UltraFeedback

The [published H4 preprocessing code](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/blob/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/create_dataset.py) uses the first response attaining the best numerical score. We aligned its SFT examples with the [specific original revision](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e) named in that code. Among 63,967 original rows there are 63,937 distinct instructions and 63,907 that occur exactly once. We require a unique exact instruction match, without consulting scores or targets. The only exclusions were 22 training rows with ambiguous matches. Both the released score and response agree with the first maximum for **every** eligible row on both splits.

| SFT split | Records | Eligible | Multiple maxima | Distinct texts at maximum | Different first and last maximum |
|---|---:|---:|---:|---:|---:|
| Train | 61,135 | 61,113 | 17,622 | 17,408 | 17,372 (28.43%) |
| Test | 1,000 | 1,000 | 293 | 288 | 287 (28.70%) |

Reversing the list would change the training target on 17,372 rows without changing its numerical score. In another 36 rows the first and last maximum repeat the same text with a different text in between. Of the 398 aligned training rows with a maximum of 10, only 23 have distinct texts at that score, and 22 would change on reversal. Equal scores do not imply the same answer quality or correctness. The [data file](../results/program/1231/release.json) includes every score and source stratum. All eight training sources have examples where order determines the selected text.

These facts describe a **collector's decision**. Only the chosen response is shown as the supervised answer in this release. The student is not given all the proposals as context. We make no claim of learned display order in a model trained on that SFT data. A pipeline in which the student sees the competing drafts is a separate intervention.

## PRM800K

We also counted occurrences of at least two different step texts with the highest rating (+1) on a complete set of ratings. Each denominator includes every recorded step in the indicated split, including steps with only one candidate. The [original documentation](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163) distinguishes the two phases. Labeling in phase 2 follows pre-generated solutions.

| Phase and split | Steps | Multiple candidates | Completely rated multiple | Distinct +1 texts | Problems with tie / represented | Chosen first / interior / last / missing |
|---|---:|---:|---:|---:|---:|---:|
| 1 train | 15,441 | 5,844 | 5,708 | 2,194 | 655 / 903 | 688 / 753 / 753 / 0 |
| 1 test | 1,873 | 612 | 592 | 249 | 76 / 101 | 78 / 81 / 90 / 0 |
| 2 train | 696,998 | 82,391 | 81,124 | 33,048 | 8,541 / 10,826 | 0 / 0 / 0 / 33,048 |
| 2 test | 19,456 | 2,079 | 2,053 | 883 | 394 / 458 | 0 / 0 / 0 / 883 |

Where a chosen index is present on these ties, it always selects a +1 entry. Phase 1 shows selections across all positions. There is no evidence here of a universal first-maximum rule. The stored list need not reflect presentation order. Phase 2 gives no selected index on these ties. In phase 1 train, earliest and latest +1 texts differ on 2,145 steps. Removing screening and quality-control questions, flagged steps and human continuations leaves 2,192 of 13,081 steps with a distinct top tie. The corresponding phase 2 training count is 25,242 of 532,617.

## Reproduction

Run `python3 src/releases1231.py fetch` to retrieve the public files under their exact revisions and check hashes. Then run `sbatch -J bx-r31src jobs/inspect1231.sh src/public1231.py` and, after completion, `sbatch -J bx-r31verify jobs/inspect1231.sh src/recount1231.py` with empty results destinations. On a machine outside Slurm, distinct values of the environment variable `SLURM_JOB_ID` identify the two runs. The independent program compares raw strings directly after a stable sort, while the first compares digests and both scan orders. Each also rebuilds every PRM count. No published script from the dataset is executed.

The first run 7947469 stopped on a source-name assertion before reaching a comparison. FLAN has several named subgroups within a file. We retained the actual source field. Jobs 7947511 and 7947591 then agreed on all denominators and counts. Only aggregate data, code, digests and URLs are released here.
