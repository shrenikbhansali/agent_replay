# Correct Answers, Different Lessons

Use **review.pdf** for anonymous review and **analysis.zip** for the anonymous analysis supplement. correct.pdf is the unnumbered reading copy. The two PDFs and sources are frozen at local commit e3cef1e6. The previous pinned and corrected documents are intact. No new fits, generations, new grading protocol or retrieval results enter this paper.

## Build and verify

From paper/eplus in the paper1-eplus worktree with the repository's sibling LaTeX installation or ACL_DIR set to a local copy of the ACL style directory, run the following.

```bash
python3 anchors.py
python3 supplement/arithmetic.py
python3 supplement/transitions.py
bash make.sh
python3 manifest.py
python3 bundle.py
sha256sum review.pdf analysis.zip
```

The build uses pdfLaTeX, BibTeX and pdftotext. The numerical replay used Python 3.10, NumPy 1.24.3 and Matplotlib 3.7.1. The letter-size alternative is unsupported. The checked A4 build has 16 pages with line numbers in review mode. Main content ends on p. 8, Limitations begins on p. 8, references on p. 9 and appendices on p. 11. Both builds had no final LaTeX or bibliography warnings or overfull boxes. The abstract is under 200 words. The bundle was extracted and the release checks, per-display comparisons and table reconstruction passed without the private inputs.

| File | SHA-256 |
|---|---|
| review.pdf | 0bf5a5faf61a1ce7c28497914ba41dfd29cfc4a26baad99daa51bea81e38d31a |
| analysis.zip | 19c02d0540c7ce1341de90a1956f260611a0b68636c1fa72d824fd3a33a366fd |

## Private evidence

* anchors.json verifies seven PDFs against archive manifest.csv, current source paths and their exact historical commits. In particular the base is E-04 / E-03 at f279c6c3. The supplied Mac chatgpt-review and claude-review folders were unavailable. CLAIMS.md distinguishes the supplied synthesis from the independent review records.
* evidence_manifest.csv maps the claim families to manuscript locations, source reports, receipts, exact units, training plans, graders, decoding, uncertainty and caveats. The legacy snapshot field identifies the recovered checkout. The experiment receipts can name earlier source revisions. evidence/evidence_hashes.json indexes the source and artifact bytes, including 392 fit or collection receipts catalogued by evidence/training_receipts.json. Some are controls. A file or fit is not an independent replication. Pointers to runs/v4 require the local private storage.
* The eight recovery JSON files record the exact parser inputs, array hashes and matching checks. On ICE the recovery jobs were 8174735, 8174736, 8174738–40 and 8174742–44. A separate existing-parser replay for individual displays used 8175642 and 8175644. The following example commands run from the repository root. Substitute the remaining reader or task as needed. Use new job names and a separate extraction folder for a new recovery.

```bash
python3 jobs/v4_submit.py --cpu --cpus 2 --mem 18 reproduce-q 15 python3 paper/eplus/recover.py advice qwen3
python3 jobs/v4_submit.py --cpu --cpus 2 --mem 18 reproduce-h 15 python3 paper/eplus/recover.py heading bird
python3 jobs/v4_submit.py --cpu --cpus 2 --mem 18 reproduce-t 15 python3 paper/eplus/recover.py token apps
python3 jobs/v4_submit.py --cpu --cpus 2 --mem 18 reproduce-v 15 python3 paper/eplus/turnover.py o37
python3 paper/eplus/secondary.py
```

* Compare the outputs under build/recovery with the frozen supplement arrays. The matching checks cover paired initialization, targets or marginal weights, ordering and loss budgets where the protocols match them. Different questions and effective sample sizes apply to the advice, filtered programs, propagation and list studies. The two Keep training seeds in any pair redraw their own enrollment as well as fitting the model. Their disagreements cannot isolate numerical noise. The new descriptive comparisons do not acquire prospective status by appearing in this paper.
* The two-transition arrays came from paper/calculation/channels.zip. The reported teacher and moving-boundary summaries come from results/v4/award/endorsement.json and results/v4/moving_boundary. Estimates for prose and rate permutations come from secondary.py. Full generation, fresh semantic validation of proposed answers and raw per-item re-estimation of every historical boundary study were outside the replay. The public release revision for the math lists is d3d08664755704f422af97d43a7ff0ded4bd95df. See the split descriptions in the paper and release methods. current_model_files.json records the files available here at verification time. These configuration and tokenizer hashes alone cannot prove historical weight bytes. Original model revisions and private candidate banks are required for fresh full reproduction.
* The supplement includes implementation extracts, analysis code, fixed outcomes and retained-example row mappings. It excludes texts, generated candidate programs, trained weights, repository identifiers and reviewer material. Keep this README, the provenance indexes and the reviews outside the anonymous submission. See REFERENCE_AUDIT.md for all 31 cited records.

## Submission checks on 1 January 2027

The [ACL 2027 call](https://2027.aclweb.org/calls/main/) gives the January 4 deadline at 23:59 UTC−12, equivalent to January 5 at 06:59 EST. Check the live call before submission. The [ARR CFP](https://aclrollingreview.org/cfp), [ACLPUB format](https://acl-org.github.io/ACLPUB/formatting.html) and [review form](https://aclrollingreview.org/reviewform) guided the page, anonymity, disclosure and reporting checks. No general preprint blackout was assumed. Honor an affirmative no-preprint declaration if one exists. No distribution or submission was performed. Do not submit overlapping versions.

The review PDF describes research assistance in the ethics section and omits acknowledgments. AI assistance extended to ideation, scientific design, code, data checks, literature and drafting. State these uses in the submission checklist and disclose them in the final acknowledgments if accepted. The human authors must verify and take responsibility for all content, approvals, licenses, conflicts, declaration choices and reviewer registrations before submitting. No human cold read or author sign-off is claimed. Do not count on later insertion of new central evidence.
