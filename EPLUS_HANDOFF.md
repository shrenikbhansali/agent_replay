# Paper 1 handoff for 1 January 2027

Worktree on ICE is `/storage/ice1/7/0/sbhansali8/auto/research-acl-v4`, branch `paper1-eplus`. The starting acl-v4 and safe-submission pointers are unchanged. All new commits are local. Nothing was submitted or pushed.

## Submission choice reaffirmed 2 January 2027 UTC

[Draft D](paper/safe-submission/README.md) remains pinned. Use its [frozen anonymous PDF](reviews/v4/extensions/training/anonymous.pdf) for submission preparation. Keep the E+ supplement with E+.

## E+ research materials

Use [the E+ anonymous manuscript](paper/eplus/review.pdf) and [anonymous numerical supplement](paper/eplus/analysis.zip), frozen at e3cef1e6. The [reading copy](paper/eplus/correct.pdf), [sources](paper/eplus/correct.tex), [reader objections](paper/eplus/CLAIMS.md), [reference audit](paper/eplus/REFERENCE_AUDIT.md) and [reproduction limits](paper/eplus/README.md) accompany them. Commit 6ba0cbd5 first added [the private manifest](paper/eplus/evidence_manifest.csv) and receipt hashes. The current manifest also indexes the added post-review checks. Seven input PDFs match the archive exactly. The separate Mac review folders were unavailable. We relied on the supplied review synthesis and new critiques, with original artifacts taking precedence.

The robust claim is about which contextual assignment students learn under controlled supervision. Fixed marginal counts can hide jointly reversed mistakes. With no ties, assigning a fresh random suggestion after success reduces sensitivity relative to keeping the logged suggestion. Students who never saw advice in training are still sensitive. Changes to advice reliability explain much of the difference. The experiments do not show that filtering creates all reliance, that first-divergence credit maximizes effect per update, or that randomization always improves accuracy.

The independent [Claude](reviews/v4/eplus/final/claude.md) and [Codex](reviews/v4/eplus/final/codex.md) reports cover the [15-page pre-edit freeze](reviews/v4/eplus/final/blind.pdf) at d275d622. They rated it 2.5 and 3.5 overall, respectively. The current 16-page document adds a same-history control, absolute accuracy and error attribution, comparative intervals, more precise framing and three related works. It has no independent rating. No draft replaced the older pinned candidate automatically.

## Later evidence

The [forecast lock](research/forecast/protocols/B1.json) is ff404464. The [decision and costs](research/forecast/reports/decision.md), [tables](research/forecast/reports/B1_tables.md), [run ledger](research/forecast/reports/runs.csv), [data checks and commands](research/forecast/README.md) and [outline](research/forecast/outline.md) are at 470d743f. The E+ evidence replay and parallel exploratory runs used separate files. Confirmation started after the first reviewable E+ and before its final editorial freeze. No prediction-track result was used in E+. The split is between successive versions of one effort.

Two pilot workflows and one prospective test are complete. Verified short-answer generation now gives a non-positional counterpart to the arithmetic result. The 9.62-point dependence contrast is the new scientific evidence. It generalizes the existence of the effect to this retrieval adaptation. The audit lost to simpler calibration in point error and missed both superiority and native utility criteria. We did not establish general predictive control or start a second manuscript. The full-solution list reserve remains unused. The 67 Slurm attempts used 2.88 GPU-hours in total, with all eight failures documented. No jobs from this campaign remain. Further ICE allocation is shared and unverified.

## Check locally

```bash
cd /storage/ice1/7/0/sbhansali8/auto/research-acl-v4
(cd paper/eplus && python3 anchors.py && bash make.sh && python3 manifest.py && python3 bundle.py)
OPENBLAS_NUM_THREADS=1 python3 research/forecast/scorecard.py
git status --short
```

Check that any supplement matches the pinned manuscript before uploading. Do not include this handoff, repository links or private manifests. The next submission step is an author cold read, checking all declarations and eligibility, then an explicit submission decision. No preprint or submission action has been taken. A research restart needs a distinct, pre-specified retrieval decision on fresh data. The primary unresolved question is whether the cheap reliability threshold can preserve useful passages and withstand an independently measured retrieval degradation.
