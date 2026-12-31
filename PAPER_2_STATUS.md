# Paper 2 · research checkpoint

**Updated 2026-12-31 11:01 UTC.** [Campaign](PAPER_2_OUTSTANDING_CAMPAIGN.md) · [ledger and job IDs](PAPER_2_LEDGER.md) · [locked trial](prereg/rank2_decision_v1.md) · [pilot forecasts](prereg/rank2_forecasts.json)

**Strongest new claim so far.** On 1,043 College Math questions, all 24 rankings of four judges by best-of-64 accuracy remain compatible with every fixed-exposure pairwise report, even when each judge changes at most 102 of 66,752 scalar scores, at most one per question, while maintaining all ties and adjacent accuracy gaps of at least 1.90 percentage points.

This inverse result varies hidden score arrays and observes one total per source and grade-count stratum for each file. It permits arbitrary scalar orders and respects repeated texts. It establishes no likelihood of such changes in real models. The easy repair is to publish the ranked grade sequence or deployment curve. With all per-answer scalar scores available, an evaluator can compute that curve directly.

## What changed

* Verified the original 13! PPE theorem and its sharp five-point guarantee with [a 33 kB certificate](rank2/verify_gpqa.md). Here the scores are held fixed and the file changes. Rebuilt every joint-judge certificate from its recorded logits and reproduced every historical test split.
* Added [sharp inverse bounds](rank2/theory.md), [unequal counts](rank2/unequal.md), [sparse modifications](rank2/sparse_theory.md) and [independent arithmetic checks](rank2/verify_bands.md). See [witness reports](rank2/evidence/inverse/) and [a sharp edit bound](rank2/edit_modulus.md). At K=8 both College splits also admit all 24 orders and both GSM8K splits admit all 720 orders of six judges, with up to eight changes per question. On GSM8K with up to 16 scalar changes per question, every adjacent gap can exceed 0.45 points on deployment. A cap of one did not certify even a second winner at K=8 on those questions. On RewardBench 2 one edit per affected item did certify five possible winners out of 17.
* Measured [choice risk](rank2/evidence/sources/) jointly over resampled prompts and random files. The 13-judge IFEval joint switch rate was 68.02%. The opponent total effect was 30.05 points, including 27.64 points of interaction. A separate fixed-prompt simulation with 16 judges observed zero rematching switches across all five PPE tasks. Prompt resampling, adding competitors and changing deployment budgets can all alter the conclusions. A [boundary calculation](rank2/boundary.md) explains large disagreement with small signed benefit under smoothness and contains counterexamples.
* Locked a matched-budget selection experiment. [Held-out reports](rank2/evidence/decision/) show early direct halving minus pair halving of −0.255 percentage points on College Math, −0.436 on GSM8K and −0.106 on RewardBench 2. The three-panel-adjusted 98.33% percentile interval for College Math is [−0.548,−0.060]. Three-panel-adjusted bootstrap intervals of [−1.278, +0.219] and [−0.821,+0.092] include zero. Both signs and magnitudes were forecast, but the forecasts missed switch probabilities substantially. No broad policy superiority established. The [partial numeric regrade](rank2/evidence/decision/gsm_deployment_regrade.json) barely changes the contrast on covered text but leaves uncertainty on the rest.
* [Exact grade query costs](rank2/exact_grade.md), [winner certificates](rank2/leader_certificate.md) and [all-subsets limits](rank2/curve_query.md) separate savings on one fixed slate from the cost of knowing a full curve. The sequential rule specializes [Sui and Tang](https://arxiv.org/html/2610.14996v1). Savings in calls are verified in replay. At K=8, sequential stopping was slower than dense GPU scoring. With variable-length batches, grouping requests cut median time by 21% and 27% on two small models, with unchanged grades. [Timing records](rank2/evidence/timing/) cover one H200 allocation per model and three repeats. Larger lists are under test.
* Two independent strategy critiques, [Claude Opus 5.5 High](reviews/rank2/strategy-v1/claude.md) and [Codex High](reviews/rank2/strategy-v1/codex.md), informed this design. A [new anonymous paper](paper/ranking-decision/paper.pdf) at 8566cf12 passed checks against every table and a visual audit of its 14 pages. [Claude blind review](reviews/rank2/draft-v1/claude.md) gave 3/5, Findings. [Codex blind review](reviews/rank2/draft-v1/codex.md) gave 4/5, main conference with high oral potential. Neither received executable artifacts in this round. Both identified a substantive limitation of the one-point threshold. The stronger [identification result](rank2/identified.md) and seven-of-eight example withstood scrutiny. The [previous PDF](paper/extensions/ranking.pdf) is unchanged.

## Correction to the first blind draft

The finite maximum possible gain over Pair SH is only 0.359 / 0.902 / 0.137 points on these three panels. Even an oracle falls short of the prespecified one-point threshold. The pilot forecast suggested this too. In joint selection/deployment resampling only 0, 867 and 3 out of 2,048 draws admit that improvement. The negative signed effects still matter. See [headroom summaries and leave-out checks](rank2/evidence/decision/). The revision must distinguish the two questions, clarify scope in title and abstract, explain the limits of the score edits and demonstrate where deployment curves really cross. The current PDF is the version the reviewers saw.

## Outstanding tests

The clearest experiment to change the assessment is a prospective test of whether a small-budget evaluation can predict and avoid a wrong judge at a larger deployment budget on unseen tasks. Other priorities include testing stronger report restrictions, checking which designs save real accelerator time and releasing auditable artifacts. The paper still lacks an independent win over strong model-selection baselines. Alternate deployments and grading sensitivities, calibration of forecast errors and the numerical cost checks remain essential. Keep a compact central claim. A collection of unrelated theorems will not suffice.

## Restart

Use the original clock, not the restart time. The 12 h checkpoint is due 21:30 UTC Dec 31 and the deadline is 09:30 UTC Jan 1. Review live job status before submitting anything. The top of the ledger is the current source of truth for changing jobs.

~~~bash
cd /storage/ice1/7/0/sbhansali8/auto/research-acl-ranking
git status --short --branch
head -8 PAPER_2_LEDGER.md
tail -18 PAPER_2_LEDGER.md
tail -20 .bench/rank2/logs/submissions
squeue -r -u "$USER" -o '%i %j %T %L %b'
sacct -X -j 8140790,8140748,8141028,8141032 --format=JobID,State,Elapsed,ExitCode
git ls-remote origin refs/heads/acl-v4-ranking
~~~

See the ledger for the exact study-specific commands. Never resubmit an ambiguous job or change a Paper 1 path. Keep large inputs, private scores, prompt-level data and scheduler logs under the ignored .bench directory.
