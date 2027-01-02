# Paper reviews and revision history

[Paper 1 master results, methods and evidence](../PAPER_1_MASTER_RESULTS.md)

[Paper 1 revision history, all PDFs, scores and decisions](../PAPER_1_REVISION_HISTORY.md)

[Reviews of the two front-runners](v4/README.md) · [Submission assessment](v3/SUBMISSION_READINESS.md) · [Reviewed draft · v3](../paper/v3/upgrade.pdf) · [V3 reviews](v3/README.md) · [Results ledger](../RESULTS_LEDGER.md) · [All research directions](../directions/README.md)

This archive groups feedback by the work the reviewers saw. The original reviews and research proposals live here. The links below lead to the experiments they motivated, the findings that changed our decisions and the resulting manuscripts. Dates refer to the research sequence in December 2026. Historical launch instructions describe earlier campaigns.

## From replay to solver upgrades

| Review round | Question that shaped the experiments | What changed |
|---|---|---|
| Dec 19 · [Internal ACL review](early/ACL_REVIEW.md) | Does a learned search policy add enough value over simple choices to repay exploration? | [Studies 439 and 458](../notes/439_results.md) and [448 and 459](../notes/448_results.md) separated training, retrieval and choice. The [experimental program](../EXPERIMENTAL_PROGRAM.md) kept the cost of learning in the comparison. |
| Dec 21–22 · [Replay, Check-in 1](checkin1/README.md) | Can learning from successful attempts make an agent depend on the interface that helped it succeed? | [Study 921](../notes/921_922_ste_results.md) found gains with assistance and losses without it. [The next direction](../CHECKIN1_DIRECTION.md) separated selecting a tool from recalling its arguments. |
| Dec 22–23 · [Verified successes](verified-successes/README.md) | If a caller can translate the interface directly, what does retraining buy? | The [conversion comparison](../notes/1145_pilot.md) changed the ranking of training histories. [Identical Answers, Different Mistakes](../paper/verified/verified.pdf) preserved the controlled learning result. Simple alternatives became an explicit test for later remedies. |
| Dec 23–24 · [Assisted practice and selection](#how-the-first-selection-paper-emerged) | When several proposals pass, can choosing one teach a preference on later disagreements? | [Selection v1](../paper/selection/selection.pdf) introduced the tie experiment. [V2](../paper/v2/selection.pdf) separated matched training, prediction and practical collection choices. |
| Dec 24–26 · [Two plans for v2](v2/README.md) | Does that learned preference affect a real system change? Can a simple fallback do better? | [SQL](../results/oral/e81_bird_sameslot/summary_ms24.json) and [Python](../results/oral/e82_lcb_upgrade/summary_in_domain_sealed_target.json) showed larger upgrade gains in the slot favored by training. [The v3 plan](../PAPER_V3_PLAN.md) made that result the lead and kept the fallback comparison in the main text. |
| Dec 27 · [Two reviews of v3](v3/README.md) | Could two systems with similar current scores need different solver upgrades because of how they learned from ties? | The [v4 plan](../PAPER_V4_PLAN.md) pairs a controlled comparison with a public training pipeline and a prospective test of replacement choices. |

## How the first selection paper emerged

The [prior work synthesis](../directions/PRIOR_WORK_FOR_NEXT_WAVE.md) and [benchmark plan](../directions/BENCHMARK_PLAN.md) led to a series of experiments between the verified-success and selection manuscripts. The following documents are research decisions by the team.

1. [Learning to take advice](../directions/assisted-practice/WAVE4.md) led to the [assistance manuscript](../paper/assistance/assistance.pdf).
2. [Two equally good sources](../directions/assisted-practice/WAVE5.md) raised the question of how a learner assigns credit when several sources are right.
3. [Choosing a demonstration](../directions/assisted-practice/WAVE6.md) and [holding the answers fixed](../directions/assisted-practice/WAVE7.md) explain the move to matched tie-breaking. The [v1 evidence guide](../paper/selection/README.md) and [v2 evidence guide](../paper/v2/README.md) document the two drafts.

## Reading the record

For the current drafts, see [the v4 reviews](v4/README.md). For the previous solver-upgrade paper, start with [the v2 reviews](v2/README.md), then compare [the decision criteria before confirmation](../PAPER_V3_DIRECTION.md) with [the plan after confirmation](../PAPER_V3_PLAN.md) and [the completed draft and checks](../paper/v3/README.md). For older material, see [the earlier research archive](../directions/earlier/README.md) and [saved manuscript revisions](../revisions/).

The authors' syntheses, preregistrations, run records and manuscripts retain their original paths. Older review paths point here. References marked as local files identify material held outside Git.
