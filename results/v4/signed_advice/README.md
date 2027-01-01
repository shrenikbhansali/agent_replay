# Does verification change which advice a student trusts?

**Launch record · 1 January 2027 UTC** · [Paper decision and independent consultations](../../../reviews/v4/next/README.md) · [ICE launch snapshot](launch.json) · [Queue implementation](../../../jobs/v4_signed_queue.py)

The new wave has **440 distinct student fits** in a bounded ICE schedule. The full teacher comparisons are pending. The values below measure the training inputs or the unadapted models. The submission choice is unchanged.

## Experiments and release criteria

| Comparison | Design | Fitted students |
|---|---|---:|
| [Successful teacher interactions](../../../prereg/v4_signed_advice.md) | OLMo 3.1 32B and Mistral Small 24B × Qwen3-8B and OLMo 3 7B × 20 paired runs each for Keep and Fair and ten each for the rate-matched redraw and removal | 240 |
| [Controlled reliability](../../../prereg/v4_signed_advice.md) | 960 shared questions × five reliability levels, neutral mention and no advice × ten seeds × two students | 140 |
| [Equal acceptance replay](../../../prereg/v4_same_acceptance.md) | Exact same display, pass probability and accepted target across both teacher histories, plus Fair × ten new seeds × two students | 60 |
| [Adviser substitution](../../../prereg/v4_signed_upgrade.md) | OLMo 7B and 32B recommendations on the same 1,024 unconditioned items, using the first study's students | Reused |
| [Table interpretations](../../../prereg/v4_advice_tables.md) | No supplied calculation, qualitative user comments, 930 original tables and 930 edited copies. Two base models and the first five Keep and Fair seeds per teacher and student | Reused |

Using the first three training seeds as standalone jobs permits early checks while proposal generation runs. Those 90 fits are also evaluated on transfer. Later jobs fit and evaluate in one allocation. There are 604 nodes in the experimental dependency graph, including 291 requests each for H100 and H200 and 22 CPU stages. Controllers, independent checks, retries and two post hoc base-model diagnostics are separate. The graph is submitted incrementally. A node awaiting its inputs need not appear in Slurm yet.

### What is known about the inputs

* [Enrollment](enrollment.json) fixes the order and supervision for all 380 main fits. Across the 20 logged draws, the mean helpful share among retained examples is 70.24% under OLMo and 41.51% under Mistral. The four [frozen forecasts](forecast.json) use these counts and the old positive calibration. The [forecast protocol](../../../prereg/v4_signed_forecast.md) records timing and the baselines.
* The [paired teacher draws](paired_teachers.json) restrict attention to displays on which each teacher passes equally often. We independently checked the [7,092 display combinations](../../../reviews/v4/next/selection.json). The ten draws contain 704–768 distinct questions each. Both student families use identical question and display assignments. Mean helpful shares are 59.97%, 39.35% and 50% for the OLMo, Mistral and fair conditions, respectively.
* The [transfer bank](../../../prereg/v4_signed_bank.md) draws from 2,022 ASDiv, 315 MultiArith, 4,096 TabMWP and 4,096 numeric MATH problems after filtering. Mistral Small 24B and Granite 3.3 8B each propose one calculation per question. These are new proposals and are disjoint from the prior advice studies under normalized template matching. TabMWP and MATH are public training splits held out for this comparison. No claim of pretraining independence follows.
* [Table enrollment](tables.json) has 410 frequency and 109 stem-and-leaf questions on which changing the inclusion rule changes the answer. Neither possible answer appears as an input numeral on 338. Another 411 questions have no change in the correct count. Modified copies remain paired with their original question.

### What the table baselines show

An answer-only evaluation can hide the base model's competence. The table shows the 519 questions where inclusion changes the answer. Percentages give each table format equal weight. The same tokenized instructions appear at both generation limits.

| Base model | Prompt | 32 tokens, strict | 1,024 tokens, strict | 1,024 tokens, last numeral |
|---|---|---:|---:|---:|
| Qwen3-8B | No hint | 0.00 | 0.00 | 94.87 |
| Qwen3-8B | Correct rule | 0.00 | 0.00 | 89.56 |
| OLMo 3 7B | No hint | 1.92 | 1.80 | 38.98 |
| OLMo 3 7B | Correct rule | 3.64 | 3.51 | 33.30 |

[Original baseline](table_baselines.json) · [Post hoc diagnostic](../../../prereg/v4_table_completion.md) · [Qwen](extended-qwen3.json) · [OLMo](extended-o37.json)

All 5,580 short Qwen outputs hit the cap. At the higher cap, Qwen finished every response on the two examined views, usually giving an explanation. The last-number rule can credit incidental matches. The strict score measures compliance as well as reasoning. Both checks are for unadapted models. The preregistered student metric stays fixed. Interpret a weak transfer result alongside each trained student's own correct-rule competence and formatting. The unadapted results provide no evidence of learned transmission.

## Monitoring and verification

Run these from the acl-v4 worktree on ICE. The first two commands only inspect the queue. The last two regenerate the archived-mask audit or forecast and compare the results with the stored files.

```bash
python3 jobs/v4_signed_queue.py
python3 jobs/v4_signed_snapshot.py
source env/activate.sh
python3 reviews/v4/next/selection.py
python3 -m v4.signed_forecast
```

The staged dispatcher checks every five minutes, reserves headroom under the shared limit, checks available scratch quota and stops after 290 ticks at most. Keep one controller chain. Creating `logs/v4/signed.stop` pauses new submissions at the next tick. The local submission ledger is `logs/v4/submitted.jsonl`. Private inputs, generated text and adapters stay on ICE. A completed job count does not substitute for the CPU grading step.

* The [historical replay check](../../../tests/smoke_v4_signed_prior.py) reproduced all ten previous seed estimates to 1e−10. CPU job 8161639 also [read back four new runs](../../../tests/smoke_v4_signed_fit.py), including all 15,240 development responses per run, and verified paired initialization. These checks emit no new effect estimates.
* One baseline allocation had a CUDA startup failure. Job 8161602 completed on a different node. Scratch quota interrupted one proposal receipt and seven training jobs. The proposal shard was requeued as 8161773, followed by a complete bank check and both adviser jobs. The same seven training assignments were resubmitted as 8161783–8161789. A missing receipt never counts as a usable run.
* The [CPU grader](../../../src/v4/signed_report.py) checks cohort, adapter and inference hashes, training histories, order and output lengths. It verifies the identity between the two rate components and the logged contrast on the common seeds. All paired intervals keep a question's views together. See [matched replay](../../../src/v4/same_acceptance.py) and the [table scorer](../../../src/v4/signed_table_report.py).
* Read `runs/v4/signed_advice/summary-transfer.json` alongside its six source reports, `matched/{o37,qwen3}.json` and `tables/report.json` once each is ready. `summary-development.json` reuses the old evaluation problems. The [forecast comparison](../../../src/v4/signed_summary.py) shifts uncertainty intervals conditional on the frozen predictions. It does not estimate uncertainty in historical calibration. Release only checked aggregates. A successful sign test alone cannot justify a claim of greater utility or an award recommendation.
