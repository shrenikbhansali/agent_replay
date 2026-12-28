# ACL v4 · Live campaign log

[Research plan](PAPER_V4_PLAN.md) · [Prior evidence](paper/v3/README.md) · [Slurm receipts](results/v4/jobs.csv) · [Frozen forecasts](prereg/v4_forecasts.md)

**Worktree** `/storage/ice1/7/0/sbhansali8/auto/research-acl-v4` on branch `acl-v4`. Use ICE coe-gpu for H100 and H200 jobs. The original worktree holds shared input artifacts. The code reads allocated development files only. Generated answers, model weights, adapters and item-level evaluations stay local. Git contains code, protocols, aggregate reports and digests.

## 27 December · Initial screen

The [development inventory](results/v4/development.json) aligns proposal IDs and checks archived file hashes where supplied. The BIRD column uses the previously exposed ten-database portion of the BIRD **training** set, called `test` in E8.1. LiveCodeBench and TabMWP use `dev`. No previous sealed evaluation is being reused.

| Development set | Questions | Clusters | Solvers | Strongest solo | Feasible fallback | Oracle coverage | Remaining room |
|---|---:|---:|---:|---:|---:|---:|---:|
| BIRD | 934 | 10 databases | 9 | Gemma 4 12B, 592 | 607 | 729 | 13.06 pp |
| LiveCodeBench | 221 | 55 contests | 6 | OLMo 3.1 32B, 84 | 118 | 122 | 1.81 pp |
| TabMWP | 350 | 191 groups | 9 | Phi-4, 318 | 318 | 326 | 2.29 pp |

The fallback ranks models on the other clusters and uses the highest-ranked executable SQL or public-test-passing Python proposal. If no such solution exists it uses the highest-ranked proposal. TabMWP has no such check and uses the rank alone. These columns count solved questions. Coverage is an upper bound for a selector restricted to this bank. It is not an accuracy forecast. The number of solvers differs across banks.

**Decision.** Prioritize competitive selection on SQL. Use executable Python as a strong control. TabMWP separates the effect of training with few single winners from the full-corpus case. Screen additional data for credible headroom.

## Studies in progress

| Track | Design | Evidence to look for |
|---|---|---|
| [Public selection](src/v4/public.py) | Reuse the v3 GenSelect sample of 1,000 tied and 1,000 single-winner training lists before length filtering. In a constrained index selector, randomize display on only ties, only single winners, both or neither. Hold the selected candidate fixed. Compare with uniform credit and valid-set likelihood on the original display. | Which part of the prior shuffle contrast is attributable to ties? Keep order, correctness and utility separate. This uses forced index prediction and full evaluation prompts. The v3 text generation task used different truncation and output rules. |
| [Paired histories](src/v4/paired.py) | Two ordinary serializations, Markdown and XML. On each tie history A rewards the first Markdown proposal and the last XML proposal. B reverses both. Equal splits credit. Both orders of each serialization for each question occur in one update. Unique winners are unchanged. | At a fixed slot, can two readers disagree about which half of traffic should receive an upgrade? Measure condition-specific gains and audit current accuracy, order dependence, confidence and stability. The convention is imposed experimentally. |
| [Generative replacement](src/v4/replace.py) | 13 prospective substitutions across two task banks. The [forecast file](results/v4/forecast_lock.json) was pushed at `b4ad260` and regenerated to the same hash by ICE job 8023286 before the first replacement job 8023313. | Compare the old reader's response to each pair of correctness outcomes against raw improvements, coverage, simple rules and small direct trials. No official held-out claim. |

The first paired pilot trains on up to 256 mixed eligible questions per task with Qwen3-8B or OLMo 3 7B as reader. Training candidates are Qwen3-8B and Phi-4 on SQL and Python, Granite 8B and Phi-4 on table arithmetic. The original deployment pair is Granite and OLMo 3 7B in all three. Replace Granite with Mistral Small 24B on BIRD, OLMo 3.1 32B on LiveCodeBench, and Phi-4 on TabMWP. Keep the partner in place. The first two replacements happen to give nearly identical solo changes on development. These are exploratory choices.

### Operating record

- Run `python3 jobs/v4_status.py` to reconcile this worktree's local submissions with Slurm. Its CSV is a snapshot. Check current `squeue` and the local `logs/v4/submitted.jsonl` before relaunching. The account permits 50 submitted jobs in this QoS. Use `python3 jobs/v4_submit.py --help` for a single submission. The wrapper stages the available v3 Python bundle on node-local storage.
- Worktree-specific model links point at verified shared inputs. Initial Qwen3-14B and Qwen2.5-7B directories lacked weights. Both snapshots were restored in this worktree and checked against their pinned file digests. The unavailable Qwen2.5-14B was dropped from the initial panel. The archived 7B and 8B reader checkpoints remain unchanged.
- The first Gemma attempts had an incompatible C++ runtime. Both reruns succeeded with the locally bundled library. Initial left-padded training produced nonfinite gradients. We discarded the failed attempts and stopped the other four jobs using that version, then restarted with right padding and an explicit final-token gather. The first untrained public baselines used left padding. Re-evaluate them with identical inference before comparing. No incomplete run is evidence.
- Forecast preparation initially requested a TabMWP Equal adapter available only for a different transfer study. The frozen specification omits it. Verified development adapter counts are 20 BIRD and 38 TabMWP including unadapted readers. The submission window in `src/cl_usage.py` belongs to the earlier replay campaign.

## 27 December · Decisions after the first pilots

**SQL has room for competitive selection.** [Re-execution](results/v4/bird_vote.json) agreed on all 8,406 SQL proposals. Execution-result plurality solved 577 of 934, and weighting by accuracy on the other databases solved 579. The simple feasibility fallback solved 607. [Table arithmetic](results/v4/tab_vote.json) is harder to improve upon. Weighted voting solves 322 of 350. The nine-solver ceiling is 326. That leaves only 1.14 pp, below the threshold for a competitive test. Keep the TabMWP result as a boundary. No table hashes overlap across these training and development panels. Fifteen questions reuse an identical question string with a different table. The grade and title groups used for uncertainty can also recur. Keep the full preregistered population and show a robustness check.

**Can the same upgrade belong in opposite places?** In these [pilot reports](results/v4/pair/pilot) a fixed partner stays second. Each question arrives as both Markdown and XML. A fixed budget pays for replacing Granite on exactly half of those requests. Each entry in the last three columns is the final accuracy when upgrading Markdown less the final accuracy when upgrading XML, in pp of *all* traffic. The two schedules involve identical underlying questions and exactly the same solver outputs. A positive number favors Markdown. Context is imposed, with no evidence of natural prevalence.

| Reader and development bank | Old A | Old B | A | B | Equal |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B · BIRD | 34.64 | 33.75 | +5.19 | −5.94 | −0.43 |
| OLMo 3 7B · BIRD | 30.43 | 31.24 | +12.47 | −9.96 | +0.37 |
| Qwen3-8B · LiveCodeBench | 24.66 | 23.98 | +4.75 | −6.11 | +0.45 |
| OLMo 3 7B · LiveCodeBench | 20.14 | 20.02 | +10.63 | −10.86 | 0.00 |
| Qwen3-8B · TabMWP | 81.07 | 81.07 | +1.14 | +0.71 | +0.29 |
| OLMo 3 7B · TabMWP | 79.93 | 79.57 | −0.29 | +0.43 | +0.14 |

Old columns average both slots and formats. Each row uses one training seed. The first two datasets pass the directional test in these readers. Most would fail an equivalence test on richer diagnostics. Qwen has the same aggregate conflict gap under A and B on LiveCodeBench but only 38 conflicts. TabMWP shows no supported reversal. Phi-4 supplied 99 of 102 single winners in the initial TabMWP training sample. Its output style may provide an easier rule. Test that hypothesis before inferring a domain boundary. Advance the code comparisons to additional seeds, test across real tasks without the artificial serialization cue and prioritize a competitive selection baseline over more deterministic demonstrations.

**Technical record.** A reserved name for a digest in the receipt validator caused some pilots to exit after saving all scores and weights. Slurm keeps these as failed. The [recovery procedure](src/v4/recover.py) requires the exact exception and complete training and evaluation logs. It reconstructs the data, checks every count against the log, records a separate receipt and leaves the missing initialization digest missing. The [paired analysis](src/v4/report_pair.py) checks the score and adapter digests and independently recomputes each choice and its grade. Treat these as exploratory evidence. New training runs save initialization digests.

**Public math.** [Protocol](prereg/v4_math_screen.md) and [screen](results/v4/math_development.json). Screened MATH training problems against 89,989 distinct normalized public selection stems. Of 7,500, 5,149 met the criteria. Fixed 640 by a seeded hash, including 187 Level 5 problems. The first 160 are for choosing the solver comparison. The remaining 480 are for development transfer. This is a numeric subset with a restricted answer format. The official test split stays closed.

## Three paired seeds and the next decision

The additional runs use seeds 140202 and 140203. The pilot is the first of the three. We keep the receipt limitation visible. Intervals draw training seeds and database clusters together and use the same sample for both histories. The decision was fixed in slot 1 (the first displayed proposal). The other slot reverses both effects. A and B give the change in **all-traffic accuracy** from assigning the upgrade to Markdown instead of XML. The old score difference is A minus B in pp.

| BIRD development reader | Old difference [90%] | A [97.5%] | B [97.5%] | A minus B |
|---|---:|---:|---:|---:|
| [Qwen3-8B](results/v4/pair/pilot/bird_qwen3_3s.json) | +0.06 [−0.58, +0.70] | +4.84 [+2.77, +7.42] | −4.09 [−7.24, −1.63] | +8.92 |
| [OLMo 3 7B](results/v4/pair/pilot/bird_o37_3s.json) | -0.99 [-1.63, -0.51] | +11.97 [+8.83, +16.32] | -9.23 [-12.99, -6.27] | +21.20 |

Qwen meets the proposed equivalence margins on average accuracy and each order. Its old conflict gap differs by −12.37 pp [−19.80, −5.86] at 90%. OLMo misses the average accuracy criterion. Its old consistency differs by −11.10 pp. **Neither result warrants a claim that the readers are indistinguishable under a full set of diagnostics.** Proceed with [one joint reader across two real tasks](prereg/v4_dual.md). The question is whether the decision persists without two serializations of the same request.

## An exact tie between existing solvers

[Study 1209](notes/1209_pre.md) has complete public development coverage. The [reconciled bank](results/v4/published_screen.json) provides a new comparison without additional generation. We [reproduced all 7,704 proposal grades](results/v4/published_regrade.json) under the original [clock amendment](notes/1209_time.md) in ICE CPU job 8024089. An earlier replay used the current date and stopped at the reference check. All databases in these panels differ from the BIRD development and fitting databases. Eighteen rejected BIRD references count as failures for every policy.

| Spider, all 1,034 | Solved alone | Executed | Wrong, backup correct | Recovered by fallback | Solved with fallback |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 784 | 1,012 | 48 | 6 | 790 |
| Gemma 4 12B | 784 | 950 | 64 | 47 | 831 |

The same backup, OLMo 3 7B, is consulted only when the primary does not execute. The [paired difference](results/v4/recoverability.json) is +3.97 pp [0.19, 7.46] over 20 databases. Leaving any one database out gives +3.44 to +5.14 pp. Perfect coverage increases only 1.55 pp. The two predictions differ in correctness on 210 questions. On a stricter execution comparison the standalone difference becomes +1.35 pp and the fallback difference becomes +5.03 pp. The equality is specific to the study's primary grade. On full BIRD development, standalone performance improves by +7.43 pp and the fallback by +8.54 pp.

This fallback result is descriptive and was identified by inspecting existing data. A stronger version would predict when an *unseen learned reader* makes use of the same differences. [Forecasts](results/v4/transport_lock.json) and [scoring rules](prereg/v4_public_sql.md) were pushed at commit 1f433c0 before submitting the new reader jobs. Test both accuracy-only and execution-aware tables, direct trials and simple rules. Keep the distinction between fixed public benchmark scores and rates in a new population.

**Operations.** ICE limits the sum of requested remaining GPU minutes for active jobs in this QoS to 1,920, in addition to 50 simultaneous submissions. This is a rolling scheduling limit. LCB request 8023707 timed out while scoring. Its incomplete files remain separate and a complete rerun was submitted as 8024110. Six still-pending replications were lengthened from 18 to 26 minutes. No incomplete trial enters an estimate.

## Three paired seeds on Python

The [OLMo comparison](results/v4/pair/pilot/lcb_o37_3s.json) gives 20.81% versus 20.74% before upgrading. The difference is +0.08 pp with 90% interval [−0.59, +0.73]. Upgrading the first slot on Markdown instead of XML improves A by 10.71 pp [7.22, 14.34] and harms B by 9.28 pp [5.86, 12.99], using 97.5% intervals for each. Old first-choice frequency differs by 8.82 pp [3.14, 14.68] and old consistency by −11.92 pp [−15.41, −8.41] at 90%. Only 38 questions are conflicts. Averaging over orders and displays conceals which set of requests should receive the upgrade, while richer diagnostics detect differences. These are development results in a two-format intervention, well below a public-test fallback.

## What the first replication actually establishes

[Three Qwen seeds on LiveCodeBench](results/v4/pair/pilot/lcb_qwen3_3s.json) give +4.90 pp [2.78, 7.17] for A and −5.66 pp [−8.18, −3.28] for B. The A minus B old accuracy interval is [+0.31, +1.52], so it misses the ±1 pp criterion. In the four SQL and Python comparisons both opposed choices now replicate across seeds. Just two comparisons meet the old average and both order margins. None meets all four including conflict behavior. Questions are paired, so showing two serializations does not double the effective number of questions.

**What is new to test?** [One checkpoint change](prereg/v4_crosswork.md) keeps the old model, new model, partner and shared reader identical across domains. This upgrades Granite to Mistral in both tasks. Reuse the fitted joint readers, transfer them to the complete Spider and BIRD public development populations and [800 APPS function tasks](results/v4/apps_enrollment.json). The APPS selection occurred before solver generation. All are from the public training split and 772 are introductory. The isolated CPU check admitted 1,068 of 1,072 structurally eligible programs at the problem level with one or more passing reference solutions. The seeded sample contains 8,741 cases. A reference passes the strict variant on 799 of 800. This is an independent task sample for the campaign, with no guarantee about model pretraining.

## Where the pilot contradicted an appealing story

- On [public math lists](results/v4/gs/pilot/o37_1s.json) the OLMo gap between placing the sole winner first versus last is 18.00 pp on original training. Shuffling *only tied lists* increases it to 23.25 pp. Shuffling *only unique-winner lists* gives 18.00 pp. Shuffling both gives 6.25 pp. The factorial interaction is −17.00 pp. The unadapted baseline has a 30.00 pp gap. This pilot cannot support a claim that shuffling ties explains the full contrast. Qwen pilot 8023096 completed all 228 optimization steps and timed out during inference. Keep its untouched adapter and repeat every view together. Keep the subsequent seed panel separate.
- The first [TabMWP forecast](results/v4/forecast/tab_primary_r0_1s.json) has mean absolute error of 0.67 pp across seven candidate models, four histories and two positions, compared with 18.82 pp if the system inherited the full solo gain. Yet both choose actions with 0.57 pp mean regret. The 128-problem direct trial has 1.44 pp mean absolute error and 0.50 pp regret on the full population. Estimation quality does not imply a better choice. Both areas need verification in the complete panels. [Secondary residual test](prereg/v4_residual.md) compares small trials after subtracting item-level forecasts against the original direct trials.
- In the [three-solver fallback study](results/v4/retry/public.json) adding an OLMo retry behind Gemma monotonically improves Gemma as a component by 47 Spider and 31 BIRD solves. With Qwen as the external fallback the system loses seven and twelve solves. Wrong executable retries hide ten and fifteen recoverable errors, outweighing three new solves per dataset. In the [reused six-model grid](results/v4/retry/screen.json) this effect disappears on LiveCodeBench. It is rare on SQL when both primary and retry are at least as good as the backup. These examples are compositional controls, and the weakness of the retry model is an easy explanation. [Same-model repair](prereg/v4_retry.md) will test that explanation.

**Operational update.** We reduced time requests for active and waiting jobs with ample headroom after observing throughput, within the rolling Slurm limit. The original submissions are preserved in the local ledger. The jobs CSV records actual accelerator time. The first ten-minute processing times on the public SQL comparisons varied by model and database. Generation is resumable by complete views, with independent grades on CPU required before any result enters a report.

## Four proposals can improve while losing their advantage

[Comparison design](prereg/v4_competition.md) · [Calibration design](prereg/v4_reliability.md) · [BIRD pilot without voting](results/v4/reliability/bird_qwen3_set-verify_1s_prelim.json) · [LiveCodeBench pilot](results/v4/reliability/lcb_qwen3_set-verify_1s.json)

On BIRD development, the original Qwen3-8B selector trained to put probability mass on passing proposals wins over a solver ranking calibrated on other databases. It loses this lead with either of two stronger solvers. Every policy uses the same feasibility mask. The comparison here is the expected accuracy with a **single uniform random rotation**, with a four-call independent verifier shown separately. All 934 requests count. The three unchanged solvers are Qwen3-8B, OLMo 3 7B and Phi-4.

| Designated member | Re-ranked fallback | Set selector | Independent verification | Change in selector advantage [95%] | Change in verifier advantage [95%] |
|---|---:|---:|---:|---:|---:|
| Granite | 52.25 | 55.30 | 56.32 | — | — |
| Mistral Small | 61.35 | 59.31 | 59.96 | −5.09 [−9.62, −1.75] | −5.46 [−9.62, −2.00] |
| Gemma 4 | 64.99 | 59.66 | 62.42 | −8.38 [−13.09, −4.05] | −6.64 [−11.26, −2.66] |

Each contrast is in pp and compares to Granite. One seed and ten database clusters limit precision. Intervals resample databases holding cross-fitted predictions fixed. The Mistral result supports a relative loss, though the absolute post-change difference overlaps zero. Recalibrating the four scores on other databases lifts the Gemma lineup from 59.66 to 60.84 for the selector and 62.42 to 63.81 for verification. It makes the set selector slightly worse on Mistral. On LiveCodeBench the selector's advantage over fallback goes from −1.13 to +1.13 with Mistral and +0.11 with OLMo 32B. There is **no general decline across tasks**. Other comparators, including SQL result voting, are necessary before concluding that either system was worth the serving cost in the first place.

We locked a [fresh reader comparison](prereg/v4_four_transfer.md) on Spider, BIRD public development and APPS before running the four-proposal readers there. The same weights will be tested with and without the calibration learned on the source. This decision about retaining a reader is distinct from the historical intervention. Independent verification does not pick a training winner on ties, so a similar decline there would challenge an explanation based solely on arbitrary credit.

The [second TabMWP seed](results/v4/forecast/tab_primary_r0_2s.json) also separates accuracy prediction from selection. Averaging two seeds per history, the four-cell forecast has 0.67 pp mean absolute error against 16.81 for the solo gain, but the two strategies still have the same 0.50 pp average regret. Do not infer better decisions from smaller error alone.

## A boundary test for repairs

We tested whether an improvement on a particular request can break a previously correct choice among four candidates. With fixed per-candidate scores and independently determined feasibility this is impossible when only one wrong solution becomes correct. A list reader can change the ordering of the untouched candidates. The [protocol and proof](prereg/v4_monotone.md) distinguish this from replacing a solver that also gets some old questions wrong.

In the first Qwen set-likelihood fit, correcting Granite with Mistral on [BIRD](results/v4/monotone/bird_qwen3_set-verify_1s.json) loses 6 previously solved displays and fixes 186 across 268 corrected proposals shown in four positions. The six losses belong to five questions. Gemma loses 3 and fixes 211 across 305 corrections. [LiveCodeBench](results/v4/monotone/lcb_qwen3_set-verify_1s.json) gives 1 loss and 33 recoveries with Mistral and 0 and 54 with OLMo 32B. All use a feasibility mask. Every loss is a strict switch in relative score between two unchanged alternatives. There are zero losses under independent verification, as required. Net gains are substantial. This failure mode is too rare here to explain the main results. Keep it as a check on interference.

We verified the complete set of fourteen [public files](results/v4/gs/release.json) against the hashes at the pinned [NVIDIA revision](https://huggingface.co/datasets/nvidia/OpenMathReasoning/tree/d3d08664755704f422af97d43a7ff0ded4bd95df/data), including the three in the original paper. The [census](src/v4/public_census.py) has to reproduce the old counts before using the new files. Public numeric matches only check agreement with the extracted reference. The [repair test](src/v4/gs_intervene.py) uses candidates for which such a match can be assessed.

## Tools and next decision

The [standalone audit](demo/upgrade/README.md) and the [theory](paper/v4/theory.tex) are available. The demonstration constructs exact agreement on old order metrics with a ten-point difference in favor of one allocation, reversed under a second rule. Keep the mathematical example distinct from trained readers. The [weak priority and temporal controls](prereg/v4_history.md) compare effects after a small intervention and after the same complete labeled data have arrived in different orders.

**Compute status at 11:10 UTC.** ICE accepted 188 submissions before a Slurm controller interruption. The backup reports standby to submission requests. Running steps continue to save scores. The accounting database is still charging elapsed time even to jobs that have written final receipts. Treat the snapshot as provisional until the controller reconciles it. All four primary one-seed public SQL response sets are present and await independent execution on a CPU node.

## When eight choices tell more than eight grades

The [ungraded audit](prereg/v4_small_audit.md) asks where the incumbent gets picked more often, with one fixed position. It requires a prior reason to expect comparable positive gains. Compare to using the service with higher current accuracy if the incumbent is stronger than its partner, and the lower-scoring service if weaker. This competing rule uses the full old standalone ranking and graded system outcomes.

The following regrets are percentage points of all traffic on the **complement** of eight sampled questions in each format. Each A and B seed is a separate deployment, and the sample IDs are paired across formats. The small trial using old grades and the trial using both lineups do not have the same cost. The full graded comparison in the last column has no holdout and is for contrast.

| First slot | Coin | Old picks | Old score and ranking | Paired trial | New trial with old log | Full old score and ranking |
|---|---:|---:|---:|---:|---:|---:|
| [BIRD Qwen](results/v4/small_audit/pair_bird_qwen3.json) | 2.23 | 0.01 | 1.93 | 1.24 | 1.69 | 0.00 |
| [BIRD OLMo](results/v4/small_audit/pair_bird_o37.json) | 5.30 | 0.00 | 4.01 | 1.32 | 1.24 | 0.00 |
| [LCB Qwen](results/v4/small_audit/pair_lcb_qwen3.json) | 2.64 | 0.40 | 1.52 | 1.14 | 0.36 | 0.00 |
| [LCB OLMo](results/v4/small_audit/pair_lcb_o37.json) | 4.99 | 0.26 | 2.18 | 0.97 | 0.66 | 0.00 |
| [TabMWP Qwen, pilot](results/v4/small_audit/pair_tab_qwen3.json) | 0.46 | 0.36 | 0.46 | 0.42 | 0.00 | 0.00 |
| [TabMWP OLMo, pilot](results/v4/small_audit/pair_tab_o37.json) | 0.18 | 0.36 | 0.18 | 0.18 | 0.03 | 0.00 |

The old graded competitor succeeds in every first-position A/B case when given all the old grades. Do not claim that only access to choice logs can recover the decision. If we already know the training policy we can often guess it too. An informative regime is near parity, where the two old standalone scores provide little help. We fixed the [parity and joint SQL tests](prereg/v4_parity.md) and [enrolled](results/v4/parity/enrollment.json) two real pairs before running their readers. Phi-4 and Qwen differ by one success on BIRD. Gemma and Qwen have equal totals on Spider.

## A bounded-risk decision for a graded bank

[Protocol](prereg/v4_certification.md) · [Runnable example](demo/upgrade/README.md) · [Method](src/v4/certify.py) · [Replay](src/v4/report_certify.py). With proposal grades available, a pure selector's outcome is known wherever its eligible candidates agree in grade. Sample the remaining calls in random order until a finite-population confidence sequence identifies the preferred allocation, going to a complete count if necessary. A prior based on retaining earlier choices is optional. The risk bound applies to each deployment on this fixed bank. It does not address new requests or grading errors.

| First slot, A/B | Direct sequential | Grade screen only | Screen and stopping | Plus old choices | Plus stratification |
|---|---:|---:|---:|---:|---:|
| [BIRD Qwen](results/v4/certify/pair_bird_qwen3_A-B_3s.json) | 57.61 | 36.62 | 11.91 | 10.46 | 15.38 |
| [BIRD OLMo](results/v4/certify/pair_bird_o37_A-B_3s.json) | 17.61 | 36.62 | 2.06 | 1.61 | 3.10 |
| [LCB Qwen](results/v4/certify/pair_lcb_qwen3_A-B_3s.json) | 88.10 | 21.27 | 8.19 | 7.52 | 11.07 |
| [LCB OLMo](results/v4/certify/pair_lcb_o37_A-B_3s.json) | 51.20 | 21.27 | 3.08 | 2.85 | 4.80 |
| [TabMWP Qwen, pilot](results/v4/certify/pair_tab_qwen3_A-B_1s.json) | 98.54 | 10.86 | 9.60 | 9.44 | 10.00 |
| [TabMWP OLMo, pilot](results/v4/certify/pair_tab_o37_A-B_1s.json) | 98.86 | 10.86 | 10.73 | 10.75 | 10.84 |

Numbers are percentages of all new reader calls, averaged across 1,000 simulated orders per decision. Old grades, prior solver generation and labeling are additional costs. The largest saving comes from knowing the valid set and stopping on the sign. Dividing by predicted outcome made this more expensive. The [unit tests](tests/test_v4_certify.py) enumerate likelihood bounds and optional stopping on small known populations, including confidently wrong priors. The evidence concerns performance of a measured choice procedure. It supplies no new evidence that the underlying models are competitive.

**Operations at 11:45 UTC.** All 30 jobs still reported as running in accounting have logged their last planned outputs. Eighteen other accepted jobs were pending when ICE stopped responding. All new SQL executions and the larger public census are queued for submission once the controller recovers. Counts from accounting are provisional.

## Why two wrong proposals matter

**A strong candidate for the central result.** We changed the training target only when both proposals were right. In development, one of the largest differences in upgrade value appears on problems where **both old proposals were wrong**. This is an exact partition of the original outcome under matched credit. It is not a separate test of what the readers represent internally.

| History difference in first-slot allocation, pp | Resolved disagreement | Both wrong, now one right | Both right, now one wrong | Still disagree | Total |
|---|---:|---:|---:|---:|---:|
| [BIRD Qwen](results/v4/agreements/pair_bird_qwen3_A-B_3s.json) | 1.28 | 8.96 | −0.91 | −0.41 | 8.92 |
| [BIRD OLMo](results/v4/agreements/pair_bird_o37_A-B_3s.json) | 3.25 | 19.45 | −1.23 | −0.27 | 21.20 |
| [LCB Qwen](results/v4/agreements/pair_lcb_qwen3_A-B_3s.json) | 6.26 | 4.15 | −0.15 | 0.30 | 10.56 |
| [LCB OLMo](results/v4/agreements/pair_lcb_o37_A-B_3s.json) | 8.45 | 10.94 | −0.15 | 0.75 | 19.98 |
| [TabMWP Qwen pilot](results/v4/agreements/pair_tab_qwen3_A-B_1s.json) | 0.29 | 0.43 | 0.00 | −0.29 | 0.43 |
| [TabMWP OLMo pilot](results/v4/agreements/pair_tab_o37_A-B_1s.json) | 0.00 | −0.14 | 0.00 | −0.57 | −0.71 |

For BIRD the 210 questions with two failures and one new success contribute 8.96 [5.43, 13.53] and 19.45 [14.32, 26.12] pp to Qwen and OLMo (95% intervals). On Python that population contains only 34 problems, and the 27 disagreements resolved by replacement matter too. With the shared SQL and Python pilot, including new failures and switches, the two old failures contribute 6.83 of 10.58 pp for [Qwen](results/v4/agreements/dual_both_qwen3_A-B-equal-random_1s.json) and 15.02 of 22.48 pp for [OLMo](results/v4/agreements/dual_both_o37_A-B-equal-random_1s.json).

A complete log of binary grades cannot reveal the chosen source when both proposals fail. The [identification calculation](prereg/v4_agreements.md) isolates a specific loss of information, even if the reader were to keep its choices fixed. Under that hypothetical model, all 24 SQL and Python first-position A/B deployments permit either sign given only grades. Even adding the marginal number of picks per service and slot leaves 16 of 24 ambiguous. Despite this, the midpoint of the grade-only interval gets every realized sign right in those 24 development cases. The reason to retain the choice is identification, not a guarantee of smaller empirical error. The four-cell forecast beats retaining old choices for absolute error in three of these four comparisons. The public transfer results will test whether the decision is still so easy. [Implementation](src/v4/agreements.py) · [Independent exhaustive tests](tests/test_v4_agreements.py).

## Does this require a pure selector?

This [retrospective calculation](prereg/v4_writers.md) uses the unconstrained writers on development data. It reproduces each archived per-seed effect from raw grades and verifies its decomposition in [eight cells](results/v4/writers). No new training. The Python sample is the 221 earlier problems, separate from the 340 later problems in the headline chronological comparison. We did not reopen that reserve. The same 934 BIRD questions occur in both comparisons.

| Reader on the problems with two failures and one new success | Cases | Favored position, before → after (%) | Other position, before → after (%) | Contribution to the whole slot effect [95%] | Net slot effect (pp) |
|---|---:|---:|---:|---:|---:|
| [Qwen, SQL](results/v4/writers/bird_qwen3.json) | 122 | 1.50 → 92.08 | 1.50 → 53.01 | 5.10 [3.02, 8.11] | 5.14 |
| [OLMo, SQL](results/v4/writers/bird_o37.json) | 122 | 1.09 → 82.92 | 0.68 → 29.78 | 6.89 [5.02, 9.92] | 5.60 |
| [Qwen, Python](results/v4/writers/lcb_qwen3.json) | 18 | 0 → 87.96 | 0 → 34.26 | 4.37 [2.12, 7.02] | 4.22 |
| [OLMo, Python](results/v4/writers/lcb_o37.json) | 18 | 0 → 75.93 | 0 → 12.96 | 5.13 [2.62, 7.94] | 5.28 |

On this subset each training-favored position combines first under First and second under Last. All observed gains here are repairs and no previously correct answer is lost. Outside it the upgrade causes regressions that can make the net effect smaller. Exact copies contribute 4.37 pp of each full Python contrast on this subset. The Python subset is tiny. Keep the result as an illustration of the slot effect across output formats. The free writers do not face the two-application allocation problem.

## Can we decide before generating every replacement answer?

An [incremental version](prereg/v4_incremental.md) starts with old grades only. Draw a random remaining problem, generate and grade one replacement, and ask both readers only if the two new proposals disagree in grade. Stop when the bounded-mean test establishes a sign. The risk bound of 5% applies to each fixed-bank sign over random audit orders. The deployment is frozen, the returned decision can be a tie, and the result does not generalize the bank to future traffic. [NumPy implementation](src/v4/incremental.py) · [Runnable example](demo/upgrade/on_demand.py) · [Replay](src/v4/report_incremental.py) · [Small-population enumerations](tests/test_v4_incremental.py).

| First slot, A and B | New solver and grading (%) | New reader (%) | If all new proposals are pregraded, reader (%) | Solver if sampling differences in gains (%) |
|---|---:|---:|---:|---:|
| [BIRD Qwen](results/v4/incremental/pair_bird_qwen3_3s_first.json) | 15.14 | 5.55 | 5.54 | 18.54 |
| [BIRD OLMo](results/v4/incremental/pair_bird_o37_3s_first.json) | 5.56 | 2.04 | 2.02 | 7.01 |
| [LiveCodeBench Qwen](results/v4/incremental/pair_lcb_qwen3_3s_first.json) | 24.54 | 5.22 | 4.74 | 38.15 |
| [LiveCodeBench OLMo](results/v4/incremental/pair_lcb_o37_3s_first.json) | 14.66 | 3.13 | 2.74 | 24.85 |
| [TabMWP Qwen, pilot](results/v4/incremental/pair_tab_qwen3_1s_controls.json) | 59.33 | 6.51 | 6.44 | 82.00 |
| [TabMWP OLMo, pilot](results/v4/incremental/pair_tab_o37_1s_controls.json) | 94.19 | 10.18 | 9.98 | 98.24 |

All numbers average 1,000 orders per history and seed. A paired direct test uses exactly the same fraction of replacement calls, and the same fraction of its full reader workload as of its solver workload. Grading new proposals saves the extra reader calls. Sampling paired outcomes together is important in its own right. The previous pregraded comparison above sampled each new reader call as a separate unit. Both procedures remain in the paper. We did not generate new proposals to collect these figures. The estimates are [replay results](results/v4/incremental) on the original responses.

**Free-response comparison.** For the separate decision of which position benefits more, the [unrestricted SQL writers](results/v4/incremental/writer_bird_qwen3_3s.json) need 32.66% (Qwen) and [37.33%](results/v4/incremental/writer_bird_o37_3s.json) (OLMo) of the full new solver and writer calls. The [Python development](results/v4/incremental/writer_lcb_qwen3_3s.json) comparison needs 68.50% and [67.53%](results/v4/incremental/writer_lcb_o37_3s.json). There is no grade screen for the free-response setting. Counting writer calls as if they cost the same as short selection prompts would be misleading.

**Next practical comparison.** A [fixed calibration trial](prereg/v4_target_trial.md) and [implementation](src/v4/target_trial.py) compare the source adjustment to spending 32, 64 or 128 graded target problems on policy choice, with selection from simple and expanded menus. Every trial excludes calibration problems, with a second version excluding whole databases. The primary competitive comparison remains unmodified.

## A correct answer before seeing any proposals

[Development protocol](prereg/v4_overrides.md) · [Checked reports](results/v4/overrides) · [All 256 combinations of grades](tests/test_v4_overrides.py)

The **same writer** can solve a task unaided, succeed with a passing proposal in its training-favored position and fail on the same pair in the opposite order. This costs 8.82 and 5.17 pp net of the reverse pattern over the full 934 SQL questions for Qwen and OLMo. The initial Python figures are 5.81 and 3.02 pp and the TabMWP figures are 14.10 and 11.67 pp. History-specific unaided skill may change, so this by itself is a descriptive partition.

After seeing that result we asked a stricter question. On the **same problem with the same seed, both writers succeed independently**. Then present the **same two proposals** to both. First succeeds only with the winner first, Last succeeds only with the winner last. The opposite coincidence would have both writers succeeding only when the winner was *away* from the slot favored by their training. This joint criterion was added retrospectively. Use an independent prospective test before leading with it.

| Reader and original lineup | Both solve alone on a conflict, problem-seed pairs | Complete crossover | Opposite | Both copy the wrong proposal | Unique questions with crossover in any / all seeds | Net contribution, pp [95%] |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen SQL](results/v4/overrides/bird_qwen3.json) | 581 | 169 | 0 | Unmeasured | 90 / 29 | 6.03 [3.85, 8.71] |
| [OLMo SQL](results/v4/overrides/bird_o37.json) | 165 | 75 | 0 | Unmeasured | 46 / 7 | 2.68 [1.29, 4.37] |
| [Qwen Python](results/v4/overrides/lcb_qwen3.json) | 57 | 31 | 0 | 28 | 15 / 7 | 4.68 [1.96, 7.82] |
| [OLMo Python](results/v4/overrides/lcb_o37.json) | 32 | 11 | 0 | 11 | 6 / 1 | 1.66 [0.29, 3.69] |
| [Qwen TabMWP](results/v4/overrides/tab_qwen3.json) | 128 | 76 | 0 | 74 | 49 / 5 | 7.24 [3.22, 12.85] |
| [OLMo TabMWP](results/v4/overrides/tab_o37.json) | 168 | 62 | 0 | 59 | 41 / 5 | 5.90 [2.36, 9.84] |

The final column counts joint minus opposite events per question across all three seeds and the full bank. The pairs are repeated measures, not independent examples. We used the common set of two training rules and six responses per question and seed. No SQL or Python event involved a truncated prompt. [Reconstructed sizes](results/v4/overrides/tab_lengths.json) show no truncation on TabMWP either. Different batches of the same TabMWP prompts give 77 vs 76 joint events for Qwen and 62 vs 62 for OLMo. The TabMWP training record uses an ordered target digest, so [the check](src/v4/overrides.py) separately recovers that digest for each arm and checks target multisets within every update. These writers use many more ties than the negative TabMWP format experiment, a different pair of solvers and a different output interface. The effects do not contradict one another.

The TabMWP development comparison of Logged and Redraw is separate. Under scarce single winners, Qwen loses 19.62 pp and OLMo loses 6.71 pp. Cases solved unaided by both writers contribute 9.19 and 2.95 pp of those drops. Lost successes that turn into the wrong proposal's final number amount to 19.76 and 8.57 pp before offsetting other gains. Granite loses every one of the 125 development conflicts, and its answers are usually shorter. Identity, phrasing and length remain confounded.

### Can the writer recover by solving the problem again?

[Transfer design](prereg/v4_crossover.md) · [Development reconstruction](src/v4/report_cross_development.py) · [Transfer scorer](src/v4/report_crossover.py) · [Unit tests](tests/test_v4_crossover.py)

We compared the saved SQL and extracted Python or TabMWP completions, retaining case and internal whitespace. Every file and every row ID matches its development receipt. First and Last both reproduced the failing SQL string in **169/169 Qwen and 75/75 OLMo** complete crossovers. This includes **66 and 38** cases where both proposals executed. The rest would be detectable from executability. The corresponding Python figures are **28/31 and 11/11**, with only one and zero literal double copies where both proposals passed public tests. The stricter TabMWP match gives 74/76 and 59/62. Crossovers in cyclic pairs of Equal seeds number 0 and 1 on each of the original SQL and Python lineups, with no Equal writer available on TabMWP. Counts are question–seed pairs. The results for both original and replaced lineups remain available below.

One option when the two assisted presentations produce different answers is to solve the problem anew without proposals. Identical nonempty extracted answers are retained. This costs two calls plus a third at the stated rate. We use the mean over First and Last histories, three paired seeds and the two assisted orders. The untrained reader remains an important comparator. The last column uses the seed and cluster bootstrap for the **fallback minus assisted** difference in pp. These are exploratory intervals.

| Original pair | Unaided | Assisted | Fallback | Third call | Untrained assisted | Difference [95%] |
|---|---:|---:|---:|---:|---:|---:|
| [BIRD · Qwen](results/v4/cross_development/bird_qwen3.json) | 50.62 | 45.94 | 49.79 | 49.1% | 46.52 | +3.85 [1.79, 6.31] |
| [BIRD · OLMo](results/v4/cross_development/bird_o37.json) | 29.46 | 41.59 | 35.10 | 61.4% | 41.22 | −6.49 [−9.83, −3.60] |
| [LiveCodeBench · Qwen](results/v4/cross_development/lcb_qwen3.json) | 33.79 | 36.27 | 38.24 | 55.6% | 41.86 | +1.96 [−1.47, 5.59] |
| [LiveCodeBench · OLMo](results/v4/cross_development/lcb_o37.json) | 21.64 | 34.05 | 26.70 | 58.3% | 33.71 | −7.35 [−13.35, −2.04] |
| [TabMWP · Qwen](results/v4/cross_development/tab_qwen3.json) | 54.14 | 74.14 | 55.24 | 93.7% | 90.00 | −18.90 [−31.17, −5.36] |
| [TabMWP · OLMo](results/v4/cross_development/tab_o37.json) | 66.05 | 72.76 | 63.14 | 89.9% | 88.43 | −9.62 [−14.49, −5.96] |

A writer that copies the wrong proposal on a problem it can solve unaided can **still benefit from proposals on average**. In SQL, OLMo gains 12.13 pp with assistance even as it copies wrong answers on problems that both histories can solve. Using disagreement alone to discard assistance sacrifices these gains. Base and Equal often outperform the fallback at a fraction of the cost. Do not recommend it on these data.

The preliminary retrospective screen motivated a new six-outcome endpoint, independent single-proposal verification under reversed answer codes, and the fallback comparison on BIRD development, Spider development and APPS. [The lock](results/v4/crossover_lock.json) binds 40 configurations to their prior adapters and source files. The first four assisted SQL transfers were already generated before registration. Their independent grades, the no-proposal calls, the other seeds and the entire APPS writer test are pending. The new endpoint and the existing upgrade assessments have separate analysis plans.

### How far does the text match go?

A [second, stricter check](prereg/v4_literal.md) compares all six outputs to the two proposals. In 170 of the 581 Qwen BIRD cases above, both writers produced **the same passing query unaided and that exact query was displayed**. In 43 of those 170 they both reproduced it when favored and reproduced the other, failing query when that one was favored. This occurred on 30 distinct problems, four in all three seeds. Thirteen of these 43 events involved two executable proposals. The corresponding OLMo counts are 9 of 26, on five distinct problems, two in all seeds, with four events where both proposals execute. Reversing the predicted assignments gives zero in each. With Mistral replacing Qwen the corresponding counts are 14 of 46 for the Qwen writer and 11 of 26 for OLMo. Every number is available under the literal field in the [checked reports](results/v4/cross_development/).

The two Python or TabMWP writers **never** both generated the same displayed correct text unaided. Those denominators are zero, so we cannot generalize this stricter example across domains. We can test the six grades, and all four assisted strings still match the indicated slots in 28 and 11 original Python crossovers and 73 and 56 TabMWP crossovers. Each model sees the prompts separately. The prior answer is not identified as its own.

### APPS visible checks

Before any APPS solver or writer receipt, we separated [the simulated visible check](src/v4/apps_screen.py) from the full grading pass. If all tests ran in one guest, a timeout on an unseen input could zero the first two flags, leaking information into the selection rule. The selection flag now comes from a fresh invocation with **only** the first two inputs, prior to independent full grading and replay. We record disagreement with the full suite's first two outcomes and keep both passes even when those flags differ. The 800-item enrollment, [pinned runner](src/v4/python_eval.py), accepted references, tests, prompts and primary grades are unchanged. [Tests](tests/test_v4_screen.py) simulate failure in either run. APPS visible tests are a simulated partial check using the first two stored cases. They are not an official public/private split.

## Can a shared ordering recover these errors?

[Protocol](prereg/v4_shared_order.md) · [Outcome identity and policy](src/v4/shared_order.py) · [Exhaustive tests](tests/test_v4_shared_order.py) · [Development evidence](results/v4/shared_order/)

A controller that **must use the same order** for First and Last gets to see all four writer outcomes and choose the better presentation separately on each problem and seed. The two writers receive equal weight. Even this ceiling loses half a point per opposite switch relative to knowing which writer is in use and choosing separately. This identity is exact for binary grades, even for a writer that synthesizes a new solution. Its contribution on a conflict where both writers solve unaided is half the sum of the two directional crossover frequencies on the whole panel.

An alternative can only see the history, feasibility flags and fixed solver priorities. Put the preferred solution **first** for First and **last** for Last. Prefer a uniquely runnable query or public-test passer. Otherwise prefer the SQL primary, the stronger Python source on development, or Phi-4 on TabMWP. The decision rule and its fixed priorities are set before the new transfer trials. The results below use previously studied development data.

| Database or task | Reader | Uniform | Best common | Best separate | One-call rule | Rule minus common [95%] | Just return preferred |
|---|---|---:|---:|---:|---:|---:|---:|
| BIRD | Qwen | 45.94 | 47.84 | 52.61 | 49.75 | +1.91 [0.43, 3.54] | 49.14 |
| BIRD | OLMo | 41.59 | 44.29 | 51.21 | 48.30 | +4.01 [2.26, 5.94] | 49.14 |
| BIRD with Mistral | Qwen | 51.60 | 54.51 | 59.51 | 57.30 | +2.78 [0.92, 5.14] | 58.46 |
| BIRD with Mistral | OLMo | 45.60 | 49.14 | 56.80 | 54.53 | +5.39 [3.12, 8.04] | 58.46 |
| LiveCodeBench | Qwen | 36.27 | 37.48 | 40.95 | 40.95 | +3.47 [1.83, 5.23] | 41.18 |
| LiveCodeBench | OLMo | 34.05 | 35.37 | 39.29 | 39.14 | +3.77 [1.71, 6.20] | 41.18 |
| LiveCodeBench with OLMo 32B | Qwen | 40.50 | 42.08 | 45.48 | 45.40 | +3.32 [1.82, 4.92] | 47.06 |
| LiveCodeBench with OLMo 32B | OLMo | 37.52 | 39.29 | 44.49 | 43.89 | +4.60 [1.79, 7.83] | 47.06 |
| TabMWP | Qwen | 74.14 | 76.67 | 88.00 | 87.62 | +10.95 [8.16, 14.39] | 90.86 |
| TabMWP | OLMo | 72.76 | 77.57 | 84.62 | 83.86 | +6.29 [0.75, 11.86] | 90.86 |

The one-call policy beats the best common presentation in all ten panels and all **30** individual seed contrasts. Each panel reuses the same proposals, seeds or both. These are pointwise descriptive intervals. A weaker policy using only feasibility and flipping a fair coin on equal flags beats the common ceiling on all eight SQL and Python panels. These comparisons concern order only. Returning the preferred proposal directly beats the writer in nine panels. The tenth is the original SQL Qwen comparison, where the writer's advantage is 0.61 pp [−0.98, 3.06]. Approaching a writer's ceiling need not make that writer competitive.

### Can we infer which writer we have?

[Protocol](prereg/v4_order_log.md) · [Estimator](src/v4/order_log.py) · [All curves](results/v4/order_log) · [Transfer inputs](results/v4/order_log/lock/)

Hide all training metadata. Sample a problem and an order uniformly with replacement from old calls to the **original** solver pair. One returned string that matches only the first proposal votes First. A match to only the last votes Last. Other strings abstain. Toss a fair coin on a tie. For development we excluded every old item in the target cluster. The sign error below averages uniformly over histories and seeds and over target questions. We computed the exact distribution for repeated draws from the fixed calibration pool. No answer keys enter the vote.

| Task | Writer | 1 call | 8 calls | 32 calls | Inferred rule minus common at 32, pp [95%] | With replacement |
|---|---|---:|---:|---:|---:|---:|
| BIRD | Qwen | 27.63% | 8.69% | 0.393% | +1.88 [0.41, 3.49] | +2.74 |
| BIRD | OLMo | 22.38% | 3.80% | 0.025% | +4.01 [2.25, 5.94] | +5.38 |
| LiveCodeBench | Qwen | 25.08% | 6.98% | 0.407% | +3.44 [1.81, 5.20] | +3.29 |
| LiveCodeBench | OLMo | 25.20% | 7.71% | 0.608% | +3.72 [1.65, 6.18] | +4.55 |
| TabMWP | Qwen | 5.73% | 0.01% | <0.001% | +10.95 [8.16, 14.39] | — |
| TabMWP | OLMo | 8.43% | 0.46% | 0.001% | +6.29 [0.75, 11.86] | — |

The intervals are for expected utility on these panels given the old logs. In a single deployment the sign could be wrong for every request. The rule has asymmetric risks. A shift from a 50/50 to a 25/75 or 75/25 mix erases the advantage on original Qwen BIRD, where the point estimates become −0.45 and −0.55 pp. The gap between the two ideal ceilings is exactly the **rarer history's frequency** times the opposing switch rate at any mixture, including zero for just one writer. For transfer we bound all fitted count tables to the original training artifacts before seeing any transfer grades.

### Rechecking which tokens got credit

[Independent tokenization](src/v4/check_credit.py) verifies the archived prompt digest and reconstructs the actual target token sequences after clipping and batch trimming. All 18 First/Last pairs match by question in **every microbatch** in both readers. The stored runs dropped no examples for length. The retained examples per epoch are 520 BIRD questions (365, 364, 364 distinct ties across seeds), 216 LiveCodeBench problems (110 ties), and 368 TabMWP examples (348 ties). Adjacent orders remain in the same microbatch. SQL and Python use token means within microbatches, TabMWP uses per-example means. [Training audit](results/v4/credit_training.json).

The full TabMWP training bank and the development bank have disjoint table hashes. Fifteen development questions repeat a question string, and 226 share a grade/title group with the original training bank. [Removing both overlaps](results/v4/tab_overlap.json) leaves 121 questions. On those, there are 32/54 Qwen and 14/60 OLMo complete crossovers among conflicts where both succeed unaided. The one-call policy beats the common ceiling by 14.19 and 7.58 pp on these development items.

### Changing which cue predicts the same mistake

[Plan](prereg/v4_cue_switch.md) · [Scorer](src/v4/cue_switch.py) · [Evidence](results/v4/cue_switch.json)

The archived Study 1321 contains two writers with source tags. One credits the first passer, the other credits Alpha on ties. Each trained writer faces the **same** 289 SQL conflicts with the winner first or last, labeled Alpha or Beta. We count a question only if its four grades follow position perfectly in one writer and Alpha perfectly in the other, then require all eight choices to repeat in a second pair of writers trained with the opposite generator-to-tag mapping. This is a sixteen-response joint event per question and seed. No prompt reaches the 1,664-token truncation limit.

| Model | Cases of 867 | Rate [95%] | Reverse | All 16 exact strings | Questions, any / all seeds |
|---|---:|---:|---:|---:|---:|
| Qwen | 161 | 18.57% [12.28, 24.35] | 0 | 157 | 84 / 29 |
| OLMo | 313 | 36.10% [32.67, 40.27] | 0 | 296 | 157 / 49 |

This is retrospective, on BIRD only, without an unaided probe. Alpha has no stable meaning across the two generator mappings, but its generator stays fixed in any one fit. The two tie rules preserve target frequencies **across** mappings only. A fresh within-fit test would assign both tags to each solver on each question, keeping both positions, then reward one tag or one position. This would take four displays per training question and would balance the target multiset within every update.

## Two working manuscripts

The [allocation draft](paper/v4/allocation.pdf) asks which service deserves a better solver. The [credit draft](paper/credit/credit.pdf) asks why two writers that can solve a problem independently end up copying the same mistake under opposite presentations. The second is the stronger opening for a broad audience on current development evidence. Its main risks are deliberately extreme training, a direct solver that often wins, the retrospective discovery and [prior work on copying](notes/V4_RELATED.md). The allocation draft has the stronger general method if the prospective joint-service decisions transfer. Preserve them as alternatives until the public SQL and independent Python data can discriminate. Do not combine the two entire manuscripts.

## When the old choice is between two wrong answers

[Protocol](prereg/v4_failed_choices.md) · [Aggregate records](results/v4/failed_choices/) · [Name study](prereg/v4_name_credit.md)

The first new public transfer evidence for free writing concerns literal copying. It uses **proposal** grades. New SQL writer outputs await independent execution. Let X and Y fail, then replace X with a passing Z on the same problem. Require three distinct nonempty texts. Does each of First and Last reproduce its preferred slot exactly in **both orders of both pairs**? This requires eight exact matches, fixing the case and the third proposal before comparing histories. We run an exact mirror check. A case can contribute once per solver change in the matched counts, while the question counts below require at least one match over all changes and seeds.

| Panel | Changes, seeds | Eligible questions | Qwen questions | OLMo questions | Qwen / OLMo all three visibly feasible |
|---|---:|---:|---:|---:|---:|
| BIRD development | 6, 2 | 219 | 46 | 64 | 22 / 24 |
| Python development | 1, 3 | 18 | 6 | 6 | 0 / 0 |
| TabMWP development | 7, 2 | 8 | 2 | 2 | No filter |
| Public BIRD development | 1, 1 | 202 | 18 | 27 | 10 / 11 |
| Spider development | 1, 1 | 65 | 17 | 12 | 12 / 6 |

No mirror in this stratum. The public SQL change is from Qwen3-8B to Gemma 4 12B next to OLMo 3 7B. Across **all** eight grade transitions, on any public SQL question with three distinct strings, the same eight-match behavior appears on 270/1,321 and 195/1,321 in BIRD, 365/837 and 273/837 in Spider, with zero complete mirrors. On BIRD development Qwen has one complete mirror outside the repaired stratum. A mirror is a descriptive reference. Learned direction and optimal presentation are arbitrary conventions.

Does the old choice beat the known training convention at predicting the new one? On old failures where the writer matched one of X and Y, continue to copy that source, replacing X by Z. Scoring an exact string on the new pair, this predicts Qwen **12.3 points** better than the known position rule on public BIRD, but **0.4 worse** on Spider. OLMo has −0.3 and −0.4. Prioritizing a uniquely executable proposal then using the known position reaches 76.8% versus 75.4% old choice on Qwen BIRD. On LiveCodeBench, with execution grades for both pairs, the old copy predictor of a grade change loses to the convention by 10.4 and 3.3 points. The old behavior is visible in the text under a matched intervention. Its incremental predictive value is limited.

- Use e.g. `python3 -m v4.report_failed_choices public_spider qwen3 --n 1` for the text evidence. The additional `--graded` argument requires independently checked scores. BIRD uses development six-way changes and TabMWP uses seven. Public BIRD and Spider use the separate fixed substitution above.
- [New name study](prereg/v4_name_credit.md) pairs two writers with exactly the same prompt order, target sequences as multisets per pair of examples, and labels on all one-passer examples. It asks if assigning credit to one displayed name can reverse *both writers'* mistakes when both solve the problem unaided. Truthful names, permuted names, tag removal, Front, and base distinguish explanations. This is a new study on reused splits. The archived E2.4b results already show mean effects of displayed real model names on BIRD. The new test requires ten grades per item and uses two more datasets. Catalog groups start with `names-`. Use an independent CPU job with `python3 -m v4.name_run check sql qwen3 N0 141201` and `python3 -m v4.report_names spider qwen3 --n 1` after matched receipts. These jobs train and evaluate in one process, record adapter digests and retain generations privately. They do not consume the remaining quota with another long-lived copy of every adapter.

## Does credit only change a constant preference?

[Design](prereg/v4_margin.md) · [Full development estimates and frozen dose predictions](results/v4/margin/) · [Derivation for the allocation paper](paper/v4/margin.tex)

For a pair of proposals take the mean B of the first-slot log odds in the two orders, and half their difference C. B captures what survives the reversal. It can depend on both the question and the solutions. C captures what reverses. It may reflect spurious content features. The digital format entangles slot with candidate ID until the separate [binding probe](prereg/v4_bindings.md).

- Orient the training contrast toward slot one, within each format or service. Across 32 substituted conditions with available matched scores, 93.60–99.33% of squared log-odds change is in B. But B is far from constant across problems. A single group mean accounts for just 40–64% on average in the six writer-by-design cells. Changes of the order-reversing term can still matter. The mean Spearman correlation of C across the histories is only about 0.20 on the separate OLMo BIRD models.
- Predict one history's decisions from the other by transporting just the mean change in B from the original proposals to the replacements. It beats the stronger of retaining the other decision and always choosing the favored slot in 3/64 directions. No paired condition clears both ways. Even using the signs of C from two calls, which improves average selection, does not beat execution fallbacks on either of the single-domain panels. Use these as restrictions of the explanation, not a new remedy.
- In the exact model with C unchanged and B reversing sign with unchanged magnitude, order-averaged accuracy is identical *on every problem*. Only cases with |B| above |C| change the outcome on a fixed display, away from zero-score ties. The measured selectors need not meet either assumption. The decomposition and the additional assumption must remain separate.
- Predictions in 616002d for six changed ties out of 112 in the two-task design differ dramatically. Qwen's predicted first-slot gaps on the substituted lineup are 17.0 and 19.5 pp from marginal matching, 22.1 and 22.6 from a scaled shift, and 6.7 and 5.3 from linear scaling of endpoint decisions. For OLMo these are 85.1 and 81.2, 98.8 and 44.8, and 9.1 and 7.3. All are forecasts, not measurements. The moment and scaled predictions are particularly vulnerable to overconfident extrapolation if the random reader is flat.
- Use `python3 -m v4.report_margin dose qwen3 140401` and repeat on OLMo after both weak and medium changes. Run dual and anchors on new paired seeds before their prospective comparisons, and push the anchor and offset files first. `python3 -m v4.margin_transfer format bird qwen3 140201` uses the frozen paired BIRD offsets. Spider reuses those same readers. Joint comparisons estimate the shift on their own unchanged lineups. Transfer uses the two-task offsets, per original service, for new SQL and APPS items.

The queue snapshot remains unreliable during the controller interruption. As of 13:54 UTC the shared scratch volume has room, but the user's own quota has roughly 23 GB remaining. Use in-memory training for panels that need scores only. No shared caches or earlier directions were removed.

## When shuffling ties pushes the gap in opposite directions

[Public data design](prereg/v4_pass_exchange.md) · [Six verified fits](results/v4/gs/exchange/) · [Draft](paper/credit/credit.pdf), §6 and Table 18

The models predict the index of the teacher's solution among three to six proposals. Under a permutation the target follows that solution. On 400 distinct single-winner problems, moving the sole passing answer from last to first gives the following gains, in points.

| Reader | Seed | Original | Shuffle ties | Shuffle singles | Shuffle both |
|---|---|---:|---:|---:|---:|
| OLMo 3 7B | 140101, recovered | 18.00 | 23.25 | 18.00 | 6.25 |
| OLMo 3 7B | 140102 | 32.25 | 12.75 | 25.00 | Pending |
| Qwen3-8B | 140102 | 15.50 | 0.75 | 7.25 | Pending |

All six runs on 140102 have matching initialization and example sequence within reader. The paired difference in the gap between shuffling ties and shuffling singles is −12.25 pp [−18.00, −6.50] for OLMo and −6.50 [−11.00, −2.00] for Qwen. These intervals include only variation across problems. The first OLMo seed gives the opposite sign. Permuting correct and incorrect candidates together changes multiple signals, even on the single winners. This experiment leaves attribution open.

In the new comparison every training display retains the same set of correct indices. Each of the 1,000 multi-match examples has a second distinct text. The teacher selected the earliest passer 567 times, versus 406 for its fixed alternative. Those counts precede the length filter. Exchange the two texts, change who gets credit, or do both. Reuse the original once per paired seed. Doing both preserves every target digit. Check the same interactions on external MATH lineups and on additional public lists if enrollment succeeds. Commands for training and transfer are in catalog groups exchange, exchange-math and exchange-extra. Run `python3 -m v4.report_exchange qwen3 --panel pilot` for the verified comparison. Use panels lists, math and extra for complete factorials and add `--n 3` after replication. Repeat for o37.

## Can the effect travel between SQL and Python?

[Intervention specified before checking the geometry](prereg/v4_weight_transfer.md) · [Response implementation](src/v4/weight_response.py) · [Geometry](src/v4/weight_geometry.py)

Subtract the effective weights of a Last fit from those of a paired First fit. Use half of that change with either sign on an independently trained Equal writer. The critical comparison moves between tasks, with both directions, two writer families and three paired seed indices. The negative control scrambles the input coordinates while preserving all singular values of the change to each projection. A tiny synthetic model passed all nine edit checks and the batching test. The real writer tokenizers retain 886 of 934 original SQL questions and 221 of 221 Python problems. All exclusions were identical solution texts. These are feasibility checks. No edited writer effects have yet been measured.

The [four-layer diagnostic](results/v4/weight/) uses every adapted module at the first, one-third, two-thirds and final layer. The mean cosine of First minus Last across different initializations is .0123 on Qwen and .0274 on OLMo within a task, compared with .0008 and .00008 between tasks. A low cosine alone supplies little evidence on whether editing will work. The diagnostic uses selected matrices from the previously locked adapters, without rehashing the full files. Recompute across all layers with a fresh digest via `python3 -m v4.weight_geometry qwen3` and o37 in a CPU job. After group weight, run `python3 -m v4.report_weight bird qwen3 --n 1 --reconstruct` and repeat on lcb, both readers, then all three seeds. The supplied-prefix probe concerns token choices. Retain separate language and evidence for unconstrained generation.

## Can a single differing token dictate a complete answer?

[Locked design and loss identity](prereg/v4_token_credit.md) · [All 12 training populations](results/v4/token/enrollment.json) · [Weight masks](src/v4/token_credit.py) · [Free generation](src/v4/name_run.py) · [Analysis](src/v4/report_token.py)

The two answers to a training tie share a prefix and then supply different next tokens. At that point credit for one over the other changes the loss by a difference in their logits, taken across two displays. The rest of the answer has a different prefix under each target. We can distinguish learning the decision between the two candidates from learning to continue writing a particular candidate.

A new training experiment holds **the complete input and answer sequence identical across all arms**. Each microbatch shows one entire target with each order. A pair of microbatches covers both targets. The token counts below refer to positions whose loss weights differ, at exactly one point per response on tied prompts. Every change is counterbalanced within the microbatch.

| Training source | Reader | Sequences | Changed positions | Total response tokens | Fraction |
|---|---|---:|---:|---:|---:|
| BIRD | Qwen3-8B | 2,080 | 1,456–1,460 | 81,182–81,350 | 1.792–1.795% |
| BIRD | OLMo 3 7B | 2,080 | 1,456–1,460 | 79,354–79,554 | 1.832–1.835% |
| LiveCodeBench | Qwen3-8B | 864 | 440 | 141,542 | 0.311% |
| LiveCodeBench | OLMo 3 7B | 864 | 440 | 140,758 | 0.313% |

These are input counts only. First-disagreement, later-token, full-credit and no-preference objectives satisfy the loss identity in an independent tiny-model smoke test. Behavioral evidence requires training. The crucial comparison uses the unrestricted greedy answer on the BIRD and Spider public conflicts and on APPS. Use `python3 jobs/v4_catalog.py token-sql token-python` to see missing jobs. The two control groups for each add suffixes -control and -next. After a complete GPU receipt, use a separate CPU submission with `python3 -m v4.token_design check sql qwen3 forkF 142701`. The GPU and CPU must share the same source. After all four primary jobs, run `python3 -m v4.report_token bird qwen3 --n 1`, also spider, and apps once available. Use --series full with --n 3 after all controls and replications.

## What ordinary score summaries imply

[Design](prereg/v4_joint_information.md) · [Follow-up](prereg/v4_joint_followup.md) · [Anonymous grade histograms and proofs](results/v4/joint_information.json) · [Independent verifier](src/tiebench/check_joint.py) · [Appendix G](paper/credit/information.tex)

We already knew the six-call joint count. The question was whether a reader of a much simpler evaluation would be forced to reach the same conclusion. On each conflict we record success alone, success with a passing proposal in the training-favored slot and success with that proposal in the other slot. A positive case requires both writers to have pattern 110 on the same question. A reverse case requires both to have pattern 101. The outcome is their difference, in counts. Each log retains seed and identity of the unique passing proposal.

| Preserved statistics | Positive lower endpoint, of ten | Original Qwen BIRD net interval | Actual net |
|---|---:|---:|---:|
| Six counts only | 0 | [−37,341] | 169 |
| Both writers' full three-response histograms | 2 | [−2,228] | 169 |
| Also how many both solved unaided | 8 | [−2,228] | 169 |
| Also all pairwise distributions | 10 | [123,222] | 169 |
| Separate histograms by database, contest or grade and title group | 10 | [12,211] | 169 |

The evaluation record matters. We have a table with **zero** positive or reverse crossovers and another with 228 positives, both matching the original Qwen BIRD two histograms and number of joint unaided successes, within seed and passing source. Grouping by database already forces a positive direction. Its interval remains wide. These are possibilities allowed by the record, without claiming a particular training process realizes them. All results use the same ten dependent panels as the common-order study.

The follow-up checks all nine possible additional cross-writer success counts. Joint solo success is the most helpful on these panels (8), joint success under the two orders favoring the failing proposal next (3), with two positive lower bounds for every other choice. A second implementation checked 3,024 extremal tables and matching rational dual inequalities, with a separate formula for fine grouping. Run the [verification instructions](paper/credit/README.md) without access to the training archive. No new writer checkpoints or reserved grades were accessed.

## 27 December · Which paired grade should survive compression?

[Try the demonstration](demo/credit/README.md) with the published summaries or a grade-only CSV. Both Qwen writers match their half of the event 251 times on BIRD. Keep those numbers and the two full histograms, the 581 joint solo successes, the paired fit and the passing solver. The count of questions and fits with both halves can vary from zero to 228. It is 169 in the recorded data. All 120 display states were exercised in Firefox at widths 320, 375 and 1240, plus the 12 states from a synthetic input.

[Appendix G](paper/credit/information.tex) now derives bounds for arbitrary partitions of the two writers' outcome types. [The formula](src/tiebench/categorical.py) agrees on 2,160 endpoints with the histogram optimizer and on 7,623 small records with exhaustive pairing. The [transfer test](prereg/v4_joint_transfer.md) predicts that retaining joint unaided success will strictly beat each other single pairing by count of positive lower bounds. It will fail on a tie. Run `python3 -m v4.joint_transfer bird qwen3 --n 1` after transfer checks, then repeat with all three seeds on BIRD, Spider and APPS for Qwen and OLMo. Only `python3 -m v4.joint_transfer combine` with all six reports scores the prediction. The three panels from other lineups per reader, alternate grades and later fits are secondary.

## 27 December · A writer sees its own prior response

[Fixed conversation study](prereg/v4_revision.md). Both the original writer and the oppositely trained writer now get the *same* prior response from a solo run, with a neutral recheck and both proposal orders. Cross both transcripts. Count an own-response error reversal only if both original answers pass and both writers pass a neutral recheck. The most stringent version requires the effect to persist under the exchanged first replies. Score cases once per question and fit. Record successful as well as harmful revisions.

The [runner](src/v4/revision.py) verifies the initial message hashes and uses all 460 BIRD and 305 Spider original conflicts. APPS awaits solver verification. A dry check used solver text as a stand-in with both real chat templates on 49 inputs per SQL bank and synthetic Python replies. No new writer outcomes were observed. The [reporter](src/v4/report_revision.py) separates complete first answers from capped outputs, checks common token digests, and keeps fixed-fit and seed-resampled cluster intervals. Synthetic cases exercise both source orders, switched priors, neutral failures, corrections, missing first replies and denominators.

After the two corresponding solo generation receipts, `python3 jobs/v4_catalog.py revision-sql revision-python` exposes the GPU calls. Example CPU follow-up after generation is `python3 -m v4.revision check sql qwen3 first 1`. After the two revision and original crossover checks plus assisted SQL grades, run `python3 -m v4.report_revision bird qwen3 --n 1` for an interim readout and repeat on Spider. Use `--n 3` for the complete panel, with the same procedure on APPS. As of 14:57 UTC a long Slurm client query still returned “Slurm backup controller in standby mode.” The 188 earlier submission receipts are unchanged.

## 27 December · Two reward models agree on strict accuracy

[Exploratory specification](prereg/v4_hidden_preference.md) · [Estimator](src/v4/hidden_preference.py) · [Paired evidence](results/v4/hidden_preference.json) · [Original E1.5 report](results/oral/e15_zephyr_h4_dpo/summary.json)

The original Zephyr SFT checkpoint is the common DPO reference. For a pair of responses, subtract their **reference** log-probability difference from their **fitted** difference. Compare the sign on the same pairs between the two treatments. This measures the implicit reward of the [DPO objective](https://arxiv.org/abs/2305.18290). It is distinct from the probability of generating an answer and from the previous literal sequence comparison. Both models see responses separately without a list. E1.5 changes only the orientation on equal-score pairs, keeping training order, strict comparisons and initialization matched by fit. The number of preferred occurrences of each response can change.

| Held-out H4 population | N | Released | Reversed | Difference in reward wins, pp [95%] | Difference in raw sequence wins |
|---|---:|---:|---:|---:|---:|
| Equal scores | 270 | 54.44 | 45.93 | +8.52 [4.69, 12.47] | +1.36 [−0.99, 3.83] |
| Strict scores | 1,728 | 77.34 | 77.38 | −0.04 [−1.41, 1.33] | −0.02 [−0.64, 0.60] |
| Equal scores, neither clipped | 225 | | | +9.33 [5.19, 13.78] | +0.89 [−1.63, 3.56] |

Equal-score reward differences by paired seed are +7.78, +8.52 and +9.26 pp. Random orientation gives 49.38%, symmetric tie credit 50.99%. The strict 90% interval [−1.18, 1.10] fits within ±2 pp. The equal-score shift in **wins** survives dividing each response's fitted-minus-reference sum by its token count (+9.51 [5.56, 13.58] pp). The **mean** per-token difference remains inconclusive. The 5.35 nat shift in raw sequence margins decomposes into +6.48 from the length-weighted within-pair contrast and −1.13 from the common change multiplied by unequal lengths. Every scored token count was recovered by retokenization and checked against stored sums and means across the four arms and reference. No rounded tie changes the primary comparison.

The reconstructed 562 earliest/latest maximum-score pairs reuse prompts from 259 actual ties and 303 strict examples, including 202 exact normalized unordered answer pairs from the former and one from the latter. The 303 prompts outside the tie panel give +12.32 [8.03, 16.83] pp in reward wins. This is the same release, without an independent population. The original E1.5 success condition failed and remains failed. All numbers here reuse grades observed for other purposes. Next, [check the aggregate strict score by original order](prereg/v4_hidden_source.md).

## 27 December · A choice on ties reverses the comparison on strict examples

[Protocol](prereg/v4_hidden_source.md) · [Source alignment](results/v4/hidden/source_alignment.json) · [Results](results/v4/hidden/source_effect.json) · [Scorer](src/v4/hidden_source.py)

We recovered both original generator positions uniquely for 1,687 of the 1,728 strict-score test pairs. Ten pairs contain identical text, 31 have ambiguous source alignment and one retained prompt overlaps training after whitespace normalization. No retained match has a score discrepancy. Earlier and later refer to the order of the original UltraFeedback completion list. **Neither the original list nor a source field is an input to the model.** Accuracy means choosing the higher-scored response by the DPO implicit reward. The only training intervention reverses the equal-score preference pairs. Strict training preferences remain fixed.

| Higher-scored response | N | Released | Soft ties | Random ties | Reversed | Released minus Reversed, pp [97.5%] |
|---|---:|---:|---:|---:|---:|---:|
| Earlier source | 881 | 77.60 | 75.94 | 75.67 | 73.48 | +4.12 [1.97, 6.28] |
| Later source | 806 | 77.30 | 79.61 | 79.53 | 82.05 | −4.76 [−7.07, −2.61] |

**Overall** the difference is −0.12 pp with 90% interval [−1.21, 0.99]. With the two strata weighted equally the preference shift toward earlier sources is +4.44 pp, 95% interval [3.08, 5.81]. All three paired fits give opposite signs in the two strata. The comparison survives length normalization (+3.59 pp) and is smaller on raw sequence wins (+0.73 pp). The largest effects appear between generators with very different rates of training credit on ties (+7.49 versus +2.67 pp). In the 355 strict cases without clipping, repeated prompts or detected generator names and with lengths within a factor of 1.25, the two accuracy changes are +6.12 and −10.81 pp. The filter is descriptive.

**Consequence for the paper.** The released arm happens to have *more similar* accuracy in the two strata. We cannot infer that the released choice made a reward model worse. The headline is sensitivity to a hidden collection decision on real preference data, despite closely matched average reward accuracy. This is a causal contrast between our fitted treatments. A source-specific association could be carried by style, response quality or length. A check on unseen responses from several generators has considerably more value now than a larger position sweep.

### Two independent data sources for the next test

[Protocol](prereg/v4_hidden_external.md) · [Enrollment and frozen adapters](results/v4/hidden/external_lock.json) · [Preparation](src/v4/uf_external_data.py)

We retained 5,800 Arena comparisons after removing seven repeated H4 training prompts, 3,957 strict user votes and 1,843 ties. There are 5,600 distinct normalized prompts. Matched outputs from 11 generators give 796 AlpacaEval instructions after excluding one missing output and eight training overlaps. These are 43,780 paired comparisons. One normalized prompt occurs on both external banks. Forty Arena prompts overlap an earlier two-response judge pilot. Scoring will use a single anonymous answer at a time. Frozen exposure is computed from H4 training data alone. Claims about new model families require separate evidence. These are new tests on other sources of answers from known generator families.

The [external scorer](src/v4/uf_score.py) reconstructs the 540 archived H4 continuations before the two new banks. Each new score receives only a prompt and one answer. The loading check uses all saved adapter weights and the reference model's file identities. A sample of 100 anonymous records per population was tokenized identically by the new and original E1.5 routines. The [analysis](src/v4/report_uf.py) checks stored digests, numeric ties, common prompt groups, signed changes, rank permutations and one-source omissions. The separate [tests](tests/test_v4_report_uf.py) include a deliberately balanced average with opposite subgroup effects.

`python3 jobs/v4_catalog.py implicit` lists seven GPU jobs, the reference and two fits per seed. `implicit-control` adds six counterfactuals. These jobs can run in parallel. In a separate CPU allocation run `python3 -m v4.report_uf --check --n 1` for an interim look after the reference and both 131601 jobs, `--check --n 3` for primary estimates, and add `--controls` for all four arms. The published inputs have digests in [external_lock.json](results/v4/hidden/external_lock.json). Raw answers and individual rewards stay local.

### Can the words forecast the effect without knowing who wrote them?

[Plan](prereg/v4_lexical.md) · [Frozen text predictions](results/v4/hidden/lexical_lock.json) · [Held-out H4 contrasts](results/v4/hidden/lexical_h4.json) · [Code](src/v4/uf_lexical.py) · [Scoring](src/v4/report_lexical.py)

A training-only predictor counts subwords that gain credit when ties are labeled as released. It uses each test pair's two answers, with no source or preference labels. Predicting the direction of the change in reward ranking gives the following estimates on the archived E1.5 fits. H4 is retrospective.

| Held-out bank | Decisions that switch across paired fits | Text forecast among switches | Length alone | Source exposure on aligned switches | Signed win shift toward the text forecast, pp [95%] |
|---|---:|---:|---:|---:|---:|
| Strict | 560/5,184 | 67.8% | 55.3% | 70.5% of 546 | +3.84 [2.35, 5.30] |
| Tied | 127/810 | 59.8% | 53.5% | 77.2% of 127 | +3.09 [−0.99, 7.28] |

On strict preferences the text forecast improves on length by +2.70 points [1.04, 4.32]. Where text and training source exposure agree, the shift is +6.94 points. Where they disagree the shift toward the text forecast is −0.69 [−2.76, 1.30]. The signed correlation with changes in the logit margin is 0.23 for text, 0.46 for exposure on aligned pairs, 0.09 for text after centering within matched generator pairs and length bins. The simple lexical test has some value but offers limited resolution between the same two sources. It cannot establish what the network represents internally. The identical forecast is frozen on both transfer banks. After the seven primary external scores are checked, run `python3 -m v4.report_lexical external` in a CPU allocation. Tests verify reversal, normalization, abstention, paired changes, length-bin boundaries and source-order alignment.

### New high-priority test · Can the collector influence anonymous head-to-head rankings without any such training pairs?

[Protocol](prereg/v4_hidden_order.md) · [Source audit](results/v4/hidden/training_sources.json) · [Training assignment](results/v4/order/enrollment.json) · [Forecast estimands](prereg/v4_order_forecast.md)

I joined the raw alternatives a second time, checking that **both** completions uniquely identify a slot and that both original scores agree. All 7,185 such distinct training ties credit the earlier response. All nine earlier apparent exceptions are ambiguous duplicate matches with score mismatches. The first-match statistic remains 7,280/7,289. The unique-match result is stronger evidence about the preprocessing rule. Ten of the 7,185 selected pairs depart from alphabetical ordering of the model strings. Collector order is the precise description.

Qwen3-8B and OLMo 3 7B each get two frozen experiments. A natural-rate sample has 1,942 equal scores in 16,384 pairs. A controlled sample of the same size includes 2,048 tied comparisons with eight common test generators, 256 per generator and 256 matched blocks. The 14,336 strict pairs were drawn from 36,393 eligible ones. **No two of those eight appear against each other in either the tied or strict pairs in the controlled sample.** This is a statement about these new DPO fits. It does not cover the base checkpoints' prior exposures. The banks share 4,380 training items, so they are not independent replications.

Seven orthogonal assignments each receive a complementary fit. Every controlled pair of test generators receives opposite priority in four assignments. We have all 28 possible pairs in each evaluation bank, including 5,610 Arena votes on 5,419 distinct prompts and 22,288 AlpacaEval comparisons on 796 prompts. The protocol also spells out a harder prospective test on three new partitions. Forecasts use 397 calibration prompts, reserving 398 for evaluation. One shared Arena prompt stays out of calibration. Neither the paired effects nor the new predictions have been observed. Unit tests cover the assignment, lexical predictor, likelihood sums, missing and corrupted chunks, source recovery, cluster resampling and exact reconstitution of linear and additive shifts. Tiny random Qwen and OLMo network checks exercised actual backward propagation in the project environment.

**Launch order when ICE accepts jobs.** `python3 jobs/v4_catalog.py order-inputs` gives two CPU pack jobs. `order-base` gives two shared GPU references once the inputs exist. `order-natural` and `order-bridge` list independent fits, alternating readers and paired signs. Prioritize both signs of natural seed 143101 and both signs of key 1 for each reader. Then fill the remaining natural seeds and measured comparisons, adding `order-neutral`. All scores exclude source metadata. An interrupted evaluator reloads verified training weights and completed chunks. A failed attempt needs individual inspection before resubmission.

Use separate CPU jobs for `python3 -m v4.report_order_natural qwen3 --check --n 1`, then `--n 3 --soft` adding `--check` for new receipts. Repeat for `o37`. `python3 -m v4.report_order_bridge qwen3 --check --rules 1` is exploratory. Omit `--rules` after the 14 fits. Add `--soft` after the half-label run. `python3 -m v4.uf_projection freeze qwen3 --check` can then be run. Commit that forecast before opening `order-unseen`. Finally use `python3 -m v4.uf_projection score qwen3 --check` on six new fits, and repeat the pipeline on OLMo. The order check refuses an initial forecast after the corresponding held-out training directories exist.

### Free responses reveal a change in the policy

[Plan](prereg/v4_hidden_generation.md) · [Result](results/v4/hidden/generation.json) · [Analysis](src/v4/hidden_generation.py) · [Pinned upstream IFEval scorer](src/v4/ifeval_data.py)

The E1.5 archive contains greedy responses from all four training treatments on the same 256 prompts from [IFEval](https://arxiv.org/abs/2311.07911). None overlaps a normalized H4 train prompt. These responses come from ordinary generation with no candidates on display. Given two anonymous generations from the same prompt and paired seed, the fixed H4 subword rule identifies the Released fit in **62.37%** of comparisons [54.43, 69.66], with 50% for a tied score. Individual fits are 64.26%, 55.08% and 67.77%. The first 64 scored tokens give 57.16% [50.85, 63.48]. This is a new retrospective endpoint. Per-prompt decoding samples from these fits are not independent replications of training.

| Fit | Mean retokenized length¹ | Near cap | Google strict pass | Local strict pass |
|---|---:|---:|---:|---:|
| Released | 433.23 | 481/768 | 33.72% | 32.29% |
| Soft | 391.45 | 371/768 | 33.98% | 32.16% |
| Random | 388.58 | 370/768 | 33.46% | 32.03% |
| Reversed | 367.70 | 306/768 | 32.68% | 31.25% |

¹ Includes re-appended EOS. At least 510 tokens counts as near the historical 512-token cap. The paired difference is +65.54 tokens [7.16, 110.52], or +36.09 words [5.66, 60.42]. The training-tie mean log length ratio favors shorter answers. Using that sign to identify the Released policy gets only 35.61%. Reversing the length rule after seeing the result would score 64.39%. This warning matters for interpreting the lexical result. With both answers away from the cap only 222 comparisons remain and the text diagnostic is unresolved at 57.21% [43.42, 69.89].

Every input key, prompt, instruction ID and argument agrees with Google's 541-prompt [source](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval). The local and Google strict graders differ on 69 of 3,072 records. Regrading gives +1.04 points [−3.65, 5.47] on the same selected subset, an unresolved change in prompt-level instruction following. The original campaigns selected these prompts using local support for their instructions. These are not full IFEval scores.

To reproduce, activate the project environment. Install `nltk==3.9.2 langdetect==1.0.9 immutabledict==4.2.2 absl-py==2.2.2` with `python3 -m pip install --target .bench/oral/ifeval_google/vendor` and those four package specifications. Run `python3 -m v4.ifeval_data` for the pinned scripts, language data, prompt file and integrity checks. Then run `python3 -m v4.hidden_generation` with the original E1.5 assets. This uses the fixed training direction and language detection seed zero. Text stays private.

#### Matched excerpts and the stopping question

[Follow-up](prereg/v4_generation_sensitivity.md) · [Matched-prefix estimates](results/v4/hidden/generation_sensitivity.json) · [End-marker audit](results/v4/hidden/end_marker.json)

Compare the same number of tokens from **both** responses, excluding EOS. The H4 training vector identifies the Released policy in 61.46% [55.66, 67.06], with 61.91%, 57.62% and 64.84% by seed. With at most 128 tokens it is 61.72% [56.45, 66.73]. All nine combinations of Released and Reversed seeds exceed 57%. For the 222 pairs where neither generation is near the cap, matched prefixes give 54.73% [45.52, 63.76]. Repeated 4- and 16-token spans differ by less than a point with intervals including zero. The 16.15% rate of switching strict grades under opposite histories is close to the 15.10% and 15.36% rates between seeds within the same histories. A change in a particular grade alone is weak evidence of a specific effect.

Re-reading the original answers, all 14,580 retokenizations match the fitted input after clipping. Among the 7,290 tied pairs the Released answer is **5.72 tokens shorter** in the source and **8.44 tokens shorter** as trained. All three fitted samples have virtually identical means. The greedy texts shift in the opposite direction across all nine seed combinations. **This does not identify length as the cause.** In 479 pairs, exactly one answer lost its terminal marker. Released credits the intact end in 210, Reversed in 269. The net −59 end labels persists in all three fits. There are also 29 responses with an interior end token. A causal experiment can vary which set of labels changes and test the effect on actual stopping and held-out wins independently.

#### New outputs on two independent prompt banks

[Protocol](prereg/v4_anonymous_generation.md) · [Prompt lock](results/v4/hidden/generation_lock.json) · [Text direction lock](results/v4/free/lexical_directions.json)

The other 285 IFEval prompts and the 796 enrolled AlpacaEval instructions have zero normalized overlap with each other or with H4 training prompts. One AlpacaEval prompt occurs on the H4 test set. Generation uses a 1,024-token cap and records actual stopping markers. Primary text comparison uses the frozen subword vector on matched excerpts up to 128 tokens with no re-appended EOS. All prompt headers, stop sets, renderers and batches are frozen for Zephyr SFT, Qwen3-8B and OLMo 3 7B. Assets can be rebuilt with `python3 -m v4.uf_free_data` and `python3 -m v4.free_weights`.

`write-archive` gives six jobs under the original DPO fits. `write-control` adds six more. `write-modern` and `write-bridge` use freshly trained adapters only when present. In a new CPU job run `python3 -m v4.report_free zs --n 1 --check` after the first two archive outputs and `--n 3 --check` after the six core outputs. Use `--controls` only after their outputs exist. Substitute `qwen3` and `o37` for the modern natural treatments. Use `--mode bridge --rules 1` for a single contrast in the controlled study or omit `--rules` for the whole set. Report every reader × task separately. No model or decoding setting has been selected on these responses.

#### A small factorial to separate endings from the rest of the credit rule

[Plan](prereg/v4_terminal.md) · [Assignment](src/v4/uf_terminal.py) · [Analysis](src/v4/report_terminal.py)

The two new natural fits change all ties together. Two companion fits per seed cross orientation on ties where exactly one ending remains with orientation on every other tie. `order-end` exposes these GPU jobs after each common reference. `write-end` uses the saved adapters to generate the same 1,081 prompts. Run `python3 -m v4.report_terminal qwen3 --n 1 --check` in a separate CPU job after all four rewards, add `--text` after generation, repeat for OLMo, then use `--n 3`. The two averaged effects must sum exactly to the full change. Attribution to an end token itself requires a further intervention. This test attributes an effect only to the **pairs** with an unmatched ending.

**ICE status, 16:08 UTC.** Last Slurm record still at 10:35:35 UTC. Queue queries terminate with the backup in standby. The active and pending counts in accounting are stale. The externally scored policies, new fits and new generation groups are prepared, not submitted. The project suite passes 181 tests and the small network check covers both modern architectures, training and actual batched generation.

### A reference-independent check

[Plan](prereg/v4_reference_curve.md) · [Full curve](results/v4/hidden/thresholds.json) · [Analysis](src/v4/reference_curve.py)

A shared threshold moves the decision boundary but cancels in the change in log odds. On 1,687 exact strict pairs, the earlier answer gains log odds in **64.12%** [62.04, 66.15] of prompt × paired-fit observations. It gains on 63.79% where it is better rated and 64.48% where it is worse rated. The median signed change is +3.86 nats. The rate is 74.65% for wide versus 58.09% for small differences in training exposure, 69.77% under the strongest text and overlap filters, and 62.93% after normalizing each score by its own length. Across all nine Released versus Reversed seed combinations it ranges from 60.52% to 64.85%. Tied test pairs give 67.28% [62.35, 71.98].

Changing the threshold matters for actual wins. The strict shift toward the earlier response is +0.73 points for raw sequence likelihood and +4.43 points for implicit DPO reward. At reference coefficients 0.90 and 1.10 the changes are +5.71 and +3.20 points. All 201 thresholds from zero to two are reported. No new coefficient is proposed. These checks answer different questions from the prior, failed joint gate on tied pairs.

### The collector's order is recoverable from a treatment contrast

[Protocol and qualifications](prereg/v4_source_recovery.md) · [Estimates](results/v4/hidden/source_rank.json) · [Reconstruction](src/v4/uf_recover_rank.py)

For 16 generators with at least 30 strict appearances each, use 1,683 held-out strict comparisons. Fit a score per anonymous source so the difference between two source scores approximates how the two fitted policies change the log odds of their answers. The regression receives two opaque IDs and a signed difference. Changing the presentation of either pair leaves the fit unchanged. We know which intervention is Released. We do not use generator names, scores, slots or training exposure for fitting. The investigators already knew the collection convention. All comparisons here are exploratory.

| Data for the regression | Correct pairwise order against training credit, of 120 |
|---|---:|
| Released minus Reversed, three fits | **112** [104, 114] |
| Withhold each head-to-head comparison from the regression | **112** |
| Individual paired fits | 111, 109, 109 |
| Only the sign of the change | 111 |
| Unclipped, lengths within 25%, no prior prompt or detected names | 104 |
| Per-token mean change | 79 |
| Released minus Soft, Soft minus Reversed | 111, 109 |
| Random minus Soft | 46 |
| Released, Reversed, Random and Soft each minus their SFT reference | 60, 51, 56, 55 |
| Public Zephyr-7B-beta minus SFT | 52 |
| Strict preference label, log token length | 61, 52 |

The full fit agrees with 113/120 alphabetical relations. All 10,000 resampled graphs are connected. Excluding each edge still predicts the raw collector's actual order on 94.0% of comparisons but the sign of the change on just 66.8%. Held-comparison predictions reduce mean squared error by 21.9% versus zero. The regularity concerns **group means**. Including Pythia with only four strict appearances leaves 112 correct relations over 136, missing every comparison involving that source. This failure and the weak reconstruction from single-model scores belong in the main paper. Withholding from the regression is much weaker than withholding the generator pair from DPO. Only the separate [controlled design](prereg/v4_hidden_order.md) can support the latter statement.

**Transfer test.** The [new protocol](prereg/v4_external_rank.md) fixes 9 Arena and 11 AlpacaEval generators and an independent prompt bootstrap. It also transfers the H4 coefficients before refitting. Run `python3 -m v4.report_external_rank zs --n 3` after the original check files, then add `--controls` if available. Repeat for `qwen3` and `o37` after their natural panels. Use `--check` there for new receipts. This test requires no additional GPU jobs beyond the anonymous response scores.

### First standalone draft of the preference-data result

[Preference Tuning Can Transmit an Order the Model Never Sees](paper/implicit/implicit.pdf) · [Audit and reading guide](paper/implicit/README.md) · [Twelve aggregate inputs and nineteen generated exhibits](paper/implicit/evidence.json)

The draft separates a previously failed likelihood test, the subsequent strict preference analysis, generator rank reconstruction and generation. The training intervention applies to 7,290 pairs before trimming. Only the audit of the first-maximum convention uses the 7,185 unambiguous cases. Recomputing the order using only those 7,185 gives the same ranking. Of the 546 strict decisions that switch, 385 move toward the earlier answer and 161 move away, but 270 move toward the higher score and 276 away. We can explain that difference on one slide. The same arithmetic is independently checked in the paper build. Signed changes are meaningful even though the released direction gives more similar accuracies across the two strata.

This candidate has a bigger scope than the [matched writers](paper/credit/credit.pdf), which still have better model and benchmark coverage. Its main risk is reliance on one retrospective training family and one source collection. The references, data and presentation are separate from the [upgrade decision study](paper/v4/allocation.pdf). Keep the modern model and external comparisons at high priority. The main text has eight pages, followed by references and supporting evidence, 18 pages in total. The build passes numerical and exhibit checks and reports no TeX or bibliography warnings.

### Can training counts predict the size of the change?

[Pre-outcome protocol](prereg/v4_credit_flow.md) · [Graphs](results/v4/hidden/graphs.json) · [Predictions](results/v4/hidden/graph_forecast.json) · [Retrospective test](results/v4/hidden/graph_test/zs_archive_3.json) · [Model](src/tiebench/credit_graph.py) · [Scoring](src/v4/report_graph.py)

Recover 52,494 strict and 7,185 tied training comparisons with unique, verified sources. Reconstruct the different last-batch omissions. Fit a simple comparison model with one free score per generator, in DPO logit units, assuming an answer perfectly identifies its generator. We can invert this model exactly to infer the signed number of training tie wins from two optimal fits and the unlabeled graph. Plugging neural source scores into this formula loses three rank relations (109 of 120) and the sum of absolute errors amounts to 29.3% of tie appearances. The inversion helps explain what the learner can retain. It gives a poor estimate of how strongly this happens in the actual fits.

A forward prediction is harder. Predict the mean change on **each** held-out generator pair using only training counts. On 1,683 strict comparisons, weighted mean absolute error in logit units is 0.262 for a fixed zero forecast, 0.194 for relative credit, 0.185 for credit per training appearance, **0.157 for the logistic equation linearized at zero** and 0.284 for the nonlinear fit. The full model overshoots. On the 266 distinct test ties with the same 16 sources the corresponding errors are 0.354, 0.294, 0.305, **0.287**, 0.367. The simpler model gets the sign of 89.1% of strict pair means by comparison weight and reduces squared error by 63.9%. At individual question level its absolute error is 0.429 versus 0.456 for zero. This is a group-level regularity. All H4 outcomes are retrospective. The bootstrap of an absolute error can differ materially from the original statistic when estimating many small pair means, so a percentile interval here should be read with care.

The post-hoc scale estimated for the nonlinear model is 0.492. All unscaled and calibrated variants are frozen for the modern and external tests. Use `python3 -m v4.report_graph zs natural` after the external score checks, and `python3 -m v4.report_graph qwen3 natural` and `o37 natural` after the paired fits are checked. Use `--n 1` for an interim look. Controlled rules 1, 1–7 and 8–10 use `one`, `bridge` and `unseen` instead of `natural`. The last one also requires the separate priority-forecast results. Do not revise earlier criteria to accommodate a new predictor.

At 16:49 UTC Slurm still directs full queue queries to a standby controller. The project tests pass 202 of 202. No transfer outcomes have been seen.

## A version check changes the interpretation of a public checkpoint

[Protocol](prereg/v4_version_check.md) · [Snapshots](results/v4/history/files.json) · [Weight hashes](results/v4/history/weights.json) · [Overlap and sampler replay](results/v4/history/overlap.json) · [Score differences](results/v4/history/policy.json) · [Composition checks](results/v4/history/balance.json)

The October 24 and 27, 2023 releases of H4 UltraFeedback bracket the public checkpoint. The public [Zephyr-7B-beta](https://huggingface.co/HuggingFaceH4/zephyr-7b-beta) and [SFT reference](https://huggingface.co/HuggingFaceH4/mistral-7b-sft-beta) on disk match all eight and two original weight files respectively. Five tokenizer files are identical between the two. Our audit is at the level of **files**. We lack the training manifest for the public model.

- Of 2,000 unique current test prompts, 1,761 appear verbatim in October training, 1,701 with the same preferred answer, 564 with the entire ordered response pair (563 even at the same scores). Eight exact pairs reverse. The old test file contains 239 of today's test prompts. The revised training file shares zero exact prompts and two after whitespace normalization with its own test set. Two prompts in the original test occur verbatim in the original training file.
- The [old builder](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/blob/292c16329d921287c4166934cac1a6ad1e13a6c5/create_dataset.py) resets the seed inside the per-question sampler. For four unique responses the negative is slot three if the winner is slot one, and slot one otherwise. Replay reproduces **60,476/60,476** unambiguously matched training choices and 1,938/1,938 original test choices. All 3,811 unambiguous training ties compare slot one against slot three. Including repeated answer strings, the reconstruction matches both texts and scores on 61,908/61,966 training rows, with 58 ambiguous original prompts. The same slot rule agrees with 20,033/59,681 unambiguous comparisons after the rebuild. The [new builder](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/blob/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/create_dataset.py) moves the seed, revises scores and filters the data.
- The distinction matters when interpreting the public model's apparent tendency to choose earlier answers. Count whether the **log odds relative to SFT** favor the current winner (earlier of two maxima on the reconstructed set). This measures a score shift. It does not count generated choices. Rows are disjoint within each panel. The third panel reuses prompts from the other two. Intervals in the first three columns of estimates use 10,000 prompt bootstrap draws conditional on the models.

| Panel | October train match | Absent | Gap in points [95% interval] | Corpus standardized | Adjusted including generators |
|---|---:|---:|---:|---:|---:|
| Distributed strict | 90.14% of 1,516 | 71.70% of 212 | +18.44 [12.25, 24.70] | +17.6 | +20.2 [14.0, 26.3] |
| Distributed tie | 80.74% of 244 | 42.31% of 26 | +38.43 [18.95, 58.48] | +21.1 | +25.0 [−1.1, 51.0] |
| Reconstructed tie | 79.37% of 504 | 37.93% of 58 | +41.43 [28.37, 54.30] | +39.5 | +38.1 [23.2, 52.9] |

The groups have different proportions of Evol-Instruct, FLAN and the other three corpora. Standardization compares groups within corpus, weighting by its share of matched prompts. The descriptive linear model adds log prompt length, top score, gap, squared gap, fine score gap, both lengths and log lengths, clipping, slot pair and side-specific generator indicators with HC3 intervals. These checks use 1,718 strict, 270 distributed ties and 562 reconstructed ties linked to a raw file. A few sparse cells have high leverage. In the reconstructed set, all five within-corpus gaps point the same way. Restriction to 491 uniquely attributed, unclipped pairs with no normalized current training match leaves +39.9 [24.3, 55.4]. The adjusted public gap minus the corresponding gap for our current Released fits is +37.8 [22.8, 52.7]. Public and controlled fits have different optimization, training and filtering histories. These comparisons identify no causal effect of historical overlap.

Of 519 distinct strict pairs identical in direction to the October training file, the public score favors the revised winner on 98.07%. On all eight with reversed direction it favors the older winner. All eight had an answer with score 10 revised to 1. This score bug was [previously identified by Argilla](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences). Eight is too small to stand on its own. Across the two training files there are 229 further opposite pairs, 225 strict in both versions. Those outcomes are unscored as of this note.

**Paper decision.** Discard the public model's aggregate win rate as evidence for out-of-sample transmission. Use this as a versioning caution and keep the causal comparison between our own readers on the revised split. The initially planned joint criterion remains unmet. A public model's file provenance and the visibility of training priority in new, controlled comparisons answer different questions.

**Reproduction.** In the research environment, run `python3 -m v4.uf_revision fetch`, then `weights` and `audit` in place of `fetch`. With the original E1.5 scores and v4 token lengths and joins, use `python3 -m v4.report_revision_history` followed by `python3 -m v4.report_revision_balance`. The latter verifies public token lengths from the independent mean scores and checks all five tokenizer files between the two models. No individual text is posted.

## The negative sampler matters even when the winning text never changes

[Locked plan](prereg/v4_negative_credit.md) · [Aggregate panel](results/v4/history/negative_panel.json) · [Sampler comparisons](src/tiebench/alternatives.py) · [Freeze](src/v4/uf_negative.py) · [Inference](src/v4/negative_score.py) · [Paired estimate](src/v4/report_negative.py)

For the 60,320 historical training quartets with all four answer strings distinct and the exact grades verified, change only how the losing answer is drawn. Average over the three possibilities exactly. The total variation distance (TV) between the observed generator distribution of negatives and the uniform-within-list expectation is **0.301**. The corresponding calculation for a uniform choice of winner among maxima gives 0.086. Restricting the negative draw to alternatives matching the recorded negative grade still moves the distribution by 0.078 from the original. The corpus mixes more than 17,000 lists with multiple top grades and 19,441 where the negative ties at least one other option below the maximum. The latter count concerns the negative actually selected. The two events can overlap.

| File | Rule for the negative | Alpaca-7B share | WizardLM-7B share | Ties with winner | Mean score | Mean characters |
|---|---|---:|---:|---:|---:|---:|
| Oct, 60,320 | Recorded | 22.25% | 0.12% | 6.31% | 5.760 | 990 |
| Oct | Uniform | 7.42% | 7.81% | 12.01% | 6.039 | 1,147 |
| Revised, 59,514 | Recorded | 7.63% | 7.93% | 12.06% | 5.953 | 1,145 |
| Revised | Uniform | 7.50% | 7.83% | 12.22% | 5.963 | 1,148 |
| Revised | Replay historical sampler | 22.49% | 0.13% | 6.39% | 5.670 | 988 |

The TV is 0.006 on the revised file. Applying the old negative rule to these same corrected lists gives 0.305. In the old procedure an answer can be rejected only in slots 1 and 3 (one-based). List order nearly follows generator name. [The original paper](https://arxiv.org/pdf/2310.16944) describes a random alternative and reports overfitting in Fig. 3. We distinguish the implementation in a specific public file from the training history of any individual model.

**New empirical question.** Can a score identify which of two equally rated losers was rejected when the winning answer is unchanged? The pair being scored contains no training winner. We find 6,961 prompts with exactly this structure in the two training releases. Of these, 6,954 occur in all three controlled fits. Another 186, 208 and 19 meet the same criteria in the other combinations of training and test splits. We also enrolled 229 exact preference reversals and 1,978 historical test pairs. This is a planned study of historical exposure. The asymmetry between regimes prevents a causal reading. A clean test of generalization needs controlled negative interventions and disjoint prompts.

The private bank is ready (26,171 distinct continuations, 12,359 prompts, 3,493 continuations clipped, plus 540 anchor checks). All model paths validated. Use `python3 jobs/v4_catalog.py negative`, then `python3 -m v4.report_negative --n 1 --check` in an independent CPU allocation after both policies and the first Released seed. Use `--n 3` after all primary runs. Optional `negative-control` and `--controls` include all remaining adaptations. The 215 project tests pass. **No policy outcomes on these new panels yet.** Slurm's standby rejected another query at 17:10:58 UTC.

## Can a comparison teach a preference when its winning answer cannot change?

[Protocol](prereg/v4_two_channels.md) · [Assignments and forecasts frozen in d142a2d](results/v4/channels/enrollment.json) · [Graph and matching](src/tiebench/pair_choice.py) · [Loss](src/v4/channel_fit.py) · [Readout](src/v4/report_channels.py)

The public split audit suggested an intervention on the other half of a DPO pair. Take a winner and two equally rated losers. Compare the winner to only one of them. Change which loss gets weight while evaluating all three answers in both arms. At initialization the gradient difference equals half the gradient contrast from directly comparing the two losers in opposite directions. The winner's term cancels. Away from the reference this equality can fail, with an explicit remainder. The [small numerical check](tests/smoke_v4_channels.py) verifies the gradient identity and different adapted weights from three matched optimizer updates in tiny random Qwen3 and OLMo 3 decoders on CPU. This verifies the implementation, with no claim yet about learned behavior in real models.

1. **UltraFeedback.** Of 6,954 matched prompts 6,861 survive our filters. Train on 2,048 exchanges of the negative, 2,048 direct top ties and 12,288 fixed strict pairs. The first paired contrast keeps all 16,384 winning texts identical. The old negative precedes the revised negative on 1,758 of 2,048 prompts. The graph predicts aligned shifts for the two treatments on 1,479 of 1,687 strict H4 pairs and opposing shifts on 208. The two external tests are Arena and AlpacaEval.
2. **Chatbot Arena human votes.** Among 5,381 eligible ties we find a flow of 512 matched pairs, retaining 128 ties per test generator. Each optimizer update credits the same outside model and the same presentation slot equally often across arms. Add 15,360 fixed human preferences and exclude every direct training comparison between the eight test generators. The two cross-dataset tests contain 510 strict H4 comparisons and 22,288 comparisons on 796 AlpacaEval prompts. There are also 5,610 within-Arena comparisons on 5,419 held-out prompts and 113 H4 test ties. This is a constructed orientation of an actual vote class.

The two training sets exclude all 8,391 normalized evaluation prompt keys. Plans, graph directions and unscaled magnitudes were committed before any model response. The same three seeds are used in Qwen3-8B and OLMo 3 7B, conditional on scheduler access. Each direction has an explicit four-panel criterion using 98.75% intervals.

### Launch and verify

1. `python3 jobs/v4_catalog.py channel-inputs` for the two training data jobs, then `channel-base` for common reference likelihoods. Validate with `python3 -m v4.channel_checks qwen3` in a separate CPU job. Use `o37` for OLMo.
2. `python3 jobs/v4_catalog.py channel` once the reference jobs finish. For each reader and seed, `h4 pp` and `h4 pm` keep all the winners fixed. `votes p` and `votes m` are matched human comparisons. Use `channel-factorial` to add the other two H4 cells. `channel-soft` supplies neutral controls.
3. On a CPU allocation run `python3 -m v4.report_channels h4 qwen3 --n 1 --check` after a pair. Replace `h4` by `votes` for Arena. Use `--n 3` for all seeds and repeat with `o37`. Use `--mode corners` for four H4 cells and `--mode full` after adding controls. Run `python3 -m v4.report_channels h4 combine` and the corresponding `votes` command with the matching mode only when both readers have three complete paired seeds.
4. At 17:31 UTC ICE still routed the query to a standby controller. The two full-scale training experiments are prepared and awaiting the scheduler. No job IDs have been issued for them.

## What a single fitted evaluator can and cannot undo

[Design](prereg/v4_counterfactual_score.md) · [Intervention](src/tiebench/neutral.py) · [Analysis](src/v4/counterfactual_score.py) · [Archive test](results/v4/neutral/archive_3.json)

Use only the training comparison graph, the source keys and the score from a single Released fit. Subtract half the linear forecast of the change between extreme policies to estimate the score a half-label fit would have given. The actual Soft fit is a target for evaluation. This is retrospective on H4. The linear forecast was the best performer on earlier analyses of this sample.

| Released versus Soft on 1,687 strict pairs | Before | After | Change [95% interval] |
|---|---:|---:|---:|
| Mean absolute logit error | 0.3554 | 0.3409 | −0.0145 [−0.0224, −0.0067] |
| Different decisions | 6.64% | 7.23% | +0.59 pp [−0.47, 1.62] |
| Signed excess wins for forecast beneficiary | +2.09 pp | −2.49 pp | −4.58 pp [−5.51, −3.71] |
| Agreement with grade | 77.46% | 76.70% | −0.75 pp [−1.76, 0.24] |

The adjustment changed 232 of 5,061 paired prompt-by-fit choices. Of these it corrected 101 relative to Soft, introducing 131 new disagreements. The effect on logit error replicates in the other direction (0.3544 to 0.3415 from Reversed). Neither direction shows reliable decision repair. The smaller tied panel shows no clear improvement in either measure.

A prespecified sensitivity at half the correction has a cautionary result. With both signs adjusted, excess wins for the predicted beneficiaries across Released and Reversed go from +4.54 to +0.04 points. Their **individual disagreements** go from 10.79% to 10.31%. A close-to-zero signed difference can coexist with many different choices. Comparisons of independently trained policies also reflect fitting variability. The unadjusted Random and Soft fits disagree on 5.87% of strict choices. The comparison does not attribute the entire remainder to training convention.

Use `python3 -m v4.counterfactual_score archive` to reproduce the archive. Replace `archive` with `external`, `qwen3` or `o37` after the corresponding Released, Reversed and Soft scores are checked. Use `combine` only after both modern readers have three seeds. Keep the unscaled primary rule unchanged.

## An exact limit on source-specific score correction

[Protocol](prereg/v4_offset_limit.md) · [Interval calculation](src/tiebench/offsets.py) · [Test](src/v4/report_offsets.py) · [Finite-bank certificates](results/v4/neutral/offset_archive_3.json)

For each source pair let a hypothetical auditor see every evaluation outcome and choose any offset. Even inconsistent choices around a cycle are allowed. Orient each comparison consistently within that pair. For the extreme arms with margins $x,y$ allow any offset $a$ that brings $x-a$ and $y+a$ to the same sign. This keeps their mean fixed. Count exact ties as successes for the auditor. Each comparison permits a closed interval with endpoints $x$ and $-y$. In each disjoint family of intervals at most one comparison can succeed. A partition into the smallest number of such families, together with a point hitting that many intervals, gives matching lower and upper bounds. Both certificates check on the stored integer scores. For a target decision, an allowable offset is instead a half-line. We also check every pair of length-three vectors with entries in {−1,0,1} by direct search.

| Strict H4 comparisons | Original discrepancies | Best scalar multiplying the training forecast | Best offset per pair and seed | Same offset per pair across seeds |
|---|---:|---:|---:|---:|
| Reconcile Released and Reversed with opposite changes | 546 | 506 | **274** | 351 |
| Reproduce Soft from Released | 336 | 309 | 146 | 208 |
| Reproduce Soft from Reversed | 354 | 330 | 159 | 219 |
| Reproduce Soft from Random | 297 | 285 | 123 | 183 |

The unit is one of 5,061 comparisons across three paired seeds. Each optimization sees all outcomes, so these are optimistic limits. The first row certifies 235 disjoint pairs of intervals, 15 disjoint triples, and three disjoint quadruples among separate families, for $235+2(15)+3(3)=274$ unavoidable disagreements in total. Per-seed optima are 87, 92, 95. Allowing ambiguity of 0.05 logit units still leaves a lower bound of 197. This does not identify 274 particular irreparable prompts.

Fitting variability matters. Comparing different seeds of **the same** Released rule gives 408 original disagreements and a minimum of 217. Do not attribute the whole bound to the convention. On the 1,364 strict prompts for which each extreme arm makes a stable choice across its three seeds, the arms consistently disagree on 42. Even fitting the two seed-mean scores for these prompts in isolation leaves at least 17. The corresponding stable disagreement between Random and Soft occurs on only one of 1,384 stable prompts, for a different comparison with its own selection effects.

Reproduce with `python3 -m v4.report_offsets archive`. Use `external`, `qwen3` and `o37` on the same checked scores as the correction test. The certificate applies to arbitrary fixed source-pair thresholds. It says nothing about text-dependent corrections or free generation.

## When both orders are available

[Analysis plan](prereg/v4_visible_limit.md) · [Stored scores](results/program/1232/all.json) · [Exact calculations](src/tiebench/display.py) · [Results](results/v4/visible/limits.json)

[Study 1232](notes/1232_pre.md) makes a complementary test possible using only tracked files. It trains **new** aggregators on 1,024 public lists from either UltraFeedback or PRM800K. In paired microbatches the same winning texts appear equally often, assigned to opposite displays. Evaluation ranks two candidates by conditional likelihood with both alternatives visible. One has a strictly higher rating. These are ratings, not guarantees of correctness. Each of Qwen3-8B and OLMo 3 7B has three paired First and Last fits per training source. All eight train × test × reader panels were analyzed previously.

Two-order averaging means taking the mean loss gap across displays then choosing by its sign. Any additive position offset, even one specific to the question and the fit, leaves that mean unchanged. If the two fits have means with opposite signs, such an offset cannot make all four decisions agree. Otherwise centering each pair by its half difference achieves agreement, allowing free choices at zero. This gives an attainable bound and a two-pass rule requiring neither training data nor grades.

| Per-token loss, eight panels | Uncorrected paired decisions | Best constant adjustment | Average both orders |
|---|---:|---:|---:|
| Different choices across First and Last on the same display | 5,337 / 22,632 | 3,999 / 22,632 | 1,404 / 11,316 |
| Different choices across two seeds of First | 3,420 / 22,632 | 3,100 / 22,632 | 1,484 / 11,316 |
| Different choices across two seeds of Last | 2,874 / 22,632 | 2,625 / 22,632 | 1,380 / 11,316 |

The constant is an oracle offset subtracting from one reader's first-position margin and adding to the other's, separately chosen on the full test scores per panel and pair of fits. All methods count a tie favorably. The last column collapses the two displays to one decision per pair. Repeated examples and repeated fits are dependent. The two within-arm rows use all three seed combinations, whereas the first uses paired training seeds.

* Requiring all three seeds within each rule to agree and the rules to disagree, there are 291 differences in 3,772 panels × questions when the higher-rated text appears first, 257 when it appears second, and **42** after averaging. With a 0.001 nat/token tolerance these counts are 202, 176 and 21. With summed losses at zero tolerance they are 284, 291 and 35.
* Accuracy averaged equally over panels improves from 60.90% to 62.39% for First and 59.50% to 62.54% for Last. Fifteen of sixteen panel × rule values rise. The exception is OLMo trained on H4 and evaluated on PRM (First). These numbers compare two-order scoring to uniformly choosing one order. They do not establish an advantage over directly judging the answers.
* Within a single fit, the best constant correction leaves 3,222 out of 3,753 First order conflicts in net count, and 3,708 out of 4,996 Last conflicts. A fully general correction or another scoring pass can do better. Across two histories a single scalar leaves 5,528 out of 6,166 four-decision conflicts. Even using one shared opposite shift per question leaves 3,982. Decoupling those shifts across policies and centering each pair achieves the 1,404 above.

Recompute with `PYTHONPATH=src python3 -m v4.report_display --check`. This verifies all 104 margin digests, raw accuracy and priority statistics, checks the two exact certificates, and compares against the committed report.

## How much of the assignment effect repeats, and what reverses?

[Plan](prereg/v4_replicated_effect.md) · [Cross-seed calculation](src/tiebench/symmetry.py) · [Inputs and analysis](src/v4/report_symmetry.py) · [Reports](results/v4/symmetry/)

On a fixed item and order let $d_i$ be the outcome under the first training policy minus the outcome under the second for paired training seed $i$. Instead of treating a disagreement as a stable policy difference, use the three products $d_1d_2,d_1d_3,d_2d_3$. Under independent paired replications their mean estimates $(E d_i)^2$. It can be negative in a finite sample. This is a squared probability contrast on decisions. **Do not report these as rates or accuracy gains.** An order lottery leaves the average of the two signed effects. Its squared effect plus the squared half difference recovers the total averaged over both orders. The same identity for two binary factors adds the format component and the order × format component. It holds exactly for each seed pair. Each report includes pairwise terms and 10,000 group resamples conditional on the fitted readers.

* On [unconstrained generation](results/v4/symmetry/writers.json), for old-pair disagreements in correctness between proposals, the order term explains 94.9% and 93.5% of the estimated squared contrast for Qwen and OLMo on BIRD, 95.9% and 94.9% on LiveCodeBench, 99.0% and 91.3% on TabMWP. These are First versus Last. Comparing one fit with the other history on the reversed display also reduces the discrepancy in all six panels. This is not automatic from the identity.
* Changing Logged to Redraw is different. On capped TabMWP, only 0.0667 of 0.3893 for Qwen reverses with display. With the full pool the estimated total falls to 0.0187. On old LiveCodeBench conflicts the order component is 0.1174 of 0.1250 for Qwen. The capped comparison warns against treating shuffling as a universal correction.
* On the [conditional index selectors](results/v4/symmetry/index.json) the training convention depends on the product of order and format. That term accounts for 86.8–97.5% of the squared change in choosing the designated solver in all eight three-seed panels. Across every before and after lineup, reversing format on one side makes the two histories closer than reversing order. **Reversing both makes them farther apart than leaving both alone in every panel.** This distinction goes beyond identifying a first-slot bias.
* On [public list scoring](results/v4/symmetry/visible.json) the order component accounts for 78.75% by ratio of unweighted panel means. Simply reversing order on one side makes the estimated squared difference larger in six of eight panels. Averaging margins before deciding instead reduces the mean from 0.1126 to 0.0193. There is detectable residual behavior after averaging, especially with PRM training, despite similar raw disagreement to the across-seed comparison.
* In the [implicit reward](results/v4/symmetry/archive.json) strict panel, 0.1079 mean within-seed squared decision change becomes 0.0364 [0.0283, 0.0449] with paired-seed products. Random versus Soft gives 0.0020 [−0.0012, 0.0051]. The full forecast adjustment reduces the squared logit change from 0.3025 to 0.2336, but raises the estimated decision effect from 0.0364 to 0.0385. At half dose those quantities are 0.2239 and 0.0290. No dose is validated on fresh policies yet.

Verify with `PYTHONPATH=src python3 -m v4.report_symmetry visible --check`, then `writers`, `index` and `archive`. Add `external`, `qwen3` and `o37` when three seeds are available. `external --random` includes the additional neutral control. Claims about averages do not establish that an offset works per question.

## Spending the second scoring pass where it helps

[Batch policy](src/tiebench/second_pass.py) · [Replay](src/v4/report_budget.py) · [Results](results/v4/symmetry/budget.json)

Use the same visible ranking panels. In each batch, score one fair display per question, then rescore the least confident cases in reverse order. Use the two-order mean on selected cases and the first pass elsewhere. Mirror batches are ranked separately. The comparison with uniform random rescoring integrates over that choice. Counts round down in each fold, giving 24.23% extra calls for the nominal 25% budget. Numbers below average the 8 panels × 2 training rules × 3 seeds equally, with 32 hash rotations. Primary per-token scores.

| Policy | Agreement with higher rating (%) | Disagreement with full two-order rule (%) |
|---|---:|---:|
| One display | 60.20 | 20.78 |
| Uniform extra calls, 25% | 60.75 | 15.76 |
| Least confident, 25% | 61.57 | 11.22 |
| Least confident, 50% | 62.11 | 5.14 |
| All displays | 62.46 | 0.00 |
| Median adjustment, one display | 60.53 | 17.97 |
| Median adjustment, least confident 25% | 61.76 | 8.27 |

The raw margin rule needs no calibration. At 25% it beats random rescoring in grade accuracy in each of the sixteen panel × training-rule averages. This pattern was observed after specifying the comparison. No independent testing across these dependent panels. The median correction additionally uses both displays of 32 disjoint calibration pairs per split per reader. This startup cost can consume the savings in a small batch. Replaying scores does not measure latency.

Verify with `PYTHONPATH=src python3 -m v4.report_budget --check`. Both visible replays run with only NumPy and the tracked source files.

## The missing bit in four old choices

[Protocol](prereg/v4_four_choices.md) · [Decoder and bounds](src/tiebench/four_choices.py) · [Pilot and transfer analysis](src/v4/report_four.py) · [Six checked reports](results/v4/four/)

Imagine logging both proposal grades, **every** grade for a reader on each request, how often it selects the primary in each format, and how often it selects that solver at each position. This includes order consistency within format. A 2 × 2 table of binary choices has rows for position, columns for format. Two distinct tables with the same row and column totals must be opposite diagonals. They have the same four reader grades exactly when the proposals have equal grades. Thus a single bit per ambiguous request, such as whether the primary was selected when first in Markdown, is sufficient to reconstruct the whole choice table. If all $r$ questions can independently be queried by a future replacement that toggles just one grade, the $2^r$ possibilities need $r$ bits in the worst case. We verified the characterization by enumeration of all 64 cases and compared bounds to direct enumeration on small banks.

First choose the subset using both trained readers' **old** records. An old match requires agreement on the entire log above, including counts per prompt. The advantage below is the change in all-request accuracy on that subset when upgrading Markdown instead of XML, with the designated solver in the first position. Opposed counts the matched cases where the individual choices differ. Persistent requires all eight post-replacement choices to equal their respective old values when the two readers were opposed and the new proposals differ in grade.

| Task and model | Identical old logs / question–seeds | Opposed | A advantage | B advantage | Persistent |
|---|---:|---:|---:|---:|---:|
| BIRD Qwen | 1,324 / 2,802 | 828 | +4.68 | −3.59 | 81 / 153 |
| BIRD OLMo | 1,594 / 2,802 | 1,577 | +11.64 | −9.94 | 344 / 437 |
| LiveCodeBench Qwen | 347 / 663 | 89 | +1.59 | −1.73 | 4 / 17 |
| LiveCodeBench OLMo | 217 / 663 | 145 | +7.37 | −6.45 | 24 / 32 |
| TabMWP Qwen, one seed | 315 / 350 | 183 | +1.11 | +0.63 | 0 / 4 |
| TabMWP OLMo, one seed | 307 / 350 | 184 | −0.33 | +0.33 | 0 / 6 |

Every opposed table agrees with the collector direction, no reverse examples. On BIRD 409 distinct OLMo questions and 204 Qwen questions show the opposed pattern in all three seeds. With two old failures and a successful replacement, 57 OLMo and 9 Qwen questions also keep the eight new choices in every seed.

For a rule given **only the identical restricted logs** and the same new grades, the two OLMo SQL worlds have opposite advantages. Even randomizing a single allocation incurs at least $11.64(9.94)/(11.64+9.94)=5.36$ points worst-case regret on this subset. Do not apply this bound to the full bank, to a log containing identifiers for every choice, or to a rule that can inspect either history or unmasked questions. The exact-comparison mask depends on both old models. It uses no new answers. The persistence column additionally conditions on new grades.

A much smaller practical fix works for the retained-choice calculation. Given the specified log, recording **one more total per fitted reader** (number of primary selections when first in Markdown) determines how many missing bits are positive. All other joint totals are redundant. Extremizing the retained forecast now just assigns the known number of positive signs to the largest or smallest changes in standalone grades. On the full BIRD bank all 5,579 ambiguous tables across 12 fits point the same way **within each fit**. This one total collapses the sharp intervals to points for every history. LiveCodeBench still has overlapping possibilities, although even the original marginal logs identify the sign of the seed-average retained estimate in all four groups. On TabMWP the extra total also resolves retained effects, yet the actual sign can differ. A sufficient log of prior behavior cannot resolve how the reader changes.

Format swapping on one reader predicts the other reader's new choices with 6.62–16.06% error over the four three-seed task × model comparisons. Just keeping the original choices misses 42.99–90.56%. These use calls to one trained reader on the new proposals. A pure training-priority rule beats the format swap on some comparisons. The `resolve_with_new_log` diagnostic requires the new target log and cannot be used for advance prediction.

Recheck with `PYTHONPATH=src python3 -m v4.report_four pilot bird qwen3 --check` etc. Use `--n 1` for the single-seed TabMWP pilot. Apply `transfer bird` and `transfer spider` for each reader after format parity calls. In transfer, effects use the signed change from the first to second endpoint as recorded, including the Spider downgrade.

## The comparison that survives a strict filter

[Public audit and short reproduction](demo/preference/README.md) · [Original protocol](prereg/v4_lineage.md) · [Independent confirmations](results/v4/history/confirm.json) · [Annotation checks](results/v4/history/annotations.json) · [Source orientation](results/v4/history/orientation.json)

Three distinct issues surfaced. Keep their evidentiary status separate.

* **Unseen alternatives.** In the [cleaned Argilla release](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned) all 60,917 chosen scores strictly exceed the rejected score. In the 53,254 most conservative source matches, 13,760 nevertheless have more than one distinct best answer. In every such case the earliest maximum receives credit. Drawing uniformly from the same maxima would reduce its average share to 47.39%. Changing only this choice moves 7.28% of the marginal generator distribution in total variation across the whole matched panel. Exactly preserving the winner and choosing among equal-score negatives instead moves 0.19%. This is a promising natural separation. A treatment effect still requires training. The [Tülu mean-aspect file](https://huggingface.co/datasets/allenai/tulu-2.5-preference-data) shares the first-maximum pattern in 13,039 of 13,039. The [RLHFlow release](https://huggingface.co/datasets/RLHFlow/UltraFeedback-preference-standard) with more pairs per prompt matches the equal-credit expectation to two decimals in percent. These reuse the same original prompts.
* **Changed boundaries.** The revised H4 and TRL partitions have the same multiset of 63,135 full scored comparisons and no exact prompt overlap within either split. H4 testing after TRL training would reuse 1,964 of 2,000 comparisons, and TRL testing after H4 training would reuse 964 of 1,000. The [AI2 file](https://huggingface.co/datasets/allenai/ultrafeedback_binarized_cleaned) has 60,829 training rows, all identical with scores to a submultiset of the October 24 H4 train snapshot. All 59,279 strictest aligned old quartets reproduce the historical winner and reset sampler. These are properties of linked releases. Do not infer that any named model consumed exactly these data.
* **Score direction.** [The Tülu HelpSteer file](https://huggingface.co/datasets/allenai/tulu-2.5-preference-data/blob/main/README.md) gives `chosen` to the minimum of the documented average in all 8,123 uniquely matched all-distinct [NVIDIA groups](https://huggingface.co/datasets/nvidia/HelpSteer/blob/main/README.md). The rejected side is strictly higher in 7,168, with no reverse cases. The other 955 tie. This agrees across three joins. Using only training to check uniqueness adds one lower case from a prompt crossing source splits. The earlier file and the 9,270 relevant rows of the 259,851-row mixture duplicate the standalone file exactly. Treat this as one observation. The strong directional mismatch can serve as an independent check of what a released checkpoint reflects. It cannot identify a tie effect.

[Predeclared readout study](prereg/v4_head_readout.md) uses the shared Tülu 2 13B SFT comparison and seven Tülu DPO models with named preference collections. [The relevant card](https://huggingface.co/allenai/tulu-v2.5-dpo-13b-helpsteer) points to this split. The first test uses output matrices alone. The second uses complete forward scores. A positive first result would warrant the second, and neither establishes access to a historical training manifest. On HelpSteer2 a separate human vote often resolves an ordinal tie. On PRM800K all 5,027 conservative Tülu matches pair a source `solution` with `found_error`. [The source paper](https://arxiv.org/pdf/2406.09279) motivates these checks.

## Output matrices recover the seven public assignments

**New priority** following [the pre-specified test](prereg/v4_head_readout.md). One matrix per checkpoint and no forward calls. [Public reproduction](demo/preference/README.md) · [Full matrix](results/v4/history/head_readout.json) · [Independent result](results/v4/history/head_confirm.json).

The data files cover HelpSteer, PRM800K, Chatbot Arena 2023 and 2024, HH-RLHF and two UltraFeedback recipes. Compute a signed difference of token counts within a vocabulary frequency bin. Use the [Tülu 2 13B comparison](https://huggingface.co/allenai/tulu-2-13b), and take the norm of the corresponding weighted sum of changes to output rows, divided by the norm of the whole change. The unique best sum over 5,040 assignments links **all seven** files to their [corresponding releases](https://huggingface.co/collections/allenai/tulu-v25-suite-66676520fd578080e126f618). Top two totals 0.074381 and 0.073205. Same assignment for log sums. This is a one-to-one lookup with related datasets, no population p-value. Each file picks its own model, but the UltraFeedback mean checkpoint ranks its own data sixth when allowed to reuse other files. The raw singleton-token variant fails to match globally.

An independent implementation of the matrix calculation and a fresh recount of the full HelpSteer file recover the main sign to within two billionths. With a direction learned from other assignments, all seven designated correlations are positive, 0.082–0.193, all mismatches −0.031 to 0.025. For HelpSteer 0.1846 overall, 0.1791 on strict reversals and 0.1005 for 1,478 dominated choices. Dropping another single calibrator gives 0.180–0.187 overall. Against other checkpoints the full HelpSteer vector reaches at most 0.0107. A 999-draw within-frequency-bin token shuffle never matches the diagonal magnitude. This is *signed* evidence pointing toward the published lower-rated orientation. It cannot identify whether a historical file is byte-identical or whether particular answers became more likely.

The key alternatives now are domain and file composition. Freeze controls on identical text support before opening them. Reserve additional Tülu files and additional model families. Link a selected versus unselected alternative at the same score to the original hidden-order phenomenon. [Direct log probabilities](prereg/v4_direct_public.md) remain separate. None of these observations yet imply a change in free-generation quality.

### 19:29 UTC · Recovered ICE and direct tests of credit

The scheduler resumed at about 19:08. The earlier timeouts during the outage include work that finished and wrote valid outputs. Keep job state separate from result validation. Excluded a node after four immediate GPU initialization failures and resubmitted those jobs. Removed only the four pinned `q257` model weight cache shards installed by v4 job 8022938, after both generations were complete. Reacquire from `env/q257.json` with `python3 jobs/v4_inputs.py q257` under `env/activate.sh` if new questions require them.

* [Three-seed two-task comparison](prereg/v4_dual.md) finished for all 24 histories. First-position SQL vs Python allocation margin over uniform traffic goes from +7.37 to −3.28 pp for Qwen and +9.65 to −8.33 for OLMo when swapping the credit policy. The original slot and conflict diagnostics differ, an important negative for complete observational equivalence. [Predictions](results/v4/allocation_lock.json) committed at `eceee15` before any follow-up. Next use a common replacement and include raw and checked alternatives on source banks, public BIRD, Spider and APPS.
* First public replacement screen on BIRD and Spider, First/Last × both readers, one seed only. The [fixed surrogate](prereg/v4_residual.md) incurs 1.51 and 1.36 pp mean absolute gain error versus 1.82 and 1.51 for the four-cell lookup. A random trial of 32 paired differences averages 5.76 and 4.65. The gap to the simpler lookup is small. All predictions here require old records and graded proposals. Distinguish the finite-population uncertainty guarantee of the corrected trial from the point accuracy of the plug-in forecast.
* [Model and file audit](demo/preference/README.md) now covers all seven full corpora. Of 13,578 identical unordered comparisons shared across the UF files, 2,872 have opposite labels. [Differencing the token projections](results/v4/history/conflict.json) predicts which is which at 61.33%. The longer-text heuristic wins at 67.53%. Within a 10% length band the numbers are 66.80% vs 51.33% (375 pairs). On equally scored selected and unused alternatives the signal drops to about 52–54%, with little signal between two unused answers. The [full-model test](prereg/v4_sibling.md) enrolled 2,859 conflicts plus 10,620 agreements and six same-score panels. Both original Tülu data releases were excluded from sign calibration. All claims about public models are observational.

### 19:59 UTC · What can be traced back to a public preference file?

**Advance the public-preference study. Keep two distinct kinds of evidence separate.** In controlled training we know which label changed. In historical models we see a checkpoint and metadata. The latter can test whether a real model carries a specific, predicted asymmetry. It cannot isolate its cause.

* [External comparison plan](prereg/v4_hidden_external.md) and [three paired fits](results/v4/hidden/external_3s.json). Zephyr SFT + LoRA DPO, with the priority on equal scores reversed. Among anonymous comparisons between sources that could also be linked to a training position, the released direction increases preference for the earlier source by **3.97 pp** on 5,800 Arena comparisons (97.5% interval 2.98 to 5.00) and **4.21 pp** on 43,780 AlpacaEval comparisons (3.65 to 4.77). The latter span only **796** prompts. On the subset of 3,957 Arena comparisons with a decisive human vote, agreement changes from 64.31% to 62.94%. This is an evaluation of fixed candidate pairs by an implicit reward. It is separate from quality of generated answers. The [forecast](results/v4/hidden/graph_test/zs_natural_3.json) based on uncalibrated generator counts loses to zero on both external datasets. Keep the head-to-head against the much simpler training exposure baseline.
* [Alternative rejections](results/v4/history/negative_main_3.json). With exact winning text fixed, compare two rejected answers of equal grade selected by different releases. Among 6,954 shared prompts with distinct rejections, the published Zephyr model gives the historical negative a lower score relative to the SFT starting point on 5,615 (80.74%). Our fits using the revised release give the same direction on 37.98% on average. Difference +42.77 pp [41.53, 44.00]. This is a sharp *in-training* contrast. Choices differ across versions, and model training also differs. Do not use this as a causal comparison. A [weight-only proxy](results/v4/history/zephyr_trace.json) identifies the historical negative just 55.15% of the time, behind a simple lexical baseline. Report these jointly.
* [Ten more public checkpoints](prereg/v4_more.md). In the [held panel](results/v4/history/second.json) the earlier magnitude method gives 7/10 correct in the sum assignment. The separate, predeclared signed method gives 10/10 by independent row **and** column maxima. [Independent arithmetic](results/v4/history/second_independent.json) agrees to within three billionths. The ten include both full and smaller versions of Nectar and Stack Exchange. These are demanding distinctions within one family of fine-tunes. There is no universal match threshold. Next [test the need for calibration](prereg/v4_unnamed.md) with a readout from random tokens fed to the initial model alone.

**Retain the upgrade paper as a separate submission candidate.** The [forecast](results/v4/allocation_lock.json) was recorded before the [transfer test](prereg/v4_crosswork.md). For the same Granite 8B to Mistral 24B change on both tasks, compare upgrading SQL to upgrading Python at half traffic each. On the first seed, the signed gain difference for A and B respectively is +6.46/−4.09 pp on [public BIRD + APPS for Qwen](results/v4/allocation/qwen3_public_bird_ms24_A-B_1s.json), +7.82/−2.82 for [OLMo](results/v4/allocation/o37_public_bird_ms24_A-B_1s.json). On Spider + APPS those figures are +4.18/−7.05 and +5.76/−4.92. All eight directions match. The same APPS responses enter twice, so do not treat them as independent repetitions. After the executable screen both BIRD estimates for B become positive (+0.06, +0.93). Require the three fits and paired intervals before any decision. In a [different experiment](results/v4/crossover/bird_qwen3_1s.json) on the same bank, Qwen First and Last both solve 335 conflict questions unaided. On 79 of these, moving the incorrect alternative to the favored position induces the predicted crossover. On all 79 the wrong output is copied exactly. Check other seeds, clue-free presentations, and independent binary verification before inferring a preference over verified answers.

### 20:36 UTC · Can the fitted model reveal an inverted label?

The new [two-way reconstruction](results/v4/fine/bf16/independent_orientation.json) agrees with the [model comparison](results/v4/public_orientation/public_main.json). For each anonymous response use the change in its total conditional log probability from Tülu 2 SFT to the 13B DPO policy. Count whether the response specified below gained more. Compute the fraction per prompt and take the simple mean. All checkpoints in the [comparison](results/v4/public_orientation/public_prm_overall.json) share the same reference and scoring implementation.

| Fraction favoring… | Prompts | HelpSteer | PRM800K | UltraFeedback overall |
|---|---:|---:|---:|---:|
| Exported winner, lower HelpSteer sum | 7,136 | 95.66% | 57.20% | 37.88% |
| Exported winner, lower on each of four attributes | 1,469 | 98.71% | 69.71% | 39.96% |
| Exported winner, tied sum | 953 | 89.61% | 49.42% | 45.33% |
| Higher sum on HelpSteer validation | 407 | 32.35% | 46.76% | 59.14% |
| Decisive Arena vote | 3,823 | 36.04% | 38.12% | 57.92% |
| Exported winner on PRM800K | 6,870 | 51.43% | 99.16% | 55.82% |

The second row is nested in the first. The last row is a positive control for fitting a different file. Within a 10% length gap, HelpSteer agreement on the first row is still 95.88%, while the validation rate rises to 47.97% on 181 prompts. The PRM model's Arena performance also warrants caution about interpreting low rates as a signature of inversion. The scores measure an implicit reward relative to a stated reference. Training tensors, sampled behavior and the actual reasoning behind collection choices remain unknown.

**Decision.** Pursue a paper about tracing decisions in preference construction into deployed weights, with separate descriptive and interventional claims. The [minimal reproduction](demo/preference/README.md) starts at the file. The [matched trial](prereg/v4_orientation_trial.md) tests the label intervention using Qwen3 and OLMo 3. The [full-context design](prereg/v4_complete_context.md) retains 8,119 of 8,123 training pairs. Retain the short-context pilot, because it tests the sensitivity to truncation. The citation to Ivison et al. for preference data in the trial protocol should refer to [Appendix B](https://arxiv.org/pdf/2406.09279). Preserve the original protocol for chronology.

**Two risk checks.** One of the 24 numerical anchors of the second UltraFeedback model exceeded the original absolute tolerance, 0.3125 versus 0.30. Withhold its contrasts and independently repeat the common panel using [higher precision](prereg/v4_precision.md). [The starting model](results/v4/history/probes/base_outcomes.json) retrieves only five of the second ten files independently from a random-text direction. Test [calibration from other anonymous checkpoints](prereg/v4_unmatched.md) and [controlled sign recovery](prereg/v4_blind_probe.md) before claiming generality.

### 20:54 UTC · Which part of the matching result travels?

The [anonymous experiment](results/v4/history/unmatched.json) gives 17/17 in each direction without supplying any known correspondence. See [the full table](demo/preference/README.md#remove-the-last-known-mapping) for failures of other variants. All 17 come from one model family and were already studied. Use a prospective evaluation on differing model families, details of mixture choice, sizes and tokenizers. Compare signed preference counts with unsigned token exposure. On the public HelpSteer validation checks, the [additional mean-aspect model](results/v4/public_orientation/public_prm_mean_overall.json) scores 58.60%. That observation is on the orientation bank only. Its original separate sibling-bank check failed numerical validation.

The [updated draft](paper/implicit/implicit.pdf) now includes locked external preferences, source ordering, forecasts and new generations. It compiles to 24 pages with the main text, limitations and ethics ending on page eight. All 28 input reports and 30 exhibits pass the local build checks. New questions in [the build guide](paper/implicit/README.md). Keep the likelihood failure and the competitive length-only control.

At about 20:46 both Slurm controllers stopped responding. The last successful queue observation showed 24 GPUs running. The original jobs write independently. Record finished files and controller state separately and revalidate all receipts after scheduler recovery. Submitted 8026948–50 and 8026953 for the four second-seed free-writing graders, 8026952 for the expanded Tülu orientation comparison, 8026966 for one Qwen3 human-tie fit pair and 8027002–04 for additional allocation controls.

### 21:55 UTC · The split persists in two new models

The first Qwen3-8B and OLMo 3 7B comparison under the [natural assignment](prereg/v4_hidden_order.md) has finished. First read from the complete score blocks only, with the exact sorting and file digests checked. Both use seed 143101. Full independent checks and joint inference are pending. Original versus reversed refers to what happens **on training ties**. The rows below are held-out responses with different scores.

| Model | Higher score earlier, 881 | Higher score later, 806 | Combined, 1,687 | Higher training priority wins, Arena | Same, AlpacaEval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | +4.31 | −4.22 | +0.24 | +1.60 | +2.34 |
| OLMo 3 7B | +3.07 | −3.72 | −0.18 | +4.28 | +2.48 |

Units are percentage points. The last two columns are shifts in which anonymous response has higher implicit reward. Neither measures human agreement. The first three columns compare implicit reward accuracy. Require the two remaining seeds, the released versus equal-label baseline and independent checks before updating the manuscript. The original panel had a smaller change in the pooled rate than in either stratum. These two new results make that cancellation the current best opening for a talk.

The [new audit manuscript](paper/trace/trace.pdf) separates a second discovery from that experiment. [On 317 validation prompts](results/v4/lists/tulu_bf16_1.json), picking by the gain in log likelihood from Tülu 2 SFT to the HelpSteer policy scores 10.30, 9.70, 9.32 and 9.08 out of 16 as choices increase from one to four. Shortest gets 9.06 with four. The comparable mean UltraFeedback model gets 10.75. The direction repeats in a [higher-precision comparison](results/v4/fine/fp16/orientation_help.json) of the original pairs at 6,831/7,136 with held-out agreement of 32.10%. Hold the full precision replication and four-way results for independent checks before citing as final.

[RewardBench 2](prereg/v4_rb2.md) supplies an external decision test. The local scorer [matches](results/v4/rb2/parity.json) the published evaluator on synthetic scores. The [cross-family audit](prereg/v4_wide.md) has pinned the ten public mixture files and staged them locally. Evaluate blind matching, calibration, the [additional sign estimate](prereg/v4_unigram.md) and the model with no exact file candidate separately. No outcomes for these new tests yet.

Slurm is still down. Launch the already specified independent checks and new tests on recovery. Preserve all completed blocks. Scheduler run time during downtime can exceed process run time substantially. Do not infer GPU time or failure from queue state alone.

### 22:12 UTC · Can the effect be removed by subtracting a source score?

On Zephyr, the [training-only correction](results/v4/neutral/external_random_3.json) increases disagreement with the half-label policy by 0.98 points on Arena and 1.15 on AlpacaEval. On the strict H4 pairs it decreases absolute error in logits but increases decision disagreement at the point estimate. The [updated draft](paper/implicit/implicit.pdf) now includes a finite bound for equal-and-opposite offsets. Among comparisons stable within each treatment, even optimal per-source-pair corrections leave 151 disagreements on 4,062 Arena pairs (176 before) and 1,154 on 32,666 AlpacaEval pairs (1,289 before). See the [counts](results/v4/neutral/offset_external_random_3.json) and the same-policy checks. This is a limit on a class of adjustments. It cannot establish how much of the effect is training randomness. All 32 input reports and 34 exhibits pass the manuscript checks.

First-seed preview on decisive Arena votes (3,957). Released, equal and reversed OLMo training give 62.32%, 64.14% and 65.05%. Released and equal OLMo have the identical strict aggregate rate 74.63% over 1,687. The Qwen3 comparison gives 65.86% released versus 67.05% reversed. Keep the equal control and wait for remaining seeds and checks.

The new [generation test](prereg/v4_stopping.md) preregisters policies that exchange just the decision to end an answer. The public IFEval and GSM8K banks have 541 and 1,319 prompts, all distinct from the published HelpSteer comparison prompts after case and whitespace normalization. Under the official IFEval definitions 58 prompts impose a lower bound on word or sentence count, 46 an upper bound and 10 both. A small random CPU network passed independent prefix-by-prefix choices, first-stop capture and greedy decoding checks for mixed prompt lengths, padding, multiple stop tokens and empty completions. The remaining 289 project tests passed as well. Full evaluation needs the actual paired fits on ICE.

### 22:27 UTC · Put the replacement decision back into the order intervention

The [new transfer study](prereg/v4_upgrade_returns.md) tests the replacement payoff implied by two patterns of training credit. If the old and new generators keep the same credit status against a rival, the simplest prediction is a common responsiveness multiplied by the difference in standalone utility. If the old and new generators exchange status, it instead depends on how the rival compares to their **midpoint**. The same upgrade could therefore have different returns against two different rivals, even at the same standalone improvement. This is a quantitative hypothesis, not an empirical finding.

The [enrollment](results/v4/upgrade/enrollment.json) kept all 397 AlpacaEval calibration and 398 evaluation prompts, each with eight exact responses, eight recorded comparisons and a common anchor. Two MT-Bench prompts overlap, leaving 78 prompts with seven original responses each. These are automatic grades. The [protocol note](prereg/v4_upgrade_checks.md) records the Vicuna alias mismatch and the sensitivity analysis omitting it. [Upgrade directions](results/v4/upgrade/replacements.json) are frozen on the calibration portion alone, with 28 swaps and 168 triples on AlpacaEval and 21 swaps and 105 triples on MT-Bench. Do not treat triples as independent observations.

Use `return-base` then `return-pair` for the MT-Bench calls. Complete the seven paired fits on both new readers. Use `python3 -m v4.report_upgrade qwen3 freeze --check` and the same for `o37`. Commit both forecast files under `results/v4/upgrade/{qwen3,o37}/frozen.json` before evaluating `alpaca` or `mt` in place of `freeze`. The independent [forecast for new orders](prereg/v4_order_forecast.md) must still be saved before any reserved training. The ten new tests include a second implementation enumerating choices one at a time and an exact case where the two predictions hold. The new grades have not yet been evaluated on the trained policies.

Both Slurm controllers still report down. Running jobs after 20:46 have returned more artifacts even while accounting lists their allocations as running. Count that elapsed time separately from actual execution.

### 22:38 UTC · Five further instruction readers prepared

The [cross-model protocol](prereg/v4_scale_order.md) specifies which comparisons must replicate within each dataset. First pair the released and reversed fits for Qwen3-14B, OLMo 3.1 32B, Mistral Small 24B, Granite 3.3 8B and Phi-4. Establish numerical agreement before interpreting an effect. The five reference models and fits have **no new GPU results yet**. ICE still has no responding Slurm controller.

* On an identical one-sentence test question, the respective prompt lengths were 23, 77, 275, 70 and 18 tokens. Different templates can cause sharply different clipping. The Mistral and Granite templates insert the current date. Fix it to 27 December 2026, the day the design was frozen, on every row. Enable the [corrected Mistral tokenizer split](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84) for Mistral. Two separate tokenizer loads gave the same backend and template hashes and the same lengths on every reader.
* Tiny random versions of the component networks passed the forward and gradient checks, including Granite's output scaling and Phi's fused projections. Those tests do not establish numerical parity at full size. Require receipt and anchor checks against unpadded model forwards on each actual GPU fit.
* Pack once per reader via `python3 -m v4.scale_data READER` with Slurm CPU. Then use `scale-ref`, `scale-pilot`, `scale-repeat` and `scale-mid` in the job catalog. Use `python3 -m v4.report_scale READER --n 1 --check` for the first fit pair. Use `--n 3` on completion. Add `--soft` once all three equal-label controls finish. Keep the training randomness paired, show per-fit results and joint prompt and seed uncertainty, and require all 15 adjusted intervals for a simultaneous claim.

### 22:43 UTC · Public audit with no model dependencies

The [two-file example](demo/order/README.md) now reproduces the Zephyr comparison with no GPU, network or third-party libraries. It also accepts new training choices and paired policy margins as CSV. It stores aggregate sign counts and anonymous interval sweeps with no individual margins or response text. Independent sweep code recovered the same H4 optimum as the disjoint-interval certificates. Ten tests include direct decision searches on 729 small instances and 150 random ones. On the H4 strict panel the 546 disagreements cannot fall below 274 under fixed opposite source-pair shifts, or 286 if initial agreements are protected. These in-sample counts measure policy disagreement. They say nothing about which decisions were correct.

### 22:54 UTC · Does the same choice survive in a reward model and a later policy?

The [published comparison, Table 6](https://arxiv.org/pdf/2406.09279), includes just 9,270 HelpSteer pairs among 259,851. The released [mixture audit](results/v4/history/orientation.json) confirms the same volume and choices. A public reward model trained on a large mixture might still track the lower-rated winners we found in the separate HelpSteer release. Alternatively, the other 96.43% of its comparisons may dominate. To distinguish general liking for short answers from a trace of specific comparisons, compare the winner and rejected answer separately with **unused responses to the very same prompt with the same rating**. Check length and numerical ties in every direction. Compare the analogous likelihoods of the four 13B PPO policies separately. The [frozen hypotheses](prereg/v4_reward.md) require six positive adjusted intervals for a resolved result. There are other differences in optimization and training data. These checkpoint contrasts alone cannot assign cause.

* All eight weights, configs and shard indexes are pinned. Each uses the same SentencePiece vocabulary as the existing 68,233 scored items. Download one verified shard at a time to node-local storage. This matters because the 70B files are 137 GB each. Tiny independent networks loaded in both file formats passed forward checks against native unpadded inference for the estimator head and the language model. No results from any of these eight full-size models have been observed.

* Use the `reward`, `reward-large` and `reward-policy` groups in the catalog. Then run `python3 -m v4.report_reward reward13` on Slurm CPU, repeat for `reward70`, `policy13` and `policy70` and finally run `reward` and `policy` in place of the respective pair names. Keep the paired win rates and the individual score scales visible. The [two-file public example](demo/order/README.md) is a different experiment.

### 22:57 UTC · Separate actual human ties from which negative was sampled

The [predeclared comparison](prereg/v4_two_channels.md) changes 1,024 binary credits from recorded human ties in Chatbot Arena. This binarization is an intervention. It is not an assertion about how the collection itself assigned preference. The eight test generators did not meet in any training pair. They faced outside opponents on other prompts. Each changed orientation preserves the outside opponents' totals and the counts in the two shown positions per update.

The [first Qwen pairing](results/v4/channels/qwen3/votes_main_1.json) shifts reference-adjusted wins 2.288 pp toward the graph prediction on 22,288 AlpacaEval comparisons and 0.980 pp on 510 strict H4 pairs. The first OLMo score preview gives +2.068 and +1.765 pp on the same comparisons. **Provisional.** The preview reads completed score blocks with their configuration and checksums. Paired adapter verification, full resampling and more seeds remain pending. On the separate experiment that holds the winner fixed and changes only the equally rated negative, the new responses are smaller, at +0.528 and +0.443 pp on AlpacaEval and +0.069 and −0.017 pp on Arena, respectively. Prioritize direct credit on natural ties over a general claim about every sampling choice.

Next run `python3 -m v4.report_channels votes o37 --n 1 --check` and repeat for `h4` on both models on Slurm. The report uses the frozen graph for all nonzero contrasts, a wider population than the subset of directly opposed assignments. Do not treat comparison counts as independent prompts.

### 23:04 UTC · Same labeled examples in a different order

The [new sequence experiment](prereg/v4_sequence.md) uses both tie sources and both modern readers. On identical minibatches the two histories have the same complete multiset of prompt, answer and label tuples, even weighted by the step schedule. Each tied comparison receives each of its labels exactly once. The question is whether the most recent choice of label predicts the resulting preference, and whether that persists after an identical third block with equal credit. This connects a concrete issue in preference collection to continual learning. It does not model a self-improving agent.

Reconstructing the first OLMo schedules gave identical input configurations for the four existing fits. They cover 1,942 H4 or 1,024 Arena tie assignments per block. A miniature language model survived an adapter save and trainable reload with matching trainable weight digests before and after another update from a fresh optimizer. Test `sequence-recent` on all eight available first-seed jobs, then `sequence-common` as the paired adapters finish, and `sequence-control` as capacity permits. For each pair use `python3 -m v4.report_sequence recent o37 natural --n 1` with the applicable model and task. Repeat with `common` and all seeds, then `python3 -m v4.report_sequence common combine`. ICE remains unable to schedule new work.

### 23:09 UTC · A source-level explanation is incomplete

[New results](results/v4/neutral/variation_archive.json) · [Derivation and estimates](paper/implicit/correction.tex) · [Analysis plan](prereg/v4_residual_order.md)

A score change that differs across two answers from the same generators could be training noise. Cross-multiplying the three paired Zephyr logit contrasts from different seeds separates the part that repeats, assuming independent training draws with a common mean. The average squared contrast on the 1,687 strict pairs is 0.577 within seeds and 0.303 between seeds. A source offset accounts for 30.2% of the second quantity, and allowing each of the 124 source pairs to have an arbitrary mean shift adds 5.1%. **64.7% remains within pairs**, with the three cross-products giving 65.2%, 61.4% and 67.1%. The fraction remains 66.0% after trimming the longest 5% of pairs and is 40.7% on the much smaller 357-case comparable-length panel. Including the three fixed text predictors leaves 62.7% in the full sample. The control (random minus equal) gives 0.185 within and 0.007 between seeds, small enough that fractions would be misleading.

An independent calculation from archived summed likelihoods used all pairwise products of differences within each source pair instead of centering and least squares. It agreed to within $3\times10^{-16}$ on every panel and seed pairing. These estimates describe continuous changes. They do not identify which component flips a choice. The [paper](paper/implicit/implicit.pdf) now includes the result, assumptions and limitations, with 33 data inputs, 35 generated exhibits, 27 pages and all required sections by page eight. The next runs are `python3 -m v4.response_variation external`, then `qwen3` and `o37` after their three verified natural pairs and equal-credit controls.

### 23:22 UTC · Which *answers* would change?

[Cross-reader plan](prereg/v4_transplant.md) · [Analysis](src/v4/transplant.py) · [Tests](tests/test_v4_transplant.py)

Take two prompts with answers by the same generators. On one prompt the first generator wins under P and loses under N. On another it loses under P and wins under N. Given just the changes for a separate set of Zephyr fits, can we tell which prompt is which? A generator-only predictor gets exactly half. This conditions on the occurrence of a switch.

The **first-seed previews** from rejoined scores follow. Confirmed the score chunk check sums, alignment to the exact prompt order, and all four Zephyr percentages by a second direct count. Official independent verification of the new fits is still pending.

| Reader | Bank | Eligible contrasts | Zephyr | Random vs soft | Shorter by log length | Lexical |
|---|---|---:|---:|---:|---:|---:|
| OLMo 3 | Arena | 14,927 | 71.55 | 46.27 | 75.52 | 76.33 |
| OLMo 3 | AlpacaEval | 82,462 | 71.19 | 47.55 | 71.84 | 70.44 |
| Qwen3 | Arena | 11,583 | 69.78 | 51.27 | 60.27 | 69.41 |
| Qwen3 | AlpacaEval | 65,935 | 71.64 | 46.21 | 68.56 | 67.24 |

Many contrasts can share a switch, pair and prompt. The numbers in the third column are **not** independent observations. OLMo’s AlpacaEval contrast uses just 788 contributing prompts. On strict H4 only 35 and 17 contrasts are available respectively, with Zephyr at 31/35 and 15/17. No opposite switches were available on tied H4. The within-pair cosines between Zephyr and the new fits after projecting away length and vocabulary predictors are +0.19 to +0.28 externally and +0.31 to +0.32 on strict H4.

On OLMo 3, removing half of Zephyr’s paired logit difference worsens disagreement with the actual equal-label fit from 7.21% to 10.98% on Arena and 5.49% to 7.91% on AlpacaEval. In this first trial the linear source adjustment also worsens it to 12.05% and 9.80%. Do not recommend either intervention on that evidence. Run `python3 -m v4.transplant o37 --n 1` after the receipt checks on the cluster, then Qwen3 after equal labels, and `--n 3` on both when all fits are checked. The full analysis resamples prompts and training seeds jointly, and requires success on both readers and both banks.

### 23:27 UTC · The unaided-success result repeats on two SQL transfers

[Intervention and criteria](prereg/v4_crossover.md) · [Independent count](results/v4/crossover/occurrence_sql_2s.json) · [Reconstruction](src/v4/switches_by_question.py)

We have independent grades for assisted and solo responses on BIRD and Spider from two paired seeds for each family. In the original lineup a Qwen3-8B query competes against an OLMo 3 7B query. Among 10,272 task, writer and seed combinations, there are 1,519 where one proposal passes and both writers solve unaided. Of these, **487** show both writers succeeding when the passing answer occupies their own training-favored slot and both failing when the passing answer occupies the other slot. There are **zero** reverse cases. The full-denominator rate is 4.74%. A case is a pattern across six completed outputs, including both orders and the two unaided responses.

| Writer | Public benchmark | Eligible by seed | Positive by seed | Distinct positive questions |
|---|---|---:|---:|---:|
| Qwen3 | BIRD | 335, 349 | 79, 72 | 101 |
| Qwen3 | Spider | 215, 228 | 75, 61 | 92 |
| OLMo 3 | BIRD | 101, 91 | 52, 47 | 74 |
| OLMo 3 | Spider | 111, 89 | 59, 42 | 72 |

Counting a question once across all four writer and seed combinations leaves 284 distinct questions. The histogram of numbers of occurrences is 2,284 never, 135 once, 108 twice, 28 three times, 13 four times. Restrict to both SQL candidates executing, and there are still 244 positives in 648 eligible cases. Use strict execution comparisons throughout, and there are 446 positives in 1,375 eligible cases. Neither check yields a reverse event. Replacing the first solver with Gemma 4 12B gives 473 positives and no reverse among 1,589 eligible cases. There is overlap of 271 events across lineups, so they cannot be added as independent evidence.

This is a **descriptive interim** count. It rechecks the first seed's counts against all four primary reports. The third assisted seed has written generations on both tasks and awaits execution on the cluster. Run all four primary `v4.report_crossover ... --n 3` jobs after grading and then `python3 -m v4.switches_by_question sql --n 3`. Preserve their original database and seed resampling, full denominators, and the planned later-two-seed analysis. No cross-domain confirmation is possible until APPS results have been verified. Do not present frequency on these intentionally opposed histories as an estimate for deployed systems.

### 23:36 UTC · A sign check for frozen output heads

[Plan](prereg/v4_mlp.md) · [Algebra](src/tiebench/adapters.py) · [Experiment](src/v4/mlp_sign.py)

For a centrally symmetric input with second moment $\Sigma$, the mean of a SiLU gate times the corresponding linear unit is exactly $g^\top \Sigma u/2$. This yields a candidate direction from the change to the last down projection of an adapter, even when the unembedding did not change. Symmetry is an assumption for the proxy. The identity does not establish the orientation of an actual checkpoint. The [tests](tests/test_v4_adapters.py) reproduce the mean on paired inputs, show a nonsymmetric counterexample and check the changes with actual dense multiplication, an alternate low-rank factorization and two tiny safetensors models. All eight pass.

Run `python3 -m v4.mlp_sign zs natural --n 3 --controls` and the two new families with `--n 1` (add controls when available). Use `--probe` once the corresponding random-token measurements have been saved. Then `short` and `full` with HelpSteer, `bridge --n 1` after all seven paired adaptations, and `unseen --n 1` only after the projection forecasts have been frozen and those models fit. These are overlapping diagnostics with no additional training. Both ICE controllers remain down.

### 23:44 UTC · Reannotated preference pairs outside the AllenAI family

[Plan and sources](prereg/v4_relabel.md) · [Signed source inventory](demo/preference/hermes.json) · [Alignment](results/v4/relabel/join.json)

The pinned Intel Orca file, the ChatML release used by NeuralHermes, and Argilla’s reannotation match exactly on system message, user question, and both original answers for **12,859 of 12,859 rows**. There are 12,552 distinct user questions. The declared reannotation filter retains 5,922 rows and changes the winner on 1,225 of those. The training cards describe only about 3,200 sample visits. We cannot tell which specific examples were consumed. The associated releases give a separate real-world check on the directional estimator for a frozen unembedding, and their full scores will test relative agreement with the two annotations. Filtering and training conditions confound causal comparisons of these releases.

Use `python3 -m v4.relabel_data audit --fetch` to stage the pinned files. Run `python3 -m v4.relabel_data enroll` on a CPU allocation, then `python3 -m v4.relabel_data check` in a separate one before `python3 -m v4.relabel_weights`. The `relabel` catalog group scores three 7B releases. It verifies all shards on a job-local filesystem and tests unpadded scoring separately on 48 documents. Finish with `python3 -m v4.report_relabel` on a separate CPU allocation. If any fails the numerical check, run all three and the report with `--precision fp32`. No training jobs or model grades for these releases have run yet. The synthetic tests include a small Mistral network with a new load from safetensors and independent cross-entropy calculations, plus template, orientation and resampling checks.

### 23:55 UTC · Two public preference files, the same pair, different labels

[Registered tests](prereg/v4_sibling.md) · [Precision amendment](prereg/v4_precision.md) · [Five-model report](results/v4/fine/fp16/sibling_all.json) · [Separate recount](results/v4/fine/fp16/joint_labels.json)

The two Tülu 2.5 13B UltraFeedback releases use the mean of several aspect ratings (Mean) or a separate overall rating (Overall). Of 13,578 unique overlaps on exact question and unordered answers, 13,479 pairs meet the context and encoding requirements. Of these 2,859 have opposite labels. The model comparison conditions on those public texts throughout.

**Which file chose which answer?** Take the log probability gap between answers in each model, then subtract the Overall gap from the Mean gap. Its sign gives the Mean winner on 2,856 of the 2,859 disagreements (99.90%). This requires no base model. It works on 907/909 when Mean chose the shorter answer, on 1,914/1,915 when it chose the longer answer, and on 35/35 at equal lengths. All 375 comparisons within 10% are correct. The one-layer sign on common support gets 61.37%, favoring longer for Mean gets 67.59%. A positive contrast alone does not establish a disagreement. It also occurs on 79.23% of same-label pairs oriented toward the shared winner.

**Which pairs disagree?** Without the orientations, rank by absolute gap difference. AUROC is 0.97318 (prompt-clustered SE 0.00177), or 0.97341 within matched length-gap strata. The top 1,348 contain 1,330 disagreements against 21.21% prevalence. The original fractional-tenth rule gives 98.66% precision. AUROC is 0.459 and 0.471 for absolute and relative length gaps. Retain the smaller per-token result.

**Which of two equally rated answers made it into the comparison?** We compare the change in log likelihood since SFT on an exported answer and a same-grade omitted alternative. On a negative pair we predict the answer with the smaller change. Unused controls compare two omitted answers, oriented toward the earlier one. The last column keeps only cases where neither option is in the other sibling's file on this prompt. Percentages weight normalized prompts equally.

| File | Decision | Pairs | Own | Other model | PRM | Own, neither used elsewhere |
|---|---|---:|---:|---:|---:|---:|
| Mean | Chosen | 2,042 | 72.28 | 61.12 | 45.40 | 71.95 (221) |
| Mean | Rejected | 2,037 | 70.01 | 50.74 | 50.74 | 69.59 (536) |
| Mean | Neither | 2,040 | 48.43 | 53.73 | 49.26 | 45.34 (461) |
| Overall | Chosen | 2,038 | 80.96 | 54.51 | 48.87 | 81.94 (216) |
| Overall | Rejected | 2,035 | 77.10 | 51.01 | 49.43 | 75.28 (449) |
| Overall | Neither | 2,043 | 48.56 | 45.91 | 50.32 | 46.95 (443) |

**Exploratory joint reconstruction.** Given the shared SFT model, predict each file's winner by its respective policy-minus-reference gap. Without knowing which pairs disagree, both predictions are correct on 13,348/13,479 shared pairs (99.03%, clustered SE 0.085 pp). This includes 2,774/2,859 disagreements and 10,574/10,620 agreements. Raw likelihood alone gives 5,905/13,479. The two decisions differ on 2,809 pairs, 2,774 of them true conflicts. Ordering by the smaller absolute reference-adjusted gap, positive for opposite model decisions and negative otherwise, yields 0.99908 AUROC. This uses a third checkpoint and was designed after observing the registered result. Keep it separate from the original two-model question.

Job 8025988 remains invalid. The uniform full-forward float16 rerun of all five policies passes both sets of checks, including 24 separate FP32 checks per model and panel. The aggregate reconstruction verifies stored hashes, joint signs, chance splits, midranks and all six equal-rating comparisons. Two same-label question pairs and one Mean rejection in the above tables share a normalized question with another observation. Keep individual pairs, group uncertainty after collapsing whitespace and audit exact raw strings separately. Raw rejoin and retokenization are queued for the return of the ICE scheduler.

This is strong evidence of **fit to released label assignments**. All these answers are public, the model cards alone do not prove which records were consumed, and none of these accuracies measure preference quality on unseen prompts. The next high-value tests concern genuinely unpredictable labels, comparison selection from full answer lists, another training family and the consequences for new questions.

## 28 December 2026 UTC

### 00:01 · Remove the assumption that the auditor knows the comparison

[Plan](prereg/v4_fourway.md) · [Enrollment](src/v4/fourway.py) · [Outcomes](src/v4/fourway_stats.py)

The pre-existing index has 42,260 lists fitting the new four-candidate design. Of these, 15,225 have the same winner but different rejections. In 12,632 both rejections are strictly below that winner under both scales. In 484 instances they tie with one another on both measures. These are counts before token eligibility and provide no evidence of model performance.

Check the latent rejection choice, the much harder reconstruction of both roles out of four, and the changes with an empty or incorrect question while preserving answer token identities. Six tests pass, including direct enumeration of all twelve assignments and a deliberate exchange of the two models. A miniature three-question tokenizer test of the full pack and report paths exercised both context controls. Run `python3 -m v4.fourway enroll` on CPU, submit the `fourway` group, then `python3 -m v4.report_fourway` and its `--check`. The two ICE controllers are still unreachable.

### 00:08 · Can an adapter distinguish histories with the same cumulative labels?

[Plan](prereg/v4_rewrites.md) · [Assignment counts and fingerprints](results/v4/rewrites/assignments.json) · [Training](src/v4/rewrites_fit.py) · [Report](src/v4/report_rewrites.py)

Files A and B have independent, balanced preferences on selected questions. A third set of signs C is never used for training. For the three seeds the two training assignments differ on 988, 948 and 932 of the 1,942 H4 tied comparisons. On the 7,164 complete HelpSteer strict comparisons they differ on 3,608, 3,538 and 3,546. All other labels remain fixed. The counts use only the training masks and the salts committed in `7029281`.

The key comparison comes after a second block. AB and BA have the same labeled multiset and sum of nominal learning rates for each preference. Their ordering differs. Measure whether the most recent random preference can be read off and how often actual decisions differ. ABE and BAE then apply the same equal-credit training, which could erase, attenuate or preserve the signal. Use all examples on each task's fixed evaluation support to report held-out agreement separately. The proof, tests, and report check label and visit counts, matched adapter starts and restarts, clustering of multiple answers and mismatched support across seeds. Six isolated tests passed, including a synthetic end-to-end report with a known direction, AUROC and attenuation.

The catalog offers `rewrite-one` then `rewrite-last` and `rewrite-common` on completed predecessor fits. Use `rewrite-replicate` for the remaining first-stage seeds and `rewrite-repeat` for AA and BB. Reports take `python3 -m v4.report_rewrites qwen3 uf last --n 1` and `--check`, with `o37`, `hs`, `one`, `common` and `repeat` as applicable. Use `--n 3` for the three matched seeds. These are ready to submit when Slurm returns.

A test of serializing the reports exposed collisions between hash field names and the filter for raw source code. Renamed the offending keys in the new four-list audit and the unrun scale, sequence, reward and upgrade studies without weakening that filter. The full default test suite reports 358 tests, 7 environment-specific skips, no failures.

### 00:25 · Same rubric comparison on questions outside the two files

[Design and interpretation](prereg/v4_rubric.md) · [Data checks](src/v4/rubric.py) · [Estimator](src/v4/rubric_stats.py)

The indexed source has 1,058 lists with two different unique winners under the two grading rules and 1,331 with one common unique winner, each with no exact prompt match in either published file. On 1,527 lists both files use the prompt but leave out two alternatives that the grading rules order differently. On shared lists where each preferred answer is the unique winner under its rubric, we have 4,641 disagreements with neither winner explicitly rejected by the other file, 2,220 with only Mean rejecting Overall's winner, 2,219 with only Overall rejecting Mean's, and 1,132 with both. In total 174 lists contribute to two panels. These numbers are before raw verification, token eligibility or the near-duplicate checks.

The result that would most change our interpretation is the first of these panels. If these two models both place the different winners first when given all four answers to new questions, they generalize a genuine rubric difference. If their near-perfect contrast disappears, qualify the headline as recovery of the released choices. The full scoring test beats a superficial choice rule only if it clears the locked position, length and two metadata baselines. Six unit tests and a synthetic full tokenizer, packer and scorer check passed. Run `python3 -m v4.rubric enroll` on a CPU allocation, then the `rubric` group (all three models), then `python3 -m v4.report_rubric` and `--check`.

### 00:37 UTC · A model ranking reverses when the split changes

[Audit](src/v4/split_reversal.py) · [Aggregate comparison](results/v4/history/split_reversal.json) · [Two prior analyses](prereg/v4_version_check.md) and [their historical counterpart](prereg/v4_negative_credit.md) · [Revised working paper](paper/trace/trace.pdf)

We combined two completed studies retrospectively. Each test uses its own published labels. Keep prompts that occur once across that version's train and test, require different scores and different answer strings. The last restriction removes ten of 1,728 strict revised rows. The earlier 10.53 point estimate included them. Some even gave nonzero numerical differences when scored separately by the same model. Use the symmetric test for this comparison.

| Test and prompt group | Questions | Public Zephyr | Three revised fits | Public minus fits, points and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| October, all eligible | 1,856 | 74.08 | 85.81 | −11.73 [−13.70, −9.79] |
| Revised, all eligible | 1,718 | 88.13 | 77.51 | +10.61 [8.65, 12.63] |
| October, also in revised training | 1,614 | 74.23 | 87.46 | −13.24 [−15.34, −11.09] |
| Revised, also in October training | 1,509 | 90.32 | 77.65 | +12.68 [10.65, 14.73] |
| October, absent from both training files | 242 | 73.14 | 74.79 | −1.65 [−6.75, 3.44] |
| Revised, absent from both training files | 209 | 72.25 | 76.56 | −4.31 [−10.05, 1.44] |

A win means that an answer gained more log probability relative to the common supervised checkpoint. Each fit separately shows the reversal. Dropping clipped cases, using per-token gains, or using raw response likelihoods preserves the sign of each all-eligible gap. Intervals use the same 10,000 prompt resamples across policies within a test. No seed or training uncertainty is implied. In the raw files, 1,739 of 2,000 October prompts occur in revised training (1,740 rows match, one repeated), and 1,761 revised prompts occur in October training. Of the remaining **eligible** prompts, 201 are shared, with 70 identical ordered pairs, two reversed, 128 retaining just the winner and one other. Whitespace normalization leaves the two exclusion sets unchanged. The 22.34 point change is descriptive. Do not treat the two test sets as independent or claim equivalence after filtering.

The 225 disjoint, opposing training labels further distinguish these checkpoints, with 221 related to a [known scoring problem](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences). All 225 enter the three revised fits. Public agrees with October on 212 and the average revised fit on eight. Association with a historical file cannot recover the optimizer's actual manifest. A stronger follow-up uses randomized inclusion across fits on newer model families.

The working paper now leads with the reference-free contrast of two models on identical answers. It distinguishes recovering label direction, locating disputes, inferring omitted comparisons, sensitivity of test rankings and generalization on different questions. The FP16 rerun replaces the excluded BF16 sibling bank. `bash paper/trace/make.sh check` verified 23 inputs, 22 exhibits, 20 pages total and limitations and ethics on page seven.

### 00:55 UTC · What if the model has to settle for second best?

[Public test](prereg/v4_runner.md) · [Two controlled trials](prereg/v4_fallback.md) · [Assignments](prereg/v4_fallback_salts.json) · [Evaluation](src/v4/fallback_stats.py)

Among the public UltraFeedback conversions linked to two Tülu models, 3,039 questions have the same four strictly ordered grades by rank under both methods and the same exported winner. The negative choices differ even here. Among questions where one file rejects B and the other rejects D in a list A > B > C > D, 360 have Mean rejecting B, and 330 have Overall rejecting B. This is the primary comparison before checking original strings and full-context eligibility. We will test whether the model that learned A > B selects B over C less often and whether its selection suffers when A disappears. Both files omit C.

For a direct comparison, randomized complementary assignments hold both input sequences and each batch's numbers of A > B and A > D labels fixed. A separate intervention detaches the negative, allowing the positive gradient to depend on the margin. Include all-six-edge and winner-only controls separately. The exact paired randomization, gradients, losses, alternative availability, all model roles, tokenizer packing and full summary/reload path passed small synthetic checks. No new trained-model outcomes in this entry. Both Slurm controllers still report down. The last queue query returned a connection failure.

- Use a CPU allocation for `python3 -m v4.runner enroll`. Submit group `runner`, then run `python3 -m v4.report_runner` with and without `--check`.
- Independently on CPUs, `python3 -m v4.fallback_data hs` and the corresponding `uf` command use the full response context under both tokenizers. Submit groups `fall-base`, `fall-pilot`, `fall-main` in that order as the corresponding prerequisites land. `fall-stop`, `fall-list` and `fall-winner` can run after the reference. Example report command after both assignments complete is `python3 -m v4.report_fallback hs qwen3 --n 1`. Repeat with `--n 3`, then `--extra stop list winner` and `--check`. This trial saves digests and scores rather than large optimizer files.

### 01:02 UTC · Can we remove identical pairs and still overstate performance?

[Proposed analysis](prereg/v4_incidence.md) · [Reconstruct the training populations](src/v4/incidence_data.py) · [Estimator](src/v4/incidence_stats.py)

An initial exact lookup against the frozen assignment finds 901 historical strict comparisons that share the preferred answer but have a different alternative in the new strict training file. Of these, 243 were sampled into the 16,384-example natural panel before any of the modern models were trained. The others were eligible but not sampled. Compare these and 513 unchanged pairs (142 sampled). Reconstruct a second sample of strict H4 preferences split on which of two independently chosen subsets included the row, and a separate test of human-voted Arena preferences. The first group is particularly useful because excluding entire identical pairs does not eliminate the shared answer. The controlled fallback trial above tests a different claim about alternate negatives. We have verified the six first-seed adapter sources and auxiliary checks on tiny fixtures. No outcomes yet.

Run `python3 -m v4.incidence_data` once in a CPU allocation, `reuse` and `reuse-rep` for GPUs as the corresponding initial fits complete, then `python3 -m v4.report_incidence qwen3 --n 1` and equivalent checks for OLMo and all seeds, with `--check` for verification.

### 01:11 UTC · Why audit precision can collapse

[Analysis design](prereg/v4_review_budget.md) · [Reanalysis](src/v4/review_budget.py) · [Aggregate](results/v4/fine/fp16/review_budget.json) · [Public tool](demo/preference/REVIEW.md)

We took the two Tülu policies' original FP16 scores, deduplicated comparisons in either orientation, and added every pair from the same-grade omitted-answer panels. This yields 24,963 distinct token pairs under 20,069 normalized prompts. All 11,484 additions are unpaired in at least one file. The added alternatives test a practical problem. Real disagreement of two models can arise with no direct comparative label to recover.

| Review rule | Precision on 13,479 shared | Precision on 24,963 expanded | Expanded recall |
| --- | ---: | ---: | ---: |
| Flag any opposite signs relative to SFT | 98.75% | 43.79% | 97.03% |
| Keep the original 76.88 nat magnitude cutoff | 98.66% | 86.81% | 46.52% |
| Review 1,348 largest policy differences | 98.66% | 87.69% | 41.34% |
| Review 1,348 strongest signed minima relative to SFT | 100.00% | 93.62% | 44.14% |

The binary sign rule adds 3,526 false alarms. Among 4,016 cases where at least one file used neither answer it flags 1,091. At the same absolute budget the reference-based margin retrieves 1,262 reversals. The two-model score finds 1,182. Average precision of the two-model score falls from 0.937 to 0.777. All 2,859 positives are shared between studies. The added negatives are deliberately sampled from a difficult population. These rates do not estimate a base rate for any other file. Even the shared-pair sign rule would have just 74.84% precision at one percent prevalence if both conditional rates were stable.

The standalone Python auditor needs no model dependencies once supplied response scores. The research wrapper has verified every score, AUROC and top-decile precision against an independent calculation and checks its inputs against the five model receipts. The published tests include tied-score, order-invariance, malformed-input and privacy controls. The working paper now gives the stress test and its important negative result space in the main body.

### 01:19 UTC · Deleting the whole comparison is insufficient

[Retrospective checks](src/v4/split_checks.py) · [Revised estimates](results/v4/history/split_current.json) · [Paper](paper/trace/trace.pdf)

On the revised strict test of 1,718 questions we excluded all 519 pairs found in October training and eight more in the reverse orientation. The advantage of the public model remains +8.26 points [5.82, 10.69] over the mean of the three adapters. Of these 1,191 questions, 929 have exactly the same chosen response and a different rejected response. The lead in this group is +12.56 [9.87, 15.25] and persists with strict grades in both files (+12.08 on 883). There are also 53 other repeated questions. The disjoint subset of 209 questions has a gap of −4.31 [−10.05, 1.44]. This is an exposure diagnostic. It does not establish the precise training records used for the public checkpoint.

The computation reuses the verified paired scores and rechecks every full-panel and absent-prompt point estimate. The new bootstrap draw uses another fixed seed, so the last decimal of the interval for the full panel can change. The 20-page PDF passed the 25-source, 23-exhibit check. Use `python3 -m v4.split_checks --both` on a CPU node to apply the same exclusions to the other version and resample the prompt union across tests.

### 01:26 UTC · A test with one release visible

[Protocol](prereg/v4_one_file.md) · [Public scorer](demo/preference/visible.py) · [Evaluation](src/v4/report_one_file.py)

The new test draws a fifth of question clusters in each file independently of whether the other file has a shared comparison. Can the reviewer distinguish two specific events? One is replacement of a preferred response by its previous opponent. The other is rejection of that response against any alternative. Reversals are a small minority of the available pairs. Prior shared-pair results already cover the positives, so the new endpoint is the false-alarm cost of reviewing the real file distribution.

The ranking code and clustered uncertainty checks pass on fixtures. Run `python3 -m v4.one_file enroll` on a CPU node, then the `one-file` group (three FP16 jobs). After all three checks pass run `python3 -m v4.report_one_file` twice with `--check` on the second invocation. The `one-prm` group adds an unrelated reference with `--prm`. No new model scores from this test yet. Slurm is still unreachable on both controllers.

### 01:38 UTC · A test of whether changing opponents can reverse a ranking

[Hypotheses and formulas](prereg/v4_pairing.md) · [Design](src/v4/pairing_design.py) · [Fits](src/v4/pairing_fit.py) · [Analysis](src/v4/pairing_stats.py)

Take A > B > C > D under the grader. Split the questions between two models at random and train each only on B beating C. One test gives each of its training questions A > C and B > D, the other gives those prompts A > B and C > D. Exchange assignments for the other model's training questions. Every test uses all four answers exactly once on each prompt, with identical counts of each rank comparison across tests. Neither test includes B versus C.

For any scalar scorer the difference of the two mean margins on a question is exactly the B versus C margin. The two mean accuracies can remain identical. They differ only to the extent that the model places A or D between B and C, accounting for ties. There is consequently room for both a positive and a useful negative result. We want to know whether the actual **accuracy** ranking can reverse under these controls. The construction uses the exposure split. It does not estimate the prevalence of such pairing in the wild.

Code and hypotheses are frozen. Checks passed over 625 possible integer score orderings with ties, a margin change with no reversal, a constructed reversal, an independent enumeration of test wins, the two-epoch miniature LoRA update and exact train-test exclusion. The full four-panel experiment still awaits a functioning Slurm controller.

1. In the CPU allocation for `v4.fallback_data`, also run `python3 -m v4.pairing_design uf` or `hs` as appropriate. Verify and publish `results/v4/pairing/{uf,hs}/design.json` before any corresponding updates. Reuse each `fall-base` score for both experiments.
2. Request `pairs-pilot` (8 fits) and `pairs-main` (16 more) in the catalog. Keep training assignments fixed across seeds and model families. Scores, identities, assignments and row-level texts stay local.
3. Run `python3 -m v4.report_pairing uf qwen3 --n 1`, verify with `--check` and repeat for both datasets and models. Use `--n 3` for the main analyses. Test the human and machine labels separately. Distinguish the margin identity from an empirical change in accuracy.

### 01:47 UTC · Keep every label and change only opponents

[Protocol](prereg/v4_opponents.md) · [Public tool](demo/preference/OPPONENTS.md) · [Independent reconstruction from graded edges](src/v4/report_opponents.py) · [All six model pairs](results/v4/lists/opponents.json)

Tülu Mean minus Overall changes with opponent assignment even when every answer keeps its winner or loser role. On 118 human-rated HelpSteer lists both matchings preserve the grade pairs as well. Averaged over all assignments the gap is −1.91 points. The exact range at 59 assignments of each type is [−12.71,+8.90]. The two endpoints chosen by BF16 become −11.44 and +6.36 under the independent FP16 pass. The four score-free constructions on this subset all favor Overall. On 105 four-grade lists the two fixed rank rules give gaps of +1.90 and −2.86, with +1.90 and −0.95 in FP16. The four-grade lists lack the stronger grade-pair invariant. The precision check also reverses the small all-crossing gap here. Do not count the precisions as independent evidence.

The script reads only verified scores, exposure-free validation edges and integer arrays. It checks all original strict-pair means and reconstructs each cell via two scoring implementations. The public tool passed exhaustive equivalence tests over integer scores and over every assignment in ten small trials. It returns both optimized bounds and the exact win, tie and loss probabilities under independent random assignment. These are conditional, descriptive sensitivities. Stronger work should test alternative opponent choices that share all difficulty counts on a second benchmark. No need to change the release-audit paper until we know if this scales.

### 02:06 UTC · The same responses can support opposite rankings. A random reassignment rarely moves the leader.

[Protocol](prereg/v4_ppe_matching.md) · [Public replication and limitations](demo/matching/README.md) · [All 468 ranges](results/v4/matching/ppe.json) · [Independent integer check](demo/matching/verify.py)

Reproduced 70 sampled accuracy entries across the five [PPE](https://arxiv.org/abs/2410.14872) tasks. Holding each response's grade, side and exposure count fixed, moving only the incorrect answers in each group of five lets the original runner-up beat the original leader on every benchmark and the equal-task mean. The aggregate margin ranges from −5.86 to +16.05 points. This requires choosing opponents using both evaluated models. Independently rematching within each row gives the original runner-up a chance of 7.72 × 10⁻¹⁴³ of overtaking the leader on the mean. Expected reversals among all 78 contrasts are 1.06. Athene stays first with either length rule, averaging, full crossing and best-of-32. Restrict rankings to the 13 shared scalar models. A Qwen entry on MATH has no corresponding archive member.

The audit passed nine tests and independent reconstruction of all 468 ranges and the exact top-two odds. Optimized and ordinary changes tell very different stories. The next [protocol](prereg/v4_ppe_transfer.md) asks whether any material shift transfers when an evaluator chooses comparisons without the tested models' scores on the benchmark. The Slurm controllers still report DOWN.

### 02:09 UTC · A transfer result with a firm limit

[Fixed test](prereg/v4_ppe_transfer.md) · [How to reproduce](demo/matching/README.md#can-the-effect-transfer) · [All pairs](results/v4/matching/transfer.json)

Five reward models selecting harder versus easier tests reverse 1/28 orderings among the eight others. The leader holds on all five tasks. A separate rule for each pair, trained on their scores on the other four tasks and using only proxy scores on the fifth, moves 72/78 mean gaps in the predicted direction, median 1.64 points (one shuffled control −0.09). The two predictions recover a median 7.03% of the full optimized range. There are 11 reversals across the two sets of tests. All eleven original gaps were smaller than one point and one reversal goes against the intended direction. The IFEval leader's gap over the runner-up moves between −0.55 and +2.38, while the five-task leaders retain the same ordering. Tests share rows and models. These are conditional counts, without independence-based p-values.

All 11 tests, re-scoring, an independent least-squares check for the leading pairs, masking the held-out scores and numerical regeneration passed. The practical question remains how training choices that keep all labels fixed affect a policy's behavior. Keep the audit separate from the release attribution study.

### 02:16 UTC · Can a preference model remember who faced whom?

[Hypotheses](prereg/v4_coupling.md) · [Training](src/v4/coupling_fit.py) · [Statistics](src/v4/coupling_stats.py) · [Verification](src/v4/report_coupling.py)

This reaches beyond detecting a particular rejection. Fix each prompt and every positive and negative answer, including all their tokens and their training order. For X randomly teach A>C and B>D on half the prompts in each step, A>D and B>C on the others. Y receives the complementary pairings. The loss difference has the sign of the product of *within*-winner and *within*-loser margins, with direction as given in the protocol. The mean preference margins are identical by construction and the first gradients agree. A fit that gives the taught coupling lower loss should let us predict a hidden random decision. This is a falsifiable hypothesis even with perfect accuracy between the two classes.

The new runner applies one optimizer step, then restores both model and optimizer states at that point for each continuation on one GPU, checking their digests. In a tiny local model, exchanging the assignments exactly exchanged the final scores of the two branches. Additional tests checked all 625 small score vectors, the loss and mixed derivative at initialization, a planted intervention with 100% pairing recovery and no accuracy change, the exact matched randomization distribution and the null. These checks verify the measurement and code. The full-scale behavior is unknown.

Request `couple-pilot` after `fall-base` (four jobs), then `couple-main` (eight jobs) in parallel with the other cohorts. Each allocation includes both fits. Run `python3 -m v4.report_coupling uf qwen3 --n 1` and again with `--check` outside the training allocation, similarly on the other panels. Use `--n 3` on all four before the joint `python3 -m v4.report_coupling family`. The scripts check the first derivative, physical token order, adapter and moment state, direct decoding, evaluation layout, assignment blocks and full-arm pairing. Slurm still reports both controllers down.


### 02:30 UTC · The two correct writers replicate on new SQL databases

ICE resumed scheduling shortly after 02:17 UTC. The earlier controller interruption makes scheduler accounting an unreliable proxy for successful work. We keep observed charges and distinguish a scheduler exit from generation, grading and report receipts.

[Three-seed public transfer](results/v4/crossover/occurrence_sql_3s.json) gives 665 versus 0 mirror cases across the original SQL lineups. We require two unaided successes, a conflict and the two opposing pairs of assisted outcomes. There are 2,255 trials satisfying the first two conditions out of 15,408 question–family–seed trials on 2,568 public development questions. Of 305 distinct questions with the complete event, 63 occur in both reader families. Both failures copy the wrong SQL on 634 of 665 occurrences. Requiring two executable queries leaves 326 occurrences on 153 questions. Strict grading gives 617 versus 0. With Gemma replacing Qwen we find 663 versus 0 on 295 distinct questions and only 365 cases coincide at the same question, reader and seed across the two lineups. The eligible conflicts themselves can change.

| Original lineup | BIRD | Spider |
|---|---|---|
| Qwen writer, pp over the full bank | [4.28, adjusted interval 2.22 to 7.08](results/v4/crossover/bird_qwen3_3s.json) | [5.58, 2.69 to 8.98](results/v4/crossover/spider_qwen3_3s.json) |
| OLMo writer | [3.15, 1.24 to 5.64](results/v4/crossover/bird_o37_3s.json) | [4.84, 3.14 to 6.54](results/v4/crossover/spider_o37_3s.json) |

The first assisted seed existed before this question was locked. The separate later two seeds are positive even at 99.167% paired coverage in all four cells. All sampling retains the repeated structure. Public development sets already used to compare solvers provide a transfer test with newly graded writers. The [criterion](prereg/v4_crossover.md) for cross-domain confirmation still needs APPS. The stronger claim about knowing a specific proposal is wrong needs the separate verification elicitation. Retrying alone on order disagreement gained 3.38–4.66 pp over random order in both original Qwen histories across these two datasets but cost OLMo 4.51–6.46 pp. The rule estimated from 32 old calls scored worse than returning the screened proposal directly in all eight public settings. We kept these negatives on the main pages of [the revised manuscript](paper/credit/credit.pdf).

### 02:39 UTC · Which correct comparison should a collector keep?

In [the published Tülu models](results/v4/runner/fp16.json), the [runner-up test](prereg/v4_runner.md) passed on 679 strict lists, 356 and 323 per direction. Both files agree on the complete ranking and select A over a loser. When the loser is B instead of D, implicit-reward accuracy on B over the omitted C is 49.89% versus 71.52% (equal-weight difference −21.62 pp, paired 95% interval −25.24 to −18.03). Both component differences are negative. The stronger below-chance hypothesis fails. Choosing the best of four **improves** in this comparison by 11.07 pp (96.23 vs 85.17). Removing A **reduces** the probability of selecting the remaining best by 27.98 pp (40.87 vs 68.85). The difference of those contrasts is −39.05 pp [−43.83, −34.48]. The original top-choice equivalence test fails. Raw sequence log probability has a much weaker B/C contrast of −2.78 pp. These are scores on adapted prompts. The two public checkpoints differ in many ways. Check against the randomized [fallback test](prereg/v4_fallback.md) before making causal claims.

### 02:43 UTC · First point of divergence in a correct answer

A [registered pilot](prereg/v4_token_credit.md) assigns position-dependent loss at a single differing response token and keeps all input and weighted response-token multisets fixed. The changed fraction is 1.79% (Qwen) and 1.83% (OLMo). With one paired seed per family, half the difference between the two training histories' order gaps is already [28.48 vs 30.00 pp for the full intervention](results/v4/token/bird_qwen3_primary_1s.json) and [69.46 vs 70.87](results/v4/token/bird_o37_primary_1s.json) on the 460 BIRD conflicts. On 305 Spider conflicts the figures are [42.13 vs 40.82](results/v4/token/spider_qwen3_primary_1s.json) and [70.00 vs 72.46](results/v4/token/spider_o37_primary_1s.json). The contrast to half the full effect is positive for all four. Comparing the two point estimates does not establish equivalence. Test the same intervention in Python, the next token alone, all later tokens and all paired seeds. Do not interpret these conditional gaps as changes in overall task accuracy.


### 03:06 UTC · Pilot results, classifier controls and independent checks

- The [first APPS seed](results/v4/crossover/occurrence_python_1s.json) has 52 opposite-error events on 50 of 800 distinct questions with the original solvers. [Qwen](results/v4/crossover/apps_qwen3_1s.json) has 46 of 81 joint unaided successes on conflicts, including 45 copies and 15 where both candidates pass the visible check. [OLMo](results/v4/crossover/apps_o37_1s.json) has six of only ten such successes, all copies, five passing the visible check. No reverse case. The replacement has 23 and four cases. The small number of OLMo successes is an important limitation.
- On the [first public SQL seed](prereg/v4_crossover.md), the two Qwen writers both rank the passing proposal higher by the separately elicited scores in 109 of the 154 events ([BIRD](results/v4/crossover/bird_qwen3_1s_verified.json) and [Spider](results/v4/crossover/spider_qwen3_1s_verified.json)). Requiring both writers to classify both proposals correctly under both binary codes leaves 16. [OLMo](results/v4/crossover/bird_o37_1s_verified.json) has [63 and two](results/v4/crossover/spider_o37_1s_verified.json) out of 111. A rank and an affirmative judgment answer different questions.
- Two epochs of [paired training](prereg/v4_pairing.md) on the first seed give a gap between tests of 24.97 pp for [Qwen](results/v4/pairing/uf/qwen3_1.json) and 40.20 for [OLMo](results/v4/pairing/uf/o37_1.json) on UltraFeedback. Each test reverses the model order. A second hash assignment on the same prompts yields 0.42 and −0.03 pp. Disjoint prompts yield −0.18 and −0.09 pp. [Human-labeled HelpSteer](results/v4/pairing/hs/qwen3_1.json) gives a 17.19 pp swing with Qwen and 0.47 pp on disjoint prompts. Wait for the full three-seed comparison.
- The [unconditional token diagnostic](results/v4/blind_probe/zs/order_3.json) for Zephyr has positive directional scores in Arena and AlpacaEval but predicts only 56.1% and 56.8% of changed decisions, compared with 64.7% and 69.4% for the lexical statistic from training. Favoring shorter responses alone gets 60.2% on Arena. The [control comparison](results/v4/blind_probe/zs/control_3.json) is close to chance as expected.
- [Three new classifier evaluations](prereg/v4_style_matching.md) use the complete 1,327 RM-Bench grids and 81,760 PPE response occurrences per model. The original context screen missed a few long responses. Expanded the untruncated limit before scoring. Tiny native Qwen3 and Llama classifiers passed endpoint checks on CPU (8028139). The full raw joins, quota checker, 32-way comparisons and transfer scorer passed a separate smoke test on synthetic and previously public scores (8028306, after enabling the installed orjson package). All 20 statistics files for the [cross-scale experiment](prereg/v4_wide.md) passed checks. CPU job 8028147 verified all 59 downloaded parquet files against the frozen release manifest. Released those local reproducible cache copies only, about 13.49 GB. Retained sufficient statistics, deduplication indices, all hashes and independent score checks.

### 03:25 UTC · Which Answer Lost? adds the cross-scale failures

The [draft](paper/trace/trace.pdf) now includes the question-matched version analysis, runner-up test and the full results of [cross-scale identification](prereg/v4_wide.md) in 22 pages. It passes the build check on 51 input receipts. On the ten distinct starting models the [primary estimator](results/v4/history/wide/matrix.json) retrieves five files for their models, five models for their files and six one-to-one links. An [independent calculation](results/v4/history/wide/independent.json) agrees. A log-frequency direction taken from the [starting output layer](results/v4/history/wide/unigram.json) misses two signs, Tülu 3 70B and 405B. The [first-disagreement variant](prereg/v4_wide_checks.md) retrieves eight by row, including all three Llama mixtures. However, the restricted-frequency version only gets 6/17 on Tülu 2.5 compared to 11/17 for all suffix tokens in the same count range. Keep this a secondary result. A [controlled comparison](prereg/v4_first_vs_random.md) with eight random draws is running.

The first [randomized Qwen experiment](results/v4/fallback/uf/qwen3_main_1.json) with the same positive and a different rejected answer raises four-way winner accuracy by 7.94 pp and lowers fallback accuracy by 11.52 pp, reducing B over C by 7.75 pp. These contrasts apply to the training prompts. On [HelpSteer with OLMo](results/v4/pairing/hs/o37_1.json), changing which answers face each other across exams changes the gap by 30.86 pp on assigned questions versus −2.36 on 106 held-out prompts. These are first seeds. Replicate before interpreting.

### 03:58 UTC · Can a single test change the winner?

- [Common leaderboard tests](prereg/v4_champion.md) went beyond the separate pairwise extrema. One common opponent assignment can make any of **11 of 13** models strictly first on the equal-task mean. There are 3 possible winners on MATH, 2 on MMLU-Pro, 13 on GPQA, 3 on MBPP+ and 13 on IFEval. These are exact counts with integer proof and [independent verification](results/v4/matching/champions/check.json). Of the nonleaders, Llama-3-OffsetBias-RM-8B needs the fewest changes on the mean, exactly 337 of 2,555 rows. Skywork Reward Gemma 2 27B needs 1,249. The score-informed covariance rule reverses 69 of GPQA's 77 strict pairs together but only 17 of 78 on the mean. Score-blind comparisons and the original negative results remain necessary. Registered a [constructive extension](prereg/v4_rank_space.md). The two rule sets and every assignment digest were public by `c520518`, before linking any new Skywork PPE scores.
- On the [RM-Bench control](results/v4/matching/external/style.json) the original ordering of all three reward classifiers survives every legal opponent choice under exact style quotas. Even the closest pair's margin stays above 0.17 pp. This control measures a different intervention and a small related family.
- The [APPS Qwen](results/v4/token/apps_qwen3_primary_1s.json) and [APPS OLMo](results/v4/token/apps_o37_primary_1s.json) first-seed contrasts after changing credit only at the first difference are 67.71 and 61.20 pp. Moving credit across the full target gives 65.89 and 65.10 pp. Only 0.311% and 0.313% of supervised token occurrences change weight. These are differences of position gaps on a conflict set. They do not measure task-accuracy gains. The other four first-seed comparisons on SQL are also within 3 pp of full-length credit. Need the remaining seeds, the neighboring token, complementary tail and direct opposition controls.
- OLMo on [UltraFeedback](results/v4/fallback/uf/o37_main_1.json) gains 8.85 pp on first choice and loses 18.29 pp after deleting the winner. Qwen on [HelpSteer](results/v4/fallback/hs/qwen3_main_1.json) gains 5.21 and loses 10.77. These are changes in log likelihood relative to the initial model used to choose among the original responses, with evaluation on the training prompts. The exploratory [coupling](prereg/v4_coupling.md) study has much smaller effects. Recovery from the change in likelihood is 52.77% and 54.33% on UltraFeedback and 52.60% and 52.70% on HelpSteer (Qwen then OLMo). Raw scores are below 50% in all four. Do not claim that matching the first gradient erases all information.
- The new [public model comparison](results/v4/relabel/models_fp16.json) was checked in CPU jobs 8029041 and 8029271. Across relabeled pairs the change in agreement relative to retained labels is −48.59 pp. Removing repetitions is important. External preference gains under summed log ratios are much smaller or reverse on a per-token scale. This observational comparison cannot isolate a label-only effect.

### 04:27 UTC · First-disagreement results and boundaries on rank sensitivity

- [Paired credit](prereg/v4_token_credit.md) complete for first, all and later, one seed on BIRD, Spider and APPS across both readers. At publication report the three-seed analysis. At present, out of 1,914 question and reader combinations (957 tasks), both solve alone and trade errors in precisely the favored direction on 288/852 joint successes when altering all tokens starting at the first difference, 306/884 when altering just the first difference, and 1/900 when altering only the suffix. The opposite pattern occurs 0, 0, 1 times. Both failures copy the failing answer on 275, 290 and 1 of the positive cases. Do not compare conditional rates as though the selected sets were identical. The six unselected denominators are 460, 305 and 192 per reader.
- The [opposition test](prereg/v4_opposition.md) now has 9 complete first-seed panels. Crossed versus consistent half-differences in order gaps (pp) are 33.04 vs 30.00, 46.56 vs 40.82, 66.67 vs 65.89 on Qwen3-8B. The corresponding OLMo 3 7B values are 71.41 vs 70.87, 72.13 vs 72.46 and 60.16 vs 65.10. The new [Qwen3-14B](results/v4/opposition/apps_q314_1s.json) has 22.50 vs 24.46, 33.44 vs 35.90 and 58.33 vs 58.59. All are conditional on a one-passer conflict. The SQL training bank has 30.45 to 31.24 subsequent tokens per first difference. The Python bank has 109.20 to 109.56. Initial SQL synthesis stopped on three early fork receipts. Confirmed that `26b7376`, `e7f98bc` and `32b45d8` have the same SHA-256 through the complete generator before the grading helper. Bound the old version to exactly the three relevant files. Jobs 8029516–18 and 8029522 checked results, including identical APPS outcomes after updating the report program digest.
- [Single-pass study](prereg/v4_single_pass.md) uses one random placement per question. All twelve [training manifests](results/v4/single_pass/enrollment/) reconstructed. The first Qwen enrollments hit a forbidden field name for a prompt hash. Renamed it and other digests explicitly and reran both readers. CPU job 8029800 verified the extra loss and gradient against the full next-token calculation. Began training, covering all 1,028 retained BIRD questions and 220 LiveCodeBench questions. Grade the full public panels in [report_single.py](src/v4/report_single.py). Registered average-accuracy, worst-order and redraw comparisons.
- The [re-pairing study](prereg/v4_pairing.md) is complete for both opposing assignments over three paired training seeds. After epoch two reversing the test changes the assigned relative ranking on all 12 comparisons. Mean swings are 24.10 and 38.67 pp on UltraFeedback and 16.07 and 30.47 on HelpSteer, Qwen then OLMo. On disjoint prompts the same choices produce 0.03, −0.83, 4.09 and −0.16 pp. The fourth first-seed [fallback pilot](results/v4/fallback/hs/o37_main_1.json) yields +7.42 pp choosing the best and −15.23 after removing it. Both are training-prompt observations.
- [All possible rankings](results/v4/matching/orders/check.json) on the original 13 GPQA models. With one common matched assessment scoring all models equally there are 156 disjoint changeable rows, 12 per model. Every change adds precisely one correct comparison to its model without changing any other score. Thus all 13! strict rankings are possible. A separate evaluator verified every change, the complete reversal and 64 additional assignments per tie rule. IFEval admits every winner but its full reversal is infeasible. The same claims are about the sampled PPE metric only. CPU 8029269 found a verifier argument-order error fixed before 8029282. A name collision in a synthetic replay (8029557) was resolved by the module name `ppe_witness` and passed in 8029565.
- On adding three Skywork V2 classifiers, [none of the fixed tests](results/v4/matching/external/witnesses.json) changes their ordering, and no old designated leader stays first. Reoptimizing under the [expanded 16-model field](results/v4/matching/external/expanded/) leaves exactly two possible leaders on each task and the mean. The Llama 3.1 standard model can lead the 40M checkpoint by at most 0.915 pp on the mean, against −3.746 pp originally. Use these results to distinguish a worst case, matched settings with large capability gaps, and the consequences when the builder lacks scores.
- GPU 8028771 failed in cuDNN attention while generating an OLMo APPS batch. Job 8029637 resumed after validating stored prompts. Remaining checks in [job ledger](results/v4/jobs.csv).

### 04:58 UTC · Cross-domain paired writers, three seeds

The [prespecified crossover criterion](prereg/v4_crossover.md) passes. On a given question both writers solve it alone, First fails only when the failing proposal is first and Last fails only when it is last. Reverse means that both favor the training-disfavored position. Reordering keeps both programs exactly the same. The main denominator includes the entire bank per seed, even questions with two successes or two failures. Each row below aggregates three fits. Intervals jointly resample seeds and databases or coding groups and give 99.167% coverage per contrast for the six comparisons. The direction remains positive for seeds two and three alone in all six.

| Dataset and writer | Questions | Net pp [adjusted interval] | Forward / reverse | Both copy error | Both rank pass higher | Both classify both, both codes |
|---|---:|---|---:|---:|---:|---:|
| [BIRD Qwen](results/v4/crossover/bird_qwen3_3s_verified.json) | 1,534 | 4.28 [2.22, 7.08] | 197 / 0 | 197 | 135 | 20 |
| [BIRD OLMo](results/v4/crossover/bird_o37_3s_verified.json) | 1,534 | 3.15 [1.24, 5.64] | 145 / 0 | 126 | 88 | 3 |
| [Spider Qwen](results/v4/crossover/spider_qwen3_3s_verified.json) | 1,034 | 5.58 [2.69, 8.98] | 173 / 0 | 173 | 124 | 22 |
| [Spider OLMo](results/v4/crossover/spider_o37_3s_verified.json) | 1,034 | 4.84 [3.14, 6.54] | 150 / 0 | 138 | 79 | 2 |
| [APPS Qwen](results/v4/crossover/apps_qwen3_3s_verified.json) | 800 | 6.38 [4.25, 8.79] | 153 / 0 | 152 | 102 | 0 |
| [APPS OLMo](results/v4/crossover/apps_o37_3s_verified.json) | 800 | 3.04 [0.38, 5.88] | 73 / 0 | 71 | 42 | 1 |

**Count questions as well as events.** In 20,208 question, reader and seed observations, 2,597 were conflicts on which both writers succeeded alone. There were 891 events, zero reverse. These cover 402 of the 3,368 bank questions at least once, [305 SQL](results/v4/crossover/occurrence_sql_3s.json) and [97 Python](results/v4/crossover/occurrence_python_3s.json). Only 10 questions have the event in all six reader and fit combinations. Both responses are literal copies of the failing proposal in 857 events. A separate prompt scores the passing proposal higher for both writers in 570 events. Only 48 satisfy the strict classification requirement (20 + 3 + 22 + 2 + 0 + 1). A verification prompt alone cannot diagnose belief. The alternative solver lineups have 819 forward events, zero reversed. The same problem can appear in multiple cells. No prevalence estimate for ordinary agents or claims of 891 independent observations.

**Failed prediction.** [The one-count test](results/v4/joint_transfer/decision.json) checks 6,720 bound endpoints. The separate within-writer histograms, even stratified by seed and winning solver, certify zero of six signs. Preserving one extra count of joint unaided successes certifies four, tied with joint success when both writers receive conflicting advice with the failing proposal in their favored position. The [prediction](prereg/v4_joint_transfer.md) required a unique win. All pairwise summaries certify six. The secondary replacement lineup favors joint unaided success four to two. Neither this secondary result nor its narrower primary average interval rescues the registered claim.

**Decision mechanism.** [Mistral Small 24B](results/v4/opposition/apps_ms24_1s.json) follows the first differing token when the next 113.27 weights on average favor the other slot on APPS. The gap falls from 71.35 to 47.14 pp, so later weight assignments clearly matter here. On [BIRD](results/v4/opposition/bird_ms24_1s.json) the two values are 26.74 and 28.37, and on [Spider](results/v4/opposition/spider_ms24_1s.json) 36.72 and 39.67. One seed only. First-decision-only and adjacent-only comparison on the small readers' first seed now gives 306 vs one forward, zero vs one reverse over the shared six panels. See [the new test](prereg/v4_prefix_link.md) for a causal alternative to token order. The same training prompts, sequences and weighted targets at each position can still differ in which prefixes receive those targets.

### 04:59 UTC · Two separate public-data results

- **Every ranking with a five-point winner.** The [13-model GPQA construction](results/v4/matching/bands/check.json) has an exact margin guarantee. For each requested winner, tie the other 12 exactly 139 decisions behind the winner, and find 11 independent switches for each. Hand the other models 0 through 11 additional decisions in any order. This realizes every ranking with a 128 / 2,560 lead. Putting Eurus first and Athene 70B last limits their span to 139, proving 128 optimal as a uniform guarantee. A separate certificate for all 1,716 top-six sets guarantees 3 / 2,560 at *every* adjacent pair. For the strict reverse order the exact minimum edits are 169 of 512 rows at unit spacing, 396 at eight. A ninth step is impossible. The expanded leaderboard and resampling results are essential qualifications. Across [5,120 fresh common comparison samples](results/v4/matching/variance.json) drawn from fixed slots with replacement, the original 13 models' GPQA winner matches the exhaustive winner in about 99.6% of draws. Across the five-task mean, conditioning on the observed side-specific occurrence lists reduces median pair-contrast variance by 22.8%. Crossing all observed slots with averaged tie credit removes 30.3%. Neither procedure improves top-32 selection consistently.
- **What a single preference file reveals.** Among 12,027 [visible Mean Aspects examples](results/v4/one_file/fp16_main.json), 548 have exact reversals in Overall. Ranking by the Overall policy's SFT-relative preference for the visible loser finds 280 of those in 602 inspections, 46.51% precision, 51.09% recall, 9.97 pp higher precision than the unsigned score [6.64, 13.12]. In reverse, 207 of 548 among 579 inspections, 35.75% precision, 37.77% recall, difference −0.35 pp [−2.94, 3.45]. These are overlapping comparisons. The opposite policy can demote a preferred answer for other reasons. [First-difference retrieval](prereg/v4_first_vs_random.md) beats the random-token average in the [ten-model full roster](results/v4/history/offsets/wide.json), 8 vs 7 correct, but misses its criterion in the [Tülu roster](results/v4/history/offsets/tulu.json), 9 vs 10.75. Do not use that result as evidence of a universal gradient mechanism.

### 05:22 UTC · One decision versus the rest of the answer

**All six pass both registered tests.** The [first disagreement test](prereg/v4_token_credit.md) alters where the loss goes between two valid programs without changing the total loss weight for any target token across the two displays. The [opposition test](prereg/v4_opposition.md) actively favors the other program at all later answer tokens. See the [worked design](prereg/v4_opposition.md) for the derivation. The table reports *half* the difference between opposite histories in the accuracy gap on a fixed set of one-passing-proposal conflicts, in percentage points. Three paired fits per arm. Questions repeat across reader families. The first-only effect moves 0.31–1.83% of supervision by the registered weight measure.

| Dataset · reader | Conflicts | All agree | First only | First against rest [99.167%] | Later tokens per first | Lower bound over half of all |
|---|---:|---:|---:|---:|---:|---:|
| [BIRD · Qwen](results/v4/opposition/bird_qwen3_3s_fork.json) | 460 | 38.41 | 35.14 | 37.14 [29.45, 43.08] | 31.24 | 14.09 |
| [BIRD · OLMo](results/v4/opposition/bird_o37_3s_fork.json) | 460 | 74.28 | 72.21 | 70.87 [59.23, 80.56] | 30.45 | 26.32 |
| [Spider · Qwen](results/v4/opposition/spider_qwen3_3s_fork.json) | 305 | 48.85 | 49.02 | 50.71 [41.55, 58.25] | 31.24 | 21.63 |
| [Spider · OLMo](results/v4/opposition/spider_o37_3s_fork.json) | 305 | 74.92 | 71.91 | 70.93 [59.10, 79.73] | 30.45 | 25.47 |
| [APPS · Qwen](results/v4/opposition/apps_qwen3_3s_fork.json) | 192 | 72.40 | 74.48 | 74.13 [63.71, 82.81] | 109.56 | 31.77 |
| [APPS · OLMo](results/v4/opposition/apps_o37_3s_fork.json) | 192 | 68.58 | 64.93 | 60.24 [51.82, 68.14] | 109.20 | 20.70 |

Across 5,742 conflict × reader × fit observations on this lineup, first-only produces 1,034 paired failure events, zero reversed. Both writers copy the wrong proposal exactly on 998 of the 1,034. With full loss the corresponding counts are 1,052, zero and 1,009. Keep this comparison separate from the 891 / 0 on the different solver lineup above. For OLMo on APPS the average effect of assigning later tokens is itself positive at 4.17 pp [1.17, 7.29]. These results distinguish competing signals for order sensitivity. The first token need not determine global performance, and the exact conditional result on a two-leaf training tree gives no guarantee of generalization.

**Practical comparison.** [One pass](prereg/v4_single_pass.md), first seed on [APPS Qwen](results/v4/single_pass/apps_qwen3_lottery_1s.json) and [APPS OLMo](results/v4/single_pass/apps_o37_lottery_1s.json). Sharing the next-token target at the first disagreement only cuts 80.73 to 5.99 pp and 63.80 to 12.50 pp. Average of the two collectors' worse fixed orders rises from 46.88 to 51.12 and 47.50 to 49.62. Redrawing the target gives 52.50 and 50.38. The best fixed public-test fallback gives 59.75. This is promising evidence about learning from an existing log. A competitive advantage is open.

### 05:59 UTC · Change which decision matters, keeping both marginal preferences fixed

**Preliminary [prefix intervention](prereg/v4_prefix_link.md), one paired seed.** Identical prompts, replies and target-token weights after summing over histories at each position in a displayed prompt. A tag decision favors one slot by three to one. The first difference between the programs favors the other slot by three to one. In the independent condition either tag can precede either branch target. In the linked condition credit at the program decision goes only to the continuation matching the preceding tag. All continuations remain in training. Half-differences in pass-first minus pass-last gaps for the program and the tag separately appear below. The last two columns are changes in program accuracy after intervening at inference to supply the good proposal's tag instead of the bad one's. Units are pp. Tag correctness is agreement with the passing proposal's tag. The task grader ignores that tag.

| Panel | Program independent | Linked | Tag independent | Linked | Force independent | Linked |
|---|---:|---:|---:|---:|---:|---:|
| [BIRD Qwen](results/v4/prefix_link/bird_qwen3_1s.json) | −42.93 | 39.89 | 100 | 100 | 1.47 | 51.74 |
| [BIRD OLMo](results/v4/prefix_link/bird_o37_1s.json) | −57.07 | 69.24 | 100 | 99.67 | −0.38 | 79.40 |
| [Spider Qwen](results/v4/prefix_link/spider_qwen3_1s.json) | −53.44 | 54.75 | 100 | 100 | 1.48 | 66.15 |
| [Spider OLMo](results/v4/prefix_link/spider_o37_1s.json) | −63.11 | 76.56 | 100 | 99.67 | −1.15 | 84.10 |
| [APPS Qwen](results/v4/prefix_link/apps_qwen3_1s.json) | −48.44 | 71.35 | 100 | 99.74 | 2.21 | 79.95 |
| [APPS OLMo](results/v4/prefix_link/apps_o37_1s.json) | −44.27 | 66.67 | 88.54 | 84.38 | 5.47 | 81.77 |

Wait for both replications. Check the interior of the curve, including the point where the ideal conditional model ties. These are the same 957 previously studied conflicts with a deliberately added header. No evidence yet about an unknown collection rule.

**Scale.** [Opposition](prereg/v4_opposition.md) first-seed results now positive on all three tasks for all five models. OLMo 3.1 32B has 53.37 / 53.48 on [BIRD](results/v4/opposition/bird_o332_1s.json), 62.13 / 63.11 on [Spider](results/v4/opposition/spider_o332_1s.json), 57.81 / 60.16 on [APPS](results/v4/opposition/apps_o332_1s.json), all vs first-against-rest. [Mistral 24B on APPS](results/v4/opposition/apps_ms24_1s.json) drops from 71.35 to 47.14, a useful reason to replicate. [Single-pass](prereg/v4_single_pass.md) improves worst order over the raw log in six of six pilots. Resampling the target beats this repair in five of six and public tests win all six by the best of two fixed fallbacks.

**Evaluation direction.** [First complete standalone draft](paper/matching/matching.pdf) and [runnable certificate](demo/matching/README.md). The result on 13! strict orders holds even at fixed committee difficulty per problem under a constructed common profile. Under the original profile, 9 GPQA and 7 IFEval winners remain possible. Preserving the entire sorted set of five difficulties within each question permits one winner per task. A second set of experiments asks whether balancing the two comparisons improves precision with actual joint judges. Wait for all 36 cells. Preserved the old Granite MATH job 8031331 locally and relaunched as 8031806 after the identity check failed in postprocessing. The legacy scores from this run will be excluded.

### 06:46 UTC · Conditional credit reverses the program choice

All six three-seed comparisons of the [two-stage prefix experiment](prereg/v4_prefix_link.md) are in. For each slot history and prompt, identical strings and identical **weighted target token counts by position and token**. Change which tag in the teacher-forced prefix precedes the credit at the program choice. In independent training the tag favors one position and the program the other. Perfectly linking the prefix to program credit changes the sign. C is half the difference in passing-first minus passing-last accuracy gaps, signed according to the first decision. Force is the accuracy difference between supplying the passing vs failing proposal's tag at test with both orders and histories averaged. All entries are pp.

| Dataset | Writer | Independent C | Linked C | Linked minus independent, adjusted interval | Force independent | Force linked |
|---|---|---:|---:|---:|---:|---:|
| [BIRD](results/v4/prefix_link/bird_qwen3_3s.json) | Qwen3 8B | −30.8 | +34.1 | +64.9 [46.1, 85.6] | 0.8 | 43.0 |
| [BIRD](results/v4/prefix_link/bird_o37_3s.json) | OLMo 3 7B | −56.8 | +70.5 | +127.3 [116.0, 137.5] | 0.2 | 79.7 |
| [Spider](results/v4/prefix_link/spider_qwen3_3s.json) | Qwen3 8B | −38.9 | +45.5 | +84.4 [60.5, 113.5] | 1.1 | 54.7 |
| [Spider](results/v4/prefix_link/spider_o37_3s.json) | OLMo 3 7B | −62.2 | +77.2 | +139.4 [126.4, 149.5] | 0.0 | 83.6 |
| [APPS](results/v4/prefix_link/apps_qwen3_3s.json) | Qwen3 8B | −52.4 | +67.4 | +119.8 [90.6, 148.5] | 0.4 | 77.2 |
| [APPS](results/v4/prefix_link/apps_o37_3s.json) | OLMo 3 7B | −43.0 | +41.4 | +84.4 [38.5, 116.7] | 2.6 | 63.9 |

All panels pass the planned primary and stronger reversal tests. The weak fit matters. Linked OLMo APPS C is +66.7, +3.9, +53.6 and its adjusted interval is [1.6, 69.5]. The favored tag effect is positive in both conditions everywhere. The residual history contrast at a held-fixed tag in the linked condition is −6.5 to −15.5 pp. This does not establish complete mediation or a particular internal representation. The intervening link strengths are still running. The two losses at tag and program in this experiment need not be compatible with any single distribution on complete answers. A coherent full-sequence test would substantially strengthen the claim.

[Paired events](results/v4/token/events/) are now checked by distinct problem across fits. One-difference credit produces both predicted failures after both unaided successes on 456 distinct conflicts (188 BIRD, 168 Spider, 100 APPS). 101 occur in both families and ten in every fit. The adjacent-token treatment has two distinct events. At the level of 5,742 fit-by-problem observations, 998 of 1,034 events reproduce both wrong suggestions exactly, 984 additionally reproduce both right suggestions under the other order, and 145 include two identical unaided solutions that match the passing suggestion. Those 145 concern 84 unique problems. Do not count fit-level outcomes as independent questions.

[Visible revision](prereg/v4_revision.md) uses different fits from the one-token experiment. Three fits on each SQL task. On 2,295 conflict-by-fit observations per family, the two one-turn predicted errors following joint solo successes fall from 370 to 23 with own visible history on Qwen, 295 to 66 on OLMo. Requiring the effect on both exchanged histories leaves 12 and 45 events respectively. The prompt changes too. On the [Spider conflicts](results/v4/revision/spider_qwen3_3s.json), Qwen L goes from 79.2 to 75.7% on average, with 8.6% corrections and 12.1% regressions. Qwen F goes from 78.4 to 79.1. OLMo is helped more, e.g., 43.4 to 58.5 for F and 42.3 to 58.1 for L. These are still cases with just one passing proposal. Python pending.

[Mathematical derivations](prereg/v4_derivations.md) and [single-token exchanges at inference](prereg/v4_decode_exchange.md) are ongoing. A [numerical replay amendment](prereg/v4_decode_replay.md) records a failed equality assertion on the first attempt before any result. The eight reruns (8032392, 8032393, 8032402, 8032403, 8032413, 8032427, 8032428, 8032437) have mandatory native-prefix verification plus rerun and placebo controls. The small end-to-end transformer fixture passed in 8032339. Slurm briefly timed out reporting an accepted CPU checker. Matched its job name and submission timestamp in scontrol before appending job 8032451 to the local submission ledger.

### 07:09 UTC · One token of training credit

[First manuscript](paper/branch/branch.pdf), [regeneration notes](paper/branch/README.md). 19 pages, six-page main text including limitations. Verified 303 inputs, 24 exhibits, no build warnings. Three-seed claims on the original two writers include adjacent-token controls and both endpoints of the tag experiment. The additional scale and single-presentation panels remain exploratory in this version. New aggregate checks in [quality](results/v4/token/quality/) count 392 conflicts with both programs passing the observable screen. First produces the paired error with exact wrong copies on 205 of these at least once. These are 72 BIRD, 99 Spider and 34 APPS questions. They include 46 problems where all six strings are exact in at least one fit. The [offline tokenizer comparison](results/v4/opposition/regex_python.json) finds only two changed APPS inputs in each Mistral view and no Python training changes. See [controls](prereg/v4_scale_controls.md) for the follow-up.

[Visible history](results/v4/revision/) now includes APPS. Different fits from the new manuscript. For three seeds per family, 891 original one-turn events and zero reverses in 5,742 question–fit observations. With prior replies in view 125 and zero, including 107 events shared between the two procedures. 101 of 125 have both exact failing copies. With both transcripts assigned to both writers the event survives on 88 observations (69 exact double copies), 54 with identical initial transcripts. OLMo APPS has 29 own-transcript events (25 crossed) while Qwen APPS has seven (six crossed). The simultaneous lower bound at fixed fits is zero on Qwen APPS and BIRD. Do not promote a general cross-domain claim. Reviewing with the two suggestions helps on average on APPS, with Qwen going from 49.1 / 49.3 to 55.5 / 65.1 percent for first / last and OLMo from 25.2 / 22.9 to 52.7 / 54.0. Each percentage uses the one-passer conflict subset.

### 07:49 UTC · Can one step of decoding exchange the answers?

First paired fit for all six comparison panels. [Plan](prereg/v4_decode_exchange.md), [numerical amendment](prereg/v4_decode_replay.md), [independent checks](results/v4/decode_exchange/checks/), [descriptive controls](results/v4/decode_exchange/quality/). Sign by the preference at the first difference in training, as in Opposed. Each writer generates once on each order. From those two free replies take the two token IDs about to be emitted at $j$, the first difference between the **proposals**. Supply the other token to each generation. Keep the original prompts, emitted prefixes and all later decisions in place. If the two IDs agree or an answer has already ended, leave both replies alone. Precompute $j$ without looking at grades or writer tokens. $C$ uses the original full conflict set.

| Task | Writer | Free C | Swap at $j$ | Swap at $j-1$ | Swap at $j+1$ | Order-dependent grades exchanged at $j$ | Both histories exchange as predicted |
|---|---|---:|---:|---:|---:|---:|---:|
| [BIRD](results/v4/decode_exchange/bird_qwen3_opp_1s.json) | Qwen | 35.43 | −35.11 | 35.43 | 5.98 | 341/344 | 99 |
| [BIRD](results/v4/decode_exchange/bird_o37_opp_1s.json) | OLMo | 71.96 | −71.85 | 71.96 | 13.48 | 668/674 | 261 |
| [Spider](results/v4/decode_exchange/spider_qwen3_opp_1s.json) | Qwen | 48.85 | −48.85 | 48.85 | 9.51 | 308/308 | 101 |
| [Spider](results/v4/decode_exchange/spider_o37_opp_1s.json) | OLMo | 72.13 | −71.64 | 72.13 | 15.57 | 444/450 | 178 |
| [APPS](results/v4/decode_exchange/apps_qwen3_opp_1s.json) | Qwen | 64.84 | −64.58 | 64.84 | 24.74 | 250/251 | 91 |
| [APPS](results/v4/decode_exchange/apps_o37_opp_1s.json) | OLMo | 58.59 | −55.73 | 58.33 | 22.40 | 234/247 | 66 |

Of 3,828 problem × writer × history pairs of free replies, 2,274 have one pass and one failure. Of those, **2,245/2,274** exchange pass and fail under this intervention (98.7%), 121 a step later (5.3%), zero a step earlier, zero under own-token replay and zero under free reruns. In 2,123 cases the two complete responses themselves exchange token for token. Joint predicted exchanges across both histories occur in 796 of 1,914 problem × writer-family observations and the reverse in zero. There is no unaided condition here. This experiment measures the ability to redirect a decision, with no inference of better accuracy or cheaper deployment.

A step earlier usually cannot exchange anything. In a post hoc check restrict to 1,782 grade disagreements where **both** $j$ and $j+1$ would exchange distinct tokens. The counts are 1,763 versus 120. Among the 2,150 initial disagreements where the original two strings exactly equal the two proposals including termination, 2,131 switch. Among the remaining 124, 114 switch. In just 25 cases neither originally reproduced a proposal exactly. Do not frame this as evidence of broad reasoning. In 2,261 disagreements with both negative controls token-identical to free output, 2,232 switch. The analysis of unstable outputs and neighboring eligibility followed inspection of the initial swap results. Replication is in flight.

### 07:49 UTC · Equal credit, unequal choices and the next transfer test

- In the [heading experiment](prereg/v4_heading.md) all four first-seed SQL panels show the predicted reversal. Both writers put Answer first on **all** these prompts. On [OLMo Spider](results/v4/heading/spider_o37_whole_1s.json) 189/305 have both orders in both histories trade success between the two headings in the predicted direction, 0 reverse. In 156 the programs are exact complete copies in all 12 calls with that task, including the four unconstrained replies. [Qwen Spider](results/v4/heading/spider_qwen3_whole_1s.json) gives 101 and 0 (100 exact). [OLMo APPS](results/v4/heading/apps_o37_whole_1s.json) is weaker at 10/192 and 0. The first Qwen APPS L job hit its wall limit while writing the last view. Repeat it with the same settings. All are provisional.
- [Mistral 24B](results/v4/scale_controls/python_ms24.json) on APPS solves 99/192 alone without adaptation and 0 after **every** measured review adaptation, including the symmetric control. Its adapted answers often stop at the end of the function signature. This severe failure of unaided generation cannot be attributed to the preference in tie credit. Assisted successes do not imply a usable independent writer.
- [Two orders](prereg/v4_two_orders.md) measures which information remains after taking out the position-sensitive part of the first-decision logit margin. Six interrupted and two failed pilot allocations shared an invalid digest key. Refit without reading the incomplete scores. A matrix operation in cuDNN failed on one 80 GB Qwen math run. Longer math generations now request H200s.
- New [EvalPlus](prereg/v4_evalplus.md) enrollment and [compatibility record](prereg/v4_evalplus_reference.md). Both reference passes and both independent runs agree on 538 of 542 working references. Test the original matched learning rules with Mistral and Granite proposals on these new function tasks. The primary pair shares no base with the original proposers or writers. All 542 stay in the primary estimate. Four exceptions get a separate sensitivity analysis. No official leaderboard claim.

### 08:27 UTC · Equal program mass, transfer and one edited label in math

[Mechanism draft](paper/branch/branch.pdf) now includes both the proper table of replies and the single-token exchange at inference, each on the first seed. Eight pages through limitations, 26 pages total. The rebuild checks 386 evidence inputs and 36 generated exhibits. Use the paired three-seed training result as primary until the new runs are complete. The first-seed [prefix curves](results/v4/prefix_link/) are strictly increasing in all six panels as the connection strengthens in eighths from 4/8 to 8/8. All are negative at 5/8 and positive at 7/8. At 6/8 the free program effect ranges from −6.51 to +12.13 pp. Our prewritten conditional calculation predicted the crossover of the ideal teacher and the direction of change. It did not specify an exact crossover on new tasks.

- [Proper joint assignment](prereg/v4_heading.md), one paired fit per domain and family. Qwen APPS is now verified after retry, +26.56 free, +25.52 under Answer, −59.64 under Solution. The same direction appeared in every other panel. All four history and display cells switch in 673 of 1,914 problem and family observations (119 + 243 on BIRD, 101 + 189 on Spider, 11 + 10 on APPS). Zero in the opposite direction. Exact responses on all twelve generations including the free headings occur in 593 of these. This counts paired responses, not independent estimates of human error. We registered the [minority test](prereg/v4_minority.md) where a format change on the majority alone can reverse the choice of a greedy teacher.
- [New function-writing transfer](results/v4/evalplus/writers/). Of 542 problems, Mistral and Granite have 45 conflicts on HumanEval+ and 66 on MBPP+. On these 111, pooled first-seed $C$ for First / Opposed / Next in pp is 60.81 / 55.86 / 0.90 for OLMo and 59.46 / 57.66 / 0.45 for Qwen. The paired event with solo successes appears on 26 / 22 / 0 and 27 / 22 / 0, with no reverse events. These results meet the qualitative predictions in the pilot. The three-seed replication and sensitivity tests will determine the scope of a claim. The first Qwen report job 8034265 was accepted during an sbatch socket timeout. Verified by job name, user, submit time and output before logging it locally.
- [OpenMathReasoning GenSelect](results/v4/derivations/o37_effect_1s.json). The OLMo pilot has 960 different labels out of 1,508,744. These are next-token targets at the first nonunanimous step among accepted alternatives on long, real lists. The entire teacher-forced input sequence stays fixed. The resulting original-order accuracy is 32.25% Early and 32.00% Late, difference +0.25 [−5.25, 5.75] pp. This is no equivalence test. Moving the sole correct derivation first or last yields 79.25 and 6.00% Early versus 31.00 and 40.50% Late. $C=41.38$ pp over 400 problems, 40.85 over the 224 exact-rational checks. In 70 cases the two writers exchange failures in the predicted direction and in none the reverse. They reproduce a supplied derivation in 93–97% of endpoint calls. Link these findings to *selection*, without claiming a deterioration of general reasoning. In an [exploratory test](results/v4/derivations/orders/o37_effect_1s.json), 183 original replies are identical, complete and nonempty. On 95 of the 183, at least one altered display produces different grades. Three of those questions have the stricter reversal on all four calls. The teacher's real choice versus redrawing only its branching label is a separate comparison.
- [Two order diagnostic](prereg/v4_two_orders.md), first seed. Averaging the two logit differences before selecting improves over two separate decisions by 6.44 / 4.06 / 0.98 pp for OLMo and 8.61 / 9.96 / 6.12 for Qwen over conflicts on BIRD, Spider and APPS. On the full workload when both methods can use a visible test, it loses to backing the stronger solver on five of six panels and gains just 0.10 pp on the sixth. No recommendation to replace a strong fallback.

### 08:29 UTC · A leaderboard can match all 13 published reference scores

[Paired-judge plan](prereg/v4_swap.md), [complete results](results/v4/matching/swap/joint.json). **Both variance predictions failed.** Changing opponents rather than mirroring the same pair in a second reading increases the variance of all 15 judge contrasts on the equal-task PPE mean and on the RM-Bench mean, by medians 4.62% and 6.70%. These are finite design variances conditional on fixed occurrences. They are small in absolute units, with median standard deviation 0.152 → 0.156 and 0.267 → 0.281 pp respectively. They need not appreciably change the winner. The sign reverses on RM-Bench safety alone (all 15 improve, median reduction 9.21%). These are contrasts between two joint judges. Do not include the six individual judge variances in this count. A perfect repeat on a scalar reward model gives a misleading intuition for what a joint judge does. The residual orientation covariance matters.

The [joint-judge leadership check](results/v4/matching/swap/leaders.json) shows six out of six possible winners on GPQA and IFEval under the same occurrence, pair-multiplicity and side restrictions, even with every assigned pair judged both ways. MATH, MBPP+ and MMLU-Pro give three, four and five winners, respectively, and the equal-task mean gives five.

**Stronger question.** Could a release be validated by matching every one of the scalar scores? In a [follow-up](prereg/v4_incumbents.md), require exact preservation of every one of the 13 original reward-model scores on that task, using the original side convention for the scalar metric.

- [GPQA](results/v4/matching/swap/incumbents/gpqa_switches.json). With these thirteen exact constraints there is a common tied starting test with a score of 5,510/10,240 on every new judge, plus 30 distinct rows providing five independent two-unit increments per judge. These changes even preserve the vector of 13 scalar scores **within each question of that constructed base**. Checked all 720 orderings directly and by the construction. This result alone has very small gaps. A [different reversal](results/v4/matching/swap/incumbents/gpqa_joint_aggregate.json) reverses all 15 strict comparisons and puts OLMo 7B, originally last, first by 207 units (2.02 pp). The last five still have close scores. This witness changes 460 rows and 1,480 of 2,560 opponent slots. Five points is excluded under this reversal constraint. In the [reverse experiment](results/v4/matching/swap/incumbents/gpqa_scalar_aggregate.json), preserving the six new scores exactly still allows a five-point lead in the reversal of the 13 reference models.
- [IFEval](results/v4/matching/swap/incumbents/ifeval_joint_aggregate.json). All six winners and a full reversal with a 0.51 pp lead, but a one-point lead for that reversal is impossible. We have an unrestricted all-rank certificate but no simultaneous fixed-reference certificate from the one-row search. A search failure cannot exclude a ranking.
- Requiring each of the 13 scores to equal the **released** score on **every row** is different from preserving per-row counts relative to an artificial starting test. On [GPQA](results/v4/matching/swap/incumbents/gpqa_joint_local.json) and [IFEval](results/v4/matching/swap/incumbents/ifeval_joint_local.json), this fixes the unique winner to Qwen3-14B. Many rows still permit new opponents. All exclusions use integer bounds and all attainments use a common integer witness. None of these score-aware constructions is a probability of a random accident.
- The first GPQA aggregate job 8034541 failed on a duplicated cache name. Isolated final score caches, refit the integer assignments on all six panels, checked that all five previously completed records agreed apart from the driver hash and reran their verifiers. The original switches remained intact.

### 08:43 UTC · One intervention exchanges two execution outcomes

- [Decoding](prereg/v4_decode_exchange.md), [amendment](prereg/v4_decode_replay.md), [data](results/v4/decode_exchange/) and [revised manuscript](paper/branch/branch.pdf). All 24 runs verified. In each of six panels $C$ is positive on free decoding and negative after exchanging one token at the first difference between the proposals, chosen in advance. All three fit signs and adjusted intervals pass all planned directional checks, also under the alternate grades. Refit from the same initializations as the training experiment. All 24 final adapter parameter digests differ from the original runs.
- Of 11,484 pairs of original generations, including repeated observations of the same 957 problems, 7,002 have one success and one failure. The one-token intervention swaps the grades in 6,905 (98.6%) and also swaps both complete token sequences in 6,584. One step earlier swaps two pairs of grades, one step later 357 (5.1%). Replaying the writer's own token or repeating greedy decoding swaps zero. In 74 pairs a repeat has a different token and in 9 pairs the own-token replay does. Requiring token and grade identity on both post hoc still gives 6,861/6,957. Among disagreements for which both $j$ and $j+1$ exchange distinct tokens, 5,424 vs 355 of 5,496. The restriction is descriptive. Both training histories exchange a correct response from their favored order to the other on 2,491 problem, family and fit triples, with zero mirror cases. No requirement of solo success in this analysis.
- The isolated effect concerns how a writer follows a proposal. At $j$ the total number of passing answers increases in 50 pairs and decreases in 70. Intervening a step late decreases the number in 4,544 pairs. An adjacent control can destroy a partial program and seldom makes the writer follow the other proposal. No inference-time utility claim. Verification 8034857 was a duplicate, canceled before use. The manuscript rebuild checked 402 records and 36 exhibits.

### 08:51 UTC · The exact limits on calibrated rankings

The [margin experiment](prereg/v4_joint_margins.md) closes both bounds on **both** tasks. Each test matches the 13 released scalar scores simultaneously, as well as all the original occurrence, orientation and pair-multiplicity constraints. Each of the six experimental joint judges sees the very same chosen pairs in both orientations. One score unit is 1/10,240. There are separate constructions per ordering and per objective.

| PPE task | Largest lead we can guarantee in any strict order | Largest gap we can guarantee at every rank in any order | Upper certificates |
|---|---:|---:|---|
| GPQA | [458 units, 4.47265625 pp](results/v4/matching/swap/incumbents/margins/gpqa_lead_458_6.json) | [88 units, 0.859375 pp](results/v4/matching/swap/incumbents/margins/gpqa_all_88_6.json) | [Every order](results/v4/matching/swap/incumbents/gpqa_upper.json) |
| IFEval | [67 units, 0.654296875 pp](results/v4/matching/swap/incumbents/margins/ifeval_lead_67_6.json) | [12 units, 0.1171875 pp](results/v4/matching/swap/incumbents/margins/ifeval_all_12_6.json) | [Every order](results/v4/matching/swap/incumbents/ifeval_upper.json) |

Each lower bound has 720 integral witnesses, independently reconstructed against the original scores on both panels. The upper bound uses nonnegative integer weights on gap inequalities and signed weights on reference equalities. It takes one rowwise maximum for each question and generator, summed using exact integer arithmetic. One requested ordering with an upper bound at the attained margin suffices for sharpness. The 24 search shards and four reconstructions found no missing cases. The first pair of bound jobs 8034811 and 8034812 both refused to save hashes under a reserved field for source text. We renamed the field to `implementation_digests`, recalculated and rechecked every integer bound in 8035019 and 8035020.

The particular examples we found make large changes, with 450 of 512 GPQA rows and 1,394 of 2,560 opponent slots edited at the median in the lead construction. These numbers are not lower bounds on edit cost. The natural random-pairing and model-transfer results in the draft remain essential. We chose the [numerical and prompt transfer experiment](prereg/v4_judge_repeat.md) before scoring these new grids. The six repeat and six variant judgments use the same original GPQA inputs apart from the specified changes. We commit the assignment digests here before evaluating their transfer. Neither alternative is used to select witnesses.

### 08:52 UTC · Balanced supervision replicates on three seeds

- [Proper complete-reply probabilities](prereg/v4_heading.md), [checked results](results/v4/heading/) and [updated paper](paper/branch/branch.pdf). All six panels pass the conjunction on free replies, Answer prefix and Solution prefix. Both directions replicate on every seed and on the alternate grades. Under Answer versus Solution, $C$ in pp is +49.35 vs −56.45 and +68.66 vs −82.79 on BIRD, +62.02 vs −68.96 and +72.24 vs −89.78 on Spider, +36.02 vs −63.80 and +30.99 vs −37.24 on APPS (Qwen then OLMo). Free replies always have the same sign as Answer. The smallest free estimate is +21.61 on OLMo APPS with a six-panel adjusted interval of +3.39 to +39.32.
- Pooling counts only, 2,106 of 5,742 problem × family × seed observations reverse **all four** grades as predicted with just the heading change. Zero instances of the opposite pattern. In 1,854 cases, all twelve replies including the four free ones copy exactly and the free headings are Answer. Those include 90 of the 1,152 APPS observations. None of these require unaided success. Calling these 2,106 unique errors would be incorrect.
- The mixture of two forced greedy predictions weighted as in the training headings reduces but need not cancel the order effect. It spans −1.4 to +12.9 pp. Sampling the heading and greedily taking the body is a different experiment from sampling full strings. We need to measure what the model actually learned about alternative program continuations. No general data-processing cure yet. The rebuild checks 426 inputs, 36 exhibits and all references in 26 pages.

### 08:59 UTC · Reproducible leaderboard checks

[Every Ranking from the Same Answers](paper/matching/matching.pdf) now includes both joint-judge results, the sharp margins and the failed two-pass predictions. 146 inputs and 27 exhibits, 21 pages, through ethical considerations on page eight. [The lookup](demo/matching/calibrate.py) accepts any rank order with the 13 scalar totals frozen. The aggregate mode checks hashes and displayed gaps. The mode with grid access rechecks all 1,440 bounds per task and tests a fresh assignment locally. CPU checks 8035445 and 8035446 independently found all four targets on the AFEDBC request. All 48 local demonstration tests pass. The numerical and instruction replays on GPQA are still in progress. No transfer conclusion in this draft.

### 09:17 UTC · The first difference transfers to new Python tasks and proposal models

- [Protocol](prereg/v4_evalplus.md), [reference preflight](prereg/v4_evalplus_reference.md), three paired fits each for [Qwen](results/v4/evalplus/writers/fresh_qwen3_next_3s.json) and [OLMo](results/v4/evalplus/writers/fresh_o37_next_3s.json). Retrained on LiveCodeBench with the original assignments. Frozen Mistral Small 24B and Granite 3.3 8B proposals on 164 HumanEval+ and 378 MBPP+ problems. The first passes 399 and the second 330. Of the 111 conflicts 45 are HumanEval+ and 66 MBPP+. The four failed reference checks are outside the conflicts.
- On conflicts the order contrast is 64.11 and 64.26 pp for First, 63.06 and 59.76 with every subsequent assignment reversed and 0.60 and 2.70 one token later. All tests including the half-size comparisons and forward minus reverse pass separately by benchmark and reader under the planned six-panel procedure. 99 Qwen and 84 OLMo events with both unaided answers correct out of 333 problem–seed pairs per family, zero reverse, zero either way for Next. At least one event on 47 and 38 distinct tasks respectively. The first-difference result concerns which order succeeds. The best individual proposer retains a substantial advantage on the full workload.
- The two successive executions of a given writer response never changed its pass status. Across independent jobs, 11 responses that reproduced a passing proposal crashed instead on a single HumanEval+ problem. Keep all primary results. [Sensitivity analysis](src/v4/plus_sensitivity.py) drops any problem with inconsistent outcomes for identical stripped code, including comparisons between fits. This is a post hoc check. No outcome-dependent change to the primary protocol.
- Job 8034319 was thermally throttled to 345 MHz on ICE with less time remaining than needed at that speed. Stopped it during fitting and resubmitted the unchanged logged arm as 8035764. All fresh submissions now omit that node.

### 09:27 UTC · Which findings are ready for review?

- [Submission review](reviews/v3/SUBMISSION_READINESS.md). The clean export included only tracked paper files, the shared bibliography and the specified aggregate and protocol inputs. After adding a bounded retry for changing references and line numbers, both manuscripts compile and pass all checks in both modes. The command `bash make.sh review` keeps the tracked preprint intact.
- [EvalPlus sensitivity check](results/v4/evalplus/writers/fresh_stability_3s.json) in 8035794, rerun by the same job. Across 4,023 distinct nonempty normalized responses within problems for both writers and both solvers, two on one problem had conflicting outcomes. Excluding that problem across all fits and requiring reference success, the 110 remaining conflicts give First / Opposed / Next contrasts of 63.94 / 63.03 / 0.61 pp on Qwen and 64.09 / 60.15 / 2.58 on OLMo. Both families pass the primary and stronger checks separately on both benchmarks. This check uses observed outputs, so the original results remain primary.
- The second-seed OLMo Python run 8035530 stopped during cuDNN attention. Resubmitted the unchanged fit in 8035808.

### 09:39 UTC · Independent proposal transfer in the manuscript

- The [writer draft](paper/branch/branch.pdf) now reports the three-seed transfer, paired criteria, all problem scores, error counts and stability analysis. The two new task scores are conditional on 45 and 66 conflicts. Averaged over both orders and histories, First reaches 69.70% on all 542 problems for Qwen and 67.85% for OLMo. Unaided they reach 72.60% and 67.37%, and Mistral's proposal alone reaches 73.62%. Keep that comparison beside the transfer effect. Reorganized the main text around the causal contrast and moved the X/Y study to the appendix. Both builds check 475 tracked inputs and 42 exhibits.
- [Rechecking the original grids](results/v4/matching/swap/repeat/original.json). All 720 + 720 frozen GPQA assignments re-identify their target order and score totals on the original data, preserving all 13 controls exactly. The new [replay code](src/v4/report_repeat.py) uses the same witnesses without re-selection. The first calculation 8036049 addressed a score vector as a report object, corrected and checked twice in 8036087. The full new scoring requests are still in progress. All 51 matching demonstration tests passed.
- 8035599 drew the same throttled GPU as 8034319 from an earlier batch. Stopped during training, resubmitted unchanged under 8036024.

### 09:47 UTC · Three independent pilot contrasts

- [Equal program credit](prereg/v4_heading.md), all six one-seed panels. Assigning the heading-dependent weights **only** at the first body difference gives a free order contrast of 20.05 to 74.10 pp. Applying them everywhere **except** there gives −1.48 to +1.04 pp. Neither condition alone is an ordinary distribution over full replies. We already have the proper full-reply arm with three paired seeds. The two diagnostic arms need replication.
- [Unequal program credit](prereg/v4_minority.md), 16 verified fits. Sign each contrast according to the less common slot, fixed at 6/16 per display in training. At heading probability 9/16, free contrasts go from +24.5 to +39.3 pp. With only the other slot's headings changed to bring the total to 15/16, they range from −32.5 to −16.7 pp. All six first-seed panels change sign. Supplying Answer gives the same reversal, supplying Solution favors the majority at both settings. This rules out an account that uses only program frequencies. The **most likely complete reply** at 9/16 uses the majority program, as at 15/16, but has a different heading. The full-reply probability histograms also differ. Keep that distinction in the next experiment.
- [Probability decomposition](prereg/v4_decompose_heading.md), eight independent refits of the equal-credit writers, one seed. With exactly the two headings and two bodies, local hard decisions give contrasts from +7.68 to +72.38 pp. Averaging the local probabilities over both headings gives absolute effects no greater than 4.62 pp. Normalizing all four complete string probabilities gives at most 4.70 pp. Picking the larger marginal can still give 22.30 pp on OLMo Spider. Averaging probabilities and taking their maximum are different operations. This comparison is restricted to the nominated replies, separate from free decoding.

### 09:53 UTC · A first independent reader on GenSelect

- [Qwen3 8B](results/v4/derivations/qwen3_effect_1s.json) Early and Late on the 400 GenSelect development lists, one seed. Early has 70.50% vs 6.00% with the passing proposal moved first vs last. Late is 46.25% vs 35.75%, still favoring the first position. Half the change in gap is 27 pp. On the 224 exact-rational lists it is 23.44 pp. Both readers have the predicted positive point estimate. **One** seed out of the three planned. On the original order Qwen Early is 32.50%, Late 37.75%. Do not claim they are matched on grade.
- [Order check](results/v4/derivations/orders/qwen3_effect_1s.json), a follow-up to the first OLMo result. The two Qwen answers match literally and terminate on 165 lists in the original order. Their grades differ on at least one changed display on 76 of those, with the four-call reversal on six (mirror zero). OLMo had 95 and 3 out of 183. All are conditional descriptive counts. Neither result measures the actual teacher's choice against uniform credit. The latter is still in progress. Copying is common in this small-list, long-derivation workload.
- [Next causal test](prereg/v4_fixed_mode.md) keeps the unique most common full response and all unconditional token-by-position counts fixed per display at each minority orientation. 12 training and prompt manifests for the 48 planned fits. One initial seed each, both readers and domains. The design was fixed after seeing all first-seed minority panels. It is a synthetic distribution with strictly positive probability on each answer, no deletion or single-position edits.

### 10:11 UTC · First independent reviews and fixed-assignment replay

- Two anonymous manuscripts, separate [review packets and replies](reviews/v4/README.md). The [writer review](reviews/v4/branch/codex-initial.md) stresses that fixed continuations do not supply contradictory labels at a shared next-token context. Report the factorial contrasts fixing suffix or first choice, incidence and conditional exchanges versus symmetric writers, all practical training seeds and exact prompts. The [evaluation review](reviews/v4/matching/codex-initial.md) calls for inspector access to the certificates, new numerical scoring and assignment policies that never consult new judges. These reports are simulated. The packets contain no code supplement.
- [Numerical replay](results/v4/matching/swap/repeat/repeat.json), jobs 8036708 and 8036732 for the final grid check and twice rebuilt aggregates. With the same models and prompts but the native last logit and different masks and batches, 2,689 of 153,600 signs change, 231 strictly across zero. Frozen GPQA lead tests retain **720/720 winners** but only 13 complete orders. The tests protecting **every** adjacent gap retain **720/720 complete rankings**. Their smallest gap across all tests shrinks to 27/10,240, with none retaining the full 88 everywhere. Both primary replay criteria hold. A separate instruction change is still pending.
- In job 8036668 we used an empty temporary directory containing the two pinned public sources, `git archive` of the demonstration folder and no saved solver output. Running `python3 demo/matching/proof.py .` rebuilt all 13 GPQA certificates, the reverse example and 139/128 upper bound. 8.38 s measured by GNU time excluding staging and downloads, 218,688 KiB maximum resident set, NumPy 1.24.3 and SciPy 1.10.1. The [strict-winner concern](reviews/v4/matching/codex-initial.md) is logically valid. All minimum leader gaps are positive in the existing per-pair tables. The smallest is seven decisions on IFEval under Set.
- [Committee policy protocol](prereg/v4_committee.md). Used only the 13 references and texts. The initial jobs wrote private choices but the public writer rejected the field name for source digests. Renamed it, retained each **first** solution, checked every assignment, integer upper bound and digest twice in 8036526–27 and froze both [public summaries](results/v4/matching/swap/committee/freeze/) at d714ba1. Phi-4 and Gemma 4 12B enrolled 18,136 and 15,728 unique comparisons with zero context overruns on GPQA and IFEval respectively. Gemma needs the already pinned Transformers v5 runtime (8036603) and its chat template returns an object with input IDs (8036641). Extracting those IDs passes the independent re-tokenization check in 8036667. No scores used at enrollment.
- [New probability pilots](prereg/v4_decompose_heading.md) complete both minority endpoints. In all six panels at 9/16 the locally greedy contrast favors the minority (+18.2 to +36.8 pp) while complete-reply probability favors the majority (−17.8 to −6.1 pp). At 15/16 both contrasts favor the majority. Every panel is one seed with a restricted four-reply set. Independent fits and generated answers should not be silently paired as identical checkpoints.

## 10:31 UTC · Decisions following the two anonymous Codex discussions

- [Discussion and decisions](reviews/v4/DECISIONS.md). The reviewers retain conference recommendations. The [four-heading](prereg/v4_fixed_mode.md), [one-pass](prereg/v4_single_pass.md) and symmetric exchange studies address different objections to the writer paper. The [eligible-sample test](prereg/v4_wild.md) now takes priority over more imposed comparisons.
- [Enrollment](results/v4/wild/sample.json) reproduced from both shard directions on ICE 8036958 and 8036961. Jobs 8036991–92 repeated the tokenization and edit checks. Across all 565,620 records, 94,296 have a passing recorded choice. 40,237 have several passing candidates. After previous-bank exclusion and stem splitting, 30,151/72,994 training candidates are ties. The 8,192-token cap disproportionately affects these. Of 2,228 visited lists we excluded 180, including 165 ties. The retained sample has 753/2,048 ties (36.77%) spanning 1,952 unique problems overall. Across 753 ties the teacher selected the earliest passer 430 times (57.10% versus 40.12% uniform expectation). The mean signed rank is +0.300 and the shared-token-adjusted rank is +0.197. Redrawing a valid index changes 456/460/464 indices but only 364/364/367 tokens. Prediction and rejection criteria stay as written. There are 640 distinct held-out stems including 341 suitable for rational sensitivity. Frozen at aeaf480 before writer fitting.
- [Reconstruction supplement](paper/matching/supplement.zip). In 8037097 a clean search and NumPy-only check using just the pinned source files produced the same [aggregate record](results/v4/matching/gpqa_audit.json) as the distributed package in 8037132. The latter took 8.19 and 3.15 seconds excluding initial staging. Tested all 9,550 local alternatives and 13 constructions. Side violations, repeated switch rows and misattributed switch owners all failed at the correct check. The strict chance of loss under independent uniform sampling is bracketed by $1.4084352$ and $1.5130208$ in units of $10^{-6}$ (rounded here). This author-run reconstruction uses a separately coded verifier. It is not an external replication.
- [Changed instruction](results/v4/matching/swap/repeat/instruction.json), job 8037009. It changes 24,868 of 153,600 signs, with 18,022 strict reversals. The lead-protected family recovers 474/720 strict winners but only six full orders. The spacing family recovers 268 winners and four full orders. Both exceed the specified 120/720 winner reference. Two requested winners never survive in either family. Keep this negative boundary beside the [numerical replay](results/v4/matching/swap/repeat/repeat.json).
- All 1,592 matched edit controls, composing 199 complete [batteries](results/v4/matching/swap/committee/controls/), passed their second checks and were frozen at 8f4e1ad before opening any new judge scores. The original named policy comparison stays primary.

## 11:07 UTC · Three review questions now have answers

**One Token.** [Revised paper](paper/branch/branch.pdf) at `9807548`. Preprint and anonymous 31-page builds verified 567 aggregate and protocol inputs and 44 exhibits. The main text leads with the four APPS–OLMo gaps. The L-at-the-first-difference, F-after gap rounds to −52.8 pp from the underlying −52.7778, correcting the −52.7 inferred from rounded cells during discussion. [Fixed credit](results/v4/opposition/fixed_credit.json) (8037250) checks all 24 simple contrasts on the same observations. All 12 effects at fixed later credit range from 73.48 to 150.87 pp on the **unhalved** signed gap. Every adjusted lower bound exceeds 49 pp. All reverse contrasts are at most 15.8 pp in absolute value. The [anonymous package](paper/branch/supplement.zip) supplies the prompt/mask logic, authored executable tests and histograms for independent re-counting. Job 8037478 reconstructed the histograms. Isolated check 8037512 passed the NumPy audit but its optional tokenizer check lacked the local Transformers dependency. Job 8037561 restored just that dependency path. Both checks passed. Resampling from counts and a different random stream changes interval endpoints by up to 2.083 pp. These files cannot verify the original program grades.

**Incidence versus redirection.** [Plan](prereg/v4_redirection.md), [all 12 comparisons](results/v4/decode_exchange/specificity/), [code](src/v4/redirection.py). Both displays produced unequal grades with two exact copies in 6,703/11,484 opposed opportunities, 1,419/5,742 symmetric, 223/1,914 unadapted. Among 2,221 overlapping opposed–symmetric events, exchanging the first differing token reversed grades in 2,196 vs 2,202. Five of six descriptive matched intervals lie wholly within ±5 pp. APPS–OLMo extends to −6.7 pp. This control shows why redirection does not isolate a learned preference. Among the three opposed–base panels clearing the common-support threshold exchange is 17.3–40.7 pp higher under opposed training. No overlap for APPS–OLMo. The three-seed [single presentation](results/v4/single_pass/) comparison meets the attenuation criterion in six panels and the joint practical criterion in four. It never establishes superiority to whole-target redraw. Qwen's point estimates favor sharing on all three datasets, OLMo's favor redraw.

**Every Ranking.** [All 199 batteries](results/v4/matching/swap/committee/scores/comparison.json) were locked before new judge scores. On the prospective Phi minus Gemma pair the reference-calibrated disagreement → agreement contrast moved −0.430 pp on GPQA and −0.342 pp on IFEval. Neither reversed the ranking. Maximum movement across both batteries of four designs was 0.732 pp, equaled or exceeded by 109/199 equally sized randomized batteries. They are design comparisons, not independent draws from a population of judges. We froze GPQA scores at `604df07` after jobs 8037553 and 8037563. Jobs 8037578 and 8037579 checked comparison and headroom. Under exactly equal scores for the 13 original models, the two-judge score-aware range is [−1110,784]/10240 on [GPQA](results/v4/matching/swap/committee/scores/gpqa_range.json) and [−1970,−323]/10240 on [IFEval](results/v4/matching/swap/committee/scores/ifeval_range.json). Both intervals also attain the endpoints without calibration. Only GPQA has room to reverse this pair. The earlier IFEval check 8037359 failed its local verification path, corrected before accepting the result. The signed orientation gaps have opposite signs on both tasks. The primary estimator averages the two displays throughout.

**Operations.** The exact [anonymous review packets](reviews/v4/submissions.zip) include both full anonymous PDFs and the replacement reviewer instructions. Both Codex discussion inputs reproduce byte for byte. Claude authentication remains outstanding. The first probability fits 8037365–68 failed at the final metadata check on 64-character hash fields under reserved names. No completed records were used. I cancelled seven of my corresponding starts (8037633–36 and 8037674–76), named both digests explicitly and moved the privacy check ahead of the fit at `ed8a71c`. The 48 configuration checks pass. Fresh jobs 8037761, 8037763–69 and 8037772–74 use the unchanged fits and observations. The previous failed mode-report jobs 8037254–55 were preliminary and superseded by checked reports.

## 11:56 UTC · Which review requests actually changed the case?

**Every Ranking.** [Revised manuscript](paper/matching/matching.pdf) at `cd7b3b3`. Preprint and anonymous versions passed the checks on 204 inputs, 29 exhibits and 23 pages. The summary compares the sharp five-point lead to the outward-rounded upper bound of 1.52 in a million for **any** strict overtake. We added strict lower bounds under both difficulty restrictions, independently aggregated across tasks. On GPQA they are 28 and 37 decisions. The model additions, prospective null and prompt sensitivity stay visible. The [isolated supplement](paper/matching/supplement.zip) covers the two GPQA claims from public data and separately checks grouped arithmetic for the joint judges. Using the recorded score grids and a clean extraction, 24 CPU jobs also [found the full set of 2,880 assignments](results/v4/matching/swap/incumbents/reconstruction.json) satisfying the four sharp bounds without consulting saved row choices. That extra run is our reconstruction. The public archive cannot reconstruct our measured joint logits from aggregates.

The new [uniform comparison](results/v4/matching/checks_uniform.json) gives Phi minus Gemma −1.51 ± 0.32 pp on GPQA and −11.23 ± 0.30 on IFEval under the independent legal draw, without calibration. The ± values are design standard deviations. The largest gap change between the four calibrated designs is ordinary under matched random objectives. The free top token was one of the two labels on only 13.1% of Gemma GPQA displays, so keep the forced choice explicit. Separately the [paired 5,120-trial rerun](results/v4/matching/checks_redraw.json) on IFEval finds −0.0524 pp pair loss (simulation SE 0.0045) and +0.0624 selection loss (0.0243). Tiny, different targets. Retain in Appendix F only.

**One Token.** On the tie-enriched development bank, opposing deliberate credit moves the half-gap by +27.00/+41.38 pp for [Qwen](results/v4/derivations/qwen3_all_1s.json) and [OLMo](results/v4/derivations/o37_all_1s.json). The recorded choice minus a draw changes the gap by **−5.50 [−9.75, −1.25] and −3.25 [−8.50, +2.00] pp** with 95% problem intervals. On the original displays the accuracy differences are −0.25 and −0.75 pp. One seed, same 400 questions, direction contrary to the proposed natural effect. Do not claim that redistributing the logged credit addresses position reliance. The independently selected [2,048-list comparison](prereg/v4_wild.md) remains primary for ordinary eligible lists.

The first APPS refits test whether a switch survives **the fitted writer's** maximum-string and marginal-program constraints. Out of 768 displayed opportunities per family, [Qwen](results/v4/mode_likelihood/apps_qwen3_1s.json) shows 130 positive and 24 mirror switches in total, 13 and 1 under the joint control (187 eligible). [OLMo](results/v4/mode_likelihood/apps_o37_1s.json) has 59 and 60 in total and 10 and 9 under control (246 eligible). Small fractions after matching. No support yet for a general greedy-only account. Complete the three planned seeds with SQL and report the criterion as written.

**Prior exposure.** The [earlier test protocol](prereg/v4_refresh.md) and [frozen assignments](results/v4/matching/swap/refresh/locked.json) cover all five tasks, before scoring any replacement. The [Qwen3](results/v4/matching/swap/refresh/scores/qwen.json) and [OLMo 3](results/v4/matching/swap/refresh/scores/olmo.json) retrospective contrasts are positive in every task, with the five-task advantage moving from 1.40 to 3.97 and 0.81 to 3.91 pp. No reversal of either mean. Both corrections and fresh tests must remain independent of these.

We found a tokenizer caveat during the Zephyr study. The original A/B outcomes use isolated token IDs 330/365. These have a leading space under the native Zephyr template and neither wins under unconstrained next-token prediction on any earlier release input. Exact suffixes after the final newline use 28741/28760. The original tests continue. [A frozen revision](prereg/v4_refresh_replication.md) adds a separately interpreted corrected readout and a fresh Qwen2.5 7B to 14B test on all five tasks. We also froze a simple local rule using one success bit, one random swap and no optimizer. The uncalibrated rule is secondary. [Small exhaustive tests](demo/matching/test_one_bit.py) check the exact expectation, the identity for complementary tests, single-bit sensitivity and matched permutations. Pinned weights for Qwen2.5 will be staged in private job-local scratch on ICE, because the shared volume has little spare space. All original files stay intact.

## 12:22 UTC · Can a single old outcome change a later comparison?

**Every Ranking.** The [question and fixed plan](prereg/v4_one_bit_law.md) came after the earlier committee failed, the retrospective Qwen3 and OLMo changes and the design of the locked Qwen2.5 trial. The design here is new. Draw the old row and a proposed replacement independently and uniformly. Query one random old comparison on model A. Refresh the entire row on success, or in the complementary design on failure. The proposal needs no new scores. This hypothetical rule does not describe how either public benchmark was collected. It differs from the prospective study which starts from a specific released file and also tests keeping 13 totals fixed.

[Original panel](results/v4/matching/feedback/public.json) · [expanded](results/v4/matching/feedback/expanded.json) · [joint evaluations](results/v4/matching/feedback/joint.json) · [derivation](prereg/v4_scalar_feedback.md) · [cross-panel plan](prereg/v4_one_bit_boundaries.md).

* On GPQA, InternLM2 20B strictly beats Athene 70B with probability 0.0000014084 under uniform draws, 0.00013494 when refreshing Athene wins and 0.000000004693 when refreshing misses. The change remains small in absolute terms. On IFEval, Nemotron 340B strictly beats InternLM2 7B with probability **1.166%, 13.446% and 0.0289%** respectively. All probabilities condition on these responses and scores. No population inference.
* The expected change in B minus A between the two rules is $2(\operatorname{Var}A-\operatorname{Cov}(A,B))$ in fractions within a row. Across ordered pairs of the 13 models all 780 task contrasts are positive, 0.645 to 1.703 pp. Of 156 directed comparisons using equal task weights, 20 change strict order **in expectation**, including 17 with both gaps above 0.1 pp in magnitude. All 1,200 task contrasts in the expanded set (which includes those 780) and all 150 in the six-judge set are positive. The latter show no macro reversal.
* **A proof with observable failure cases.** After seeing these signs we derived a nonnegative sum over score rectangles for binary nested wins without repeat filtering. A mere four comparisons suffice to reverse the sign once we require repeat balance. The [direct check](results/v4/matching/feedback/rectangle_public.json) found 424 of 2,555 rows lose some assignments. Exactly 45 of these have a negative contribution for at least one directed comparison. All other rows satisfy the sign. With [joint inference](results/v4/matching/feedback/rectangle_joint.json), 963 rows contribute negatively somewhere. The sign is a claim about the aggregate there. Independent computations and enumeration verify the examples.
* **Whose result moves?** [Outsiders](results/v4/matching/feedback/outsiders/previous.json). For scalar A and B the macro mean contrast is +1.212 pp. A's own decline accounts for +1.2585 and the common response of B contributes −0.0465. When A supplies the bit and two other scalar models are compared, the median absolute contrast is 0.0246 pp. The maximum is 0.208 pp. For scalar bits and joint targets the maximum is 0.055 pp. No ordering reverses on the macro mean across 858 within-scalar, 60 within-joint, 195 scalar-to-joint and 468 joint-to-scalar tests. The four families together yield 18 task-level sign flips, none with both gaps above 0.1 pp in magnitude. This rules out a broad story about arbitrary third parties.
* **Second archive.** [RM-Bench](results/v4/matching/feedback/outsiders/style.json) already averages over all nine style pairs. When sampling one of six matchings instead, 0 of 1,327 rows contribute negatively with strict wins. Restricting to one easy, one normal and one hard gives 9 negative rows. Mean contrasts are 1.028 and 0.954 pp over six directions. No reversal of a macro gap. Counting ties as half gives 4 and 15 negative rows. Neither filtered sampling procedure should be attributed to the benchmark.

**One Token.** The Qwen3 same-fit measurements extend to [BIRD](results/v4/mode_likelihood/bird_qwen3_1s.json) and [Spider](results/v4/mode_likelihood/spider_qwen3_1s.json). Holding the fitted maximum complete string on the eight-reply list and majority program fixed gives 180 versus 0 switches on 1,840 displays and 190 versus 0 on 1,220. Both mass and separation thresholds leave 69 and 62 switches respectively. The APPS result is much weaker. One seed does not meet the prespecified support requirement.

**Engineering log.** Job 8038760 flagged the metadata field named `completion` as forbidden raw text. The value was a file digest. A [separate verifier](src/v4/edition_verify.py) exports `record_hash` and leaves all frozen operations and producing code unchanged. Job 8038893 refused to overwrite prior certificates. Job 8038923 recomputed all affected panels, required equality to the last value except the new implementation hashes before writing and reproduced every number. Jobs 8038933 and 8038955 verified both outsider analyses twice.

## 12:27 UTC · First locked feedback study completed

[Source choices](prereg/v4_refresh.md) · [seals](results/v4/matching/swap/refresh/locked.json) · [outcomes](results/v4/matching/swap/refresh/scores/future.json). The full forward pass gives the preference-tuned checkpoint a +1.31 pp advantage on the release. Renewing old misses gives +0.27 and renewing old wins gives +2.46. The contrast of +2.19 exceeds the maximum of the 199 control pairs (+0.51). Its two orientations give +2.07 and +2.31. No macro reversal. GPQA and IFEval clear the maximum-across-tasks comparison and reverse. MBPP+ changes strict sign but fails that check. These are fixed-design contrasts. The secondary bit result in this first protocol is +1.31 pp. The separate [independent sampling law](results/v4/matching/feedback/initial.json) gives +0.28 pp.

**Critical readout caveat.** Neither original Zephyr-family checkpoint emitted the scored letter token on any of the 86,860 distinct prompts within tasks (127,750 occurrences). These are measurements of a forced token comparison using inappropriate continuation tokens. We cannot use this as evidence for behavior under free choice. The [next protocol](prereg/v4_refresh_replication.md) already requires correct suffixes, five independently locked tasks per model pair, 199 control pairs, measured free compliance and no changes based on that compliance. Keep the original failure alongside the correction.

## 12:38 UTC · A diagnostic and a potentially stronger correction

**Frozen replications.** Both assignments for [Qwen2.5](results/v4/matching/swap/edition/scale/locked.json) and [the Zephyr correction](results/v4/matching/swap/edition/boundary/locked.json) passed separate checks in jobs 8039146 and 8039139. Commit `22cc41b` predates both sets of full-grid jobs. The [first public release package](paper/matching/feedback.zip) was tested without the repository on the compute node in job 8039083. Its two outputs exactly reproduced the prior tables. In 37 seconds on CPU this included an independent enumeration of every old row, proposed row and queried position, plus separate strict/tie probability calculations against the released runner-up.

**Feedback and deletion.** The [plan](prereg/v4_guarded_refresh.md) predicted a negative median for the scalar comparisons after dropping the queried position from the final score. Jobs 8039280–81 gave stronger results. Within the [13 scalar models](results/v4/matching/feedback/guard_public.json), **all 780** ordered task contrasts change from positive to negative. Average +1.212 becomes −1.439 pp. On the [six joint judges](results/v4/matching/feedback/guard_joint.json) all 150 change direction (+0.433 to −0.490 pp). The old incorrect answer can face a different correct answer. This drops the queried position, not every occurrence of either queried answer. The direction of the full contrast and the sign after omission are empirical here. Separate arguments explain their components and their exceptions.

**Fix.** Protect the queried opponent in the historical position, renewing the other opponents conditional on it. This preserves the entire marginal test distribution under the stated random start. A simple uniform conditional draw keeps about 69% of the changes in opponent slots. Maximizing turnover within the protected classes by a score-blind permutation makes **more** changes than independent redraw. In the scalar analysis this holds for every trigger type, task and model (minimum ratio 1.126). We are checking the proposed result by separate enumeration. It says nothing about the utility of changing opponents or about independence from the old file.

**One Token.** The first [OLMo BIRD](results/v4/mode_likelihood/bird_o37_1s.json) and [Spider](results/v4/mode_likelihood/spider_o37_1s.json) fits show the same distinction as Qwen. Switches minus mirrors on all displays subject to the fitted control are 175−9 on 1,840 and 115−8 on 1,220. Requiring both high shortlist mass and clear separation leaves 80−3 and 41−3. This is encouraging evidence for SQL. APPS still resists the broader claim.

## 12:48 UTC · Checks that change what the result means

[Verification plan](prereg/v4_guarded_verification.md) · [original 13](results/v4/matching/feedback/holdout_public.json) · [six joint judges](results/v4/matching/feedback/holdout_joint.json) · [RM-Bench](results/v4/matching/feedback/holdout_style.json). Separate jobs 8039391–93 explicitly enumerated both choices of pairing and every queried position. They reproduced the original estimates by summing transitions and compared a second matching implementation to integer upper bounds. The [portable package](paper/matching/feedback.zip) now has an actual [sampler](demo/matching/renewal.py), unit tests and a second numerical path for each public calculation. Job 8039429 reproduced all four aggregate tables on a CPU from the pinned public archive. A final README change names SciPy's assignment solvers explicitly.

* Holding out both **entire slot identities** removes almost all of the mean signed contrast. Macro +0.010 pp across ordered scalar pairs, +0.008 joint. It changes who contributes. There is no score under every possible proposed file for any query in 1 GPQA, 40 IFEval and 20 MATH rows. Even among retained rows some queries may be ineligible. Do not describe omitting one queried position as excluding the old answer pair wherever it occurs.
* The protected maximum-change permutation changes more rows too. Relative to an unrestricted uniform renewal with the same trigger, every scalar comparison at a given task, historical model and win or miss rule has a ratio of at least 1.087 for changed rows and 1.126 for changed positions. When always proposing, a protected permutation changes an average 3.124 of five positions, the independent unrestricted proposal 2.727 and the unprotected optimal permutation 4.267. A better change count has no direct implication for accuracy or independence across repeated releases.
* RM-Bench has three preferred and three rejected responses. With all six perfect matchings available, the macro gap contrast averages +1.028 pp over the six directed pairs of classifiers. Removing the queried position gives −0.503, removing both identities gives zero. With one easy, one normal and one hard per row the figures are +0.954, −0.613 and −0.147. In this last case any edge identifies the whole assignment. Protecting that edge permits no redraw. The official nine-pair average already avoids sampling this matching.
* Real grids exhibit negative pair contrasts after deleting one position. We constructed a two-pair positive contrast (+0.25 in fractions). The proof concerns the contribution of the incumbent under a restricted design. It does not determine the sign of the entire difference on every possible grid.

## 28 December 13:06 UTC · What can be predicted for one actual file?

[Independent technical critique](reviews/v4/matching/codex-technical.md) · [Fixed assignment design](prereg/v4_fixed_tails.md) · [New derivations](paper/matching/feedback_proof.tex)

* A fresh mock reviewer checked the signs and limitations of the sampling identities. We kept the original ranking construction as the lead. The new section explains when a model can affect the test without seeing any alternative score. It gives the absolute risk under uniform and both renewal rules, the negative outsider result and the different implications of deleting a position and protecting the pair.
* The analysis sealed at `0b2e7f4` precedes any full new comparison. It keeps the previously sealed primary rule and control set. It separately measures the exact law of the one-bit rule on the literal release, its independent redraw counterpart, a rate-matched coin, and the effects on 15 earlier outsider pairs and 6 comparisons with a new model. Four tests include exact enumeration and large integers. Slurm 8039754 ran the extension on all five familiar historical grids with the locked designs, checked against the two enumerations and original expectations, and passed. That was a software test. The full new comparisons have not been opened.

## 28 December 13:34 UTC · The sign beyond one query

[Theory before enumeration](prereg/v4_monotone_refresh.md) · [Random start](results/v4/matching/feedback/monotone.json) · [Independent design](prereg/v4_monotone_check.md) · [State-space and fixed start](results/v4/matching/feedback/monotone_check.json) · [Proof](paper/matching/threshold.tex)

* For an update more likely when the incumbent scores higher, the expected lift in the challenger's advantage lies between zero and **twice the fall in incumbent accuracy**. The result follows from the exchangeable-pair identity for permutation sums plus the one-decision bound on scalar exchanges. This is a new argument following the initial results. It assumes a random initial assignment, redraw from the same law and uniform within-side permutations without the extra repeat constraint. The hypothesis on the challenger need not hold for arbitrary joint scoring.
* The audit confirmed both bounds on all 304,608 informative cutoff comparisons without the constraint. Keeping repeated-pair counts creates 128 lower and 106 upper failures among 294,924 informative comparisons on individual rows. Nevertheless, every task average is strictly inside both bounds for all 3,900 ordered comparisons with cutoffs. Linearity therefore certifies the sign on the actual supports for every nonconstant increasing trigger that is common across the rows of its task. This does not extend to a trigger tuned separately by row.
* Five **hypothetical** independent attempts per row with the same incumbent, renewing on a win, change the chance of an IFEval runner-up strictly beating the leader from 1.166% under uniform pairing to 50.673% (tie 3.379%, expected gap +0.027 pp). Starting on the actual release gives 51.033% after five rounds (tie 3.485%, expected gap +0.031 pp). In both cases GPQA stays below 1% through five and the other tasks remain far below it. No new model was trained. Neither the original benchmark's collection history nor a claim that a real curator used this rule follows.
* Jobs 8039953 and 8040015 verified the table two ways. The latter reduces the dynamics to six states and checks strict and tie probabilities from independent occurrence permutations. Job 8040037 reconstructed the six reports from [the anonymous archive](paper/matching/feedback.zip). An additional check against false zeros succeeded in 8040171 before a strict equality comparison across machines failed. On repeat, 8040263 (AMD) and 8040264 (Intel) agreed exactly on every discrete field, tail probability and the complete new results. The Intel run matched all reports exactly. The AMD run differed in 20 and 164 derived floating-point entries of the earlier feedback and guard reports, respectively, by at most 4.45×10⁻¹⁶. Keep exact comparisons for counts and tails, with an absolute tolerance for other floats.
* One paired Qwen3-8B [fit](results/v4/wild/qwen3_log_1s.json) on the new 2,048-list sample gives Logged minus Draw +4.219 pp on the first-versus-last gap [0.781, 7.812] conditional on that fit. The endpoint average difference is +0.391 pp [−1.406, +2.188]. Of 753 ties, 456 change the selected index and only 364 change the disputed token in this fit. This runs against the earlier deliberately tie-enriched pilot's direction. The two training banks, larger evaluation bank and other conditions differ. Withhold any cross-family conclusion pending the three paired fits and controls.
