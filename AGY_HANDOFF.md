# Resume the continual agent learning paper

> **Superseded on 24 December.** [Start the current research and paper handoff](ANTIGRAVITY_START_HERE.md). Antigravity now owns the campaign. All earlier assignments below are historical.

## Archived instructions

**Historical handoff. For the new campaign beginning 22 December, use [AGY_CHECKIN1.md](AGY_CHECKIN1.md).** The old queue and launch window below have expired.

Handoff on 21 December 2026 around 06:52 UTC. Work from `/storage/ice1/7/0/sbhansali8/auto/research`. If you opened the parent `auto`, run `cd research`. This is an active research project on Georgia Tech ICE with jobs in flight. The requester authorized parallel H100/H200 jobs on their existing project allocation and prioritizes speed. Use the existing limits and account. No new jobs were launched in preparing this handoff.

## Goal and reading order

Aim for a distinct, ambitious ACL or ICML paper on continual **agent skill learning** across model weights, retrieved experience and an evolving harness. Ask what the model learns from a successful action when external help changes. Avoid user unlearning and forgetting as paper themes. The author's two separate submissions are `../scopev11p.pdf` and `../qctrforcomp.pdf`. See [separation](SEPARATION.md). Use the author's prior papers for scope checks only.

1. [Current brief](PAPER_STATUS.md) and [new self-training result](notes/910_results.md) are the fastest entry points. The newest live-agent result below postdates both.
2. [Working manuscript](paper/replay/replay.pdf), source [replay.tex](paper/replay/replay.tex). The PDF predates 909–910 and the live-agent scores. The latest manuscript archive at handoff is `paper/replay/versions/selection.zip`. Earlier drafts and the older idea in `../START.md` are historical.
3. [Full campaign](EXPERIMENTAL_PROGRAM.md), [numbered ledger](CAMPAIGN.md), [benchmark and literature audit](BENCHMARK_AUDIT.md). Search by study number. [Earlier ACL critique](ACL_REVIEW.md) predates the pivot. Preserve negative results and update the critique after the new tests.
4. Methods and decisions are in `notes/*_pre.md`, `notes/*_checks.md`, `notes/*_results.md`. Read the relevant protocol before running or interpreting each study. Code is under `src/`. Certified reports are under `results/program/<number>/`. Raw histories and checks are under `runs/` and `logs/`. Prior papers and pinned code are in `external/cl-papers` and `external/cl-code`.

## What the evidence supports

* [835](notes/835_results.md) holds both aid frequencies fixed for each replayed record. It also fixes the four display counts per update. Change which skills get a list and examples together versus separately. On 576 requests for 36 earlier STE APIs, 7B accuracy is 50% in both histories with full support but 53.99% versus 27.08% unaided. Matching a known reference skill's training display is diagnostic. It uses information a deployed agent lacks. [843](notes/843_results.md) retains the effect with the same tokens in a different order. [849](notes/849_identity.md) gives the loss identity.
* [853](notes/853_results.md) shows fresh random pairing beats a fixed skill pairing by 4.86 points at 7B. Alternation adds only 0.11 [−0.60, 0.76]. Keep randomization as a serious baseline.
* [859](notes/859_results.md) shows a 20.81-point 7B gap across 504 ALFWorld development games and three curricula, 21.90 at 1B. One model-generated plan is executed by a fixed controller. The live agent is a separate, much harder test.
* [879 design](notes/879_pre.md), [7B tables](notes/910_7b.md), [1B tables](notes/910_1b.md). All 51 histories per size were verified before scoring 460 disjoint assessment requests. The formerly sealed 878 development panel is now scored. Use aggregate 884/902/904 tables. Do not tune on it. Each agent received binary approval of its own proposals. Replaying successful displays as observed (T) versus independently re-pairing the same marginal frequencies (I) leaves a 4.69-point larger familiar–conflicting gap [2.45, 7.32] after the common first wave at 7B. C also holds each batch's display totals fixed and gives 4.45 [2.11, 7.14]. Dependence weakens even under T, so the result is slower recovery, not amplification.
* After two waves of equal practice (U), 7B single-display accuracy goes from 50.76% to 56.97%. Success on every display goes from 34.82% to 51.59%. At least one display works on 61.74% then 61.96%. This separates **reliability from coverage**, conditional on four greedy attempts. The U advantage over T is uncertain on the strict 57 unseen nonempty calls and for the balanced 7B parent. One initialization per size. The repertoire and retrieval bank stay fixed in these two waves. No autonomous skill invention has been demonstrated.
* [909](notes/909_results.md) finds 690 more correct proposals but also 804 additional errors for tools in familiar displays. Trusting a proposed tool's own familiar display barely helps break voting ties. This motivates 912–915.
* **Newest result, after the brief.** [889 first 1B order](results/program/889/olmo1/H/effects.csv), job 7861309, verified. Select panel=all, draw=cluster, subset=all, contrast=gap, metric=win. On 840 games the equal-domain average is **+0.31 points [−0.66, 1.27]**. Home −0.42, grid −0.07, shopping +1.43. One order, secondary size. Do not pool it with the single-plan effect or imply generalization to full interaction. The prespecified primary is 7B across three orders. Check the other orders and report the null prominently if it holds.

## Resume on ICE

Refresh live state first. [Queue snapshot](notes/AGY_QUEUE_20261221.txt) is dated 06:51 UTC, columns job ID, job name, state, partition, elapsed and dependencies. It will go stale. These commands are read-only.

```bash
cd /storage/ice1/7/0/sbhansali8/auto/research
date -u
squeue -hu "$(id -un)" -o '%i|%j|%T|%P|%M|%E|%R'
sacct -nXP -j "$(cut -d'|' -f1 notes/AGY_QUEUE_20261221.txt | paste -sd,)" -o JobID,JobName%32,State,ExitCode,Elapsed
pace-quota
for n in 846 856 867 887 888 889 892 914 915; do find "results/program/$n" -name checked.json -print 2>/dev/null | sort; done
```

Use `logs/cl_<tag>_commands.txt` and `logs/cl_<tag>_ids.txt` for GPU submissions and `logs/program_cpu.txt` for CPU commands. Logs are `logs/ed-<name>-<jobid>.log`. A job absent from squeue may have completed, failed or been cancelled. Reconcile sacct, output hashes and checked.json before resubmitting. Slurm client timeouts have previously occurred after acceptance. Confirm the job by name and ID. Never cancel unrelated work. The old Codex function store is unavailable. The JSON helpers in jobs are stale and useful only as examples. Use the actual Python files and scheduler receipts.

* [Compute window](notes/900_window.md), `src/cl_usage.py`, `jobs/cl_launch.py`. Local planning ceiling 764 cumulative GPU-hours including all earlier work. GPU cutoff 22 Dec 2026 02:05 UTC. Do not bypass or silently extend it. At most eight concurrent one-GPU jobs, at most 55 minutes per job, and 50 submitted jobs total including CPU. Use free slots or one afterany chain per GPU with the existing launcher. Reserve queue room for CPU verifiers. Avoid login-node ML work. Check current cluster rules and use permitted local models. No Qwen or DeepSeek on this system. Retain the same device for matched comparisons.
* Near 06:43 scratch had ~38,500 file entries left, 745.6 GB of 1,024 GB used. Home was 27.5/30 GB. Use compressed outputs. Avoid broad recursive scans or time-sorting all logs. Never overwrite a certified run or modify files hashed by running jobs. Version new protocols and code. CPU jobs use `jobs/torchbig.sh` with the bundled runtime. Keep `import sqlite3` before torch. Login Python differs.
* Example of an **unsubmitted CPU check** as of handoff, after confirming it is still missing and queue space is available. From research, record the command and job ID in the ledger. Check for a verified log before enabling real scoring.

```bash
sbatch --parsable --job-name=ed-toy915 --time=00:20:00 jobs/torchbig.sh src/separate915.py test
```

* Example of an **unsubmitted GPU job** as of handoff. Only run when still missing, with capacity and after checking the launcher limits. Omitting --slots makes the launcher look for free capacity. For a dependent job pass `--slots JOBID` on the last GPU job of a chain. Use a fresh tag. Submit the CPU verifier with the actual accepted GPU ID as both afterok dependency and final argument, as in `logs/program_cpu.txt`.

```bash
printf '%s\n' '[["name9147O2","h100",37,"src/name914.py read olmo7 O 2"]]' | python3 jobs/cl_launch.py agy914o2 --exclude 013-26 014-16 014-9 014-23 015-30
# After recording the accepted GPU job ID in gpu_id
sbatch --parsable --job-name=ed-check9147O2 --time=00:20:00 --dependency="afterok:${gpu_id}" --kill-on-invalid-dep=yes jobs/torchbig.sh src/name914.py verify olmo7 O 2 "${gpu_id}"
```

## Work in priority order

1. **Live agent, 886–889.** [Protocol](notes/886_pre.md) and [checks](notes/886_checks.md). HGS, GSH, SHG are cyclic orders of ALFWorld, BabyAI and WebShop. The HGS evaluations for all histories R/X/Y at both sizes have been submitted. Check 7B HGS analysis 7861434 and its dependencies. Finish GSH and SHG. The 887 R parents exist. The GSH X/Y and 1B SHG X/Y learners have been submitted. At handoff the missing 887 fits are 7B SHG X/Y. Use `src/adapt887.py olmo7 SHG X` or Y, H100 53 min, then repeat on CPU with the GPU ID appended. Once each learner is checked, use `src/interactive888.py MODEL ORDER ARM DOMAIN VIEWS` and repeat on CPU with the GPU ID appended. DOMAIN is H, G or S. VIEWS is DFRL at 1B and for G at 7B. Split 7B H and S into DF and RL jobs. H100 54 min for H/S and 32 for G, CPU verification up to 55 min. Expect 9 evaluation certificates per 1B order and 15 per 7B order. After complete panels use `src/effects889.py olmo7 HGS` for all orders or a single initial H, G or S for one order. Same for olmo1. Here the scorer argument HGS means all three orders.
2. **Prior versus discrimination, 912–915.** [Plan](notes/912_pre.md) and [precedents](notes/911_literature.md). CPU 7861586 verified all 28 sets of prompt identities. The 914 jobs submitted with CPU verifiers were 7A1/2/3, 1A0 and 7O1. Remaining at handoff were 7O2, 7O3 (47 min) and 1O0. A means list presence, O means order. [separate915.py](src/separate915.py) was written immediately before interruption and is **untested**. Run the planted tests, review numerical stability, then score each fully certified panel with `src/separate915.py olmo7 A` etc. The primary test is pairwise assignment loss against 13 incoming tools. Keep score corrections with batch access distinct from online policies.
3. **Forecast test, 845–848 and 896–899.** [Design](notes/845_pre.md), [forecast](notes/896_pre.md), [sealed predictor checks](notes/896_checks.md). 21 numbered jobs per size, 00–20, four fits per job. Submitted at handoff were 7B 00–09, 19, 20 and 1B 00–06, 19. Use `src/one846.py olmo7 10` etc. H200 54 min for 7B, H100 32 min for 1B. Verify by appending the GPU job ID on CPU. After each complete size run `src/matrix847.py olmo7` then `src/association899.py olmo7` etc. The 37-skill forecasts are already fixed. Do not refit them after reading the effects.
4. **Other registered comparisons.** Finish [SuperNI](notes/891_pre.md) 892–893, orders 7/8 on both sizes, B and three X/Y pairs per order. Only B on order 7 is complete at both sizes. [SGD](notes/866_pre.md) 867–868 uses five service orders, B/X/Y/P/Q. 7B order 1 complete, plus B on remaining 7B orders and 1B order 1. [ALFWorld](notes/855_pre.md) 856–859 A is complete, O and T have 7B order-1 B parents only. Also finish 1B SGD orders 4/5 for 764–765, then 875, and the five remaining 1B controls in 796–797. Use prior commands and check for later submissions. Prioritize the first three questions over expanding the grid.
5. **Manuscript and direction.** Add 910 to the main story, 909 as a challenge to the interpretation, and the live results including nulls. Use checked CSVs and hashes under `paper/replay/plot.py`. Build via `cd paper/replay && bash make.sh`, inspect pages, check citations and preserve the eight-page main story. Update PAPER_STATUS.md, CAMPAIGN.md, and the benchmark audit with substantive results. Before expanding the method, critically assess whether the evidence supports an ambitious mechanism paper or a method that improves completion on genuinely new tasks. Strong next tests include learning from the agent's own verified interactive successes, memory updates and harness revisions, matched budgets, ordinary random replay, strong retrieval, fixed harness and multiple independent fits. Do not conflate this future work with completed evidence.

All reported work is training-source development. Keep the 352-game private household reserve and official validation/test sets untouched during method selection. Lock method, baselines, splits and metrics before independent confirmation. Continue checking primary literature and code against any novelty claim. Report limitations, costs and failures. Keep this a separate paper from the two planned ICML submissions.
