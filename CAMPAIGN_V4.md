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
| Qwen3-8B · LiveCodeBench | 24.66 | 23.98 | +4.75 | −6.11 | +0.45 |
| OLMo 3 7B · LiveCodeBench | 20.14 | 20.02 | +10.63 | −10.86 | 0.00 |
| Qwen3-8B · TabMWP | 81.07 | 81.07 | +1.14 | +0.71 | +0.29 |
| OLMo 3 7B · TabMWP | 79.93 | 79.57 | −0.29 | +0.43 | +0.14 |

Old columns average both slots and formats. Each row uses one training seed. The first two datasets pass the directional test in these readers. Most would fail an equivalence test on richer diagnostics. Qwen has the same aggregate conflict gap under A and B on LiveCodeBench but only 38 conflicts. TabMWP shows no supported reversal. Phi-4 supplied 99 of 102 single winners in the initial TabMWP training sample. Its output style may provide an easier rule. Test that hypothesis before inferring a domain boundary. Advance the code comparisons to additional seeds, test across real tasks without the artificial serialization cue and prioritize a competitive selection baseline over more deterministic demonstrations.

**Technical record.** A reserved name for a digest in the receipt validator caused some pilots to exit after saving all scores and weights. Slurm keeps these as failed. The [recovery procedure](src/v4/recover.py) requires the exact exception and complete training and evaluation logs. It reconstructs the data, checks every count against the log, records a separate receipt and leaves the missing initialization digest missing. The [paired analysis](src/v4/report_pair.py) checks the score and adapter digests and independently recomputes each choice and its grade. Treat these as exploratory evidence. New training runs save initialization digests.

**Public math.** [Protocol](prereg/v4_math_screen.md) and [screen](results/v4/math_development.json). Screened MATH training problems against 89,989 distinct normalized public selection stems. Of 7,500, 5,149 met the criteria. Fixed 640 by a seeded hash, including 187 Level 5 problems. The first 160 are for choosing the solver comparison. The remaining 480 are for development transfer. This is a numeric subset with a restricted answer format. The official test split stays closed.
