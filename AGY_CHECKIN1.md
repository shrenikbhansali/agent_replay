# Antigravity handoff · Check-in 1 campaign

> **Superseded on 24 December.** [Start the current research and paper handoff](ANTIGRAVITY_START_HERE.md). Antigravity now owns the campaign. All earlier assignments below are historical.

## Archived instructions

**Start here on ICE. Updated 22 December 2026.** Work in `/storage/ice1/7/0/sbhansali8/auto/research`. You own implementation, Slurm submission, monitoring, recovery, independent verification and reporting for the next experimental campaign. The user authorized broad parallel experiments on the existing account with H100/H200 preferred and no personal GPU-hour cap. Respect the current allocation, scheduler, site and storage limits. Return the evidence to the user for the next research discussion.

**Start the first six fits this session.** The launcher defaults to a preview. Run the submission command below after the live checks, then build and run the next experiments while those jobs are in flight. The starter batch creates parents only. Completing it is the beginning of this assignment.

## First launch or resume

1. Read [the decision and two pilot results](CHECKIN1_SYNTHESIS.md#decision), [the expanded matrix](CHECKIN1_SYNTHESIS.md#expanded-experimental-campaign-for-antigravity), and [921 parent protocol](notes/921_parents_pre.md). Check for a newer active ledger or new user instructions. The Dec 21 [old handoff](AGY_HANDOFF.md) predates the completed 919 campaign. Its queue, unfinished-work list and time window are obsolete.
2. Run the following from a login shell. These commands inspect state and source hashes without training or submitting.

```bash
cd /storage/ice1/7/0/sbhansali8/auto/research
source env/activate.sh
date -u
git status --short
squeue -r -hu "$(id -un)" -o '%i|%j|%T|%P|%M|%b|%E|%R'
scontrol show partition coe-gpu
sacctmgr -P show qos coe-ice format=Name,MaxTRESMins,MaxTRESRunMinsPU,MaxSubmitPU,MaxJobsPU,MaxTRESPU
pace-quota
python3 -B jobs/checkin1.py all --status
ls -ld logs/checkin1* results/program/921* runs/parent921* 2>/dev/null
python3 -B src/parent921.py preflight
```

3. At preparation time no new jobs had been submitted. On **first launch**, if `p201` is unused, no equivalent jobs or results exist and room remains for six GPU jobs and six CPU checks, run both commands below. If part of the campaign already exists, reconcile it and launch only missing work under new tags. Do not repeat accepted submissions.

```bash
python3 -B jobs/checkin1.py p201
python3 -B jobs/checkin1.py p201 --submit
```

The [launcher](jobs/checkin1.py) submits three balanced OLMo 2 1B parents at 20 minutes each and three 7B parents at 40 minutes each. Seeds are 92101–92103. This reserves at most three GPU-hours for the six fits, with a separate 20-minute CPU verifier per fit on `afterok`. [The worker](src/parent921.py) keeps the certified 833 schedule, tokens, 264 steps and H100-specific [834 routine](src/serve834.py) fixed. Only the initialization varies. The inherited H100 check is deliberate. Use H200 in other workers where supported, especially for larger models. Wall times are requests, not expected runtimes.

4. Record actual IDs and current state immediately. Continue independent work while waiting. Recheck after starts and completions and at reasonable intervals. Use the scheduler's accounting on terminal jobs, including failures.

```bash
python3 -B jobs/checkin1.py p201 --status
squeue -r -hu "$(id -un)" -o '%i|%j|%T|%P|%M|%E|%R'
ls -l logs/checkin1/p201/
```

The receipts under `logs/checkin1/p201/receipts.jsonl` contain the manifest, code hashes, requests and returned IDs. Inspect job logs in that directory. Successful GPU jobs seal `runs/parent921_MODEL_SEED_ARM_JOB/`. Only successful CPU verification produces `results/program/921/parents/MODEL/SEED/ARM/checked.json`. Check both exit codes, match receipt IDs to the manifest, and check the corresponding certificates. Resolve each verified final adapter using `parent921.checkpoint(model, seed, arm)` in the next CPU/GPU worker. It returns path, adapter hash and certificate hash. Confirm three distinct final hashes per size. The inherited verification validates artifacts and decoded token records. It does not retrain the model independently.

## Work while the queue runs

Read [the entire synthesis](CHECKIN1_SYNTHESIS.md), then [paper status](PAPER_STATUS.md), [910](notes/910_results.md), [915](notes/915_results.md), [916](notes/916_results.md), [889](notes/889_results.md), the [919 protocol](notes/919_confirmatory_pre.md) and [results](notes/919_confirmatory_results.md). Use the [benchmark audit](BENCHMARK_AUDIT.md), [campaign history](CAMPAIGN.md), [storage ledger](notes/CLEANUP_LEDGER.md) and [current PDF](paper/replay/replay.pdf) as references. The synthesis flags old overclaims. Consult [review 1](../feedback/checkin1/agent1.md), [review 2](../feedback/checkin1/agent2.md) and [the companion plan](../feedback/checkin1/Replay_Research_Plan.pdf) for motivation. The PDF develops review 2. Do not count it as a third independent vote.

**Research decision.** Can we predict, before learning from successful actions, whether the next model will still use those skills when its interface changes? Does the gain come from better tool choice, conditional execution, or recovery through interaction? Can an intervention improve complete tasks under a realistic cost limit? Measure a choice between complete deployable policies. The reference-tool-conditioned gap is a separate diagnostic.

**The highest-value competing findings are already visible.** Preliminary 7B development swaps find +5.11 pp unaided from two uniform replay waves after archive calibration, split +0.42 selection and +4.69 execution. But only 57 strict novel calls are available. The balanced-start signed pilot is +0.43 pp [−0.33, 1.30] and only 24/368 practice records have movable pairing credit. Study 910 shows attenuation even under ordinary replay of biased starts. Test emergence, persistence and decay independently. A null or opposite effect is a valid outcome.

### Keep multiple investigations moving

| Initial work | Concrete next action | Unblocks |
|---|---|---|
| **920 · CPU validation and data** | Run the synthesis's Python block as a saved CPU job in a new namespace. Reconstruct the same estimates independently from 881/883 calls, 884 indices and 916 predictions. Sample disagreements and agreements before actual crossed GPU decoding. Count support and overlap in the 265 training partition, inventory new tasks and establish disjoint cohorts. | Valid selectors, eligibility, a fresh split strategy and an estimate of practical precision. |
| **921–922 · Success and acquisition** | Write a new protocol and versioned worker using verified 921 parents. Start one cloned update per block plus a separate one-attempt stream. In the factorial branch compare T/I/C/U/fresh, with T repeats and frozen parents. Save approved proposals, misses, input and target hashes, actual mass and step membership. Cross selectors with executors before and after. | A causal contrast at common history, a deployable replay comparison, and a novel-payload test before longer streams. |
| **923–924 · External transfer and live recovery** | Inventory eligible lineages. Start order, alias and format checks, a controlled same-game feedback/retry experiment, and an enterprise reset/verifier feasibility check in parallel. Measure first errors, recovery, costs and final state. | Evidence of consequences outside offline STE. If one external dependency fails, carry on with cached families and the local simulators. |
| **925–926 · Prediction and repair** | Run hard-negative, signed/absolute spillover and residual analyses from stored scores immediately. Implement the 1B dose sweep and its no-op and reversal controls. Compare fresh replay, archive matching, actual batch centering and prior-aware alternatives with independent archive and traffic skew. | Prospective forecasts for the 7B intervention and a fair shortlist of low-cost baselines. |
| **927–935 · Broad extension** | Begin at least a small development screen for every feasible track in the [matrix](CHECKIN1_SYNTHESIS.md#further-investigations-to-start-in-parallel). Schedule memory evolution, verifier-based reward training, larger models, aliases, inventories, search, targeted replay, incomplete archives and independent environments. | Several distinct paper options. Go deeper on reproducible evidence and meaningful counterexamples. |
| **936 · Fresh evidence** | Inventory candidate independent populations now. Keep evaluation outcomes closed through exploration. Write a new versioned lock after the primary claim, methods, comparisons and analysis are fixed. | Independent confirmation, or an explicit statement of remaining limits if support is insufficient. |

For the **first follow-up batch**, as verified parents arrive, prioritize new 921 collections for each size and seed. In parallel run the smallest 924 paired rollout and 925 schedule checks. When the full eight-lane plan is feasible, a useful starting split is three lanes on 921–922, two on 923–924, two on 925–926 and one on the next high-risk extension. Reassign free lanes to ready, verified work. Keep both main investigations active. Never leave GPUs allocated while waiting for missing inputs.

### Implementation map and common traps

- [source880](src/source880.py), [collect881](src/collect881.py), [weights879](src/weights879.py), [reweight882](src/reweight882.py), [carry883](src/carry883.py) and [fit884](src/fit884.py) are field-tested references. The old identities bind the original seed, seven arms, 878 split and fixed output directories. Replace these bindings in new modules. Passing a new seed to an old entry point will not create a valid 921 collection. Use `import sqlite3` before torch and the bundled runtime.
- [probe916](src/probe916.py), [decode916](src/decode916.py), [grade712](src/grade712.py) and [calibrate916](src/calibrate916.py) cover prefixes, offline scoring and calibration. One accepted name allows reuse of exact-call outcomes. Multiple valid actions require rolled-out branches. Hold decoder, candidate set, prompts and state fixed across component swaps. Always include native generation separately.
- [adapt887](src/adapt887.py), [interactive888](src/interactive888.py) and [effects889](src/effects889.py) cover live tasks. The controlled feedback experiment requires identical initial states and weights. [699](notes/699_results.md) and [705](notes/705_primary.md) already cover enterprise adaptation and retrieval. Claims about execution require an actual resettable verifier.
- [couple833](src/couple833.py), [turn851](src/turn851.py), [repeat852](src/repeat852.py) and [separate915](src/separate915.py) support matched schedules and score contrasts. Vary order and initialization separately. Forecast with both retrieval hits and the signed gradient. Compare calibrated and uncalibrated gains with matched decoders on both sides.
- Never train on a rejected call's label. One observed display per request leaves no within-record freedom if both aid marginals must stay fixed. Use a separately charged factorial branch. In later waves separate identical-history updates from trajectories that generate their own future successes. Record preselection propensities, zero-success tools, failed attempts, all costs and score by fixed policy.
- All 6,672 eligible STE requests have been assigned. Reuse earlier approved development material only in its intended role. The 878 assessment and the two opened 919 reserves must not become a tuning pool or new independent confirmation. Check for earlier use of other source tasks before labeling them fresh. Preserve all locked files and old results. Keep the two unrelated private submissions isolated.

## Running many jobs safely

- **Check the live account before dispatch.** At preparation `ece` / `coe-gpu` / `coe-ice` supported H100 and H200, 50 submitted jobs per user, 16 hours per GPU job, 960 GPU-minutes per job and 1,920 GPU-minutes in running reservations per user. These limits can change. Stay within site rules and current headroom. The 764 cumulative hours and 22 Dec 02:05 UTC deadline belong to the previous local launcher. Do not reuse or edit `jobs/cl_launch.py` or `src/cl_usage.py` for the new phase.
- **Keep a separate ledger.** The historical baseline is 644.7806 GPU-hours. The new launcher writes nested logs so they are separate from the frozen ledger. `python3 -B jobs/checkin1.py all --status` totals recorded elapsed GPU time for its receipts, including failed jobs with allocations. Add separate submissions and reconciled missing receipts exactly once. Missing accounting rows, partial receipts and preemptions require reconciliation against Slurm. Also track wall limits and pending reservations separately. No annual or cumulative entitlement is inferred from the visible limits.
- **Use finite waves.** The launcher takes one GPU fit and one dependent CPU verifier per row. It starts with a conservative eight active or pending GPU slots and checks queue room including both kinds of jobs. Adjust planning concurrency only against live capacity and limits. The first batch uses H100. The general manifest accepts H100/H200. For long chains, separate CPU-only analysis or other resource shapes, write appropriately versioned submissions using the same account and record receipts. Use `afterok` for scientific dependencies and validate upstream certificates in the worker. Independent jobs may share a lane without sharing success criteria.
- **Keep the workload on compute nodes.** [GPU wrapper](jobs/run.sh) and [CPU wrapper](jobs/torchbig.sh) unpack the runtime on the compute node. Activate `env/activate.sh` for launcher preflight. The login Python lacks some required dependencies. Monitor personal quota, disk and file counts with `pace-quota`. At preparation scratch used 657.4/1,024 GB and 874,634/1,000,000 entries. Home used 28.1/30 GB. A 7B parent stores about 310 MB before later branches. Forecast peak space, share immutable parents, retain necessary adapters and compress outputs. Do not delete historical work.
- **Respect the site notice and task boundaries.** The ICE login notice excludes Qwen and DeepSeek. Check model ancestry and permitted data use. Use locally available OLMo 2 and Zephyr first, then eligible newer families. Do not use paid external APIs, real business systems or publish artifacts as part of this campaign.

**Manifest example for a later controlled batch.** Once the B run is validated, this pair varies the assigned history at one 7B seed. Extend across seeds and sizes. Save a new manifest outside the launcher's receipt directory, for example `jobs/p202.json`. Each row gives a unique short label, GPU type, GPU minutes, training arguments, CPU minutes and verifier arguments. `{job}` is replaced with that row's accepted GPU ID.

```json
[
  ["x7s1", "h100", 40, ["src/parent921.py","train","olmo7","92101","X1"], 20, ["src/parent921.py","verify","{job}","olmo7","92101","X1"]],
  ["y7s1", "h100", 40, ["src/parent921.py","train","olmo7","92101","Y1"], 20, ["src/parent921.py","verify","{job}","olmo7","92101","Y1"]]
]
```

Preview with `python3 -B jobs/checkin1.py p202 --manifest jobs/p202.json`. Append `--submit` to submit once. Use fresh tags such as `p203` onward. The launcher handles independent GPU/CPU pairs. It does not invent scripts or score results automatically. Build, plant-test and hash each new study before submitting.

**Recovery.** Every sbatch request is logged before it is sent. A client timeout may mean a job was accepted. Inspect `squeue`, `sacct -X` by user, name and time, and the receipt stream. Recover missing IDs in the campaign ledger. If only the verifier is missing, submit that CPU job alone with the actual accepted ID. Never repeat an entire wave to repair one row. If a purportedly successful directory lacks a valid certificate, preserve it, diagnose, and version the rerun in a new destination. Do not overwrite a partial or certified directory. Do not cancel unrelated work. Log each failure, cause, charge and fix. Continue independent work through blocked tracks.

## Durable record and return to Codex

Create `CHECKIN1_PROGRESS.md` at the first submission. Keep it current at every meaningful transition so another session can resume immediately. Record UTC time, study/condition, protocol and code hashes, model, seed, stream/order, split, device, GPU/CPU job IDs, dependencies, states, resource use, output path, certificate, deviations and next ready commands. Use `notes/<id>_pre.md` and `notes/<id>_results.md` for each new study. Append succinct entries to [CAMPAIGN.md](CAMPAIGN.md). Do not edit a pinned protocol or worker in place once queued. Always distinguish plans, submitted work, scheduler completions, verified artifacts and scored results.

Write **`CHECKIN1_RESULTS.md`** after the first interpretable verified multi-seed comparison and external pilot, or sooner for an important contradiction or blocker. Keep it updated as evidence accumulates. Lead with the decision a deployment team should make, then give the evidence for and against each story. Cover the following items.

1. A one-page executive assessment and a table mapping study IDs to claims, controls, task counts, independent histories, effect sizes, paired intervals, uncertainty units, costs and links to certificates.
2. Results for every seed and domain, nulls and reversals, the best cheap baseline, coverage and failure counts. Report native task success, conditional execution and the assignment diagnostic separately. Flag every exploratory choice and the limitations of fixed archives and offline scoring.
3. Current queue, incomplete and failed work, storage, cumulative time, verified versus unverified outputs, exact rebuild commands and three next experiments that could overturn the preferred interpretation. Include a short reading order for Codex.
4. The proposed fresh lock and a record of protected populations. Surface the decision before confirmation. Never select held-out examples or revise an endpoint using outcomes.

Notify the user when a meaningful result or well-measured null is ready for Codex, with the path to the results file. Continue the authorized independent development work. Do not wait for a particular p-value, chase the biggest number or rewrite the manuscript during this experimental phase.
