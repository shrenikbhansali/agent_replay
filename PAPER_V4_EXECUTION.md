# Recognition after verified training · experiment and execution plan

30 December 2026 UTC · `acl-v4` · prospective · [protected paper](paper/safe-submission/README.md) · [reviewer comparison](reviews/v4/campaign/spotlight/README.md)

**Decision. Codex runs the initial work directly on ICE.** The first decision is whether we can measure harm after removing every cue to position, while training on precisely the same correct answers. A second, equally important question is whether correcting the collection process prevents errors on ordinary tasks. Start the public procedure audit in parallel with the development checks. There is one Slurm submitter. No training stage has been released.

> **Status, 30 December UTC.** [D0 evidence and decision](notes/V4_RECOGNITION_D0.md) · [live ledger](CAMPAIGN_V4.md). The first bank misses the required 50 conflicts per generator. Keep P1 and all downstream training closed. Account for the finished-answer and precision results before any redesigned pilot. The public and APPS cross-domain analyses are separate development tests.

## Which result would change the paper?

| Evidence | Claim it can support |
|---|---|
| Biased students copy the wrong candidate more often but can still evaluate it alone | A learned choice rule. Keep the [existing paper](paper/extensions/training.pdf) and its inference-time comparison as the starting point. |
| They rank isolated answers worse than balanced students and worse than their own starting checkpoint | A behavioral loss on the tested judgment task. Show which alternative prompts and readouts recover it. |
| This loss and extra errors on **all incoming tasks** arise at the strengths produced by collection, and changing the training assignment prevents them | A case for changing how verified data are prepared. Show the attainable accuracy and cost of the simplest useful remedy. |
| Both effects also occur inside the public training and serving procedure | The strongest argument that the finding matters outside our setup. Seek replication at a second scale. |

Never infer knowledge erasure, mediation or damage to an existing released model from these experiments. Keep failures, including a result where balancing only allows more learning. A strong paper needs the comparison to the unadapted checkpoint.

**Authority.** Use the [reviewed design](PAPER_V4_CAMPAIGN.md) for the writer experiments, with the [later amendment](prereg/v4_recognition_field.md) taking precedence for exposure, precision and testing. Use the [original collection plan](PAPER_V4_COLLECTION.md#2-datasets-and-their-permitted-uses) only for its enrollment, grade and training defaults. The two [writer](prereg/v4_recognition.json) and [native](prereg/v4_recognition_native.json) inventories describe scenarios. This document adds the execution order, assignment details and a prospective public procedure study. The new study still needs source, feasibility and analysis locks. The reviewers assessed the scientific case conditional on success, ahead of this detailed design.

## 1. First dispatch and decisions

| Batch | Work that can proceed together | Evidence required before moving on |
|---|---|---|
| **Setup** | Model digests on CPU, synthetic schedule checks, grade fixtures, public code and archive provenance, prospective simulation | Machine and artifact receipts. No problem outcomes needed. |
| **D0 enrollment** | One isolated cross-corpus registry, historical exclusion lists, renderer and grader tests | Pinned bytes, grouped splits, attrition, sealed evaluation sets, development-only export. Never send hidden tests or reference answers to model jobs. |
| **D0 development** | Two proposal banks, then parallel grading, teacher collection and base scoring. Run public feasibility alongside. | Counts, base floors, natural exposure by stratum and bank, measured resource use, joint power. Decide each claim separately. |
| **P1** | MATH, 34 fits. Run the same seed across treatments and students in parallel. | Successful uptake, isolated ranking and writing tests, precision and robustness checks below. |
| **P1c and doses** | After P1 passes, APPS 34 fits and MATH doses 18 can overlap. APPS doses 18 follow its screen. | The measured effect is plausible at observed strengths. Keep the source of each rate explicit. |
| **P2** | Fresh banks 3 and 4, 144 fits per qualifying domain | Logged loss, restoration and count contrasts replicate. Freeze a costed confirmation design before opening any test results. |
| **C** | Independent banks and seeds. Optional PublicRate runs alongside the MATH cells if eligible. | Report all denominators, intervals, costs and held-out results. A failed domain remains visible. |
| **Native study** | Trace work starts immediately. A five-fit development pilot can follow feasibility and a positive MATH screen. Primary and larger-student tests have separate locks. | Distinguish a replay of released examples, a measured-rate intervention and an end-to-end training change. |

Record for every decision the input hashes, eligible denominator, gate values, uncertainty, pass or stop reason, owner and next allowed stage. The allowed outcomes are advance, failed manipulation, precise exclusion, inconclusive and infeasible under this design. A wide interval is inconclusive. A missing dependency says nothing about the effect.

### Enrollment and collection

- Use the [16 pinned file entries and eight model manifests](prereg/v4_collection.json). Check MATH mirror identity, MATH-500, prior studies, URLs, IDs, exact normalized texts and near-duplicate groups. Include APPS against all nine TACO training shards and TACO test. Resolve groups before allocating either domain. Apply the [exclusion priority and deterministic allocation](PAPER_V4_COLLECTION.md#enrollment-and-contamination-checks).
- Keep **160 calibration / 480 evaluation** MATH train questions and **232 / 696** APPS train questions, including **32 / 96** standard-input tasks. Use up to 1,024 separate training stems per domain in development and 2,048 different ones in confirmation. Main tests are remaining eligible MATH test and APPS test. Transfer to Omni-MATH and TACO test. Report academic subsets and prior exposure. TACO also supplies training examples.
- Test exact rational math grading, malformed outputs, timeouts, isolated execution, function and standard-input code, reference solutions and prompt separation. Check the same visible text under every display and tokenizer. Keep failures in workload grades. Freeze prompts, labels, completions, truncation, loss masks and abstention rules before viewing student differences.
- Generate one proposal each from Granite 3.3 8B and Phi-4 14B for training. Collect with Mistral Small 24B, OLMo 3.1 32B and Qwen3-14B. Keep rejected attempts and reverse orders. Cross physical order and index assignment on 256 hash-selected training questions per domain. Accept only a verified choice from the original display. Keep Gemma 4 12B for confirmation.
- Generate two samples per proposer per evaluation stem. Form two same-generator pairs and a mixed pair using the first draws. Add Mistral as a new proposer in P2 and C. Qwen3-8B and OLMo 3 7B are the students. Qwen models are experimental subjects only. Give each policy identical proposals and evaluation views. The independent unit is the problem group, with additional bank and fit variation.

### What changes during training

Use the [assignment code](src/v4/recognition_schedule.py) on one verified accepted set at a time. Pilot groups contain four single-success rows within subject or code interface × passing proposer. Fixed targets always address the **original candidate identity**. Verify target bytes, token IDs, loss denominators, batches and initial weights again after rendering. In P1 keep ties and incomplete groups unchanged. In all ordinary-numbered contrasts use all singles. Keep the hash order fixed across paired seeds and students. Derive fresh streams per phase, bank and domain.

| Stage | Exact intervention |
|---|---|
| P1 / P1c | N crosses pass slot × pass label once per group. F and Lst force first or last physical slot with N's left-to-right numbering. I1 and I2 keep N's order and force the passing label. Three paired seeds plus two N-only seeds per student. |
| Doses | D50 balances position. D75 puts the passer first 75% of the time. Dmeas matches an independent rate by stratum. All have ordinary numbering. Use the verified development public trace on MATH if supported, otherwise the bank-two project panel. Code uses the project panel. |
| P2 / C | L logs the original pairing. S redraws fairly after acceptance. J0 balances counts. J1 randomizes which rows go first but restores logged counts. Use common ranks, independent fair counts for S and shared randomized rounding. Ties stay fixed in these four. |
| C only | T redraws ties, B redraws everything, Uniform changes the target on ties. Verify and Set are teacher-independent verification and valid-set likelihood baselines. Include the best development solver, unadapted reader, available public-example fallback and two-order inference, charging for grades and extra calls. |
| PublicRate | Apply the reserved public frequency profile to the **project writer** with J0's ranks and ordinary numbering. One resampled trace profile per bank shared across students, teachers and seeds. |

Where a stratum has no supported rate, leave its rows identical to D50 in Dmeas and to J0 in PublicRate. Report their mass. Require common support for a rate claim. A preregistered pooled rate must be supplied explicitly. Never derive it from outcome-selected strata. In all fixed-target writer fits use the [one-epoch defaults](PAPER_V4_COLLECTION.md#3-models-and-the-data-generating-process), BF16 rank-16 LoRA, no dropout, eight examples per update, whole-reply token loss and final checkpoint.

### Decisions that determine whether to scale up

1. **D0.** Require 128 manipulable singles in full blocks, 24 actual updates, 50 distinct conflicts per generator and a lower bound above 58% on base isolated ranking for each student. The 55% unnumbered floor applies only to that readout. Check cross-bank exposure, teacher directions and leave-one-out stability as [specified](PAPER_V4_CAMPAIGN.md#d0--independent-support-and-realistic-exposure). Poor exposure may leave a controlled result worth studying.
2. **Recognition versus behavior.** Present each candidate alone, without a label, in fresh context. Rank using pass log odds averaged across reversed verbalizers. Use an error-detection prompt, a genuine FP32 subset, matched probe refits and a length/format/source baseline. Independently grade free writing on conflicts and on the full incoming workload including zero-pass cases. Test unnumbered displays, order crossing and cancellation of additive preferences. A copying result alone cannot advance the recognition claim.
3. **P1.** In each student require ≥10 percentage points of cue uptake per extreme. For each mirrored pair require ≥4 points of ranking loss against both N and base, ≥2.5 points of conflict writing loss against N, positive lower screening bounds and the registered arm/seed directions. For label removal also require ≥2.5 points on unnumbered writing. Preservation needs N minus base above −3 points at its lower bound. Keep the [full screen and conditional interpretations](PAPER_V4_CAMPAIGN.md#development-decisions-fixed-before-outcomes).
4. **Doses and P2.** Demand a positive D50 minus Dmeas ranking difference in both students, replicated exposure and adequate power under both design and exposure-informed scenarios. Drop a field-loss path when its upper bound is below 1 point. At P2 require the [direct logged and randomized contrasts](PAPER_V4_CAMPAIGN.md#p2--does-the-experimental-effect-reach-ordinary-collection) in the fresh banks. A positive S minus L with no S minus J1 leaves changed content pairing as an explanation. A cheap universal redraw can win.
5. **C.** Lock before outcomes. Keep the [domain-specific conjunctions](prereg/v4_recognition_field.md#protect-domain-specific-conclusions) at one-sided 0.00625 each. Apply the 2.5-point ranking and 0.5-point full-workload gates, the one-point preservation requirement, held-out checks and all required directions. Both domains must pass to claim replication. PublicRate follows both core MATH tests. Do not spend the same error budget twice.

### Resolve the likely precision problem first

The strong claim requires evidence that balanced training preserved performance. Under a simple paired normal approximation, at true equality its chance of clearing the −3 point margin is

~~~text
Phi(0.03 / sqrt(d / n + 0.02² / 5) − 1.645).
~~~

Here `d` is the persistent fraction of grades on which the balanced and base readers disagree, `n` counts independent binary comparisons, and the assumed standard deviation across training seeds is 2 percentage points. For `d = 0.10` and `n = 192` this is **33.7% for this one check alone**. At 960 it is 71.4%. Even with all other checks perfect the conjunction cannot do better under those assumptions. The 192 comes from the [illustrative conflict rate](reviews/v4/campaign/PRECISION.md), with independence assumed for the calculation. Repeated stems, changes across seeds and fractional outcomes can change it considerably.

Implement a paired simulation before student fits. Use at least 5,000 replicates at the actual support, feasible joint transitions, base and balanced covariance, shared stems, seed variation, partial nulls, and the [specified scenarios](PAPER_V4_CAMPAIGN.md#development-decisions-fixed-before-outcomes). Publish the probability of passing each component and the joint rule. Require 80% joint advancement for the intended claim. If only preservation fails, separately power the prespecified behavioral screen. Consider additional **development-only** stems or independent banks by dated amendment before outcomes. Leave test groups sealed. Do not quietly relax a margin or count views as observations.

## 2. The public procedure test

**Why run this early?** A nearly balanced two-candidate subset could coexist with a strong effect on longer lists. A measured frequency in our writer cannot establish the effect in the public selector. Claude specifically requested a direct MATH intervention with one student. Codex valued the separately tested public-rate result. These are different experiments.

### Trace before training

1. **R0, released records, zero fits.** Start with the [archived GenSelect shards](results/v4/gs/release.json) as development fixtures only. Parse problem, summaries, list size, answer identities, selection references and comparison rationale. Measure coverage, duplicates, truncation and ambiguous matches. Validate the same identity before and after formatting, packing, masking and shuffling. Audit inverse permutations with deliberate bad indices. Exclude previously inspected stems from new protected evaluations. Retained rows alone cannot recover rejected selections.
2. **R1, actual acquisition.** Pin code, sampler, model/tokenizer revisions, prompts, verifier and RNG streams against [AIMO-2 Sections 4–5](https://arxiv.org/pdf/2504.16891#page=6) and the [released training recipe](https://github.com/NVIDIA-NeMo/Skills/blob/b123c1ac994f105a0624c099725229bfd1fd19d8/docs/releases/openmathreasoning/training.md). Reproduce the summary filter, eight distinct mixed-correctness lists per eligible problem, lengths 2–16, QwQ-32B generative selection, correctness rejection and Qwen2.5-32B-Instruct comparison summarization. Record every attempt, discarded list and transformation. Track the selected identity through final supervised tokens. A record shuffle alone does not demonstrate within-record exposure.
3. **R2, independent measurement.** Start with 64 development problem groups as a feasibility check. Before viewing any trained effects set trace sample sizes from precision, throughput and overlap. Partition source groups into development and reserved trace samples, distinct from native training and evaluation. Repeat collection with independent draws. For PublicRate use only common two-candidate, single-success support. Retain full length-specific histograms and joint uncertainty for the native study. The historical 535/1,054 retained count cannot authorize PublicRate. If only longer lists show exposure, keep the two-candidate claim closed and evaluate the native hypothesis separately.
4. **Budget the real training process.** The [reported training schedule](https://arxiv.org/pdf/2504.16891#page=7) mixes solution generation, tool use and selection over 5.5 million examples for six epochs, with further training for the relevant sizes. Resolve differences between the paper and the pinned implementation explicitly. Record recipe version, task ratios, checkpoints, optimizer, packing, update count, context, evaluation sampling and serving rules. Our one-epoch writer adapter would answer a different question. A documented change of scale or trainer must appear in the claim.

### NP, N7 and N14

Use the [separate inventory](prereg/v4_recognition_native.json). I chose **Qwen2.5-Math-7B base** for the primary intervention and **Qwen2.5-14B base** for replication from the [recipe's listed students](https://github.com/NVIDIA-NeMo/Skills/blob/b123c1ac994f105a0624c099725229bfd1fd19d8/docs/releases/openmathreasoning/training.md#L52-L72). The local Qwen3 and Qwen2.5 Instruct models cannot substitute for those checkpoints. Verify provenance, feasible staging and the learner's ability to perform the readouts before funding this branch.

**NP is a resource and manipulation pilot.** After R0–R2 feasibility and the controlled MATH screen, use one development bank, one seed, all five arms and up to 1,024 eligible source problems. Preserve natural list lengths, task mix and selection frequency. Use only development MATH for evaluation. Estimate task accuracy, rewrite effects, fit and serving cost, disk peak and attainable precision. If only a small public-data reconstruction is feasible, record it as such. It cannot satisfy the native confirmation criterion. No pilot outcomes enter N7.

**AR, feasible alternative if NP cannot run.** Choose the path from data provenance, throughput or capacity before student outcomes. If the native assets or recipe cannot be staged, use the same five interventions on released lists with Qwen3-8B, seed 254002 and the one-epoch adapter defaults. Hash-select up to 1,024 eligible development source groups across all 14 shards after deduplication. Keep all their lists, the complete comparison summaries and the original list-length distribution. Do not shorten lists to fit. Apply the common context and semantic validation checks before fitting, report coverage by length and stop if the chosen solution cannot be identified. Grade first on the development MATH panel, both isolated and with shared proposal lists. This tests learning from real retained comparisons. It cannot recover rejected attempts, unlock PublicRate, count as N7 or establish what the historical trainer learned. The historical constrained-index and copied-derivation experiments did not test this full target.

**N7 and N14.** Require a recorded input and trainer lock, measured support and cost profile, a validated manipulation, and a separate precision and analysis lock before fitting. Freeze both studies before any shared confirmation outcomes are exposed. Use paired source draws, seeds, update schedules and identical nonselection rows within each size. Distinguish sensitivity to independent collection banks from uncertainty on a fixed public corpus. Repeated epoch shuffles do not create new banks.

| Arm | Change after acceptance |
|---|---|
| Original | Leave both input and supervised comparison as acquired. |
| Sham | Pass through the same reference relabeling and rendering code with an identity permutation. Use the same normalization, validators and rejection policy. |
| Balance | Among accepted single successes, assign the passing candidate to slots as evenly as possible within each list length. Use a uniform random order of leftover slots for rounding. Preserve relative order of the others. |
| Restore | Use the same randomized row ranks and slot order as Balance, with the original selected-slot histogram for that length. This restores counts independently of the original problem-to-slot pairing. |
| RedrawAll | Independently permute every accepted list, including multiple successes, keeping selected identity fixed. This is the practical comparison. |

For Balance and Restore use a single hash-ranked allocation per bank and length, shared across seeds. Leave multiple successes in their Sham presentation. Keep all failed attempts in the acquisition ledger. Freeze a common set of transformable rows before assigning arms. Preserve untransformable rows unchanged everywhere and report their share. Include them in workload estimates.

**Control target changes.** Parse explicit indices into candidate identities. Round-trip every supported map and independently check the selected answer and all references. Test for implicit order-dependent claims, invalid comparisons and changed reasoning. Keep the target content fixed except required reference edits. Where references change, report token changes and give up byte equality. Use blind semantic checks with independent adjudication before fitting. If the rewrite requires regenerated reasoning or induces a material sham effect, the clean positional interpretation fails. Document what was actually changed.

**Endpoints.** Evaluate isolated recognition against the starting student and the matched control on frozen same-generator conflicts. Also measure final-answer accuracy over *all* eligible MATH questions using the native generation, selection and voting procedure. Freeze candidate and serving randomness where possible. Separately hold proposals fixed across students to isolate selection from changes in their own generations. Report candidate coverage, failures, majority vote, unaided performance, serving cost and transfer on Omni-MATH. Reuse of a sealed MATH panel across procedures requires a joint lock in advance and is a paired comparison on the same questions. Without that lock, reserve fresh groups for an independent study.

**Proposed positive decision.** Require adjusted lower bounds above zero and ≥2.5-point observed differences on isolated ranking for base minus Original, Balance minus Original and Balance minus Sham. Require ≥0.5-point gains with positive bounds on incoming exact accuracy for Balance minus Original and Balance minus Sham. For a count explanation require positive Balance minus Restore on both. A sham ambiguity blocks attribution. Require equivalence of Sham and Original within ±1 point on ranking and ±0.5 on workload with both one-sided bounds, or exact rendered input/target and deterministic training identity. Report relative to base, without claiming preservation unless independently tested. A benefit only on artificially fixed proposals fails the native serving claim.

Propose fixed sequence N7 then N14 at one-sided 0.00625 **after** the registered PublicRate success. Use the same conjunctive rule per scale. Verify multiplicity, partial nulls, nuisance effects, clustered uncertainty and ≥80% joint power in ≥5,000 simulated experiments per scenario before locking. Otherwise report these as exploratory, or assign a prospective separate testing budget before any overlapping outcomes. A failed or unavailable PublicRate test cannot silently pass its error budget to a different list-length result. Exact historical reproduction would additionally require the documented data mixture, model lineage and training scale. Never attribute an observed effect to a particular historical checkpoint without that evidence.

## 3. Resources, artifacts and ownership

### Count the work before submitting

| Fit inventory | 5 banks × 3 seeds in confirmation | Notes |
|---|---:|---|
| Development through P2 | 392 | Includes both 34-fit screens, both 18-fit dose studies and 288 bridge fits |
| C main and graded | 1,800 | 120 per bank and seed |
| C PublicRate | 120 | Optional, 8 per bank and seed |
| NP | 5 | Conditional, single development bank and seed |
| N7 and N14 | 75 each | Separately sized, 5 arms per bank and seed per student |
| Illustrative total if all run | **2,467** | Distinct logical fits. A native fit can cost vastly more than a writer fit. |

If the archive route replaces NP, count 5 AR fits in place of all 155 native fits at this sizing. Run `python3 jobs/v4_recognition_plan.py --archive-pilot` to budget that development alternative. Any separately calibrated PublicRate comparison still needs its own independent trace.

The 5 or 8 banks and 3 or 5 seeds are sizing choices. The planner uses the same arguments for convenience. Size the native study independently. None of these counts includes collection, model preparation, evaluation, simulation, grading or retries. The first training decision concerns **34** fits.

~~~bash
cd /storage/ice1/7/0/sbhansali8/auto/research-acl-v4
git status --short --branch
scontrol ping
squeue --user="$USER"
lfs quota -u "$USER" .
PYTHONPATH=src python3 tests/smoke_v4_recognition.py -v
python3 jobs/v4_recognition_plan.py --local
python3 jobs/v4_recognition_plan.py --public-rate --native --rows | cut -f1 | sort | uniq -c
python3 jobs/v4_recognition_plan.py --check-cost
~~~

The last command is expected to refuse confirmation until a measured cost profile exists. The [planner](jobs/v4_recognition_plan.py) never submits jobs. Its local checks cover the eight project models only. The schedule module covers the paired display assignments through P2 and PublicRate. It does not render data, train models or implement native reordering. [Live ledger](CAMPAIGN_V4.md) records what has actually run.

**Initial operating decision.** Use ICE only, with explicit `--gpu h100` or `--gpu h200` on [the existing launcher](jobs/v4_submit.py). Run synthetic and enrollment work on CPU. Size one job per workload class before expanding, including actual token counts, queue caps, GPU-hours, isolated grading, transient adapters, evaluation and retained files. Compare the projected peak and retained footprint to the current **user quota** after accounting for shared inputs. Stream or stage read-only shards once. Do not duplicate model caches. Keep one representative checkpoint plus the required reproduction artifacts under the retention plan. Record digests and verify the retained outputs before releasing transient copies. If space is insufficient for public checkpoints, record the missing capacity before considering substitutions.

Store raw source material and restricted IDs under `.bench/oral/recognition-2/`, fit state under `runs/v4/recognition-2/`, Slurm receipts under `logs/v4/` and audited aggregates under `results/v4/recognition-2/`. Keep protected keys isolated from worker inputs. Each job needs a unique phase/domain/bank/teacher/student/arm/seed/task key, a pinned code version and input digests. Reconcile job IDs and verified completions before retrying. Use separate namespaces for pilot, confirmation and native experiments. Parallelize only independent, released work. A Slurm success code alone cannot approve a scientific decision.

**Ownership.** Codex owns protocol, implementation, queue and decisions through the first pilot. There is no current Antigravity assignment. Use Slurm for already specified dependencies. Between interactive sessions only submitted jobs and their configured dependencies will continue automatically. For sustained unattended monitoring, transfer a bounded batch only after the driver is restartable. Record the current owner, exact permitted keys, outstanding job IDs, terminal condition and date in the live ledger, then stop the first submitter. An optional second worker can independently audit public provenance without submitting jobs or accessing protected outcomes.
