# ICE launch of the Outstanding Paper experiments

**[Latest experiments and interpretation](../../../reviews/v4/conditional/ADVICE.md)** · [Numerical student protocol](../../../prereg/v4_suggestion.md) · [Wording controls](../../../prereg/v4_advice_language.md) · [Current ICE snapshot](launch.json)

**[New experiment plan and review synthesis](../../../reviews/v4/conditional/README.md)** · [Archived evidence](claim-checks.json) · [Completed no-advice study](absence.json) · [Current queue snapshot](launch.json). The later studies add a three-seed grid, a five-seed prediction and a two-teacher test of filtering without ties.

**[Latest student results and research decision](../../../reviews/v4/inheritance/README.md)** · [New no-advice jobs](absence-jobs.json) · [Retrospective checks](fallback.json). The launch notes below describe the earlier state of the campaign.

31 December 2026 UTC · [Reviewer recommendations](../../../reviews/v4/branches/outstanding/README.md) · [Slurm snapshot](launch.json) · [Input evidence](enrollment.json) · [Control calibration](calibration.json) · [Prior pilot](../split-credit/README.md)

**Start with the [new development results and decisions](TEACHER_REPLAY.md).** The first MATH screen stopped at 108 of 120 required problems. The shifted MATH and TACO draws also missed their support thresholds. Those studies stay closed. In a separate comparison on the existing MATH training lists, a teacher chose different passing answers after a reversal on 572 of 1,300 lists. We are testing whether students inherit the effect on all incoming problems. The protected manuscript and its original tag are unchanged.

## Which work has actually been queued?

The [dispatcher](../../../jobs/v4_award_queue.py) keeps a finite list of experiments and submits them to Slurm as capacity and evidence allow. The [current snapshot](launch.json) separates actual Slurm job IDs from studies registered for later release. The original 474 tasks included acquisition, grading, checks, diagnostic inference and CPU summaries, including 52 tasks for the supplementary readout below. The expanded plan has 671 tasks including stopped branches. Counts of submitted jobs, completed analyses and training runs differ.

| New study | Scope | Decision |
|---|---|---|
| [Two-view teacher](../../../prereg/v4_teacher_replay.md) and [numbering](../../../prereg/v4_teacher_numbering.md) | Mistral on anonymous lists, two orders and two numbering schemes | Count changes between passing texts. Separate the effect of reversing physical order from that of relabeling solutions. |
| [Student transfer](../../../prereg/v4_teacher_student.md) | Up to 24 fits and four unadapted evaluations | Release each domain on its own evidence. Measure the effect of relocating a stronger pair on every development question. |
| [Strict composition](../../../prereg/v4_recombine.md) and [execution check](../../../prereg/v4_recombine_sensitivity.md) | First seed and base models, 14 evaluations | The pilot stopped expansion. The execution check diagnoses formatting failures. |
| [Functional composition](../../../prereg/v4_functional_transfer.md) | 18 frozen-model evaluations, no additional fits | On new instructions, execute all 12 inputs. Separate the design seed from the three primary paired seeds. |

[Simple selectors](../../../prereg/v4_teacher_baselines.md) and [TACO public examples](../../../prereg/v4_teacher_public.md) establish practical baselines. [Reader gains and losses](../../../prereg/v4_teacher_outcomes.md) are measured separately after a domain's full student report.

### Original studies and conditions for release

| Study | Potential fits | Release and primary measurement |
|---|---:|---|
| [Existing pilot](../../../prereg/v4_split_complement.md) | 24 already submitted separately | Historical split versus complement and reproduction of the whole-display effect |
| [Fresh MATH](../../../prereg/v4_award_screen.md) | 12 | Accepted choices, distinct ties, independent conflicts and sensitivity check, then logged versus reversed training and natural accuracy |
| [Python controls](../../../prereg/v4_award_controls.md) | 48 | Six histories × two families × four seeds, including changes to computed outputs absent from the prompt |
| [Mixed localization](../../../prereg/v4_award_matrix.md) | 60 | Both earlier decisions, six supported banks, two families, matched control quality, five arms |
| [Simple remedies](../../../prereg/v4_award_matrix.md) | 36 | Only after localization passes, compare redraw, shuffle and both on the original and shifted workloads |
| [Timing](../../../prereg/v4_award_matrix.md) | 24 optional | Only for a split finding with enough later choices, compare first-only and later-only interventions |

The original plan proposed **156 fits** before optional timing runs. Four unadapted or unaided evaluations add no fits. The first two program-control fits ran on H100s. The first dispatcher successor submitted both OLMo live histories for the first seed and two Qwen histories where the rival fails. The first mixed-bank draws were submitted separately as slots opened. These jobs are tracked by the same unique keys.

## What the preflights found

- **MATH.** [Enrollment](../../../prereg/v4_outstanding_dev.md) used the overlap-checked 1,452 previously unallocated numeric training groups, split 650 for acquisition and 802 for development. Granite produces two four-way lists per group. Mistral selects without grades. The first eligible conflict and the first unfiltered list answer different questions. Repeated generations never increase the count of independent problems.
- **APPS.** Of 195 previously unaudited groups in the standard-input screen, 178 reproduced a bundled reference twice. Code acquisition and grading are for calibration only. Of 356 four-way lists, 320 had no passing proposals. Mistral chose a passing answer in 27 lists, including 18 distinct ties. Only 13 unique problems yielded a sole-passer conflict in either draw. This weak support is a serious risk for code. Test the separate TACO bank against its own locked minima.
- **TACO.** Of 6,890 eligible training groups disjoint from APPS, historical work and test-linked groups, 32 of the first 96 passed reference replay. Of those 96, 36 lacked references. We next checked the first 1,536 remaining groups with references. One reference passed once and failed on replay in 8138939. We preserved completed checks and excluded the interrupted case. Recovery 8138985 retained 768, found another 194 eligible, excluded 558 without reproducible passes and 15 with too few hidden tests, and quarantined one. The 384/384 partition is fixed. This restricted workload cannot support claims about the entire benchmark.
- **Models.** Qwen3-8B and OLMo 3 7B remain the students. The available pinned models are Granite 3.3 8B Instruct for proposal collection, Mistral Small 24B for judging, and Phi-4 plus Gemma 4 12B for the held-out proposer shift. These replace the provisional Llama, DeepSeek and Gemma 3 choices. Held out refers to this training procedure. No historical pretraining exclusion is implied.
- **Causal limitation.** Each student got 50% on the initial specification probe, below 65%. Qwen got both versions right on 2/96 pairs and OLMo on 0/96. A difference on passing versus failing rivals cannot establish recognition of validity. The pilot retains its separate competition and non-copying tests. The worst within-triple loss or margin range, averaged across selected triples, still reaches 5.07 for Qwen and 2.59 for OLMo. Difficulty is only approximately matched. [Additional checks](../../../src/v4/award_comprehension.py) on 96 other tables are exploratory. They cannot reverse the failed criterion.

### Free numerical generation failed in the first pair

The two first-seed Qwen histories with an active passing rival (8138967 and 8138968) used identical initialization, target and prompt hashes and 25,920 target tokens each. Both finished all 144 updates and produced 3,072 outputs. In **each** fit, 768/768 code replies parsed and 0/2,304 two-digit replies terminated at the 88-token cap. The latter include unaided cases. A zero rate of observed wrong two-digit answers in this setting would not show successful resistance to bad advice. Keep every timeout in the original analysis.

The [supplementary protocol](../../../prereg/v4_award_readout.md) and [implementation](../../../src/v4/award_readout.py) use fresh generated problems, all 100 two-digit strings, both base readers and all 48 saved adapters. No retraining is required. CPU 8139107 checked both tokenizers, the permitted values and prompt contents. Jobs 8139116–8139119 are the first four GPU submissions. Keep this result separate from free generation. The original numerical endpoint and the original validity criterion cannot be rescued by these diagnostics.

## How to continue

Run the following from the `acl-v4` worktree on ICE. The first command only inspects. The second refreshes aggregate receipts. Both require the local Slurm account and private workspace.

~~~bash
python3 jobs/v4_award_queue.py
python3 jobs/v4_award_receipts.py
~~~

- **Actual queue.** `squeue --me` shows submitted work. `logs/v4/submitted.jsonl` and `logs/v4/award-recovered.jsonl` record receipts. One early submission timed out but was accepted as 8138833. Its ID was reconciled before further work. Job 8138857 started the CPU chain, 8138863 verified automatic submission of successor 8139035 and additional fits. The manager now requests five-minute intervals through check 32 and 12 minutes thereafter, plus queue delays. It reserves space for the other worktree and stops after 360 checks at most, or earlier when no work remains. No persistent login process is required.
- **Limits.** The current QoS caps submissions at 50 including other work, with a concurrent requested GPU-minute limit of 1,920. All new GPU requests target H100s or H200s. Scheduled timeouts and node failures can be retried twice. Application failures are visible and block dependents. The dispatcher will not overrule a scientific stop. A cluster outage, a full account at successor submission or an expired dispatch window can require a restart. Inspect before restarting. `python3 jobs/v4_award_queue.py --start` refuses to duplicate a live chain. `logs/v4/award.stop` pauses future releases, leaving already submitted jobs alone.
- **Current reports.** See [teacher and proposal aggregates](replacement.json), [historical pairs](first-pairs.json), [strict composition](splice-pilot.json), [execution checks](splice-diagnostic.json) and the [functional pilot](composition-pilot.json). The dispatcher writes private results under `runs/v4/award/teacher/` and `runs/v4/award/controls/`. Refresh public aggregates with the receipts command above. Distinguish the primary paired seeds from the pilot.
- **Original reports.** Inspect `results/v4/split-credit/result-joint.json` and `.bench/oral/award/math-bank.json` independently. The new free-generation summary goes to `runs/v4/award/screen/report.json`. Controlled estimates go to `runs/v4/award/controls/report.json`. In `runs/v4/award/mixed/` check `decision.json`, the bank summaries, `matches.json`, `mechanism.json` and any `utility.json` and `timing.json`. Missing reports do not count as null findings. If the families disagree, the prior pilot is unresolved, or the suffix cannot be matched, the mixed scale-up stays closed pending a new design.
- **Evidence boundary.** This is development. A useful repair still needs a prospective, powered comparison with strong cheap methods, training and inference cost controls, unseen questions and a separate locked evaluation. No official test sets, native-pipeline replay, larger student fits or protected confirmation jobs are opened by the dispatcher. Keep raw generations, groups, adapter weights and answer keys off Git.

## Implementation and checks

[Enrollment](../../../src/v4/award_data.py) · [Acquisition](../../../src/v4/award_collect.py) · [Grading and release](../../../src/v4/award_bank.py) · [Training](../../../src/v4/award_train.py) · [MATH analysis](../../../src/v4/award_screen.py) · [Python design](../../../src/v4/award_tables.py) · [Python fits](../../../src/v4/award_control.py) · [Python analysis](../../../src/v4/award_table_report.py) · [Mixed protocol](../../../prereg/v4_award_mixed.md) · [Held-out draws](../../../src/v4/award_transfer.py) · [Matching](../../../src/v4/award_matrix.py) · [Paired comparisons](../../../src/v4/award_mixed_report.py).

[Dispatcher tests](../../../tests/test_v4_award_queue.py) cover exact fit counts, dependency ordering, unique outputs, retries and stops. [Gradient and tokenizer checks](../../../tests/smoke_v4_award.py) passed on CPU 8138817. Real H200 checks 8138818 and 8138819 completed updates, adapter saves, merges and decoding. CPU 8138891 validated fixed-step control inputs for both tokenizers. CPU 8139029 checked [mask assignment, table grading and block resampling](../../../tests/smoke_v4_award_mixed.py). These checks validate implementation behavior. They do not establish a scientific effect.
