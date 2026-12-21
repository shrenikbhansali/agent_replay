# Can a continually learning language model still take a correction?

Private research project · 15 December 2026 · experimental draft

**Read [the current paper](paper/continual.pdf) or [the LaTeX source](paper/continual.tex).** The strongest evidence is a controlled timing experiment. The method comparisons and additional domains are in development. The [live research queue](QUEUE.md) records decisions. Study numbers below identify the corresponding pre-analysis plans, score files and execution manifests.

## Why this matters

A service assistant learns a usual destination for requests about a lost card. Tomorrow the destination changes. The correct assignment arrives in the retrieved record, perfectly visible. Will the newly trained model still follow it? A model might pass both old-task retention tests and the new-service exam and still fail that customer. The question concerns the reader even under successful retrieval.

At each checkpoint ask the **same request** under five conditions. D measures the ordinary answer with no record. F requires both a correct answer when the record confirms the default and an appropriately different answer after changing one entry. R requires the confirming record, an unrelated list and a historical review all to succeed. J requires all five outcomes on the same request. F and R overlap. They measure obligations with different deployment costs. No method wins simply by always trusting or always ignoring updates.

## Decision record

The leading claim is about a change in observable behavior during learning. A learner with good retention and acquisition can become less correctable. Timing alone matters when the whole training multiset, order of requests, per-step label histogram, correction frequency, replay and optimizer step count are fixed. This is evidence of an effect of learning history. It does not show that internal information was erased. A reliability estimate learned from past experience can be useful when an update is irrelevant.

| Intervention and scope | CLINC150 | BANKING77 | Paired evidence |
|---|---:|---:|---|
| Full replay, replace empty lists with unrelated records at unchanged training answers. Change in F on new services, OLMo 2 1B | −30.8 | −44.4 | [125](notes/125_126_results.md) · [per split](results/cl/replay_olmo1/paired.csv) |
| Same, OLMo 2 7B | −35.7 | −54.7 | [128](notes/128_cross_results.md) · [per split](results/cl/cross_olmo7/paired.csv) |
| Same, SmolLM2 1.7B | −27.6 | −30.4 | [128](notes/128_cross_results.md) · [per split](results/cl/cross_smol17/paired.csv) |
| Add 256 changed training actions among 12,288 current examples. F gap against empty lists, 1B | −8.8 | −24.3 | [135](notes/135_sparse_results.md) · [data](results/cl/sparse_olmo1/means.csv) |
| Change only timing, put a service first vs last on the same requests. Final F difference, 1B | −24.3 | −27.0 | [137](notes/137_calendar_results.md) · [per split](results/cl/calendar_olmo1/effects.csv) |
| Same timing test on a silent background | −4.7 | −3.1 | [per service](results/cl/calendar_olmo1/units.csv) |
| Spread the same changes over training. J gain over mean blocked order | +9.2 | +6.8 | [trajectory](results/cl/calendar_olmo1/detail.csv) |
| Same, change in J of the worst service in each run | +15.5 | +15.6 | [endpoints](results/cl/calendar_olmo1/means.csv) |

All numbers are percentage point differences, rounded, with no population confidence claim. Three split means per model and corpus, with substantial overlap across splits. Customer language comes from the public [CLINC150](https://aclanthology.org/D19-1131/) and [BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/) corpora. Actions, service policies, orders and update lists are simulated. These are development tests. The calendar experiment uses a separate matched subset of four new services and its own training set. It estimates an assignment effect including cross-service interference.

![Frequency and timing](paper/build/cl_timing.png)

## Evidence that constrains the story

- **Ordinary training can teach the opposite habit.** Resistance improves when paired correction falls. More rehearsal on earlier services is compatible with this effect. [Control studies](notes/123_124_results.md) include no replay, limited replay, action-only transfer and cheap data alternatives. [Adaptations of adapter baselines](notes/125_126_results.md) protect some earlier outcomes without solving the new-service problem.
- **Open names are harder.** With real historical changes from [MQuAKE](https://aclanthology.org/2023.emnlp-main.971/), paired correction on new phrasings falls from 56.5% to 21.8% with the unrelated history. Ordinary archive recall is 99.8%. Only 45 distinct revisions, mostly political officeholders, support 517 chains. [Direct results](notes/129_world_results.md) · [per revision](results/cl/world_direct_olmo1/revision.csv).
- **The service cue is not universal.** Swapping a printed number removes much of one BANKING effect and little on CLINC. Random regrouping fails to explain that difference. [Matched exposure](notes/134_service_results.md) · [negative replication](notes/138_scramble_results.md).
- **A teacher's correction can be right even when its default is wrong.** Two probability queries identify the target of an additive reader after replacing its fallback. The draft includes a sharp noise bound and a feasibility check. Greater accuracy of synthetic labels did not guarantee better learners. Cheaper controls are competitive. [131 and 133](notes/131_133_results.md) · [136](notes/136_catalog_results.md). No claim of a superior distillation algorithm.
- **Some jobs belong in code.** With structured API changes from [LibEvoBench](https://arxiv.org/abs/2606.25402), direct generation did not acquire the skill. An executable patch on the very same model's ordinary answer reaches 97% joint success. [139](notes/139_lib_results.md). This is a negative case for the loss claim and a positive case for an explicit resolver.
- **Real use remains open.** A trusted, well-formed update is assumed. We do not observe deployment traffic, long-run utility, autonomous interactions or the real costs of an incorrect action. An ordinary utility estimate requires those quantities.

## An update that becomes tomorrow's default

The strongest open-answer longitudinal example uses a [public historical dataset](https://huggingface.co/datasets/wepolyu/temporal-knowledge-conflict) with the same 82 positions over five windows. We construct a directory indexed by the initial holder. The model learns the next holder, learns the following holder as a live change and later absorbs that name into its ordinary answers. Will it still act on the next live change? The final names never appear in the unprivileged fine-tuning data. They may be known from pretraining.

| OLMo 2 1B on exactly the same edition-two questions | Ordinary D | Correction F | Resistance R | F on alternate wording |
|---|---:|---:|---:|---:|
| Before assimilating the change |0.0|64.6|0.0|71.1|
| After learning with no sheets on the new edition |98.8|47.6|63.0|51.6|
| After learning with unrelated sheets |99.6|3.7|98.8|6.1|
| After practicing with a name from another post |99.2|75.2|91.9|72.8|

On the final edition the unrelated-history reader gets every ordinary familiar question right, yet gets only one of the 246 correction pairs across three runs. It was already very weak on these pairs before training on that edition. The measured loss occurs earlier. A generated post key plus an exact resolver gets every final obligation right. The task supplies training for the key. [Study 142 and limitations](notes/142_directory_results.md) · [all 204,180 answers](results/cl/directory_olmo1/raw.csv).

Practice is promising with caveats. In the service streams, [study 140](notes/140_pair_results.md) gains 27.7 and 40.8 points of joint success over unrelated lists at full old rehearsal. A simpler lexical heuristic comes close. In the historical test, shuffling exactly the same practice examples lowered joint success by 18.7 points, with a wide 6.1 to 36.6 point range. This shuffle also changes which examples share a batch.

The [personalization audit](notes/145_style_results.md) illustrates the risk of shortcuts. In our two-answer extraction from synthetic HorizonBench profiles, the longer reply is the earlier answer 91.9% of the time. Ordinary answers in this adaptation can be predicted without learning anything about the user. This is a limitation of the constructed experiment.

## Reproduce and inspect

The execution unit is a single, finite job. Original user documents remain in the parent directory. The separate archive in ../autoresearch retains its own frozen protocol. This directory contains the continual-learning experiments and an earlier, separate research stream, [the audit draft](paper/rare.pdf). Its scores and data are excluded from the continual-learning effects.

- [Budget and scope](notes/122_scope.md) · [initial protocol](notes/123_delta_protocol.md) · [chronology protocol](notes/137_calendar_pre.md). Every study has a dated note under notes. Failed predictions stay in their respective results.
- [Accelerator and CPU ledger](results/cl/allocations.csv) · [earlier charged allocations](results/allocations_121.csv). Run `python3 src/cl_usage.py` from this directory to refresh state and charged seconds on ICE. Terminal times account for setup, failed attempts and repeated verification. Other reports distinguish nonpadding tokens from the allocated hours.
- `logs/cl_<number>*_commands.txt` records the complete accelerator invocations and job IDs. `logs/cl_eval_commands.txt` lists CPU commands, including dry checks and reports. For each run, see `runs/<study>_<settings>_<job>/` for copied source files, hashes, configuration, aggregate metrics and raw outputs. Reusing all literal Slurm arguments from an old experiment is inappropriate because job dependencies and deadlines expire.
- On a provisioned ICE CPU node, `python3 src/cl_calendar.py` checks the schedule equalities. `python3 src/cl_calendar_report.py` independently reconstructs the 1B score cells from saved logits. `python3 src/cl_calendar_cross.py olmo1` verifies 1,260 aggregates using the service-level history. `python3 src/cl_time_figure.py` draws the two chronology figures. `bash paper/build.sh continual` builds the PDF. The archived model revisions, activated package versions and data manifests are local under env and external. No external service has the private drafts or experiment data.
- The public papers in refs and code snapshots in external/cl-code are for reading. Each source snapshot has a companion JSON with commit, tree, file object IDs and acquisition information. Licenses and redistribution eligibility differ. No downloaded research code is imported as an experiment dependency. For redistribution build a manifest and include only permitted materials.
