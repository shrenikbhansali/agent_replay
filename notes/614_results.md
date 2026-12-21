# Three incompatible definitions of a held-out task

20 December 2026 • [Plan with preliminary observations](614_pre.md) · [Audit code](../src/protocol614.py) · [Locked counts from job 7849408](../results/program/614/verified.json) · [Protocol comparison](604_literature.md)

## Household requests

The public [Skill0.5 training script](https://github.com/JasonZhujp/Skill0_5/blob/703e635619901c9c84f76caff0907a37d1a262a8/scripts/train_alfworld_ood.sh#L106-L113) and [task mapping](https://github.com/JasonZhujp/Skill0_5/blob/703e635619901c9c84f76caff0907a37d1a262a8/agent_system/environments/env_package/alfworld/alfworld/agents/environment/alfred_tw_env.py#L16-L21) exclude heating, two-object placement and looking under light. [Skill0.5](https://arxiv.org/pdf/2605.28424), §4.1 and Appendix D, also provides new task-specific skills at inference. [Evolving-RL](https://arxiv.org/pdf/2605.10663) includes heating in initial training and permits a subsequent adaptation phase. Make both the task partition and the deployment support explicit.

| How many of our ALFWorld games qualify? | Initial under Skill0.5 | Later under Skill0.5 | Initial under Evolving-RL | Later under Evolving-RL |
|---|---:|---:|---:|---:|
| Full training archive | 1,973 | 1,580 | 2,432 | 1,121 |
| Initial demonstrations | 60 | 60 | 80 | 40 |
| Six acquisition blocks | 288 | 288 | 384 | 192 |
| Recurring development panel | 60 | 60 | 80 | 40 |
| Reserved transfer rooms | 201 | 151 | 284 | 68 |

Use the four-to-six split for the first extension test. Add heating as a third incoming type in the sensitivity study. Report an externally supplied new skill separately from one distilled from observations. [TrackRL](https://arxiv.org/pdf/2610.25126), Appendix A, uses a frozen library and **128 sampled games per split** despite referring to the full 140 and 134. It also compares skill-assisted and unaided deployments. Retain both deployments and all games for our eventual official report. [HarnessWeaver](https://arxiv.org/pdf/2612.16328), §4, uses 70 valid-unseen tasks in successive batches. Its final reassessment is a separate endpoint from a first encounter.

## Shopping

The ordered six lists in [Skill0.5](https://github.com/JasonZhujp/Skill0_5/blob/703e635619901c9c84f76caff0907a37d1a262a8/agent_system/environments/env_package/webshop/envs.py#L27-L63) and [SkillScaffold](https://github.com/Vaidurya00/SkillScaffold/blob/10d9a155004b0951028822e028fc65cb975ee891/benchmarks/webshop/env/webshop/prepare_data.py#L26-L45) match exactly across **55 literal keywords**. Both use priority and substring matches. Our [earlier counts](606_results.md) therefore apply to this categorization too. Of 6,571 filtered training requests, 849 match the three later categories, including 279 without a corresponding complete word under our lexical check. Identical rules do not imply identical requests.

The [Skill0.5 preprocessor](https://github.com/JasonZhujp/Skill0_5/blob/703e635619901c9c84f76caff0907a37d1a262a8/data_preprocess/preprocess_webshop_ood.py#L50-L114) uses the full products, human requests, seeded shuffling and a combined evaluation pool of indices 0–1,499. [Appendix B](https://arxiv.org/pdf/2605.28424) reports 3,320 training, 454 in-distribution and 207 out-of-distribution validation examples after sampling. Keep all 1,500 indices outside development here. No feedback from a merged validation pool can be used before scoring a frozen original 500-request test.

## ScienceWorld

Our [pinned build](523_results.md) reports **7,207** variations across 30 task types. Applying its [source rule](https://github.com/allenai/ScienceWorld/blob/e8216d6044e8e39be9fcb185e3b2dfb602584b52/simulator/src/main/scala/scienceworld/runtime/pythonapi/PythonInterface.scala#L181-L192) separately to each type yields 3,592 training, 1,796 development and 1,819 test variations. Taking up to ten test variations per type gives **271** on this version. Report that count if using this cap. [SwiftSage](https://arxiv.org/pdf/2305.17390) reports 270. Bare names of tasks or a common sampling rule alone cannot certify matched evaluation.

| Training source, interpreted on our build | Distinct pairs | Native training outside AgentCL | Native training reserved for AgentCL | Native development | Native test |
|---|---:|---:|---:|---:|---:|
| [SkillNet train indices](https://github.com/zjunlp/SkillNet/blob/b3f1b51fe44be74ce3303d63899f6a2ec0c59874/experiments/src/scienceworld/data/train_indices.json) | 1,483 | 1,061 | 65 | 357 | 0 |
| Candidate mapping of the [96 EviSkill indices](https://github.com/Zhouyaner/eviskill/blob/896dbcb75b94d09dc5330e1cc6dcadb864244e77/scripts/build_scienceworld_split.py#L13-L23) directly to those rows | 96 | 74 | 8 | 14 | 0 |

All 1,483 name and index pairs mapped into the current simulator. The candidate mapping gives exactly four examples per family across 24 families. The [official builder](https://github.com/Zhouyaner/eviskill/blob/896dbcb75b94d09dc5330e1cc6dcadb864244e77/scripts/build_scienceworld_split.py#L67-L112) expects dictionaries in an intermediate SkillNet-derived manifest with its own fingerprint. Its correspondence to this array of pairs remains unverified. This second row measures compatibility under an assumption. It cannot diagnose the actual training inputs of EviSkill. More generally another split or version may deliberately allocate native development examples for learning. These counts concern our exclusion policy only.

A ten-per-type cap gives **211** on the 24 families represented in SkillNet training, consistent with the count in [EviSkill](https://arxiv.org/pdf/2610.05030), Appendix on data splits. That subset excludes unknown-substance melting point, all three inclined-plane types and both genetics types. [MetaDecomp](https://arxiv.org/pdf/2611.33822), Appendix A.1, also has 211 but Table 8 explicitly assigns 23 cases to forces and 15 to genetics. It measures final nonnegative-clipped partial credit. [AutoRefine](https://arxiv.org/pdf/2601.22758) uses 144 test variations in only two families, boiling and thermometer use. A claimed 211-task replication requires an exact version, manifest, interface and grading convention. No validation or test rows were accessed. No training data from these lists have been admitted.

**Decision.** Use the native variation split with the AgentCL reservation applied first, then our own development exclusions. Report the 30-type native evaluation separately from any published subset. Specify the simplifications and step cap. For example, [SkillNet](https://github.com/zjunlp/SkillNet/blob/b3f1b51fe44be74ce3303d63899f6a2ec0c59874/experiments/scienceworld_run.py#L192-L205) requests easy mode. Training IDs alone do not establish the observation or action space.
