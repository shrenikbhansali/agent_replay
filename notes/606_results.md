# A skill split can invalidate a comparison across papers

20 December 2026 • [Plan](606_pre.md) · [Public protocols and versions](604_literature.md) · [Audit code](../src/protocol606.py) · [Receipt](../results/program/606/verified.json) · [Full training check](../src/confirm606.py) · [Membership](../results/program/606/membership.json)

## A comparison that matters immediately

The current ALFWorld pilot studies cover all six skill families, including two-object placement and examining an item under a light. The [Evolving-RL training rule](https://github.com/Fanzy27/Evolving-RL/blob/7ed3d5867b19dbf21a5ddccfea7b77dccfb5346f/src/data/alfworld/split.py#L9-L35) produces 2,432 and 1,121 games in the original training archive of 3,553. Our existing warm 120 include 40 of the latter types. Their 576 acquisition games include 192 more. The 120 recurring probes split 80 and 40. Calling the latter 40 new types after training the current agents would be wrong. The reserved training-room pool contains 284 and 68. Those counts use only membership metadata.

Start a separate four-type experiment from the base instruction checkpoint. Keep the learner, memory, prompts containing worked examples and installed procedures free of the two later types until their first allowed acquisition episode. Give all methods the same human supervision or the same chance to gather their own rewards. Report zero-shot, first attempt, adaptation curve and eventual performance separately. The [paper](https://arxiv.org/pdf/2605.10663) permits learning from the training subset of the two later types at adaptation time. Keep official room tests frozen even while evaluating an online method. Use the existing six-type experiments as development within known families.

## The shopping domain holdout is a different population

Job 7849094 read the literal [SkillScaffold keyword groups](https://github.com/Vaidurya00/SkillScaffold/blob/10d9a155004b0951028822e028fc65cb975ee891/benchmarks/webshop/env/webshop/prepare_data.py#L26-L45) and reproduced their priority and lowercase substring test on our pool of 6,571 filtered **training** requests. The original release [uses 50,000 catalogue items](https://github.com/Vaidurya00/SkillScaffold/blob/10d9a155004b0951028822e028fc65cb975ee891/benchmarks/webshop/env/webshop/prepare_data.py#L60-L100) and indexes separately released subsets. This audit does not infer the contents of those splits.

| Our cohort | Requests | Fall under the three held-out categories | No complete matched word within that count |
|---|---:|---:|---:|
| Filtered training pool | 6,571 | 849 | 279 |
| Initial bank | 384 | 34 | 10 |
| Acquisition | 1,152 | 123 | 45 |
| Recurring probe | 240 | 21 | 9 |
| Reserved training-source transfer | 1,429 | 265 | 80 |

Words here are contiguous strings of lowercase English letters, digits and hyphens. Plurals, compounds and incidental substrings can all contribute. A substring hit alone does not prove incorrect classification. There are 59 matches to multiple groups over the filtered pool. Keep priority order fixed when reproducing this protocol, label the category study separately and include a manual training-only check. For the main WebShop comparison retain the original human request indexing and full catalogue. Under either protocol count every simulator command against the same horizon.

## ScienceWorld training overlap with AgentCL

From [StraTA's public train identifiers](https://github.com/xxyQwQ/StraTA/blob/4d31bb79c16ee0dae350bc85a412575c4e291116/agentgym/agentenv-sciworld/configs/train_split.json) the [registered filter](https://github.com/xxyQwQ/StraTA/blob/4d31bb79c16ee0dae350bc85a412575c4e291116/examples/sciworld/prepare_dataset.py#L15-L99) retains 1,768 of 2,120 unique IDs. The [wrapper](https://github.com/xxyQwQ/StraTA/blob/4d31bb79c16ee0dae350bc85a412575c4e291116/agentgym/agentenv-sciworld/agentenv_sciworld/environment.py#L15-L26) builds a second index from the installed simulator. On the [pinned ScienceWorld build](523_results.md) **all 1,768 task and variation pairs agree**. The 14 supported levels actually give 13 nonempty training levels. In particular, 2-3 has 150 native training variations and none in the registered selection.

The first comparison covered 868 examples in task types with earlier membership manifests. For the other 900, conductivity contributes 450, conductivity of unknown materials 300 and finding a plant 150. In job 7849121 we applied [the simulator's split function](https://github.com/allenai/ScienceWorld/blob/e8216d6044e8e39be9fcb185e3b2dfb602584b52/simulator/src/main/scala/scienceworld/runtime/pythonapi/PythonInterface.scala#L171-L198) at the verified variation counts. Its training rule agrees with all 16 previously indexed study tasks. Every one of the 1,768 is a native training variation. However, **61 are also protected by the published AgentCL stream**. That leaves 1,707 after this exclusion alone. Further development splits and used fixtures still have to be removed. The overlap concerns a hypothetical combination of two studies. Neither paper is being accused of using its own test data.

Use distinct initializations for exact reproductions. For a shared learner remove the 61 before any training, retrieval, example authoring or procedure development and give the reduced population a separate name. Do not pool the 1,768 with SAGA's reported 1,890 training items or the native 1,956 across all fourteen levels. These are distinct specifications. No held-out goals, trajectories, answers, or outcome files were opened by this check.
