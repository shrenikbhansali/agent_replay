# How to distinguish a skill learned in weights from one that was never available

20 December 2026 · [Previous check](737_literature.md) · [Pre-specified transition test](742_pre.md) · [Household extension](751_pre.md)

## The closest overlap

Wang et al., [Beyond Gain](https://arxiv.org/abs/2610.32322), study when a model no longer needs a supplied procedural skill. They raise a decisive objection to an inference from a small aided–unaided gap. The model might succeed in both cases, or it might fail in both. Their [retirement code](https://github.com/EverMind-AI/SkillCorpus/blob/f9099647cf7e236230f4d2949b9016bccf9bdc89/skillcorpus/lifecycle/retire.py#L47-L75) uses the unaided level and evidence that a witness model benefited from the skill. Near a threshold it can request additional tasks. This directly overlaps the idea of using the score difference as a criterion for retirement. We cannot claim to be first to diagnose redundant skills. A stored demonstration can also be an answer key. It does not have the same meaning as a general procedural specification.

The decision in our setting is narrower. We observe the **same request, memory and available actions before and after a known model update**. The earlier model can serve as a within-history witness to the usefulness of the demonstrations for that particular request. Track factors that may prevent interpreting a transition from aided-only to both as generalization.

1. Did the answer itself appear in a stored demonstration? In another teaching record? Is a payload absent because this tool has no arguments?
2. Is there an independent request with a different binding or plan? Do the *remaining* failures move in the opposite direction at the same time?
3. Was the final availability of an earlier skill determined by the style of later rehearsal while keeping its introduction unchanged?
4. Can a harness predict the benefit without any success label on the current request? What is the cost of running the checks before it acts?

[SKILL0](https://aclanthology.org/2026.findings-emnlp.215/) reports learning from skills during RL on ALFWorld, search QA and WebShop. Its [curriculum manager](https://github.com/ZJU-REAL/SkillZero/blob/1980cd589036ec9f04c64749bbd317a8dd0eef7a/agent_system/environments/curriculum_skill_manager.py#L116-L174) aggregates changes in task success by skill, filters negative deltas, ranks the remaining skills and bounds how many are active. A claim that skill use should decline during training or be selected by feedback would have substantial prior art. A stronger test is to change the pairing of rehearsal prompts with skills at a fixed point while retaining the same evidence and batch counts. If feasible, cross this manipulation with a deployment policy that never sees task labels.

## Competing evidence and experimental choices

| Paper | Relevant evidence | Consequence for this study |
|---|---|---|
| [SkillMentor](https://arxiv.org/abs/2607.27360) | AppWorld and BFCLv3 with a frozen executor and no human training data. | Include the strongest memory-only control and disaggregate any new improvement from the changing model. |
| [Managing Procedural Memory in LLM Agents](https://arxiv.org/abs/2606.23127) | Tests transfer of procedural knowledge across tasks, roles and model backbones. | A new wording or a different surface rendering of the same approved response gives limited evidence of task transfer. |
| [AtomSD](https://arxiv.org/abs/2610.26926) | Studies procedural self-distillation on ALFWorld, ScienceWorld, WebShop and StableToolBench. | Evaluate independent environments and include a static policy that always uses the same examples. |
| [On the Fragility of Self-Improving Agents](https://arxiv.org/abs/2608.18066) | Compares runs and changes task order on WebArena, VisualWebArena and SCUBA. | Keep curriculum order variation separate from model seed variation, and do not pool repeated test tasks as independent. |
| [Memory-Centric Continual Learning for AI Agents](https://arxiv.org/abs/2610.29357) and [Modular Memory](https://arxiv.org/abs/2603.01761) | Articulate the need for an agent to combine different stores while learning over time. | The general direction alone supplies little novelty. Identify and causally manipulate a dependence that such a system can create. |

Local read-only code selections include [the skill lifecycle checks](../external/cl-code/EverMind-AI--SkillCorpus/skillcorpus/lifecycle/retire.py) and [the skills curriculum](../external/cl-code/ZJU-REAL--SkillZero/agent_system/environments/curriculum_skill_manager.py). Both commits and the downloaded papers are recorded in the links above. We inspected their source, with no outside model launches or dataset execution. These include preprints, and the review is targeted.

## Decision

Use the fixed pre/post table, all four transition states, and exact strata for stored responses and new nonempty calls. Require stronger data where the overwhelming majority of calls need new arguments. Keep an aided-only to both transition as a witness to a particular competence under an observed update. The data alone cannot establish that an earlier read caused the later unaided ability. That claim needs a controlled change to what the agent is allowed to see during practice.
