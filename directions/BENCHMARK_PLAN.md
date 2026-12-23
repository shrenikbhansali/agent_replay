# When does a better learner make a worse agent?

**Decision proposal · 23 December 2026 · No new runs or evaluation access.** [Direction index](README.md) · [Memory and harness](memory-and-harness/README.md) · [Draft 1](replay-calibration/drafts/replay.pdf) · [Draft 2](verified-successes/drafts/verified.pdf)

## Recommendation

I would lead with **whether learning from a success improves the entire agent once memory, error detection and recovery are available**. A controller can rescue an obvious failure and pass a plausible wrong action straight through. Learning may improve the first action while making the remaining mistakes harder to recover from. That possibility matters to anyone deciding which experiences to store, which to train on and when to let the controller intervene.

The strongest starting observation is [Study 1061](../notes/1061_pilot.md). The model initially failed with misleading examples. A retry without them elicited a correct call. We kept that answer and changed which prompt received training credit. On later conflicts, crediting the original hard prompt helped first attempts and hurt the system with retry.

| Later dialogue outcome | Credit the prompt that succeeded | Credit the original prompt | Change in percentage points |
|---|---:|---:|---:|
| First call correct | 41.16% | 56.03% | +14.86 |
| Correct after a schema-triggered retry | 63.63% | 58.49% | −5.14 |
| Improvement supplied by recovery | 22.47 | 2.46 | about −20.0 |

The last row uses the rounded rates above. In the original contrast the two direct gains were +20.00 and +9.73 points. The estimates are conditional on two fitted learners over the same 730 adapted dialogue turns. The later sequential experiment in the same study found a **positive** retry comparison of about 0.89 point. The reversal is a hypothesis to challenge. It has not been established on independent, multi-step tasks.

This is a more discriminating next test than another scale sweep on the maps. The original [replay paper](replay-calibration/README.md) shows how aids affect which skill a model accesses. The [verified-answers paper](verified-successes/README.md) explains how successful logs preserve a shortcut. Neither yet tells us when a model improvement makes a standard, capable interactive system worse.

## What evidence counts

**Required by the project.** Use standard academic tasks, datasets and model families for the main result. Qwen and OLMo must both undergo the intervention under the primary protocols. Use Qwen solely as an experimental model. The existing seven-model results have no Qwen cell. A reference score, teacher-only role, or literature citation cannot fill it. Include other recognizable families where feasible. The broader theme can change if a stronger finding survives these requirements.

**Proposed selection criteria.** Aim for two distinct standard task environments, report the full native metrics for each, and include one additional family in the central comparison. These are my recommendations for the next decision. A result confined to generated conflicts or handpicked subgroups cannot establish broad relevance. Report original benchmark outcomes first and label every derived evaluation. A familiar corpus under a new prompt generator and scorer is a controlled adaptation.

### Model panel to test

| Role | Proposed instruction checkpoint | Purpose |
|---|---|---|
| Required | Qwen3-8B | Full update and end-to-end evaluation across conditions. Use one declared reasoning setting and account for its token cost. |
| Required | OLMo 3 7B Instruct | Connect to the current causal interventions and rerun under the same native protocols as Qwen. |
| Preferred independent check | Llama 3.1 8B Instruct | Comparable size with a separate model family. |
| Additional scale and family | Gemma 3 12B IT, then gpt-oss-20b | Replicate the key comparison. Label frozen-only checks separately if update support differs. |
| Continuity and scale | Granite 3.3 8B and OLMo 3.1 32B | Bridge to the two-model dialogue pilot and test a stronger existing learner. |

These are proposed cells. No new checkpoint is claimed as available or evaluated. Match task information, opportunities and budgets using appropriate native chat and tool templates for each family. Lock model and tokenizer revisions, stopping behavior, reasoning mode, adapter targets and training steps. Keep accelerator class fixed within a comparison because [Study 1129](../notes/1129_pilot.md) found identical adapter bytes with different decoded actions across H100 and H200. Release costs and invalid-action counts by family. A larger accessible model should not quietly replace a weak result.

### Benchmark panel to test

| Role | Benchmark and primary endpoint | Boundary |
|---|---|---|
| Interactive household tasks | [ALFWorld](https://arxiv.org/pdf/2010.03768), text environment, native goal success. Separate seen and unseen environments. | Use the [released environment](https://github.com/alfworld/alfworld). Keep ordinary actions, observation type, action limit and reward fixed. No privileged macro planner in the main comparison. Audit prior split usage before claiming an independent result. |
| Tool execution in several apps | [AppWorld](https://aclanthology.org/2024.acl-long.850/), official task and scenario goal completion. Keep normal and challenge scores separate. | Follow [the authors’ split and reporting rules](https://github.com/StonyBrookNLP/appworld#readme). Use train for demonstrations, memory and training, dev for tuning and analysis. Test reports are aggregate only. No per-task test inspection or test-driven iteration. Use the official state checks, including collateral changes. |
| Function calling and memory | [BFCL multi-turn](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) and [BFCL v4 memory](https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html), native category metrics separately | First show a competent controller on allowed development material. [Study 940](../notes/940_split.md) already allocated some scripts. Preserve that boundary. A subset, changed parser or reference-prefix test cannot be presented as an official score. Use a disjoint eligible category when full comparison conflicts with a previous allocation. |
| Controlled diagnosis | [SGD and SGD-X](../notes/942_pre.md), [MultiWOZ](../notes/1060_pilot.md), [TicketTalk](../notes/1018_pilot.md), [maps](../notes/1106_pilot.md) | Retain paired credit, schema-valid error, role reversal and execution checks. These test explanations after establishing the effect in the standard environments. |

**Why start with the first two?** Both support executed outcomes and a real trajectory. In one we can see whether the agent achieves the goal after mistaken actions. In the other the final state can reveal an apparently successful action that damaged something else. The use of an official evaluator and a shared harness matters as much as the benchmark name. For ALFWorld the earlier [interactive test](../notes/889_results.md) found a 2.85-point gap at 7B, far smaller than the one-plan result. In the [BFCL pilot](../notes/950_pilot.md), initial agents completed zero full scripts. Neither supports treating the large map effect as the expected effect on a standard task.

## First sequence of experiments

1. **Establish a functioning baseline.** Pin the official release, scorer, split, test access rules, model revisions and compute limits. On permitted training or development tasks check that the published controller and interface can solve tasks with appropriate stopping. Validate known successful reference trajectories where the release permits it. Compare stock native prompting, retrieval alone, and a simple fixed retry rule. Debug parsing, timeouts and stopping before judging the learning rule. Preserve failures in the denominator. Never expose future user turns, gold states or evaluator internals to retrieval or the controller.
2. **Find out if the mechanism is common enough.** On training tasks record how often honest, observable errors are rescued by changing the supporting context. Count distinct tasks, valid recovered actions and final wins. For the clean experiment allow retries only before a side effect or after an observable no-op, in an identical world state. If an attempted action changed state, retain it only in the separate sequential comparison. Do not introduce artificial conflicts to inflate the rate. Report the fraction of all episodes actually affected.
3. **Randomize training credit.** From one fixed training collection compare no update, ordinary successful-trajectory replay, credit under the harder original context, and unassisted distillation on the same successful actions. Restrict the matched contrast to observations where the intended action is valid under both prompts. Maintain response strings, step membership and per-episode mass. Keep both contexts physically present with complementary loss weights where feasible. State which cases drop out and report the full-stream policy comparison separately.
4. **Exchange components at deployment.** Cross the ordinary and alternative weights with a fixed old or refreshed retrieval bank, and a fixed or learned controller. This gives eight configurations per checkpoint. The two banks share the same capacity, retrieval algorithm and prompt budget. The learned controller chooses whether to retry, retrieve another trace or continue from visible history, fitted on separate training episodes. Compare with a strong fixed rule given the same actions and token cap. The memory-off and controller-off conditions measure what survives withdrawal. In a multi-step task controller-off still permits normal interaction, with extra fallback disabled.
5. **Measure continual learning.** Use multiple disjoint training waves. First give all conditions the identical archive. In the second experiment each agent collects its own verified successes. Freeze model, bank and controller at each evaluation boundary. Report next-wave task success, retention on prior task types, cost per task, and the final native score. Evaluate earlier and later waves under the same support conditions. Track failed attempts, resets and rejected actions in the budget. No test episodes enter any training buffer.
6. **Test the strongest alternative.** If a cheap deterministic correction, retrieval-only controller, or spending the same budget on retries removes the gain, report that policy. Only after native success moves should the [optimizer intervention](optimizer-state/README.md) or [second generation](error-transmission/README.md) become a main claim. For transmission, randomize source training, collect attempts on different training tasks and train a fresh recipient. Compare all-task outcomes and a matched-support analysis. Shuffle teacher identity within task type as a control.

## What would change the paper

For training policy P let **B(P)** be whole-task success with standard interaction and **F(P)** success with the specified recovery policy enabled. The contribution of recovery is **F(P) − B(P)**. The change in the full system is exactly the baseline change plus the change in the recovery contribution. This identity is an accounting check. To explain it, separately measure previously failed tasks rescued and previously successful tasks lost, using paired evaluation starts wherever the protocol permits. Use the same total action and token limits for the main comparison. A secondary analysis can measure the additional budget required to restore performance.

| Outcome | Decision |
|---|---|
| Baseline improves, full system worsens, and preventable errors become harder to detect | Lead with a replicated reversal. Demonstrate the recovery pathway by swapping controllers or changing the observable check at fixed weights. |
| Both improve and the gain survives memory withdrawal | Lead with transfer of experience into weights. Compare to the best retrieval and search baselines. |
| The effect survives through a new learner trained solely on successes | Promote transmission if it changes performance across whole benchmark tasks, with the coverage controls. |
| A fixed controller removes the difference | Lead with the boundary or a cheaper intervention only if it changes a practical decision across tasks. |
| Effects appear only on the controlled maps, a single family or a custom evaluator | Keep the relevant draft archived. Change the primary question. Further repetitions of the same diagnostic will not satisfy the project requirement. |

Before a formal comparison, fix the primary contrast, smallest worthwhile effect, direction, models, seeds, task budgets and failure criteria using training-only estimates of paired variability. Use multiple independent training orders and show model-specific signs and intervals. Resample tasks by environment or scenario and include training-run variation where individual outcome access is permitted. Respect aggregate-only restrictions elsewhere. Count a ranking reversal only when both sides of the comparison are supported, not simply because one interval excludes zero and the other does not. A floor, ceiling or wide interval is inconclusive. Keep formal evaluation separate from the choice of which of these stories deserves a paper.
