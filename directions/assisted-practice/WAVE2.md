# A memory at collection, practice and deployment

**Second research wave, begun 23 December 2026.** [First wave](results/README.md) · [Why these experiments](NEXT.md) · [Prior manuscripts](../README.md) · [Benchmark choices](../BENCHMARK_PLAN.md)

## What we know

The Qwen3-8B comparison changes the interpretation of an apparently saturated score. On 120 ALFWorld development tasks, two students trained on the same 1,776 actions each won 115 games with help. Remove the memory and the student that practiced without it won 113, versus 68 for the one trained with it. With help, the latter was faster by 2.89 moves per game. Which policy is better depends on how often the memory will be available and how much the extra actions cost. [Paired comparison](../../notes/1169_core.md) · [Six unaided policies](../../notes/1169_first.md).

The originally preferred rule of hiding hints first where they match the next command won 113, versus 90 when showing hints there first, 112 with uniformly random placement and 113 with no practice hints. There is no reason here to recommend a complicated selection rule. The practical challenge is to preserve the speed benefit when assisted while keeping the agent competent on its own.

The primary experiments so far concern earlier training-source allocations. The released ALFWorld client independently reproduced all 5,032 actions from the two OLMo specialist runs. Its 50-step limits, rewards, menus and observations agree with the faster simulator. This checks implementation. It leaves both the generality of the finding and its sensitivity to showing command menus open. [Parity report](../../notes/1172_results.md).

## Which experiments distinguish the explanations?

| Study | Question | Design and evidence |
|---|---|---|
| 1167–1168 | Does the better collector also teach a better successor? | [Verified experience](../../notes/1167_results.md) from 20 deployments. [Exchange protocol](../../notes/1168_pre.md) crosses the history source, starting weights and display during imitation. The downstream population is 212 other scenarios. Compare shared successes and all successes separately. |
| 1169 | Does the main intervention generalize to Qwen? | [Protocol](../../notes/1169_pre.md) with frozen Qwen3-8B. The first results appear above. The other panels use the same adapters on new tasks and alternate controllers. |
| 1170–1171 | Does the result survive when the model must control an entire shopping session? | [324 reconstructed orders](../../notes/1170_results.md). The [learner](../../notes/1171_pre.md) writes its own search, inspects, returns, chooses options and commits the order. Compare the exact purchase rate and native reward against unmodified models and fixed procedures. |
| 1173–1175 | Could the amount, wording or timing of the hints explain it? | [58 legal recommendation exchanges](../../notes/1173_results.md) and [matched curricula](../../notes/1174_results.md). In the [primary comparison](../../notes/1175_pre.md) the student sees identical hint strings and command labels overall. The relationship between a suggestion and the action that follows it changes. |
| 1176 | Can this extend to public APIs? | [AppWorld train inventory](../../notes/1176_results.md). The reference solutions use multiple calls, branching and computed parameters. The inventory is preparation only. |

For the selected 1175 comparison CPU jobs 7925659 and 7925660 verified the token counts before fit. The two OLMo schedules each have 1,043,869 input tokens and 13,439 output tokens. The two Qwen schedules have 1,063,101 and 13,515. Both display 888 suggestions, exactly four per episode, with the same target verbs at each practice position. The number of suggestions that indicate the next move is 411 versus 296. The optimizer sees the same action labels and step order in each pair.

## Evidence standard

An estimate needs a completed GPU receipt, an independent scoring replay, and compatible paired task IDs. Results reflect the native goal or purchase score under the stated observation and action protocol. The paired intervals use 10,000 room or query group resamples. When repeated training seeds are available, resample paired seeds and clusters and show seed-level effects. All historical reserves retain their original use. The first wave's prospective forecasts do not apply retroactively to these experiments.

The reproducible inputs are in the numbered study notes, the corresponding workers under `src/` and the numbered batch manifests under `jobs/`. Run lists use the bx prefix. Model files, protected benchmark assets, raw simulator text, compiled training solutions and private session metadata stay out of the public repository. The paired reports store outcomes, digests and execution identifiers.
