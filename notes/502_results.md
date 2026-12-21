# Which AgentCL episodes are independent?

20 December 2026. [Design](502_pre.md) · [AgentCL](https://arxiv.org/pdf/2606.02461) · [official streams](https://huggingface.co/datasets/osunlp/AgentCL/tree/a01e2ca6e33fd07d9cf80e4bd69a5b3585d3400f) · [AgentBoard code](https://github.com/hkust-nlp/AgentBoard/tree/bb7255e2daf1989069a186dad9e53f70680961db). Local reset checks only. No agent acted, no task was graded, and hidden subgoal annotations do not enter the selected fields.

## BabyAI

[Initial check](../results/program/502/grid.json) · [mission cross-check](../results/program/502/baby.json). We reconstructed all 96 stream positions from MiniGrid 2.3.0, Gymnasium 0.29.1, the selected 28 levels of the published configuration, and seeds 1234 through 1237. The two streams contain **76 distinct episodes**. All initial observations matched the source text exactly. In 92 positions the wrapper and native simulator agreed with the supplied mission. In four OpenRedBlueDoorsDebug episodes the public goal matched the native simulator while the wrapper replaced the order word with a conjunction. Preserve the public goal and log this distinction. A label-specific fix after observing score differences would be inappropriate.

| Stream | Positions | Families | Distinct requests | Shared with the other stream |
|---|---:|---:|---:|---:|
| Dependent, simple → complex | 28 + 28 | 14 | 36 | 12 simple and 8 complex |
| Conventional | 40 | 10 | 23 | 20 |

The two streams share five complete families. Treat a single underlying game as the paired unit, even if it appears in both. Use independent copies of every mutable state for each order, including optimizer state, memory, tool registry, learned router, caches and RNGs. Preserve the published order for comparability. The 36 remaining games in the 112-episode frame are reserved for generalization. Their identity is reconstructed by complement. Equivalence to an official held-out scoring implementation is unresolved.

## ScienceWorld

[ScienceWorld check](../results/program/502/science.json) · [native simulator](https://github.com/allenai/ScienceWorld). Both files contain the same 90 distinct environment-name and variation-ID pairs from 16 task types. Only three positions are unchanged. All 90 reset under the AgentBoard simplifications on ScienceWorld 1.2.3. There are 62 distinct goal strings. Both versions are the same cohort, so order is the intervention. IDs distinguish identical requests in different states.

Of the 90 pairs, **88 are in the simulator's training folds and two in development**. The local ScienceWorld pilot must exclude all 90 pairs before sampling. Across these 16 task types 1,374 native training pairs remain 1,286 after exclusion. The overlap is a risk for our own planned joint use of the two datasets. The existence of the overlap is not evidence that an earlier paper trained on its evaluation tasks.

## Checks and reproducibility

[Wheel manifest](../env/agent502.wheels) · [environment](../src/env502.py) · [cross-check](../src/recheck502.py) · [level mapping](../src/map502.py) · [pilot eligibility](../src/reserve502.py). Wheels are unpacked only in node-local temporary directories. The initial grid reset was 7845021. The initial ScienceWorld job 7845022 failed before initializing the Java bridge because the unpacked Py4J wheel stored its JAR in the installation data directory. Job 7845032 ran with the correct local JAR path and completed all resets. The first stricter grid check 7845033 assumed consecutive simulator levels. Job 7845034 reads the selected levels from the AgentBoard configuration and completed the ID and mission checks.

Using published tasks with an altered observation function, a new reward, arbitrary seeds or unequal interaction budgets yields an adaptation. This exercise establishes matching initial states and IDs only. A full comparison must still validate action semantics, termination conditions, scoring and the two-pass protocol.
