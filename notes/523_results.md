# Which ScienceWorld reset can be used for paired experiments?

20 December. [Plan](523_pre.md) · [published distribution](https://pypi.org/project/scienceworld/1.2.3/) · [authors’ source](https://github.com/allenai/ScienceWorld/tree/e8216d6044e8e39be9fcb185e3b2dfb602584b52) · [build](../src/build523.py) · [comparison](../src/compare523.py).

We evaluated the same 16 training-source fixtures as [505](505_results.md) in four newly started Java processes per version, twice forward and twice reversed. The actions were the same short look, inventory and wait sequence. No learned policy, answer key or successful plan was required. The locally compiled 1.3.0 source has a change in object iteration order. The published package tested was 1.2.3.

| Check on 16 task types | Published 1.2.3, four processes | Source 1.3.0, four processes | Across builds, paired processes |
|---|---:|---:|---:|
| Exact goals | 16 | 16 | 16 in each pair |
| Exact observation sequences | 11 | 16 | 10, 10, 7, 8 |
| Same token counts in every observation | 11 | 16 | 11, 11, 7, 8 |
| Same scores and terminal flags | 16 | 16 | 16 in each pair |

All train, development and test ID lists in the 16 families agree. We verified IDs only and retained the [AgentCL exclusions](502_results.md). For paired interventions use the source build at the linked commit with its declared dependencies and verify the actual rollouts. Report the version and separately check sensitivity to the published package. Four agreeing short sequences per task are evidence about these fixtures. They give no guarantee for longer interactions, other objects or hidden states. The new environment does change observations and may change outcomes.

The [build receipt](../results/program/523/built.json) is from CPU job 7846028. The [comparison and detailed digests](../results/program/523/same.json) are from job 7846037. The 1.2.3 environment and its earlier results remain unchanged.
