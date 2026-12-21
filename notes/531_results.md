# A single, replayed set of demonstrator histories

20 December 2026. [Plan](531_pre.md) · [Reconstruction](../src/record531.py) · [What rules recover](534_results.md).

Each acquisition goal was attempted by one designated controller. All attempts, including failures, are charged. The table gives the exact population consumed by the controlled placement study. Re-execution from reset verifies all source traces against their sealed observations, actions and outcomes. The positive examples preserve every command in an approved episode, including ten ineffective household commands. Approval uses terminal success in the first two environments and simulator reward of exactly one in the third.

| External policy | Attempts | Commands | Approved games | Distinct approved mission strings | Commands available to imitate |
|---|---:|---:|---:|---:|---:|
| [ALFWorld, fixed with human priorities](../results/program/531/home/verified.json) | 120 | 1,222 | 119 | 103 | 1,172 |
| [BabyAI, command binder](../results/program/531/grid/verified.json) | 336 | 2,179 | 212 | 83 | 768 |
| [WebShop, lexical buyer LL](../results/program/531/shop/verified.json) | 384 | 1,570 | 153 | 153 | 663 |
| Total | 840 | 4,971 | 484 | 339 within domains | 2,603 |

The archive exposes the task text, earlier public observations, the applicable public controls, the action taken and the episode outcome. A diagnostic action role is stored separately for analysis. An observer of approvals cannot infer that every preceding decision was useful. Replaying this archive measures imitation and conditional use of prior experience. The label source is an authored controller in each domain. Self-collected data and an updating policy remain a distinct experiment.

