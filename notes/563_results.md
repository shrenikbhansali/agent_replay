# Extra steps help but leave the same four levels uncovered

20 December 2026 · [Plan](563_pre.md) · [Code](../src/horizon563.py) · [Receipts](../results/program/563/audit.json) · [Truncations](../results/program/563/rows.json). The same 672 training-source games and teacher T. CPU job 7847665 verified the exact prior 12-action prefixes and reproduced all extended trajectories after a fresh reset.

| Allowed commands | Successful games | Total commands taken | Primitive game actions | Wins in four unsupported levels, out of 96 |
|---|---:|---:|---:|---:|
| 12 | 420 | 4,236 | 11,230 | 0 |
| 20 | 447 | 5,970 | 15,476 | 0 |
| 30 | 460 | 7,941 | 20,038 | 0 |
| 50 | 473 | 11,371 | 27,640 | 0 |

Up to 50 actions yields 53 extra successes (+7.89 points) at 2.68 times the number of high-level commands. None of those successes came from the four [levels with no accepted demonstration](562_results.md). They remain in the denominator. Additional steps alone did not solve them with this policy. Other policies, different interfaces and new data could change the result.

The 50-step condition matches the [AgentCL budget](https://arxiv.org/pdf/2606.02461#page=16) along just one dimension. The 12-command developmental setting remains fixed for the experiments already underway. All these measurements use protected training-source seeds outside the official streams. The extra trajectories do not enter an agent's training archive.
