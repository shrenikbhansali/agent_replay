# Online success feedback also permits a position shortcut

[Study plan](1040_pre.md) · [OLMo 3 7B](../results/program/1040/o37pair.json) · [two agents](../results/program/1040/twopair.json), CPU 7883152 and 7883208. OLMo 3 7B and Granite 8B trained on their own actions with four draws on each of the 1,652 presentations in a simulated 46-outcome categorical task. All four runs have maximum independent legal-logit gradient discrepancy below 2 × 10⁻⁸ and loss discrepancy below 3 × 10⁻⁸. They use the same random variates but their trajectories diverge. Results are conditional on these fitted agents.

| Update | Single X | Right operation | Wrong workspace | Pair X | Pair C | Pair X with operation-preserving repair |
|---|---:|---:|---:|---:|---:|---:|
| PG | 48.54 | 96.95 | 50.00 | 0.00 | 0.00 | 96.77 |
| Recombine | 48.41 | 96.80 | 50.03 | 0.18 | 0.55 | 96.59 |

Primary Recombine − PG +0.18 [0.00, 0.42], +0.37 on OLMo and zero on Granite. Neither passes joint X and reflected R. Under PG the fraction of credit on aligned versions is 50.32 and 50.12 percent respectively. A student succeeds on most operation decisions but rarely makes consistent use of the directory. This is a boundary on the menu-pairing hypothesis. It does not compare general reinforcement learning algorithms. In particular a system capable of deterministic lookup has a strong repair baseline that preserves the chosen operation.
