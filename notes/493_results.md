# Explicit elicitation changes the pilot

20 December 2026. [Plan](493_pre.md) · [replay](../src/replay493.py) · [audit](../results/program/493/totals.csv).

| Simulated customer | Correct account | Wrong account | Ready to plan | Ready with every needed order ID |
|---|---:|---:|---:|---:|
| OLMo 7B | 26/28 | 0 | 14/28 | 12/28 |
| OLMo 13B | 3/28 | 0 | 0/28 | 0/28 |

No reply repeated a sequence of 22 normalized terms from the role script. This check cannot establish simulation fidelity. Six 7B messages hit the length cap. The [7B opening](../results/program/493/7844598/seal.json) wins on both identity and readiness. Use it in both 494 arms. Respect the stop token even if the last message appears to give sufficient information for a proposal. The 14 early terminations cap end-to-end performance in this engineering pilot. The model comparison isolates a simulator dependence and carries no weight as a method comparison.

