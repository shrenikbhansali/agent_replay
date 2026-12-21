# Better syntax alone does not finish household games

20 December 2026. [Open commands](526_pre.md) · [scale check](526_extension.md) · [first-clause test](532_pre.md) · [interactive verification](../src/replay532.py) · [legal-menu and procedural controls](519_results.md).

All actors start in the same 120 training games with a 50-command budget per game. Each takes all 6,000 actions and each wins zero games. A command can be recognizable without being useful. Report actual admissibility at the current view. Free-text readers never see the legal-action list. The script and legal-menu comparisons have different information.

| Reader | Original extraction, admissible of 6,000 | Reparse the same outputs at the original states | First-clause rollout at its own states |
|---|---:|---:|---:|
| [OLMo 1B](../results/program/526/olmo1/summary.csv) | 21 | — | — |
| [OLMo 7B](../results/program/526/olmo7/summary.csv) | 92 | [2,018](../results/program/532/conditional_olmo7.json) | [737](../results/program/532/olmo7/summary.csv) |
| [OLMo 13B](../results/program/526/olmo13/summary.csv) | 416 | — | — |
| [Zephyr 7B](../results/program/526/zd/summary.csv) | 14 | [3,429](../results/program/532/conditional_zd.json) | [753](../results/program/532/zd/summary.csv) |

At the initial state the identical strings change from 21 to 90 admissible choices for OLMo 7B, and 14 to 81 for Zephyr. Once the more permissive parser acts, the trajectories diverge. For Zephyr, only 12.55% of the actions on its actual new path are admissible, compared to 57.15% when rescoring the old path. This is a direct warning about evaluating procedural interventions using only logged states. A live agent must cope with the states its intervention creates. This motivates evaluating [the learned procedures](536_pre.md) in the simulator even when imitation accuracy looks high.

[Generation](../src/open526.py) · [parser](../src/clause532.py) · [original verifier](../src/verify526.py). A slow vocabulary-size check in verification job 7846180 was stopped and replaced by 7846302 with a cached vocabulary bound. The source predictions are unchanged. [Replacement record](../logs/replace526.txt).

