# Joint help in household games

21 December 2026, 03:04 UTC · [Question](855_pre.md) · [Data construction](../src/cross855.py) · [Interventions](../src/round856.py) · [Planted outcomes](../src/plant859.py)

All 18 preflights verified the exact training token constraints across five policies. Receipts are stored by [condition and curriculum](../results/program/855/). For 7B the access, order and format jobs were 7859012, 7859013 and 7859014. For 1B the jobs were 7859021, 7859026 and 7859031. The first release is identical within each experiment. At later releases each slot always has the same demonstrations on the same presentation. The eight presentations in each step include two of every combination.

| Curriculum | List sometimes absent, inputs | Full list, either contrast, inputs | Target tokens | Padded when full | Range padded with absence |
|---|---:|---:|---:|---:|---:|
| 1 | 660,412 | 672,572 | 14,184 | 738,621 | 724,372–726,292 |
| 2 | 661,890 | 674,178 | 14,220 | 739,387 | 725,517–727,463 |
| 3 | 659,468 | 671,116 | 14,076 | 736,485 | 723,911–724,333 |

Each row is a full six-release path including the shared start, 176 steps. Single-transition interventions reload a previous adapter at each point. The presentation order and token counts may be checked against the receipts. The [planted estimator check](../logs/ed-plant859-7859048.log) gives the expected effects of one, negative one, one half and zero, including additive-success nulls. Both the main estimator and an independent evaluation of the four matched and conflicting cells are run in [859](../src/stats859.py). This checks code and exposure counts only.
