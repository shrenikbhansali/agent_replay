# Novel requests can still exercise a familiar skill

20 December 2026 · [Plan](562_pre.md) · [Metadata program](../src/overlap562.py) · [Results](../results/program/562/exposures.json) · [Source verification](../results/program/562/checked.json). CPU job 7847651 reconstructed initialization and all later training opportunities without inspecting any outcome on the repeated panel.

Each number below counts **probe episodes** with an attribute absent from a prior archive. Initialization contains all 531 teacher attempts or the subset with full success. End of stream includes these same attempts plus all six supervised blocks, with the same eligibility rule. The end counts are invariant to order. They describe previous exposure, not necessarily retention in a limited memory.

| Attribute | Probes | Initial attempts | Initial wins | Final attempts | Final wins |
|---|---:|---:|---:|---:|---:|
| ALFWorld task family | 120 | 0 | 0 | 0 | 0 |
| Room | 120 | 13 | 13 | 0 | 0 |
| Object type | 120 | 5 | 5 | 2 | 2 |
| Family and object | 120 | 29 | 29 | 9 | 9 |
| Family and room | 120 | 43 | 43 | 5 | 5 |
| Family, object and room | 120 | 96 | 96 | 41 | 42 |
| BabyAI level | 168 | 0 | 24 | 0 | 24 |
| Seed | 168 | 168 | 168 | 168 | 168 |
| WebShop product | 240 | 240 | 240 | 240 | 240 |
| Query group | 240 | 47 | 108 | 2 | 14 |

The [earlier split report](547_results.md) found four WebShop probes from query groups absent in the six new blocks alone. Two of those have an equivalent query group in the initial archive. Even the first interleaved learning block contains no new grid level or household task family. Its 192 shopping requests include only 24 with a query group absent from all initial attempts. New task IDs and product IDs do not establish an unfamiliar operation.

The grid teacher never delivered an approved demonstration in four levels at this horizon. Each has six probe games. They are BlockedUnlockPickup, UnlockToUnlock, KeyCorridorS6R3 and UnlockPickupDist. [Study 563](563_pre.md) changes the command budget to isolate one cause. Include negative, unsupported and recurrent cases in the main estimate. Generalization claims require a separate experiment with new environments or combinations of skills. The supervised archive's coverage cannot be imputed to a learner collecting its own feedback.
