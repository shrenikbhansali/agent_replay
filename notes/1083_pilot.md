# Learning from an earlier result and a requested change

[Design](1083_pre.md) · [gate and optimizer](../src/approval1083.py) · [audit](../src/report1083.py) · [first comparison](../results/program/1083/three.json) 7887845 · [different schedules](../results/program/1083/change.json) 7887627. Development, 22 December 2026. These filters operate during practice, with the same operation prefix for everyone in practice and testing. No filter or outcome check at test time.

## First three agents

The old response digest and a requirement that the indicated field actually change suffice for nearly all practice decisions. Restoring the old field and re-executing the candidate checks the other fields. [1082](1082_pilot.md) describes that test. The caller knows the field to change and it must change. The test does **not** check the new value. The size-matched control samples from legal responses, matching the number of admissions by operation. Counts below are admissions, wrong admissions and optimizer steps. The two paired previous calls receive equal training weight.

| Agent | Change | Sample | Admit all legal | All eight correct with new inputs, Change / Sample / legal |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 602 / 0 / 107 | 602 / 216 / 105 | 967 / 365 / 127 | 97 / 18 / 28.5 |
| Granite 8B | 710 / 0 / 113 | 710 / 174 / 110 | 1,022 / 312 / 128 | 98 / 50 / 48.5 |
| OLMo 2 13B | 611 / 2 / 98 | 611 / 147 / 97 | 877 / 268 / 121 | 96 / 36.5 / 31 |

**Filtering matters strongly on the practiced descriptions.** Change 97.00, Sample 34.83, admit all legal 36.00, exact verification 98.00. The paired Change minus Sample difference is +62.17 points [59.33, 65.00] for all eight, +23.42 for individual success, and −23.48 for legal mistakes. The intervals resample cases within operation, keeping all three agents fixed. Sample changes which requests have approvals and how many steps training takes. This contrast tests filtering as a policy. It cannot isolate the effect of an individual wrong response.

**Transfer fails.** Rewording both descriptions of these same tasks gives 4.00, 4.67 and 3.67 on Change, Sample and legal. Change minus Sample is −0.67 [−2.50, 1.17] despite a gain of 4.02 on individual calls. The other two operations give 0.17, 0 and 0 with the initial descriptions and zero for all three after rewording.

The complete optimizer inputs were reconstructed on CPU. Six of the seven Change schedules match [1080](1080_pilot.md) exactly, including all prompts, response IDs and weights. Those scores are reused. Only OLMo 2 13B needs refitting. Its two wrong admissions coincide with a fall from 99 to 96 on familiar groups. Composition and batching change too.
