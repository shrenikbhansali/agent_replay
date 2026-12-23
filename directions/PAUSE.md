# What was in flight at the pause

[Direction index](README.md) · [Priority for the next decision](BENCHMARK_PLAN.md) · [Study timeline](../CAMPAIGN_2.md) · [Older session notes](../notes/CX_SESSION.md)

**23 December 2026.** New submissions stopped at [cx1110](../jobs/cx1110.json). The request to organize research did not restart computation. At the pause some submitted jobs were still running. The timeline predates the last group of submissions. Use the [manifest directory](../jobs/) and [submission receipts](../logs/checkin1/) through cx1110 for that period. No inference about success or failure follows from this table.

## Open comparisons in the second manuscript

Counts below are distinct worker command lines found in the cx manifests at this pause. One command can train multiple models or alternatives. An intended command, a submitted job, a completion and a verified result are four separate facts.

| Study | Manifest coverage | Interpretation when returning |
|---|---|---|
| [1125](../notes/1125_pre.md), [1126](../notes/1126_pre.md) | 12 timing commands | Near and Far for OLMo 3 7B are absent. No additional example panel in these commands. |
| [1127](../notes/1127_pre.md) | 28 of 28 order blocks | All four schedules are represented for all seven learners. The [existing note](../notes/1127_pilot.md) describes only the first. |
| [1132](../notes/1132_pre.md) | 41 of 42 step blocks | OLMo 2 13B at J20 is absent. The full analysis also supports the [gradient comparison](../notes/1150_pre.md). |
| [1138](../notes/1138_pre.md) | 21 Named, 7 Text | The [published internal note](../notes/1138_pilot.md) covers Named. Do not pool the two support populations. |
| [1139](../notes/1139_pre.md) | 10 Full, 10 Once, 3 Unit | Compare the first two using the [existing report](../notes/1139_pilot.md). Unit is partial. |
| [1140](../notes/1140_pre.md) | 10 wording commands | Two learners have the five arms. This is separate from the second-generation intervention. |
| [1142](../notes/1142_pilot.md) | 40 Once commands | Existing report covers twenty directed pairs under two upstream histories. |
| [1143](../notes/1143_pre.md) | 20 Full, 4 Unit | Ten directed pairs are intended in each comparison. Equal answer mass is largely outstanding. |
| [1144](../notes/1144_pre.md), [1147](../notes/1147_pre.md) | 10 Block, 15 Repeat | The [Block note](../notes/1144_pilot.md) is available. The other three schedules are not in the 10 commands. |
| [1148](../notes/1148_pre.md) | 14 of 20 commands | All ten EO and OE cells are listed. Six EE and OO controls are absent. |
| [1151](../notes/1151_pre.md) | 2 of 60 new commands | Both alter the earlier declaration. No comparison is ready from those two alone. |

The [independent selection](../notes/1113_pre.md), [initialization](../notes/1114_pre.md) and [blind forecast](../notes/1116_pre.md) programs also have unfinished comparisons. Keep the latter blinded. For any future resumption separate scripts that share a worker by their command arguments, check the exact device, and look for the CPU verifier before repeating work. See the [second manuscript's worker map](verified-successes/experiments/batches.tsv) and [optimizer map](optimizer-state/experiments/batches.tsv).

**Priority.** Preserve these open comparisons as options. The central decision is whether the original learning effect or the recovery reversal has consequences on a standard interactive benchmark. Completing every remaining map variant cannot answer that question.
