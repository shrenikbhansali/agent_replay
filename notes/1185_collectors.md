# What did the collectors copy?

[Design](1185_pre.md) · [Histories and overlap](../results/program/1185/collectors.json) · [Qwen recovery check](../results/program/1185/7927325/checked.json) · [Decision inventory](../results/program/1189/inventory.json)

For each collector family we compare the independent-practice student I with the assisted-practice student A. They have the same base model, teacher actions and deployment helper. Each attempted the same 120 collection goals. We study supervision from the *common* successes. Eight slots per goal are sampled as in Study 1168. A match is a command to go to the suggested destination. It does not imply that the destination contains the target.

| Donor | Common goals | Identical trajectories | I / A matches in sampled slots | Total slots per log | I / A actual first moves matching advice | Slots with identical history but different action |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 95 | 57 | 284 / 295 | 760 | 77 / 94 | 21 |
| Phi-4 14B | 116 | 47 | 281 / 366 | 928 | 92 / 116 | 31 |
| Qwen3-8B | 109 | 42 | 353 / 330 | 872 | 87 / 109 | 19 |

**Predictions before transferring the other two donors.** On the prespecified measure of total matches per supervised slot, the A log has greater agreement for OLMo and Phi but lower agreement for Qwen. This predicts a positive D on Phi donor logs and negative D on Qwen donor logs if the overall fraction of matching labels drives the effect. The first-move measure points in a different direction. On all three donors, A follows the first suggestion nearly perfectly on common successes. In Qwen, the A log contains fewer moves to a destination (502 versus 560). Among those moves the fraction matching the advice is slightly higher (65.74% versus 63.04%). Do not treat this alternative denominator as the original forecast. Test the disagreement cases directly.

With help, many slots have precisely the same public history up to and including the current menu. Among those with different successful actions, the OLMo A log follows the recommendation 18 times in 21 slots and I follows it three times. Phi is 30 against one in 31 slots. Qwen is 16 against three in 19. Repeated sampling means these are 20, 30 and 19 distinct decisions. Initial moves account for 16, 18 and 14 slots, respectively. [1189](1189_pre.md) isolates the effect of these labels on a student. The agreement of the learner with the helper may reflect its own preferences. These observations alone cannot show that displaying the hint caused any particular choice.

If neither collector has support, there are 62, 81 and 77 common successes respectively, with only four, two and three identical trajectories. The corresponding I / A recommendation matches, computed after the fact, are 73 / 30, 99 / 29 and 106 / 38. A decision whose answer agrees with an absent suggestion is not an acceptance of advice.

CPU job 7927325 checked the four Qwen histories against their 1169 action and state hashes. Job 7927404 computed the inventory, including a byte-level check on lessons from identical trajectories. Job 7927406 reconstructed the 1168 extreme schedules and checked the new masks and donors. Job 7927586 counted action disagreements. The Qwen preflight (7927614) found that the label exchange changes supervision length by 22 tokens in opposite directions across the two logs, with all input tokens fixed.
