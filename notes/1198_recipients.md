# 1198 · The visible-replay loss transfers to a second student

24 December 2026 UTC. [Design](1198_pre.md) · [Qwen repeats](1198_qrepeat.md) · [Raw paired indicator arrays](../results/program/1198/recipients.json) · [First results on the published splits](1202_visible.md).

Train an OLMo 3 7B Instruct or Qwen3-8B student from the two matched datasets of an OLMo 3 7B collector. Evaluate without help on 212 ALFWorld games and 384 WebShop requests from their training partitions. This table uses the original repeated slots and fixed training logs. It averages three seeds for Qwen and has just the first seed for OLMo. These unequal repeat counts are descriptive. The [published-split design](1202_design.md) instead calls for equal seed counts.

| Environment | Student | Assisted minus solo collection with advice shown | Omit advice on assisted records | Omission advantage relative to solo records |
|---|---|---:|---:|---:|
| ALFWorld | OLMo | −12.74 [−21.43, −5.02] | +18.87 [11.74, 26.83] | +19.81 [10.86, 29.35] |
| ALFWorld | Qwen | −11.01 [−19.07, −3.55] | +50.94 [41.85, 60.29] | +48.74 [36.68, 60.12] |
| WebShop | OLMo | −7.55 [−11.54, −3.74] | +7.81 [4.83, 11.03] | +4.69 [1.08, 8.40] |
| WebShop | Qwen | −15.97 [−21.41, −10.53] | +8.77 [4.67, 12.93] | +11.72 [6.46, 16.87] |

Success changes in points with 95% paired intervals over task groups and available seeds. The last column is the middle one less the effect of omitting recommendations on solo records. All four comparisons point to a larger benefit from omission for the assisted histories. There is substantial heterogeneity. On household games OLMo gains less than half what Qwen gains when we hide the help used by the collector.

None of this establishes that independent training should always hide help. The first result is [sensitive to position sampling](1204_initial.md), and hiding it can cost assisted wins. The same exercises on naturally deployed logs and the paired action exchange estimate different quantities. The full data include all four cells and both deployments. The OLMo fits were bx179, bx180, bx181, bx212, bx228, bx229 and bx230. The Qwen jobs are the earlier verified runs. Analysis 7938963 used the same code for both.
