# 1185 · What the successor sees changes which history is more useful

[Design](1185_pre.md) · [Original forecast](1168_first.md) · [Paired outcomes](../results/program/1185/qrepeat.json) · [Analysis](../src/report1185.py)

OLMo 3 7B agents collected successes using the same memory. Collector I had practiced independently. Collector A had seen the suggestion throughout practice. Their common successes supplied 95 household tasks, each represented by eight supervised actions. A fresh Qwen3-8B student with no handover of weights then learned from either log. It saw the suggestion on every step (+) or on none (−). All students acted on the same 212 later development tasks. The corpus, collector pair and test episodes are fixed across training seeds.

| Training seed | I− | A− | I+ | A+ | Extra benefit of hiding the hint on the A log (pp) |
|---|---:|---:|---:|---:|---:|
| 116801, discovery | 184 | 192 | 120 | 56 | 33.96 |
| 116802 | 168 | 176 | 104 | 67 | 21.23 |
| 116803 | 188 | 186 | 91 | 53 | 16.98 |

Each cell is an unaided win count. On the two additional seeds alone, the difference in the benefit of hiding the suggestion is **19.10 pp [10.42, 28.51]**. With assistance available during deployment that same contrast is 6.60 [−0.00, 12.50]. The difference between deployment contexts is 12.50 [1.55, 24.31]. The simultaneous resampling of room and fit-seed axes captures a limited portion of training variability with just two new seeds. It cannot measure variation in the two collection policies.

On all three fits, showing suggestions during practice gives collector I's student a 21.86 pp [13.27, 32.08] advantage when deployed alone. Withholding them leaves a difference of −2.20 [−7.35, 2.99]. The difference between these contrasts is 24.06 [13.13, 36.61]. **There is no reliable reversal of the better teacher across these three seeds.** The strong difference in one display condition largely disappears in the other. The original prediction that the A log is worse even under independent practice has failed here.

| Testing with assistance | I− | A− | I+ | A+ |
|---|---:|---:|---:|---:|
| 116801 | 162 | 185 | 185 | 192 |
| 116802 | 163 | 178 | 187 | 185 |
| 116803 | 156 | 176 | 182 | 191 |

Aided scores favor practice with assistance on average, at a cost to independent performance. The same collector's log can be useful for either mode. This motivates comparing mixed exposure with both endpoints. Job 7928869 ran the 1185 report named qrepeat on bx001 bx002 bx020 bx021 bx025 bx026 bx050 bx051 bx052 bx053. These are development results. No official ALFWorld evaluation was used.
