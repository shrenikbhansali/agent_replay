# Outbound or reverse on demand

Development. [Design](1063_pre.md) · [Alias check](1063_check.md) · [Full report](../results/program/1063/two.json) CPU 7885082 · [Code](../src/report1063.py). OLMo 3 7B and Granite 8B, one Matched history each. The first OLMo 3 CPU check failed on two legal alternative spellings. Both fits were checked with the independent check, jobs 7885059–60. Scores use the unchanged accepted values and original emissions.

| Model | Approvals of 1,856 practice attempts | Only Even complete | Only Odd complete | Difference | Movable approvals |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 356 | 4 | 0 | +4 | 16 (4.49%) |
| Granite 8B | 529 | 2 | 1 | +1 | 12 (2.27%) |

Changing the credit while preserving each of the three two-input frequency tables is feasible for few practice questions. A signed difference of five questions across the two fits is weak evidence. Among A's 200 paired dialogues an average **20.88%** of the 16 complete searches were correct (24.12 Even, 17.62 Odd). 99.98% were valid. Outbound was 27.50 and reverse 14.25. 12.75% were correct in *both* directions for a fixed world and pair of order conventions. Zero passed all 16, with 37.80% correct returned train sets in the linked subset and 59.90% wrong nonempty. The Natural simultaneous score was zero and individual accuracy was 24.34.

A supplied compiler acting on a named-state predictor that makes the outbound search only once reaches 64.50% on the paired directions and 61.75 [56.25, 67.00] on all 16. The latter requires both prior worlds correct. Its train sets are correct on 73.70% of individual calls. These controls include direction and format knowledge. This is currently a boundary case for learning all three factors from ordinary verified successes. See [1064](1064_pre.md) for the direct test on the small movable subset.
