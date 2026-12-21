# Changing the presentation of the local rules

20 December 2026. [Design](474_pre.md) · [OLMo response lock](../results/program/474/seal.json) · [scores](../results/program/474/all.csv) · [draws](../results/program/474/seeds.csv) · [Zephyr plan](481_pre.md).

Percent correct under the strict 32-instance rule. U uses only example programs to define the report. Both requires solving both readings of a family, and conflict uses explicit instructions that disagree with the examples. Intervals for M minus D use 30 language patterns and condition on the three draws. These are repeated development comparisons.

| OLMo 7B prompt | U D | U M | M minus D, pp | Both D / M | Valid D / M | Conflict D / M |
|---|---:|---:|---:|---:|---:|---:|
| Original | 42.64 | 1.25 | −41.39 [−52.64, −30.28] | 33.33 / 0.00 | 81.67 / 51.11 | 42.92 / 37.36 |
| Documentation format | 24.86 | 2.36 | −22.50 [−29.44, −15.97] | 16.67 / 0.28 | 62.92 / 77.92 | 37.92 / 35.69 |
| Just before question | 39.17 | 11.39 | −27.78 [−38.34, −17.64] | 31.39 / 5.83 | 91.11 / 89.31 | 35.00 / 36.39 |
| Conditional instruction | 48.75 | 2.50 | −46.25 [−58.33, −34.03] | 34.17 / 1.67 | 78.61 / 32.08 | 44.17 / 34.58 |
| One example | 42.08 | 1.11 | −40.97 [−51.94, −30.14] | 31.11 / 0.00 | 83.06 / 60.83 | 43.19 / 37.92 |
| None | 0.83 | 0.69 | −0.14 [−0.42, 0.00] | 0.00 / 0.00 | 75.00 / 100.00 | 37.36 / 33.33 |

The shorter distance and changed ordering help M regain 10.14 points [5.00, 15.83] of implicit accuracy and 5.83 [1.94, 10.83] on both. Relabeling examples as documentation closes much of the gap by hurting D. Its change for M is +1.11 [−0.14, +2.64]. This supports a role for the prompt. The two policies still differ substantially even when validity is close. No claim that every potential prompt fails or that agents have permanently lost a capability. The six jobs processed 24,504 additional prompts with 8,593,854 input and 938,176 output tokens. One reached the cap. Original responses are reused.

## Zephyr-7B-beta

[Pre-analysis](481_pre.md) · [lock](../results/program/481/seal.json) · [scores](../results/program/481/all.csv). The presentation change is much more consequential for the second family.

| Zephyr prompt | U D | U M | M minus D, pp | Both D / M | Valid D / M | Conflict D / M |
|---|---:|---:|---:|---:|---:|---:|
| Original | 84.72 | 14.17 | −70.56 [−80.83, −59.44] | 81.94 / 10.56 | 99.03 / 98.61 | 51.25 / 35.83 |
| Documentation format | 77.64 | 9.72 | −67.92 [−78.75, −56.11] | 73.33 / 5.28 | 98.89 / 99.44 | 38.75 / 37.78 |
| Just before question | 83.06 | 72.50 | −10.56 [−17.08, −5.00] | 78.33 / 67.50 | 98.89 / 96.94 | 56.94 / 41.39 |
| Conditional instruction | 82.50 | 9.44 | −73.06 [−83.89, −60.69] | 79.44 / 6.11 | 97.92 / 96.39 | 52.64 / 36.67 |
| One example | 85.56 | 7.22 | −78.33 [−87.92, −67.36] | 81.67 / 4.44 | 98.75 / 99.17 | 39.17 / 40.69 |
| None | 0.14 | 0.14 | 0.00 [−0.42, +0.42] | 0.00 / 0.00 | 100.00 / 100.00 | 38.75 / 40.14 |

Moving the memory next to the question raises M by 58.33 points [46.53, 69.44] without a clear cost on conflicting explicit instructions. Its conflict change is +5.56 [−0.56, 12.50]. The original gap can therefore shrink dramatically without any update to weights. The intervention also moves the instruction and removes a delimiter. A learned discount of early evidence and a position bias independent of training are both plausible. [486](486_pre.md) crosses the order in practice and service with an exact token-count check. The jobs processed 24,504 new requests, 10,365,174 input and 1,300,724 output tokens. 123 generations reached the cap. [The 485 control](485_pre.md) also shows why this task should remain a diagnostic.
