# Complementary assignment on dialogue calls

[Plan](866_pre.md) · [Training design](../src/join866.py) · [7B check](../logs/ed-join8667-7859394.log) · [1B check](../logs/ed-join8661-7859421.log) · [Execution](../src/pair867.py) · [Analysis](../src/measure868.py)

The ten contracts agree on the selected records, stepwise token multisets, logical lengths, demonstrations and full supervision under every assignment. The two views that include signatures exactly reproduce the earlier [763](763_pre.md) assessment requests, with the same two demonstrations where applicable. The other two views omit signatures. Jobs evaluate **all four** after each update to the first model. The first release supplies a common starting trajectory.

| Projected service order | Steps | Presentations | Input | Target | Padded B | Padded X | Padded Y | Decisions per history |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 190 | 1,502 | 744,625 | 47,390 | 1,018,584 | 1,021,005 | 1,021,474 | 2,273 |
| 2 | 189 | 1,494 | 706,268 | 46,812 | 991,135 | 983,721 | 982,676 | 2,319 |
| 3 | 191 | 1,510 | 699,680 | 43,328 | 996,273 | 991,648 | 982,647 | 2,343 |
| 4 | 190 | 1,504 | 685,269 | 42,364 | 950,108 | 949,320 | 955,240 | 2,271 |
| 5 | 189 | 1,492 | 691,168 | 42,494 | 971,839 | 957,737 | 971,940 | 2,280 |

These counts include the common first release. P has X's training tensors and Q has Y's for each intervention. The sequence of initial weights is different after the first intervention. P and Q return to B after each update. Higher padded input counts can change numerical error and cost. The aligned presentations have the same tokens in aggregate for every slot.

A [planted test](../logs/ed-plant868-7859461.log) verifies the direction, scale, null result under additive changes, inverse effect, eligibility restrictions and equal dialogue weighting using 1,155 synthetic cases. One dialogue contributes twice as many decisions as the rest. The test requires it to retain 1/32 of the service weight.
