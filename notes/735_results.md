# Storage only helped when the agent practiced enough

20 December 2026 · [Design before completion](733_pre.md) · [Data construction](689_pre.md) · [Initial comparison](693_schedules.md) · [Paired analysis code](../src/decompose735.py)

The apparent 15.38-point advantage of a larger replay archive in the 7B dialogue study mixes two changes. It allows the model to revisit a wider set of examples and gives it almost four times as many older training presentations. Crossing those choices produces an important interaction in this stream. With a light schedule, the larger memory gives no clear end benefit. With the heavy schedule, it improves exact API calls in all five orders at **both** model sizes.

## Final calls with the current registry

| Memory policy | Past presentations | Optimizer steps | Distinct calls revisited | Final 7B | Final 1B |
|---|---:|---:|---:|---:|---:|
| 96 calls, light (M) | 700.4 | 195.2 | 164.6 | 60.49 | 42.12 |
| Up to 50 per service, light (MW) | 700.4 | 195.2 | 195.0 | 58.86 | 41.54 |
| 96 calls, heavy (MH) | 2,706.4 | 445.2 | 202.0 | 70.21 | 57.94 |
| Up to 50 per service, heavy (MF) | 2,706.4 | 445.2 | 337.4 | 75.87 | 62.88 |

Here and below the unit for accuracy is percent. These are averages across five established orders of eight services. Revisited means distinct teaching record IDs ever rehearsed as older records over the stream. The larger archive ends with 385 calls, the small one with 96. Earlier records can leave the archive. A record that was once rehearsed still counts toward coverage. We checked the IDs used by the sampler because an earlier log field reported the default reservoir size even in the per-service condition. All analysis here uses the actual training selections. See the [7B visit ledger](../results/program/735/7/12345/both/visits.csv) and [1B visit ledger](../results/program/735/1/12345/both/visits.csv).

| Change at the end, percentage points | 7B | 1B |
|---|---:|---:|
| Increase storage, light replay (MW − M) | −1.63 [−3.59, 0.31] | −0.58 [−2.83, 1.68] |
| Increase storage, heavy replay (MF − MH) | +5.66 [3.78, 7.58] | +4.94 [3.04, 6.88] |
| Difference in storage effects | +7.29 [4.88, 9.79] | +5.52 [2.89, 8.15] |
| More replay at 96 (MH − M) | +9.71 [7.81, 11.70] | +15.82 [13.27, 18.53] |
| More replay with per-service memory (MF − MW) | +17.01 [14.64, 19.30] | +21.34 [18.63, 24.09] |

The effects were calculated from unrounded values. Intervals are paired 95% dialogue bootstrap intervals with 10,000 draws. All comparisons share the 520 calls and 256 dialogue clusters of the original SGD training-source panel. We average orders, services, dialogues within service, and calls within dialogue equally. Draws do not capture changes in teaching histories or independent adapter initializations. The two diagonal cells were already known. Seven additional variants per order and model size fill the remaining cells, including the missing heavy no-registry control. [7B effects](../results/program/735/7/12345/both/effects.csv) · [1B effects](../results/program/735/1/12345/both/effects.csv)

## Acquisition, transfer and rendering

At the introduction of each service the corresponding 7B averages are 63.31, 63.22, 65.30 and 64.64 in the table order above. At 1B they are 47.66, 46.75, 49.09 and 48.89. The gain from expanding storage at high practice emerges later. At 7B, 469 of the 520 evaluation calls have a canonical method and argument combination absent from the teaching set. On those the four end accuracies are 59.26, 57.57, 69.51 and 75.63. End performance under MF on that subset reaches 98.83% correct methods and 75.98% correct arguments, so many residual mistakes are in the arguments.

Refreshing the registry at rehearsal outperforms retaining the original registry in each of the four cells. At 7B the gains are 11.23, 10.65, 16.77 and 18.81 points. A much tougher baseline omits the registry at both training and use. At 7B its final scores are 58.18, 56.22, 71.37 and 75.04. At 1B it reaches 45.18, 43.82, 61.24 and 65.36. The simple no-registry alternative often matches or exceeds refreshed replay. [7B means](../results/program/735/7/12345/both/means.csv) · [1B means](../results/program/735/1/12345/both/means.csv)

## What to carry forward

The size of the archive is a poor description of a replay budget. Report distinct examples read, their exposure counts, update steps, and tokens. Compare against extra replay at the small capacity. Use a common registry, omit it, and preserve historical renders as separate baselines in every main comparison. Heavy rehearsal increases computation and the number of distinct earlier items reached even if capacity is fixed. Expanding capacity changes the sampling distribution, batch content and service balance. Equal presentation counts still leave small token differences. In current-registry practice the total padded tokens for M and MW average 779,385 and 777,936, for MH and MF 1,918,480 and 1,916,078. This experiment establishes a conditional difference between the specified policies. It cannot identify a universal memory size or a storage law.
