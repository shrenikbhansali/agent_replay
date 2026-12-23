# Conditional use of both order declarations at exactly fixed support size

[Design](1062_pre.md) · [Training](../src/dose1062.py) · [Verification](../src/report1062.py) · [Two agents](../results/program/1062/two.json), CPU 7885105. Development. Same 232 practice dialogues, A, Natural and offline train lookup as [1060](1060_pilot.md). Each eligible question has exactly two approvals, on the two matching displays, and two failed conflicts. Previous-state presentations are exchanged within a request. Both targets remain the actual accepted action tokens. All comparisons preserve every accepted response, order frequencies per request, token counts per optimizer step, and every physical training row. T, Half and Switch also preserve the number of positive rows, their weight histogram and the number of distinct positive input presentations.

For OLMo 3 and Granite the hash-selected **Half** schedules trade the two approvals on 59 of 119 and 70 of 141 eligible questions respectively. That is 118 of 365 and 140 of 360 approved responses. The share of credit on conflicting orders changes from 11.78% and 7.78% to 44.11% and 46.67%. **Within** instead splits the loss on all eligible approvals equally across the two previous presentations, leaving other approvals unchanged. Within increases positive support. **Switch** moves every eligible pair. **I** and **Uniform** from 1060 allow additional changes on the remaining approvals. Uniform changes per-request declaration margins.

| Rule | Individual X | Individual C | All four X | All four C | All eight | Opposite trains on X | Natural X |
|---|---:|---:|---:|---:|---:|---:|---:|
| T | 1.06 | 76.00 | 0.00 | 74.25 | 0.00 | 87.26 | 19.12 |
| Half | 76.25 | 77.38 | 73.75 | 75.50 | **72.50** | 0.08 | 64.50 |
| Within | 76.00 | 77.62 | 73.75 | 76.00 | 72.75 | 0.08 | 66.38 |
| Switch | 76.38 | 55.06 | 74.75 | 28.50 | 27.50 | 0.00 | 69.75 |
| I | 76.44 | 77.44 | 74.50 | 75.50 | 73.25 | 0.00 | 67.75 |
| Uniform | 75.81 | 76.19 | 73.75 | 71.00 | 68.50 | 0.00 | 68.50 |

The prespecified all-eight contrast is **+72.50 points [66.75, 78.00]** for Half minus T, +69.0 and +76.0 individually. Within minus Half is +0.25 [−1.50, 2.00]. Introducing credit on additional rows is unnecessary to achieve this result. Moving every eligible pair gives a similar score on X but costs too much on C. The all-eight score for Switch is 51.0 on OLMo 3 and only 4.0 on Granite. This local dose comparison is evidence against treating mismatch exposure as uniformly desirable. It concerns the observed pairs and practice population. It does not identify an optimal number of exchanges for arbitrary traffic.

## Scale, repeats and dose

[Seven fits](../results/program/1062/seven.json), CPU 7885288, with the same order as [1060](1060_pilot.md). **Half raises success on all eight by 69.43 points [64.29, 74.43]**. The seven increases are +69.0, +76.0, +53.0, +75.5, +58.0, +78.5 and +76.0. T was 0.36, Half 69.79, I 65.00. The gain over I of 4.79 [3.43, 6.21] is concentrated on the two OLMo 2 fits. On X the full state rises 2.91 → 75.89 and on C changes 77.21 → 77.18, a difference of −0.04 [−0.84, 0.77]. Simultaneous success on the four C calls drops 2.14 points. Across 154 linked searches, X returns the right train set 3.01 → 85.48 and the precise reverse train set **82.54 → 0.37**. The change in reverse sets is −82.17 [−86.62, −77.20]. On the 200 different Natural dialogues complete X states change from 28.82 to 67.93, +39.11 [34.68, 43.50].

[Two histories each on OLMo 3 7B, Granite 8B and OLMo 2 7B](../results/program/1062/orders.json), CPU 7885318, including their first fits. Half minus T on all eight is +56.00 [51.33, 60.67], with individual increases of +69.0, +63.0, +76.0, +49.5, +53.0 and +25.5. Here I reaches 60.42. The weaker OLMo 2 repeat illustrates why no universal ranking of these schedules is warranted. X goes 0.94 → 73.06, C 77.65 → 74.06, all-C 76.50 → 64.50. Reverse sets go 85.63 → 2.27 and correct sets 0.54 → 84.52. All intervals are paired over evaluation dialogues conditional on these fits.

[Initial doses](../results/program/1062/dose.json), CPU 7885260. Exchanging four questions, eight approved presentations per model, improves X by 29 points. The gain on all eight is +6.00 [3.75, 8.25] with 0 on OLMo 3 and 12 on Granite. Sixteen questions yield +66.75 on X and +55.25 [50.25, 60.00] on all eight, +34.0 and +76.5 individually. These are prefixes of a single nested hash schedule per model.

### Full nested response

[CPU 7885541](../results/program/1062/curve.json). Fine-grained tested levels are uneven and **non-monotone**. Every experiment shares its own agent's practice table, approved answers, physical order, mass and positive row count. Steps here count historical questions exchanged. The 1/8 level exchanges 14 questions for OLMo 3 and 17 for Granite, so that level is not strictly before 16 in both.

| Questions exchanged | All eight OLMo 3 | All eight Granite | X pooled | C pooled |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 1.06 | 76.00 |
| 1 | 0 | 0 | 1.19 | 76.62 |
| 2 | 0 | 0 | 6.50 | 76.94 |
| 4 | 0 | 12 | 30.06 | 76.56 |
| 8 | 0 | 1 | 22.12 | 77.44 |
| 16 | 34 | 76.5 | 67.81 | 77.69 |
| 1/8 | 30 | 76 | 65.44 | 77.81 |
| 1/4 | 67 | 75.5 | 75.62 | 78.06 |
| 1/2 | 69 | 76 | 76.25 | 77.38 |
| 3/4 | 70 | 72 | 75.88 | 76.00 |
| All eligible | 51 | 4 | 76.38 | 55.06 |

Complete coverage rises over a broad range, then falls sharply when every eligible question moves. Single X accuracy barely changes across the last four rows. Matched and conflicting cases must be scored on the very same items to see this distinction.

### Which questions matter at a small budget?

[CPU 7885730](../results/program/1062/carry.json). Among 119 and 141 eligible requests, 109 and 133 have an explicitly retained nonempty location in both approvals, none have one in only one approval, and 10 and 8 have no such location. Spend exactly 10 or 8 exchanges per respective agent. Prioritizing observable carryover gives 41.00 X and 8.25 all-eight. Exchanging all the cases with neither location retained yields 0.44 X and 0 all-eight. A random schedule yields 31.75 X and 7.75 all-eight. Carry minus Other is +8.25 [5.50, 11.25] on all eight. Carry minus Random is +0.50 [−1.25, 2.25]. Only a small fraction of the eligible practice requests lacked visible carryover. No evidence of a reliable edge over random selection on the strict endpoint here.

[Alternative draws](../results/program/1062/hash.json), CPU 7885759, and [third schedule](../results/program/1062/robust.json), CPU 7885936, hold the first two acquisition fits fixed. All-eight percentages are 72.50, 70.50 and 66.50 for the three Half schedules, 71.75 for Balance and zero for T. Their individual X rates are 76.25, 75.12, 74.69, 76.00 and 1.06. These are different choices of credited pairs in the same approvals. They do not increase the independent history count.
