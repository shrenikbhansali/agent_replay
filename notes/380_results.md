# The same learning step reverses its effect across three-call procedures

[Plan](380_sampling_pre.md) · [Decoding](../src/resample.py) · [Independent validation](../src/samplecheck.py) · [Policy fitting](../src/laterpanel.py) · [Grading](../src/latergrade.py) · [1B evidence](../results/skills/spider/learn348/refresh363/reps373/sample380/panels380_1/groups.csv) · [7B evidence](../results/skills/spider/learn348/refresh363/reps373/sample380/panels380_7/groups.csv)

The pilot asks how the benefit of training from memory depends on what the agent does with three calls. Train on approved SQL under the typed direct prompt (D training) or after adding three similar approved exemplars (M training). Within training type the same weights produce every call. The D and M greedy procedures are as in training. G uses an untyped schema, X uses random approved examples. D* and M* are samples from those respective prompts with temperature 0.7, without top-k or top-p truncation. There are two independent decoding seeds per context, with corresponding seeds matched across training types. **One optimizer seed (3731), one pair of draws, and the same 1,244 development questions on 28 databases.** All procedures use the same selector training method on the same past commitments. These are controlled three-call experiments. Input lengths and sampling overhead differ.

### Changing the way three proposals are produced

Each cell gives percent with any working answer followed by percent solved after selection. The two last rows are additional post hoc diagnostics chosen to complete the comparison. The columns of numbers are *policies*, so the selector is fitted separately for each cell. This comparison does not establish the value of a learned policy for choosing between panels.

| Three calls | 1B D training | 1B M training | 7B D training | 7B M training | Mean input tokens |
| --- | ---:| ---:| ---:| ---:| ---:|
| D M X | 43.09 / 39.23 | 40.59 / 37.70 | 59.57 / 54.58 | 56.75 / 52.97 | 941 |
| D M G | 44.77 / 40.76 | 43.33 / 39.55 | 59.97 / 54.42 | 59.57 / 55.23 | 705 |
| D D* D* | 42.60 / 38.42 | 38.26 / 34.89 | 55.31 / 51.45 | 56.51 / 52.49 | 626 |
| M M* M* | 35.61 / 33.36 | 43.17 / 38.91 | 54.98 / 52.49 | 58.68 / 55.31 | 1,075 |
| D M* M* | 41.64 / 38.18 | 43.41 / 38.83 | 59.65 / 55.47 | 60.61 / 55.47 | 925 |
| M D* D* | 42.93 / 38.34 | 42.28 / 38.59 | 59.81 / 54.50 | 58.04 / 53.70 | 775 |
| D M M* | 42.60 / 38.18 | 42.52 / 39.47 | 59.24 / 54.10 | 58.36 / 53.94 | 925 |
| D M D* | 43.81 / 39.79 | 40.76 / 38.10 | 59.00 / 53.62 | 57.15 / 53.30 | 775 |

### Training with demonstrations minus training directly

Paired 95% percentile intervals by database, 10,000 draws. Points of percentage. For the interaction take the change under D M X and subtract the change under the repeated M prompt. The same tasks contribute to both differences.

| Size and three calls | Mean proposal | At least one | Chosen answer |
|---|---:|---:|---:|
| 1B D M X | +2.55 [0.90, 4.55] | −2.49 [−5.19, 0.22] | −1.53 [−4.04, 1.22] |
| 1B D D* D* | −3.22 [−4.67, −2.07] | −4.34 [−5.69, −3.17] | −3.54 [−5.41, −1.82] |
| 1B M M* M* | +7.10 [5.41, 9.18] | +7.56 [4.81, 9.90] | +5.55 [2.82, 8.02] |
| 1B interaction | | −10.05 [−13.30, −7.02] | −7.07 [−10.30, −4.20] |
| 7B D M X | +2.20 [0.40, 4.03] | −2.81 [−4.83, −0.97] | −1.61 [−4.18, 0.90] |
| 7B D D* D* | +0.24 [−0.79, 1.32] | +1.21 [−0.09, 2.56] | +1.05 [−0.39, 2.64] |
| 7B M M* M* | +1.05 [−0.98, 3.02] | +3.70 [1.43, 6.07] | +2.81 [0.24, 5.50] |
| 7B interaction | | −6.51 [−8.74, −4.55] | −4.42 [−6.81, −2.24] |

### Interpretation

A favorable average proposal score gives little guidance about the effect of the update when the same three-call budget is spent in a different way. In the 7B pilot, updating from D to M helped the average proposal under both D M X and repeated M. It had an adverse effect on coverage under the first and a favorable effect under the second. The selected-answer interaction points in the same direction. This is a constraint on the interpretation of [368](368_results.md). It does not support a general claim that demonstration training erodes diversity or that repeating a prompt is the best harness.

The untyped branch is a particularly important control. At 7B after M training the D M G panel nearly matches the submitted accuracy of repeated M using about 34% fewer input tokens. Two memory samples combined with a direct answer reach 55.47% under either training recipe. The strongest of these pilot agents does not depend on picking the favorable side of a crossover. Replication needs to preserve this baseline. [1B resource record](../results/skills/spider/learn348/refresh363/reps373/sample380/panels380_1/policies.csv) · [7B resource record](../results/skills/spider/learn348/refresh363/reps373/sample380/panels380_7/policies.csv)

