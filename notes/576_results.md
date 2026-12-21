# Does replay diversity still matter before the final task?

20 December 2026 • [Plan](575_pre.md) · [Earlier endpoints](533_results.md) · [Label conflict](574_results.md) · [Analysis](../src/score576.py)

On training-source SuperNI prompts the 1B advantage of 16 distinct examples per task over two repeated examples is visible before the learner encounters task 875. Inputs, training tokens, padding and update counts match within an intensity. Both orders end with 875. A stage combines a new task with replay, so a change at the end cannot isolate a label effect. Use this calibration to set a competent replay baseline for the policy experiments.

## OLMo 2 1B

The [stage matrix](../results/program/576/olmo1/matrix.csv) has 5,760 cells covering two orders, three draws, four policies, 16 states and 15 tasks. It comes from jobs 7847985, 7848198, 7848387, 7848521, 7848522 and 7848755 and their individual verification jobs. Analysis 7848901 verified the digests and produced these [contrasts](../results/program/576/olmo1/effects.csv) and [intervals](../results/program/576/olmo1/intervals.csv). Values are percentage points, diverse minus compact at each intensity. Intervals resample 24 prompts per task jointly across conditions 10,000 times. They condition on the tasks, checkpoints and draws.

| Measure | Four updates per earlier task | One update per earlier task |
|---|---:|---:|
| **First 14 at release 14** | **+2.68 [1.24, 4.14]** | +2.05 [0.82, 3.31] |
| First 14 at release 15 | +3.98 [2.41, 5.58] | +2.12 [0.66, 3.57] |
| Change in this gap | +1.30 [0.26, 2.38] | +0.07 [−1.12, 1.24] |
| First 13 at release 14 | +2.71 [1.26, 4.19] | +2.49 [1.19, 3.81] |
| Average seen performance over 14 releases | +2.43 [1.39, 3.48] | +1.11 [0.23, 1.99] |
| Nonclassification tasks at release 14 | +2.14 [0.66, 3.62] | +1.99 [0.64, 3.35] |
| Old tasks, change from their first learned state to release 14 | +2.73 [1.11, 4.34] | +2.25 [1.03, 3.48] |
| Before first training, compared with initialization through 14 | +0.81 [−0.17, 1.78] | +0.43 [−0.23, 1.11] |
| Mean immediately after first learning through 14 | +0.15 [−0.86, 1.18] | −0.04 [−0.69, 0.64] |

The primary high-intensity advantage was positive for all six order and draw combinations (+0.49 to +4.22). It was positive on 11 of the 14 tasks when averaged across runs. [Omitting each task in turn](../results/program/576/olmo1/parts.csv) gave +1.93 to +3.36 points. The largest individual gains were on tasks 073 and 1510. Task 591 lost 6.15 points. Two of six gaps shrank on the last update. These are diagnostic differences among a fixed suite of tasks.

**Numerical sensitivity.** [Comparing the original partial batches to full batches](../results/program/576/olmo1/overlap.csv) changed 1,398 of 16,128 decoded outputs and 1,161 scores. Mean score change was +0.079 points with a mean absolute change of 0.75. Use the fixed full layout throughout. The original full-layout end states are reused. These checks measure the joint impact of separate decoding jobs and batch layout. They do not identify a unique software or hardware cause.

## OLMo 2 7B

The [full 7B matrix](../results/program/576/olmo7/matrix.csv), [breakdowns](../results/program/576/olmo7/effects.csv) and [intervals](../results/program/576/olmo7/intervals.csv) use the same design. Analysis 7849349 verified all six order and draw runs.

| Measure | Four updates per earlier task | One update per earlier task |
|---|---:|---:|
| **First 14 at release 14** | **+2.39 [1.30, 3.50]** | +1.81 [0.82, 2.82] |
| First 14 at release 15 | +2.94 [1.55, 4.30] | +2.44 [0.53, 4.34] |
| Change in this gap | +0.55 [−0.61, 1.69] | +0.64 [−0.99, 2.25] |
| First 13 at release 14 | +2.93 [1.68, 4.14] | +2.22 [1.18, 3.30] |
| Average seen performance over 14 releases | +1.68 [0.87, 2.46] | +1.09 [0.53, 1.68] |
| Nonclassification tasks at release 14 | +2.68 [1.50, 3.87] | +1.88 [0.81, 2.97] |
| Old tasks, change from their first learned state to release 14 | +3.48 [2.09, 4.85] | +2.18 [0.95, 3.41] |
| Before first training, compared with initialization through 14 | +0.70 [−0.13, 1.50] | +0.42 [−0.26, 1.17] |
| Mean immediately after first learning through 14 | −0.84 [−1.73, 0.02] | −0.21 [−0.88, 0.44] |

The high-intensity 14-task result is positive for five out of six order and draw combinations. The six gaps are −0.70, +0.54, +1.12, +4.75, +2.66 and +6.00. By draw the two-order mean is −0.08, +2.93 and +4.33. Eleven out of 14 task averages favor diversity. The [leave-one-task-out estimates](../results/program/576/olmo7/parts.csv) span +1.62 to +2.81. The [layout comparison](../results/program/576/olmo7/overlap.csv) changes 1,321 of 16,128 generated outputs and 1,110 scores. The mean effect across these previously scored cells is +0.006 points with a mean absolute difference of 0.53 points.

**Interpretation across sizes.** The most reproducible advantage is maintaining earlier skills through a stream of tasks. The estimates just before the next task and immediately after it first appears are much smaller and their intervals include zero. A benchmark of retention is an important sanity check. A claim about learning new skills faster needs direct evidence on first encounters and fresh tasks.
