# How much replay does a nominal 2% buy?

20 December, 06:45 UTC. This checks a public selector and the matching public training data. It does not reproduce a paper training run. The result does not establish what code, splits or settings the authors used to produce their tables.

## Finding

[FOREVER](https://aclanthology.org/2026.acl-long.1144/) §3 describes a memory containing 2% of the original training examples of each task. The public [training script](https://github.com/WoodScene/FOREVER/blob/bbeb549a21e59d9490f20a2b02099ee766a67f48/scripts/run_train_cl_ours_llama.sh#L14-L22) sets a ratio of two. In the [released loader](https://github.com/WoodScene/FOREVER/blob/bbeb549a21e59d9490f20a2b02099ee766a67f48/utils/load_data.py#L84-L148), the number of records initially requested is the floor of two percent of a task. For class balancing, the procedure samples **at least one per distinct output text**. It adds more records for a shortfall. The overshoot is left intact. The count printed inside the loop records the request. The returned dataset contains the selected rows.

For a previous task with n rows, c distinct output strings and frequencies f_j, let b = floor(0.02 n). The selected count is

    max(b, sum_j min(f_j, max(1, floor(b/c)))).

For large-output-space tasks c exceeds b. The selector then returns exactly c. For closed labels where c ≤ b, it reaches b after filling any gap. A class balancing rule that is innocuous on a two-way classification can retain nearly all target strings in a generative task.

| Training task | Rows | Distinct answers | Per-task cap | Released selector |
|---|---:|---:|---:|---:|
| 002 | 1,000 | 878 | 20 | 878 |
| 073 | 975 | 5 | 19 | 19 |
| 1290 | 1,000 | 999 | 20 | 999 |
| 1510 | 1,000 | 1,000 | 20 | 1,000 |
| 1572 | 160 | 160 | 3 | 160 |
| 1590 | 126 | 126 | 2 | 126 |
| 1687 | 1,000 | 2 | 20 | 20 |
| 1729 | 1,000 | 997 | 20 | 997 |
| 181 | 338 | 146 | 6 | 146 |
| 363 | 1,000 | 2 | 20 | 20 |
| 511 | 1,000 | 995 | 20 | 995 |
| 591 | 1,000 | 842 | 20 | 842 |
| 639 | 142 | 141 | 2 | 141 |
| 748 | 1,000 | 1,000 | 20 | 1,000 |
| **Before the last task, both orders** | **10,741** | | **212** | **7,343** |
| 875, final and excluded from this buffer | 1,000 | 5 | 20 | 20 |

The released selector makes 68.36% of earlier examples available versus 1.97% under a strict per-task cap. The ratio of counts is 34.64. This describes the buffer constructed before the last task. It is **not a count of gradient exposures**. For a hypothetical one traversal at each stage the schedule totals would be 51,414 versus 1,468 presentations on order 7 and 43,275 versus 1,447 on order 8. The training implementation has its own replay triggers and epochs. These hypothetical totals do not describe observed optimizer steps.

## Verification

- At [commit bbeb549](https://github.com/WoodScene/FOREVER/tree/bbeb549a21e59d9490f20a2b02099ee766a67f48), materialize only the 15 train JSON files, source, scripts and documentation. Pass the released data_superni folder as data_dir. Keep the authors' development and test sets closed.
- [Independent check](../src/check501.py) counted frequencies and compared the formula with the pinned selector over in-memory tables. [Job 7844970](../logs/ed-check501-7844970.log) · [per-task and stage inventory](../results/program/501/inventory.json).
- [Native check](../src/actual501.py) imported the unmodified upstream loader and called it with dataset_id 7 and 8, task_id 14, sampling_ratio 2 and the default random seed. Use datasets 4.1.1 and pyarrow 21.0.0 as listed upstream. [Wheel hashes](../env/forever501.wheels) · [job 7844983](../logs/ed-actual501-7844983.log) · [receipt](../results/program/501/actual.json). Both ordered ID hashes agree with the independent run. No training or inference occurred.
- This finding motivates a **strictly capped** random and stratified control, plus a second uniform control matched to the realized larger count. Match new-task batches, count input and output tokens, count teacher calls and report storage bytes. Verify each buffer at runtime. Any attributed performance effect requires a controlled training experiment.

## Relevance to agent skills

Distinct SQL targets and successful action strings can be almost as numerous as training episodes. A guarantee to store one trajectory for each unique solution can silently become almost full replay. Explicitly count distinct goals, distinct programs and realized exposures for the weights, memory and harness. An installed tool has to be charged for the information and examples used to create it and for its later uses. A smaller prompt by itself is weak evidence of efficient lifelong learning.
