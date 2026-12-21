# When do different learned versions help the tool planner?

[Design](442_tool_replicas_pre.md) · [Workflow tasks and split](420_results.md) · [Paired training runs on SQL](440_results.md) · [Procedure](../src/seed442.py) · [Checks and scoring](../src/grade442.py)

Each planner makes three calls, taking a trained version for call one and an independently trained one for calls two and three. Each version saw all 995 solved plans. D saw only the request as input during training. M saw three retrieved examples as well. To study how learning changes the relationship between the calls, **keep the full distribution of each call exactly fixed on every request**. Draw the training context of the first version uniformly from D and M. Use either the same context or the other one for the second version. Average exactly over six ordered pairs of distinct optimizer draws and both coin outcomes. For comparison we also keep both versions on the same draw. The selector learns from earlier single submissions for every assignment, and we separately test a common fixed vote.

### Results

Each of the first four numeric columns is the agent’s accuracy in percent. Each subsequent entry is a difference in percentage points with independent draws in both arms, different context minus same context. Valid measures whether any one of the three plans passes local checks. Reach measures whether any is correct. Intervals resample tool groups within each domain and keep the same learning runs. These are development comparisons on the same 1,144 workflows.

| Size | Calls | Same context and draw | Same context, new draw | Different context, same draw | Different context and draw | Δ valid | Δ reach | Δ vote | Δ submitted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 7B | MCE | 52.62 | 53.58 | 56.12 | 56.22 | +4.27 | +3.13 | +2.48 | +2.64 [2.05, 3.25] |
| 7B | DAB | 46.66 | 47.46 | 52.00 | 52.05 | +3.89 | +4.83 | +3.71 | +4.59 [3.76, 5.41] |
| 7B | DMX | 56.31 | 56.46 | 56.06 | 56.11 | +0.23 | −0.07 | −0.14 | −0.35 [−0.86, 0.15] |
| 1B | MCE | 32.36 | 33.17 | 39.76 | 39.66 | +10.40 | +7.05 | +6.02 | +6.50 [5.62, 7.39] |
| 1B | DAB | 31.26 | 31.74 | 36.87 | 36.93 | +4.45 | +5.03 | +3.89 | +5.19 [4.37, 6.00] |
| 1B | DMX | 39.85 | 39.83 | 37.50 | 37.45 | −1.02 | −1.67 | −2.21 | −2.38 [−3.11, −1.67] |

At 7B, the effect on accuracy for repeated retrieval (MCE) was +3.05 [2.26, 3.87] in the Hugging Face inventory and +1.98 [1.11, 2.90] in multimedia. On this procedure a 4.27 point decrease in requests without a valid plan combines with 1.14 points more requests where the planner has at least one valid plan but no correct plan. This yields 3.13 additional points of reach. Losing 0.49 more points in selection gives the observed improvement. With repeated direct input (DAB), a 3.89 point reduction in the first failure count and a 0.94 point reduction in the second both help. With three different prompts (DMX), the first improves by 0.23 points while the second worsens by 0.31 and selection loses another 0.28. Figures rounded separately.

The strongest reversal is at 1B. The two domains give +6.45 and +6.58 on repeated retrieval, −2.19 and −2.69 on mixed prompts. Under repeated retrieval the planner gains 10.40 points in valid plans, gives up 3.35 to valid plans without a correct one and loses 0.55 in selection. With different prompts these changes are −1.02, −0.65 and −0.71. The vote also reverses sign, so optimizing the selector is insufficient to explain this result.

### Comparisons without matched marginals

Holding the procedure fixed, using only M-trained models with independent draws is a strong alternative when all calls read the same retrieval. Against this rule the combination gains **1.28 [0.29, 2.32]** at 7B and loses **1.27 [0.46, 2.08]** at 1B. Using two D-trained models on mixed prompts gives 57.72 at 7B, above the 56.22 seen with the combination on repeated retrieval. At 1B the gain from mixing under repeated retrieval partly reflects the weakness of D in that setting. The best practical rule can specialize which version runs first or use a common training procedure and different prompts. All effects compare frozen previously collected generations, with a learned selector trained from a single prior verdict on each of 829 workflows. They establish a dependence effect and give no guarantee that an updating agent can exploit it on a new stream.

| Model | Fit and grade | Per assignment | Full contrasts by domain |
|---|---|---|---|
| 7B | 7811401, 7811405 | [Cells](../results/skills/graphs/work420/recombine442/grade7/cells.csv) | [All](../results/skills/graphs/work420/recombine442/grade7/all.csv) |
| 1B | 7811426, 7811440 | [Cells](../results/skills/graphs/work420/recombine442/grade1/cells.csv) | [All](../results/skills/graphs/work420/recombine442/grade1/all.csv) |
