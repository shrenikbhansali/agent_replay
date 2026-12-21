# Independent training draws explain little of the difference

[Specification](440_independent_pre.md) · [Earlier experiment](438_results.md) · [Public selector](../src/seed440.py) · [Verifier and grade](../src/grade440.py) · [Related work](441_joint_literature.md)

At 7B with repeated retrieval, **using two different optimizer draws instead of one raises submitted accuracy by 0.11 points [−0.10, 0.31]** when they use the same kind of training. Holding independent draws fixed, **using two different training contexts adds 2.33 points [1.75, 3.03]**. Coverage rises by 3.33 [2.76, 3.95]. Each question has exactly the same marginal distribution for every deployed call. Each version trains on all the same approved programs. The difference is whether its weight update also saw three retrieved demonstrations.

Given a uniformly random version for calls two and three, the first call can share the training context, share the seed, both or neither. We use all six trained adapters as a **finite comparison population**, average the corresponding coin outcomes exactly per request, then average across requests. Deployment only needs the two drawn adapters. Using one seed in both slots and the same training context shares one adapter. Requiring different seeds implies separately trained adapters. The first call is greedy, so replacing it by another draw introduces no correlated sampling noise across calls. The two temperatures in the last two slots of the repeated procedure remain fixed at 0.7. For each assignment we reproduce the old one-bit selection procedure and freeze its choices before joining the results. It is allowed to adapt to the assignment. A common plurality vote gives similar qualitative results on repeated retrieval.

### Accuracy and matched changes

Each entry in the first four numeric columns is submitted accuracy in percent. Rows have a common answer distribution in each slot under these four designs. The last three columns compare different training contexts to identical training when the two seeds are different. These are percentage points.

| Size | Calls | Same context, seed | Same context, independent seed | Different context, same seed | Different context, independent seed | Δ reach | Δ vote | Δ submitted and paired interval |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1B | MCE | 35.79 | 36.19 | 37.63 | 37.79 | +2.16 | +1.43 | +1.61 [1.05, 2.25] |
| 1B | DAB | 36.31 | 36.39 | 36.90 | 36.98 | +0.71 | +0.48 | +0.60 [0.23, 0.97] |
| 1B | DMX | 37.90 | 38.02 | 38.17 | 38.05 | −0.12 | −0.05 | +0.03 [−0.38, 0.43] |
| 7B | MCE | 53.15 | 53.26 | 55.79 | 55.59 | +3.33 | +1.93 | +2.33 [1.75, 3.03] |
| 7B | DAB | 52.48 | 52.75 | 53.24 | 53.37 | +0.76 | +0.27 | +0.62 [0.23, 0.95] |
| 7B | DMX | 54.31 | 54.52 | 54.84 | 54.88 | +0.29 | −0.09 | +0.36 [−0.20, 1.04] |
| 13B | MCE | 62.08 | 62.47 | 62.94 | 63.19 | +1.34 | +0.66 | +0.72 [0.33, 1.19] |
| 13B | DAB | 62.33 | 62.22 | 62.81 | 62.80 | +0.70 | +0.56 | +0.58 [0.12, 0.95] |
| 13B | DMX | 63.00 | 63.34 | 62.98 | 63.22 | +0.05 | −0.01 | −0.13 [−0.49, 0.22] |

MCE repeats retrieval and DAB repeats the direct prompt. Both have two sampled calls following the greedy one. DMX uses three greedy prompts with different memory inputs, direct, retrieval and random examples. Joint sign-multiplier intervals on submissions for MCE, adjusted across the three procedures and two outcomes per size, give +0.83 to +2.38 at 1B, +1.49 to +3.17 at 7B and +0.20 to +1.25 at 13B. The study used 1,244 familiar development questions. Resampling databases holds all training draws fixed. Differing seeds are different optimization runs, without an independent data draw.

### Unconstrained choice

The above experiment preserves per-slot marginals to isolate dependence. An agent optimizing accuracy can instead use only M-trained models for repeated retrieval. Comparing mixed training to this stronger control with independent seeds gives −0.50 [−1.39, 0.26] at 1B, +0.82 [−0.32, 2.12] at 7B and +0.02 [−0.90, 1.00] at 13B. Thus the identification exercise succeeds, but a deployment win over the best fixed choice is unproven. A practical method will need to select an allocation using the agent's own experience and compare to the best common procedures, including using distinct prompts.

### Record

| Model | Fit and grade | Configurations | Paired contrasts | Simultaneous checks |
|---|---|---|---|---|
| 1B | 7811309, 7811342 | [Means](../results/skills/spider/learn348/refresh363/reps373/seed440/grade1/populations.csv) | [Contrasts](../results/skills/spider/learn348/refresh363/reps373/seed440/grade1/all.csv) | [Sensitivity](../results/skills/spider/learn348/refresh363/reps373/seed440/grade1/simultaneous.csv) |
| 7B | 7811308, 7811335 | [Means](../results/skills/spider/learn348/refresh363/reps373/seed440/grade7/populations.csv) | [Contrasts](../results/skills/spider/learn348/refresh363/reps373/seed440/grade7/all.csv) | [Sensitivity](../results/skills/spider/learn348/refresh363/reps373/seed440/grade7/simultaneous.csv) |
| 13B | 7811310, 7811341 | [Means](../results/skills/spider/learn348/refresh363/reps373/seed440/grade13/populations.csv) | [Contrasts](../results/skills/spider/learn348/refresh363/reps373/seed440/grade13/all.csv) | [Sensitivity](../results/skills/spider/learn348/refresh363/reps373/seed440/grade13/simultaneous.csv) |

The 1B grade submission timed out at the client and was already accepted. Its unique Slurm ID was recovered from scheduler accounting before any retry. All three grades completed and reproduced the earlier shared-seed assignments.
