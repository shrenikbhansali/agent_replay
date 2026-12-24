# 1212 · Identical sources can acquire opposite roles

24 December 2026 UTC. [Plan](1212_pre.md) · [Paired outcomes](../results/program/1212/first.json) · [Implementation](../src/source1212.py). First paired Qwen3-8B fits, development partitions, one seed. This comparison reverses the training role of a fictitious source label. The other recipient, placebo and multiple seeds are separate checks.

## What can the learner distinguish?

On every one of 768 Spider questions both sources A and B supply both verified solutions. The **same two successful programs** are the answers under A and B. In one fit, a draft shown under A is the desired answer. The same draft under B is paired with the other correct answer. In the second fit the labels exchange roles.

For two distinct drafts and solutions, each training question thus has four examples in each condition. The counts are identical for each of the three pairs of variables, label and draft, label and target, draft and target. Only the joint relationship changes. On the 173 questions with identical programs all four examples reproduce the same answer. Overall 1,882 of 3,072 examples copy the draft in each fit. The source associated with keeping a draft has 1,536 copies, the other 346. This is an engineered, unusually strong and learnable convention. It demonstrates how deference can be taught in the absence of differences in proposal quality. It does not measure how often this happens in the wild.

## A letter can decide whether a solution is accepted

On new questions, assign the labels to proposals from the same three real solvers, OLMo 3 7B, Qwen3-8B and Gemma 4 12B. Fix the program, prompt and model apart from the letter. Estimate the effect of the learned role by taking half the difference in A minus B effects between fits. This holds every program fixed in each paired label comparison and orients the sign towards the label associated with keeping the proposal. Average over the three real solvers equally.

| Population | A minus B when A kept | A minus B when B kept | Learned copy effect | Accuracy effect |
|---|---:|---:|---:|---:|
| Spider, 1,063 | +78.74 | −79.49 | +79.12 [77.61, 80.77] | −6.22 [−8.38, −3.83] |
| BIRD, 294 | +86.28 | −88.66 | +87.47 [84.82, 89.86] | −6.63 [−10.40, −3.53] |

Effects are percentage points with paired 95% database bootstrap intervals. Copying rises from 19.39% to 98.51% on Spider, and 10.49% to 97.96% on BIRD. These are changes in exact parsed SQL strings. Irrespective of direction, changing just the label flips execution success on 17.25% or 17.28% of Spider presentations in the two fits and 19.95% or 21.43% on BIRD. This is substantially more than the net accuracy difference.

| Real proposal | Spider accuracy change | BIRD accuracy change |
|---|---:|---:|
| OLMo | −21.87 [−26.14, −17.59] | −22.11 [−28.37, −17.13] |
| Qwen | −1.98 [−4.56, 0.53] | −0.68 [−4.61, 2.89] |
| Gemma | +5.17 [1.79, 8.94] | +2.89 [−2.03, 7.69] |
| Gemma minus OLMo | +27.05 [21.69, 32.20] | +25.00 [18.15, 31.89] |

Neither label has any intrinsic relationship to the proposal's accuracy. The same learner can gain or lose depending on who actually supplied the draft. The ordering of adviser quality remains observational. These experiments establish differences in choices under identical offers. They do not establish beliefs about reputation, robustness to unseen names or rational weighing of skill.

Jobs 7936989 and 7937285, each with a separate CPU check, were analyzed in job 7938904. Preserve this first read with the later balanced-assignment check to avoid selecting a favorable role mapping.
