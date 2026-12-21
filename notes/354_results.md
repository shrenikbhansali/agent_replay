# Teaching a smaller model to write the query

[Plan](354_generation_pre.md) · [Approved data only](../src/school.py) · [Training](../src/schoollm.py) · [Verification](../src/schoolcheck.py) · [Evaluation](../src/schoolscore.py)

A 7B collector attempted 5,747 training tasks once each. It had four drafts and their ungraded execution reports. Its separately initialized successor sees only a typed schema, question and SQL program verified by the corresponding database instance. Rank-8 LoRA updates attention and MLP projections for 192 steps of 16 examples. At deployment this successor has one greedy call without any examples, error report, vote or selector. The start column regenerates the same prompt using the original instruction checkpoint in the same batches. Percentages concern 1,244 new questions on 28 other databases within Spider's training distribution. These are development results, one training seed. Intervals are paired by database, conditional on the training run.

B and P refer to which archive supplied the student. B used failures as well as successes during collection. B all has 3,016 approvals and P all has 2,920. They shared 2,867 successful requests, with five submitted using different procedures. Equal keeps matched numbers in each block for a total of 2,920 per side, with the common successes in the same training positions. This resamples B exclusives and also changes the order relative to the full runs. Each trained learner processed 3,072 example presentations. All action, training and output counts are in the linked summary files.

| Student | Start | B all | P all | B equal | P equal | B vs start | B − P all | B − P equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B](../results/skills/spider/learn348/teach354/run354_7_4_1_3541/groups.csv) | 11.33 | 34.32 | 35.21 | 35.29 | 35.61 | 22.99 [18.21, 28.74] | -0.88 [-2.43, 0.93] | -0.32 [-1.08, 0.55] |
| [7B](../results/skills/spider/learn348/teach354/run354_7_4_7_3541/groups.csv) | 39.47 | 47.99 | 47.11 | 48.39 | 48.15 | 8.52 [5.65, 11.72] | 0.88 [-0.47, 2.17] | 0.24 [-0.68, 1.17] |

| Student | B wins | Any original | New wins | Missed old | B vs any old | Equal gain, nonempty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B](../results/skills/spider/learn348/teach354/run354_7_4_1_3541/summary.csv) | 427 | 278 | 232 | 83 | 11.98 [7.79, 16.68] | -0.32 [-1.03, 0.43] |
| [7B](../results/skills/spider/learn348/teach354/run354_7_4_7_3541/summary.csv) | 597 | 687 | 73 | 163 | -7.23 [-10.13, -4.46] | 0.32 [-0.59, 1.22] |

The second table compares B all against the set of the student's **own original four** proposals. The new wins are cases in which none of the original proposals solved the question. The missed old column counts those for which a correct original proposal existed and the new generation fails. B vs any old is the net effect in points. The last column is the equal-volume B minus P contrast counting a correct but empty answer as zero.

### What changed

The 1B learner trained on B achieves 34.32%, compared with an original four-proposal ceiling of 22.35%. Reusing the verified programs created capabilities beyond choosing among its earlier proposals. At 7B the one-call student gains 8.52 points over its fresh baseline but trails its original four-proposal selector and attainable ceiling. Its 73 new successes coexist with 163 losses against the perfect selector. The 7B baseline in this evaluation is 39.47% versus 39.23% in [353](353_results.md). The inputs and model are held fixed, the batches of greedy generation differ. We retain the new comparison for matching evaluation batches.

A substantial gain relative to the original model is compatible with **no detectable advantage of the rejection-aware teacher**. Both B-minus-P intervals contain zero in both size settings. The large, largely shared positive archive and supervised model update are plausible explanations of the common gain. No evidence here establishes that rejections generally improve the quality of a learned SQL generator.
