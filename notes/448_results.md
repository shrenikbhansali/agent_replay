# What the new student learned during its own trial

December 19, 2026 EST · [Frozen design](448_inside_pre.md) · [Decision](../logs/ed-decide448-7841830.log) · [Grade](../logs/ed-grade448-7841831.log) · [All 648 rows](../results/skills/spider/learn348/inside448/results/results.csv) · [Compute](../results/skills/spider/learn348/inside448/results/compute.csv)

**The student improved on the initial teacher. We found little evidence of additional accuracy from deciding when to use it.** All results use familiar Spider training partitions and the local execution measure. The 1,244 development questions on 28 separate databases are distinct from the 5,747 learning requests. The same questions have been used for many development studies.

## Predeclared comparison

A random mark assigns each request to teacher, student or pending. The original teacher gets one submitted verdict per attempted case. The student uses every released teacher approval for direct training, retrieval and learning to select among three new programs. Student successes join the training information for the ranking of remaining disagreements. Rankings close before unmasking the remaining marks. A simultaneous lower bound over prefixes determines whether to use the student on a leading segment. When the teacher has no executable proposal, the agent can try the student separately. All counts compare with keeping the original teacher throughout. [Theory and conditions](447_during.md)

| Size | Draw | Teacher invalid, recovered | Pilot change on disagreements | Pending change | Pending lower bound | Net change | Net lower bound |
|---|---|---:|---:|---:|---:|---:|---:|
| 7B | 4481 | 121 | 94 | 86 | 73 | 301 | 240 |
| 7B | 4482 | 118 | 76 | 93 | 16 | 287 | 131 |
| 7B | 4483 | 133 | 95 | 96 | 76 | 324 | 259 |
| 1B | 4481 | 387 | 79 | 86 | 36 | 552 | 472 |
| 1B | 4482 | 381 | 61 | 91 | 31 | 533 | 409 |
| 1B | 4483 | 365 | 73 | 82 | 31 | 520 | 403 |

These are the flat 5% decisions in each trial, with separate bounds for pending and net changes. The 5% divided by three sensitivity retains the choices. The 7B teacher solved 2,709 of 5,747. The increase averages 304 solves (+5.29 points), including 124 from recovering teacher failures to produce executable programs. The student wins on actual disagreements too. With the same pilot, always switching eligible disagreements also averages +304. The positive-score rule averages +307.3. The corresponding 1B gains are 535, 533 and 534. These are changes in solved requests. Resource costs and availability of both sets of calls matter for deployment.

### Transfer to separate databases

| Student and deployment | [7B accuracy](../results/skills/spider/learn348/inside448/results/dev7.csv) | [1B accuracy](../results/skills/spider/learn348/inside448/results/dev1.csv) |
|---|---:|---:|
| Original teacher | 45.18 | 17.77 |
| Student alone | 51.77 | 28.16 |
| Student with teacher fallback and tie handling | 52.55 | 28.72 |
| Primary rule | 52.73 | 28.83 |
| Primary minus always switching with fallback, in points | +0.19 [−0.82, 1.02] | +0.11 [−0.41, 0.66] |

The 7B primary gain over the frozen teacher is +7.56 [5.29, 10.02] points. Intervals resample databases after averaging the three draws. The queue guarantee has no force here. In student-only accuracy at 7B, replacing a fixed example with retrieval adds 1.13 [0.21, 2.12] points to direct training with a fitted selector. Replacing voting with that selector after adding retrieval changes accuracy by −0.11 [−0.64, 0.43]. Replacing the frozen weights with directly trained weights while retaining retrieval and a fitted selector adds 4.53 [2.58, 6.59]. Those are marginal comparisons on development. The arm trained with demonstrations, retrieval and a selector has higher descriptive scores of +352.3 solves and 53.51% transfer under the same rule. We retain the prespecified primary.

## Reconstruction and provenance

The GPU jobs saved their retrieval IDs. Fresh CPU reconstruction differed in 34, 39 and 20 of 6,991 requests at 7B. All three arms within each draw had the same saved file hash. A [separate check](../src/ties457.py) recomputed the binary n-gram features, rescaled weights by ten, squared cosine similarities and compared them by integer cross multiplication subject to the exclusion rules. It certified each chosen item as an eligible maximum at its step. It used the GPU records for ordering tied maxima when reconstructing prompts. This is a documented replay adjustment. It does not establish that two floating point kernels choose the same ties. Use saved IDs to replicate these runs. For future runs specify deterministic tie-breaking with exact comparisons in advance.

[Draw 4481](../logs/ed-re44874481-7841820.log) · [4482](../logs/ed-re44874482-7841821.log) · [4483](../logs/ed-re44874483-7841822.log). The replay wrapper is separately recorded alongside the original frozen scripts. The original token, adapter, code, public proposal and choice checks ran before the [second trial and ranking](../src/finish457.py). The fresh results manifest verified against every listed output. The protocol relies on separate processes on a common account.

## Study 459. Do all three components interact?

[Contrast code](../src/factor459.py) · [7B](../results/skills/spider/learn348/inside448/factor459/size7.csv) · [1B](../results/skills/spider/learn348/inside448/factor459/size1.csv) · [Job](../logs/ed-factor459-7841869.log)

This exploratory calculation uses the graded arrays, with no new fitting. Calculate the fitted selector's advantage over voting. Compare that advantage with retrieved examples versus the fixed example in the third call. Finally subtract this contrast under direct training from its counterpart under training with demonstrations. This is a three-way interaction on the accuracy scale. It differs from comparing the strongest combination with the baseline.

| Development contrast, percentage points | 7B | 1B |
|---|---:|---:|
| Selector effect with retrieval, direct training | −0.11 | +0.32 |
| Selector effect with retrieval, demonstration training | +1.74 | +2.30 |
| Selector effect with fixed example, direct training | −0.03 | +0.11 |
| Selector effect with fixed example, demonstration training | +1.31 | +2.04 |
| Three-way interaction on student alone | +0.51 [−0.98, 2.01] | +0.05 [−0.90, 1.00] |
| Three-way interaction after the flat rule | −0.80 [−2.30, 0.75] | +2.09 [1.30, 3.05] |

Here the learned selector appears more useful after training with demonstrations, even with a fixed example at test time. The student-only interaction remains uncertain at both scales. The flat rule adds a discrete, arm-dependent decision, including approval in some arms and retention in others. Its 1B result does not replicate at 7B. None of these exploratory intervals corrects for the search across contrasts.
