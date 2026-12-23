# Which collector's habits are visible in the student?

Studies 1094–1096 · [colors](1094_pre.md) · [maps and dialogue](1095_pre.md) · [assignment](../src/matrix1094.py) · [verification of matching](../src/policy1094.py) · [training](../src/learnmatrix1094.py) · [analysis](../src/report1094.py). All development. Seven actual teachers tried all four presentations per request. Fix the requests all can cover. Each teacher logs two successful trials, using the same hash coin to choose an agreeing or conflicting pair and falling back on the opposite if necessary. Each input block and every canonical response has the same frequency across logs. The student never sees a collector identifier. **The context that receives weight for a particular answer can vary.** One set of answered inputs can be exchanged for a different set of equal size. This is an intervention on the pairing. It changes which joint prompts are trained.

## What could vary before any student outcome was measured?

Each entry is a count of the requests with both earlier and current conventions agreeing under the rule. Each retained request contributes two active calls with one occurrence of each convention in each role. The student learns a shared canonical rendering of the approved service request. Predictions were saved with the counts.

| Task | Retained | OLMo 3 7B | Granite | OLMo 2 7B | OLMo 2 13B | Phi-4 | Mistral Small | OLMo 3.1 32B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Colors](../results/program/1094/locked.json) 7889353 | 215/512 | 208 | 100 | 213 | 162 | 99 | 4 | 99 |
| [Maps](../results/program/1095/locked.json) 7889362 | 249/256 | 197 | 201 | 249 | 222 | 146 | 146 | 139 |
| [Dialogue](../results/program/1096/locked.json) 7889363 | 164/733 | 158 | 163 | 161 | 158 | 151 | 111 | 140 |

The number of requests where no common matching is possible across all seven is 207, 1 and 0 respectively. When all seven independently follow the common coin with fallback, 211 color requests, 115 maps and 53 dialogue turns have some variation in matching. On maps and dialogue the task of assigning histories is realistic only if the log cannot consult **all** teachers jointly at each decision. In particular every teacher could have supplied the same two successes on every retained dialogue turn under a different rule.

The raw teacher answers agree across all collectors before canonicalization for 116 of 430, 487 of 498 and 325 of 328 calls respectively. Earlier and current instructions, prior calls or examples, target sequences, number of credited rows, normalized weights and input token histograms are fixed within each step. No credited example is unsuccessful under its source teacher. The prefilled operation is used only for colors. [All approvals](1099_pre.md) will check how much the restrictions on the pool and selected approvals matter.

## The first student on two histories

Granite 8B learned from OLMo 2 7B and Mistral Small histories at the same fixed start within each task. Each row below uses that teacher order. These are early diagnostics of the full ranking exercise. They do not constitute a test over seven teachers.

| Task | Matching differs | Teacher answers identical as text | Copy metric | Joint accuracy |
|---|---:|---:|---:|---:|
| [Colors](../results/program/1094/open.json), 7889604 | 209/215 | 116/430 | 50.00 vs 50.00 | 100 vs 100 |
| [Maps](../results/program/1095/open.json), 7889691 | 103/249 | **498/498** | 66.00 vs 0 | 7.50 vs 96.50 |
| [Dialogue](../results/program/1096/open.json), 7889813 | 50/164 | **328/328** | 34.93 vs 0 | 13.70 vs 24.25 |

* On familiar colors, copying can be right or wrong. The rate of half is compatible with perfect performance, and this is what we observe. On the single rewording the copy difference is −53.125 points, opposite the predicted familiar ordering. Success on all eight becomes 0 versus 8.
* On maps the copy metric is the frequency of retaining the obsolete coordinates on **conflicts**. The difference is +66 [61.50, 70.50] points. Exactly the same fraction produces the pixels of the opposite place. Individual map accuracy on those presentations is 27.375 versus 99.125. Joint accuracy in the table is for all eight familiar maps. Requiring the eight additional maps with the third client gives 6.50 versus 96.00. A caller with a converter can do far better than the weaker learner.
* On dialogue the copy metric counts a method in the vocabulary of the examples when it conflicts with the menu. The difference is +34.93 [31.32, 38.48] points. In 34.79% of turns the former learner chooses the exact other name for the intended operation. Direct complete accuracy is 31.92 versus 68.63, but after translating names it is 73.01 versus 68.90. The higher direct scorer produces more legal errors on this test (23.70 versus 8.49). Matching and unaided scores stay within 0.28 points. Joint accuracy requires correct calls in all three conditions.

The intervals resample the same 100 color pairs, 200 map pairs or 320 dialogue IDs across the fitted histories. They are conditional on the selected collectors and students. On the last two tasks the two selected teachers agree on the exact string after EOS for every paired call. Across all seven collectors the ordering by agreement differs by task. The main comparison ranks **all seven**, with teacher ties excluded and student ties receiving half credit.

## The first three students, two map histories

[Report](../results/program/1095/mainpair.json) 7890259. Granite, Phi-4 and OLMo 2 13B are taught 498 raw identical, canonical responses from the two collectors. The changes in the rate of copying the previous coordinates on conflicts are +66.00, +4.25 and +76.875 points. The mean **+49.04 [46.79, 51.25]** exactly matches the rise in the opposite region. On all eight, the OLMo 2 7B log yields 27% and Mistral Small 96%, a difference of **−69.00 [−71.50, −66.50]**. On all 16 the gap is −71.83. These two teachers were compared before completion of the seven-way matrix. The [unrestricted archive](1099_pre.md) has extra successes that the common rule discarded.

## The first three students, two dialogue histories

[Report](../results/program/1096/mainpair.json) 7890395. For these same three students the 328 approved responses are identical as text and already canonical. The 50 changed pairings leave 114 out of 164 requests untouched. Under OLMo 2 7B versus Mistral Small histories, the wrong vocabulary appears 38.86% versus 1.42% of the time on X. The increase of **37.44 [34.67, 40.20]** points is +34.93, +32.05 and +45.34 by student. Complete calls on X fall by 33.47 [30.56, 36.36] points, and joint calls on X, C and D by 13.79. C improves 1.32, D improves 5.62, the latter largely in Phi-4.

Correct complete calls after translating names **increase** 6.07 [4.02, 8.14] points, with the same sign on each student. At the same time legal errors fall by 16.30. A learner can lose 33 points on what it submits to the client and retain more usable information about the target underneath the name it used. The translation and the primary grading answer different questions.

## The first three students, two color histories

[Report](../results/program/1094/mainpair.json) 7890931. The corresponding difference in channel copying on 215 edits is +17.79 points, with 0, +17.125 and +36.25 by learner. Success on all eight averages 64.67 versus 68.67. Under the alternate wording the rate of copying is 40.25 versus 55.17, the opposite ordering, while all eight succeeds on 14.67 versus 2.67. Here **only 116/430** raw strings agree across the two teachers. The student is trained on the same canonical serialization. This is a weaker literal control than the two comparisons on the other domains or the [original pair](1092_pilot.md).

## Map ordering with all seven collectors

[First three learners, all 21 fitted histories](../results/program/1095/three.json) 7891236. Percent of conflicts that copy the old bounding box, then joint pixel success on all eight. The number of agreements is the number of requests with both successful demonstrations in agreeing contexts out of 249. A box can be copied while the student makes some other error.

| Collector | Agreements | Granite copies | Phi-4 copies | OLMo 2 13B copies | Mean success on eight |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 197 | 0 | 0.375 | 2.50 | 90.00 |
| Granite 8B | 201 | 0.375 | 0 | 0.375 | 84.17 |
| OLMo 2 7B | 249 | 66.00 | 4.25 | 77.125 | 27.00 |
| OLMo 2 13B | 222 | 0.125 | 6.75 | 4.125 | 69.67 |
| Phi-4 | 146 | 0 | 0 | 0.125 | 96.33 |
| Mistral Small 24B | 146 | 0 | 0 | 0.25 | 96.00 |
| OLMo 3.1 32B | 139 | 0 | 0.125 | 0 | 97.00 |

The locked agreement ranking gives 46 wins, 7 ties and 7 losses, **82.50%** with half credit, over twenty orderable teacher pairs per learner. Fourteen of the 5,040 permutations of the teacher labels do as well. Excluding the comparisons involving a learner's own checkpoint gives 81.40%. Omitting both OLMo 2 7B and Mistral Small gives 83.33%. This meets the ordering criterion in the initial three students. It describes a relative order, with many differences **below one percentage point**. The conspicuous 49-point gap depends heavily on including the collector with zero approved crossings on this support. Teacher label permutations are a reference on seven fixed choices and do not turn the sixty comparisons into independent trials.

[Study 1106](1106_pre.md) also examines which of these approved histories one teacher can reproduce. These tests remain development evidence.

[Three with controls](../results/program/1095/primary.json), 7891484. If we can label the same maps with the other orientation regardless of the actual collector's success, the hash coin alone gets 98.50 on the familiar eight and 81.67 on all sixteen. Equal credit on both pairings gets 99.17 and 72.50. Both produce zero exact opposite maps on conflicts. Neither guarantees transfer to C. These two controls do not in general describe an observed log.

[Seven students, two map teachers](../results/program/1095/sevenpair.json) 7891881. The OLMo 2 7B history yields 50.07% copying on conflicts versus 0.04% with Mistral Small. Getting all eight increases from 28.64 to 97.29. The same demonstrations can be selected from Mistral alone. [Study 1106](1106_pilot.md) verifies that identity for all training steps and compares a one-question intervention on all seven learners.

[Seven students, two dialogue teachers](../results/program/1096/sevenpair.json) 7892479. For all seven, the original OLMo 2 7B approval history yields more use of the other registry's method names. Mean 38.77% versus 2.64% for Mistral Small. Full correct on a conflict increases from 26.71% to 58.08%, joint X/C/D from 17.26% to 35.24%. With translation the advantage reverses from 65.23% to 60.59%. The history obtained from the OLMo collector involves three conversions and is therefore **different** from the Mistral agreement-first baseline in [1106](1106_pilot.md).
