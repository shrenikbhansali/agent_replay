# Looking for a key improves rehearsal, subject to substantial errors

2026-12-15 19:43 UTC. All 72 students and six prior-reader jobs complete. CPU 7775135 checked the six teachers, re-created all 72 training sets and distributions, matched 6,624 paired scores by method, comparison, stage and split, and checked parent, target, response and adapter hashes. Three split means per dataset. OLMo 2 1B, 1:8 old replay. No test scorer inputs to the system. All methods except Mixed and the explicit oracle lack labels for new overrides. 136 uses the whole stage's log to prepare examples. The prior study 131 distillation reads records previously seen in the log.

| Student | A J | B D | B F | B R | B J |
|---|---|---|---|---|---|
| Unrelated |56.1 / 55.3|97.0 / 96.1|37.1 / 28.2|92.3 / 94.1|32.3 / 26.4|
| Blank |63.4 / 65.9|96.3 / 96.1|77.7 / 75.3|78.8 / 78.9|60.5 / 59.6|
| Raw distillation from random training list (131) |62.9 / 66.3|96.2 / 94.5|76.5 / 80.1|78.0 / 80.0|58.4 / 64.4|
| **Proposed key with shared action** |61.0 / 59.3|96.5 / 95.9|87.0 / 89.7|81.2 / 75.0|70.4 / 66.7|
| Panel only |62.2 / 60.1|96.3 / 95.9|85.9 / 84.4|78.4 / 81.5|67.0 / 68.6|
| Panel plus exclusions |62.3 / 61.7|96.5 / 95.9|85.8 / 85.0|79.2 / 82.3|67.5 / 70.0|
| Full catalog codes |61.0 / 62.4|96.4 / 96.3|84.8 / 87.8|79.3 / 80.0|67.3 / 70.1|
| Plain multiple choice |49.7 / 55.9|95.4 / 95.2|63.8 / 72.1|80.4 / 81.8|48.7 / 58.3|
| Character overlap |59.5 / 58.7|96.5 / 96.1|78.5 / 81.6|79.8 / 78.3|62.0 / 63.4|
| Random key |32.1 / 43.8|96.0 / 94.7|39.5 / 43.9|78.8 / 82.6|27.4 / 33.7|
| Key itself as request |54.0 / 53.2|96.4 / 96.5|40.3 / 31.1|92.2 / 93.2|35.5 / 27.7|
| Selected boards, default label |25.8 / 34.8|97.0 / 95.9|1.4 / 0.3|96.6 / 95.4|0.6 / 0.1|
| Selected boards, raw distillation |63.1 / 60.8|96.2 / 94.7|80.1 / 82.3|82.0 / 73.6|64.6 / 60.1|
| Selected boards, projected (133) |63.4 / 60.2|96.8 / 95.4|78.6 / 79.5|87.2 / 83.1|67.7 / 65.6|
| Selected boards, privileged answers |63.2 / 54.4|96.5 / 96.0|82.7 / 90.5|86.9 / 69.1|71.5 / 61.3|
| Mixed, privileged histories |68.9 / 67.3|96.6 / 94.7|90.6 / 89.6|88.9 / 88.9|81.5 / 81.4|

Values in CLINC / BANKING order. The proposed learner improves all five on the new services by 38.15 [25.59,46.78] / 40.30 [31.84,55.18] over identical histories without synthesized records and by 9.90 [1.95,17.77] / 7.10 [−16.02,19.82] over deleting all boards in B. The negative extreme is important. The model with 89.7 average F in BANKING accepts too many unrelated changes on one split. Its 2.31 points over random-list distillation in BANKING miss the forecast. The 72 J and 82 R targets fail on both, the D and older J guardrails pass on the means. The primary improves J over using the key name as request by 35 / 39 points, but changes by +3.45 / −1.86 versus raw panel and +2.86 / −3.32 versus panel plus exclusions. Evidence for learning where exceptions apply. No evidence here that learning shared defaults across requests is necessary.

## Training label audit

The hidden true key was reconstructed on 78.1 / 87.5 percent of synthetic examples by the primary, 75.8 / 76.6 by raw panels, 76.5 / 78.1 adding exclusions, 77.1 / 77.4 by coding full catalogs, 55.7 / 69.8 by character overlap, 22.5 / 29.9 by plain multiple choice with the adapter disabled, 6.5 / 9.6 by random choice. The shared action bucket alone with no ranking achieved 20.1 / 34.0. The gap over cheap controls passes but CLINC misses the 80-point absolute and 3-point gain requirements. No B ground truth enters these computations before a separate annotation audit, except in the declared oracle.

Under the primary, 55.6 / 60.7 percent of synthetic lists require a real response change, compared to 17.8 / 23.3 under 131. The hard targets are correct 85.4 / 91.5 overall with 79.7 / 88.7 precision among changed predictions. On the subset with no applicable key, the targets are wrong 67.0 / 67.2 percent of the time. Applying 133 to the same prompts cuts this to 34.4 / 28.2 and raises the student resistance, but slightly reduces J. The teacher cost of raw panels per split averages 47,256 / 32,043 forward queries, 3.87M / 2.87M unpadded tokens. A student uses only one direct evaluation per prompt. No time savings claimed. The distractor generator assigns an action different from the key's default, so observation of the other two actions for one key can leak its usual action by elimination. The selector does not do that elimination. Future tests need neutral payloads and to report sensitivity to this cue.

H100 and H200 39 jobs apiece. 1,113 GPU seconds for prior reads across all variants, 7,146 for students. Submission timeout for 7775086 resolved by checking the exact Slurm SubmitLine and saving it, no duplicate. CPU artifacts 7774539, 7774558 and 7775135. See logs/cl_136*_commands.txt, results/cl/catalog_olmo1, src/cl_catalog*.py. These results motivate testing restricted requests and correct review examples, and comparing a fixed early checkpoint with a moving one.
