# Names are informative about memory use, and prefix protection is optional here

2026-12-15 18:52 UTC. Study 132. Three matched MQuAKE-T splits, 45 historical changes in total, 1B. All data, scoring and limits as in 129. The matched name indicates the exact record in all 576 live warm changes out of 3,072 examples in each split with no false match. Thus an explicit copy mechanism makes the indirect supervision in the training data especially strong. Training and inference are described in 132_open_pointer_pre.md.

| B outcome | D | F | R | All five | D other entities | F other | R other | All five other |
|---|---|---|---|---|---|---|---|---|
| Plain unrelated | 99.8 | 21.8 | 99.3 | 21.8 | 81.8 | 26.3 | 76.9 | 23.4 |
| Plain blank | 100.0 | 56.5 | 82.9 | 47.9 | 81.4 | 53.6 | 56.6 | 36.2 |
| Copy if warm name listed | 99.8 | 63.2 | 72.7 | 47.5 | 81.8 | 56.9 | 55.9 | 37.4 |
| Also respect archives | 99.8 | 63.2 | 76.6 | 51.4 | 81.8 | 56.9 | 62.1 | 43.6 |
| Pointer before B | 0.2 | 63.1 | 0.2 | 0.0 | 2.0 | 63.2 | 1.2 | 0.5 |
| Continue pointer | 100.0 | 56.0 | 96.3 | 54.3 | 80.2 | 51.6 | 71.9 | 41.5 |
| Pointer all positions | 100.0 | 58.8 | 93.6 | 55.6 | 81.1 | 57.1 | 72.1 | 44.3 |
| Pointer suffix only | 100.0 | 63.1 | 83.5 | 54.2 | 81.4 | 63.2 | 72.4 | 50.1 |
| Direct mixed labels | 100.0 | 98.0 | 96.1 | 94.1 | 83.0 | 91.4 | 72.3 | 68.1 |

The primary protection forecast fails. On studied chains the protected copy decision raised F by 4.3 points, far short of 25, and reduced the joint score by 1.4 points versus all-position learning. On new initial entities it gained 6.1 and 5.8 respectively. On old studied chains all positions achieved 90.8 F / 82.9 all five vs 83.0 / 75.1 with protection, and 92.1 / 86.1 using ordinary continuation. On old unseen leading entities, ordinary archive performance fell from 87.3 to 78.6 with suffix vs 80.2 with all. The gains over the plain unrelated model, absolute warm base, new ordinary and two-checkpoint comparison pass. The two-checkpoint forecast passes even with no role guard. Do not attribute the full advantage of adding the copy operation to the protected weights. The decision can be retained perfectly while the default generator degrades. The real changes are a small, politically concentrated cross-domain check.

The matching decision showed zero protected switches. No generation timed out. The two new-factor variants both used a mean 626,075 training tokens in B. Time was 28.1s for suffix and 27.8s for all positions, 29.6s for continued tuning (pooled hardware). Costs in results/cl/wp_direct_olmo1, logits and canonical predictions in runs/wp_*. CPU 7774002 verified the matching signal, 7774003 scored direct-checkpoint rules, 7774194 checked all twelve source and later runs including reconstruction of lengths, copy choices, greedily generated strings and canonical or alias-based outcomes.

Logs cl_132{warm,warmfix,s11,s23,s47}_commands.txt. 7774007 failed before training because the tokenizer merged punctuation with the newline and the instruction suffix boundary check tripped. Replaced the suffix boundary with a space, retained the earlier variant in src/prior/cl_world_pointer_v1.py. The submission of the retry returned a socket timeout. Job 7774022 was uniquely present on the scheduler with the same arguments, device and script hash. I reconstructed its submission row, confirmed the log and used it without submitting twice. No branch omitted.
