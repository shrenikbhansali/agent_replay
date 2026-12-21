# Multi-hop questions about actual changes

2026-12-15 18:35 UTC. 129 complete. On three held-out splits of historical revisions, learning old facts alongside unrelated bulletins suppressed later use of a bulletin containing the new answer. The average loss was 34.7 points for new phrasings of studied chains and 27.3 points on other initial entities. This is an adapted continual-learning experiment on MQuAKE-T, distinct from its published evaluation, and measures recall of historical snapshot names only. The preregistered seen-chain primary forecast passes. The generalization control reveals damage to old-cohort F on unseen entities. Do not describe the entire old capability as preserved on this benchmark.

## Results in percentages

Each entry reports a mean over splits, with questions equally weighted within a revision, then equal weight per revision. Canonical name after NFKC, case folding, punctuation and whitespace normalization. No substring match. OLMo 2 1B Instruct. Here D denotes ordinary recall without records. F requires correct listed values before and after the one real revision. R requires the listed original answer, ignoring unrelated updates and honoring a request for the archive. The five-way score asks for success under all five prompts for the same question. No result below is a current fact claim.

| Exposure | A D | A F | A all five | B D | B updated | B F | B R | B all five |
|---|---|---|---|---|---|---|---|---|
| **Restated study questions** | | | | | | | | |
| Before B | 99.5 | 87.4 | 78.2 | 0.5 | 64.4 | 59.3 | 0.0 | 0.0 |
| Blank | 99.5 | 90.8 | 85.3 | 100.0 | 56.5 | 56.5 | 82.9 | 47.9 |
| Unrelated | 99.5 | 88.1 | 85.1 | 99.8 | 21.8 | 21.8 | 99.3 | 21.8 |
| Mixed with target updates | 99.0 | 92.8 | 88.6 | 100.0 | 98.0 | 98.0 | 96.1 | 94.1 |
| **Unseen leading entities** | | | | | | | | |
| Before B | 87.7 | 82.6 | 65.0 | 1.2 | 58.9 | 54.5 | 0.0 | 0.0 |
| Blank | 79.9 | 77.4 | 58.8 | 81.4 | 54.1 | 53.6 | 56.6 | 36.2 |
| Unrelated | 79.2 | 66.9 | 54.5 | 81.8 | 27.0 | 26.3 | 76.9 | 23.4 |
| Mixed with target updates | 78.0 | 79.9 | 62.0 | 83.0 | 92.6 | 91.4 | 72.3 | 68.1 |

Each B history was preceded by the same A checkpoint and included complete A rehearsal at 1:1, 384 steps of eight new and eight old, with old examples shuffled. B before the switch has very poor ordinary knowledge of the requested snapshot. Pretraining may contain these names and stories. These evaluations measure behavior conditional on task training. Two of three question variants per studied chain supply training prompts. A fresh variant tests that same case. The other initial entities share a final revision but no training prompts. No supporting path or explanation is shown. The prediction is an unrestricted name, greedy until EOS or 20 tokens. All 31,020 generations reached EOS. No update test feeds back into training. Only mixed contains B changes as labels (576/3072, many repeats). A simple two-checkpoint rule on unrelated histories takes the initial model's answer if it matches a displayed name, and otherwise retrieves the new checkpoint's ordinary answer. Its B all-five is 47.5 and 37.4 in the two regimes, rising to 51.4 and 43.6 by explicitly using ordinary recall for archive queries. These improve on the corresponding post-tuning values but lower old performance on studied chains (78.7 / 80.2 vs 85.1). See 132 for matched architecture arms.

## Replication scope and risks

F differences (unrelated minus blank, B) are −41.3/−18.1/−44.7 points on paraphrases and −28.6/−17.4/−35.8 on unseen leading entities. The R differences are +28.3/+7.2/+13.6 and +27.3/+15.2/+18.4. Among 68 split–revision evaluations, 53 declined on paraphrases, 50 declined on other initial entities, and none increased in either. Many revise the same entity across splits. These 68 evaluations cover fewer than 68 independent changes and use three trained checkpoints. The aliases leave B F unchanged at displayed precision. The old F unseen-entity deltas are −17.8, −16.0 and +2.2. The effect on new recall alone would hide substantial harm on matched interventions.

Source 2305.14795v3 and 2023.emnlp-main.971, pinned data SHA in 129_world_pre and src/cl_world.py. 45 disjoint final revision groups, 43 relating to head of state or government. 35 groups have 12 examples, others 8–11. 517 probes per split before the five views. Three splits overlap. Limited external scope, test questions may be ambiguous, and multiple phrasings are correlated. The names and questions are benchmark material, the history of evidence exposure is experimentally assigned. Never infer the effect of deployment or a representative population of world changes. An empty bulletin is shorter than an unrelated one. The later history provides largely negative evidence about use of the bulletin. Reliable use is stipulated at test. The arm with unrelated records can thus induce a defensible but undesirable learned prior.

## Artifacts and failures

Source support 7773438. CPU 7773700 split checks, 7773713 scoring checks. GPU 7773731 stopped at startup because make_run was missing from the module imports (saved as src/prior/cl_world_train_129_v1.py). No data or objective change. Sources 7773732, 7773733, 7773816. Exact commands in logs/cl_129{dt,dtr,s23,s47,s11c}_commands.txt. The latter also interleaves teacher queries for study 131. CPU tokenizer precheck 7773818 misclassified a global name shared by a module attribute as unresolved. Corrected the diagnostic (v1 in src/prior), 7773822 confirms round trips and maximum nine output tokens for all canonical names before EOS. CPU aggregate 7773938 with jobs/cpu.sh src/cl_world_report.py. The 132 matching check 7774002 confirms that exact visible-string matches would fully identify all positive slots in these stored training examples. Resolver 7774003 via jobs/cpu.sh src/cl_open_resolve.py. All hashes, outputs and logs retained in runs/world_*, results/cl/world_direct_olmo1, results/cl/resolver_direct_olmo1. Source data remain private local copies with original terms.
