# A protected decision about reading an override

2026-12-15 18:25 UTC. 127 (pre-implementation forecast in 127_bind_pre.md). Six completed source models and 36 forks, paired within each seed. Development data. OLMo 2 1B Instruct. The model sees a list of rule names and the request, emits position logits or defer, then scores the default at a later position in the same causal pass. Values are hidden from its hidden states and resolved algebraically from the two reads. Only the logged action is given as target. During stage two, barring the new low-rank factors from the prefix is the sole difference between suffix and full positional adaptation.

| Arm | Old ordinary | Old F | Old all five | New ordinary | New F | New R | New all five |
|---|---|---|---|---|---|---|---|
| Pointer before learning | 92.8 / 94.5 | 81.8 / 86.0 | 68.1 / 73.6 | 35.5 / 34.0 | 72.8 / 78.4 | 27.4 / 25.8 | 17.4 / 19.6 |
| Same factors, no replay | 61.6 / 46.5 | 0.0 / 0.1 | 0.0 / 0.0 | 97.4 / 97.2 | 0.0 / 0.0 | 97.0 / 96.5 | 0.0 / 0.0 |
| All positions, no replay | 49.5 / 43.8 | 0.0 / 0.0 | 0.0 / 0.0 | 97.2 / 97.0 | 0.0 / 0.0 | 97.0 / 96.5 | 0.0 / 0.0 |
| Suffix, no replay | 46.6 / 40.6 | 82.1 / 85.6 | 31.1 / 28.7 | 96.7 / 96.6 | 70.7 / 77.9 | 84.4 / 80.6 | 59.6 / 65.7 |
| Same factors, 1:8 | 88.4 / 89.8 | 74.8 / 65.4 | 61.9 / 56.7 | 96.8 / 96.5 | 26.1 / 35.3 | 96.1 / 95.0 | 25.1 / 34.0 |
| All positions, 1:8 | 86.1 / 86.0 | 67.8 / 62.1 | 53.1 / 52.8 | 97.0 / 95.6 | 23.2 / 30.3 | 95.9 / 94.5 | 22.4 / 28.7 |
| Suffix, 1:8 | 88.2 / 88.9 | 81.9 / 86.2 | 64.2 / 67.8 | 96.6 / 96.3 | 70.8 / 78.0 | 84.0 / 79.7 | 59.5 / 64.7 |
| Plain unrelated, 1:8 | 87.4 / 88.7 | 79.3 / 73.2 | 56.1 / 55.3 | 97.0 / 96.1 | 37.1 / 28.2 | 92.3 / 94.1 | 32.3 / 26.4 |
| Plain blank, 1:8 | 86.5 / 87.3 | 87.9 / 84.4 | 60.5 / 59.6 | 96.3 / 96.1 | 77.7 / 75.3 | 78.8 / 78.9 | 60.5 / 59.6 |

Numbers are CLINC / BANKING percentages. F and R defined in 123_124_results. The full prediction fails on new R in both corpora. CLINC misses the initial target F floor of 75. The matched ablation prediction passes. Excluding updates on the prefix raises target F by 47.6 and 47.7 points over using the adapter everywhere with 1:8. These large differences do not dominate the simple blank control, the three rotations or the privileged mixed target of 81.5 / 81.4 all-five. Suffix also fails to protect the earlier defaults without rehearsal. One cannot infer that a protected read fixes every kind of forgetting. Keep the mechanism as an intervention and look for a stronger cost-effective algorithm.

The prefix logits in every saved suffix endpoint are exactly identical to their corresponding parent. There were 12 forks, each with 2,048 requests × 5 prompts. With 1:8 replay, suffix reads the right changed position on 69.9 / 77.6%, defers on 25.6 / 14.5%, and spuriously chooses a position in 17.7 / 24.2% of unrelated trials. The full-position counterpart defers on 76.8 / 70.1% of live changes and spuriously reads in 0.5 / 0.2%. This is consistent with learning broad irrelevance in the new cohort. At the same nominal batch size the two parallel ablations both train on 1.315M tokens at the second stage, versus plain 1.044M. Mean training times were 64.4s for suffix, 62.1s for full, and 47.1s for the ordinary reader, with different accelerators pooled. No latency advantage is inferred.

CPU checks 7773359 and paired evaluator 7773675, jobs/cpu.sh src/cl_retain_report.py bind, all paired differences and secondary hard and protected-review results in results/cl/bind_olmo1. GPU commands and logs in logs/cl_127{warm,fix1,fix2,trial,rest,end,retry}_*.txt, runs/bind_*. Four failures and the held successor are detailed in 127_bind_check. Subsequent audit recorded separately.

## Numerical audit

7773988 completed 18:40 UTC with src/cl_bind_audit.py. On CLINC seed 11 the entire recorded 384-step mean loss and gradient norm trajectory was reproduced exactly. Batching 64 rows put 16 of the identical-key list pairs across a batch boundary in each group. Five old and seven new pairs had different logits at both 384 and 768. All discrepancies occurred at those boundaries. With groups of 65 there were zero, and the saved step-768 evaluation reproduced with zero logit difference. Changing shapes changed 1/3 old/new actions at 384 and 2/6 at 768, out of 5120 per cohort. F changed by at most 2/1024. Prefer the grouped evaluation even for deterministic models. These comparisons identify an effect of numerical evaluation shape, with no isolation of the specific kernel.
