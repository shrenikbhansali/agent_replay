# Fixed 50k design on previously unseen panels of a trained continual-learning stream

Parents 55,56 (adapter training), 69 and 82 (prospective audits) and 85–88 (proofs). I have seen all outcomes on the original 55 tests, the 69 and 82 validation, and the two finite certificate calculations (worst D4/W<=1.43 for n=50000,W=2). I have not measured ANY checkpoint responses on the new panels. No backdating or external registration. Preserve the nulls in 79, 82, 84 and 85. Different purpose than 55, which started with one random endpoint per row and only selected additional queries. Here every grade must be bought. I choose this family of trained models because it deliberately generates both mild and very severe shifts. It is not independent replication by other investigators.

## Source and conditions

Use the existing eight matched local training runs in note 55. DBpedia-14 → AG News and AG News → DBpedia-14. OLMo 2 Instruct 1B seeds 11,23,47 and 7B seed 11. Same QKVO rank-8 unmerged adapters. X1 is the original instruct release (its initial LoRA has zero B matrices). X2 is that seed's model after the first task. Y is one of two later updates, sequential on the second task or the 512-example rehearsal variant. This is a three-checkpoint stream plus a fork. Classification prompts are exactly those of 55, with no old-task oracle. Choose among all 18 labels. No model fitting. Benchmarks from the pinned files of fancyzhx/{dbpedia_14,ag_news} with their original train/test splits. New positions are held out from adapter fitting, drawn from the published *training* splits after excluding both test sets, earlier adapter training on either direction or any seed, duplicate normalized text, and identical truncated token sequences across retained inputs. Do not describe as a new official test set. Potential pretraining overlap and topical similarity remain. Consult local READMEs and keep text, weights, adapters, and predictions private.

Two panels of 50,000. For each source in DBpedia followed by News use PCG64([890011,0,task]) permutation of all official training positions. Take the first 55,000 eligible distinct normalized texts for token checking (increase only if fewer than 50k usable after hash exclusions). Text normalization and input IDs as 55. Use first 50,000 observations in permutation order after collisions removed against all 55 token digests and other retained observations. Same tokenizer files and IDs must match across families. Right pad all to exactly 264, 64 rows per call, inert dummy padding in all partial batches. Unmerged LoRA, bf16 transformer, float32 adapter and 18-way projection as in 55. First maximum on ties. Check all hashes, truncation, control order changes and shape. All models receive the same fixed inputs and scoring. Use no class or text information for routing. Outcome counts are computed with the benchmark labels.

## 16 paid runs

Use the one fixed protocol in src/panel_fifty.py with PCG64([890011,1,sid,branch]) using sid in the order defined in src/inc.py, branch=0 sequential, 1 rehearsal. Independent streams, even when using the same cases or checkpoints. At most 50,000 endpoint grades on every execution, unit prices for all three, four or fewer rounds. No switching back to Y after choosing old calls. Acquire all indices for each round before its forward passes. Fitting is long over, so labels are available to the local grading service. The controller has no test identities other than index or input beyond requested errors. All Y masks and the common old mask independent of every X answer. Keep full request logs, responses, real/padded token counts, load, switching and synchronized inference seconds. Budget is queries, not elapsed time. Existing model states are checksummed. Use one device per stream and branch to allow in-memory acquisition, no prior evaluation log, no external services. Rerun both old requests when two branches ask for the same row, at full cost. Charge consistency controls separately. Require zero changes in repeated grades for a fixed-response interpretation. If this fails, preserve all records and downgrade the affected conclusions.

Before any validation calls, independently reconstruct every request and estimate, verify per-arm budgets and disjointness, freeze the estimates for all 16 in one file plus intervals from only paid responses (83, grouped as Y-prefix and remaining). Store hashes of receipts and issue validation requests for every unobserved unique grade. Old checkpoints shared only *during post-commitment validation* across the two branches of one training realization. Hold on to both copies at overlapping paid positions and check that they match. Validation may split by model group. Check cross-family, altered order and cross-phase outcome identity on common controls. Agreement cannot prove deterministic response on every possible input. Do not disclose withheld outcomes to still-running acquisitions. Log all discrepancies and stalls. Compare to verified census. All four trajectories per direction paired by training seed if applicable. Generalization sampling units are two domains, three 1B training seeds and one 7B training seed, with shared positions. Do not present 800k run-positions as independent cases.

## Predictions and analyses

Primary: for normalized loss n E[(count error)^2]/(2 max(m,1)^2), worst over the 16 fixed tables and both predecessors, predict the ratio of *square roots* below .35 relative to the same-budget uniform complete triples. This uses the stronger normalization by m=#Y errors alone. Also check conventional R and raw, unnormalized maximum marginal pooled RMSE in pp, for all tables equally and split by branch. Predictions: rehearsal falls in H<=250 in at least three DBpedia runs, never in AG News, and sequential never does on either. Expect lower raw pooled RMSE from quota than the certified policy by >=3%. The latter is the cost of limiting rounds on these real tables. Also predict that the release estimated against the first-task model will have *more* directional regressions than its increase in total errors for all rehearsal runs; count recovered cases explicitly and report actual new vs recovered mistakes for each arm. This identity is descriptive. New-task performance is not evaluated on new positions here. Compare to task scores already in 55, paying attention to any confounds from replay increasing the total training examples.

Marginal, pairwise and study-wide 95% design intervals as in 83. Record each of the 32 estimates regardless of coverage and actual cost by wave. Include the full control suite including masks, oracle fixed screen and heuristic schedules as in 82. Use at least 65,536 random draws including conditional moments, or numerical summation for fixed designs. Independently compare repeated full callback estimates across at least 1024 permutations against the reported risks. Include numbers of waves, occupancies, cost utilization, overlaps and same-population counterexamples. The 50k theorem concerns worst-case MSE, not an outperformance promise against a sequential baseline or fixed task oracle. Check the large-domain proof with the normalized observed data, independently verify the tiny guards. For timing, additional on-device calibration in a separate note only after all estimates are signed.

## Limits

As of 10:22 UTC 37.9081 GPU hours used, including failures and setup, no current model jobs. Same authorized allocation and 72-hour aggregate ceiling, no work past Dec 16 01:30 UTC. ICE Slurm, at most eight concurrent GPUs, individual 55 minutes for 7B and 35 minutes for 1B, preserve stopped jobs. 16 acquisitions then up to 16 validation, alternating H100/H200. ≤30 minutes/CPU job and ≤8 CPU jobs at a time in this study. No new external uploads or publication.
2026-12-15T10:23:21Z
08c7abe60f97dcbb9e89fd193ea42627d3f9181dfe5be4d23a8cb336cd4c1661  notes/55_impossible.md
db7d6539068642315fb966aa3b5cf177063d6febf45f2fbcf74df3dabc6fe133  notes/56_fixed_shapes.md
3ff78d7973d0208d8e6a4f221d13cf95871f28a2860c2ab7400d8623a4f8500c  notes/88_certificate_pre.md
ce27002cab46d4b8325c21658c8db55dc1b7f339c84de75c2ee534c7fe3408bd  src/panel_fifty.py
5863c3e42629f902e0a88d0326b96ffbfc28a71279c5536a3704bff06a9e67a9  src/inc.py
d1ae08d56b8cdfbe9120a1734fafdd3493da4acdcb9ec228a4204673e14f94ee  src/inc_prep.py
00b8b6fb43d8e1f9305eca5f99da45a48a2832781b5478f68fe09ce800cb8d98  src/inc_tokens.py
ab5f03d3925cd79b4e1b9a813b00c2668a5dca4adce87dd54b8b12405390436c  src/lmcore.py
2132f8a6da03e9f5bdd50bae7f8d4fa5e8f9329006354e6792b18a0408ebca3f  src/reload.py
0910649acf232145c21e9685d30e1fbaca48769ede6b5d4d3a18075a01beb0c7  src/audit_ci.py
3a047908434a8966712cd85a7a8741c11a4cadc7133bfeae022538ad66c9e278  src/quota.py
927a4285efe625722cfe8dcda42b22de88d1819a0a7a77e2e714e83f06395263  env/qa_dbpedia.json
76f5a79f4c791ac4326bc4a9c1da63c3dc9a7463f8137dc69e9b11dfff01acfd  env/qa_news.json
49eb4b6f1eff311a88238d185c58266ecdb4ba451650f014005b3119182da875  env/olmo1.json
c346a4ec517d670608b591abe706cac6354c1a407b76e87a0947d75967b70d81  env/olmo7.json
cb0fd3040f869697f28fda7069f557ff5d3da2f14ff68c3aa4117884b198f397  external/increment-v1/extraction.json
30f6f80744449354ae494938d3572e364365d8f603fdbc98d071b0539963de05  external/increment-v1/encoding_olmo1.json
0af1e899ea113d5b8de7557b71653c0dc52559fe498afa212114635cd5e8fa0d  external/increment-v1/encoding_olmo7.json
94b09a22748fe8f6314b467641444c8ffe2eb2a162a5965b60a426c477e0435e  runs/inc2_first_dbpedia_olmo1_11_7761607/complete.json
15f0b6be3c428483446acd906538ded2b512f4d84da7c3db602ef819fc99c528  runs/inc2_first_dbpedia_olmo1_23_7761608/complete.json
c68f560a62d8d1321d970937d42afe028427acd0653bc3cc37e51a794fbd3fe7  runs/inc2_first_dbpedia_olmo1_47_7761609/complete.json
4971aef56c64e01f5fbed1f7db80a4c4a22d5ed0ba2979bd002ed542e6e4211f  runs/inc2_first_dbpedia_olmo7_11_7761614/complete.json
a8d1321ff80106998d9607eb2c7fd2ede7d4fdfe9ef8e75634c15f4d312ed91b  runs/inc2_first_news_olmo1_11_7761610/complete.json
12c42b24b41e96a22071b20ea004dfcd0702c88155b0dd59e42457c372b66738  runs/inc2_first_news_olmo1_23_7761611/complete.json
b92cfebc9d6afb95a5750dabd7e3f2325f0b072a484e3680a06c1523368d0af4  runs/inc2_first_news_olmo1_47_7761612/complete.json
68f49a06c4baddff627b3575f4fbd07761f9cefb54f747daa3b4c07bf10cb040  runs/inc2_first_news_olmo7_11_7761615/complete.json
