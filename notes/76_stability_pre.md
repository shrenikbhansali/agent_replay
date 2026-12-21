# Do finite audits survive the generation protocol?

Checkpoint after 75, before completing 74. Original 74 calls and parser unchanged. Receipt in external/migration-v1/commit.json signed by job 7763813, after the original consistency assertion failed in 7763725 on a repeated 7B numeric prediction. The alternative verifier src/migration_stage_observed.py records the deviations and marks generated rows as descriptive. Validation in progress, no full tables accessed. The corresponding numbers are strings (e.g. 1 and 1.0 differ), the primary grade is tolerance against the reference number. A discrepancy in text need not affect the grade. Continue to distinguish those.

Jobs 7763735–37 repeated a fixed set of 96 previously purchased Y positions on each of GSM8K and SVAMP. On original SDPA, comparing identical order within job, 34 and 21 completions respectively changed tokens, 10 and 2 changed their extracted string. No changes in either of the two other configurations (PyTorch math attention or Transformers eager attention), even under reassignment to other batches. This is a second analysis of the same models and tasks, selected after inspecting the 96-position consistency test. Choose eager for the census because it completed that test faster and matched across orders. This does not establish the cause of the discrepancies.

## Follow-up before dispatch

Same pinned tasks, models, chat formatting, bf16, fixed task padding width and 32-case batch size, greedy 384 tokens, markers and parsers as 74. No new learning, no API calls. Independently acquire 3 full tables of the numeric tasks conditional on the same templates. The first is an eager full pass on H100 (A, consecutive rows), the second eager pass H200 (B, permutation PCG64([760154,t,side])), and a new native SDPA pass H100 (C, consecutive rows). Compare C to the original physical plus validation census, A to B, A to C. Compute the fraction of different token streams, last-number strings, marker flags, numeric binary grades, strict grades and regression indicators, and the difference in resulting estimands. Keep A as the primary *retrospective* sensitivity table, irrespective of the result. Reapply the single 74 randomization and use exact terminal enumeration for design risks on these fixed records, reporting all groups and failures. They are replays. These use all answers offline and meet no new prospective criterion. Retain the empirical crossover defined in 74, including its pooled metric. No substitution for observations on any failed physical audit.

Predict at least one changed binary grade in the new native census versus the old on each task, yet zero changed binary grades across all 4,857 eager responses after changing order and device. Reject either part if false. If zero is rejected, report effect sizes and avoid claiming deterministic generation. Even if zero holds it is a finite check. Separately measure the error of using the old survey estimate for these alternative censuses. This is a sensitivity calculation, not independent statistical inference or an attempt to identify a hardware effect. No attribution of altered results to software, scheduling or hardware without intervention. Also compare repeats where the exact order is held fixed in the original 75 runs. Note that a changed answer string is not necessarily a changed numeric value.

No more than 8 simultaneous GPUs, H100 and H200, jobs <=55 min, CPU <=30 min and same 72 cumulative GPU-hour incl failures and 2026-12-16 01:30 UTC model stop. Log control requests outside the physical 74 budget. Keep all project materials on the authorized storage.
2026-12-15T09:00:58+00:00
45d724c614fbf75fdd8ef963fe3a794f70821020d223b9ddd7f6f37a9bda5023  external/migration-v1/commit.json
3fd62025e472faf3de0c9fd28c4235b9fd1c4e9fedcef6e633f860fe82a547d0  external/migration-v1/launch.json
922ba162f3dbe4c3c495d2551719ddbfa28eca07a419e2451fe679bd0ca4f994  external/migration-v1/estimates.csv
cb4b3e72022378c6313c2418a4407688913de44a47c17bbe342ce717a4d614ac  notes/75_ordercheck.md
fe751606dda89accf47ca4323ec0016c78c867504882348a7bdb69f885d38c9c  src/migration_repeat.py
afe5613a28086a50ad5818ea7eaec0fec5e139fb61b47b944b560232e3ba59bc  src/migration_worker.py
6f5c0a67fc3a8f1d99f4f9b7dbfcad2be904a717cdac8710f615097c67390051  src/migration.py
580d2d189887e3a31b63c44d2a6df47b7fc9f14ec6a8b4ea501d87fd5b3c7d6e  src/migration_stage_observed.py
07cb0787e8a84aacc06c1b2783609321374a52e486570190d2d894112375e318  src/migration_schedule.py
