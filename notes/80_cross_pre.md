# Separate order and execution environment in generation

Follow-up to 75–76, retrospective, before acquiring changes D/E. Parent receipts under external/stability-v2. Reject eager stability across changed GPU family plus order. Among 4,857 generations the original and repeated SDPA passes differed on 102 grades. Eager A (H100 natural) and B (H200 permuted) disagreed on 104. Sixty-six 1B grades, 38 7B, zero 13B. Even with similar total counts, membership can vary. E.g., 248 GSM regressions vs 7B on each of two native passes, yet 42 changed membership. Physical audit frozen. The cost study and its follow-ups do not establish a fixed-population guarantee on stochastic or batch-sensitive grading. No new novelty claim about execution environments.

Two additional censuses using the same eager generation worker and weights. D: H100 with order B. E: H200 with order A. All models and tasks. Same templates, hashes, 32-row fixed shape, test-specific width, generation and parser. No changes to framework knobs. Predictions: all eager results will match grade-for-grade when GPU family is held fixed (A vs D, B vs E) but fail for 1B or 7B on each same-order comparison across GPU families (A vs E, B vs D). Report any changes. No causal effect identification from a single machine of a given family. Time, simultaneous workload, physical processor and cached kernel choices may change across jobs. If stability holds on one device family, report evidence for a restricted protocol, with A as the prespecified replay for 76 regardless. No replacement of failed estimates. Compare all results at token, parser, grade and target levels. Suffix replays are retrospective, not new physical tests. Ignore foreground validation labels when generating D and E. No model training or outcome-dependent mask.

As in previous notes, use the ICE allocation within the same 72 GPU-hour ceiling and 01:30 UTC stop. Max 8 GPU jobs simultaneously, 45 min per 13B job, 35 min per 7B or 1B. Preserve outputs before any reprocessing. CPU limit 30 min per job.
2026-12-15T09:24:38+00:00
b2bae7c1f445be9b04e1a84b2a2d34f0be343532fad14f19206eaf384c7e28ff  external/stability-v2/locked.json
5cdf81a31b959abdd6ffe133334474d255254d262ba80d72db87408c1833e653  external/stability-v2/valid.json
5d935ab25fd03b021581ad4451da34c72e356d62231dcae5b0e48626b9925a5f  src/stability.py
0f07b594457f2d24412843efea8dc75091f2cfec16ee500cb5f57f6a617b8252  src/stability_worker.py
56c3d80c4d958d2ca29909e52b805d77475dc3cb5ad8ac246f41355bcafaa41a  src/stability_report.py
afe5613a28086a50ad5818ea7eaec0fec5e139fb61b47b944b560232e3ba59bc  src/migration_worker.py
07cb0787e8a84aacc06c1b2783609321374a52e486570190d2d894112375e318  src/migration_schedule.py
fe751606dda89accf47ca4323ec0016c78c867504882348a7bdb69f885d38c9c  src/migration_repeat.py
