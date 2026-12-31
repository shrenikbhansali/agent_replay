# Which context changes the trained writer?

31 December 2026 UTC · [Design and decision rules](../../../prereg/v4_split_complement.md) · [Independent reviews](../../../reviews/v4/branches/README.md) · [Job receipts](jobs.json)

**The [three-seed pilot](result-joint.json) passed the registered development criterion on both readers.** The 139 previously examined multiway questions were selected because longer lists showed a large effect. Independent validation remains necessary.

| Reader | Logged gap | Split gap | Rest gap | Full gap | Rest minus split, 95% interval |
|---|---:|---:|---:|---:|---:|
| [Qwen3-8B](result-qwen3.json) | 47.96 | 20.38 | 44.60 | 9.83 | +24.22 [14.87, 33.33] |
| [OLMo 3 7B](result-o37.json) | 47.48 | 14.87 | 35.97 | 9.35 | +21.10 [10.55, 32.85] |

Changing which presentation supplied the loss at 1,068 decisions reduced the first-minus-last accuracy gap more than changing it everywhere else. Both interventions used identical target answers. The comparison is about sensitivity. Average accuracy went from 39.09% logged to 37.77% split for Qwen and from 34.77% to 32.85% for OLMo. The pilot does not isolate later decisions or establish that the intervention improves accuracy.

## What a fit changes

Every writer sees the same 2,048 training lists and is supervised on exactly the same teacher answers. In the alternative display only the successful proposals exchange positions among themselves. All position-by-position grades stay fixed. At each target token we control which presentation supplies the cross-entropy. For a given recorded prefix, a split token rules out at least one remaining successful candidate.

| Arm | 1,068 split positions | All other positions |
|---|---|---|
| logged | Original display | Original display |
| split | Reversed passing proposals | Original display |
| rest | Original display | Reversed passing proposals |
| full | Reversed passing proposals | Reversed passing proposals |

The original and reversed contexts coincide for 1,295 sole successes. The remaining 753 lists supply 585,842 target tokens for OLMo and 611,822 for Qwen. Of the 1,068 decisions where the two policies can differ, 753 are first decisions and 315 are later ones. The experiment tests **all** decisions together. It does not isolate the later tokens.

We train the original Qwen3-8B and OLMo 3 7B adapters using three paired seeds, 512 updates each. We evaluate free generation on the same 139 previously examined multiway questions, placing the sole passing solution first and last. Missing or capped answers stay in the denominator. Define G as the first-minus-last accuracy gap in percentage points. A positive G(rest) − G(split) means changing only the decision contexts reduced the gap more than changing every other context. Also require that G(logged) − G(full) reproduces the direction under study. Report accuracies as well as order gaps. A smaller gap can accompany lower accuracy.

## Can the pilot detect the effect?

The [simulation](power.json) uses the archived three-seed, 139-question paired variation as a planning proxy for the new contrast. It simulates the chance that a bootstrap lower bound clears zero. Only a large effect can be resolved with this design. With 1.5× the historical variability, the estimated probability of detecting half the previous shift falls to 39.8% for OLMo and 61.0% for Qwen.

| Family | Historical full shift | Estimated effect for 80% detection | Detect 3 pp | Detect half | Detect full |
|---|---:|---:|---:|---:|---:|
| OLMo | 40.05 pp | 22.30 pp | 8.0% | 71.4% | 99.97% |
| Qwen | 35.25 pp | 14.87 pp | 8.3% | 91.6% | 100% |

These are conditional scenarios. The new comparison may have different variability. With only three seeds, the null simulations clear the lower bound 4.2% and 3.0% of the time respectively. Intervals are descriptive. Do not use a null finding to rule out small effects or treat a positive finding as an accuracy gain on ordinary incoming requests.

## Receipts and follow-through

- CPU 8138266 ran the planning calculation. Jobs 8138285 and 8138286 reconstructed the [Qwen](inputs-qwen3.json) and [OLMo](inputs-o37.json) enrollment contracts, intervention masks, original target counts and all three schedules. Each split set was checked against pairwise first differences. The 509 single-split lists have no later marks.
- CPU 8138313 passed the [five synthetic tests](../../../tests/smoke_v4_splits.py). These include comparing routed loss and gradients to direct selection of the appropriate token logits. H200 jobs 8138296 and 8138297 verified [Qwen](smoke-qwen3.json) and [OLMo](smoke-o37.json) initialization and computed all four losses and gradients on fixed real examples. The absolute discrepancies in the sum of the two mixed objectives versus the sum of the two endpoints were below 3 × 10⁻⁸. This is a **fixed-weight** identity. It does not constrain the independently optimized models to add up.
- The [job ledger](jobs.json) records 24 H200 jobs and three downstream CPU analyses. It records submission, not completion. Filter `squeue` or `sacct` by those job IDs before submitting anything else. Each family requires all 12 receipts, identical initialization by seed, consistent prompt and code hashes, distinct final weights and successful raw file checks. Job 8138353 writes `result-qwen3.json`, 8138354 writes `result-o37.json`, and 8138355 checks both to write `result-joint.json` in this directory on ICE. Reports are not automatically pushed. Check missing/capped answers, absolute accuracy, signs in every seed, and both controls before making a claim.
- If a job fails, check `logs/v4` and its private directory in `runs/v4/split-credit` before retrying. An unsuccessful dependency can cancel the downstream report. Only reissue the missing jobs and their dependent reports, preserving the locked sources. Never mix versions of a training module in one analysis.

[Simulation](../../../src/v4/split_power.py) · [Compilation](../../../src/v4/split_data.py) · [Checked training](../../../src/v4/split_fit.py) · [Analysis](../../../src/v4/split_report.py). The job ledger specifies each command. Private archive, original enrollment artifacts, earlier outputs and the ICE runtime are required. No raw model replies or training data are committed.
