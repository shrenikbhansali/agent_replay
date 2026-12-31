# Testing the reports on two new question sets and a generator change

## Timing and primary units

This is a secondary prospective exercise following the original trial and the four-task transfer. All archives are public. The authors have seen Qwen2.5-1.5B main outcomes, older benchmark splits and the published papers. In this campaign no joined judge outcomes for the three alternate generation settings below have been inspected. Source names, candidate counts, grade margins in earlier inventory and metadata for role assignment were available. The reporting grids were selected without archive scores, by a worst-case search over the binary rank box under rounding.

Use the frozen [overlap screen](../rank2/evidence/generator_screen.json) and [rules](../rank2/generator_screen.md), including the recorded hash of the private correspondence. Use the BF16 score tables from source eaa2378751bd37344cd7119283dbd63a75faa539 only. These are fixed fields, overlapping in one judge. Do not pool as independent replications. No population claim about all model families.

* H7. All 1000 fresh_disjoint MATH questions, same generator but a harder problem distribution. PRM-7B, Sky-8B, SkyLlama-8B, Tulu-8B.
* H6. All 733 fresh_disjoint MATH questions. PRM-7B, Sky-8B. The larger Qwen Math generator, decoding cap and question composition change jointly.
* Llama. All 290 clean_paired IDs and the matching original pools with the same ID, PRM-7B and Sky-4B only. Preserve GSM8K and MATH500 and original pilot, selection and deployment roles. The main paired comparisons are on 74 and 38 deployment IDs respectively. Provide whole-source summaries on all 200 and 90 as descriptive, and by role. Treat as a generation protocol change as prompting also differs. Do not repurpose source results on the paired targets for tuning.

Use 32 response slots, binary source grades and scalar field score, including minimum-step score for PRM, with the same first-exact-text caching in sorted candidate ID order and integrated score ties as earlier. Enforce key, panel, label and score integrity before reading outcomes. Any incomplete, nonfinite, contradictory or otherwise unusable row must be logged and excluded across the field before results are reported. For paired Llama also drop the corresponding row from the other pool. Report all exclusions. Any last-step PRM variant, cached-score sensitivity and other post hoc comparisons are exploratory. A source score can be a model default on truncation. Report scorer truncation by model if available.

## Primary decision problem

A reader must select a judge for a deployment budget unknown at the time of a short release. Use the exact finite-pool accuracy at that budget on that archive. There is no prompt transfer in this report-recovery task. A goal distinct from accurate estimation is an actionable decision with a guarantee. For what fraction of integer budgets K=2,...,32 can the reader guarantee that a named judge loses at most **0.1 percentage point** to the best judge in the field?

Provide the pass fraction for free. Report percentages to two decimal places, rounded to nearest with ties to even, using exact integer subset weights. Five columns in each primary condition.

| Condition | Budgets |
| --- | --- |
| Powers of two | 2,4,8,16,32 |
| Exchanged | 2,5,10,20,30 |
| Consecutive | 2,3,4,5,6 |
| Nearly uniform | 2,10,17,24,32 |

Each analysis may use only this small table and free F1, with the box constraint on mean grade by rank. For each judge and K, bound accuracy by optimizing over all profiles in [0,1]^32 consistent with that table, including both ends of every rounding cell. Fit the tight scalar interval by LP and verify outward dual bounds using fractions. The reader recommends a judge minimizing the largest possible loss, that is, the maximum over other judges of their upper bound minus its lower bound, clipped at zero. Break exact ties by alphabetic judge ID. A certificate is any recommendation with outward bound within tolerance. Include all 31 budgets, even reported ones.

**Primary contrast** is the difference in the number of certified budgets for Exchanged minus Powers of two. Forecast a strict improvement on H7 and H6 separately. The design search targeted worst reconstruction, so this need not hold. Do not switch the success measure to one that favors our implementation. Give all intervals and chosen indices. The denominators are complete sets of deployment budgets. Do not use binomial confidence intervals for these fully determined counts.

**Secondary outcomes.** Report exact winner certification (strict positive separation), guaranteed losses at 0.5 and 1 pp, worst bound, actual maximum and average losses, and maximum and average absolute per-cell reconstruction error using the interval midpoint. Compare actual accuracy losses and errors against linear interpolation in K and log K, constant outside the measured range, always including F1. Compare the ten-report table (2,3,4,6,9,13,18,24,29,32) to the first ten nontrivial budgets and the full table as reference. The ten chosen values guarantee absolute reconstruction error <0.02224 pp by prior rational verification of the centered linear rule and thus model-selection loss <0.04448 pp by a center-maximizing recommendation. Confirm with the conditional intervals and report any weakness of the LP dual check. These comparisons count displayed values. They save no scorer calls if a benchmark owner already has the full rankings.

**Population sensitivity.** For H7 and H6 repeat the two primary designs on the first and second half of the salted order separately to illustrate dependence on the question pool. Hash the UTF-8 JSON serialization of ["rank2-gen-20261231", setting, id] without whitespace using SHA256. Use the first floor(n/2) for the first half. Treat this as descriptive. The test above evaluates reports for finite populations. A result on the observed archive need not transfer to new questions.

## Secondary forecast of actual ranking reversal

Use the Qwen2.5-1.5B original deployment panel for each target domain as source, restricting to common judges. Use MATH extra for both MATH settings and Llama MATH500, GSM8K for Llama GSM. Without target tuning predict the PRM as winner at all K>=2 on all four sets. Give complete source sign and gap baselines before inspecting alternate scores. The PRM source advantage over Sky-8B on MATH is small at F2 and larger at F32. Our specific directional forecast is that the advantage grows from K=2 to K=32 in **both** H7 and H6. Report changes at all K. Test separately whether the target's own F2 winner loses more than one point anywhere, and whether average AUC on mixed questions disagrees. Repeat the MATH stress test on questions with at least seven passes and failures. Its prespecified prediction is that Sky-8B beats the PRM on AUC in that subset while PRM wins the uniform K=8 choice in H7. We regard the older MATH result only as hypothesis generation. H6 on this comparison is secondary to H7.

Use 4096 question bootstraps to give 95% and 98.75% descriptive simultaneous absolute bands on score differences across models and K per panel. On paired deployment IDs bootstrap within source resampling matching prompts together. Report both the changed prompt-paired gap and the separate curves. Use percentile intervals on the PRM vs Sky-8B change of gap and on the fixed composition-subset AUC and F8 contrast. No confirmatory claim across outcomes. Do not use these intervals to declare a report guarantee for a new population. Seed 12600000 plus 10000 by setting in order H7, H6, Llama GSM, Llama MATH500, use named offsets in outputs.

The implementation must publish source forecasts and the plan on the remote branch before the corresponding joins. Preserve all misses. Do not reassign questions.
