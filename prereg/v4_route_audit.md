# Check agreement with the word problem separately from the numerical grade

**28 December 2026, 21:05 UTC.** The matched calculation study has a complete first fit and more fits in progress. This is an exploratory diagnostic of proposal quality prompted by the reviews. Existing numerical grades, enrollment and planned comparisons remain unchanged. No expression in this sample has been inspected for this analysis. Only unadapted proposals enter selection. No case can be chosen by the size or direction of its downstream effect.

## Sample and rubric

Sample 48 active treatment examples from GSM8K train and 24 hidden-answer conflicts per original test cohort (GSM8K, SVAMP, TabMWP development). In each stratum take the lowest SHA-256 values for `audit-v1/select/<split>/<ID>`. Independently use the low bit of `audit-v1/flip/<split>/<ID>` to reverse expression order and sort by the digest under `mix` across all strata. Do not expose source model, split, key answer, evaluator verdict, tie status, reader output or fit identity. Question type and whether the calculations agree can be inferred. Only the same assistant helping develop the study will judge the sample, without independent human adjudication. Treat this as a spot check with a stated criterion, never as gold annotations. Retain any ambiguous wording or data problem.

Classify **each** expression by inspection of the full word problem, table where present and expression. Before joining the labels to the exact rational grades, save a digest of the complete judgment file and brief reasons for exceptions.

* `Y` if it implements the requested computation under a natural reading, including legitimate alternative work, equivalent units, reassociation, canceled terms and clearly identifiable mental simplification of intermediate constants.
* `N` if the expression omits or introduces a consequential quantity, uses the wrong relationship or unit, or would require an unsupported factual assumption. An accidental match between an answer and a faulty derivation is a failure. An error on another expression gives no evidence here.
* `U` if wording, units, rounding, missing information or insufficient interpretable intermediate work precludes a decision with confidence. Do not infer meaning just from an answer match.

Give separate expression and pair rates by stratum, with uncertainty explicitly about limited sample size. Compute the proportions of treated ties with two clear solutions and hidden conflicts with exactly one clearly valid proposal in the expected direction. Mark both ambiguous and contradicted cases. Also report full-cohort counts of target literals, intermediate re-use, multiple operations, exact strings, ordered split overlap and correct and incorrect grade cells. No answer key or semantic judgment will be supplied to the writers. Do not distribute the benchmark text.

## Same-example checks of the interpretation

For each writer, test cohort and fit, intersect multi-operation expressions on both sides, no reuse of either final number in any intermediate, and no printed substring of either canonical final in the input. Retain exact answer, exact whole-path, aligned and mirror rates and the intersection with all four execution probes and both unaided probes. Also count complete reversals of both exact traces plus all probes. Report numerator counts over all original hidden conflicts, over the eligible subset, and over independent questions (union across fits). Do not use post-treatment competence to select a causal comparison.

Show the performance of an explicit positional selector followed by an exact calculator. Give the accounting for the response distribution of the actual writer between valid-path, invalid-path, other or failed. If a true independent verifier or perfect calculation is supplied, distinguish these from the model's own generations.
