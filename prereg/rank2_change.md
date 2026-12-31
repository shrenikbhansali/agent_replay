# How much control does changing the opponents buy?

31 December 2026, UTC. Development analysis on the fully exposed PPE archive. This protocol records definitions before running the controls. Existing extrema for pair matching are known. Earlier work does not serve as confirmation data here.

## Selection and support

The original and extended 13 and 16 model panels of [the replication](../rank2/ppe_dev.py). Use all five tasks, one released pair-accuracy file per task, each correct–incorrect pair contributes one decision with the original side rule for ties. Preserve the five original comparisons per question–generator row for reweighting controls. Count one changed row for altering any number of its pairings. Only within-side reassignments preserving the pair repetition profile are allowed. Every judge sees one common evaluation. Records with a tied baseline are not strict comparisons.

## What is the smallest change that reverses a comparison?

For every strictly ordered pair of models, an evaluator knows both score tables and wants the lower one to lead strictly. Compute the fewest modifications required separately for

1. changing the matchings on up to b rows,
2. omitting up to b rows while keeping at least one,
3. replacing up to b rows by second copies of distinct retained rows, with weight in {0,1,2} and total mass fixed,
4. changing the matchings on any rows in up to b prompts.

Also report the first nonloss and an exact tie when attainable. The fourth count is in prompts. For a controlled prompt comparison include dropping entire prompts and replacing prompt groups by others with the **same number of rows**, subject to at most one additional copy of each donor. Report both prompt and row effects. A replacement changes two weights but only one of the original evaluation's row records. Include a sensitivity charging both weight changes. Neither drops nor replacements preserve the original exposure constraints. They calibrate how large the evaluator's freedom is under different instruments with the same score knowledge. Do not interpret equal costs as equal realism.

## Outputs

Show all pairs and separately any strict defeat of the released leader by one rival. Do not claim to install that rival as the new winner. Count reversals up to five, ten and 25 percent of available rows or prompts, and everywhere. Report the released runner-up separately. Include numerical verification of the strict and weak costs with a separate implementation. Check against [the existing GPQA calculation](../rank2/evidence/gpqa_replay.json). No model calls or assumption of actual manipulation. Only aggregates, including differences in model totals and threshold costs, may leave private storage.
