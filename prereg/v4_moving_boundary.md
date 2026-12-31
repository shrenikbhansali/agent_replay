# Can the same tag–program association give opposite program errors?

31 December 2026 UTC · prospective intervention on previously studied development questions. No new test set. We have seen the original five-point, first-seed sweep and the three-seed endpoints. The remaining cells of the original grid are being completed. These predictions are for new assignments and use no newly trained scores.

## A change of axis

In the [two-decision design](v4_prefix_link.md), favor slot s (First or Last) with probability 3/4 at the tag. At the first difference between correct program bodies, give body s a fraction q of total credit. Give each body a fraction ρ of its own credit after its corresponding tag and the rest after the other tag. For a learner fitting each conditional independently on training ties, the odds for s after the preferred tag equal qρ/((1−q)(1−ρ)). Thus the conditional preference changes at ρ = 1−q. After the other tag the odds are q(1−ρ)/((1−q)ρ). These are predictions about the training objective. Greedy test accuracy is an independent behavioral question.

Hold ρ = 3/4 fixed throughout the new experiment. Vary q while keeping the favored tag, both marginal directions, training examples, answer tokens, initialization within seed, and compute fixed. The *amount* of marginal program credit changes. Do not describe this comparison as matching token marginals across q.

| New q | Favored-tag odds | Other-tag odds | Original design with identical favored-tag odds | Predicted direction of program C |
|---|---|---|---|---|
| 5/32 | 5/9 | 5/81 | q=1/4, ρ=5/8 | Negative |
| 14/32 | 7/3 | 7/27 | q=1/4, ρ=7/8 | Positive |

Neither the marginal program winner nor a fixed threshold on ρ predicts the two opposing signs. A more quantitative conjecture asks if the two pairs with matched odds are also close in effect size. That is stronger than the tabular result. The pairs differ in prefix exposure and in supervision after the other tag.

## Data and manipulation

Use the original tag experiment’s unmodified questions, both presentations, evaluator, rank-16 adapters and greedy decoding. BIRD training (520) transfers to BIRD (460) and Spider (305) conflicts, LiveCodeBench training (216) transfers to APPS (192). Qwen3-8B and OLMo 3 7B. Five paired seeds 153301 through 153305. The first three reuse the original training schedules for matched comparisons. Twenty new fits per task and family, 80 total. No augmented transfers or reserve access. At the first program difference a row receives weight 3q or q for body s, according as the tag matches or does not. Replace q by 1−q for the other body. Check weights in units of 1/32, support for all four prefix–body pairs, per-display mass, two-display balance, exact initialization, prompt and step hashes. All other token weights remain as in the original study. All eight rows at a single-winner step have unit weights.

## Predictions and decision

For a grade, G is its mean with the passing proposal displayed first minus its mean with the passing proposal last. C is 100 times (G_First−G_Last)/2 in points. The primary outcome uses free generation. For each panel test C_low < 0, C_high > 0 and C_high−C_low > 0 jointly. Keep every conflict, unparseable output and failed answer in its original denominator. Require all five paired signs and a two-sided adjusted interval excluding zero in the predicted direction for each component. Adjust at .05/6 over six panels for each conjunction using 10,000 paired resamples of training seeds and question clusters (SQL databases or APPS groups). Report all seeds, nominal intervals, adjusted intervals and number of clusters. A cross-domain statement requires APPS and at least one SQL panel per family. Do not imply independent fits for BIRD and Spider.

As discriminating secondary checks, require positive tag C under both assignments. With the favored tag forced in both histories, expect the same signs as free generation. With the other tag forced, expect negative C at both q values. Report heading coverage, exact copies, caps and absolute accuracy. If the reversal appears only with forced tags, the free-generation test has failed.

Compare the first three paired fits to the original conditions in the table on the same questions. Give paired differences in free C and favored-forced C using the identical resampling scheme. Assess a descriptive ±5 point equivalence target on free C with two-sided 90% intervals. Require both intervals strictly inside that range in every panel for a global match. A magnitude miss cannot be relabeled a success because a sign was right. The direct comparison does not identify an internal circuit or rule out a smooth response to the data.
