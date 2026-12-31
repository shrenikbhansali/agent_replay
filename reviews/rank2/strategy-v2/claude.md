# Strategy consultation: choosing one eight-page ACL paper

## Bottom line

You have one paper with a real chance. It is an identification paper about what pairwise and sparse evaluation reports can tell you about best-of-k deployment. Its centerpiece is the result in B: pooled pairwise reports identify exactly the span of F1 and F2, and nothing else. Add the two-sided factor-of-two theorem, a certificate-or-abstain audit, and a demonstration on real judges.

Do not lead with decision regret or transfer. Your own evidence already falsifies that story:

- In E, 154 of 157 judge pairs are stable and no leader changes.
- In F, your method loses to Pair Successive Halving, and the gains are null.
- Neither reversal survives prompt uncertainty.

A regret-led paper would be refuted by its own appendix.

The "just publish the full curve" objection is correct, so concede it on page one. The paper is not about people who hold the archive. It is about the dominant evaluation formats that do not contain the archive: pairwise reward-model accuracy, pairwise summaries, and sparse power-of-two tables in papers. The scientific question is what exactly those formats identify. The answer, "F2 and nothing else," is crisp, general and mildly surprising. The rest of the paper is the consequence and the fix.

## Does the mathematics solve the wrong problem?

Partly, yes, in its current parameterization. This is your biggest vulnerability.

**Rounding is the wrong noise model.** Rounding to 0.01 pp means ε = 1/20000. Prompt-level sampling noise on 1,000 prompts is about 1 pp, two orders of magnitude larger. Every real-data separation you report sits far below plausible noise:

- 0.295 pp and 1.90 pp on College Math
- 0.0546 pp on GSM8K
- 0.032 pp recovery accuracy in D

A reviewer will say you have characterized display precision, a non-problem. They will be right.

**The fix is already in your machinery.** B_k(S) accepts arbitrary tolerances ε_s. Re-run everything with ε_s set to simultaneous prompt-bootstrap half-widths, not rounding error.

The interesting regime then becomes e/d → 1, where your rate n·log(1+T/n), with n = log(1/d)/√(1−e/d), blows up. This could be a genuinely useful statement: at realistic noise, a sparse table cannot pin down F_K at large K no matter how cleverly the budgets are placed. Or it may turn out that it can. Either answer is reportable, but only this version addresses the problem practitioners have.

**Keep the error sources separate, and say so explicitly.** There are three:

1. Reporting loss: an identification set.
2. Estimation of exact means from a fixed archive: Monte Carlo replay.
3. Future-prompt uncertainty.

The paper should combine (1) and (3) into one honest interval, not optimize (1) to 0.03 pp while (3) is 1 pp.

**Adversarial worst case versus realistic profiles.** The A and C constructions use non-monotone, zig-zag rank profiles. Real judges have rank profiles x_i that are roughly nonincreasing. Whether non-identification survives under a shape constraint is the question your theory has not asked.

It plausibly does survive at K = T, because w_{2,1} = 2/T is small, so x_1 is weakly pinned by F2. But you must show it. Without this, every reviewer's first sentence is "adversarial constructions are irrelevant."

## The one story

**Working title:** "What Pairwise Reward-Model Evaluation Identifies About Best-of-k: Exactly F2, and How to Certify the Rest."

1. **Setup (half a page).** F_k = w_k·x is known (V-STaR, Gui et al., Wang et al.); claim no novelty there. Define report formats precisely, and map at least one real benchmark format onto your "indexed equal-exposure files" assumption. If no real benchmark satisfies the exposure and pooling conditions of B, the headline theorem is about a hypothetical format. Then you must either find the mapping or weaken the claim to "even under the most generous pairwise reporting."
2. **Identification theorem (B).** Pooled pairwise reports determine rows only up to independent circular rotations. Identified linear rank statistics are exactly span{F1, F2}.
3. **Sharpness.** The two-world construction from A (identical every pairwise report and F1..F16, best-of-64 at 100% vs 0%) plus the two-sided comparison ½B_k ≤ B_k^files ≤ B_k. The message: all pairwise information is worth at most a factor of two in worst-case reconstruction beyond F1 and F2.
4. **Repair at realistic noise (D, re-parameterized).** Give the minimax-optimal linear estimator and the certified sign decision for any given table, with abstention. Include the number-of-reports rate as a function of e/d. Mention the 11-number design for rounding only as a corollary.
5. **Reality.**
   - The shape-constrained, noise-aware identified intervals on real judges (the new experiment below).
   - The twice-cumulative certificate's coverage rate (E).
   - The PickGap Table 7 case study as a worked audit.
6. **Recommendation.** Release score files. If you cannot, report these k values with these tolerances, or report the certificate.

## What to abandon

- **The decision-regret and transfer lead.** Move E's prospective forecast to a short validation subsection. The GaoKao 7→8 reversal and the pilot-cost numbers belong in the appendix.
- **All of F.** Judge-selection strategy comparisons, Pair SH, the graded-slate intervention and rematching are a different paper with null results. Drop them entirely, not even in the appendix. They signal lack of focus.
- **The 13! score-aware opponent reassignment on PPE GPQA.** It is a manipulation result about changing files, as you note yourself. It is distinct and it dilutes the paper.
- **The "17 disclosures with 512 prompts / 18 impossible / 93.391 pp" fine structure, and the rotation-of-four-slots single word with F1..F9.** One adversarial figure is enough. Puzzle-like extremal facts read as cleverness, not relevance.
- **The asymptotic geometric-design optimality**, unless it is fully proved. "Provisional" rates do not belong in an eight-page ACL paper. A rigorous but narrower theorem is better than a sweeping provisional one.
- **The C edit constructions as a headline.** "All 720 orderings survive at ≥0.0546 pp separation" invites the noise objection. Keep one sentence and one appendix table, reframed as "rounded tables cannot even fix the order of near-ties."

## The single highest-value additional result

Run a noise-aware, shape-constrained identification census on many real judges. Most of what follows is reportable on your existing archives at zero scoring cost; that is the point. Only extending to further public best-of-N archives with many reward models requires new data.

**Data.** Your own fields plus public best-of-N archives with many reward models (for example PPE correctness sets or RewardBench 2's best-of-4 data), aiming for 20 or more judges across 4–6 tasks.

**For each judge**, compute three things:

- (a) The true F_K curve from the archive.
- (b) The sharp identified interval for F_K, K = 2..T, given only the standard report: F1 and F2 from pairwise data, optionally plus powers of two. Compute it under two constraints: no profile constraint, and a monotone (nonincreasing) rank-profile constraint. Both are LPs you already know how to solve.
- (c) The simultaneous prompt-bootstrap interval.

**For each judge pair**, record whether the F2 ordering disagrees with the F_K ordering at some K, with the disagreement surviving prompt uncertainty. Separately, record whether the identified set from the standard report fails to certify the sign of the F_K difference.

This one experiment decides whether the paper matters. Three supporting reasons:

- It converts adversarial theory into a measured property of real evaluation.
- It tests the strongest objection (monotone profiles).
- It puts the identification width on the same scale as the uncertainty everyone already accepts.

If monotone-constrained identified intervals at large K are several pp wide, well above prompt CIs, for a meaningful fraction of judges, the theorem becomes practically load-bearing. That holds even though realized orderings are mostly stable: the claim becomes "you got lucky, and here is how to know when you did."

## Decisive falsifier

Abandon the information-loss framing if both of the following hold:

1. Under the monotone rank-profile constraint, the identified interval for F_K from F1 and F2 alone (or F1, F2 plus powers of two) is narrower than the simultaneous prompt-bootstrap half-width for, say, ≥90% of real judges at all K ≤ T.
2. The twice-cumulative certificate settles ≥95% of judge pairs.

Then reporting loss is dominated by sampling noise in practice. The paper becomes "pairwise accuracy is practically sufficient for best-of-k ranking, and here is a cheap certificate." That is a useful but modest short paper or workshop paper, not an Outstanding candidate.

Your existing E numbers (154 of 157 stable, 29 of 33 certified prospectively) make this outcome a live possibility, perhaps the most likely one. Run the census before investing more in D's asymptotics.

A secondary falsifier: if no real pairwise benchmark satisfies B's exposure and pooling assumptions, and the identification result fails or changes under realistic formats (mixed-grade ties, unequal exposure, non-slot pairs), the headline theorem loses its object. Check this early, because it is cheap.

## Page one

- **Left panel:** the two-world construction. Identical pairwise reports and F1..F16, best-of-64 at 100% vs 0%.
- **Right panel:** real judges. True F_K curves, with shaded identified bands from the standard report under monotonicity, overlaid on prompt-bootstrap bands.
- **One theorem sentence:** pairwise reports identify exactly span{F1, F2}, and all pairwise information buys at most a factor of two in worst-case error.
- **One practical sentence:** release score files, or report the certificate. Otherwise, sparse tables cannot support claims at omitted budgets beyond X pp. X comes from the census.
- **A concession up front:** "If you have the archive, compute the curve. This paper is about everyone else."

## Would the cleanly established package have a real chance?

As currently framed, with rounding-level minimax, adversarial constructions and null decision results, no. It reads as technically careful theory whose stakes are below noise. ACL Outstanding committees reward findings that change practice or understanding for the community.

With two changes, it becomes a strong main-conference paper with a modest but real Outstanding chance, likely single-digit percent:

1. Re-parameterize the repair results to statistical tolerances.
2. Run the census and find that identification gaps exceed noise under realistic profiles for a nontrivial share of reward models.

The identification theorem is the novel, quotable asset. Its value to ACL depends entirely on the census outcome and on the format-mapping check.

If the census falsifies practical relevance, the theory is better placed at a statistics or ML-theory venue, and the ACL contribution shrinks to the certificate.
