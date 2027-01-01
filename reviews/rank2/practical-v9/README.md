# What practical claim can Paper 2 defend?

1 January 2027 · [Frozen V9 paper](../../../paper/ranking-proof/paper.pdf) · [New two-page research note](note.pdf) · [Claude's strategic advice](claude.md) · [Codex's strategic advice](codex.md) · [Blind reviews](../draft-v9/README.md)

**I would write the paper now as a study of evidence in evaluation.** The concrete user is an independent evaluator who has a published leaderboard and needs to know whether it supports a claim at an omitted budget. The useful output is a proof, an explicit alternative consistent with the disclosures, or a precise request for missing evidence. The archive does not establish that such a policy improves the selected judge's accuracy on fresh prompts.

## Did Claude score V9?

Yes. On January 1, [Claude Opus 5.5 High](../draft-v9/claude.md) gave the unchanged V9 **3.5 overall, 4 for soundness and 3 for excitement**, with confidence and reproducibility 4. It favored a poster and said a clearer presentation plus the histogram analysis could move it to 4. [Codex](../draft-v9/codex.md) gave **4 overall, 4.5 for soundness and 4.5 for excitement**, with confidence and reproducibility 4 and high oral potential. All scores are out of five. The conditional 4 is not a score for any existing version. V6, V8 and V9 tie on these dimensions.

The first three Claude processes had ended without returning reviews. The [only completed Claude scoring run](../draft-v9/claude-4.json) used the same input hash, role, eight rendered pages, text, model and effort. The two strategy sessions were separate, with no prior reviews or scores in the [matched request](REQUEST.md). Both received the entire manuscript as text, including appendices, and the earlier sufficient results of 51 and 22 examples. Neither saw the new results below. They did not score the note.

## Where the advisers agree and differ

Both consider a held-out gain necessary for a claim about better deployment choices. Both think an identification paper can stand on the mathematics and documented consequences for interpreting actual published results. Neither recommends delaying submission to find a favorable subset. Both view the perfect interpolation record, limited prompt-level separation and the near-zero cost of releasing a complete curve as substantive constraints.

**Claude** would lead with the circular-order theorem and the sharpness construction. It wanted to know whether any of the 20 decisions above the paired prompt band that the original tables left open would remain open with the observed pass histogram. It recommended no new study now. Its fallback design would compare certification with a simple margin rule at matched abstention rates.

**Codex** would emphasize the real table audits and the value of warranted scientific claims. It would only invest in a deployment study where acquiring additional evidence is demonstrably costly. Its key control is to let all policies ask for a preexisting column or complete curve at its true marginal cost, including zero.

**My judgment.** The new histogram result answers Claude's most consequential question in the direction that limits the practical claim. All 20 become certifiable. The important positive result is a specific way to repair the missing evidence on these panels using information shared across judges. It does not establish that adding columns or histograms improves accuracy. Award consideration would depend on the importance and originality of the theory, the strength of real audits and the clarity of the argument.

## New audit from the existing measurements

No new model evaluations, benchmarks, prompt splits or bootstrap draws were made. These analyses are retrospective. The 515 units reuse neighboring budgets on just 16 panels. The table-only model gives the pool width, exact pass fraction and percentages at powers of two rounded to two decimals. Each stronger row adds information to that original short table. The two stronger rows are separate scenarios.

| What the reader knows | Strict winners certified out of 515 | Certified among 58 observed leads above the band | Guaranteed lead above the band |
|---|---:|---:|---:|
| Short table | 251 | 38 | 2 |
| Short table plus pass-count proportions | **377** | **58** | **15** |
| Short table plus the observed upward variation per judge | 461 | 58 | 46 |

**The pass-count histogram is an actionable disclosure.** It gives the proportions of questions with each number of passing answers. This is computed once from the candidate grades and is common to all judges. The [proof and scope](note.pdf) and [rational certificates](histogram_proofs.json.gz) show that it resolves 126 of 264 table-only ambiguities. The number of decisions where every deterministic choice risks over one percentage point falls from 183 to 80. Every one of the 20 previously unresolved cases with a measured lead above the band is on M1 or M7 at sizes 20–29. Adding the histogram proves a lead above 1.15 points in each. Only two of the 20 guaranteed leads also exceed the paired prompt band.

**The exact row count still matters.** The 377 positive certificates and the 58/58 conclusion hold at the original row counts. The 138 remaining alternatives and the 80 possible losses use arbitrary replication of the empirical proportions. The counts are exact in that model and upper bounds on the number of such cases when the precise original row count is imposed. The earlier 51 and 22 were sufficient examples. An exact count at the original row counts is still open.

**The band is a separate input.** We compare the actual full-data lead and the minimum compatible lead to the archived approximate 95% paired prompt bootstrap half-width, simultaneous within each panel. A comparison to the band does not establish performance on a shifted population. Among the 138 remaining ambiguities, zero measured leads clear the band. Conversely, 319 of the 377 certified winners have measured leads inside it. Thus the empirical case for better reporting is strongest as a claim about what an auditor can establish on the evaluated answers.

**The variation check is a sensitivity analysis.** For each judge we used its own archived sum of positive increases between successive mean grades in score order as an upper bound. The saved results give 210 additional strict certificates. Computing this limit requires the original rank profile. It is optimistic side information. A proposed universal cap of 0.10 would contain only 43 of 120 observed profiles. These counts use the archived, audited profile bounds. They do not justify a smoothness assumption for a new judge.

## What would have changed in practice?

- [Same-archive requests](decisions.py). Start with the linear interpolation choice. If no strict certificate is available for that choice, ask for the missing column rounded to the same precision. This rule makes 264 requests, or 260 at the original 0.1-point tolerance. Both rules and both interpolants choose exactly the same judge in all 515 cases. The smallest rounded winner gap is 0.06 percentage points. For each fixed selection panel the policies would also have identical downstream accuracy on any common future prompts, given identical deployments. This is a consequence of identical choices. It is not a held-out performance measurement.
- [Simple controls](../draft-v9/fixed.py). Retaining the leader at two misses 79 winners, 53 on GaoKao and 26 on IFEval. Choosing the nearest printed budget in absolute distance misses just three (lower budget at equal distance, alphabetical judge at a tie). Linear and log interpolation miss none. Seven omissions have disjoint bracketing leader sets. A shared maximizer of the two endpoints also maximizes any convex interpolation, though ties can affect single-endpoint rules.
- [Which columns matter?](overlap.py) On the 80 common omissions in the four panels with all three layouts, powers of two, evenly spaced columns and the minimax grid prove 54, 70 and 75 winners respectively. Of the 45 measured gaps above the band, powers leaves 16 unresolved. Both alternatives certify all 16. Even spacing guarantees a lead above the band in **all 16**, compared with **seven** for the minimax grid. Among all 80 the corresponding stronger counts are 2, 34 and 15. The sets are nested on these panels. This improves on the lower bound of five in the Codex memo. The minimax design optimizes worst-case reconstruction error, a different objective.
- [GPQA](sensitivity.py). The main 512-row example has a 0.684-point archival lead. The census excludes four rows with scoring errors. On its 508 complete rows and 301 prompt clusters the lead is 0.886 points and the panel's half-width is 8.891 points. It does not clear that band. Do not attach this band to the 512-row example. The exponents reported as potentially missing in the review are correctly raised in the frozen PDF on pages 4 and 13.
- [Real decisions already in print](../../../rank2/practice2.md). The rubric audit can support Strict at 246 of 247 missing budgets under the stated reporting assumptions. A tie statistic provides the extra resolution at five. At three two compatible synthetic panels give different winners. The [other audit](../../../rank2/practice.md) proves only 22 of 900 omitted signs. The other 878 are not thereby proved reversible. Neither audit demonstrates a harmful choice by the original authors.

## Suggested replacement for the practical claim

> Across 16 panels, interpolation from rounded powers of two picked every archived winner at 515 omitted sizes. The tables alone established 251 of these winners. Adding the distribution of passing answers per question, shared across judges, established 377. This included all 58 cases in which the measured lead exceeded the panel's simultaneous paired prompt band. Only 15 guaranteed leads exceeded that band. Reporting can settle a comparison on a fixed evaluation while leaving uncertainty about new prompts.

I would open with the fixed-answer GPQA puzzle and its two-column resolution, explain the circular theorem and joint construction, then show the published rubric example. The histogram calculation belongs beside the 515 result. The practical advice is to publish the full curve or mean grade by rank, the tie rule and paired prompt uncertainty when possible. If only a short table is feasible, include the target size when known and the common histogram. Give even spacing equal billing. Keep the failed WMT22 transfer, the earlier null call-cap trial and the exploratory M1/M7 discrepancy visible.

## The one prospective comparison worth considering

Only proceed if users face real costs in obtaining information. Enroll consecutive eligible requests for an unprinted budget from independent task and generator families. Lock rosters, budgets, valuation of delay and evaluation, decision thresholds and eligibility before scores. Keep related panels together. Use separate development and confirmation families. Within each confirmation family keep original reporting prompts, any fresh evidence bought for selection and untouched assessment prompts disjoint by cluster.

Allow every policy to obtain already-computed results at the actual price. Measure how often a free full curve ends the decision. Otherwise every policy starts with the same short table and metadata. A certificate policy and a margin policy start from the same interpolated choice, buy the same extra evaluation when they trigger, and use the same final update. Give both a matched spending or deferral budget. Include no purchase, simple disagreement or spacing rules and always acquiring the target. Charge scoring once per judge and distinct answer, even if many budgets are derived. Charge each abstention its actual fallback cost. Keep all requests in the denominator.

Compare paired held-out target accuracy minus costs in predeclared utility units, averaged across independent panel families. Report raw accuracy and spending as well. Use paired uncertainty that respects panel families and prompt clusters and accounts for chosen comparisons. A practically material improvement over the strongest inexpensive rule, with a simultaneous lower bound above zero, would change the recommendation. Free disclosure, a comparably effective margin rule, or a narrow interval excluding the prespecified useful gain would undermine the case. Wide intervals are inconclusive. This design has not been run or scheduled.

## Verification

From the repository root with Python 3.10 or newer and pdftotext, run the following checks. Only the optional [certificate builder](derive.py) uses SciPy. The proof replays use exact integers and rational numbers. The [short note](note.pdf) can be rebuilt with [build.sh](build.sh).

~~~bash
python3 -B reviews/rank2/draft-v9/verify.py
python3 -B reviews/rank2/practical-v9/verify.py
python3 -B reviews/rank2/practical-v9/decisions.py
python3 -B reviews/rank2/practical-v9/overlap.py
python3 -B reviews/rank2/practical-v9/sensitivity.py
python3 -B reviews/rank2/practical-v9/histogram_check.py
python3 -B reviews/rank2/practical-v9/crosscheck.py
~~~

The two histogram checks independently verify the same comparisons from V9's aggregate rank means, histogram, existing coefficients and 412 new small certificates. The numerical construction searches for bounds on the archived tables. Logical validity of the inequalities and witnesses does not depend on the optimizer's accuracy.
