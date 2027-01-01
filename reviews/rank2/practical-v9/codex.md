# Scientific memo: What would make this paper significant?

## 1. The premise is only half right

**A held-out accuracy improvement is necessary for a compelling claim about better judge selection, not for a compelling paper about what evaluation evidence establishes.** I would pursue the second contribution. The distinction is scientifically substantive, provided the paper demonstrates consequences beyond the existence of mathematically compatible counterexamples.

The clearest user is an independent evaluator, benchmark maintainer or researcher citing somebody else’s results. They have a published table, its evaluation protocol and perhaps auxiliary statistics, but not the underlying scores. They must decide whether to endorse a superiority claim at an unreported budget, qualify it, or request additional evidence. The consequence is whether a scientific conclusion can be defended from the available record. That is different from maximizing deployment accuracy.

The published rubric audit is therefore more important than its placement suggests. Under the stated interpretation, the printed expectations establish Strict’s superiority at 245 of 247 omitted sizes. Additional information about ties settles another. At three, two explicit panels reproduce the disclosures but disagree about the winner. This is a genuine analysis of independently published evidence, even if nobody changes their rubric. It establishes where a conclusion becomes defensible and where it does not.

Its limitations matter: the ambiguity at three is tiny, the audit does not establish that anybody made an unsupported claim, and two targeted preprints cannot establish widespread demand. The second audit certifies only 22 of 900 missing signs; noncertification does not prove reversibility under the actual protocol.

The strongest competing explanation is that **real judges occupy a much more regular region of the feasible space than the guarantees assume**, and that prompt uncertainty usually matters more than reporting uncertainty. Moreover, anyone retaining full scores can cheaply publish the entire curve. These are substantive limits on practical significance, not presentation problems.

## 2. The strongest addition available now

I would add a short section answering **when compression actually destroys evidence that otherwise survives prompt uncertainty**, alongside a much more candid account of interpolation.

### Separate prediction difficulty from identification

The retrospective facts substantially qualify the headline:

- Both interpolation rules recover 515/515 winners. Always retaining the displayed leader at two disagrees with 79 winners, concentrated on two panels.
- Only seven omissions have bracketing columns with disjoint leader sets. At the other 508, a common endpoint maximizer necessarily maximizes either convex interpolation. Thus most of the apparent interpolation challenge reduces to persistence of a displayed leader.
- Of 264 table-only ambiguities, 244 have measured leads inside the paired prompt band. Only 20 concern leads clearing it, all on M1 and M7. Conversely, 213 of 251 certified winners remain inside that band.

These counts are dependent observations, not independent replications. The seven cases are not necessarily the only difficult predictions, but they sharply limit what perfect interpolation demonstrates about resolving competing endpoint leaders.

### Extract a consequential comparison already implicit in Appendix K

There is a useful deduction the paper currently leaves readers to make. On the 80 common omissions across four panels, 45 measured leads clear the prompt band. Powers certifies 29 of those; Even and Design certify all 45. Therefore **both alternative layouts recover all 16 otherwise unresolved, statistically separated fixed-panel winners in this comparison**.

A stronger deduction is possible. Even achieves \(\ell>b\) in 34 cases. At most 29 can belong to the already-certified group, so at least \(34-29=5\) of the 16 previously unresolved cases acquire a guaranteed lead exceeding the prompt band. This requires the separately supplied band and its approximate coverage assumptions. It is not a new-prompt accuracy result.

That comparison is more informative than the headline gain in certificate counts. It also cuts against promoting the optimized grid: Even achieves 34 such guarantees versus Design’s 15.

**Suggested manuscript passage:**

> Interpolation made no selection errors in our census. Nevertheless, reporting locations sometimes determined whether an independently measurable advantage could be established from the table. Among 45 shared omissions whose measured leads exceeded the paired prompt band, powers of two certified 29 winners; both alternative layouts certified all 45. With the band supplied separately, even spacing guaranteed a lead exceeding it in 34 cases, compared with 15 for the minimax design. These retrospective results concern the strength of evidence, not improved selection accuracy.

Include the histogram sensitivity prominently: at least 51 alternative winners remain feasible with archived pass-count proportions, including at least 22 cases with possible loss exceeding one point for every deterministic choice. None clears the prompt band. These are sufficient witnesses, not an exact count or evidence that the other ambiguities disappear.

Do not soften the negative results. WMT22 certified zero omitted decisions under every tested layout. The prespecified direct-evaluation trial produced three negative point estimates, with oracle headroom below its one-point target throughout. The exploratory M1 gain of 3.22 pp for \(F_{32}\) over AUC fell to 0.27 pp on M7 and tests a different intervention. None establishes an accuracy advantage for certification.

## 3. One investigation worth authorizing

**Test whether certification improves the allocation of genuinely costly follow-up evaluation.** I would authorize this only where such decisions actually occur.

Recruit consecutive independent evaluation requests from participating labs needing a judge at a previously unreported \(K\). Register the sampling frame, eligibility, target budgets, judge rosters and inclusion rules before observing outcomes. Do not screen for crossings, large bounds or disagreement. The unit is a panel–decision request, with related panels grouped for inference.

Use separate development panels to freeze policies, thresholds and cost conversions. Confirm on previously unseen panels, keeping related source, generator and judge configurations together across development and confirmation wherever feasible. Within each confirmation panel, separate original reporting prompts, any additional selection prompts and untouched deployment prompts by prompt cluster.

Every policy receives the same original table, protocol, available metadata and quoted acquisition costs. Compare:

- A certificate policy retaining the interpolated choice when its worst-case loss is sufficiently small, otherwise purchasing target evidence under a frozen cost-dependent threshold.
- Linear and log interpolation without acquisition; simple margin, endpoint-disagreement and spacing-based acquisition policies tuned on development data; and always acquiring the target.

Give acquisition policies identical access to the same additional evidence and the same final selection rule after acquisition. Include matched-expenditure comparisons.

First request the existing target column or full curve. Charge its actual marginal cost, including zero. If unavailable, price a standardized additional evaluation on fresh selection prompts. Charge scoring once per distinct required score, not separately per derived budget. Abstention incurs a prespecified fallback or delay cost; it cannot remove difficult cases from evaluation.

The primary estimand is mean improvement in **held-out target-budget accuracy minus acquisition and abstention costs**, converted into common utility units using a prospectively agreed valuation. Evaluate all policies on identical new prompts and candidate pools, integrating subset and tie randomness. Use paired uncertainty over independent panel families and prompt clusters, accounting for baseline comparisons. Determine sample size from development data.

Require a meaningful preregistered net gain—for example, 0.25 pp equivalent—with a simultaneous lower confidence bound above zero against competitive alternatives. A narrow interval excluding that gain is an informative null; wider uncertainty is inconclusive. Cheap universal disclosure, comparable performance from margin-based triage, or net harm defeats the proposed practical advantage. Conversely, reproducible incremental utility would falsify my expectation that ordinary regularity and cheap disclosure largely eliminate certification’s decision value.

## 4. Investment decision

**Write now. Do not delay submission for another archive experiment.** Lead with the identification theorem, the fixed-answer GPQA construction, and the published audits. Treat optimal layouts as a conditional design result, not the principal practical intervention.

An award-level contribution remains conceivable if the paper establishes a genuinely new, reusable theory of evaluation evidence and demonstrates that it changes consequential scientific conclusions drawn from real reports. A successful prospective acquisition study would justify expanding the deployment claim. Neither more synthetic permutations, higher retrospective certificate coverage, nor another favorable selection example would change my recommendation. The remaining ceiling is demonstrated consequence and generality, not the absence of a particular accuracy number.
