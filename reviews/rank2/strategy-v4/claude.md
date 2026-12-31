# Strategy consultation: release decisions among pre-generated answers

## Bottom line

As framed, the paper says "the historical incumbent beats judge reranking." A demanding ACL reader will discount that claim. Your own evidence attributes most of the pooled effect to one dominant entrant in one source. Constant policies under dominance are already covered by RouteMatrix, engine-selection and False Floors.

The stronger story is in your decomposition, not the headline. **Judges assign items well but allocate system shares badly.** The remaining open question is whether a history-only diagnostic can say, before deployment, which failure will dominate. That question is worth an oral if it survives a prospective test. Otherwise, the work is a solid but incremental negative-results paper.

## Stress-testing the current evidence

**1. The pooled H − P = +4.62 is largely one source.**
- **Automatic tasks:** +11.02, and +17.34 on code.
- **WMT26:** P ≥ H (−0.68, CI spans zero).
- **MIST:** flips to P ahead by 0.97 once ties are broken by history rather than uniformly. Uniform tie mass on a coarse 1–7 judge scale is an analysis choice, not a property of judges.
- **Without the binary archive:** H minus best raw judge is −0.06.
- **Without GPT-5 on the common 20:** H − P is 1.23 [−1.27, 3.76], and O beats H by 4.55.

Equal weighting per source therefore manufactures the headline. Report per-source effects and a min-over-sources criterion as primary.

**2. The only real-menu evidence favors reranking.** On actual three-output WMT screens, P beats H by 0.70 [0.21, 1.24]. Everything at full width combines frozen grades from contrastive screens that humans never saw jointly. Human grades in contrastive protocols are context-dependent. The growth of H's advantage with width (0.79 → 4.62) may therefore partly reflect counterfactual extrapolation, not judge failure. This is your most dangerous threat, and it currently cuts against you.

**3. The automatic setting is judge–generator mismatched.** Reward models of 1B–8B parameters score GPT-5 code under truncation, API failures and format noise. "A small reward model cannot pick out GPT-5's correct code" is unsurprising. It does not support "judges should defer to history."

**4. Choosing between policies prospectively is weak.**
- **Five-fold sign forecast:** 20/30, against 26/30 in-sample.
- **Targeted audit:** 64 labels buy 0.09 points of regret reduction.

The honest current conclusion is that you cannot yet tell, before deployment, when to rerank.

**5. Judge selection is not the bottleneck.** F − P = +0.33 with a CI spanning zero. That is a useful, under-sold finding: agreement-based judge choice is not why reranking loses.

**6. What the decomposition actually shows.** P beats the share-preserving shuffle by +3.04, so judges carry real within-frequency assignment signal. They lose because the shares they induce are too spread out. O, which shrinks toward history, falls back to H as its slope goes to zero. It beats H on WMT (about +1.16) and MIST (about +0.28) and loses only under dominance (about −2.66 on automatic). On per-source regret against the best policy, H has the smallest worst case (about 1.16), not O (about 2.66). That regime structure is the paper.

## Conclusions that would be overreach

- "LLM judges or QE metrics should not be used to select among system outputs." WMT26 and the real-screen result contradict this.
- "History beats every raw judge." Without the binary archive the result is −0.06.
- "Hybrids like O improve on history." Pooled O − H is −0.41 [−1.31, 0.51]; at most, regime-dependent.
- Any MIST-based claim. There are about 23 items per language, often translations of one prompt, graded by one annotator per slate, and the sign is tie-rule-sensitive.
- Generalizing from 30 locked decisions across three sources to "prospective evidence for practice."
- Claiming the worst-case multiplier explains the width curve. choose(30,2) = 435 is vacuous against an observed ratio of about 6.

## The central question

> **Can quantities computable from historical labels alone predict, before deployment, whether a judge's assignment value exceeds the allocation cost it induces?**
>
> And does a rule built on them beat both "always ship the incumbent" and "always rerank" on independent records?

The candidate diagnostic is already in your O construction. Compare two quantities:
- **Historical dominance margin:** the gap between the top system and the runner-up, with its uncertainty.
- **Judge within-system resolution:** the positive-part within-item, within-system slope times the residual score SD.

When the margin is large relative to the resolution, defer to history. Otherwise use the shrinkage hybrid.

**Story for the paper:** "Judges know which item, not which system. Release decisions should separate allocation from assignment, and a history-only test tells you which one to trust." That changes practice: a team with a judge and a model zoo gets a pre-deployment go/no-go check.

## The one experiment

**Run a locked prospective test of a single pre-specified switch rule on records never used in development.**

**Data**
- The seven pending auxiliary tasks on the common 20. Lock predictions now, before you see them. They cover the non-dominance regime, where O should win.
- At least one further independent record family per source type, e.g. the next WMT release or another routing benchmark with a dominant entrant retained.

**Comparators**
- Always-H.
- Always-O and always-P.
- Critically, a **margin-only rule** that ignores judge resolution. If margin alone does as well, the contribution collapses to the known "is there a dominant system?" result.

**Analysis protocol**
- Primary outcome: per-source results with min-over-sources, not the equal-weight pool.
- Uniform ties and history-broken ties, both prespecified, reported side by side.
- A dominant-entrant ablation across WMT and MIST as well as automatic.
- The real-menu restriction (actual three-output screens) as a mandatory secondary analysis wherever it exists.

**Decisive falsification**

The rule fails if any of these hold:
- Its out-of-sample regret is not lower than the better of always-H and always-O, with a paired lower bound above 0.
- It does not beat the margin-only rule.
- The real-menu WMT analysis reverses its recommendation.

## Feasibility threshold and when to abandon

**Proceed only if all of these are met:**
- At least 20 new locked decisions from at least 4 record families outside development.
- Coverage of both regimes: at least 5 decisions where historical dominance is weak.
- Sign accuracy of at least 75% on decisions with |H − O| > 1 point.

**Abandon the pragmatic paper's ambition** in either case:
- The seven pending tasks give sign accuracy no better than the 20/30 five-fold rate.
- The rule's gain over always-H is indistinguishable from the margin-only rule.

If that happens, the result is "dominance predicts when constant policies win," which prior routing and MT work already says. Downgrade to a Findings-style negative-results paper built on the tie-rule, real-menu and selection-is-not-the-bottleneck results. That paper is still useful and honest.

## Theory: a separate paper

The sharp worst-case multiplier under menu-law change is clean. Its empirical informativeness, however, is near zero here:
- The bound is loose by about two orders of magnitude at full width.
- The width-limited audits it motivates yielded 0.09 points.
- The underlying duality is already established.

Bolting it on dilutes an ACL empirical story and will not satisfy theory reviewers. Send it to a venue that values the result for itself (COLT/ALT, or an OR or econometrics workshop), with the two-balanced-prompts attainment as the centerpiece. Cite it in the empirical paper only for the allocation/assignment vocabulary.

## Already sufficient vs. missing

**Sufficient**
- Preregistration and reconstruction infrastructure.
- The paired conditional bootstrap design.
- F ≈ P, showing judge choice by agreement is not the problem.
- P > shuffle, showing real assignment signal.
- The refit sensitivity analysis.
- The honest reporting of the forecast and audit weakness.

**Missing**
- A per-source primary analysis.
- Robustness to tie rules as a headline, not a footnote.
- A defence of frozen grades against the real-menu reversal.
- Judges of capability comparable to the generators in the automatic setting, or an explicit scope restriction to weak reward models.
- A prospective switch-rule test that beats a margin-only baseline.

Without that last item, the paper documents a regime others have named. With it, it tells practitioners what to do.
