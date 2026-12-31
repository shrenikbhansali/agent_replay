## My recommendation: test whether the judge needs to see the alternatives at all

The most interesting possibility in your results is that **the useful function of an LLM judge is to recognize when an otherwise excellent selection policy should be overridden, rather than to identify the best answer in a collection.**

I would spend the remaining compute trying to establish this experimentally. In particular, I would try to discover whether a *single verdict on an incumbent answer*, obtained before the alternatives are revealed, can capture most of the attainable benefit of judging an entire expanding menu.

That is a substantially more consequential question than whether expansion sometimes hurts.

### Why this opportunity

Three observations motivate it:

- Your historical leader is extremely difficult to beat, even when the judge has twenty opportunities to find something better.
- Your adjusted judge eliminates most of the expansion penalty without establishing much positive value over historical selection.
- Supplying evidence dramatically improves question-specific discrimination on NQ, yet an embarrassingly simple lexical policy still beats the resulting judge.

Together these suggest a hypothesis that you have not tested: **the information needed to prevent bad substitutions may be much easier to acquire than the information needed to rank alternatives.**

The distinction matters. If true, a practitioner could evaluate a trusted answer once, reuse that evaluation across changing generator populations, and avoid most of the expense and selection bias of scoring every entrant.

I would not lead with the pair-balanced theorem. It is mathematically attractive, but your extraordinarily informative empirical investigation has largely established that its particular decision problem has small practical stakes on these populations. That is a valuable negative result, not where I would place the remaining bet.

## The scientific contribution

There is a simple structural fact around which to build the investigation.

Let \(A\) be the answer selected by an inexpensive incumbent policy, \(B\) an alternative nominated without judge calls, and \(V\) a binary decision to override \(A\). For binary grades,

\[
U(\pi_V)-U(A)
=
P(V,A=0,B=1)-P(V,A=1,B=0),
\]

where grades are abbreviated by the answer names.

A perfect correctness verdict on \(A\), **without observing \(B\)**, attains the oracle value of choosing between the two answers. Moreover, for any replacement policy whatsoever,

\[
U(\pi_V)\ge U(A)-P(V,A=1).
\]

The same bound applies simultaneously to replacement policies using different entrant populations. No assumptions about the quality of those entrants are required.

The more informative identity is the gap to the entire menu oracle, with \(M\) indicating that some available answer is correct:

\[
\begin{aligned}
U(M)-U(\pi_V)
={}&P(M=1,A=0,B=0)\\
&+P(A=0,B=1,V=0)\\
&+P(A=1,B=0,V=1).
\end{aligned}
\]

These are respectively **failure to nominate a repair, failure to recognize a repair opportunity, and destructive intervention**.

This gives you an experimentally actionable account of where selection fails. It also tells you when spending more on verification cannot solve the problem.

I would not claim these identities as major theoretical novelty. Selective prediction, cascades, learning to defer, and verifier routing are substantial neighboring literatures. The potentially important discovery is empirical: that the information sufficient for useful, transferable selection can be radically smaller than the information ordinarily purchased.

## The experiment: verification before disclosure

**Run the following comparison first, on the existing closed-generation NQ archive.** It should require little or no new inference.

Fix \(A\) to the historical-priority lexical policy on the four incumbents. Nominate \(B\) from the expanded menu, excluding the incumbent's normalized answer class, using historical reliability, answer agreement, and passage occurrence. Fit the inexpensive nomination rule on history.

First calculate the pair oracle \(U(A\lor B)\). If this does not substantially exceed the strongest full-menu inexpensive policy, you have already diagnosed the bottleneck: nomination, not verification. Don't spend thousands of GPU-hours optimizing the gate.

Otherwise compare these policies:

| Policy | Information purchased |
|---|---|
| Strong inexpensive selection | None |
| Incumbent veto | One verdict on \(A\) |
| Challenger endorsement | One verdict on \(B\) |
| Direct comparison | One prompt containing both answers |
| Two-sided verification | Separate verdicts on \(A,B\) |
| Full verification | Separate verdicts on every candidate |

Use the **same nominees** for the middle four rows. Give each method a reasonably strong historically fitted decision rule, including inexpensive features, rather than handicapping competitors with raw-score maximization. Report calls and actual token costs.

The crucial restriction is that the incumbent veto must be finalized **without access to the challenger, its score, its identity, or entrant-derived agreement features**. Freeze that decision and reuse it across menus.

Repeat the incumbent and challenger comparisons with and without evidence. Your existing scores make much of this unusually inexpensive.

The result I would most want to see is that evidence makes an incumbent verdict sufficiently informative to unlock repairs, whereas ranking all the evidence-conditioned answers is unnecessarily expensive or actively harmful.

### Make the transfer test real

Use the remaining cluster budget on the missing direct-comparison interventions and a genuinely prospective evaluation.

I would make the grade-masked SQuAD archive the immediate prospective test, provided its assessment grades and policy outcomes genuinely remain unopened. Its occurrence constraint removes precisely the shortcut that makes NQ difficult to interpret. Retain your existing registration unchanged; register this as a separate experiment with its own error control.

For each archive, construct a trusted four-system core and several **previously undisclosed entrant populations**: strong, weak, heterogeneous, and the complete remainder, defined using historical information only. Fit and freeze the veto before evaluating these alternative populations. The same per-question veto must serve all of them.

This is what distinguishes the experiment from ordinary classifier routing. You are asking whether a decision made without knowing the eventual field of competitors remains useful when that field changes.

If resources permit one additional independent bank, I would prioritize a fresh evidence-grounded QA population with independently generated answers over another dozen judges on the existing five tasks. SQuAD's similar readers and small number of independent assessment articles make replication particularly valuable.

Treat every existing inspected archive as development, regardless of whether the exact new statistic has previously been calculated. A new hash does not restore independence. Freeze the policies, thresholds, menu definitions, primary contrasts and failure criteria before looking at the prospective outcomes. Use paired inference at the actual dependence unit; 32 SQuAD articles are not 9,913 independent replications.

## What would convince me

I would set a deliberately demanding target:

1. **Practical improvement:** the one-verdict policy improves by at least two absolute points over the strongest historically selected inexpensive full-menu policy, with convincing positive uncertainty bounds.
2. **Information economy:** it is noninferior within one point to a strong full-information selection policy, not merely to raw maximum-score selection.
3. **Transfer:** the same frozen veto remains useful across materially different entrant populations, with destructive interventions explicitly measured.
4. **Mechanism:** evidence improves the veto's ability to distinguish repair opportunities from destructive substitutions, including where literal passage occurrence cannot distinguish candidates.

These are proposed scientific thresholds, not claims about what your current sample sizes can establish. Check prospective precision before committing to confirmatory noninferiority language.

I would also report the strongest direct one-call comparator prominently. If a single conventional comparison prompt performs equally well, the remaining contribution must be the demonstrated value of *reusing* the verdict across menus.

## The strongest counterexample

A judge might be particularly bad at recognizing plausible but incorrect incumbent answers. Meanwhile, an alternative answer might contain decisive, easily verified evidence of its own correctness. In that population, challenger verification could be excellent while incumbent verification is useless.

More fundamentally, the incumbent can be wrong on many questions where **every inexpensive replacement is also wrong**. A highly accurate error detector then provides almost no selection value.

This is why ordinary correctness AUROC, selective accuracy, and the fraction of incumbent errors detected are insufficient. The relevant discrimination is on the two opposing kinds of consequential disagreement. Your oracle decomposition exposes exactly this counterexample.

## My abandonment rule

**Abandon this direction if the NQ development experiment shows either insufficient pair-oracle headroom or no meaningful incremental value from incumbent evidence over an inexpensive error predictor, despite adequate repair opportunities.** I would use three points of oracle headroom and roughly one point of realized incremental value as initial go/no-go thresholds.

Even if development succeeds, abandon the broad contribution if the prospective result depends on tuning to each entrant population, or disappears against a strong one-call direct comparison without demonstrating an offsetting reuse advantage.

Do not rescue it by searching for favorable judge–dataset combinations.

## Would full success reach the Outstanding Paper bar?

**Potentially, yes.** Not because one-bit gates are inherently novel, but because a convincing result would challenge a widespread design assumption: that selecting among increasingly many LLM answers requires increasingly much comparative evaluation.

The paper I would want to read would establish that a large apparent failure of expanded search can coexist with useful discrimination, identify the much smaller decision that actually requires expensive information, and prospectively demonstrate that this information transfers across changing candidate populations.

That would connect your strongest existing empirical results, a precise account of selection error, a consequential deployment recommendation, and a surprising reduction in information requirements.

Without that discovery, I think you have a potentially strong empirical paper about the limits of judge-based selection. With it, you could have a paper that changes how people design selection systems.
