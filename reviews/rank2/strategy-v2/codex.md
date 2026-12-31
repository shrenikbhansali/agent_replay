## Verdict

**Write a paper about what reward-model evaluations certify, not about how to select reward models.**

The strongest scientific question is:

> If two reward models have been extensively evaluated, what conclusions about their relative deployment performance are actually determined by the reported evidence?

This is a measurement problem with a decision-theoretic consequence. It is not primarily a compression problem, a sample-efficiency problem, or an empirical claim that reward-model rankings are generally unstable.

Your most interesting result is that **even extraordinarily comprehensive pairwise evaluation can fail to measure the quantity practitioners intend to evaluate, whereas a remarkably small amount of appropriately chosen direct evaluation suffices.** The mathematical relationship between these two observations is what could distinguish this from another paper criticizing pairwise benchmarks.

I would provisionally title it:

**What Can Reward-Model Evaluations Certify About Best-of-\(k\) Performance?**

## 1. The scientific spine

Build the paper around three results, in this order.

### I. Characterize what pairwise evaluation measures

The affine-rank characterization in B is the foundational result. The circular-word characterization explains *why* the failure occurs rather than merely exhibiting it.

The important distinction is between an inadequate sample of pairwise comparisons and an inadequate **measurement design**. Your impossibility persists when the evaluator receives an exceptionally rich family of pooled pairwise measurements. More rematching cannot generally repair the information loss.

Use A as the opening illustration. Four prompts, identical matching results, identical printed accuracies through 16, opposite outcomes at 64. That is memorable and requires little apparatus.

Be exceptionally precise about the observation model. All indexed matching totals are not all individual comparison outcomes. Confusing these would undermine the entire paper.

### II. Quantify exactly how much the missing information matters

The strongest theorem in the supplied note is arguably not the scalar LP or the rotation lemma separately. It is their combination:

\[
\tfrac12 B_k(S)\le B_k^{\mathrm{files}}(S)\le B_k(S).
\]

After accounting for exact \(F_1,F_2\), even the entire indexed family can improve worst-case reconstruction error by at most a factor of two, under the stated balanced, strict-score, fixed-design assumptions.

This is a genuinely interesting comparison of measurement systems. It makes the structural theorem consequential and connects the impossibility to the repair.

Translate the result into model-choice regret. In particular, establish the sharp two-judge deterministic regret formulation using appropriately constructed indistinguishable swapped worlds. Then distinguish that population-wide worst case from the conditional regret certified by a particular observed table.

The latter is what an actual reader needs.

### III. Show what conclusions survive on real evidence

Use C to establish that nonidentification is not confined to artificially constructed grade profiles. Preserve the score-edit counts, exact rounding constraints, and independent verification.

But report **separation and regret**, not principally the factorial number of permutations. All 720 rankings separated by .0546 pp is mathematically striking but potentially operationally negligible. A single compatible reversal costing several percentage points would be more scientifically consequential.

Close with D. The 11-report upper bound and nine-report lower bound are unusually clean finite results. State the general rate if independently established and genuinely novel; put most of its proof in the appendix.

The paper's conclusion should be a reporting recommendation and a retrospective audit procedure, not an insistence that practitioners compress 64 floating-point numbers.

## 2. What I would abandon

| Material | Decision |
|---|---|
| Pair SH, direct halving, graded-slate interventions | Remove entirely. They answer a different question, and the results weaken a selection-method narrative. |
| Transfer as a headline contribution | Abandon. Too few independent judge fields and inadequate evidence of consequential failures. |
| PPE score-aware opponent reassignment | Remove. Changing the measurement file and changing the latent scores are different experiments. |
| Exact 17-versus-18 disclosure threshold | Appendix. Beautiful extremal detail, minimal additional scientific consequence. |
| Multiple synthetic constructions | One main illustration; remainder in appendix. |
| General asymptotic reporting rate | Retain selectively, subordinate to the measurement comparison. Do not let this become a polynomial-approximation paper with an NLP introduction. |

**Do not suppress E.** Its main result is an essential adversarial check on your interpretation. Most observed rankings were stable despite substantial logical ambiguity. That distinction between *empirical predictability* and *identification from reported evidence* makes the paper more credible.

It also prevents the misleading conclusion that your worst-case constructions estimate the frequency of deployment failures.

## 3. The single additional experiment with highest value

**Run a prospective, blinded audit of whether actual sparse reporting conventions conceal consequential deployment failures on untouched, naturally scored judge fields.**

Not another adversarial score reassignment. Not another comparison of selection algorithms. Not simply more datasets demonstrating that permutations are possible.

The experiment should test a claim that a reader might reasonably make from a published table:

> The same judge wins at every reported budget, so selecting it throughout the intervening budget range is safe to within one percentage point.

I would design it as follows:

1. Fix a small number of genuine reporting conventions from the literature, including one that reports both endpoints of the deployment range. Preserve their actual precision and measurement protocol.
2. Assemble untouched task–generator–judge fields, emphasizing variation in generators and verifier families rather than hundreds of correlated pairwise comparisons.
3. Before revealing omitted accuracies, record the apparent winner, conventional interpolation or carryover predictions, and the worst-case regret certificates computed from the disclosed evidence.
4. Reveal the exact full curves. Measure actual hidden regret, certificate coverage, and the fraction of decisions the audit can certify at prespecified tolerances.
5. For any consequential failure, independently verify grading, ties, shared slots, and robustness across prompts, with multiplicity handled appropriately for claims beyond the archive.

The **Outstanding Paper outcome** is a naturally occurring, reproducible example where the reported budgets consistently favor one judge, an *interior omitted budget* favors another by a practically meaningful margin, and the audit distinguishes this unsafe inference from many decisions it can affirmatively certify.

Interior is important. A failure beyond the largest reported budget is much easier to dismiss as ordinary extrapolation.

The strongest version would concern an actual published comparison, although you must not attribute a conclusion to its authors that they never made. Public score availability also changes the claim: it would be a limitation of the printed evidence, not irrecoverability of the underlying experiment.

Why this experiment? Because it addresses the largest remaining scientific uncertainty: **does the information discarded by conventional reports matter in the region occupied by real judges?** Everything else you propose largely refines the answer to a worst-case mathematical question.

## 4. My falsifier

I would abandon the consequential-hidden-failure direction if a sufficiently broad, prospectively fixed evaluation finds that:

- naturally scored fields almost never exhibit meaningful hidden regret;
- ordinary interpolation or carrying the apparent winner performs well across the relevant budgets; and
- the certification procedure abstains on most of those empirically safe decisions.

That combination would indicate that the unrestricted feasible profile class is a poor model of the scientifically relevant uncertainty. More spectacular constructions would not resolve that objection.

There is already evidence pointing in this direction in E. Take it seriously. Do not keep expanding the search until a favorable reversal appears.

A negative result would not invalidate the identification theorems. It would lower my assessment of their practical importance and change the appropriate ambition for the paper.

## 5. What I want on page one

One figure with three panels:

- **Same evidence:** two synthetic deployment curves with identical pairwise reports and identical printed prefixes.
- **Real consequence:** a naturally scored comparison with disclosed points, the certified uncertainty region, and the subsequently revealed curve.
- **Repair:** worst-case reconstruction error versus number and placement of disclosures, including conventional powers of two.

The introduction should explicitly concede that publishing the entire curve is cheap. Then explain why that does not answer what existing evaluations establish, whether pairwise evidence substitutes for direct measurements, or which conclusions a reader can certify without the underlying scores.

That concession should appear before a reviewer can make the objection.

## 6. Would it have a real chance?

**As currently evidenced: a credible strong ACL paper, but I would not nominate it for Outstanding Paper.** The mathematical package is potentially excellent. The practical problem still risks being manufactured by withholding cheaply available information, and your own prospective evidence suggests that actual selection consequences are usually small.

**With the proposed positive empirical result, independently verified structural and minimax theorems, and a useful conditional audit: yes, a real nomination chance.** The combination would establish a fundamental limitation of a widely used evaluation paradigm, demonstrate a consequential instance under natural conditions, and provide a nearly costless remedy.

That is a coherent scientific contribution. Another decimal place on a reconstruction bound, another factorial permutation count, or another unsuccessful selector is not what separates the current project from that paper.
