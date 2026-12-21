# Reference misspecification and a cheaper alternative

Implements the coupling sensitivity already specified in 27, with a further baseline. WMT primary regression, rubric joint task on criterion and quality_length (unrestricted support), judgment and utility joint. Development split for the human protocols as in 27–28. Include all 1B fits and 7B seed 11. Include all six couplings, with no selection by realized truth. For nested scores the support itself fixes the coupling and changing it to a full-support product would be a different problem. Skip the coupling sweep on those and the unordered simulated routing supports. Test the cheap control on both. Budget .02 for all, .10 additionally on WMT. Include capped scores in 28 with at least 192 or 256 random logs per cell, keeping the separate, higher precision, originally specified product designs. Use a 20-minute slot per CPU job.

## Derivation for a fixed uniform exact number of queries

Consider AIPW with a score a_i(L) predicted from the observed endpoint under a working law. Let p=B/n. For each fully reviewed state replace the observed a_i(L) by its known expectation conditional on this state, denoted ā_i. This is Rao–Blackwellization for the uniform query set. The new estimator is still design unbiased, and for every fixed corpus its variance equals

    (1−p) Σ_i Var(a_i(L)|s_i) / n² + (1−p) S²_(f−ā) / B.

It saves exactly ((1−p)²/p) Σ_i Var(a_i(L)|s_i) / n² over AIPW, by conditioning on the selected indices. Use the *same* a=E_μ f|L as its parent. The optimized inverse estimator instead selects the whole a vector to minimize a reference second moment of the single-row inverse. A cheap fixed-score alternative in the stratified procedure uses g(s,L)=f(s)+(1−p)(a(L)−ā). Recenter it with E_μ[g|L] as in 28. There is no pointwise dominance after changing the allocation and centering in the latter comparison. Keep all superior and inferior baselines. A large drop from plain AIPW to this control on simulated routing would weaken an efficiency story based on the optimized estimator alone. The minimax theorem does not use a working law.
2026-12-15T05:26:24+00:00
