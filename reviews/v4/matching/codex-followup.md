# Every Ranking from the Same Answers: How Opponents Change Reward Model Evaluation

On PPE’s fixed GPQA panel, score-aware opponent reassignment permits every strict ranking of 13 reward models with a sharp universal five-point winning margin, yet under independent uniform legal reassignment the reported probability that any rival strictly beats the released winner is at most \(1.52\times10^{-6}\).

**I maintain my conference-level recommendation.** The reply improves my assessment of the feasibility of independent verification, but does not yet supply that verification. I would distinguish the case for an oral, which is already quite strong intellectually, from the case for Outstanding Paper, which needs stronger evidence of significance beyond this particular finite instance.

## 1. What the reply resolves

**Resolved in substance: the strict-winner objection.** The reported Set and Pos minima are precisely the quantities I requested. Because those restrictions factor across rows, minimizing each leader–rival difference rowwise and then taking the worst rival establishes a genuinely invariant strict winner. The numbers also pass basic consistency checks: Pos never gives a smaller guarantee than Set, and neither exceeds the released lead. For example, GPQA gives \(28\le37\le42\) decisions, and IFEval gives \(7\le26\le35\). I cannot regenerate these extrema, but I withdraw the logical objection conditional on their accuracy. Add them to Table 8. The five-task mean would need its own bound if an analogous claim is intended.

**Resolved as a proposed correction, not an empirical finding: target-score necessity.** The revised wording is appropriate. Lines 329–333 establish that the constructions *used* target scores and that fourteen particular transfers failed to change the winner, not that target information is necessary. A negative result from the new calibrated designs would not establish necessity either.

**Partly resolved: computational verification.** The clean-directory reconstruction report directly answers my runtime and dependency question. The distinction between searching for witnesses and checking them independently is convincing. Nevertheless, the reported 8.38-second run is an author-reported reproduction, not one I performed. Neither the verifier nor the joint-judge arrays, witnesses or multipliers are enclosed here.

**Still open:** numerical robustness of the joint certificates, prospective transfer, and paired Monte Carlo uncertainty for Table 13. The latter is minor enough that I would now favor moving the utility observation to the appendix rather than making it a revision priority. My concern about §7 also remains: Eq. 3 is an exact comparison of specified designs, not a validated prospective allocation policy.

The strongest remaining objection to oral advocacy is that the computational fact responsible for the paper’s surprise is still not independently inspectable. For Outstanding Paper, the deeper objection is that extraordinary *attainability* may coexist with almost no consequential discretion under realistic, target-blind benchmark construction.

## 2. The strongest presentation

The opening sentence above is the claim I would lead with.

### One slide: Every order is possible; almost nobody beats the winner by chance

| Score-aware construction | Uniform legal reassignment |
|---|---|
| Same 512 rows, 2,560 comparisons, answer exposures, sides and repeat constraints | Same legal alternatives, sampled independently by row |
| For each winner, twelve rivals tied 139 decisions behind | Released leader–runner-up gap: 1.64 pp |
| Disjoint switches assign increments \(0,\ldots,11\) | Mean gap: 2.19 pp; SD: 0.47 pp |
| \(13!\) orders; \((139-11)/2560=5\%\) | Runner-up overtakes with probability \(1.41\times10^{-6}\) |

Show Figures 1 and 4 together. Explain sharpness in one sentence: Eurus first and Athene last exhaust a maximum attainable difference of 139, of which eleven integer steps are needed below second place.

This is the most decisive mathematical check I can perform from the text. There is also a useful independent witness diagnostic: the Eurus base in Table 5 already attains \(1539-1400=139\), so **every selected row in that base must individually maximize the Eurus–Athene difference**. The verifier should expose that check.

Then introduce §5 as the second surprise: even reproducing thirteen reference totals does not identify six other judges’ rankings. Immediately contrast this with the local constraints in Table 22 and the roughly 54% median opponent replacement rate for GPQA winning-margin witnesses.

Cut the duplicated introduction, compress fresh-slot sampling, and move most of §7’s design comparisons to the appendix. Retain the covariance identity and negative joint-judge result briefly. Replace “every published score” throughout with “all thirteen reference reward-model task accuracies.” PPE publishes considerably more than these numbers.

## 3. Revision priorities, in rank order

For a defensible conference version, I want the corrected claims, reported leader bounds, and a checkable basis for the headline certificates. I do **not** require a positive transfer experiment.

### 1. Release an independently executable certificate audit

Use the pinned PPE sources, two independent legal-option enumerations, and integer verification. Include deliberately corrupted witnesses violating side preservation or switch disjointness as negative controls. Require recovery of all thirteen bases, the 139 endpoint, the 128 guarantee, and the uniform reversal calculation.

For §5, supply legally redistributable indexed option arrays, all 2,880 assignments and the four limiting upper certificates from Table 21. Require independent reconstruction of every equality and claimed gap. Distinguish verification conditional on recorded grids from reproduction of inference itself; hashes alone do not establish the latter.

An invalid witness undermines the corresponding claim; a search timeout merely leaves reproduction unresolved. Successful independent checking would substantially strengthen my oral advocacy even if prospective transfer were negligible.

### 2. Test the frozen calibrated designs against matched controls

This is the best opportunity to establish practical significance. Preserve the thirteen equalities and compare the proposed four designs with randomized sham objectives optimized under the same equalities and matched row/opponent edit budgets. Ordinary uniform assignments and uncalibrated designs are useful context but do not isolate purposeful selection within the calibrated feasible set.

Treat Phi-4 versus Gemma as the genuinely prospective contrast, assuming neither outcome informed design selection. Report both tasks, both orientations, signed gap changes and strict reversals. One persuasive criterion would be a strict reversal accompanied by movement exceeding the 95th percentile of the maximum movement across an equivalently sized matched-sham battery. Specify this before inspecting results.

A null result is informative if substantial oracle movement remains possible. If even the oracle cannot reverse the contrast, the experiment primarily establishes limited headroom. Also define disagreement precisely: with fixed committee totals, summed pairwise disagreement varies through dispersion of committee success counts, not average difficulty.

### 3. Replay the frozen joint-judge witnesses

Keep the original instructions fixed for the numerical implementation comparison; analyze the instruction variant separately. Replay the released assignment too, so common numerical drift can be distinguished from optimization-specific degradation.

The proposed thresholds correspond to 684/720 retained strict winners and 648/720 retained complete spacing orders. Count ties as failures and report retained margins and results by requested winner. These are sensible descriptive targets, not independent statistical trials or renewed universal guarantees.

Failure would narrow the interpretation to the original recorded arrays, not invalidate their arithmetic certificates. This experiment remains valuable even if calibrated transfer is entirely null.

I would deprioritize abstract adversarial-flip certificates unless their perturbation model reflects measured inference variation. Another hypothetical thinning of an exhaustive benchmark would also add little. A genuinely sparse, independently selected public pipeline would be worthwhile for external validity, but not at the expense of these checks.

## 4. Novelty, ceiling, and recommendation

A credible alternative interpretation is that this is constrained benchmark recomposition (§8) with comparisons as items and fixed endpoint marginals. Hundreds of flexible rows and relatively weak, closely grouped classifiers may supply abundant independent adjustment directions. GPQA was investigated after examining attainable ranges (Appendix A), and adding three stronger classifiers already collapses the possible winner set to two. Neither observation defeats the theorem; both constrain its generality.

The design cannot establish widespread manipulation, instability under actual benchmark sampling, or general unreliability of reward-model rankings. Its strongest contribution is an unusually sharp demonstration of what exposure and score summaries fail to identify, together with checks that remove that ambiguity.

**The single change most likely to alter my advocacy is a runnable, independently checkable reproduction of both halves of the headline slide.** That could earn my oral advocacy without another positive experiment. Outstanding Paper advocacy would additionally benefit substantially from consequential prospective transfer or a convincing demonstration that the audit changes real evaluation practice.

My current scores remain **soundness 4/5, excitement 4.5/5, overall 4/5, confidence 4/5, reproducibility 3/5**. The reply strengthens confidence in the proposed verification route, but pending artifacts and experiments do not yet change the evidentiary record.