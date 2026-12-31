# Review: *Should a Judge See More Answers? Evaluating Selection When the Candidates Change*

**Core claim.** Whether a pointwise judge should choose from more candidate systems depends on which systems were already competing. On archived benchmarks, expanding from the historical top four with weak raw judges lowers accepted-answer rates, even though the same expansion looks beneficial when started from a random four.

## Summary

The paper studies selection from a fixed bank of archived answers. A judge scores each answer in isolation, and the highest-scoring answer within a menu is released. It makes three contributions:

1. **Starting set (§3, LLMRouterBench, 20 generators, 5 primary tasks).** Expanding from the historical top four to all twenty costs 8.98 points [7.40, 10.56]. Expanding from a uniformly random four gains 6.37. The historical leader alone (H) beats the judged top four by 2.58. An exact identity (Eq. 3) decomposes the change into new coverage, repairs and displacements.
2. **Pair-balanced schedules (§4, Theorem 1).** When every pair of 16 systems meets equally often, the regret from not knowing the grouping when choosing among J judges is at most ¼(1−1/J). This bound is attained for J ≤ 7 by affine-plane layouts. Empirically, on 30 panels, the stake is negligible (+0.01 [−0.05, 0.07]).
3. **Judge information (§5, NQ/HELM and RAGTruth).** Supplying the gold passage reduces the expansion loss by 13.57 points on NQ and 12.11 points on RAGTruth. However, expansion with evidence is still not shown to help (+1.75 [−0.48, 4.10]), and lexical containment rules match or beat the evidence-equipped judges.

## Strongest contributions

- **Unusually disciplined empirical protocol.** The authors commit predictions and selection hashes before reading assessment grades, split by linked groups, and report failed primary predictions candidly (S vs H in §3; D_E > 0 in §5). The limitations are stated precisely, for example the K&K sensitivity at l.181–184 and the lexical controls at l.440–451.
- **A useful accounting identity and practitioner prescription.** Eq. 3 and the repair/displacement ledger (l.194–204) make the mechanism concrete. The judge chose an entrant 64.53 times per hundred questions, captured only 1.00 of 4.53 newly available successes, and displaced 13.38 correct incumbents. The recommendations in §7 follow directly from the identity and are sound: evaluate from the menu in use, include H, report corrections and displacements separately, and grade only items whose choice changed.
- **A correct and genuinely sharp minimax result.** I checked it in detail (below). The paper honestly pairs it with evidence that its worst case does not materialise in practice.

## Verification performed from the supplied pages

- **Table 1.** Column means reproduce: H 76.19, S 73.61, A 64.63, Pred −8.04, Obs −8.98. Per-task A−S values match the "Obs." column within rounding. The forecast MAE is (3.52+3.00+0.26+1.37+0.72)/5 = 1.77, consistent with the reported 1.78. S−H without K&K is (1.25+1.78+0−1.59)/4 = 0.36, as stated.
- **Table 2.** The means reproduce Rnd 58.24, C4 88.08, C20 92.58 and Adj 75.70. These match 58.26, 88.07, 92.60 and 75.72 up to group weighting. The headline contrast also checks: 64.63 − 58.26 = 6.37, and 6.37 + 8.98 = 15.35. The ledger checks: 4.53 = 92.60 − 88.07, and 1.00 + 3.40 − 13.38 = −8.98.
- **NQ.** The direct-judge means in Table 4 reproduce −11.82, 1.75, −15.76, −23.03 and −13.11. The two interaction contrasts also reproduce: 21.83 − 8.26 = 13.57 = D_E − D_Q, and D_E − D_W = 17.51. The selected reward model's CQ value (Llama 1B, −15.76) matches the "Replication" figure at l.403. The identical −15.76 for the direct-mean CW value is a numerical coincidence: −47.27/3.
- **Theorem 1 diameter step.** Each name has inclusion probability 15·(1/20)/3 = 1/4. P(select rank r) is at least (6−r)/20, and these guarantees sum to 3/4. Each judge's utility therefore varies over D within an interval of width ≤ ¼.
- **Theorem 1 minimax step.** For a mixture μ with comparator marginal p, take min_c E[V_J − V_c] ≤ Σ_c p_c E[V_J − V_c]. This equals Σ_j p_j(1−p_j)(E[V_j | J=j] − E[V_j | J≠j]), which is at most (1−Σp_j²)/4. Differences in baseline between judges cancel, so the bound holds.
- **Sharpness.** In other layouts, favourites appear in 4·5 − 6 = 14 groups. The remaining six groups (the cdef row plus five transversals) each contain a ranked-earlier failure. The own-layout counts (3, 16, 0, 0, 1) give 19/20.
- **Appendix B example.** I checked C₀ = {0,1}, C₁ = {0}, C_u = {1}, C_{1+u} = ∅ against layout B.
- **Code.** In `sharp_game.py`, the transversal construction uses d = u·m with the GF(4) encoding (0, 1, u, 1+u). It correctly implements column mx+b.
- **General bounds.** The diameter formula gives δ = 1/4 at n = 16, 5/19 at n = 20, and 9/31 at n = 31. These yield 15/76 and 27/124, as claimed.

I could not run either verifier. The empirical pipeline, score banks and judge prompts are not in the supplied material, so no empirical number could be regenerated beyond internal consistency.

**Most decisive check available from the text.** The internal consistency of Tables 1–2, 4 with the headline numbers and the Eq. 3 ledger, together with the proof of Theorem 1, holds throughout. The decisive check I could *not* perform is described in W1.

## Weaknesses (priority order)

**W1. The headline "expansion hurts" finding is largely a property of weak judges, and the paper does not calibrate judge informativeness (major; scope/support).** The §3 judges are 1B–8B scalar reward models (App. A). They score long reasoning outputs on BBH, KOR, K&K, FinQA and MedQA, after thinking is stripped and inputs are truncated to the first 3,072 and last 5,120 tokens.

- Choosing an entrant 64.5% of the time, against 80% under uniform choice, combined with displacements outnumbering repairs 3:1, is what a nearly uninformative or generator-biased judge would produce.
- On K&K, C4 coverage is 98.9%, yet S achieves only 64.36%.
- The obvious alternative explanation is that the judge is only weakly informative, while systems are strongly ordered in quality, so any admission of weaker systems hurts. That explanation implies the reversal in §3, and the reversal is then close to expected rather than surprising.

The paper never reports the uniform-pick baseline (mean per-generator accuracy over the twenty) or per-generator accuracies. These are needed to tell "informative judge, bad menu" apart from "near-random judge". This does not invalidate the methodological prescription, which follows from Eq. 2–3 for any judge. It does limit the empirical magnitude claims to this judge class. The abstract and the §1 framing ("A team starting with the historical leaders would need a different evaluation") are accurate but could be read as general.

**W2. The evidence interaction is plausibly grader-aligned lexical matching rather than evidence use (moderate; partly acknowledged).**

- **NQ.** Success is quasi-exact match, and the gold passage contains the reference span (l.576). The containment-priority rule ties the judges (−0.51 [−3.06, 2.05]), and first-match beats them. The score-precision analysis (App. E) shows the interaction falls to −1.73 under adversarial δ = 0.25 log-odds perturbations. That analysis is pessimistic for duplicates, but it still indicates many near-ties.
- **RAGTruth.** The grade is defined by passage support, and the Q-condition judge is denied the passage (l.481–483, "deliberately difficult"). A large interaction is therefore nearly guaranteed by construction.

Calling RAGTruth corroboration "with human annotations" in the abstract is accurate but somewhat misleading about how much independent support it adds.

**W3. The historical adjustment is under-specified (moderate; insufficiently supported).** The fitted slopes β (Eq. 4) are never reported, and neither is the fraction of adjusted decisions that differ from H. Table 2's Adj value on K&K (78.7) equals H (78.73). On RAGTruth, the four-to-six change is below 0.06 in both conditions (l.505–507). Both observations are consistent with β ≈ 0, which would make the adjusted rule essentially H.

Relatedly, the derived four-way adjusted score (75.72 + 0.68 ≈ 76.40) appears to *exceed* H (76.19). The text says only that the policy "still trailed H", presumably at width twenty. Section 3's narrative ("how much of the decline can be prevented") should state what fraction of the remaining value comes from the judge at all.

**W4. Theorem 1 has narrow stakes and weak connection to the rest of the paper (minor–moderate; limited scope).** The result is correct and clean, but its attaining configurations rely on perfect systems and adversarial layouts. The authors' own targeted search yields +0.01. The section reads as a separate note. The conclusion's sentence (l.561–564) is the only bridge between it and §3/§5. The paper should state plainly that this is an existence result whose practical relevance the data do not support.

**W5. Clarity (moderate).** The prose is extremely compressed, with many key terms appearing before they are defined: "linked question groups", "16,384 sets of independent exponential weights" (i.e., a Bayesian bootstrap), "fingerprints", "first match", "closed/open answers". Several paragraphs, for example l.340–364 and App. B "Identical named comparisons", require multiple readings. This hurts the practitioner audience the paper addresses.

**W6. Missing precedent (minor; my uncertainty noted).** From memory, work on compound inference scaling showed that vote/filter performance can be non-monotone in the number of calls (Chen et al., 2024, "Are More LLM Calls All You Need?"). Repeated-sampling studies documented a growing gap between coverage and selection (e.g., Brown et al., 2024, "Large Language Monkeys"). Both seem directly relevant to Fig. 1a. I am not familiar with the 2026 works cited (Marjanovic et al.; Ma et al.). The paper itself says Marjanovic et al. already vary accuracy-ordered prefixes, which narrows the novelty of the top-k observation to the fixed-score paired-replay design.

## Questions for the authors

1. What is the mean per-generator acceptance (uniform pick from twenty) on each §3 task, and what are the per-generator accuracies?
2. What are the fitted β values for each task and condition, and how often does the adjusted rule choose a system other than H?
3. Is the adjusted four-way score above H, and with what interval?
4. In the App. E perturbation analysis, what is the interaction bound when duplicate rendered inputs share one perturbation?
5. Which reward model was selected on each LLMRouterBench task, and how many historical pairs were declared ties?
6. On RAGTruth, what is the interaction when the Q-condition judge is restricted to items whose answers make no passage-specific claims, or under any design where the Q judge is not structurally blind to the grading criterion?

## Suggested revisions

- Add the uniform-pick and per-generator baselines, plus β, to Tables 1–2. Reframe §3's magnitude as conditional on judge informativeness.
- Moderate the abstract's RAGTruth framing and say explicitly that the NQ interaction is matched by string containment.
- Shorten §4 or explicitly label it an existence result. Move part of the construction to the appendix to make room for definitions.
- Define the bootstrap, the linkage rules and the "first match" rule in the main text.
- Cite the coverage–selection and compound-inference literature.

## Limitations and ethics

The Limitations section is candid and specific: archive grading errors, training overlap, a single fixed verdict prompt, and exploratory reuse. It should add that the reward models are small and that inputs were truncated. Ethical considerations are adequate. The paper declines to recommend medical or financial deployment and uses only public archives.

## Reproducibility

Data sources are public and pinned (LLMRouterBench revision hash, HELM Lite v1.0.0). Normalisation, splitting, truncation, tie and scoring rules are described in unusual detail, and exact verifiers for the theory are supplied. Missing items are the empirical code, the exact verdict prompt text, β, and judge choices per task.

## Scores

- **Soundness: 4.0.** Arithmetic is internally consistent, the theorem is correct, and the analyses are pre-committed and honestly reported. Scope and framing issues (W1–W3) remain, but no fatal flaw.
- **Excitement: 2.5.** The reversal is a clean demonstration but largely expected given weak judges. The theorem is elegant but has negligible measured stakes. The evidence result is confounded by lexical grading.
- **Overall: 3.0 (Findings).** A careful and honest evaluation-methodology paper with practically useful prescriptions, limited by judge strength, loose integration of its three parts, and dense writing.
- **Potential after revision: 3.5,** if W1 and W3 are resolved and the presentation is clarified.
- **Confidence: 4.** I verified the proof and the reported arithmetic; I could not rerun any experiment.
- **Reproducibility: 4.**

**Oral presentation potential:** modest. The random-versus-leader reversal and the 19/14 construction are visually compelling, but in its current density the paper would likely suit a poster better.
