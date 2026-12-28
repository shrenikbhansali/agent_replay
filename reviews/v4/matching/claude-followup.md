# Follow-up review: *Every Ranking from the Same Answers*

## 1. What the reply resolves

**Resolved**

- **Release percentile (my Q1).** I checked the reported percentiles against Table 9 using a normal approximation (release gap minus uniform mean, divided by SD). The z-scores are:
  - GPQA: (1.64−2.19)/0.47 ≈ −1.17, about the 12th percentile;
  - MMLU-Pro: −1.33, about the 9th;
  - MATH: +0.22, about the 59th;
  - MBPP+: +0.04, about the 52th;
  - IFEval: +0.74, about the 77th.

  All five fall inside the reported ranges. Under the reference law, the release is unremarkable on every task. This should appear in the main text.
- **Equal weighting (Q2).** Every vector in the side-restricted orbit has a stabilizer of the same size, by orbit–stabilizer. The repeat filter acts on whole vectors, so all preimages of a legal vector are also legal. Uniform-over-vectors therefore equals uniform-over-permutations. I verified this argument myself and consider the issue closed.
- **Joint-judge sign claim (W3).** Moving §7 out of the paper resolves this by removal, provided line 79 goes with it.

**Partly resolved**

- **Release guidance (Q5).** The replay requirements are sensible: exact list, tie rule, scorer version, and for fresh-draw claims the joint law, code and a replayable record. I cannot check the 3.92% union bound.
- **Distinction from the 2026 works (Q6).** The distinction is stated clearly. I still cannot verify those papers.

**Unresolved**

- **Task concentration (W1).** The new result is again a single, deliberately selected, near-chance task.
- **Post-hoc selection (W4).** This now extends to B and the FP16-informed "all maximizers" result.

**My own suggestions, reconsidered**

- I withdraw Q4, counting orders at 12-decision gaps. It would add another existence count, not insight.
- I withdraw the disjoint-model proxy variant as a priority.

**Strongest remaining reason against an oral or award nomination.** Every dramatic number is still a full-score-access existence result on one post-hoc-selected task. Under the stated no-access law, the paper's own evidence shows stability. The new extremal-dependence bound also appears close to classical results (see §4).

**What I could not check.** Attainment of 80.4014% and 61.4134%, the FP16 flips, the 20B run, and the "independent exact checkers." No artifact was supplied, so none of these can be credited to the frozen paper.

**What I could check in the new result**

- The upper-bound logic is valid. On a win event E of mass h, h ≤ Σ_q E[D_q 1_E] ≤ Σ_q (top-h tail integral of D_q). At equality, D = 1 almost surely on E.
- The forced knife-edge structure follows from that equality.
- The arithmetic is consistent: 52/2560 = 2.03 pp, 26/2560 = 1.02 pp, and 80.40 − 50.00 = 30.40.

## 2. Strongest honest claim now

**One sentence.** On PPE's GPQA pair accuracy, the independent reference law and independence across questions both make an upset negligible: the runner-up wins with probability 1.4×10⁻⁶ under independent draws and at most 0.03% even with arbitrary within-question dependence. Yet a score-aware generator that matches every question's local law can make it the sole winner with sharp probability 80.4%, or 61.4% by at least 2 pp. What a release must certify is therefore the cross-question sampling law, not per-question composition.

**One slide.** Show three bars for the same files: independent law, within-question dependence, and cross-question dependence. Add a fourth bar for the robust version (≥2 pp, 61.4%). Footnote that the 80.4% maximizer provably wins by exactly one decision every time, which is why it collapses under small rescoring. The takeaway: publish a replayable sampler and seed, or per-question reference scores (Table 22).

**What should lead.** Lead with the dependence contrast and the robust 2 pp figure, not the knife-edge 80.4%. Present the forced transfer loss as a structural caveat, not as a second headline. Mathematically, it shows the sharp attack is brittle, and that weakens the threat.

**What to drop from the main text**

- §7;
- the RM-Bench thinning;
- the proxy-selection experiment;
- fresh-draw estimators beyond one sentence.

Compress the 13! construction to a figure plus a paragraph.

**Overstatements to correct**

- The abstract says "every one of the 13! rankings … each with a five-point winning margin." It should say the winner leads by 5 pp and the remaining ranks are one decision apart.
- The reply asks whether a different model can "usually" win. "Usually" rests on a provably knife-edge maximizer and should be qualified.
- "Passes every possible one-question audit" should become "matches each question's law individually." A realized test is one draw, and no auditor checks a law from a single file.

## 3. Requirements versus advocacy

**Required for a defensible main-conference paper**

- the reframing above;
- removal of §7 and line 79;
- the percentile table in the main text;
- disclosure of post-hoc choices in the main text;
- a definitions box;
- a per-task summary of sharp range versus uniform SD.

If the extremal-dependence theorem is added, it needs a full appendix proof and a released checker. A new central theorem justifies fresh review rather than revision credit.

**Experiments that could earn my advocacy, in rank order**

1. **Pre-registered generality diagnostic.**
   - *Diagnostic:* the cheap dual bound h* (the largest h with Σ_q T_q(h) ≥ h) as a per-task "discretion index."
   - *Control:* a naive predictor, either between-model accuracy spread or uniform-law SD alone.
   - *Data:* all ten existing panels, plus held-out benchmarks with multiple labeled responses per prompt, fixed before inspection.
   - *Outcome:* attained simultaneous probabilities and feasible-winner counts.
   - *Decision criterion:* h* correctly orders held-out tasks and beats the naive predictor.
   - *If it fails:* the phenomenon is idiosyncratic to near-ties, and the claim should narrow accordingly.
2. **Single-draw detectability.**
   - *Conditions:* independent law versus extremal law versus robust 2 pp law.
   - *Statistic:* the realized test's scores for a held-out reference model, or per-question reference-score matching, compared with the independent-law distribution.
   - *Decision criterion:* whether one published reference score detects the extremal law at high power.
   - *Interpretation:* if it does, the recommendation is to publish reference scores. If it does not, the case for publishing seeded samplers strengthens. Either outcome is actionable.
3. **Checkable artifact.** Release a standalone verifier for the joint law (tables plus integer checks) and the dual bound. Without it, the 80.4%, 61.4% and transfer claims belong in future work.

**Low value**

- the multiple-choice option-order extension, which is a separate paper unless it is pre-specified on unconstructed data;
- further FP16/BF16 variants;
- additional sharp maximizers on other tasks;
- more two-pass judge sensitivity analyses.

## 4. Novelty, ceiling, and the decisive change

**Novelty.** Bounding P(sum > t) with fixed marginals via tail averages appears to be the standard dependence-uncertainty bound. I recall a tail-value-at-risk bound and work on worst-case risk with given marginals, but my confidence in the attribution is moderate. The authors concede that extremal dependence and tail averaging are established. That marginal checks cannot detect cross-item coupling is folklore. What remains novel is a sharp, simultaneous, integer-certified solution over 13 models on real tables. That is solid but incremental conceptually, and its magnitude is GPQA-specific.

**Ceiling.** With archived scores and a constructive, score-aware adversary, this design can only establish what reported numbers fail to certify. It cannot show that any real evaluation was distorted, or that deployment choices change in practice. The release sits at ordinary percentiles. The ceiling is a rigorous audit methodology and a release recommendation, which is a good main-conference paper, not an award-level finding.

**Single change that would most alter my advocacy.** Experiment 1: a cheap, pre-registered diagnostic that predicts opponent-selection discretion out of sample. It would turn a striking property of one table into a general audit tool.

**Recommendation**

- *Frozen paper:* unchanged at borderline conference.
- *Potential after revision:* a clear main-conference paper if it is reframed as above with a released artifact, but still not an oral.
- *What could change the oral judgment:* only the generality test.
