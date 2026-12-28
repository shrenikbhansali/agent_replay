# Every Ranking from the Same Answers: How Opponents Change Reward Model Evaluation

**Core claim:** Holding fixed every question, response, label, exposure count and side in PPE's supplemental pair-accuracy metric, and changing only which incorrect response each correct response faces, can realize every one of the 13! rankings of 13 reward models on GPQA. Yet a uniform random reassignment almost never changes the winner, and the paper uses this contrast to recommend how releases and two-pass judge evaluations should be designed.

## Summary

The paper defines "legal assignments" within each PPE row (§2, l.109–122). Correct slots stay fixed, and incorrect slots are permuted within the same display side while preserving the pair-repeat multiset. It then asks three questions.

1. **What is possible with score access?** This is answered by integer-certified constructions:
   - every strict order on GPQA with a sharp 5 pp lead (§3, App. B, Table 5);
   - winner counts on other tasks and under difficulty controls (Table 1, §4, App. C);
   - every ranking of six LLM judges, even when all 13 scalar totals must match exactly (§5, App. I, Table 21).
2. **What should one expect under a stated random law?** Exact convolutions give tiny reversal probabilities, for example 1.41×10⁻⁶ on GPQA (§6, Table 9). The section adds exploratory proxy-based selection and Rao–Blackwellized fresh-draw estimators.
3. **How should a second judge call be spent?** A variance identity (Eq. 3) compares Mirror, Independent and Change couplings. The prediction that Change helps holds for scalar models but fails for joint judges (§7, Tables 18–19).

## Strongest contributions

- **A sharp invariance framing.** Prior ranking-sensitivity work usually varies the item mix (Alzahrani et al. 2024; I also recall "benchmark lottery"-style arguments, from memory). Here items, responses, exposure and sides are all fixed, and only the pairing varies. Eq. 1 isolates exactly why: only answer-by-opponent interaction terms survive. This explains cleanly why positional balancing does not pin down a ranking. The flavor resembles McGarvey-type realizability results in social choice. I am not aware of this specific result for pairwise RM evaluation, but I hold that view with moderate confidence.
- **Careful separation of existence from expectation.** The paper does not let the 13! result stand alone. The same files give a leader that loses to the runner-up with probability ~10⁻⁶ under uniform reassignment (Fig. 4, Table 9). This framing is honest and useful.
- **Checkable certificates.** Lower bounds are witnesses verified by integer arithmetic. Upper bounds are Lagrangian-style weighted-mean bounds with integer multipliers (App. B l.796–809; App. I l.1287–1302). This makes the finite claims independent of solver trust. The Hakimi orientation argument for the fixed-histogram family (App. C, Eq. 4) is correct, and the 2¹³−2 subset check over sorted totals is a valid shortcut.
- **Informative negative and transfer results:**
  - frozen constructions do not transfer to Skywork-V2 (Table 11);
  - multiset difficulty control fixes the winner on every task (Table 1);
  - per-question–generator score matching fixes the judge winner (§5, Table 22);
  - the pre-registered joint-judge prediction fails (§7).

## Verification performed from the text

The following all check out:

- 13×12! = 6,227,020,800.
- (139−11)/2560 = 5.00%.
- Table 5 is internally consistent: winner minus base equals 139 in every row, the runner-up equals base+11, and 1539/2560 = 60.12%.
- 458/10240 = 4.47 pp, 88/10240 = 0.859 pp, 67/10240 = 0.654 pp, 12/10240 = 0.117 pp.
- 169/512 = 33.0% and 396/512 = 77.3%.
- The App. C fixed scores sum to 18,454, which matches 25.6 × ΣGPQA accuracies (≈18,453.5 from rounded Table 4); the winner margin is 1436−1424 = 12.

I re-derived Eq. 3, including E[X_B(σ)|π] for the derangement coupling. I also confirmed that Mirror − Change variance equals mC/[2(m−1)], so the sign criterion is exact. For B = A the saving is m/[2(m−1)], which is 62.5% at m = 5 and 75% at m = 3. This matches the scalar medians of 61.6% and 73.1% (Table 15), consistent with ties making B ≈ A only approximately.

The uniform-law tails are consistent with normal approximations:
- GPQA: z ≈ 2.19/0.47 ≈ 4.7;
- IFEval: z ≈ 2.2, giving about 1.2%.

**The most decisive check from the text** is the sharpness argument (l.181–186) together with Table 5. The sharpness argument is valid: the integer-step argument across 12 ranks forces at least 11 decisions of separation, leaving at most 128. Table 5 confirms that the construction attains this bound. **What I could not check:** the certificates themselves, the enumeration counts (9,550 choices), and all judge-score results. These require the archive and artifacts, which were not supplied.

## Weaknesses (priority order)

1. **The headline is largely a property of near-chance discrimination on GPQA (moderate; misleadingly emphasized rather than false).**
   - GPQA pair accuracies span 52.3–59.1% (Table 4), so pair-specific interactions are large relative to between-model gaps.
   - Where gaps are larger, freedom collapses: MMLU-Pro allows 2 winners, MATH 3, and the five-task mean allows only 2 at a 5 pp lead (Table 1).
   - In the 13! construction, the non-leading ranks are separated by one decision (0.039 pp).
   - The abstract and Fig. 1 present "every ranking" as the lead result. Readers may take away general fragility of pair-accuracy evaluation, which the paper's own §6 contradicts.
   - A per-task signal-to-noise summary in the main text would let readers see that this is task-dependent: sharp range versus uniform SD versus inter-model spread.
2. **The threat model and practical recommendation are underspecified (moderate; limited scope).**
   - PPE already releases its pairs, which is how the authors reproduce it.
   - The "two labs" scenario applies to reconstruction without pair lists, or to a maintainer choosing pairs after seeing scores. The authors explicitly have no evidence of the latter (l.565).
   - The actionable findings are buried. Per-row score matching nearly pins the winner (§5 "A stronger check"), and multiset difficulty control fixes it (§4). These deserve to be the stated recommendations.
3. **The joint-judge sign result is fragile and overstated in the introduction (moderate; insufficiently supported as written).**
   - Line 79 states "all 15 contrasts … go the other way." The safety subset reverses with 15/15 favoring Change (Table 18), and the GPQA and MATH panels show 1/15 and 3/15 favoring Change.
   - Under a softmax scoring variant, 6/15 RM-Bench contrasts favor Change (App. H, l.1240–1242).
   - The 15 contrasts share six judges and are not independent.
   - Effect sizes are tiny: SD rises from 0.152 to 0.156 pp.
   - Batched-versus-unpadded sign changes occur in 25/1,152 replays, and 12/192 for Granite (Table 16).
   - The exact design variances are mathematically correct conditional on the stored grids. However, the empirical claim that Change hurts joint judges is not robust, and no mechanism is offered.
4. **Several analysis choices were made after seeing results (minor to moderate; acknowledged).**
   - The GPQA focus followed inspection of pairwise ranges (App. A l.684–686).
   - The score constraints in §5 were added after unconstrained results (l.301–303).
   - The proxy protocol was fixed after seeing score ranges (App. D l.979–981).
   - The certificates are unaffected, but the narrative selection of the most dramatic setting should be flagged in the main text.
5. **The proxy-selection experiment is not cleanly "unrelated judges" (minor).** The held-out rule learns from the same target models on other tasks (App. D l.978–979). The 72/78 directional result versus 36/78 under permutation is actually interesting. It suggests that pair-specific responsiveness transfers across tasks. It deserves a disjoint-model variant before being interpreted as partial score access.
6. **Presentation (moderate for an ACL audience).**
   - The prose is extremely compressed, with many terse declaratives. Definitions are scattered across main text and appendices, for example the dedup rule, the right-hand tie rule and the half-credit scales.
   - §7 is only loosely connected to §§3–6 through Eq. 1. It reads as a second paper.

## Questions for the authors

1. Where does the released PPE test fall in the uniform reassignment distribution? On GPQA the released leader gap is 1.64 pp versus a uniform mean of 2.19 (SD 0.47). A randomization percentile per task would be a direct audit of the release.
2. The uniform law weights distinct assignment vectors equally (App. D l.927–929). Do the probabilities change if you instead weight legal permutations equally?
3. What mechanism produces C < 0 for joint judges? Can you report the residual inner product ⟨Ã,B̃⟩ per judge, not only for contrasts, against the position-bias rate (Table 17)? Does the sign survive the deterministic unpadded scoring path?
4. On GPQA, how many of the 13! orders remain attainable if adjacent gaps must be at least the uniform-law SD (~0.47 pp ≈ 12 decisions)?
5. What exactly should a benchmark release contain beyond PPE's current pair lists: the sampling seed and law, per-row scores, or committee difficulty?
6. For Fleisig et al. (2026) and Zheng & Yang (2026), what precisely distinguishes your intervention? I could not verify these works.

## Revision suggestions

- Lead the abstract with the existence-versus-expectation contrast. Put GPQA's near-chance regime and the cross-task collapse (Table 1) up front.
- Correct line 79 to reflect the safety reversal and the sensitivity to scoring rule. Move the App. H sensitivity results into §7.
- Promote the actionable controls into the conclusion as concrete release guidance: per-row score matching, multiset difficulty, and a recoverable sampling law.
- Add a notation and definitions box covering rows, slots, legal assignments, units and tie rules.
- Consider shortening §7 or moving it to an appendix to give §§3–6 room for exposition.

## Limitations and ethics

The limitations section is candid about finite-array scope, label validity, non-independent rows and the lack of evidence of manipulation. The dual-use concern is real but modest, since constructions require full score access and do not transfer (Table 11). Withholding optimized comparison files while releasing verification code is reasonable. Note, though, that witnesses are reconstructible locally (App. A l.721–722), so the withholding is largely symbolic. I see no human-subjects issues.

## Reproducibility

The paper describes pinned archives with SHA-256 digests, seeds (221149, 551901, 552913), a standalone NumPy/SciPy proof program, integer verifiers, judge prompts verbatim, and logit-based decision rules. No artifacts were supplied for this review, so I could not run anything. The certificate design is a strong reproducibility feature. Judge scores are acknowledged to be implementation-dependent near ties.

## Scores

- **Soundness: 4/5.** The mathematical claims and finite certificates are correct where I could check them, and the existence results are carefully distinguished from expected effects. The deduction reflects the fragile joint-judge empirical claim and the post-hoc setting choices.
- **Excitement: 3.5/5.** The framing is clean and the paired possible-versus-expected analysis is instructive for benchmark designers. However, the dramatic result is concentrated in a near-chance task, and the practical stakes under realistic threat models are modest.
- **Overall: 3.5/5 (borderline conference).** This is technically rigorous and honest work. Clearer emphasis and robustness reporting would make it a solid main-conference paper.
- **Confidence: 4/5.** I checked the derivations and arithmetic but could not verify the computational certificates or the cited 2026 works.
- **Reproducibility: 4/5.**

**Current recommendation:** borderline accept (3.5). **Potential after revision:** 4, if the framing is recalibrated, the joint-judge claim is qualified or mechanistically explained, and the release-percentile audit is added.

**Oral potential:** Fig. 1 and the "every ranking versus 10⁻⁶" contrast would make a memorable talk. The current density of the paper would need substantial distillation for an oral audience, so a poster is the more natural fit unless the exposition improves.
