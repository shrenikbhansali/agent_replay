# Editorial report: reward-model evaluation manuscripts A–I and X

## 1. Verdict

**Submit unchanged: I.** It is the most careful version. Relative to H it fixes two overclaims, explains why different pair summaries pick different judges, and moves an exploratory, post hoc contrast out of the main text. Each of its headline numbers is tied to a stated disclosure.

**Submit with editorial freedom: a tightened I.** Keep I's theory, its certification method and its empirical evidence. Restore the focus and opening example of E. Cut the opponent-rematching story to a single calibration paragraph. Do not return to A–C, do not merge B or X, and do not write a different paper. The project's durable result is an impossibility theorem with a constructive remedy. Its empirical stakes are modest, and the paper should say so on page 1.

**Availability.** All ten manuscripts appear complete, including references and appendices. I found no truncation. A has a duplicated introductory passage: "There are three distinct questions…" is followed by "We ask three questions…". This is an editing artifact, not a missing section.

**What could and could not be checked.** I could check arithmetic and proof sketches in the text. Examples:
- I §4.1: 2F₃₁ − F₃₀ = F₃₂ + (x₂ − x₃)/496 is correct. So are the error budget of 171/3100 pp and the guaranteed leads of 0.256 pp and 0.579 pp.
- 128/2560 = 5%.
- The weighting example in I §5.1: 256/31 ≈ 8.3.

I could not check certificates, solver outputs, archive reconstructions, the cited 2026 preprints whose tables are audited, or any number that depends on running the supplements. None of those were available.

## 2. Chronological comparison

Ratings are retrospective and comparative, on the ARR scale.

| Ver. | Rating | Strength | Weakness | Introduced or unique here |
|---|---|---|---|---|
| **A** "Every Ranking…" (non-ACL format, no LLM disclosure) | 3.0 | One legal rematching of PPE-GPQA realizes every one of the 13! orders with a sharp 5 pp lead. Integer certificates are given. | Adversarial with full score access. Its own 1.4×10⁻⁶ uniform-overtake probability undercuts the stakes. Duplicated introduction. | §5: with all 13 scalar scores fixed, all 720 orders of six LLM judges remain possible (4.47 / 0.65 pp, sharp). §7: Mirror/Independent/Change design; the prediction for joint judges failed on all 15 contrasts. |
| **B** "Same Expected Scores, Different Winners" | 3.0 | Clean dependence result. Row marginals are fixed, one shared coin gives 65%, and the exact maximum is 83.69% with attaining files. Every win is by one decision; every loss is by at least 325. | Designated-model stress test. The rule succeeds on 4 of 10 panels. Main text is thin and the appendix runs about 42 pages. | §6: independence of every 4 rows keeps the leader first with probability >98% on 9/10 panels, plus a single-file acceptance-band check. App. N/O: one-bit renewal with sign bound 0 ≤ S ≤ 2L. App. V: rescoring keeps only 13/720 orders. |
| **X** "Uniform Shuffles…" (branch) | 3.0 standalone | New inference over 221,064 displays × 10 models. An exact, grade-free binomial test from two fresh shuffles detects the sampler 99.94% of the time on MMLU-B (4.69% with an outside model). | Contrived threat: one shared coin, a designated target, all permutations enumerated. Block coins up to 512 questions never yield a majority. | Proposition 1: unflagged victories vanish under frequency-monotone samplers. Explicit counterexample with tied frequencies. Tie-resolution guarantees for OpenBookQA and ARC-C. |
| **C** "Every Ranking…" (ACL format) | 3.0 | Same constructions as A plus decision consequences. On IFEval, two random tests choose different winners 25.59% of the time and differ on 6.91% of held-out rows, yet averaging gains only 0.32 pp. | Eleven sections in eight pages. Still built on score-aware constructions. | §9 / Table 3: the MBPP+ peak-versus-fresh budget ranking fully reverses among four models (subgroup chosen retrospectively). App. K: rescoring robustness. |
| **D** "What Every Pairwise Leaderboard Leaves Out" | 3.5 | Theorem 1: exhaustive balanced pair totals identify exactly aC(y) + b([y]), so among best-of-K only F₁ and F₂. Prespecified selection trial. | Practitioner payoff rests on null results. Reporting advice is brief. | Theorem 2: sharp range of full-list winners (later dropped). Prespecified Early-SH minus Pair-SH: −0.255, −0.436, −0.106 pp. |
| **E** "What Can a Reward Model Leaderboard Certify About Best-of-K?" | 3.5 | Most focused framing: optimal recovery, minimax column designs, reader certificates. | Opening example is synthetic. No real-benchmark hook until §4. | Theorem 3: 11 columns at T=64 and 10 at T=32 for 0.05 pp, with unique grids. Audit of a published table: 246/247 omitted winners settled. Masked test: designed grid certifies 28/29 decisions versus 20. |
| **F** "Should a Judge See More Answers?" | 2.5 | Honest prospective tests on new archives. Sharp pair-balance theorem, R ≤ ¼(1 − 1/J). | Different paper. The primary prediction failed (the historical leader beats S). The evidence interaction may be lexical, since first-match does as well. | Menu reversal: expanding a random four gives +6.37, expanding the historical leaders gives −8.98. Natural Questions passage interaction +13.57, RAGTruth +12.11. |
| **G** "Every Reward Model Ranking from the Same Answers, Twice" | 3.5 | Joins the GPQA story to certification. Two completions match every tested score and all 208 rounded F₁–F₁₆ cells, yet give opposite winners at 32 by 2.25 pp. | Abstract says "any ranking … can coexist with any ranking" without the qualifiers. Opaque title. | Result 1 (independent pair and deployment orders). Prospective WMT22 replication, which failed. |
| **H** "Which Reward Model Wins at 32?" | 3.5 | Concrete hook: three late columns (29, 30, 31) certify Athene at 32 by at least 0.579 pp. | "Fixes every calibration plot" and "prompt uncertainty usually dominated" are overclaims. The exploratory 3.22 pp contrast is in the main text and Figure 2C. | §4.1 three-column certificate. First statement that the pair leader also wins at 32 on all five PPE tasks. |
| **I** "Which Reward Model Wins at 32?" | 4.0 | Most careful wording. Two-column remainder bound, then the three-column refinement. Calibration claim limited to pooled-within-group. | Dense. Opponent-rematching material still crowds the certification thread. | §5.1: why F₂, AUC and PPE's five pairs weight rows differently. §6.1: Abdaljalil Observed versus Predicted columns disagree at K=4, and the residual ambiguity at K=3 is sized (28.525 vs 28.592). Call-cap table moved to App. M. |

**Tiers as written**
- Tier 1: I > H.
- Tier 2: E ≈ G > D.
- Tier 3: C > A ≈ B.
- Tier 4: F.
- X is assessed separately at 3.0.

**Hardest comparison: I versus E.** E is the cleaner paper: one question, one framework, almost no digressions. I adds three things E lacks:
- a real-benchmark ambiguity (the GPQA completions);
- a worked real certificate (the 30/31 columns);
- an honest census with negative results (the pair winner transfers on all five PPE tasks; 525 of 589 judge pairs never cross; the WMT replication fails).

These raise credibility and practitioner relevance more than the added density costs. I prefer I. The best paper combines E's focus with I's evidence.

**H versus I** differ only in body edits; the appendices are essentially identical except App. M. Every change in I is a correction or a demotion. None of its new claims is stronger.

**Alternative X.** X is the best-executed empirical branch: new real model outputs, preregistration-style thresholds, failures reported, and an exact test any reader can run. Its scientific question differs, though. It concerns dependence across questions under option shuffling, not what pair or summary reports certify. It shares only B's coupling idea. It should not be merged into the submission. As its own paper it is Findings-level, limited by an implausible threat model. Its most transferable piece is the two-recheck test.

## 3. The trajectory

**A → B (different, not stronger).** A's finding is about possibility: score-aware rematching permits any order. Its own probability calculation then shows that random rematching almost never changes the winner (1.4×10⁻⁶). B responded by asking whether dependence alone, with every row's marginal fixed, can change winners. The mathematics improved: the 83.69% maximum is sharp and its structure is striking. The practical stakes did not improve, because the construction still requires a designated model and its grades. B's best practical idea was the 4-wise-independence guarantee and the file acceptance bands. That idea disappeared afterward.

**B → X (branch).** X moved the same idea to MMLU option shuffling with new inference and added a detector. This was a reasonable side project, but it did not address the main paper's weakness.

**A → C (stronger stakes, weaker clarity).** C asked what a different winner costs downstream. The IFEval lottery is a real-model result: 25.59% winner switches, 6.91% of rows change, mean change 0.32 pp. It is the first place where decisions on deployment-like selection are measured. The cost was cramming.

**C → D (the justified turn).** D's identification theorem changed the question from "can opponents be gamed?" to "what can any pair report reveal about best-of-K?" That is a universal statement, not a property of one archive. The turn was well motivated by C's §9 observation that pair and selection targets reward different distinctions. D also ran the project's most consequential prespecified test. Early-stopped direct evaluation did not beat pair evaluation on College, GSM or RB2, and the upper interval endpoints are all below +0.22 pp.

**D → E (stronger).** Since collecting selection data directly did not pay, E asked what a reader of short tables can certify. This added optimal-recovery theory, exact minimax column designs, an audit of published tables and a masked prospective test. Credibility improved through locked decisions on new panels. The negative finding is reported plainly: interpolation already picked correctly.

**E → F (weaker, and a detour).** F changed topic to menu expansion with new archives. Its primary prediction failed, and its most striking interaction is plausibly explained by lexical matching against the passage, which is F's own control. It contains one sharp theorem but does not advance the certification thread. The evidence did not justify this pivot; G's return to E's line confirms it.

**F → G → H → I (consolidation).** G combined E's framework with the GPQA material. H added the late-column hook. I corrected wording and reweighted the main text toward claims that hold up.

**Separating dimensions**
- *Scientific contribution* peaked at D and E (Theorems 1 and 3) and has been stable since.
- *Experimental credibility* rose with D's prespecified trial and E's masked test. It was highest in I, which reports the WMT failure, the GaoKao prediction miss and the alphabetical-fallback loss of 7.79 pp.
- *Practitioner stakes* were highest in C (decision lottery) and in I's honest census, and lowest in B and X.
- *Clarity* was best in E and worst in B and C.
- *Oral potential* is limited throughout, discussed in §4 below.

**Strongest single contribution.** Theorem 1 (D onward). Even knowing which matching produced every pooled total, a reader can recover a row's grades only up to rotation. Only rank-affine statistics survive, so F₁ and F₂ are the only identified best-of-K accuracies. The rest of the paper follows from it: the GPQA completions instantiate it, and the certification LP is its constructive counterpart.

**Most consequential negative result.** D's prespecified null for direct early-stopped evaluation (gains of −0.255, −0.436 and −0.106 pp). Together with the census and masked-test findings, it establishes that on available archives the information gap rarely changes a decision. This caps the paper's practical claim and should frame it.

**Overclaims and correctness issues**
- H: "fixes every calibration plot". The disclosure pools scores within pass-count groups, and per-question calibration can change. Corrected in I.
- H: "prompt uncertainty usually dominated". The comparison concerns per-judge accuracy half-widths, not winner gaps. Corrected in I, which says the relative size for winner gaps "remains open".
- G: "any ranking … can coexist" omits that one side uses real scores under rematching and the other uses hypothetical score exchanges. I adds "This counts possibilities."
- A's "every ranking of six further judges" is not robust. B App. V and C App. K later show that only 13/720 complete orders survive a numerical rescoring under the lead-protecting design, and 4 survive an instruction change. A never discloses this fragility, and later versions dropped the result rather than qualifying it.
- A possible reader trap in H and I: the text says AUC picks the same winner at 32 on PPE, while Table 3 lists an AUC loss of 0.61 on IFEval. These measure different things: the table reports the largest loss over all budgets 2–T, not at 32. A footnote should say so.
- The 246/247 audit depends on interpreting another paper's "Predicted" columns and a reported median tie frequency. That interpretation cannot be verified from these manuscripts.

**Ideas and controls that disappeared**
- The Mirror/Change second-pass rule (A, C), including its honest failed prediction.
- The difficulty controls Row, Set and Pos. Matching the multiset of committee difficulty fixed the winner on every task.
- Frozen-test transfer to three new Skywork V2 models: no original winner survived.
- B's 4-wise-independence guarantee and acceptance bands.
- The rescoring caveat.
- D's Theorem 2.

The first three bear on the abandoned rematching thread and can stay out. The rescoring caveat matters only if LLM-judge claims return, which they should not. The independence guarantee is worth one sentence in related or future work.

**Real models versus hypothetical scores**
- *Real:* the PPE rematching orders (actual scores, score-aware selection of opponents); the 1.4×10⁻⁶ probability; the IFEval selection lottery; the census; the masked tests; the 30/31 certificate; the D and F trials.
- *Hypothetical:* the GPQA completions and every "any order at 32" claim (score exchanges on unused slots); the College Math and GSM sparse edits; E's four-question Figure 1.

These must not be conflated. The 25.59% switching rate concerns a change of opponents under the pair metric. The 2.25 pp ambiguity concerns missing best-of-K columns. They are different interventions on different outcomes.

## 4. Proposed eight-page paper

**Title:** *What Can a Reward Model Leaderboard Certify About Best-of-K?* (E's title, which states the question).

**One-sentence claim:** Even complete equal-exposure pair totals identify only best-of-1 and best-of-2 accuracy, but a reader can certify, bound or abstain on a best-of-K choice from a few printed columns; on the archives we examine, such certificates rarely change the choice that simple interpolation already makes.

**Abstract (about 150 words):**
> Reward-model leaderboards report pairwise accuracy or selection accuracy at a few pool sizes, while users choose a judge for their own budget. We characterize what equal-exposure pair totals reveal about selection, even given every balanced matching: they determine exactly the rank-affine functions of ranked grades, hence only best-of-one and best-of-two accuracy. On GPQA from Preference Proxy Evaluations, two hypothetical score completions match every tested score and all sixteen early selection accuracies to two decimals, yet give opposite winners at 32 by 2.25 points. Two later columns certify the archived winner. We give a linear-programming certificate that proves, bounds or abstains on a choice from any short table, and prove exact minimax column designs. The certificate settles 246 of 247 omitted winners in one published table and 22 of 900 signs in another. In masked tests, designed grids certify more decisions, but interpolation already chose correctly, and a translation replication failed.

**Page plan**
1. Introduction with the GPQA Figure 1 and the 30/31 certificate as hook (I §1, §4.1), with the census outcome stated up front (0.9 page).
2. Setup and Theorem 1, the four-answer example and the circular intuition (I §3, 1.4 pages).
3. The GPQA 16-column completions (I §2.2, end) and the 30/31 then 29–31 certificates (0.9 page).
4. Reading a table: interval LP, ρⱼ, abstention, and the sampling-error caveat (I §4.2, 0.8 page).
5. Which columns to print: Theorems 2 and 3, Table 1 (0.7 page).
6. Published tables, including I's new Observed-versus-Predicted remark (0.7 page).
7. Masked tests: MATH success, WMT failure, interpolation result, alphabetical-fallback loss (0.8 page).
8. Census: the pair winner wins at 32 on all five PPE tasks; 525/589 pairs never cross; no reversal clears the prompt bootstrap band; I's IFEval weighting example. Plus D's prespecified null in one sentence (0.6 page).
9. Related work and conclusion (0.5 page).

**Import**
- I: overall text and corrected wording.
- E: framing and title; E §2.1's sparse College edits as a single sentence pointing to the appendix.
- D: the prespecified direct-evaluation null.
- C: optionally one sentence on the IFEval opponent lottery, labeled as a different intervention.

**Move to appendix**
- Result 1's 13! rematching and its 5.11 pp all-orders certificate.
- Appendix B's balanced construction.
- The monotone envelopes.
- The call-cap table.
- The proof of the ordering lemma.

**Cut entirely**
- F's menu and evidence study.
- B's coupling maxima and renewal analysis.
- X.
- The six LLM judges and their 720-order result.
- Mirror/Change.
- The MBPP+ budget-travel subgroup.
- The difficulty controls.

**Strongest objection to this recommendation.** By the paper's own census, the problem rarely bites. Pair leaders transfer, interpolation chooses correctly, and the WMT replication failed. A reviewer may call it a rigorous answer to a non-problem whose main real-world payoff depends on one external preprint's table. *Why I still prefer it:* it is the only version whose central claim is universal (Theorem 1), constructive (certificates and designs) and honestly calibrated by prospective failures. The other options have weaker stakes or are unfinished: A–C rely on adversarial score access, B and X on designated-model couplings, and F on a different, failed program. A certification tool is most useful exactly when it says a choice is already safe.

**Unresolved limitations that cannot be closed with existing evidence**
- Only four masked panels, all easy.
- No case where certification overturned interpolation.
- How prompt uncertainty compares with winner gaps is still open.
- No independent replication of the published-table interpretation.

**Oral or award case.** No. The theory is clean, but the empirical record shows small decision consequences and one failed replication.
- Blind standalone recommendation for I as written: 3.5 (borderline conference).
- For the tightened version: 3.5–4.0, likely a solid conference paper.
- Oral potential is weak.
- There is no award case on this evidence.
