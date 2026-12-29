# Review: "A Judge's Option Labels Shape Arithmetic Errors Two Generations Later"

**Core claim.** When an LLM judge chooses between two verified-correct calculations, its positional and letter bias becomes a display-position association in the supervision. A teacher passes that association to a student of another family, which then makes specific, predictable wrong computations on conflicts, and redrawing the student's display order independently of the selection removes most of the effect.

## Summary

The authors build teaching data from GSM8K ties, where two proposed expressions both reach the key. Mistral Small 24B, or another judge, picks one with the letters assigned AB or BA. A learner sees the problem plus both unlabeled expressions and is trained only on verified numerical traces of the chosen one.

- **Section 2.** A two-transition chain, Mistral → OLMo → Qwen and the reverse, shows large sign flips on 247/181/496 "hidden-answer" conflicts. Table 1 reports T = 20–42 pp on accuracy. Reshuffling only the final student's display, with all replies fixed, removes most of the effect.
- **Section 3.** A factorial MATCH/OTHER design isolates the contribution of pure pairing exchanges, R.
- **Section 4.** An identity, (2p−1)b, and a triple-product argument (App. E) show why pairwise "balance" audits can pass while the demonstrated position stays fully determined. A linear dose forecast, d·C_max, is frozen for four further judges.
- **Section 5.** A token-level credit intervention changes one label while holding total token weight fixed. App. G gives a conservation result showing that whole-reply selection necessarily changes both conditional credit and exposure.
- **Sections 6 and X.** The effect largely vanishes with free explanations. A partial analogue appears in OpenMathReasoning GenSelect lists.

## Strongest contributions

1. **Clean intervention design.** In the paired single-generation design (Sec. 3), Mistral's AB and BA choices often supply the same multiset of replies and change only the pairing. R therefore compares students with identical demonstrations per update. In the chain (Sec. 2), Linked versus Independent holds every reply, batch and denominator fixed. Few distillation papers isolate "which input received credit" this cleanly.
2. **The audit insight is correct and useful.** Section 4 and App. E show that uniform marginals and pairwise tables of judge order, letter and student order say nothing about E[JLS]. Table 37 matches the predicted first-rate (1+θd)/2 closely: Mistral is predicted at 83.8% and observed at 83.6%.
3. **The effect is invisible to aggregate metrics.** Table 2's last column shows whole-benchmark accuracy shifts of at most about 2 pp while conflict gaps reverse. This is the practically alarming part.
4. **The headline numbers are internally consistent.** I regenerated the following from the printed tables:
   - Table 35 gives gaps of 56.3 and −26.9, so T = 41.6, matching Fig. 1 and Table 1.
   - The averaged absolute effects 28.5→1.3 and 21.1→1.2 check out.
   - The twelve Independent-minus-Linked conflict accuracies have mean −0.40 and range −3.50 to +3.50.
   - The 89.4% and 23.9% tie-first rates, and the 1,104–1,296 student set sizes, follow from Table 34.
   - The R decomposition checks out from Table 14 (15.6, with Left 15.0 and Right 16.1).
   - The Table 3 forecasts equal d·C_max from forecasts.json.
   - The App. G bounds and the attainment example (A=1, E=½, D=E−R+T=1.5) hold.
   - The FIRST−LAST identity −2[d(s₁)−d(s₂)] (Eq. 6) holds.
5. **Unusually candid reporting** of chronology, screens, failed criteria, and individual fits (App. A).

## Weaknesses (priority order)

**1. Presentation seriously impedes verification (major).**
- The main text is telegraphic and leans on more than 80 appendix tables.
- Appendices H ("Numerical writing on model proposals") and J ("Utility on complete workloads") are empty headings. Section 5 and F.1 cite App. H for the operand-edit result, which actually lives in F.1/Table 45.
- App. A cites "Eq. 6" before it is defined. The main text points to Tables 35/36 as primary evidence.
- Section 2's design depends on Section 3, which "came first chronologically."
- A reader cannot easily tell which of the dozens of criteria are primary.

This is a writing problem rather than a falsity, but at ARR it materially limits assessment.

**2. The recommended audit is incomplete for the paper's own pipeline (moderate).** The Conclusion and Introduction propose counting, among ties, how often the chosen proposal appears first.
- At the second transition of Sec. 2/App. D, single-success problems are also filtered by whether the teacher reproduces the one passing trace.
- A teacher that follows the first position will pass singles disproportionately when the correct expression is first. App. R acknowledges this selection effect for its own experiment.
- In Table 34, roughly 400–490 of 768 singles are accepted per history, so this channel could be comparable in size to the tie channel. Yet the 89.4%/23.9% figures pool ties only.

This does not undermine the causal chain, since both channels originate in the judge's letters. It does mean the stated audit could miss a large part of the association. The arrays I received do not let me compute this for App. D.

**3. Sequential, post hoc design over reused test items (moderate).**
- Nearly every follow-up was specified after seeing earlier results.
- The same 247/181/496 conflicts are reused throughout. Mistral was chosen "because it had a strong effect."
- Multiplicity adjustments are local to a panel.

The headline Mistral effects are large enough to survive this. The marginal claims are fragile: OLMo-judge R (Table 13), the forecast advantage (MAE 2.58 vs 4.47 on 24 cells, calibrated on the same questions and students), the free-explanation passes, and the GenSelect "Reflect" result for OLMo (fits +23.6, −6.4, −9.5).

**4. Training variance is large and only three seeds exist (moderate).** tallies.csv shows OLMo ASDiv FIRST, correct-second accuracy of 67, 321 and 24 out of 568 across fits. The paired regime's third OLMo fit behaves differently from the others. A three-fit bootstrap has only ten fit multisets (acknowledged). Claims of transfer "in all six comparisons" should be read with that in mind.

**5. Scope and practical significance (moderate).**
- The setting is narrow: tie-enriched pools, a terse one-number-per-line format, rank-16 LoRA on two 7–8B families, and a single judge prompt.
- With free explanations, the effect falls to 0.6–4.3 pp (Sec. 6). The draft-then-box experiment shows the box largely immune.
- The GenSelect study is the only ecological bridge, and its results are mixed (Table 79).

The paper is careful in its limitations section, but the title and abstract framing ("arithmetic errors two generations later") implies broader reach than demonstrated.

**6. Framing is somewhat misleading (minor–moderate).**
- The letters only act as a lever on the judge's position bias. What the student learns is display position, as the paper itself shows (Table 4).
- "That number appears nowhere in the input" (l. 48) is literally true, but the competing expression that computes it is in the input. The paper later clarifies that "select by position then calculate" suffices (Sec. 5, App. H/F.1).
- The "two generations" result depends on the Linked display, a design choice that makes the outcome predictable once the first-generation shortcut exists.

**7. Utility framing undersells the robustness gain (minor).** Independent shuffling leaves order-averaged conflict accuracy unchanged (−0.40). From Table 35, however, worst-order conflict accuracy rises sharply. For OLMo→Qwen GSM8K under AB it goes from 24.3 to 55.6. That is the practically meaningful benefit and should be reported directly.

**Novelty (moderate confidence).** Judge position and letter bias is well documented, for example MT-Bench/LLM-as-a-judge studies and "LLMs are not fair evaluators" (2023). Option-ID selection bias in multiple-choice answering is also known (Zheng et al., ICLR 2024, "not robust multiple choice selectors"), and should be cited given the letter manipulation. Shortcut learning from position-correlated targets is expected. The novel parts are:
- the controlled demonstration that the bias survives exact answer and step verification and a second teaching transition;
- the pairing-versus-content decomposition;
- the balance-audit counterexample.

Many cited 2026 works (e.g., Magistrali 2026, Lee 2026a/b, Toshniwal 2026, Ma 2026) are outside what I can verify, so I cannot judge overlap with them.

## Questions for the authors

1. In App. D's second transition, what fraction of retained single-success examples have the correct proposal first, by history (AB/BA) and display rule? Does the Linked–Independent reduction differ between ties and singles if you restrict the student's training to one or the other?
2. Can you report worst-order accuracy on conflicts for Linked versus Independent in Table 1?
3. For the forecast (Sec. 4), how does d·C_max perform when C_max is calibrated on a disjoint question set, or with leave-one-dataset-out calibration?
4. Section 3 uses Mistral's 541 exchanges. What fraction of Mistral's AB choices are genuinely unforced? Table 8 reports 100% unforced, but 136 exact ties under BA, resolved by hash. Does R change if hash-resolved ties are excluded?
5. Where is the content intended for Appendices H and J?

## Suggested revisions

- Restructure around three primary claims, each with a single pre-declared criterion: (i) transmission and its removal by an independent shuffle; (ii) pairing alone suffices (R); (iii) pairwise audits are insufficient. Move the token-credit and loss-accounting material to a clearly secondary section or a companion paper.
- Fix the broken appendices and cross-references. Make the main text self-contained for the headline result.
- Extend the audit recommendation to all retained examples whose acceptance can depend on the teacher's position preference, not only ties.
- Retitle or reframe around position. For example: a judge's letter bias, through position, shapes the errors of downstream students.
- Report worst-order accuracy and a per-fit forest plot for the Section 2 headline.

## Limitations and ethics

The limitations section is accurate and appropriately cautious. There are no ethical concerns beyond standard dataset licensing. AI assistance with code and writing is disclosed. The masked "semantic audit" is performed by an author-side AI and is described honestly as non-certifying.

## Reproducibility

I inspected the supplement statically; I could not run anything.

- `evaluate.py` and `tallies.csv` reconstruct contrasts from binary grades. My hand checks match the paper:
  - one-o37-asdiv, fit 1: C_num 840/1136 = 73.9%;
  - pooled F1/F2/L1/L2 = 97.9/24.2/28.3/97.2;
  - Align 291, Both 260;
  - path-o37-gsm: C = 36.5, W = 25.6.
- Drivers exist to regenerate the one-operation and relay experiments from public data and pinned model revisions.
- Raw generations, prompts and item identities are withheld, and rows are permuted. Grading and parsing therefore require trust in the authors' measurements, and bootstrap endpoints will differ slightly.
- Full replication requires substantial GPU time.

## Most decisive check from the text

The decisive check is whether the Linked–Independent reduction holds with replies, batches and denominators fixed within history (Sec. 2 design, Table 1, Table 35 levels). Everything I could recompute is consistent. The design rules out content changes as the explanation for the reduction. The remaining alternative is selection of single-success examples by filtering (Weakness 2), which would alter the audit recommendation but not the causal claim.

## Scores

- **Soundness: 3.5.** Core controlled comparisons and math are correct and well supported. Post hoc design, three seeds, and the incomplete audit channel weaken secondary claims.
- **Excitement: 3.0.** A clean, practically relevant demonstration for synthetic-data pipelines. The mechanism is largely what shortcut learning predicts, and the effect largely disappears with free explanations.
- **Overall: 3.0 (Findings) currently.** Potential after a substantial rewrite and the singles audit: **3.5–4.0**.
- **Confidence: 4.**
- **Reproducibility: 4.** Analysis-level reproduction is strong; generation-level reproduction requires withheld data or heavy compute.

**Oral potential.** It is low in current form because the narrative is hard to follow. A rewritten version centered on "balanced logs can hide a fully determined association, and one independent shuffle fixes it" could make a crisp, memorable talk.
