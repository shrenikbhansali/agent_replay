# Review: *Same Expected Scores, Different Winners: How Dependence Changes Model Rankings*

**Core claim.** On a fixed benchmark table, fixing each row's distribution over legal pairings (here, uniform) fixes every model's expected score but leaves the probability of strict first place almost unconstrained. On PPE's GPQA pair-accuracy panel this probability ranges from about 1.4×10⁻⁶ under independent rows to a certified maximum of 83.69% for the runner-up.

## Summary

The paper takes PPE's scalar reward-model "pair accuracy" files (512 GPQA rows, five correct–incorrect comparisons per row). It defines a reference support: incorrect occurrences are permuted within displayed side, preserving pair multiplicities. It then studies the Fréchet class of joint laws with uniform row marginals. The main results are:

- **Exact baseline.** Exact convolution gives the independent-rows probability of strict first.
- **Within-prompt coordination.** Coordinating rows within a prompt cannot help much (≤0.0316%).
- **One-coin rule.** A single coin that uses the runner-up's own grades gives 65.006%.
- **Sharp maximum.** A Markov-type dual bound (Eq. 2) against the leader alone, plus explicit witness schedules, certifies p* = 2,062,481/2,464,560.
- **Prevention.** Section 6 bounds failure under t-wise row independence and proposes a single-file acceptance-band check.
- **Extensions.** Further sections cover other tasks, six forced-choice LLM judges, added models, RM-Bench, and many appendix studies (renewal feedback, two-pass designs, rescoring).

## Strongest contributions

1. **Certified, checkable claims.** The sharp maximum is proved with a valid, simple certificate. I recomputed the arithmetic:
   - 7,560 × 326 = 2,464,560.
   - 12,653×121 + 12,654×42 = 2,062,481, and 42/2,464,560 = 1/58,680, matching the `gpqa_10_1.json` mass.
   - Mean consistency: p*·1 + (1−p*)·L = −424,409/7,560 ≈ −56.14 decisions gives L ≈ −349.2 decisions (13.64 pp), as reported.

   The equality argument behind "every optimum wins by exactly one decision and loses by ≥325" is correct. Markov equality forces Σ(X_i−c_i)₊ ∈ {0, k−Σc} almost surely, with the top value occurring exactly on wins.
2. **Clean worked example.** The three-question example is correct and instructive. The four strings are pairwise independent, B wins with probability 3/4, and the bound in App. B.1 shows this is optimal.
3. **Careful separation of what is claimed.** The paper consistently distinguishes:
   - existence results (App. F) from probabilities under stated laws;
   - upper bounds from attainment;
   - single-rival from simultaneous events.

   It also uses no independence across rivals (max/union brackets).
4. **Exceptional reproducibility design.** The supplement pins input hashes and ships optimizer-free verifiers. It includes negative tests and an independent re-derivation path (`public_gpqa.py` + `second_probability.py`).
5. **Honest scoping.** The paper discloses post-hoc GPQA selection, p = 2/3 chosen after seeing the maximum, null panels, and judge fragility.

## Weaknesses (priority order)

**W1. The threat model and practical significance are underspecified (major; significance, not correctness).**
- The scenario requires an evaluator whose row marginals are audited but whose joint law is not, and for whom "probability over tests" is meaningful.
- For a single released file, App. F already shows a score-aware evaluator can realize any of the 13! orders directly. The incremental risk of coupling is therefore *deniability* under per-row audits.
- That is a legitimate point, but the paper should name concrete settings where per-row counts are the audited object, such as multi-lab shared shuffles or answer-order randomization audits.
- The most realistic manipulation, selecting among independently drawn seeds, is not analysed as such. The Section 6 band check partially covers it, and this connection should be made explicit.

**W2. Novelty lies in the application, not the mathematics (moderate).**
- Eq. 2 is the standard stop-loss/Markov dual for tail probabilities of sums with fixed marginals.
- Convex-order maximality of comonotone sums, Cantelli, and k-wise moment bounds are classical.
- From memory, I believe dual bounds of this type appear in the risk-aggregation literature (worst-case VaR, e.g. Embrechts–Puccetti, and Wang and coauthors), but I am not certain of the exact precedents.
- The contribution is a careful quantification on a real NLP benchmark. The text should say so plainly rather than read as a new probabilistic result.
- The finding that the single-rival bound is tight on GPQA also means the "thirteen-model" framing adds little there. Only IFEval (App. B.2, D) shows a genuinely multi-rival effect.

**W3. The "almost never" baseline depends on a narrow, author-defined reference law (moderate; claim of limited scope, somewhat misleadingly emphasized).**
- The 1.4×10⁻⁶ figure conditions on fixed response occurrences, sides and multiplicities, and permutes only opponents.
- App. P resamples slots, a design closer to how PPE plausibly drew pairs. Under it, the GPQA leader disagrees with the full-slot ranking in about 0.4% of draws, and on IFEval in about 60%.
- The headline contrast between 10⁻⁶ and 65% is therefore partly a product of conditioning. The abstract and Fig. 1 should state the reference law up front.
- GPQA was also chosen after inspecting score ranges. The one-coin rule fails (<0.01%) on 6 of 10 panels (Table 2).

**W4. Preventive recommendations are less actionable than the abstract suggests (moderate).**
- A lab able to implement a committed 4-wise-independent polynomial sampler can equally implement full independence with a committed seed.
- The paper itself notes (App. C) that transcripts cannot exclude coefficient selection.
- The band check requires every model's grade on every legal alternative, at which point exact means are available (also acknowledged in App. C).
- The most useful prescription is the simplest one: rank by averages over all legal displays. The 98% guarantee should be framed as a property of a procedure class, not a remedy against the manipulation studied.

**W5. Presentation and scope (moderate).**
- The main text is extremely compressed and the appendices run to 34 pages, many on tangential questions (N–V: renewal feedback, two-pass designs, Phi-4/Gemma selection).
- Key definitions, such as legal pairings, need a small worked figure.
- Table 2's "Coin/Any" columns and Table 5's last two columns, which switch designated model, are hard to parse.
- Several appendices read as separate papers and dilute the main message.

**W6. LLM-judge results are fragile (minor for the core claims).**
- The 59.69% one-coin result drops to 0.30% under a rubric change.
- 2,689 displays change under a numerical reimplementation.
- Gemma emits A/B on only 13% of GPQA displays.
- These are reported honestly but should be scoped as illustrative, not as evidence about judges generally.

**W7. Minor wording.**
- "On tails … cannot beat it" (§3): Table 5 shows "> .99999". The width of the App. B interval (~9×10⁻¹⁴ ≈ (2/3)·1.34×10⁻¹³) is consistent with zero tails contribution. State whether this is a support fact, i.e. the maximum tails total is below 1.
- "We prove that the maximum over all joint distributions…" should add "with these row marginals on this support."

## Questions for the authors

1. Which concrete evaluation setting audits per-row marginals but not the joint law? Can you cite or describe one?
2. Can you report p*, or the one-coin result, under a reference law that also resamples which response occurrences appear, closer to PPE's generator?
3. Under seed selection among N independent files, how large must N be on each panel? Does the band check provably catch every winning file on GPQA? Table 9 suggests it does.
4. A score-blind, lexicographic common quantile makes Athene first with probability one (§3). How sensitive is this to slot ordering and task? It suggests even grade-blind coupling choices matter.
5. Is there a structural reason Eq. 2 against the leader alone is tight for all 12 GPQA nonleaders but not on IFEval?
6. What threat does t-wise independence address that a committed full-independence sampler does not?

## Suggested revisions

- Lead with an explicit threat model and position the work against the Fréchet/dependence-uncertainty literature.
- State the reference law in the abstract and in Fig. 1.
- Move N–V (or most of it) to separate work. Use the space for a worked figure of legal pairings, the equality argument, and the IFEval multi-rival case.
- Report the App. P comparison next to Table 1.
- Reframe Section 6 around "average over all legal displays when possible." Present the band check as an audit tool for score-holding third parties.

## Limitations and ethics

- **Limitations.** The Limitations section is candid: fixed panels, exploratory selection, and the joint-judge protocol. It should add the reference-law dependence from W3.
- **Dual use.** The dual-use risk (constructing misleading tests) is real but modest given that App. F-style existence results are elementary. Mitigation discussion is adequate.
- **AI assistance.** Extensive AI assistance (ideas, proofs, code, drafting) is disclosed. The certificate-based design appropriately reduces reliance on trusting generated proofs.
- **Citations.** I could not verify several 2026 citations and model cards.

## Reproducibility

- **What I did.** Static inspection only; I executed nothing.
- **Public scalar path.** The scalar GPQA results are reconstructible from public PPE files with optimizer-free verifiers. Consistency checks I made:
  - tie-to-right scoring in `ppe.choices`/`audit_gpqa.prepare`;
  - `second_probability.split` weights summing to 1/n per option;
  - `cut_bound`/`check_masses` implementing exactly the stated certificate.
- **What I could not check.** The packet omits the full quota arrays (`winners/*.json` excerpts give only first rows) and all `scope.zip` numeric arrays, so I could not recompute schedules.
- **Joint-judge results.** These require private grids or new inference. `audit_joint.py` itself states that block aggregates cannot establish row-level existence.
- **Most decisive check from the text.** The p* certificate arithmetic and the conditional-loss mean, both of which pass. The decisive computational check would be running `verify_winner.py` on `gpqa_10_1.json`, which I did not do.

## Scores

| Criterion | Score | Justification |
|---|---|---|
| Soundness | 4.0 | Mathematical claims and certificates appear correct, and the checked arithmetic is consistent. Deductions are for interpretive framing (W1, W3), not errors. |
| Excitement | 3.0 | A vivid, cleanly certified demonstration that marginals do not determine winners, but built from standard tools, with unclear practical stakes and an effect concentrated in 2–4 of 10 panels. |
| Overall | 3.0 (Findings) | Potential after revision: 3.5, with a sharp threat model, the reference-law comparison foregrounded, and focused scope. |
| Confidence | 4 | |
| Reproducibility | 4 | Public scalar results are fully verifiable in principle. Judge results rest on private grids. |

**Oral presentation potential.** The three-question example and the "wins by one, loses by 325" structure make a memorable talk hook. The density and narrow practical stakes make a poster the better fit in the current form.
