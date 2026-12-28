# Follow-up: "One Token of Training Credit Can Decide When a Model Copies the Wrong Program"

My recommendation on the frozen draft is unchanged: Soundness 4, Excitement 3, Overall 3.5. Nothing below gives that draft credit for results that appear only in the reply.

## 1. Status of my objections

**Resolved (as described; I have not seen revised text)**
- **Table 16 vs. Table 9 ratio (Q6).** I verified this.
  - The three SQL fits give 45,480/1,456 = 31.236, 45,654/1,460 = 31.270 and 45,542/1,456 = 31.279.
  - Their mean is 31.262, so 31.3 is the three-fit average and 31.2 is fit 1.
- **Non-copy exchange rates (Q4).** The figure of 276/299 matches App. H.
  - Given the 357 total exchanges at *j*+1, the reported 27/299 implies 330/6,703 (4.9%) among double exact copies, against 9.0% outside them.
  - The *j* vs. *j*+1 gap survives where copying is imperfect, though the post hoc restriction limits its weight.
- **Abstract framing (Weaknesses 2–3).** The *j*+1 comparison is dropped, and the abstract now leads with 1,034/5,742 conditioned on one-passer conflicts.

**Partly resolved**
- **§7 utility (Weakness 4, Q3).** Part of my question was mistaken. Lines 375–378 already state that §7 uses every training problem with a pass; the subsampling applies only to the token study. The three-seed figures (4/6 panels pass the joint criterion; none beats Draw) are honest, but I cannot check them without tables.
- **Code (Q5).** Mask-logic checks are useful, but they are not a training release.

**Unresolved and pending:** the gradient/loss shares, sampled decoding, readability, and the fact that writers underperform a fixed-proposer baseline.

**Reconsidering Weakness 1.** I underweighted App. E.
- Across ρ, the weighted target totals at every position are fixed, yet the program effect reverses sign on all six panels (Table 25), crossing near ρ = 3/4 (Table 27).
- A pure "credit goes where the loss is" account does not predict this reversal.
- The surviving rival is the deflationary form of the authors' own account: the model fits a conditional pointer at the branching prefix and then copies.
- The gradient-share analysis therefore bears on whether the OPPOSED result is *surprising*, not on whether the mechanism exists.

**Strongest remaining reason to decline an oral or award nomination: relevance.**
- The effect is shown only under an imposed, slot-consistent tie convention, in writers that are biased selectors weaker than returning one proposer.
- The one naturally collected policy (GenSelect) yields a null, with a seed reversing sign.
- That null deserves main-text placement. It is evidence about scope, not a footnote.

## 2. Strongest honest claim now

**One sentence:** When ties between correct programs are broken by a convention correlated with display position, loss credit at the single token where the programs first diverge (0.3–1.8% of supervised tokens) sets which slot a fine-tuned aggregator copies on new problems, even against 30–110 opposing continuation tokens, and it produces opposite errors on problems both writers solve alone in 18% of joint opportunities.

**One slide:**
1. The matched-marginal four-row design.
2. Figure 2, with FIRST, NEXT and LATER isolated and OPPOSED competing.
3. The App. E ρ sweep, where a predicted crossover is met.
4. A footer giving the per-fit incidence and the real-collector null.

**What to lead with:** OPPOSED plus the ρ crossover. Promote App. E into the main text.

**What to move to the appendix:** reduce §5 to a one-sentence commitment check, and move the larger-writer paragraph and one-seed Table 5 out of the main text.

**Overstatements to correct:**
- **l.054–055, "largely removes the effect."** Write "reduces to ≤5 pp," and note that APPS·OLMo NEXT [1.0, 6.0] and the LATER coefficient [1.17, 7.29] exclude zero.
- **Intro l.033–036.** This presents the paired error as typical; it occurs in 18% of joint opportunities.
- **Conclusion l.455–458.** The audit advice should specify auditing for *slot-correlated* tie-breaking.
- **l.400–402.** Replace "all six" point estimates with the criterion outcome.

## 3. Required changes vs. advocacy

**Required for a defensible main-conference paper:**
- the framing fixes above;
- three-seed §7 results with the prespecified criterion in the main text;
- the GenSelect null in the main text and in Limitations;
- descriptive per-position loss and F−L gradient shares;
- a glossary;
- released mask checks, plus per-item records on public benchmarks, or a stated reason for withholding them.

**Experiments that could move me to advocate, in rank order:**

**1. Real-collector dose-response.**
- *Data:* the OpenMathReasoning lists. First measure, before fitting, the association between the original chosen derivation and display slot at the first ambiguous token.
- *Intervention:* inject a controlled association (50/65/80/100%) into the same lists, holding the strings fixed.
- *Prediction:* the theory predicts C rises monotonically with association.
- *Decision:* a monotone increase with a positive lower bound at 80% for both families. If the natural association is near zero, the null was predicted, and the claim becomes "harm requires slot-correlated conventions; here is the audit."
- *Failure:* if the association is substantial but C stays null, or C is flat in the dose-response, the lab result does not transfer, and the paper should narrow to a controlled-sensitivity study.

**2. Gradient share plus a matched-late control.** This answers the authors' question about which quantity an explanation should predict. It should predict held-out C across arms from training-time quantities measured before outcomes.
- *Data:* replay the matched distribution and report the F−L gradient-norm share at *j* versus later positions, at initialization and late in training.
- *Control (MATCHED-LATE):* within ties, choose a non-branching later token *k* (for example, a literal or identifier) whose F−L gradient norm at initialization matches that at *j*, and place the slot preference only there.
- *Predictions:* a loss-magnitude account predicts C_MATCHED ≈ C_FIRST. The branching account predicts C_MATCHED is in the NEXT range.
- *Decision:* C_FIRST − C_MATCHED has a positive adjusted lower bound in at least 5/6 panels.
- *Failure:* if C_MATCHED ≥ C_FIRST/2, the "decision" framing should be replaced by "gradient concentration." Separately, if the *j* share at initialization is already dominant (say above 0.8), call OPPOSED expected rather than surprising.

**3. Sampled decoding (T = 0.7, k = 8 per presentation).**
- *Outcome:* the expected paired-error probability per problem, computed from per-sample pass rates. Report completion rates in both arms and count non-completions as failures.
- *Prediction:* FIRST changes the conditional target at *j*, so it should retain a substantial C. §6 predicts attenuation toward the Mix column (Table 29).
- *Decision:* C_FIRST keeps at least half its greedy value with a positive lower bound in at least 5/6 panels, while the §6 heading effect drops markedly.
- *Failure:* if FIRST collapses, the phenomenon is a greedy argmax artifact, and the claims should narrow to greedy deployment.

**Low value for this submission:**
- *The four-heading experiment.* It is incremental over §6 and App. E, adds complexity, and already fails on OLMo APPS.
- *The repair/combination and intermediate-fact tests.* These are a different paper, and a null in them would not bear on the submitted claim.
- *Larger models or more benchmarks.*

Narrowing the relevance claim and releasing checkable artifacts would do more for this paper than any new domain.

## 4. Why it may be less than it looks, and the ceiling

**Novelty.** The result may be a direct consequence of maximum-likelihood fitting of conditional next-token laws plus greedy decoding in a copy-dominated aggregator. The paper's own Eq. 1 and Eq. 4 essentially predict it. Its neighbours are judge position bias and the critical- or forking-token literature; my recollection of the latter is uncertain.

**Usefulness and generality.** The GenSelect null and the fixed-proposer baselines suggest the harm needs conditions that natural pipelines may rarely create. The evidence also covers only short programs, copiers and greedy decoding.

**The ceiling.** The design varies teacher-forced weights where the answer is always copyable from a slot. It can establish *where an arbitrary slot preference enters training*. It cannot establish that tie decisions shape "use of information." That would require targets not recoverable by copying, which is the authors' proposed second test and belongs in a separate paper.

**The abandonment criterion the authors asked for.** If the effect vanishes under MATCHED-LATE parity, or whenever targets cannot be copied, the right claim is "a conditional pointer in copying aggregators." That is still a solid Findings or main-conference result, but not a general one.

**Single change that would most alter my advocacy.** A natural-data dose-response showing that C tracks a measured slot–choice association in real tie-breaking. This would most directly answer the relevance objection that now limits the paper.

**Potential after revision:** 4, if the required changes are made. I would only argue for an oral if experiments 1 and 2 succeed. I make no guarantee of either outcome.
