# Review: "Correct Answers, Different Lessons: What Verification Leaves Uncontrolled"

## Summary

The paper argues that verifying every demonstration does not control what a fine-tuned model learns. It studies two routes.

**Route 1: ties (§3).** Some training questions have two passing programs. The authors build two training histories, F and L (Fig. 1), with a specific set of properties:

- Both histories share the same whole-reply counts and the same weighted token histogram at every output position.
- They differ in which heading token (`Answer`/`Solution`) is paired with which display position.

On held-out conflicts where only one proposal passes (BIRD, Spider, APPS), the preferred position flips with the supplied heading:

- Table 1 reports 2,106 joint flips and 0 mirror events.
- A tag/credit-split variant (§3.3, Eq. 3) predicts the sign of the preference from q+ρ−1. Five of six panels pass the all-seeds criterion.
- Doubling or zeroing weight only at the first differing token is sufficient to produce copy-the-wrong-proposal failures: 1,034 events, versus 2 and 8 under later-token controls (§3.4, Table 6).

**Route 2: selection without ties (§4).** A teacher chooses between two calculations, exactly one of which is correct, under a randomly assigned "user endorsement." Conditioning on success makes the advice informative (Eq. 4). For OLMo-3.1-32B, 70% of retained suggestions are helpful (Table 3). Students are then trained three ways on identical targets:

- **Keep:** the original advice.
- **Redraw:** freshly randomized advice.
- **Remove:** no advice.

Results:

- Keep students are 13–14 pp more sensitive than Redraw students to a specific wrong numerical answer (S; Table 4, Table 9).
- Keep and Remove do not differ reliably.
- Redraw trades accuracy under misleading advice for accuracy under helpful advice, with ≈0 net effect at equal exposure (§5.1, Fig. 2).

Section 5 adds several smaller studies:

- transmission to a second learner (§5.2);
- an observational audit of OpenMathReasoning GenSelect;
- retraining on released lists;
- free explanations.

## Claimed contributions

1. A controlled demonstration that matched marginal and per-position token counts can coexist with opposite conditional associations, and that these associations transfer to held-out questions as heading-dependent copying failures.
2. A directional (not quantitative) prediction of preference reversal from conditional credit odds (Eq. 3), plus evidence that a first-divergent-token intervention is sufficient.
3. An experiment isolating the effect of preserving teacher-side advice on an otherwise fixed set of verified targets, including a removal control and a reliability-permutation decomposition.
4. A practical recommendation: hold accepted answers fixed, vary their pairing with the visible cue, and evaluate separately where the cue helps and where it misleads.

## Strengths

- **Careful interventional design.** Both main experiments hold targets, initialization, update order and batch composition fixed, and change only the target–context pairing. Paired seeds and the same evaluation questions across arms make contrasts interpretable. Zero-weight rows are kept so that update denominators match (§3.1; App. A.1). This level of control is uncommon in work on SFT data artifacts.
- **Conjunction-based evidence rather than only means.** §3.2 requires all eight forced grades on the same question and seed to follow the predicted pattern, and reports the mirror pattern as a symmetric check (0 in all panels). This rules out the "disjoint subsets of problems" explanation that the authors explicitly raise (l. 208–210).
- **Candid reporting of failures and limits.** Examples include:
  - the failed all-seed criterion for APPS/OLMo at q=14/32 (Table 2, last column);
  - failed equivalence tests (l. 266–269);
  - the failed transfer-coverage test (Table 11);
  - the Mistral teacher failing eligibility;
  - free explanations passing only 2/6 (Table 12);
  - the statement that Remove ≈ Keep undercuts a pure "selection causes reliance" story (l. 410–421).

  The paper separates directional from quantitative claims (l. 270–272, 585–591).
- **Useful decompositions and baselines:**
  - The K/P/F permutation (Table 11) separates advice reliability from item-level assignment.
  - Seed-to-seed Keep disagreement (14.77%/14.26%) is given as a scale reference for the Redraw churn (§5.1).
  - Later-token controls give a baseline for §3.4.
- **Internal numerical consistency.** Every cross-check I attempted reconciled (see "Checks performed" below).
- **The central practical message is sound and actionable.** An aggregate average under equal exposure hides opposite-signed effects (Fig. 2). Evaluating conditionally on cue correctness is a recommendation practitioners can adopt directly.

## Weaknesses (ranked by significance)

### W1. The headline framing of Route 2 is stronger than the evidence supports (major, not fatal)

The abstract (l. 11–20) and introduction (l. 67–75) present selection-induced informativeness as a way a "collector … can pass on a dependence." The evidence actually shows the following.

- **Keep vs Remove is null and sign-inconsistent.**
  - Keep − Remove is −3.31 for Qwen and +3.28 for OLMo; both adjusted intervals cross zero (Table 9).
  - The questions-only intervals exclude zero in *opposite* directions ([−4.13, −2.51] vs [2.44, 4.14]).
  - So training on selection-preserved advice does not reliably produce more sensitivity than never seeing advice.
  - The robust finding is that **Redraw reduces sensitivity**: training on uninformative advice teaches the student to discount it.
- **The reliability rate explains most of the Keep–Fair contrast.**
  - In Table 11 (OLMo teacher), P−F accounts for 12.56 of 16.42 pp (Qwen) and 10.81 of 13.21 pp (OLMo).
  - P permutes suggestions within strata, preserving the 70% helpful rate while scrambling which items receive good advice.
  - The item-specific component, K−P, is 3.86 [1.34, 6.44] and 2.40 [−0.15, 5.08].
  - The main driver is therefore the base rate of helpful advice in training, not selection-specific pairing.

Both findings are plausible and useful. However, "training with randomized cues reduces reliance on those cues" is close to known results (see W4), and the verification-specific part is largely Eq. 4, which the authors concede is "ordinary conditioning" (l. 544–545).

To their credit, the authors say much of this themselves (l. 415–418, 592–596). The title, abstract and §4 section headings should nonetheless be reframed. One possible framing: *selection sets the advice reliability a student is trained on, and reliability governs a helpful/misleading trade-off*. The current framing implies that verification-based filtering *injects* a dependence.

### W2. Ecological validity of Route 1 is weak; the F/L assignment is experimenter-constructed (major)

The F/L credit tables (Fig. 1) and the q/ρ splits (§3.3) are deliberately designed. They are not the output of any described collection process.

- The motivating vignette (l. 29–36: show both orders, use each equally often) does not by itself generate heading-conditional asymmetry.
- The only naturalistic evidence is observational. GenSelect records the earliest passing solution in 57.1% of cases vs 40.1% under uniform choice (§5.3), and the authors acknowledge it "cannot isolate" causes.
- The closest realistic intervention, retraining on released lists (§5.3), gives mixed results:
  - small effects;
  - sign changes across seeds;
  - the planned comparison passes for Qwen and fails for OLMo;
  - a 3.6–4.4 pp accuracy cost.

What §3 establishes is that LoRA-SFT fits conditional distributions at branching prefixes, and that these fits generalize as heading-conditioned copying. That is a clean demonstration. Given Eq. 1, however, it is close to expected.

The paper would be substantially stronger with one end-to-end case where a plausible pipeline, such as a judge with a position bias choosing among tied solutions under a format cue, produces the conditional association unprompted. Alternatively, the claims could be explicitly scoped as an existence proof.

### W3. Several controls are partly uninformative by construction (moderate)

- **§3.4 next-token and later-token controls.** By the paper's own prefix-tree argument (l. 116–122), the two programs share only one branching prefix. Reweighting at j+1 or later acts on *already-divergent* prefixes. It therefore cannot change p_x at the branching prefix, and can only act through parameter sharing. The near-zero event counts (2 and 8) are thus largely implied by §2, and "sufficiency at one token" is close to tautological under greedy decoding. App. A.2 attempts magnitude-matched comparisons, but these are inconclusive. A more informative control would intervene at a non-branching prefix with matched gradient norm, or at the branching prefix with the *reverse* assignment.
- **No same-history null for joint flips (§3.2, Table 1).** The mirror count is a symmetric check, but a baseline would be more telling: compare two independent seeds of the *same* history with an arbitrary F/L labeling. That would show how many "joint flips" arise from seed noise alone. The strict eight-grade conjunction makes chance flips unlikely, but the rate should be shown.
- **Remove changes the input format.** Remove students never see a suggestion line during training but do see one at test time. Keep vs Remove thus conflates "no advice association" with train/test format shift. A neutral-advice control, such as a fixed non-committal line, would separate these. App. B notes that Remove "teaches the numerical interface too," which concedes part of the issue.
- **Heading semantics are not counterbalanced, as far as I can tell.** `Answer` always receives 5/8 of the credit (Fig. 1). The asymmetric magnitudes between the Answer and Solution columns (e.g., OLMo BIRD 68.7 vs −82.8) could reflect prior token semantics, or the effect of forcing a low-probability prefix. Swapping the roles of the two headings would address this.

### W4. Related-work positioning misses the closest prior results (moderate)

The Redraw manipulation is essentially randomized-cue augmentation. Its effect is closely related to the following work (from my memory; the authors should verify details):

- Wei et al. (2023), synthetic data with randomized user opinions to reduce sycophancy;
- Turpin et al. (2023), biasing features such as "I think the answer is A" in prompts;
- counterfactually augmented data (Kaushik et al., 2020);
- option-order and label-position bias in LLM selectors (e.g., Zheng et al., 2024; Pezeshkpour & Hruschka, 2024).

The paper cites Sharma et al. (2024) and Liusie et al. (2024) but does not explain what its result adds beyond "randomizing a cue in training reduces reliance on it." The novelty claim should be sharpened around the verification-filter angle and the helpful/misleading trade-off.

### W5. Clarity and presentation are a serious barrier (major for ACL; fixable)

The prose is extremely compressed. Many sentences depend on undefined or late-defined terms, including "history," "display," "slot s," "fit," "panel," "linked," "strict copy" and "transition." Specific problems:

- **Fig. 1** is hard to parse before reading §3.1.
- **§3.3** gives Eq. 3 without derivation. I verified it: under s's tag the odds are qρ / ((1−q)(1−ρ)), which exceeds 1 iff q+ρ>1. The example numbers are correct. The paragraph still requires several readings.
- **§5** packs four or five distinct experiments (§5.2, list retraining, free explanations, GenSelect) into roughly a page each, with results reported only as pass/fail or sign counts. Examples:
  - Table 12's "Linked/Positive/Redrawn" columns are nearly uninterpretable without App. C.
  - "Upgrading a proposer" (App. C) is not connected to any main claim.
- **Absolute accuracies for the §3 students** (e.g., F vs L overall accuracy on conflicts) are not reported in the main text; only contrasts are.

I recommend cutting or moving most of §5.2–5.3 to the appendix and using the space to explain the two core designs.

### W6. Statistical resolution and forking paths (moderate)

- **Few seeds.**
  - §3 uses 3 paired seeds. Bootstrapping 3 seeds with replacement gives only 10 distinct multisets, so the 0.025/6 quantiles are driven by extreme seed combinations.
  - Per-seed variability is large: APPS/OLMo Free ranges from 7.0 to 36.5 (Table 5), and Keep−Redraw ranges from 7.71 to 19.59 (Table 8).
  - Directional claims survive, but magnitude claims should be treated as imprecise, as the authors partly acknowledge.
- **Unclear multiplicity family.** "Six planned contrasts" (l. 397–398, 1012–1015) combine two students × two teachers with "two comparisons from another experiment on ties." Pooling contrasts from different experiments into one correction family is unusual, and the reason should be stated.
- **Adaptive choices.** The paper discloses several adaptive steps, which is commendable:
  - ρ was fixed after an exploratory sweep;
  - Mistral was chosen "because an earlier experiment showed a strong response" (§5.2);
  - the free-explanation study was "selected after the arithmetic result";
  - the list-length comparison was chosen "after observing a larger effect."

  Because the same questions recur across studies (l. 636–637), the nominal coverage of the later intervals is optimistic. A short table listing which analyses were pre-specified and which were adaptive would help.

### W7. Limited learner scope and the LoRA-only regime (minor to moderate)

- Only two ~7–8B instruction models are used, with rank-16 LoRA, one or two epochs and small datasets (520/216 questions; ~1.2k examples).
- Whether these associations persist under full fine-tuning, larger data mixtures, or when the cue is a small fraction of training is unknown.
- The broader-sample check (§5.1) shows negligible net effects (−0.16, +0.63 pp), and students underperform simply executing the stronger proposer (60.16%). The authors acknowledge this (l. 467–469), but it limits the practical stakes.

## Checks performed

**Identification.**
- §3 identifies the causal effect of the conditional heading–position assignment on held-out copying behavior, holding marginal and per-position counts fixed. This is sound *within the constructed regime* (W2, W3).
- §4 Keep vs Redraw identifies the effect of preserving the teacher's advice on the same selected population. As the authors note (l. 358–363), it does not identify the total effect of filtering.
- Keep vs Remove is confounded by format shift (W3).
- The K/P/F decomposition attributes most of the Keep–Redraw effect to advice reliability (W1).

**Arithmetic and internal consistency.** All of the following reconcile:
- **Table 1:** joint flips sum to 2,106 (SQL 1,998; Python 108); strict copies sum to 1,854 (1,764 + 90); observations are (460+305)×6 = 4,590 and 192×6 = 1,152.
- **§3.2:** the Qwen/BIRD rates give C = ((95.1−53.2) − (38.5−95.7))/2 = 49.55, matching Table 1.
- **Table 5:** the three seeds average to Table 1 (e.g., APPS/OLMo Free 21.6, Answer 31.0).
- **Table 6:** First, Both copies and Distinct sum to 1,034, 998 and 456; Next and Later sum to 2 and 8.
- **Eq. 3 example:** 20 vs 108 gives 15 vs 27 at ρ=3/4; 56 vs 72 gives 42 vs 18. Odds are 5:9 and 7:3.
- **Table 3:** a/(a+b) gives 70.07% and 41.55%.
- **Table 4:** S values and all Redraw−Keep accuracy differences match the text (10.73, −11.11, 9.62, −10.31, −0.19, −0.35). The Keep−Remove differences of −3.31 and +3.28 also match.
- **Table 8:** row and column means reproduce 13.25 and 14.06.
- **Table 11:** K−F = (P−F) + (K−P) in every row.
- **§4.3:** 247+181+496 = 924.
- **Appendix A:** SQL ties plus singles give 521 − 1 = 520; Python 110+25+81 = 216.

**Prior work.** Citation coverage of LLM-judge position bias and sycophancy is adequate but thin on randomized-cue training and counterfactual augmentation (W4). Several cited works are dated 2026; I did not and cannot verify them here.

**Statistical interpretation.** The authors generally interpret intervals conservatively:
- misses are treated as inconclusive;
- equivalence is tested with 90% intervals inside prespecified margins;
- secondary contrasts are labelled descriptive.

The main over-reach is in framing (W1), not in the statistics. The seed-count limitation (W6) affects magnitudes more than signs.

## Questions for the authors

1. Can you report a same-history seed-pair baseline for the joint-flip counts in Table 1, i.e., the number of "flips" between two seeds trained under the same history?
2. Did you counterbalance the heading roles, giving `Solution` the 5/8 marginal share? If not, how do you rule out prior heading semantics or low-probability forced prefixes as drivers of the asymmetric Solution-column magnitudes?
3. Could you add a dose-response on advice reliability in §4 (e.g., 30/50/70/90% helpful, with targets held fixed)? The Mistral rows of Table 11 (41.55% helpful giving negative K−F) suggest a monotone relation. Showing this directly would clarify that reliability is the main mechanism.
4. Would a Remove variant with a fixed neutral suggestion line change the Keep−Remove conclusion?
5. What is a concrete, realistic collection pipeline in which a heading- or format-conditional assignment like Fig. 1 arises without experimenter design? Can you show one end-to-end?
6. How do your Redraw findings differ from prior randomized-opinion and counterfactual-augmentation results on sycophancy and cue reliance?
7. What exactly constitutes the "six planned contrasts" family, and why are contrasts from the tie experiment pooled with the §4 contrasts?
8. Please report absolute conflict accuracy for the F and L students in §3. Is there any overall accuracy cost or benefit to either history?
9. For §3.4, would an intervention at the branching prefix with the *reversed* program assignment, or at a non-branching prefix with matched gradient norm, be a more informative control than j+1?
10. Do the §3 effects persist with full fine-tuning, or when the tie questions are a small fraction of a larger SFT mixture?

## Fatal issues vs. optional future work

**Not fatal, but must be addressed for acceptance:**
- Reframe Route 2 so that the main result is stated as the reliability and randomized-advice effect with a helpful/misleading trade-off, not as selection injecting a dependence (W1).
- Substantially improve clarity and move peripheral experiments out of the main text (W5).
- Add missing related work on randomized-cue training (W4).
- Clarify the multiplicity family and the status of pre-specified vs adaptive analyses (W6).

**Strongly recommended, feasible in revision:**
- Same-history null for joint flips.
- Counterbalanced headings.
- Neutral-advice Remove control (W3).

**Optional future work:**
- A naturalistic pipeline demonstration (W2).
- Full fine-tuning and larger models (W7).
- A quantitative transfer law, beyond the current sign prediction.

I found no issue that invalidates the reported numbers. The data as reported support the directional claims.

## ARR-style assessment

| Criterion | Score | Justification |
|---|---|---|
| Soundness | **3 / 5** | Controlled designs and internally consistent, candidly reported statistics. However, Route 2's framing exceeds what Keep-vs-Remove and the K/P/F decomposition show, some controls are weak by construction, and the seed count is low. |
| Excitement | **2.5 / 5** | The core phenomena (SFT fits conditional associations; randomized cues reduce reliance; filtering raises advice reliability) are largely expected. The careful isolation and the hidden-trade-off observation are useful, but practical stakes are modest (§5.1 broader sample; students below the proposer). |
| Overall | **2.5 / 5** (borderline Findings) | A methodologically careful paper with an honest analysis. Impact is currently limited by dense presentation, over-strong framing of the selection route, and an artificial setup for the tie route. With reframing and clearer exposition I could see this at **3 (Findings)**; a naturalistic demonstration plus the recommended controls could push it higher. |
| Reproducibility | **3 / 5** | Hyperparameters, seeds and dataset revisions are documented. However, proposal texts and generated programs are omitted from the released outcome arrays (l. 647–649), and generation depends on model revisions and nondeterministic greedy decoding. |
| Reviewer confidence | **3 / 5** | I checked the arithmetic and the logic of the designs carefully. The compressed writing leaves some uncertainty about exact procedures, notably the §5.2 transmission protocol, the list-retraining details and the multiplicity family. |
