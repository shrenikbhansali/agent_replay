# One Token of Training Credit Can Decide When a Model Copies the Wrong Program

The paper claims that assigning training credit at the first token where two accepted solutions diverge can determine which proposal a language model subsequently copies, even when supervision on every subsequent token favors the opposite position.

## Summary

The authors investigate how arbitrary choices between equally successful training answers affect downstream behavior. They fine-tune models that receive two anonymous candidate programs and generate an unrestricted answer. Across paired training histories, they preserve the teacher-forced sequences and total supervision on each answer token while changing its allocation between proposal orders.

The central experiment separates supervision at the first differing token (**FIRST**) from supervision on subsequent tokens (**LATER**), including a condition that assigns these signals opposite positional preferences (**OPPOSED**). The authors measure the resulting differences in order sensitivity, identify cases where both trained writers succeed unaided but subsequently make opposite mistakes, and intervene directly on generated tokens at inference. Additional experiments manipulate associations between headings and programs while preserving marginal supervision, and investigate a practical modification to single-target training.

I find the central empirical result convincing and substantially more interesting than a conventional demonstration of position bias. The paper's strongest contribution is identifying a remarkably localized training intervention that controls the direction of that bias under carefully matched conditions.

## Strongest contributions

**1. An unusually clean training intervention.** The construction on p. 2, including the four teacher-forced sequences and microbatch pairing, addresses several obvious alternative explanations. The histories do not differ in answer availability, overall token exposure, initialization, or the number of optimizer updates. The adjacent-token control also changes almost exactly the same number of weights (Table 6). This is considerably stronger evidence than comparing models trained on independently constructed preference datasets.

**2. The opposition experiment is compelling.** FIRST produces contrasts of 35.1–74.5 percentage points, while NEXT produces at most 3.4 points (Tables 7–9). More importantly, the contrast survives assigning the remaining positions to the opposite slot. The Python exposure ratio is indeed approximately \(48,206/440=109.6\). The authors appropriately distinguish this count from a ratio of gradient contributions.

**3. The evaluation goes beyond aggregate accuracy.** The conjunction in Table 1 establishes a particularly informative behavioral failure: both models demonstrate an unaided solution, yet each fails under the order predicted by its training history. The reverse orientation is absent under FIRST. The visible-screen analysis (Table 12), alternative grading (Table 13), and transfer experiment with different proposer families (Tables 19–23) substantially increase confidence that this is not simply a consequence of obvious execution failures or recognizing one's own backbone.

**4. The marginal-matching experiments add genuine conceptual value.** Section 6 shows why equal program frequencies, even accompanied by equal position-wise token marginals, need not yield identical greedy behavior. Appendices E–G strengthen this considerably by separating an earlier tag preference from its association with subsequent program choices. The monotone five-level pilot in Table 27 is particularly informative, although appropriately labeled exploratory.

### Novelty

The closest precedents I know concern position bias in model evaluation, concentration of alignment in early response tokens (e.g., Qi et al., 2024), and identifying consequential generation tokens. The manuscript's description of Ren et al. (2026) suggests especially close structural overlap in using the first divergent decision. I cannot independently establish priority relative to that recent work from the supplied material.

The contribution here is not the observation that two strings have a unique branching prefix. It is the controlled demonstration that supervision at this branch between **two accepted answers** can govern predictable errors on different problems, despite opposing continuation assignments. I consider that distinction substantive.

## Technical assessment and decisive checks

The mathematical arguments are sound within their stated scope. Equation 1 follows by expanding the likelihood ratio along the prefix tree, and the branching-node bound follows from the edge count in Appendix B. The common-support qualification matters and is explicitly addressed. Equation 2 also checks out: subtracting the two cross-entropies at a common context cancels the log normalizer, and reversing the display reverses the assignment. Neither identity implies the reported generalization behavior. The manuscript correctly treats that behavior as empirical.

**The most decisive check I could perform from the text was to reconstruct comparisons holding the suffix assignment fixed.** OPPOSED versus ALL provides a complete factorial design. Using the notation of Appendix C,

\[
g_{ab}=\mu+ua+vb+wab,
\]

changing only the first-difference assignment at fixed suffix assignment \(b\) changes the order gap by \(2(u+wb)\). Conversely, changing only the suffix assignment produces \(2(v+wa)\).

From Table 10, the twelve first-difference contrasts across the six panels and two fixed suffix conditions range from approximately **73.5 to 150.9 pp**. The largest absolute fixed-first suffix contrast is approximately **15.8 pp**. These are differences of signed accuracy gaps, not ordinary accuracy gains. This reconstruction strongly supports the central conclusion without assuming additivity across separately trained treatments. It also makes clear that suffix supervision is not universally negligible.

Other arithmetic checks agree:

- Table 11 gives \(403+392+239=1,034\) FIRST events and \(188+168+100=456\) distinct problems.
- The former represents 18.0% of all problem–fit opportunities and 39.3% of joint solo successes, not a 47.6% per-fit failure rate.
- Table 21 gives approximately \([(91.9-38.4)-(22.8-97.6)]/2=64.15\) pp for pooled Qwen transfer, consistent with Table 2 after rounding.
- Table 33 reproduces the 6,905 and 357 grade exchanges reported in Section 5.

I could not independently verify the underlying generations, loss masks, execution results, or bootstrap intervals.

## Priority-ordered weaknesses

### 1. Moderate: The interpretation of opposing supervision needs greater precision

The language of “conflicting continuation targets” and “active counterpressure” (pp. 1 and 3) is stronger than what the construction necessarily establishes.

After divergence, the teacher-forced prefix already identifies the target program. A model could satisfy the first-difference preference and learn to continue whichever candidate matches its generated prefix, without facing incompatible next-token targets at any common continuation context. Consequently, 109 differently allocated suffix labels are not necessarily 109 pieces of evidence against the initial positional decision.

This is not a flaw in the experiment; indeed, it is closely related to the proposed explanation. But the experiment establishes dominance over **oppositely allocated continuation supervision**, not necessarily over a comparably strong opposing gradient.

The distinctions in Appendix B should be brought more prominently into the introduction. A useful additional diagnostic would measure the relative magnitude and alignment of the FIRST and LATER gradient contrasts at common parameter checkpoints, particularly their effects on held-out branch-logit differences.

### 2. Moderate: The inference experiment localizes behavioral commitment, not necessarily where the preference is computed

The 98.6% exchange result is striking, and the matched-active-step check and numerical controls in Section 5 and Appendix H are valuable. Nevertheless, 6,703 of 7,002 initial disagreements already reproduce both proposals exactly. A generic prefix-matching copier could exhibit this exchange behavior even if its preference were computed entirely from the input before generation began.

The adjacent-token control also differs qualitatively from the branch intervention. Summing Table 33, the \(j+1\) intervention decreases the number of passing outputs on 4,544 pairs and increases it on only 77. It frequently creates incompatible continuations rather than redirecting an intact choice.

The paper acknowledges much of this. I would characterize the result as identifying an effective output intervention for redirecting copying, rather than independently identifying the origin of the learned preference. A particularly informative comparison would apply the same exchange protocol to symmetric or NEXT-trained writers, reporting both disagreement incidence and exchange rates conditional on comparable copying behavior.

### 3. Moderate-to-minor: Statistical precision and generality are more limited than the number of observations suggests

The paired cluster bootstrap is thoughtfully constructed, and the authors correctly note shared SQL fits and repeated problems. However, three training seeds provide only ten distinct bootstrap seed-count combinations. I would hesitate to interpret the nominal 99.167% intervals as accurately calibrated uncertainty over future training runs, particularly with only eleven BIRD databases.

This does not seriously threaten the main directional finding: effects are large, individual-seed results are reported, and the transfer predictions succeed separately. It matters more for smaller effects and the heterogeneous linked condition in Table 25.

The abstract's distinct-problem count is accurate but should be accompanied by the per-opportunity rate. Only 101 of the 456 problems exhibit the event in both families, and ten exhibit it in every fit. These are important distinctions between existence, incidence, and stability.

### 4. Minor: The practical experiment is preliminary and its reporting needs clarification

Section 7 appropriately refrains from recommending Shared as a deployment method. Table 37 shows that its specified utility criteria are not uniformly satisfied, and Draw achieves higher worse-order accuracy in five panels.

However, Appendix A.2 lists three single-presentation seeds (152101–152103), whereas Tables 5 and 37–38 report only the first fit. The manuscript should clarify whether the remaining runs were completed and, if so, report their outcomes or explain their exclusion.

## Questions and suggested revisions

1. What exact instructions distinguish the assisted and unaided prompts? In particular, how strongly are writers encouraged to select or reproduce a supplied program rather than independently solve the problem?
2. Does the inference exchange remain nearly deterministic among comparable disagreements under symmetric supervision? This would distinguish a generic copying property from one specific to the intervention.
3. Can the authors report the fixed-suffix factorial contrasts above with paired intervals? These would make the central causal comparison especially transparent.
4. Were all three specified single-presentation seeds evaluated?

I would also move a concise version of the Table 10 decomposition and the conditional-credit explanation in Appendix E into the main text. Both contribute more to understanding the result than some of the additional scale comparisons.

## Limitations and ethical considerations

The limitations section is unusually candid about development-cohort reuse, possible pretraining exposure, finite execution tests, greedy decoding, and the distinction between exact reproduction and internal mechanisms. The failed Mistral unaided evaluation is also properly disclosed.

The principal remaining scope restriction is that training targets always reproduce available passing proposals, and the tie preference is systematically imposed. The experiments establish what such supervision **can** teach, not how frequently comparable biases arise in deployed training pipelines. The zero success rates when neither transfer proposal passes (Table 23) underscore how strongly this setting encourages selection rather than synthesis.

The ethical discussion appropriately identifies the risk of degrading correct work and the need to isolate generated code. I see no major unaddressed ethical issue.

## Reproducibility

Appendices A–I provide substantial implementation and evaluation detail, including optimization, seeds, exposure counts, grading conventions, numerical controls, and failure analyses. Nevertheless, exact replication would be difficult without the prompt templates, schema serialization, complete filtering and hashing procedures, extraction implementation, and generated proposal records. The absence of a code supplement prevents auditing these details independently. A release of construction and evaluation scripts, even without generated programs or weights, would materially improve reproducibility.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong matched interventions, correct mathematical distinctions, and extensive controls; some mechanistic interpretations require qualification. |
| Excitement | **4.5/5** | A surprising, memorable result with implications for supervised training, aggregation, and auditing. |
| Overall | **4/5** | Conference-quality empirical contribution with persuasive evidence for its central claim. |
| Confidence | **4/5** | High confidence in the experimental logic and reported arithmetic; implementation and recent novelty claims could not be independently verified. |
| Reproducibility | **3/5** | Detailed protocols, but consequential construction and evaluation artifacts are unavailable. |

**Current recommendation: Accept at conference level.** The evidence supports the central claim as submitted. The weaknesses principally concern interpretation, reproducibility, and scope rather than a fundamental defect.

**Potential after revision:** Borderline award consideration if the authors sharpen the distinction between supervision allocation and gradient opposition, clarify the inference mechanism with a matched comparison, and substantially improve replication access.

**Oral presentation potential:** Strong. The first-difference versus continuation experiment is exceptionally easy to communicate, and the equal-marginal heading construction offers a second, intellectually satisfying demonstration of why aggregate training statistics can be misleading.