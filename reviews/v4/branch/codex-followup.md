# One Token of Training Credit Can Decide When a Model Copies the Wrong Program

**Strongest claim now:** On the studied SQL and Python tasks, reallocating supervision at just the first divergent token of each passing training pair can induce opposite, predictable copying errors on problems both writers solve unaided, and the aggregate order preference follows that allocation even when all subsequent assignments favor the other slot.

## 1. Assessment after the reply

**I maintain my conference recommendation.** I would seriously consider advocating for an oral on the strength of the controlled experiment alone. I would not currently nominate the paper for Outstanding Paper.

The principal reservation is no longer whether the reported effect is real. It is whether the paper has discovered a broadly consequential property of language-model training or an exceptionally clean way of teaching a proposal selector an artificial positional convention. The distinction matters considerably more for award consideration than for publication.

### Objections resolved or substantially resolved

- **Prompt interpretation.** The clarification answers my substantive question. In Python, the instructions explicitly permit correction but encourage reviewing and choosing supplied solutions. This makes the selection interpretation particularly credible. The assisted and unaided settings remain different tasks, but that does not confound the comparison between display orders.
- **Single-presentation chronology.** The explanation that only the first seed was complete everywhere at freeze resolves my concern about why three specified seeds became a one-seed table. The reported subsequent APPS results are consistent with the appropriately cautious conclusion: Shared exceeds Draw by 0.98 pp for Qwen but trails it by 0.50 pp for OLMo. They do not establish superiority or satisfy the full utility criteria of Appendix I.
- **Opposing supervision.** We agree on the substantive distinction. I withdraw the suggestion that a gradient experiment is necessary for the behavioral claim, provided the manuscript actually removes the stronger interpretation.

### Partly resolved or outstanding

**Moderate — inference specificity.** The proposed interpretation is correct, but the proposed controls are not results. Appendix H already establishes that 6,629 of 6,703 disagreements comprising two exact proposal reproductions exchange grades. An ordinary prefix-matching copier could produce that result without computing its preference at the exchanged position.

**Moderate — checkability and statistical precision.** The promised prompts, runnable check and factorial intervals would help materially. I have not seen them. Three training seeds remain limited evidence about run variability, notwithstanding the extensive paired resampling.

The reply improves my confidence in the authors’ interpretation, not my estimate of the evidence available in the frozen paper.

## 2. The one-slide argument

I would title the slide **“Which training decision determines the mistake?”**

Show the two accepted programs and highlight their branching token. Then show this reconstruction from Table 7 for APPS–OLMo:

| Credit at first difference | Suffix favors first | Suffix favors last |
|---|---:|---:|
| First slot | +68.6 | +67.7 |
| Last slot | −52.7 | −68.6 |

Entries are **signed accuracy gaps** in percentage points, passing-first minus passing-last, not accuracy improvements.

Read down either column. Changing the first decision reverses the order preference while holding continuation credit fixed. Reading across rows gives a much smaller change.

This is my most decisive check from the supplied text. Across Table 10, the corresponding fixed-suffix differences range from approximately 73.5 to 150.9 pp; the largest absolute fixed-first suffix difference is 15.8 pp. No assumption of additive training effects is needed.

Finish the slide with the behavioral consequence:

- **FIRST:** 1,034 predicted paired errors in 5,742 opportunities (18.0%), zero mirrors; 998 involve two exact wrong copies.
- **NEXT:** two predicted paired errors.
- **New proposer families and tasks:** 183 predicted FIRST events in 666 opportunities, zero mirrors (Table 22).

That is already a compelling conference talk.

**Editorial priorities:** Lead with this factorial comparison and the transfer experiment. Retain the equal-credit heading construction as the conceptual generalization. Shorten the inference section and move the additional scale comparisons and practical pilot largely to the appendix.

Replace “109 conflicting continuation targets” with “approximately 109 continuation positions allocated to the opposite slot.” Replace the suggestion that inference independently locates the origin of the preference with the narrower finding that it redirects an ongoing copy. Report 456/957 explicitly as an *at-least-once across six pairs* statistic alongside the per-opportunity rate.

## 3. Conference requirements versus evidence that would change my advocacy

For a **defensible main-conference paper**, I require no new research direction. The existing evidence warrants acceptance with the interpretive corrections above, transparent reporting of study chronology, and clearer experimental instructions. A runnable artifact checking tokenization, masks, matched exposure, grading and aggregation would be more valuable than another exploratory benchmark. It can respect the stated restrictions on releasing generated programs and support isolated execution.

For stronger advocacy, I would prioritize the following.

### 1. Test whether an actual logged selection convention causes a consequential effect

**Highest value; the single change most likely to alter my recommendation.**

The GenSelect pilot is promising but still tests deliberately imposed alternatives. Its reported gaps imply Eq. 3 contrasts of 27.0 pp for Qwen and 41.375 pp for OLMo. Importantly, Qwen's two raw gaps are both positive: this is not a reversal for both writers.

Use the public lists at their actual tie prevalence, one presentation each. Compare the original logged target against redrawing only the first nonunanimous label uniformly over passing derivations, retaining every subsequent teacher-forced input. Report the original rank skew and how often the redraw actually changes a token; multiple derivations may share a branch. Retain imposed earliest-versus-latest training on the same bank as a positive control.

**Decision criterion:** Predict the direction from the measured logging skew before evaluation. Require consistent paired-seed signs and a positive lower interval bound for the predicted change in held-out order gap in both families. Report ordinary accuracy and performance under adverse ordering separately.

A null result alongside a strong imposed positive control would establish susceptibility without demonstrating that the actual log realizes it. That is an informative boundary, not a refutation of the original paper.

### 2. Complete the four-heading experiment, with a decoding control

The two-heading construction in §6 changes which complete reply is most probable. Consequently, even a globally most-probable-string decoder could exhibit its reversal. The proposed four-heading construction could remove that explanation.

Publish the two joint tables and verify every claimed invariant. On held-out conflicts compare unrestricted greedy outputs with the fitted models’ highest-probability complete candidate and program probabilities marginalized over the eight heading–program strings, including termination.

**Decision criterion:** Obtain replicated opposite greedy contrasts while demonstrating substantial predicted switching on the same problems where the fitted shortlist maximum and marginal program preference remain unchanged. Report the shortlist’s probability mass.

Failure would distinguish a reversal in the learned distribution from one specifically attributable to greedy conditional decisions. Matching the *teacher* distributions alone cannot establish this distinction.

### 3. Establish the specificity of inference exchange

Use the existing conflict cohorts with symmetric and unadapted writers. Report both the unconditional incidence of unequal-grade copying pairs and the exchange rate on overlapping problems where each comparison writer reproduces both proposals.

**Decision criterion:** A paired interval contained within ±5 pp of the OPPOSED conditional exchange rate would support the generic-copying explanation. A substantial replicated difference would justify stronger training-specific language. Sparse overlap would be inconclusive.

I would not prioritize another NEXT comparison, gradient projections, or the two-heading minority pilot over these checks. The constrained probability-summing result is interesting diagnostically, not yet a remedy for unrestricted generation. A genuine synthesis experiment deserves a separate design.

## 4. Novelty, ceiling and recommendation

The credible deflationary explanation is that the model learns a positional pointer followed by prefix-conditioned copying. The branching principle overlaps structurally with the cited recommendation work, although I cannot independently assess recent priority. Table 23's zero assisted success when neither proposal passes reinforces the selection interpretation.

The contribution remains substantial: the matched intervention establishes how strongly this behavior can be acquired and transferred. It does not establish a general mechanism of reasoning failure, how often ordinary training induces it, or that removing it improves deployed systems. Even a successful four-heading experiment would not establish those claims.

**Frozen-paper scores remain:** soundness **4.5/5**, excitement **4.5/5**, overall **4/5**, confidence **4/5**, reproducibility **3/5**. The experimental logic and independently checkable arithmetic are strong; implementation, underlying records, interval calculations and new pilot results remain unaudited.

**Oral potential:** Strong, particularly with a more focused presentation. **Outstanding Paper potential:** credible if the natural-log experiment demonstrates that this precisely isolated vulnerability is consequential beyond a deliberately constructed training convention.