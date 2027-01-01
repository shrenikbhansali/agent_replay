# Review: *What Do Models Learn When Every Demonstration Is Correct?*

**Core claim.** Verified fine-tuning data can carry a context-to-answer association that the verifier never checks, in two ways: through which correct answer gets credit after which prefix, and through correctness filtering that makes a random cue predictive. Models transfer that association to new problems as specific, predictable errors.

## Summary

The paper fine-tunes Qwen3-8B and OLMo 3 7B with LoRA to "write" a program or calculation after seeing two proposals. It runs four experiments.

1. **Matched marginals (§2).** Two training histories match program totals, heading marginals and per-position token counts, but couple a one-token heading with opposite programs (Fig. 1). On 957 SQL/APPS conflicts with one passing proposal, forcing the rarer heading reverses greedy behaviour. All eight forced grades flip in 2,106 of 5,742 comparisons, and the mirror pattern never occurs (Table 1).
2. **Tag-conditional credit (§3).** Credit after arbitrary tags is varied. The sign of the order contrast follows the conditional odds qρ/((1−q)(1−ρ)) (Eq. 3, Fig. 2), including two q values specified before training (Table 2).
3. **Credit at the first branching token (§4).** Reweighting credit only at the first token where the two programs differ (~0.3–1.8% of supervised positions) produces large contrasts. This survives opposing credit on all later tokens, and produces errors on problems both writers solve unaided (Tables 3, 11).
4. **Advice and filtering (§5–6).** Filtering a teacher's choices for correctness makes a coin-flip user suggestion correlated with correctness, in either direction depending on the teacher (Eq. 5, Table 4). Students trained on the retained traces with the original suggestion ("Keep") are more sensitive to misleading advice than students trained with a re-randomized suggestion ("Redraw"). The accuracy trade-off nearly cancels at 50% advice reliability (Tables 5, 27; Fig. 3).

## Strongest contributions

- **Clean, auditable construction.** I recomputed the Fig. 1 marginals. Summed over displays, both histories give 5 units to each program after `Answer` and 3 after `Solution`. Conditionally, the split is 4:1 versus 1:4. This makes the underspecification point concrete.
- **A falsifiable quantitative prediction.** The Eq. 3 boundary ρ = 1−q is tested by moving q at fixed ρ (Table 2). The odds check out: 5:9 and 7:3 after the favoured tag, 5/81 and 7/27 after the other tag (App. A.2).
- **Good controls.**
  - The j+1 reweighting is a principled near-null, since no branching occurs there (§3.1). It yields ≈0 (Table 3) and 2 versus 1,034 joint errors (Table 11).
  - The symmetric-writer control for the inference swap correctly shows that decoding redirection exists without preferential training (l. 288–294).
- **Candid reporting.** Failed predictions are kept in the main text: Oppose ≈ 0 in §5.1, the teacher sign in Table 4, and failed equivalence in Table 9. Pre/post-hoc status is disclosed (App. A, E), as are the null GenSelect intervention and the failed whole-workload test (App. F).
- **Eq. 5 with Table 4 is a useful small result.** Verification can enrich advice toward either sign depending on the teacher. I verified all four "advice right after filtering" entries, e.g. 97.70/(97.70+41.74) = 70.07%.
- **Actionable recommendations (§8).** Log candidate order and grades, and randomize cues after acceptance.

## Weaknesses (priority order)

**1. Section 5.2's central interpretation is weaker than the framing (major; insufficiently supported / misleadingly written).**
- The intro (l. 71–76) and conclusion present Keep as transmitting a filter-induced association. Table 5/22 shows the Remove baseline, trained without any suggestion, is *as sensitive or more*:
  - Qwen: S = 22.54 (Remove) versus 19.23 (Keep).
  - OLMo: 14.96 (Remove) versus 18.25 (Keep).
  - Keep−Remove intervals include zero for both models.
- The data therefore show that **Redraw reduces** sensitivity. They do not show that Keep *adds* sensitivity. This is essentially the mechanism of Wei et al. (2023): train on opinions uncorrelated with correct targets.
- The paper acknowledges this at l. 444–449, but the abstract and intro do not reflect it.
- The Eq. 5 filtering account is elementary selection bias. Its novelty lies in the demonstration, not the mechanism.

**2. The free-generation effect in §2 is largely a greedy-decoding phenomenon (major; scope not stated in the abstract).**
- Under an ideal fit with sampling, each program has probability 1/2 (l. 107–110).
- Table 8's "Mix", which samples the heading at 5/8:3/8 and then applies greedy forced contrasts, gives −1.4 to 12.9 pp. The free greedy C is 21.6–72.5.
- The forced-heading reversal is robust. The headline "teach opposite mistakes" in unforced use is not, except under greedy decoding.
- The abstract never says "greedy", and no sampled-decoding evaluation is reported.

**3. Evidence of real-world relevance is thin (major for significance).**
- All central distributions are constructed (Limitations, l. 572–575).
- The one observational check largely fails. On OpenMathReasoning GenSelect, randomizing the first disputed label changes the order gap by ≤0.6 pp (l. 301–303).
- The token-specific follow-up is an exploratory pilot on a subset selected after seeing an effect (App. C, l. 1080–1082).
- The whole-workload test misses the authors' own criterion (App. F).
- The paper thus establishes existence under controlled credit assignment, not that practical pipelines induce such skews.

**4. §4's "commitment" interpretation is confounded (moderate).**
- By the paper's own counting argument (§3.1), tokens after j lie under distinct prefixes. "Opposing credit after j" therefore never competes at the same decision. It can only act through shared parameters, while the chosen program remains copyable from the prompt.
- The authors concede that matched-gradient and matched-update comparisons fail to establish an advantage for j (l. 257–260; App. B, l. 983–994).
- The 98.6% inference swap is similar for symmetric writers (2,202 versus 2,196), so it demonstrates copying dynamics rather than a training effect.
- The existence claim stands. The mechanistic reading ("how far a single decision reaches") should be softened.

**5. Statistical resolution and forking paths (moderate).**
- Evaluation conflicts are reused across a sequence of adaptively designed experiments (App. A, l. 761–776; Limitations, l. 590–597).
- Seed uncertainty is bootstrapped from 3 or 5 seeds. With 3 seeds there are only 10 distinct multisets, so the seed component of intervals such as Table 3's is coarse. Per-seed ranges (as in Table 25) would be more informative.

**6. Internal inconsistency (minor; error or miswriting).**
- l. 138–140 says "the pattern" occurs in 1,764 of 4,590 SQL comparisons versus 90 of 1,152 APPS comparisons.
- Table 1 gives 408+680+373+537 = 1,998 (SQL) and 77+31 = 108 (APPS), summing to 2,106.
- 1,764+90 = 1,854 matches the exact-copy subset in the next sentence. The sentence mislabels which event it counts.

**7. Presentation (moderate).**
- The prose is extremely compressed and relies on idiosyncratic terms ("writer", "history", "slot", "family", "opportunity") without definitions.
- The paper strings together roughly a dozen experiments, several of them pilots. Fig. 1 and §3.2 are hard to parse without App. A.1–A.2.
- The central thesis would be clearer with fewer main-text experiments and a glossary.

## Questions for the authors

1. What happens to Table 1 and Table 5 effects under temperature sampling (e.g., T = 0.7, several samples per prompt)?
2. Given Remove ≥ Keep in sensitivity, what result would distinguish "the filter transmits an association" from "adaptation on proposals induces advice-following, which Redraw suppresses"? Would Remove−Redraw be the more honest headline contrast?
3. Please correct or explain the 1,764/90 counts at l. 138–140.
4. How many distinct seed resamples underlie the Table 3 intervals? Can you report per-seed minima for Table 3, as Table 2 does?
5. What minimum order-gap change could the GenSelect label-randomization detect? Is ≤0.6 pp an informative null?
6. Could Mistral's negative advice effect (Table 4) reflect lexical priming against the mentioned letter rather than contrarianism? The "Mention" control in Table 19 is −1.01, which argues against this. Please discuss.
7. In §4, how can continuation credit under distinct prefixes "oppose" the j decision other than through parameter sharing? Does the result hold when proposals are removed at test?

## Suggestions for revision

- State greedy decoding and constructed credit in the abstract. Move Table 8's Mix column into §2.
- Reframe §5.2 around Remove/Redraw and position it explicitly against Wei et al. (2023). Keep Eq. 5 and Table 4 as the distinctive contribution.
- Replace "how far a single decision reaches" with an existence claim. Move the inference-swap discussion next to the symmetric control.
- Move the GenSelect pilot and App. F material out of the main narrative, or label them plainly as null or exploratory.
- Add a terminology table, and expand §3.2 with a worked numeric instance of Eq. 3.

## Most decisive checks from the text

- **Tables 5/22: Remove versus Keep.** This single comparison determines whether §5.2 shows transmission or suppression. It supports suppression.
- **Table 8: Mix versus Free.** This shows that §2's unforced effect depends on greedy decoding.
- **Arithmetic checks.** I recomputed Fig. 1, Eq. 3 odds, Eq. 5 against Table 4, C for BIRD·Qwen from Table 7 (49.35 and −56.45), Table 5 differences, the break-even values (10.73/21.84 = 49.1%; 9.62/19.93 = 48.3%) and the App. E identity. All are consistent. The only inconsistency is weakness 6.

## Not checked

- I could not verify any result requiring computation: no code or data was supplied.
- I cannot confirm several 2026 citations (e.g., Qu et al.; Hu and Qu; Baldelli et al.; Ren et al.) from memory.
- My novelty assessment relies on memory. I know of no prior work isolating matched-marginal conditional credit in verified SFT in this way, but I am uncertain.

## Limitations and ethics

- The limitations section is candid and largely adequate. It should add greedy-only free-generation scope and the Remove result.
- No human subjects are involved. Execution sandboxing is noted.
- AI assistance is disclosed (l. 608–612), consistent with ACL policy. It does not affect my assessment.

## Reproducibility

Hyperparameters, seeds, dataset hashes, filtering rules and bootstrap procedures are unusually detailed (App. A–E). However, the pipelines are intricate (weighted rows, tag constructions, teacher factorial screens), no code is provided, and greedy outputs are acknowledged to vary with batching (l. 791–792). **Reproducibility: 3/5.**

## Scores

- **Soundness: 3.5/5.**
  - Strengths: the experiments are carefully controlled, the arithmetic is consistent, and negative results are reported.
  - Limits: interpretive claims in the abstract and intro exceed the §5.2 evidence; the §2 deployed-behaviour claim depends on greedy decoding; the §4 mechanism is confounded; and evaluation reuse with few seeds limits resolution.
- **Excitement: 2.5/5.** The conceptual core (SFT fits conditionals; filtering creates selection correlations; uncorrelated cues reduce sycophancy) is largely expected. Real-pipeline relevance is not shown. The Table 4 sign result and the §8 auditing recipe are the most useful takeaways.
- **Overall: 3.0/5 (Findings).** This is a technically careful existence study with useful logging recommendations. Its novelty is limited relative to Wei et al. and to general shortcut-learning work, some framing is misleading, and the presentation is very dense.
  - **Potential after revision: 3.5**, with honest reframing of §5.2, sampled-decoding results and a clearer exposition. Strong evidence that a real verified pipeline induces such skews would move it higher.
- **Confidence: 4/5.** I checked the main reasoning and arithmetic carefully. I could not verify computation or some recent citations.
- **Oral presentation potential:** Limited in the current form. The Fig. 1 example is memorable and could anchor a good talk, but the paper's breadth and density suit a poster better.
