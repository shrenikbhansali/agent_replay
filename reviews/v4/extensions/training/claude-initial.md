# Review: "One Token of Training Credit Can Decide When a Model Copies the Wrong Program"

**Core claim in one sentence:** When two passing training solutions share a prefix, teacher-forced credit at the first differing token installs a slot preference in a suggestion-reviewing "writer". That preference largely determines which failing proposal the writer copies on held-out conflicts, even when every later token is credited toward the opposite slot.

## Summary

The paper trains LoRA "writers" (Qwen3-8B, OLMo 3 7B) to produce a solution given a problem and two anonymous proposals. On training ties with two passing solutions x = u a v and y = u b w, the authors move loss weight between the two display orders while keeping the following fixed:

- every training string,
- every token's total weight per microbatch,
- the batch composition.

The arms are:

- **ALL**: weight from the first difference j onward.
- **FIRST**: weight only at j.
- **LATER**: weight strictly after j.
- **NEXT**: weight only at j+1.
- **OPPOSED**: j favors one slot and all later tokens favor the other.

The outcome is the contrast C (Eq. 3) between order gaps on held-out one-passer conflicts.

Main results:

- **Text-to-SQL and APPS (§3).** FIRST reproduces most of ALL (35–75 pp), while NEXT and LATER stay near zero (≤4.9 pp). OPPOSED tracks the first-difference assignment.
- **Transfer (§4).** The effect holds with new proposers (Mistral, Granite) on HumanEval+ and MBPP+.
- **Arithmetic (§5).** The effect holds on arithmetic expressions, including computing wrong values that do not appear in the input. It also passes to a student trained on verified demonstrations.

Further sections show three things:

- **§6.** Whole-reply equal credit with a heading can still teach a slot preference under greedy decoding.
- **§7.** A cheap "shared label" fix reduces the contrast but does not beat whole-reply redraw.
- **§8.** On OpenMathReasoning GenSelect, changing one logged label barely matters, while reordering inputs shifts accuracy.

## Strongest contributions

1. **Clean causal design.** The four-row construction (p. 2, l. 114–126) fixes inputs, targets, and per-token totals. Eq. 2 correctly shows that, at fixed parameters, the F−L loss difference under FIRST reduces to a logit-difference contrast at a shared prefix.
   - I re-derived Eq. 2 and the |B| ≤ m−1 bound (App. B). Both are correct.
   - These are mathematical statements about the objective. The authors correctly flag that post-training behavior is empirical (l. 148–150).

2. **The 2×2 factorial is internally consistent and decisive within its regime.** From Table 7, APPS·OLMo:
   - ALL: G_F = 88.9−20.3 = 68.6 and G_L = −68.6.
   - OPPOSED: 67.7 and 28.5−81.2 = −52.7.
   - This gives column shifts of 121.4 and 136.3, and row shifts of 0.9 and 15.8, matching Table 9 and the text (l. 197–204).
   - The NEXT control moves essentially the same number of weights (Table 6: 1456 vs 1448 SQL; 440 vs 440 Python) and gives ~0. This rules out a "more weight changed" explanation.

3. **Pre-registered transfer test (§4, App. D).** The test was fixed before new proposals were generated. It holds across seeds and adjusted intervals (Tables 20–21). This is the strongest evidence against overfitting to development cohorts.

4. **The heading and tag constructions (§6, App. E–G) are clever and instructive.**
   - I verified the eighths table: marginals of heading, program, and complete reply (pooled over displays) all match, yet greedy decoding favors opposite slots.
   - The Mix column reproduces: 5/8·49.3 − 3/8·56.4 ≈ 9.7.
   - The ρ-sweep crosses where Eq. 4 predicts (ρ = 3/4; Table 28).
   - Together these show convincingly that count-based audits of training data can miss a learned positional association.

5. **Unusual candor about negative and limited results.** Examples include §7 ("little basis for preferring a more complicated training rule"), Table 44 baselines, the Mistral APPS failure (App. C.1), and the chronology disclosures (App. A, Table 45 caption).

## Weaknesses (priority order)

**1. The "opposing credit" framing overstates what the experiment opposes (moderate; misleadingly written, not false).**
- After j, each continuation token is almost fully determined by the response prefix plus the proposals: the writer just continues copying the program it started.
- Credit on these tokens therefore mostly teaches a slot-agnostic skill ("continue what you began"). It carries little information about which slot to choose.
- So the OPPOSED result is close to what teacher forcing implies for a near-pure copier. The only genuinely ambiguous decision is at j.
- The paper gestures at this (l. 59–61, l. 145–147) but the abstract and title present it as one token beating ~30–110 opposing tokens.
- The non-zero later coefficients (APPS·OLMo 4.17 pp, Table 11; Mistral APPS 12.1 pp, Table 17) suggest later credit matters exactly when continuations are less deterministic.
- A test where post-j tokens are genuinely ambiguous would sharpen the claim. Candidates: repair-heavy targets, or targets that combine the two proposals.

**2. The regime is near-total copying, which limits scope (moderate).**
- Exact reproduction of a proposal is very high: >96% in §8; Table 15 Good+Bad ≈ 96–99% for SQL Qwen; Table 35 shows 6,703 of 7,002 disagreements are exact copies.
- The paired error is then almost definitionally a slot-selection outcome.
- The Limitations section acknowledges little evidence for combining suggestions. Still, the general title ("when a model copies the wrong program") would be better matched by analysis of the non-copy subset, which the paper has (Table 35 "other 299 differences").

**3. Practical significance is modest, and §8's headline is secondary and post hoc (moderate; insufficiently supported as an abstract claim).**
- The trained writers are dominated by trivial baselines:
  - Table 44: the fixed priority with a visible check beats every writer's mean accuracy on every panel (e.g., APPS 59.8 vs ≤51.9).
  - §4: returning Mistral's proposal scores 73.6% vs 69.7%/67.9%.
- On natural logs, changing one label moves the gap 0.5–0.6 pp (l. 461–463).
- The abstract reports the §8 released-order gain of +3.2 (Qwen) and +0.8 (OLMo). However, App. L states the primary joint criterion failed (OLMo interval [−12.0, 24.7]), and Table 45 labels the emphasis on gains as retrospective.
- Training also leaves OLMo ~7 points below its unadapted base (Table 5). This deserves explanation.

**4. The student-transfer claim is a whole-reply tie rule, not a one-token result (minor–moderate; misleadingly written).**
- In §5 and App. K, the two students differ only in which display is paired with which verified reply. This is exactly "first-passing vs last-passing" whole-reply selection.
- The data are also heavily filtered: 2,462 of 3,440 retained, all in the predicted direction.
- App. L acknowledges that this "cannot locate the effect at one token". The abstract sentence ("every step passes an arithmetic check") should say the same.

**5. Inference is coarse, with many forks (minor, given the effect sizes).**
- There are three seeds, resampled with replacement.
- BIRD has 11 evaluation databases as bootstrap clusters at 99.17% quantiles, so coverage is questionable.
- Many follow-ups are post hoc (Table 9, conditional rates in App. I, §8 subsets).
- The primary effects (≥35 pp, Rev. = 0) are large enough that this does not threaten the core conclusion. It does matter for the smaller §7 and §8 claims.

**6. Presentation (moderate for an ACL audience).**
- The main text compresses five studies into terse declarative sentences.
- Key quantities (G, C, "conflict", "paired error", Solo/Pair/Copy) require cross-referencing across pages.
- There are 45 tables.
- §§6–8 dilute the central contribution. I would move §7 to an appendix and expand the intuition for weakness 1.

**7. Related-work gaps (minor).** I cannot verify most of the 2026 citations; I would add better-known precedents.
- Positional or order bias in multiple-choice selection should be discussed, e.g., Zheng et al. on LLMs as non-robust multiple-choice selectors, and Pezeshkpour & Hruschka on option-order sensitivity. I am fairly confident both exist.
- Work on high-entropy "forking" tokens dominating RL with verifiable rewards appears relevant. I am less certain of exact citations here.
- The prefix-tree KL decomposition is the standard chain rule and should be presented as such.

## Questions for the authors

1. What is the paired-error rate (both orientations) for two independently seeded *symmetric* writers? This would be a null for Table 1 beyond NEXT and LATER.
2. Restricted to held-out conflicts where neither assisted output is an exact copy, does C_FIRST remain positive?
3. How many held-out conflicts have an empty common prefix between proposals, and how does the effect behave there?
4. Why do both §8 OLMo arms fall ~7 points below the base model? Does this interact with the reversal effect?
5. Does the slot preference survive temperature sampling? §6 suggests the decoding rule matters.
6. Do effects persist with full fine-tuning or multiple epochs, or are they tied to one-epoch LoRA?
7. In Table 11, is the larger later coefficient on APPS·OLMo associated with less deterministic continuations, measured for example by teacher-forced loss after j?

## Suggested revisions

- Reframe "opposing credit" around the ambiguity of the decision rather than token count. Report per-token teacher-forced entropy or loss at j versus later positions.
- Move the §8 released-order gain out of the abstract, or label it secondary and post hoc. State the failed primary criterion explicitly.
- Clarify in the abstract that the student transfer uses whole-reply display assignment.
- Add a short non-copy-subset analysis.
- Consolidate §7 into the appendix and add a schematic summary table of all arms.
- Add the missing position-bias literature.

## Limitations and ethics

The Limitations section is fairly complete: tokenizer dependence, greedy decoding, imperfect graders, and shared backbones. It should also state the near-pure-copy regime and the dominance of simple baselines.

Ethical risk is low. Executing untrusted code is noted. The extensive AI assistance in design and drafting is disclosed. This is appropriate and not a merit issue, though it reinforces the need to verify numbers.

## Reproducibility

Hyperparameters, seeds, masks, filtering, and graders are documented in unusual detail (App. A.2, Table 6). However:

- No code, data, or the referenced "anonymous supplement" was provided to me, so I could not check masks, digests, or bootstrap code.
- The authors state that generated programs, weights, and per-item records will be withheld (Ethics). This limits independent replication of the event counts.

All my checks were arithmetic on reported tables; I reran nothing.

**Most decisive check performed from the text:**
- I reconstructed the 2×2 factorial (§3, Table 9) from the absolute accuracies in Table 7, along with C for §4 Qwen (64.1).
- I confirmed that the event counts in Table 1 equal the per-task sums in Table 12 (e.g., 403+392+239 = 1,034; 188+168+100 = 456).
- I confirmed the token shares in Table 6 (1,456/81,268 = 1.79%; 440/141,542 = 0.31%).

All are consistent.

**What would change my judgment:**
- Excitement would rise with evidence that the effect persists in a repair or non-copy regime, or at meaningful magnitude under realistic tie rules.
- Soundness would fall if a symmetric-seed null produced paired-error rates comparable to FIRST.

## Scores

- **Soundness: 4.0.** The controls are well designed, the arithmetic and derivations check out, and the effects are large with zero reverse events. Deductions: interpretive overreach in the framing, coarse seed and cluster inference, and post-hoc secondary claims.
- **Excitement: 3.0.** The localization result and the count-audit counterexample are instructive. However, the mechanism is fairly expected for copying writers under teacher forcing, and practical impact is shown to be small.
- **Overall: 3.5 (borderline conference).** This is a careful, honest empirical paper with a crisp central finding. Its dense presentation, narrow regime, and limited practical stakes hold it back. With reframing and clearer writing, it could reach 4.0.
- **Confidence: 4.** I checked the main arithmetic and derivations carefully. I could not verify the supplement or the recent citations.
- **Reproducibility: 3.** The documentation is excellent, but code, data, and outputs are unavailable or withheld.

**Current recommendation:** 3.5. **Potential after revision:** 4.0.

**Oral potential:** Modest. The 2×2 factorial and the heading construction make a good talk, but the density of the current draft would need substantial distillation.
