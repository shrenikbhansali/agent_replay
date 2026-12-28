# Review: "One Token of Training Credit Can Decide When a Model Copies the Wrong Program"

**Core claim:** When two passing programs tie in training, the display slot that receives loss credit at the first token where the programs diverge largely determines which slot a fine-tuned proposal-reviewing model copies on new problems. This holds even when all later tokens credit the opposite slot.

## Summary

The paper fine-tunes "writers" (Qwen3-8B and OLMo 3 7B, LoRA, one epoch, three paired seeds) that receive a problem and two anonymous candidate programs. On ties the four teacher-forced rows are held fixed, and only per-token loss weights change. Under this design, each token's total weight per answer stays at two, and only its association with display order varies (§2, table at l.108).

Treatments place the slot preference at:
- the first difference *j* (FIRST),
- *j*+1 (NEXT),
- all tokens after *j* (LATER),
- all tokens from *j* onward (ALL),
- *j* against all later tokens (OPPOSED).

The outcome is C, half the difference in order gaps between the F and L histories (Eq. 3), measured on held-out conflicts where exactly one proposal passes.

Main results:
- **First difference vs. neighbors.** FIRST reproduces most of ALL (35–75 pp), while NEXT and LATER are near zero (Fig. 2, Tables 7, 9).
- **Opposition.** OPPOSED keeps the FIRST direction against roughly 31 or 110 opposing later tokens per decision.
- **Paired errors.** Both writers solve a problem unaided, then fail in opposite predicted orders, with zero mirror events (Tables 1, 11).
- **Transfer.** The effect transfers to new proposers on HumanEval+ and MBPP+ (§4).
- **Inference swaps.** Exchanging the emitted token at *j* across display orders swaps grades in 98.6% of unequal pairs (§5).
- **Whole-reply balance.** Balancing whole-reply credit does not prevent slot learning when an innocuous heading carries the association (§6, App. E/G).
- **Practical attenuation.** A one-label "Shared" fix attenuates the contrast but does not clearly improve utility (§7).

## Strongest contributions

1. **Clean matched-marginal design.** Training strings, inputs, and per-answer token totals are identical across arms, so the manipulated quantity is precisely an association between display and target at selected positions. Eq. 2 checks out: F−L summed loss at a FIRST tie is −2[d(P_xy u) − d(P_yx u)], with the normalizer cancelling. The NEXT control equalizes the number of modified weights (Table 6: 1456 vs 1448 positions in SQL; 440 vs 440 in Python).
2. **Large, consistent effects with honest controls.** Signs agree in every seed and panel, mirror events are essentially absent, and alternative grading (Tables 13, 31, 36) does not change conclusions.
3. **Quantitative confirmation in the tag study (App. E).** The idealized conditional learner predicts a crossover at ρ = 3/4 (Eq. 4: ρ/(3(1−ρ)) = 1). Table 27 shows the program effect changing sign between 5/8 and 7/8 in all six panels, with estimates near zero at 6/8 (−6.5 to +12.1 pp). This is a non-trivial prediction that the data meet, though only in a single-seed sweep.
4. **The §6 construction.** It shows that counts of how often each program receives credit (per position, per program, per reply) cannot reveal a learned slot preference. I verified the eighths table: heading marginals are 5/8 vs 3/8 in both histories, each program has mass 1/2, and per-program reply totals across displays match.
5. **Candor.** The paper discloses its chronology (App. A), the failed Mistral-APPS unaided panel (App. C.1), and the tokenizer warning, and states that the utility comparison favors simpler baselines (§7, Table 5).

## Weaknesses (priority order)

**1. The mechanism may be more predictable than framed (moderate; affects excitement more than soundness).** The writers are overwhelmingly copiers. Exact copy of a proposal occurs in 6,703 of 7,002 disagreements (§5), and Tables 14 and 17 show high copy rates. Once a copying model has emitted u·a, every later target is nearly determined by the prefix. The only position where the slot is informative and the loss is non-trivial is *j*.

A strong alternative account therefore runs as follows: the LATER and NEXT nulls arise because continuation tokens carry little loss or gradient for a copying model, so credit at *j* dominates simply because that is where the gradient is. On this account there is no special role for a decision-versus-continuation structure. The paper gestures at this point (l.191–192: "a small fraction of labels need not represent a small fraction of the training gradient") but reports no per-position loss or gradient shares. I found none in App. B or C.

This does not falsify the claims, but it limits what the experiments show about *why*. Reporting the share of the F−L gradient norm, or the loss at *j* versus later tokens at initialization and across the 260/108 updates, would distinguish "credit goes where the loss is" from a richer account. *(Requires training logs I do not have.)*

**2. The §5 inference result is close to implied by copying, and the abstract's comparison overstates it (moderate; misleadingly written rather than false).**
- If both free outputs reproduce the two proposals, which share the prefix u, then swapping the token at *j* hands each context the other proposal's branch, and a prefix-consistent copier continues it.
- Swapping at *j*−1 is a no-op because the tokens agree.
- Swapping at *j*+1 splices incompatible branches (l.318–319 concede this).

So "98.6% versus 5.1% one step later" (abstract, l.017–020) does not test the training claim, and the *j*+1 condition is not a like-for-like control. The more informative evidence is the 299 non-exact disagreements, 276 of which exchange grades (App. H). I suggest re-framing §5 as a check that the writer commits at *j*, and removing the *j*+1 contrast from the abstract or qualifying it there.

**3. Headline incidence uses union-over-fits framing (minor to moderate; misleading).** "456 of 957" (abstract) counts problems with the event in *at least one* of six fit pairs. The per-opportunity rate is 1,034/5,742 = 18%, and only 10 problems show it in every fit (Table 11). The abstract also omits that the 957 are a pre-selected subset of conflicts with exactly one passing proposal. Both numbers are in the paper; the abstract should state the per-fit rate and the conditioning.

**4. Practical relevance is weakly established (moderate; limited scope, acknowledged).**
- **Artificial training mix.** Training deliberately retains about 70% ties (l.150), in a small, artificial mix: 520/216 problems with sole winners subsampled to 78 per group.
- **Weak writers.** The writers are worse than trivially returning the stronger proposer. In §4, Mistral's proposal alone scores 73.6% versus 69.7%/67.9% with suggestions. In Table 5, every Log mean lies below the Solo reference.
- **Regime.** The phenomenon is thus demonstrated in a regime where the writer is essentially a biased selector.
- **The realistic test is thin.** §7 tests a log that consistently takes the first or last passing solution, but uses one seed.
- **Prespecified utility criterion fails in half the panels.** App. I states that the worse-order gain's lower bound must exceed zero. Table 37 shows this fails for BIRD·Qwen [−0.6, 2.0], Spider·OLMo [−0.1, 3.5], and APPS·OLMo [−0.1, 4.2]. The main text (l.400–402) reports only that point estimates increase in all six comparisons. This should be stated explicitly in §7.

**5. Inference with few clusters and seeds (minor for main claims, material for nulls).**
- **Cluster counts.** BIRD intervals resample 11 databases and Spider 20. The seed bootstrap draws from three values.
- **Main effects.** These are 35–75 pp, so their direction is safe.
- **Null claims.** Claims about NEXT and LATER rest on wider intervals. APPS·OLMo NEXT is [1.0, 6.0], excluding zero, and the LATER coefficient there is [1.17, 7.29] (Table 10).
- **Interactions.** The ALL − FIRST − LATER remainder is not estimated precisely.

The paper reports these numbers. However, the text phrase "largely removes the effect" should be accompanied by a clear statement that small suffix effects exist.

**6. Scope of transfer (minor).**
- **Untested domains and proposers.** Transfer (§4) covers only Python. Training data are unchanged, and SQL proposers still share backbones with the writers.
- **Larger writers.** Results at larger scale are single-seed and descriptive (Table 18), and one of nine panels is uninterpretable (Mistral APPS, 0% unaided).
- **Decoding.** All results use greedy decoding, and §6's argument explicitly depends on greedy decoding (l.355–357). No sampled-decoding check is reported.

**7. Readability (moderate for an ACL audience).** The prose is extremely compressed and uses idiosyncratic terms ("writer", "history", "fit", "panel", "Solo", "Pair"). Many essential definitions (the C sign convention for OPPOSED, the bootstrap unit, what Table 1 rows condition on) appear only in captions or appendices. Section 7 in particular is hard to parse without App. I.

## Questions for the authors

1. What fraction of the F−L loss gradient (or of total loss) comes from position *j* versus later positions, at initialization and at the end of training? Does this share predict C across panels?
2. Does the paired-error pattern persist under temperature sampling (e.g., T = 0.7, several samples), in the main token study as well as in §6?
3. In §7, what is C_Log at natural tie rates (sole winners not subsampled), and with ≥3 seeds?
4. For the 299 disagreements where outputs are not exact proposal copies, how do exchange rates at *j* versus *j*+1 compare?
5. Is the training code released, given that generations, weights, and per-item records are withheld (l.483–484)?
6. Why does Table 16 give a Qwen ratio of 31.2 when Table 9 gives 31.3 with the same tokenizer? I assume this is a seed-1-only difference.

## Suggestions

- Add the gradient/loss decomposition from Q1. It is the single analysis most likely to sharpen the mechanistic claim.
- Re-frame §5 as a commitment check, and drop or qualify "5.1% one step later" in the abstract.
- Report per-fit incidence alongside union counts in the abstract and Fig. 1.
- State the prespecified §7 criterion outcome (3/6 panels pass) in the main text.
- Move the definitions of C under OPPOSED and the Table 1 conditioning into §3. Add a short glossary.
- Consider discussing related work on high-entropy or "forking" tokens dominating learning. I recall work on forking paths in text generation and on high-entropy minority tokens in RL for reasoning (both around 2024–2025), but I am not certain of exact citations. These are close in spirit to the localization claim.

## Most decisive check from the text

I recomputed C from the absolute accuracies in Table 7. Examples:
- BIRD·Qwen FIRST: G_F = 95.7 − 58.8 = 36.9 and G_L = 61.6 − 95.0 = −33.4, so C = 35.15, matching 35.14.
- APPS·OLMo NEXT: C = 3.4, matching.

I also confirmed the following:
- The counts sum correctly: 460+305+192 = 957; 403+392+239 = 1,034; 188+168+100 = 456; 6,905/7,002 = 98.6%; 357/7,002 = 5.1%; Table 33 column sums give 11,484, 7,002, and 6,584.
- Table 6 ratios reproduce Table 9: 45,480/1,456 ≈ 31.2 and 48,206/440 = 109.6.
- The eighths table in §6 has the claimed matched marginals.
- Eq. 4's crossover at 3/4 aligns with Table 27.

Internal consistency is excellent. What remains unchecked requires training logs (Weakness 1) and sampled decoding (Q2).

## Limitations and ethics

The Limitations section is unusually complete: unknown prevalence of the tie conventions, greedy decoding, backbone sharing, weak grader correctness, tokenizer dependence, and no circuit claim. It should add that the writers underperform a fixed-proposer baseline, and that the effect is shown for copy-dominated aggregators. Ethical risk is low. Sandboxed execution is noted. Withholding weights and records reduces auditability, and the reason for withholding is not stated.

## Reproducibility

Hyperparameters, seeds, dataset revisions, filtering, grading rules, and bootstrap details are thorough (App. A). The paper notes greedy nondeterminism across runs (App. H: no weight digests match on retraining). No code or data were provided for this review, and the paper states that generations, weights, and per-item records are withheld. Code availability is unclear.

## Scores

- **Soundness: 4/5.** The design is clean, controls are well chosen, the arithmetic is consistent, and effects are large and replicated across seeds and panels. Deductions are for framing of §5, the under-reported utility criterion, and the absent gradient-share analysis that would discipline the mechanistic interpretation.
- **Excitement: 3/5.** The result is precise and generalizable as a warning about tie-breaking in aggregation SFT, and the tag-crossover experiment is elegant. However, the core localization is partly expected for copy-dominated writers, and practical stakes are not demonstrated: the writers underperform trivial baselines and the fix gives marginal utility.
- **Overall: 3.5/5 (borderline conference).** This is technically careful work with a transferable lesson, held back by scope and presentation.
- **Potential after revision: 4.** This assumes gradient-share evidence, sampled-decoding robustness, a clearer §5/§7 framing, and substantially improved readability.
- **Confidence: 4/5.** I checked the derivations and much of the arithmetic. My novelty assessment relative to recent token-credit work relies partly on memory.
- **Reproducibility: 3/5.** The paper specifies the setup in detail but withholds artifacts, and greedy replay is nondeterministic.

**Oral presentation potential:** moderate. The OPPOSED result and the tag-crossover sweep make a compelling, visual story. The current prose density would need substantial translation for a talk, and the practical payoff is modest.
