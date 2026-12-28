## Contribution type

Inferred: a methodology and evaluation-theory contribution. It has three parts:

1. A constructive demonstration that cross-question dependence in "uniform" option shuffling can change benchmark winners.
2. Finite-sample and asymptotic bounds on this effect.
3. An exact single-file audit, with a supporting proposition.

I judge it on those terms rather than as a new benchmark or model.

## Paper summary

Benchmarks sometimes promise that answer options are shuffled uniformly per question. That guarantee fixes each model's expected accuracy. It says nothing about how shuffles are coupled across questions, so the probability of being the sole winner on one shared test file can change. The authors build a sampler from the designated model's own answers over all permutations, using no keys and no rival outputs. Orders on each question are ranked by how often they elicit the model's modal answer. One coin for the whole test chooses between a "frequent-answer" branch (heads, p = 2/3) and a "rare-answer" branch (tails), with the per-order marginal kept exactly uniform (Eq. 2).

The authors enumerate all 221,064 displays for 10 open models on ARC-C, OpenBookQA, a balanced MMLU subset and CSQA, and compute exact or bracketed win probabilities. On six-model MMLU-B, Mistral Small 24B averages 1.58 points behind Qwen3 14B. Its strict-win probability rises from 3.3% to 65.7%: it gains about 1.5 points on heads and loses about 7.8 on tails. The criterion (independent ≤10%, coordinated ≥50%) is met in 6 of 8 field/benchmark conditions for Mistral.

The authors then propose a two-recheck exact binomial test. It counts, among split triples, how often the file's answer is the odd one out. It flags the sampler with 75–99.9% power when applied to the designated model, and near-nominal rates with an outside reference model (Table 2). Proposition 1 shows that, for monotone frequency-based samplers, winning while staying unflagged vanishes as n grows.

## Summary of strengths

1. **Clean, correctly framed conceptual point.**
   - The paper separates two guarantees: marginal uniformity, which fixes μ_j (p. 2), and cross-question independence, which governs winner probabilities (Eq. 1).
   - Figure 1 conveys the mechanism immediately: the same mean, but a bimodal gap distribution.
   - The pairwise-independence bound (Eq. 5) shows that limited independence already caps reversals.
   - This is a useful reminder for anyone reporting single-run leaderboards.

2. **Mathematics checks out where I verified it.**
   - Eq. 5: with nδ = −22.58 and V = 157.85, V/(V+(23.58)²) = 157.85/713.87 = 22.11%, as stated. √157.85 = 12.56 matches Table 13.
   - Eq. 6: 3(s−r_a²) − (s−r_a²) − 2r_a(1−r_a) = 2(s−r_a), which is zero in expectation under the null.
   - Appendix B.2: the bound r_a − s ≤ (K−1)/(4K) gives 3/16 at K = 4, hence 1.1875 versus 1/p = 1.5.
   - Figure 1 branch means are consistent: (2/3)(1.54) + (1/3)(−7.84) ≈ −1.58.

3. **Exact computation instead of Monte Carlo.**
   - Probabilities come from integer generating-polynomial products (Appendix B.1). The union/min inclusion bounds are applied within branches before mixing, never assuming independence across rivals.
   - A second implementation uses round-down lower bounds.
   - Intervals in Table 1 are therefore deterministic brackets, which the caption clarifies.

4. **Unusually candid reporting of selection and failures.**
   - §3 ("What was chosen after seeing results?") discloses that Mistral and the rule were fixed after a grade-based pilot on three of the four primary conditions.
   - Failures are reported (CSQA-6, OpenBook-10), along with all 64 target/field rows (Tables 7–8) and the Appendix G decision history.

5. **Serious treatment of a real measurement confound.**
   - §3.3 and Appendix E take bfloat16 logit ties seriously. They bound win probabilities over *any* consistent tie resolution, including with recomputed sampling rules (Table 17).
   - The result is that two reversals (ARC-C-6, OpenBook-6) are certified regardless of tie handling.

6. **A simple, exact, key-free audit.**
   - The recheck test (§4.1) is valid by a clean exchangeability argument.
   - Eq. 6 makes it the natural dual of the construction.
   - Practical cost limits are quantified (Table 19), and an explicit evasion example is given (Appendix A).

## Summary of weaknesses

Two issues most affect my judgment. The first is the gap between the constructed threat and actual evaluation practice. The second is the fragility of the empirical reversals.

1. **Threat model and practical significance (fundamental to excitement).**
   - The uniform-marginal constraint only defeats an auditor who inspects many files (intro, ll. 31–37). For anyone who sees one file, as in §4, the file is indistinguishable from one produced by an evaluator who *always* uses the heads branch, i.e. plain favorable-order selection. That is the setting of prior work on choosing displays (e.g., Fatemi et al., cited).
   - The audit would flag both equally, since it tests over-agreement in the file. So the distinctive "every permutation remains equally likely" property matters mainly for a repeated-file auditor. The paper does not argue that such auditors exist, nor that leaderboards are decided by a single shuffled file with an unpublished seed.
   - The Limitations state "possibility, not prevalence." I respect that. Still, the reader is left unsure which real evaluation workflow this changes, beyond the (sensible) advice to publish seeds and samplers.
   - The core statistical fact is classical extremal-dependence reasoning (cited: Puccetti & Wang): fixed marginals with a non-product joint law give very different tail-event probabilities. The novelty is in the application and the key-free selection statistic.

2. **Empirical reversals are narrow and partly sensitive to ties.**
   - The effect needs a target within roughly 1–2 points of the leader (Table 9). Only 9 of 64 target/field rows pass (Tables 7–8): 6 for Mistral and 3 others.
   - The "6 of 8" headline counts nested conditions: the 10-model events are subsets of the 6-model events (Appendix C/D). Three conditions also motivated the rule. The paper says this, but the headline should be read as roughly one to two independent demonstrations.
   - Mistral has 1,979 tied orders and 524 tied MMLU-B displays (Tables 4, 6). Tie-breaking toward the earliest letter injects position-dependent responses, which is exactly the variation the frequency rule exploits.
     - Dropping questions with any roster tie leaves one pass (Table 15).
     - Under arbitrary tie resolution, the six-model MMLU-B headline is no longer certified: the independent upper bound is 17.68% and the recomputed lower bound 49.77% (Table 17).
     - The Figure 1 and abstract example is therefore not among the tie-robust results. The abstract should foreground ARC-C-6 and OpenBook-6 as the robust cases, or caveat MMLU-B.
   - Rerunning in fp32 to eliminate most ties would distinguish genuine answer instability from precision artifacts.

3. **Scope of the audit.**
   - Power is high only when the designated model is known. A reference model gives essentially null rates (Table 2), and the six-model correction drops OpenBook power to 53%.
   - Proposition 1 covers only samplers monotone in frequency. Appendix A shows equal-frequency identity rules are invisible.
   - With realistic audit budgets of about 128 questions, power is about 35% (Table 19). The asymptotic constants are vacuous at n = 1,425 (Appendix A, ll. 696–702).
   - These limits are acknowledged, but together they mean the test detects this paper's construction rather than "dependence" in general, which the title somewhat overstates.

4. **Presentation (clarification, but consequential).**
   - The prose is extremely compressed, and much of the supporting evidence lives only in Appendices D–F (Tables 9–19).
   - Several controls in §3.2 (shared index, margin, reverse, blocks, independent letters) are reported as single numbers. Their construction is only intelligible from Appendix D, which I needed to understand what "Reverse 33.22–33.24%" meant.
   - Key objects (pass criterion, branch-wise bounding, nested fields) should be defined before Table 1.
   - Several citations are 2026 arXiv preprints whose content I cannot assess, so I cannot fully evaluate positioning against concurrent leaderboard-manipulation work (e.g., Oyarhoseini et al.).

## Comments, suggestions, and questions

1. **Which real-world setting motivates this?** Is there a documented benchmark or leaderboard that reports a single shuffled-file winner and claims uniform per-question randomization without publishing seeds? A concrete instance would raise excitement substantially. If the answer is "none," the paper is best framed as a cautionary note on audit design.

2. **Single-file versus heads-only sampler.** Could you state explicitly what the uniform-marginal coin adds beyond always-heads selection, from the perspective of a one-file auditor? If the answer is "nothing, except evasion of marginal audits over many files," please say so in §1 and position against favorable-order selection accordingly.

3. **fp32 rescoring.** Do the MMLU-B and CSQA reversals survive scoring in fp32 or higher-precision logits, where exact ties largely vanish? If they do, weakness 2 largely dissolves. If they do not, the headline example should change.

4. **Expected rank versus win probability.** Does the coordinated sampler change expected rank, or only redistribute mass between first and much lower ranks? Reporting the full rank distribution on tails would clarify the cost of the "manipulation."

5. **Suggestions.**
   - Move a compact version of Table 17 into the main text.
   - Report pass counts as independent versus nested conditions.
   - Add a short worked example of the recheck test on one question.

## Limitations

The Limitations section is candid and specific. It covers forced choice versus free generation, possibility versus prevalence, the need to know which model to query, stable response procedures, and low power under other dependence.

Omissions:
- The bfloat16-tie dependence of the headline MMLU-B example deserves explicit mention there, not only in the appendix.
- The audit's need to know the designated model should be stated as a limitation of the diagnostic's practical use.
- Dual use (a recipe for coordinated sampling) is only implicit in the ethics paragraph.

None of these invalidate the core claims, which are explicitly possibility claims.

## Ratings

SOUNDNESS: 4
EXCITEMENT: 2.5

## Overall assessment

OVERALL: 3

The paper is technically careful. The derivations I checked are correct, probabilities are computed exactly with honest brackets, post-hoc choices are disclosed, and the tie analysis is admirably thorough. Soundness is good.

The decisive tradeoff is significance. The central statistical insight is classical. The practical threat applies mainly to a repeated-file auditor whose existence is not established. The empirical reversals are confined to near-tied top pairs, and the flagship MMLU-B example is not robust to tie resolution. The audit is exact but targets this specific construction.

This fits Findings: a correct, well-documented cautionary result with a usable diagnostic. It falls short of the broader relevance and clearer exposition expected for Main. Evidence of real-world exposure, or tie-free robustness of the headline result, would move it toward 3.5.

## Confidence

CONFIDENCE: 3

I checked Eqs. 4–6, Eq. 5's numeric instance, the B.2 bound, Figure 1's branch arithmetic, and consistency across Tables 1, 9, 13, 15 and 17. I read all appendices.

Limits on my confidence:
- I did not re-derive the Appendix A Hoeffding constants or the Appendix E stochastic-dominance argument in full.
- I cannot verify the numerical pipeline without the code.
- I cannot assess several 2026 references.

## Ethical concerns

ETHICS REVIEW: NO

Residual concern: the construction is a recipe for coordinated sampling that could bias single-file leaderboards. The paper mitigates this with a detection procedure, recommendations to publish samplers and seeds, and an explicit statement that it has no evidence of misconduct. Neither of these, in my view, warrants a dedicated ethics review.
