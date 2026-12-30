# Decision memo: `verified-display-v1` (design review, no new outcomes)

## Verdicts

- **Development pilot (D0–D1): Conditional.** D0 can start now. D1 should wait for three blockers to clear:
  - **Storage.** Scratch is at 1,022.3 of 1,024 GB and home at 29.6 of 30 GB. The APPS test file alone is about 1.29 GB.
  - **Grader and deduplication.** The standard-input grader must be validated, and the TACO-versus-APPS-test deduplication must be done.
  - **Logging decisions.** Four logging decisions listed below must be fixed before any pilot outcome is read.
- **Freezing confirmation (C1–C2): No.** The utility metric is confounded by the realized display draw. The power target has no grounding. Inference over 3 banks and 3 fits cannot support 98.75% tails. The forecast component is not identifiable from 24 development cells. The H/P rule has no equivalence margin. Nothing controls for source identity as a content cue.
- **Ceiling if predictions hold under a valid design:** a solid, useful main-conference paper. I would not personally advocate for Outstanding. The predicted mechanism is shortcut removal: once position stops predicting the target, the student must use content. That is anticipated, the realistic effect is about 1 pp or less on full workloads, and the fix (shuffle after acceptance) is simple and may already be routine.

The randomized post-acceptance redraw is the design's real strength. It holds the accepted set fixed, so the effect of the redraw is identified cleanly. The weaknesses are in what that effect is taken to mean.

## 1. The most convincing false success

**Proposer identity standing in for discrimination.** The strongest false success is "S learns to pick Phi-4."
- Granite 8B and Phi-4 14B propose on both training and test problems. On MATH, Phi-4 is plausibly the passer in most single-pass conflicts (an assumption; D0 will show it).
- Under L, slot position partly substitutes for content. Under S, the cheapest remaining cue is solver style or completeness, for example "pick the untruncated one" under a 512-token math limit. That cue is not discrimination of correctness.
- D > 0 and a positive L gain would then appear with no gain in correctness discrimination. Fixed solver priority partly catches this, but only as a baseline, not as a falsification test.

*Test:* stratify single-pass conflicts, before any student is trained, by which solver passes and by whether both proposals are complete and well-formed. Promote the replacement-proposer check (Qwen3-14B and Mistral proposals) from a low-cost extension to a primary falsifier.

*Conclusion-changing observation:* the S−L gain is concentrated where Phi-4 passes or where the failing proposal is truncated or malformed, and it vanishes with replacement proposers. In that case, drop "improves discrimination" and report "relearns a source prior."

**Display imbalance in the utility metric.** Utility is scored on a single original display drawn once per problem and bank and shared across arms. On a fair coin, a pure slot-copier scores exactly 50% on conflicts in expectation. In a finite draw, though, the realized first-slot share deviates from 0.5. That deviation, multiplied by the gap difference G(L)−G(S), enters A(S)−A(L) directly. Its direction depends on the teacher's bias and the realized coin, not on learning.

*Fix:* both orders are already scored, so make order-averaged accuracy the primary utility. It cancels pure position preference, which makes D a clean discrimination contrast. Keep original-display accuracy as a secondary deployment metric, adjusted for realized imbalance.

**Dose rather than source in K.** A fresh coin flips about half the rows in each class. If ties outnumber singles, which is likely in math, T moves more rows and removes more total exposure. K > 0 then follows from dose alone, close to a tautology.

*Fix:* add a dose-matched contrast. T_m redraws a hash-selected subset of ties equal in size to the singles moved by S. Alternatively, test K per unit of realized exposure removed. If K disappears under matching, the "separation" headline reduces to "the larger exposure source matters more."

**H/P is a weak causal control.**
- The teacher's position effect is plausibly an interaction between position and content: passer-last acceptances are the easy-to-discriminate cases. H keeps stratum-level signed totals but scrambles which content sits with which position. So H ≈ P does not rule out the cue, and H ≠ P does not confirm it.
- m = 2·min(n₊, n₋, ⌊n/4⌋) collapses when the teacher is strongly biased, exactly where the effect should be largest.
- "If H reproduces P" has no equivalence margin, and P versus H is one of six Bonferroni-adjusted secondary tests. An underpowered null will read as either outcome.

*Better control, already paid for by the planned opposite-order diagnostic:* split accepted singles into **robust** (teacher accepts in both orders) and **order-dependent** (accepts in one order only).
- The display coin is independent of robustness, so E[Z | robust, accepted] = 0 exactly. All of E₁ lives in the order-dependent subset.
- Define **S_dep** (redraw order-dependent rows only) and **S_rob** (redraw an equal number of robust rows). S_rob is an exact-mechanics placebo with zero expected cue change.
- Decision rule: claim cue removal only if S_dep − S_rob > 0 on order-averaged conflict accuracy, with a prespecified margin. If S_rob ≈ S_dep, classify the gain as generic display augmentation.
- The same split works for ties: same candidate in both orders versus same slot.

**R.** R−L currently serves only as descriptive noise. Register it as a null calibration: apply the full primary test to R−L and require it to fail. Note that R−L includes initialization noise that the paired S−L does not.

**Signed versus absolute G.** Taking |G| within each fit inflates near-zero gaps by noise, which biases K toward zero. Orient G by the sign of the teacher's pre-student exposure and analyze the signed contrast instead.

## 2. Audit

**Arithmetic (verified by hand).** The counts are internally consistent: D1 48, D2 240, D3 36 (324 total); C1 1,152; C2 72; X 288; F 156; D+C 1,548.

**Checker and cost gaps.**
- The checker hard-codes `== 324`, so it cannot validate a revised development grid.
- It does not validate X/F arm codes.
- The precision rule allows 8 banks × 8 fits, which means 8,192 C1 fits plus 512 C2 fits. No cost ceiling is bound to that choice.
- Evaluation decoding, not training, will dominate cost: every C1 fit is decoded on both orders plus unaided, across four test sets, plus isolated pass scoring. This is unestimated.

**Contamination.**
- I believe, but cannot verify here, that TACO incorporates APPS among its sources. If any APPS test items appear in TACO train, confirmation evaluation leaks into training. The "evaluation priority" rule covers this only if the registry runs across all nine TACO shards before allocation. Make that an explicit gate.
- The MATH confirmation set is defined by the lighteval mirror while the table links the official repository. Check the mirror against the official release.
- Omni-MATH and MATH-500 carry git blob IDs only, with no SHA-256.
- All student families have plausible MATH and APPS pretraining exposure. That exposure is common across arms, so it mainly threatens headroom rather than bias. OLMo's open training data may allow a direct overlap check; I have not verified this.

**Benchmark realism.**
- Omni-MATH is likely too hard for 8B/14B proposers (an assumption). If so, it will yield mostly zero-pass items and few conflicts, making it a weak transfer test.
- If MATH conflicts are around 15–25% of items (unknown), a 1 pp full-population gain requires about 4–7 pp on conflicts. For comparison, the exploratory singles redraw gave +1.34 pp *on conflicts*, from a selected, sensitive judge, and it reversed under answer-only prompting. The 1 pp planning target is therefore optimistic by a large factor.

**Units and inference.**
- Teachers are a fixed panel of 4. The "held-out collector" is one teacher.
- Bootstrapping 3 banks and 3 fits with replacement gives discrete, under-dispersed tails. The plan admits this, but the lock still relies on simultaneous lower bounds.
- Use problem-cluster bootstrap conditional on fits, combined with a small-sample variance-components (t-based) term for banks and fits.
- Bank variance estimated from 2 development banks per cell is essentially unidentified, so the power simulation inherits that uncertainty. Run the sensitivity check at 4× fit and bank variance, not 2×.

**Forecasting.**
- The training data are 2 domains × 3 teachers × 2 students × 2 banks = 24 cells, with about 15 features plus interactions, three leave-one-teacher-out folds and one held-out domain. That is not a usable estimator.
- Regret against the observed best of four noisy arms is biased upward (winner's curse).
- The direct-test comparator uses fitted students on 256 labeled rows and will very likely win.
- *Action:* demote forecasting to exploratory, or replace regret with the paired accuracy of the chosen policy minus the best development-selected fixed arm.

**Baselines.** V, A and U are appropriately strong. The verifier-rewarded RL selector is correctly excluded from any claim.

**Novelty (unresolvable from the packet).**
- I cannot verify whether option-order permutation in fine-tuning, or post-acceptance shuffling in GenSelect-style and aggregation pipelines, is already routine. The plan rightly makes this a code-review gate.
- Teacher position bias itself, the first claim, is well known for LLM judges and is not a contribution on its own.

## 3. Changes

**Before the pilot (cheap, decisive):**
1. Clear storage headroom, measured on fixtures.
2. Make order-averaged conflict accuracy the primary utility metric.
3. Log passer identity, completeness/truncation and the robust-versus-order-dependent label for every training and evaluation row.
4. Fix the orientation rule for signed G.
5. Run the TACO/APPS registry before allocating training data.

**Before confirmation:**
1. Replace or augment H/P with S_dep versus S_rob, using an equivalence margin.
2. Add dose-matched T_m.
3. Make the source-stratified and replacement-proposer test primary, with the decision rule above.
4. Re-derive the power target from realistic conflict shares and exploratory effect sizes. Bind a cost ceiling to the bank × fit choice.
5. Switch to small-sample-valid inference.
6. Register R−L as a null calibration.

**Cut or defer:**
- Forecast claims: move to exploratory.
- U, and R/H/P on all four teachers: run on two teachers only.
- Transfer decoding for non-primary arms: restrict to L/S/T/B on the first bank.
- X2 and X3: defer until the main result exists.

A design with 3 teachers × 2 students × 2 domains × arms {L, S, T, B, T_m, S_dep, S_rob, R} × 5 banks × 3 fits, with order-averaged primary utility, is smaller per claim and more decisive than the current C1.

## 4. Sign-off under weak one-token effects and dominant copying

**Yes, for a strong ACL submission, but not Outstanding.** The collection claim does not need the one-token mechanism. Copying is compatible with it, because the question is *which* proposal is copied. To get there:
- Retitle the paper.
- Present the controlled one-token result as a bounded demonstration.
- Move F1/F2 to the separate theory paper.

**Single result that would most strengthen the case:** S_dep beats S_rob on order-averaged accuracy on Granite-passer conflicts and with replacement proposers, in both domains. That would show cue removal improves correctness discrimination, not source preference or generic augmentation.

**What would sink it:** the S gain disappears on those strata, or S_rob ≈ S_dep. Either outcome means the headline is a relearned source prior or generic display augmentation.
