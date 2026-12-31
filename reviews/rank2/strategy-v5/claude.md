# Strategy consultation: what the judge-evaluation paper should claim

## Bottom line

Do not write "the groups used to evaluate judges change the right judge." Your own data falsifies that claim in the form that matters.

The stronger paper is this: **best-of-k judge value is a property of the judge and the menu, not of the judge alone.**

- No pairwise summary identifies it. That is your theorem.
- In practice, the dependence that matters for decisions is first-order: menu size and incumbent strength. Higher-order arrangement matters little.
- That first-order dependence can be forecast prospectively from history.
- The NQ dataset lets you test causally why it happens: missing information or miscalibration across systems.

## What your data already falsifies

**The decision-relevant estimand is regret.** It asks how much you lose by deploying the judge chosen under design A when deployment follows design B. On that estimand:

- Matching each judge to its own schedule beats swapping by only +0.01 [−0.05, 0.07].
- Matching is 0.10 behind simply selecting by uniform-quartet utility.
- On the nine-task roster, matching gains only 0.11, with no gain over uniform.

**Schedules can shift levels, but that does not show reversals.** Several results look large but are not judge reversals:

- The +1.73 spread is a level shift for a single policy.
- The P−H reversal on the first two tasks mostly reflects H losing 4.28 points. This is consistent with schedules depriving H of its leader. That is a menu-composition effect, not a subtle arrangement effect.

**The schedule search is selected on history.** Its effects are expected to shrink on assessment, and they did. Report this as a clean negative result, not as support.

**Drop or demote:**

- The schedule-choice-changes-the-judge thesis.
- MIST/WMT inference, where most panels have 23 or fewer assessment rows on shared items. Move it to the appendix.
- The exact rank formula as a contribution. Averaging over all k-subsets is standard order-statistic combinatorics, the same counting behind unbiased pass@k estimators. Use it as a tool and cite it.

## The one contribution

**Claim:** "Pairwise judge evaluation cannot identify best-of-k selection value. The practically important menu dependence is predictable, and we identify its mechanism."

**The theorem is the identification lemma, not the headline.** The sharp statement is this:

- Two judges can have identical per-pair joint winner-and-grade tables.
- They can have identical full-set winners and identical grade sequences.
- Every subset size can be uniform at 50%.
- Yet under exactly pair-balanced designs, their best-of-4 values swap 62.5/37.5.

This has direct bite because your P policy selects judges by pairwise agreement. Prior work already shows empirically that pairwise accuracy correlates weakly with best-of-N. Your result is stronger: a 2-design is provably insufficient for a k-ary functional, with a tight 25-point ceiling. That is novel and citable, but it is worst-case. Your own data shows arrangement effects are small in the wild, so present it as why the menu distribution must be specified, not as a practical danger.

**The empirical core is the prospective menu-expansion forecast.** It was recorded before any assessment outcomes:

- Admitting 16 more systems to a historical top-4 raises availability of an accepted answer from 88.07 to 92.60.
- It lowers acceptance of P's winner by 8.98 [−10.56, −7.40].
- The predicted sign was correct on 5/5 tasks, with MAE 1.78.

**Contrasts that sharpen the mechanism:**

- Starting from four random generators, expansion gains 6.37 points instead.
- P never beats H (76.19).
- System offsets close most of the gap.

Read together, these say the judges carry weak item-level signal relative to system priors. Larger menus then hand them more plausible wrong candidates, which is a winner's curse.

**Novelty is limited.** Nonmonotonic best-of-N and losses from admitting more systems are documented. What is new is three things together:

1. Prospective, sign-correct forecasting.
2. Separating availability from discrimination.
3. A causal mechanism test, which is the next experiment.

## The decisive next experiment: registered HELM NQ information intervention

Grades are untouched, so this is your only clean prospective test. It should be designed to discriminate between two mechanisms.

- **M1, information deficit.** Judges cannot verify correctness, so more candidates mean more false positives. Gold passages should shrink the expansion loss.
- **M2, cross-system miscalibration.** Judges' score scales differ by generator. The loss persists with gold passages, but system offsets (policy O) remove it.

**Register before touching grades:**

1. **Primary estimand.** For each judge and information condition, let Δ = acceptance of P's winner on the full 31-system menu minus acceptance on the historical top-4. The interaction is Δ_gold − Δ_unrelated. Compute it on closed-book menus, then on open-book menus. Weight judge families equally, which separates the four reward heads from the three instruction judges.
2. **Forecasts.** Give history-based point forecasts of Δ for every judge × condition × menu cell, plus P−H and O−P.
3. **A counterfactual-passage condition.** Substitute an automatically extracted same-type entity for the answer span in the gold passage. This needs no human annotation.
   - It is the key validity control. If the passage merely contains the answer string, a judge may be doing lexical matching against the same string that exact-match grading rewards. That would be circular.
   - If judges follow the counterfactual passage toward wrong answers, they are using the passage's content.
4. **Grader robustness.** Use alias-tolerant correctness. Report results stratified by verbatim answer overlap with the passage.

**Prerequisite, this week.** Fix the KOR-Bench and FinQA parsers and rerun the −8.98 result. If judges prefer verbose answers that the parser rejects, part of the expansion loss is a parser artifact. Report results with and without those tasks. Until this is done, the headline number is provisional.

## Success thresholds

The story succeeds if all four hold:

1. **The loss replicates.** On closed-book NQ, the question-only condition shows Δ ≤ −3 points, with a CI excluding 0 and the forecast sign correct.
2. **A clean mechanism verdict.** Either of these qualifies:
   - **M1:** Gold passage cuts the expansion loss by at least 50% relative to unrelated passage, with the interaction CI excluding 0 and the same sign for at least 5/7 judges. Unrelated passage must sit within ±1 point of question-only, and the counterfactual passage must worsen Δ.
   - **M2:** Gold passage leaves the loss within ±1 point, while offsets recover at least 75% of it.
3. **Forecasts hold.** Signs are correct in at least 80% of registered cells, with MAE at most half the mean |Δ|.
4. **The P-versus-H ordering is forecast correctly.** This means getting the registered P−H sign right in each condition. It is what failed on LLMRouterBench.

## How it fails

- **No expansion loss on NQ question-only.** The LLMRouterBench result is then task- or parser-specific, and the thesis shrinks to a curiosity.
- **Generic context artifact.** Unrelated or counterfactual passages "help" as much as gold ones, so the effect comes from context or formatting.
- **Circularity.** Gold-passage gains vanish under alias-tolerant grading or among answers without verbatim overlap. The mechanism claim is then circular.
- **Mixed results.** The passage partially helps and offsets partially help, with overlapping CIs. Report this honestly. It kills an oral, not the paper.

## Ready versus needs work

**Ready:**

- The pair-balance construction, once the proof is verified.
- The regret-null for schedule matching.
- The five-task prospective forecast, after the parser fix.

**Needs work:**

- **The general bound.** Extend it to any (v, k) resolvable 2-design and state t-design sufficiency: matching uniform requires balance up to order k.
- **Proof verification.** Have someone outside the team check it.
- **Honest scope.** All nine tasks share the same 20 generators, so the "5/5" result is not five independent replications.
- **Multiplicity.** Account for the many schedule searches.
- **Uncertainty.** Your intervals are conditional on history and treat items as the only source of randomness. State this explicitly.

## Oral or Outstanding?

- **Today:** a solid Findings or main-conference paper, provided the claims are trimmed as above.
- **Oral:** plausible if three things hold together:
  1. The NQ registered test gives a clean M1-versus-M2 verdict.
  2. The forecasts hold on untouched data.
  3. The theorem is general, with tightness for prime-power fields.

  The pitch would be: "we proved pairwise evaluation cannot work, predicted the failure in advance, and identified the cause."
- **Outstanding:** unlikely. The phenomenon is partly known, the generator populations are fixed and not sampled, and the theorem's adversarial regime proved empirically weak. It would require the mechanism result to generalize across both judge families and both menus, and to yield a remedy that beats H prospectively. No current policy beats H.
