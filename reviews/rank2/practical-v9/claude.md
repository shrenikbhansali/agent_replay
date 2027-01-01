# Memo: significance of V9 and what to do next

**Bottom line.** The working premise reaches the right worry for the wrong reason. A held-out accuracy win is neither necessary nor attainable on these data, and pursuing one would be a mistake. Two things cap significance:

- Once realistic side information is added, the demonstrated report-level ambiguity falls inside prompt noise.
- The only user who needs the machinery is a reader without per-item scores. That population is thin and undocumented.

Write now. Do not invest in new experiments.

## 1. Is a held-out win necessary? The legitimate claim and its ceiling

**Certification is not a selection rule, so it cannot win on accuracy here.** Certification decides when a claim may be asserted. Its accuracy competitor is interpolation, which got all 515 omitted sizes right (observed, retrospective). Per the post-draft facts, only 7 omissions lie between displayed columns with disjoint leader sets. Interpolation therefore made about 7 nontrivial predictions, and a nearest-column rule matches it on at least 508.

The prespecified call-cap trial confirms there is no headroom:

- Oracle gains were only 0.137–0.902 points.
- Realized gains were ≤0, e.g. −0.255 [−0.548, −0.060] on College.

A held-out win is necessary only for the claim "certification improves choices." The paper should not make that claim.

**What the paper can legitimately claim:**

- **Proved.** Among the F_K, pooled balanced pair totals identify only F1 and F2 (Theorem 1). Per-row totals can hide which questions are solved (§2.3).
- **Proved.** The exact worst-case decision loss given T, F1 and a rounded table is computable, with checkable primal and dual certificates (§4.2, Theorem 2).
- **Observed (post-draft).** The leader at K=2, which is what pair metrics identify, misses the winner at 79 of 515 omitted sizes, concentrated on two panels.
  - *Deduction:* Table 3's only nonzero F2 losses are IFEval (4.71 pp) and GaoKao (1.52 pp), so these are probably the two panels. Please verify.
  - Reading the printed columns removes all 79 errors. So the actionable lesson is "do not stop at pairwise accuracy," which is Theorem 1's practical counterpart.

**The decision setting:**

- **User:** someone citing or acting on a published table without per-item scores, for example choosing a reranker at an unprinted K, as in the Nguyen et al. usage.
- **Information available:** T, the pass rate and rounded columns. Realistically also the row count and pass-count histogram.
- **Action:** assert a winner, choose one, or abstain and evaluate in-house.
- **Consequence:** in these archives, a few pp at most, usually within noise.

**What limits the ceiling:**

- **No cost to optimize.** Whoever holds the scores gets every K from one ranking via Eq. 1, so extra columns are nearly free. Theorem 3 is mathematics, not a practical design problem.
- **The 264 count depends on withheld information.** With the histogram, at least 51 cases stay open (22 with a guaranteed loss over 1 pp), and none has a measured lead above the paired band b.
- **No documented downstream decision depends on any audited claim.**
- **The WMT22 replication certified zero omitted choices.**

**Strongest alternative explanation:** real judges on common answers are nearly ordered in the cumulative sense. 525 of 589 pairs are weakly ordered at all budgets, and 517 pass the double-cumulative sufficient check, even though only 16 of 120 profiles are monotone. On this view, ambiguity requires adversarial profiles, and the residual is sampling noise. This single explanation accounts for both the 515/515 result and the 51 cases lying within band.

**Can a published audit count as evidence if the chosen judge never changes?** Yes, but as evidence about *warrant*, not about decisions.

- Proving that Abdaljalil et al.'s table forces Strict at every omitted size from 5 to 256, and leaves only a sub-0.07-point ambiguity at 3, is a checkable fact about a published claim.
- So is showing that Wang et al.'s table licenses only 22 of 900 omitted signs.

Without a defined population of published claims, though, two audits are demonstrations, not a finding about practice.

## 2. Strongest addition from existing results

Restructure §6.2 as a three-tier concordance: table only, then table plus histogram, then full data, each crossed with the prompt band. Report the leader-at-two and nearest-column baselines alongside.

**Calculations I checked:**

- **Existing 2×2 table.** Among uncertified decisions, 244 are within band and 20 above; among certified, 213 within and 38 above. The odds ratio is (244·38)/(20·213) = 2.18. Uncertified decisions are modestly more likely to sit within noise, but certification is a weak proxy for robustness: 213 certified winners are statistically unresolved.
- **Histogram tier.** 0 of at least 51 open cases exceed b, versus 20 of 264 among table-unresolved cases. A naive hypergeometric probability is about 1%. However, budgets are dependent and all 20 cluster at sizes 20–29 on M1 and M7, so make no significance claim.
- **§4.1 guarantees.**
  - Two-column bound: 0.69 − 2(100/496 + 0.015) = 0.2568, so "≥0.256" holds.
  - Three-column bound: 0.69 − 2(100/4960 + 0.035) = 0.5797. C(32,2) = 496 and C(32,3) = 4960.
  - The text's "(2m − 1)e" must read (2^m − 1)e. This is consistent with 0.217, 0.056 and 0.078.
- **Appendix B.1.** At K=2 both block orders give 360/496 (a=15) and 344/496 (a=14). The difference is 16/496 = 3.23 pp, independent of the solved set, as Theorem 1 requires.
- **Randomized bound.** 2B(1 − Σp²) ≤ 2B(1 − 1/J) holds by Cauchy–Schwarz.

**Optional derivation.** An exact histogram-conditioned audit looks like an LP over Appendix J's permutation polytope. Joint attainment by replication must be re-proved before use. Otherwise, present 51 as a lower bound and stop there.

**Be explicit in the text:**

- Interpolation's perfect record is not evidence for certification.
- WMT22 failed.
- Table 5 and Appendix M are post hoc, the M7 effect is null, and they concern summary choice (AUC vs F2 vs F32), not certification. Either quarantine them or cut them.

**Passage authors could use:**

> "Certification cannot improve accuracy on these archives: interpolation from powers of two chose every winner, and only seven omissions fell between columns with different leaders. Its role is to state which claims a report entails. Reading beyond the pairwise summary matters: the leader at two missed the winner at 79 of 515 omitted sizes. With unrestricted panels, 264 choices remain logically open. Fixing each pass count's share of questions still leaves at least 51 open, and every one has a measured lead inside the paired prompt band. In these data, the decisions a short report cannot settle are ones that sampling noise already leaves unsettled. The table's missing columns were not the binding constraint."

## 3. One further investigation: recommend none

**Why none:**

- Accuracy has no headroom.
- Report design has no cost axis, since the full pool yields all sizes and one more column is free.
- The bootstrap band already approximates the new-prompt question.
- Flips are rare and clustered, so the effective sample size is the number of panels. A decisive result would need dozens of fresh panels, and the prior favors a null.

**If one study is nonetheless authorized, it should be this one.**

- **Estimand.** Regret on fresh prompts at a matched abstention rate. Compare (a) abstaining when the table plus histogram does not certify, against (b) abstaining when the interpolated gap is below a threshold τ, with τ tuned on development panels to the same rate.
- **Other baselines:** leader at two, and nearest displayed column.
- **Population and unit.** Reward models and verifiers used for best-of-K on reasoning and instruction tasks. The unit is the panel (task × generator × pool), with decisions nested inside.
- **Data separation.**
  - Enroll all tasks from a new release by criteria fixed before any scores are seen, with no selection on crossings.
  - Use prompt-clustered splits into a table sample and a fresh sample.
- **What each policy sees:** T, row count, histogram and powers-of-two columns. Neither policy sees b or prompts.
- **Cost of abstention:** a fixed charge equal to an in-house evaluation.
- **Uncertainty:** a panel-clustered bootstrap.
- **Success:** a positive lower confidence bound on the regret reduction of (a) over (b).
- **Null and failure conditions.**
  - Equal regret means certification merely restates the gap. That would falsify "certification is a practical robustness signal."
  - Fewer than about 10 panels with any fresh-sample winner change makes the study uninformative.

## 4. Decision

**Write.** Rebuild the paper around three components:

- Theorem 1, as an identifiability limit on pairwise reward-model benchmarks.
- The sharp decision and extrapolation results.
- The honest concordance tier from §2.

Drop the 264 figure as the headline.

**What would change my recommendation:**

- An exact histogram-conditioned audit leaving open some of the 20 M1/M7 decisions with g > b. Short tables would then mislead precisely where the data speak clearly.
- A census showing that a meaningful share of published selection claims are uncertified and were acted on downstream.

**What could justify an award:** a crisp, proved statement of what pairwise and short reports can and cannot identify, with verifiable real-data witnesses (GPQA) and a clear empirical calibration of when that matters.

**What cannot:**

- Accuracy gains from certification.
- Optimal column grids presented as practice.
- The M1 call-cap subset.
- Unrestricted-panel counts presented as practical risk.
