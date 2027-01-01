# Review: "Correct Answers, Different Lessons: What Verification Leaves Uncontrolled"

## Summary

The paper argues that verifying every training target can still leave the pairing between a target and its visible context uncontrolled, and that this pairing shapes what a student model learns. It studies two routes.

**Route 1: Pairing on ties (§3).** On training questions where both proposed programs pass, two training "histories" (F and L) assign loss weight to the four (heading, program) replies per display (Fig. 1).
- Marginal counts match across histories: per heading, per program, and per output position. Only the heading × slot conjunction differs.
- On held-out BIRD, Spider and APPS conflicts (exactly one proposal passes), Qwen3-8B and OLMo-3-7B LoRA students reverse their slot preference when the supplied heading changes (Table 1: 2,106 joint flips, 0 mirrors).
- A tag-based variant tests whether a simple odds expression predicts the *direction* of the preference (Table 2). Direction is predicted in all six means. The pre-specified per-seed criterion fails in one panel, and the equivalence tests fail.
- A token-level intervention shows that reweighting only the first differing token suffices to induce slot-following failures (Table 5).

**Route 2: Selection without ties (§4–5.1).** A teacher (OLMo 3.1 32B) chooses between two calculations, exactly one correct, after a fair-coin "user endorsement."
- Keeping only successes makes the retained advice informative (70% helpful; Table 3).
- Students are trained on identical verified targets under three conditions: the teacher's original advice (Keep), freshly redrawn advice (Redraw), or no advice (Remove).
- Keep vs Redraw raises sensitivity to the specific wrong number by 13.25 / 14.06 pp (Table 6).
- Redraw gains ~10 pp under misleading advice and loses ~10–11 pp under helpful advice, netting ≈0 at equal exposure (Fig. 2, Table 4).

**Exploratory extensions (§5.2–5.3).** These cover transmission to a second learner, OpenMathReasoning GenSelect logs, retraining on released lists, and free-form explanations, with mixed or negative results.

## Contributions (as I read them)

1. **A matched-marginals construction.** It shows that audits of marginal counts of answers, headings or positions cannot certify that two supervision sets teach the same conditional behavior. Conceptually this is close to a direct consequence of conditional likelihood training (Eq. 1). The empirical contribution is that the learned conditional generalizes to new problems as a slot-copying rule.
2. **A clean paired design isolating selection-induced association.** Keep vs Redraw on identical verified targets, with an outcome (W) defined as a specific wrong number absent from the input.
3. **An explicit demonstration that an aggregate accuracy comparison can hide symmetric, offsetting changes** under helpful vs misleading context (§5.1).
4. **Candid reporting of failed pre-specified tests** (Table 2 last column; equivalence; §5.3; App. B Follow/Oppose; App. C).

## Strengths

- **Careful paired designs.**
  - In Route 1 the contrast C = (G_F − G_L)/2 cancels any shared position bias (p. 3, l. 183–192).
  - In Route 2, questions, order, labels, targets, initialization and schedule are matched within seed (l. 341–345). The compared arms differ in essentially one factor.
- **A well-chosen outcome in Route 2.** W requires the *wrong calculation's exact result*, which by construction is absent from the input (l. 358–364). Letter-copying or expression-copying therefore cannot produce it. Robustness to stricter criteria (full wrong trace) and paraphrased suggestions is reported (Table 7, l. 391–393).
- **Conjunction-level evidence rather than only means.** Requiring all eight forced grades on the *same* question and seed (§3.2) rules out the "disjoint subgroups" explanation for opposite-signed means.
- **Honest treatment of negative and partial results.**
  - The failed seed-level criterion (Table 2, −5.73).
  - The failed equivalence tests and the note that a q+ρ−1 sign rule predicts equally well (l. 255–261).
  - The inability to show an intrinsic first-token advantage (App. A.2).
  - The failed symmetric-learning prediction (App. B).
  - The remark that the best single proposer (60.16%) beats every student (l. 436–440).
- **Internal consistency.** I checked most reported arithmetic; see the evidence checks below. It is consistent.

## Weaknesses (ranked by significance)

### W1. Route 2's headline direction is framed against the wrong reference; the Remove arm changes the story (major)

The abstract (l. 14–18) and intro (l. 65–72) say that keeping advice *increases* sensitivity and that a collector "can pass on a dependence." Table 4 and Table 6 show otherwise:
- **Remove, which never sees advice in training, is as sensitive as or more sensitive than Keep.** S for Qwen is 22.54 under Remove vs 19.23 under Keep. For OLMo it is 14.96 vs 18.25. The Keep − Remove intervals cross zero (Table 6).
- **Redraw is the outlier.** The data mainly show that independently redrawn advice *suppresses a pre-existing advice-following tendency*. Preserving selection-induced advice forgoes that suppression.

The authors acknowledge this at l. 397–405, but the abstract, intro and title framing do not. This matters for the paper's central claim that verification-based filtering *transmits* a dependence. The evidence establishes a difference between two post-verification assignments. It does not establish that selection created reliance beyond baseline. I'd ask for:
- the untrained (base instruct) S;
- reframing of the abstract around "Keep vs Redraw," with the Remove result stated alongside.

### W2. Route 2 does not separate "selection-induced item-level association" from "marginal advice reliability in training" (major, addressable)

Keep trains on ~70% helpful advice (Table 3); Redraw trains on ~50%. A student trained on advice that is right 70% of the time would plausibly learn to follow advice more, however that rate arose. A **Redraw-at-70%** arm would isolate what is specific to conditioning on teacher success: fresh advice, independent of the teacher's decision, helpful with probability 0.70. An example of such a specific effect is misleading advice surviving mainly on easy items.

Relatedly, the natural test of the mechanism is a **negatively selecting teacher**. Mistral qualifies: only 41.55% helpful among successes (Table 3). It was excluded by the eligibility screen (l. 320–326). Showing that Keep under Mistral *lowers* S relative to Redraw would turn one data point into a dose–response. Without these arms, the "selection" interpretation rests on a single teacher at a single reliability level.

### W3. Ecological validity of Route 1 is unclear (major for significance, not soundness)

The F/L histories are deliberately constructed weighting schemes over all four (heading, program) replies, with zero-weight rows kept in the batch (App. A, l. 815–825). No real collector produces these. The headings "Answer"/"Solution" are arbitrary stand-ins, and the paper does not identify what would play that role in natural data.

The effect is also almost definitional at the training level. A conditional model fitted to conditional targets (Eq. 1) learns those conditionals, and the paper says as much (l. 154–163). What the experiments add is that the conditional generalizes as a *slot-copying* rule. Strict copies account for 1,854 of 2,106 joint flips. That is a useful finding about aggregation-style students copying proposals. However:
- The "matched counts audit" framing (l. 40–42) attacks an audit that practitioners would rarely rely on alone.
- §5.3's attempt to connect to real data (OpenMathReasoning) is confounded by the authors' own account (l. 479–482).
- The retraining results there are mixed and sign-unstable across seeds (l. 490–492).

I'd like the paper to either temper the practical claims or show one naturally arising heading-like cue with this property.

### W4. Presentation severely limits evaluability (major for an ACL long paper)

The writing is extremely compressed. Several parts are hard to parse even after multiple readings:
- **§3.3.** The tag/ρ/q construction needs a worked figure like Fig. 1.
- **§3.4.** "Here we ask a different question…" switches outcome definitions mid-section, and the role of s with headings removed is not restated.
- **§5.2.** The "two transitions," "display policies" and T are underspecified.
- **Appendix C.** "Upgrading a proposer" and the interaction I are barely interpretable.
- **Core terms.** "History," "display," "s," "favored slot" and "transition" are introduced only implicitly.

Many secondary experiments are reported in one or two sentences with no table, n, or interval:
- free explanations, "two of six comparisons" (l. 500–503);
- retraining on released lists (l. 483–499);
- Follow/Oppose (App. B);
- upgrading a proposer (App. C).

These cannot be assessed and either need proper reporting or should be cut. The paper reads as a compressed lab notebook; a reader cannot reconstruct several experiments from the text.

### W5. Statistical procedures are fragile at the resolution used (moderate)

- **Table 1 reports no uncertainty** for C, with three seeds. The effects are large enough that I doubt the conclusions would change, but intervals should be given.
- **The bootstrap uses few clusters at extreme quantiles.**
  - Table 2 uses 99.167% intervals from resampling five seeds and 11 BIRD or 20 Spider database clusters (l. 834–842). Resampling 5 seeds with replacement gives a coarse, discrete distribution. A 0.42% percentile from 11 clusters is close to a min/max statistic and may be poorly calibrated.
  - Table 6 shows that seed variance dominates: the "Seeds only" intervals are much wider than "Questions only."
  - A seed-level analysis (e.g., per-seed differences with a t or permutation reference) or more seeds would be more defensible.
- **Churn in §5.1 lacks a baseline.** The paper reports 8.94% corrections vs 9.13% introductions (l. 415–422) and notes these "include ordinary variation across fits," but gives no reference. Please report Keep-seed-vs-Keep-seed churn so readers can tell how much exceeds seed noise.
- **Mean |T| in §5.2 is a biased statistic.** It is inflated by noise. The authors show this (4.4 vs 1.3 for Redraw, l. 968–973) but do not report the signed-then-absolute value for the preserved condition, and no intervals are given.
- **Some pre-specification is partial.**
  - ρ was fixed after an exploratory sweep (l. 244).
  - The "new" settings followed a first-seed sweep (l. 831–833).
  - The Mistral judge in §5.2 was chosen "because an earlier experiment showed a strong response" (l. 445–446), which is selection on the outcome.
  - The list-length comparison was run after observing a larger effect (l. 997–998).

  The authors disclose all of these, which is good. §5.2 and §5.3 should be labeled exploratory.

### W6. Weak students and tasks limit interpretation (moderate)

- On the conflict set, OLMo students reach ~35–37% accuracy (Table 4, Table 7 "No advice"). A coin flip between the two visible calculations would give 50% on a binary conflict, so these students are below chance.
- Much of the error mass is neither right nor the specific wrong number. Under helpful advice, W is about 7–11% while accuracy is only 49–64%.
- The paper acknowledges that executing the stronger fixed proposer beats every student (l. 436–437).

The findings may therefore characterize a regime of weak, heavily copying students. It is unclear whether they hold for competent aggregators.

### W7. Related work is thin (moderate)

The paper positions itself mainly against 2026 work and a few classic citations. I would expect discussion of:
- **Sycophancy and deference to user suggestions**, e.g., Sharma et al., 2023. This is directly relevant to the "I think B is correct" manipulation and the pre-existing sensitivity seen under Remove.
- **Position and order bias** in LLM judges and multiple-choice selection, e.g., Zheng et al., 2023 (LLM-as-a-judge); Pezeshkpour & Hruschka, 2023; Zheng et al., 2024 on MCQ selection bias.
- **Rejection-sampling fine-tuning and self-training with filtering** beyond STaR.
- **Dataset artifacts and counterfactual augmentation**, e.g., Gururangan et al., 2018; McCoy et al., 2019; Kaushik et al., 2020.
- **Hidden-trait transmission through generated data** (e.g., "subliminal learning," Cloud et al., 2025), which is relevant to §5.2.

Without these, the novelty relative to "models learn spurious correlations present in filtered data" is hard to judge.

### W8. Minor issues

- Proposals come from OLMo and Qwen, and the students are OLMo and Qwen models. The OLMo student and OLMo teacher are in the same family. This affects all arms equally but is worth noting.
- Evaluation proposers for the 924 conflicts are not clearly stated in §4.3.
- The number of optimizer steps for the heading experiment is not stated explicitly. A.2 gives steps only for the token controls.
- The A.2 "controls" at j+1 and later positions are expected to be near-null by the paper's own §2 argument: after the branching prefix, conditionals cannot distinguish the programs at the decision point. They are more a confirmation of Eq. (1) than an independent control. This is consistent with the authors' inability to show an intrinsic first-token advantage.
- The supplement reconstructs tables but not generations (l. 1001–1010). Full replication needs proposal banks and model revisions.
- The AI-assistance disclosure (l. 609–614) is appropriate and I do not weigh it.

## Concrete checks

### Identification

- **Route 1.** F vs L differ only in the heading × slot assignment. I verified the Fig. 1 margins:
  - "Answer" rows sum to 5 and "Solution" rows to 3 in both histories.
  - Each program in each display receives 4 units.
  - Across the two orders, each program receives 5 units after Answer and 3 after Solution.

  C differences therefore identify the effect of the conditional assignment, with shared biases cancelled. Single successes are identical across histories (l. 142–143). Identification is sound within the constructed setting.
- **Route 3.3.** The odds formula checks out. With ρ = 3/4:
  - q = 5/32 gives 15/27 = 5:9;
  - q = 14/32 gives 42/18 = 7:3;
  - the threshold is q+ρ = 1.

  With one setting on each side of the threshold, this tests only the sign. Any monotone threshold rule near 1 makes the same predictions, as the authors note.
- **Route 2.** Keep vs Redraw identifies the effect of preserving the selection-induced advice–target association on a fixed selected population. It does not identify the total effect of filtering (correctly stated at l. 346–351). Nor does it identify the effect of selection per se vs the marginal advice-reliability rate (W2). Eq. (4) correctly requires the fair prior.

### Evidence (arithmetic verified)

- **Table 1.** Joint flips sum to 1,998 SQL + 108 Python = 2,106. Strict copies sum to 1,764 + 90 = 1,854. Observation counts are (460+305)×6 = 4,590 and 192×6 = 1,152, totalling 5,742. All match.
- **Table 3.** 61.21/(61.21+86.10) = 41.55, and 97.70/(97.70+41.74) = 70.07. Both match. The expected OLMo successes, about 0.697 × 1,773 ≈ 1,236, are consistent with "1,200–1,232 examples per seed."
- **Table 4.**
  - The S values equal misleading minus helpful.
  - Keep − Redraw gives 13.26 and 14.07, matching the reported 13.25 and 14.06 up to rounding.
  - Keep − Remove gives −3.31 and 3.29.
  - Redraw − Keep accuracy gives +10.73 / −11.12 (Qwen) and +9.61 / −10.31 (OLMo).
  - The equal-mix differences are −0.20 and −0.34.

  All match the text up to rounding. Correction minus introduction rates give −0.19 and −0.35, which also match.
- **Table 5.** First = 1,034 and both copies = 998. Next = 2 and Later = 8. All match the text.
- **Data counts.** 247 + 181 + 496 = 924, and 1,319 + 1,000 + 5,710 = 8,029. The tie fractions are 365/521 ≈ 0.70 and 110/216 ≈ 0.51. All match.

I cannot verify the experiments themselves, only their internal consistency.

### Prior work

The core phenomena are related to well-studied behaviors: position bias, sycophancy, and spurious correlations induced by filtering. See W7. The specific contribution, holding verified targets fixed and manipulating their pairing with context, is reasonably distinct, but the paper under-argues it.

### Statistical interpretation

- The paper generally avoids over-interpreting. It says "no demonstration of equivalence" (l. 413) and treats a miss as inconclusive (l. 846).
- The main concerns are bootstrap calibration with few clusters at extreme quantiles, missing uncertainty in Table 1 and §5.2, and the absence of a seed-to-seed churn baseline (W5).

## Questions for the authors

1. What is S for the **base** instruct students, with no adaptation, on the 924 conflicts? Does adaptation under Keep raise S at all relative to that baseline?
2. Can you add a **Redraw-at-70%** arm: independent advice with the same marginal helpful rate as Keep? And a **Mistral-selected Keep** arm? Together these would distinguish selection-specific association from advice reliability and test the sign prediction.
3. In Route 1, can you point to a naturally occurring cue (format token, opening phrase, tool-call header) that plays the heading's role in a real collection pipeline? Alternatively, can you show the effect with a collector that chooses among ties by a realistic rule (e.g., shortest, earliest, judge-preferred)?
4. For Tables 1–2 and 6, what do seed-level analyses (per-seed C or ΔS with a t or permutation reference) give? How stable are the 99.167% cluster-bootstrap intervals with 11 BIRD databases?
5. What is the seed-to-seed churn for two Keep fits (cf. 8.94% / 9.13% in §5.1)?
6. How many optimizer steps does the heading experiment use, and how sensitive is Table 1 to LoRA rank and learning rate?
7. In §5.2, what are signed T values per panel with intervals? Does the result survive with a judge not selected on a prior strong response?
8. Which models propose the calculations in the 924-problem evaluation set, and does the effect differ by which proposer is wrong?

## Fatal vs. non-fatal

**Fatal:** none, in my judgment. The two primary contrasts (Table 1 C under forced headings; Table 6 Keep − Redraw) are well designed, internally consistent, and large relative to their reported uncertainty.

**Must-fix for acceptance:**
- Reframe the Route 2 claims relative to Remove and the base model (W1).
- Substantially improve the clarity of §3.3, §3.4, §5.2 and App. C, and either fully report or remove the one-sentence experiments (W4).
- Add uncertainty to Table 1.
- Add a churn baseline for §5.1.
- Label §5.2–5.3 as exploratory.

**Strongly recommended:**
- The Redraw-at-70% and negative-teacher arms (W2).
- Seed-level or more robust inference (W5).
- An expanded related-work section (W7).

**Optional future work:**
- Naturally arising cues in real pipelines.
- Stronger students.
- RL or preference-training settings.
- Free-form outputs beyond programs and numeric traces.
- Mechanistic localization beyond the first-token sufficiency result.

## ARR assessment

- **Soundness: 3 / 5 (acceptable).** The main claims are supported by careful paired designs, and negatives are reported honestly. Support for the "selection transmits dependence" framing is weaker than the abstract implies. Secondary experiments are underreported, and inference with 3–5 seeds and few clusters is fragile.
- **Excitement: 2.5 / 5.** The question is important for data-collection practice, and the Keep/Redraw/Remove trade-off is a useful cautionary result. However, Route 1 is a constructed setting whose outcome follows largely from conditional likelihood training. The practical reach is unclear and the dense writing limits impact.
- **Overall: 2.5 (borderline Findings).** I could move to 3 with a clear rewrite, the reframing in W1, and at least one of the W2 arms.
- **Reproducibility: 3.** Hyperparameters, seeds and data filters are given. Generations and proposal banks are not released.
- **Reviewer confidence: 3.5 / 5.** I checked the reported arithmetic and the logic of the designs carefully. I cannot verify the experiments, and several sections were ambiguous enough that I may have misread details; §3.4, §5.2 and App. C especially.
