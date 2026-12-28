# Editorial decision memo: "Same Expected Scores, Different Winners," current draft versus newer evidence

## Decision

I would discard the current framing and submit a narrower paper with one argument: **checking that each question is shuffled fairly does not certify a ranking. What decides whether a ranking is stable is how the shuffles are coordinated across questions, and a small amount of cross-question independence is enough to protect it.**

The paper uses both bodies of evidence, in unequal roles:

- **PPE pairing (scalar reward models).** This carries the exact results and the remedy.
- **Multiple-choice answer order (LLM forced-choice judges).** This shows the lesson transfers to the most common randomization practice in NLP evaluation.

The key-free "agreement" result is the most exciting new result. It goes in as a bounded stress test, not as the headline.

## What the paper should be remembered for

A reader brings a common practice: "we shuffled the answer order (or the pairing, or the judge's display side) uniformly for every item." The obvious check is to confirm that each item's shuffle is balanced. This check is incomplete, and GPQA in PPE shows why.

- The released runner-up is InternLM2 20B. Under independent shuffling it finishes strictly first about 1.4 times per million tests (p.2, Table 1).
- Allow arbitrary coordination *within* a prompt, while keeping prompts independent. Its chance of finishing first is still at most 0.032%.
- Now do the reverse (new evidence §1). Preserve the full uniform joint law of every prompt, and coordinate *across* prompts. The runner-up's chance of finishing first is exactly 80.40%, and this maximum is attained.

So the freedom lives almost entirely between questions. This is the transferable claim. It predicts that any per-item audit will miss the problem, including an audit that holds the answer key and inspects the entire letter vector of unlimited files. On balanced MMLU, a grade-based coupling that preserves every option's independent uniform position sequence still gives the designated model 63.95%.

The claim also predicts the remedy. If every set of four rows is drawn independently, the probability that any rival ties or beats the leader is at most 1.25% on GPQA (§6, Table 8).

The paper therefore gives a reader three things they could not do before:

- Know that balance reports are not randomization guarantees.
- Choose a sampler with a stated guarantee.
- Run a cheap audit for cross-question dependence.

**Remove the most impressive number (83.69%) and nothing important is lost.** It is a ceiling for one designated model under row-only constraints, and it is a fragile ceiling (see issue 2 below). The conclusion rests on the *ladder* of dependence structures, not on its top rung.

## Checks and issues in the new evidence

Items 1–4 below are numerical and logical checks I recomputed. Items 1–8 in the next subsection are problems I found.

### What I recomputed

1. **Upper bounds.** 6,625,399/37,800 ÷ 218 = 6,625,399/8,240,400 ≈ 0.804014. Likewise 2,062,481/7,560 ÷ 326 = 2,062,481/2,464,560 ≈ 0.83686. The reserve condition holds: C = 41,107,928/6,625,399 ≈ 6.20 > 6 = W.
   - The attainment argument is sound as I read it. A is released last, so only one fractional row remains, giving |D| ≤ W ≤ C. That keeps each q′ in [0,1]. Binary draws with a fixed integer sum exist because the cube cut by one integer-sum constraint has only binary vertices.
2. **Model-count tallies reconcile with the manuscript.**
   - 113 + 21 + 61 + 24 = 219.
   - The majority checks give 77 yes and 140 no, plus two settled separately. This yields 78 yes and 141 no, matching p.10: 78 admit a majority, 140 are ruled out, and Athene 8B on IFEval is the 141st.
3. **Three-call rule formula.** I derived it by conditioning on the other two draws. The heads probability is (1 + r_a − s)/N and the tails probability is (1 − 2(r_a − s))/N. These mix back to uniform. The formula is correct.
4. **Ranks in the MCQ records.** All eight ranks match the fractional means.
   - Example: on ARC with ten models, Mistral's 91.83% sits behind Phi-4 93.17%, Qwen3 14B 93.04%, Gemma 92.89% and Qwen2.5 14B 92.44%.

### Problems I found

1. **The narrative misreports the MCQ tally.** I applied the stated criterion (lower bound above 50%, independent upper bound below 10%, a unique higher-mean rival).
   - Full data: six of eight panels pass. The narrative lists ARC-ten as the only ten-model pass, but MMLU-ten (53.51%) and CSQA-ten (61.64%) also pass.
   - CSQA-six fails on certification, not on effect. Its independent bound is [0, 23.19%], so the loose union bound fails the 10% requirement while the agreement rule wins 66.56%.
   - **Clean subsets: only two of eight pass** (ARC-six 66.01%, MMLU-six 56.60%). OpenBookQA-six falls from 61.3% to about 38%, which "weakens" understates. CSQA-six falls to at most 7.6%. Every ten-model pass fails on clean data.
   - Interpretation: the key-free lever is concentrated on questions where the top logits tie. There, a "first-on-ties" convention, which is a property of the display position, decides the answer.
2. **The exact maxima are knife-edge.** Every maximizer wins against A by exactly one decision (p.4).
   - The FP16 rescoring flips four comparisons. One of them sits on a choice of probability ½ that is forced into the win set, so the prompt-product maximizer can fall from 80.40% to at most 80.40 − 50 = 30.40%.
   - The robust object is the 52-decision-lead version (61.41%), which reportedly keeps wins by 26 decisions. That should be the reported "practical" number.
   - The claim holds for "every old maximizer," which needs its proof shown. Four flips alone would explain a loss of at most a few decisions, so the source of the 26-decision figure is unclear.
3. **The "common floor of four integer credit units" is not a common floor.** Scalar panels count decisions out of 2,560. Judge panels count quarter-decisions out of 10,240 (Table 9; App. U). So four units means 0.156 pp for scalar models but 0.039 pp for judges. The floor should be stated in percentage points; the 0.1 pp version at 3.92% is the honest one.
4. **The audit's validity depends on replay, and this binds in practice.** Exchangeability of the original response with two fresh ones fails if the original answers came from a different batching or implementation.
   - The authors' own data show 25 sign changes in 1,152 batched-versus-unpadded checks (App. T).
   - The original order must therefore be re-run alongside the two new orders, as three calls in one implementation. Stored answers should not be reused.
5. **The audit only sees the target model.**
   - Against the exhaustive frequency rule, power on the designated model is 92.4%, 75.4%, 99.9% and 99.0%.
   - A reference outside the field has essentially null power (3.8–5.7%).
   - Without naming a target, Bonferroni over the roster gives 47–99%.
6. **A bound the authors could already report.** No joint information is needed: P(win and no flag) ≤ 1 − power. This caps undetected wins at:
   - 7.6% on ARC-six;
   - 24.6% on OBQA-six;
   - 0.06% on MMLU-six;
   - 1.0% on CSQA-six.
   This is the defensible practical claim. By the authors' own 80% criterion, OpenBookQA misses.
7. **Why the three-call rule is weak (my own derivation).** The heads tilt is 1 + (r_a − s). For four options, r_a − s ≤ 3/16, so no display can gain more than about 19% relative weight. The exhaustive rule, by contrast, can move all mass. This explains the misses on structural grounds rather than as bad luck.
8. **A mislabeled table row.** "Independent within each prompt, common coin" preserves the within-prompt product law only *marginally*. Given the coin, whole prompt vectors are drawn by B's prompt sum, so the label should change.

## The serious alternative

The alternative is to lead with "a model can win from its own answers alone, without a key, a rival or any grade, on standard multiple-choice benchmarks." That would reach a much wider audience. If both accounts had equally good evidence, this one would matter more, because it widens the threat model from "an organizer with the grade table" to "anyone who can query the target."

But the evidence is not equal:

- The rule was motivated by three panels already seen.
- It survives on two of eight clean subsets.
- It collapses from about 62% to 22.06% when each option's letter sequence is balanced, while the grade-based rule keeps 63.95% under the same constraint. That pattern looks like exploitation of position bias and tie-breaking, not of knowledge.
- Its cheap three-call version fails.

A skeptic granting every number would call it a tie-breaking artifact, and the clean-subset results support the skeptic.

## Three possibilities

- **Strongest submission today:** the dependence-ladder paper outlined below.
- **Strongest discovery to pursue:** the key-free route. Its decisive prediction is that the rule clears 50% on the *no-tie* subset of a previously unscored dataset. The position-bias account predicts failure there.
- **Strongest practical method:** a four-wise-independent sampler (§App. C), plus a three-replay audit on the declared or Bonferroni target. Today a lab would either draw independently without recording the draw, or average over all orders. Averaging is better whenever scores are cheap, and the paper should say so. The sampler matters when judges are expensive and one file is drawn.

## Eight-page outline

1. **Introduction (1 page).** The three-question example (pairwise independent, yet B wins ¾ of the time). Then GPQA: per-row uniformity holds while the runner-up goes from about one in a million to a majority. The claim follows.
2. **What balance checks certify (0.75 page).** Couplings and the invariance of expected scores. Per-item balance and per-letter balance, which even a key-holding auditor checks, both fail to determine the joint law.
3. **Where the freedom lives (1.75 pages).** Lead figure: the dependence ladder on GPQA (log scale).
   - Independent: 1.4×10⁻⁶.
   - Within-prompt arbitrary: ≤3.2×10⁻⁴.
   - Prompt product with one coin: 51.6%. Optimized: 80.40%, with 61.41% at a 52-decision lead.
   - Row-only: 65.0% / 83.69%.
   - Then the exact upper bound, the new attainment criterion, the necessary cost (wins by one, losses of at least 217), the FP16 fragility, and the block bound (at least 14 independent-block prompts are needed for a majority).
4. **Second family: answer order (1.25 pages).**
   - The target-grade coin gives majorities on all three six-model panels.
   - The letter-balanced coupling keeps 63.95%.
   - The key-free rule is reported as a stress test, with the full/clean table and the letter-balance collapse presented as the mechanism.
5. **Remedies (1.5 pages).**
   - The t-wise guarantee (GPQA: t=2 caps the runner-up at 4.33%; t=4 caps any rival tying or beating the leader at 1.25%; scalar IFEval only 16.68%, because guarantees scale with mean gap over spread).
   - The direct gap rule in percentage points.
   - The three-replay audit: validity, power, and the 1 − power cap on undetected wins.
6. **Related work (0.5 page).**
7. **Limitations and conclusion (0.5 page).**

**Moved to a technical report:** the 13! orderings, the six-judge reorderings, renewal after incumbent feedback (App. N–O, which change expected scores and are a different phenomenon), the two-pass design, and fresh-slot variance.

## Pitch

> Evaluations routinely shuffle answer orders or pairings per item and report balance checks. We show such checks certify expected scores but not rankings. On PPE's GPQA pairs, the runner-up reward model finishes first about once per million independent tests. If every prompt's full joint shuffle is preserved but prompts are coordinated, its exact attainable maximum is 80.4% (61.4% with a 2-point lead). Coordination within prompts achieves at most 0.03%: the freedom lies between questions. On multiple-choice answer order, coordination invisible even to an auditor inspecting all answer letters with the key still yields a majority for a designated model. Low-order independence restores stability: with four-wise independent draws, the GPQA leader loses first place with probability at most 1.25%. Three replays of a declared model per question detect the coordinated designs we study with power up to 99.9%, capping undetected wins below 1% on two of four panels. We give exact certificates, a sampler and an audit.

## Decisive objection

**"Nobody coordinates shuffles adversarially; the remedy, independent sampling, is what labs already do."**

The answer has to be that the paper changes what labs are *entitled to claim*. A seed plus per-item balance currently goes unchallenged, and the paper shows it proves nothing about the winner. The paper also quantifies how much independence suffices and supplies an audit for when the draw is unrecorded. If reviewers read the paper as a manipulation recipe, it fails. That risk is why the remedy section must carry equal weight with the ladder.

## What could still change the decision

**The pending fresh-item test of the key-free frequency rule.** If it clears a 50% lower bound on the *no-tie* subset of a previously unscored dataset (ARC-Easy, SciQ, RACE or HellaSwag), the key-free result becomes a co-headline and the paper becomes about query access rather than grade access.

## What I could not check

- I recomputed the fractions, tallies and formulas above. I did not rerun any convolution, linear program, power recurrence or neural inference.
- The FP16 universal claim, the 63.95% letter-balanced result and the pending neural calibration witness are unverified.
- The anonymous certificate is unavailable to me.
- All GPQA and MCQ selections were retrospective.
- The 2026 references could not be checked.
