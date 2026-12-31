# Editorial judgment: two manuscripts on reward-model leaderboards

## Decision 1: submit "What Can a Reward Model Leaderboard Certify About Best-of-K?" today

The case for "Every Ranking from the Same Answers" is real. Its hook is the most memorable result in either paper. On PPE's GPQA file, rematching only incorrect opponents, while keeping occurrences, sides and pair-repeat histograms fixed, realizes all 13! orders with a five-point lead. The authors claim the lead is sharp and checked by integer certificates. They report reproducing all 70 released accuracies to 10⁻¹⁰. The paper is also unusually honest about what that existence result does and does not mean. Under uniform reassignment, the runner-up overtakes the leader with probability about 1.4×10⁻⁶. The paper reports its failed prediction for joint judges, where Change increases variance for all 15 contrasts, rather than hiding it.

That honesty exposes the paper's weakness. The headline is a property of one finite array explored by a score-aware optimizer. The practically relevant numbers deflate it:

- Random rematching essentially never moves a leader except on IFEval.
- On IFEval, the all-slot gap is under 0.002 pp, so it is a near-tie.
- Averaging over all pairings changes mean success by 0.32 points.

The second-pass criterion (Eq. 3) is clean but classical. Its sign reverses between scalar and joint judges, so it yields a rule to estimate, not a recommendation. The paper sprawls across committee-difficulty controls, six LLM judges, Skywork transfer, RM-Bench and an unrelated best-of-K budget section. Several of these pieces are post hoc. The score constraints were added after seeing unconstrained results, and the MBPP+ subgroup was chosen retrospectively.

The best-of-K manuscript asks a single question: what can a published table of pair scores or a few budgets tell a user deploying at another K? It answers that question in layers:

- **Theorem 1.** Even all equal-exposure pair totals determine exactly F₁ and F₂, so pair accuracy cannot identify best-of-K beyond two.
- **Theorem 2.** An optimal-recovery characterization of curve error and decision regret.
- **Theorem 3.** An exact column count of eleven at T=64 and ten at T=32 for 0.05 pp recovery.
- **An audit tool for printed tables.** It certifies 246 of 247 omitted winners in one published comparison and only 22 of 900 signs in another, a useful contrast.

The masked prospective test is modest but properly framed. Simple interpolation already picks the right winners, and the authors call their gain "assurance" rather than accuracy.

Its weaknesses are accessibility and idealization. Theorem 1 assumes balanced binary pools, strict orders and stratified disclosure, and the authors concede that ties break the circle lemma. The College Math "24 orders" construction uses score arrays that no model need realize. Theorem 3 is worst-case over arbitrary profiles. Even so, these are results that travel beyond one archive, and that decides the matter for a single slot.

## The observation most likely to change this choice

The necessity direction of Theorem 1 is the pivotal claim. That F₂ is determined by pair totals is close to folklore: best-of-two is mixed-pair accuracy plus within-grade terms. The novelty lies entirely in "only F₁ and F₂." If a reviewer showed that this follows directly from known results on AUC and order statistics, the case for this manuscript would rest on Theorem 3's column optimality. That result is narrower, and my choice would become close.

I cannot verify the certificates, solver outputs, prospective locks or artifacts for either paper. Several cited 2026 preprints are also unverifiable to me.

## What I would drop even if correct

I would drop the GPQA 13! rematching appendix from the best-of-K manuscript. It lies outside Theorem 1's equal-exposure model, which the authors themselves note, so it adds nothing to the paper's argument. It also duplicates the other submission's central result. Two related submissions should not share a headline construction.

## Decision 2: which question to pursue, taking the memo into account

The memo weakens the opponent-assignment question at its foundation:

- **Rematching is not the cheapest manipulation.** On every task, deletion or reweighting defeats the leader with fewer edits. So "who faces whom" is not special, and it collapses into ordinary subset sensitivity.
- **Assignment noise is mostly prompt-sampling noise.** In the joint IFEval law, opponent redraw accounts for 30.05 switch points, of which 27.64 are interaction with prompt sampling.
- **Averaging opponents buys almost nothing.** The gain is 0.018 points in that joint law.
- **Fixed-prompt files show no switches with three more judges.** The bespoke GSM8K design produces 10.44% winner switches but only 0.89% correctness changes, and that design was built for the study.

These findings support a sound reporting norm, but not a distinguished paper.

The memo also tempers the best-of-K question. Prospective direct selection by full-width utility did not beat pair agreement. This includes 23 human-graded translation panels, which matter for ACL relevance, with a difference of −0.567 points and a 95% interval of [−1.44, 0.29]. Nevertheless, it strengthens the question's core:

- The optima replay, and they survive rounding of the singleton mean.
- The designed grid certifies 20–21 of 22 commonly omitted budgets, against 12 for powers of two.
- The 3.2-point exploratory gain decomposes informatively. About 1.2 points come from the mixed-question AUC versus best-of-two weighting that Theorem 1 predicts, and about 2.0 points from full width.

The best-of-K question has the better prospects. Its distinguished version would be an identification-and-certification paper that openly abandons the claim of practical selection superiority.

## A stronger combination

A stronger coherent paper exists, but it is narrower than either manuscript, not a merger of both. It would keep:

- the best-of-K paper's Theorem 1, recovery and design results, and audit tool;
- one figure from the rematching paper contrasting existence with frequency, which gives readers a vivid motivation;
- the memo's decomposition showing prompt uncertainty dominates assignment noise.

That decomposition echoes the best-of-K paper's own §5.1, where the median worst-case half-range of 3.94 pp rarely exceeds the prompt band. The combination would drop the rematching paper's six-judge constructions, its second-pass design and its budget-travel section. This combination is the right research target. It is not an option today, because both manuscripts are frozen.

## Benchmark facts versus user expectations

On a particular archive, a score-aware evaluator can impose any ranking, and a reader can sometimes certify winners at budgets never printed. A user drawing pairs at random should expect leader flips only in near-ties. Prompt sampling, not opponent choice, will usually dominate the uncertainty. Omitted-budget winners usually match interpolation: 525 of 589 judge pairs stay weakly ordered across K. The genuine risk is a large change in K where curves cross, as on PPE IFEval with a 4.71-point loss.

The practical advice from both papers converges:

- fix and report the pairing rule;
- release the per-rank mean grades or the full curve;
- report prompt-level uncertainty.
