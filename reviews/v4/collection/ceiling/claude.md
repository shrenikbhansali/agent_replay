# Decision memo: `verified-display-v2.1` (design review only, no new outcomes)

## Verdicts

- **D0: Go.** It needs no student fits, and it can answer the question that determines whether the rest of the study is worth running.
- **D1 as specified: Conditional.** Gate it on the teacher-only exposure check in §4.
- **Confirmation: No.** The test sequence contains a structural contradiction, described below, that would likely end confirmatory inference before any mechanism claim is tested.
- **Outstanding Paper as designed: I still would not advocate.** The likely headline is a conflict-accuracy shift of about 1 pp from post-acceptance shuffling, and its novelty remains unverified. A reframing around position-free outcomes and designed cue doses could reach that bar. I would not predict that it will.

## 1. What changed, and what still undermines the paper

**Resolved.** I checked these against the plan, the spec and the checker:
- Order-averaged C is the primary utility.
- G is signed and oriented.
- Source and intactness strata and the replacement panel are in the claim rule.
- Equal-dose controls Sm/Tm are present.
- Sd/Sr is present, with an explicit admission that it cannot identify skew.
- J is retargeted to G, with the exact decomposition C(S)−C(L) = [C(S)−C(J1)] + [C(J1)−C(L)].
- An intersection-union test is used within each stage.
- The cost check fails closed on null measurements.
- The X2 overlap is flagged.

The counts reproduce by hand: D = 512 (D5's 104 after overlap removal), 136 per bank and seed, 2,552 by default, 8,704 at maximum, X = 288, F = 156.

**Still open (minor):**
- Omni-MATH and MATH-500 are pinned by Git blob only.
- R−L is not registered as a must-fail calibration.
- There is no feasibility gate on Omni-MATH zero-pass rates.
- The "C3" row in the table has no counterpart in the spec.

**Serious contradictions:**

1. **The test order puts fragile conjunctions ahead of the science.**
   - Stage 2 requires C(S)−C(J1) > 0 in both domains, for Mistral and for Gemma.
   - Yet the plan itself says that J1 retaining S's gain is an *informative* result: content pairing rather than count.
   - Under fixed sequence, that informative outcome halts inference before localization (stage 4) and discrimination (stage 5).
   - Stage 3 makes things worse. It requires A(S) to beat every affordable comparator, including V, A and the two-call selector, on the full workload. That is the least likely claim to hold, and it still gates every mechanism test.
   - *Fix:* use parallel families with a split α (for example, 0.0125 each for "separation → localization → discrimination" and for "reinstatement → deployment"), or reorder so discrimination precedes deployment.

2. **The "crucial causal experiment" may have no natural support.**
   - *Known, observational:* in the released GenSelect lists, singles put the pass first 535 times and last 519 times, a passer-first excess of about 1.5 points.
   - If the teacher panel resembles this, J0 and J1 differ by a handful of rows per stratum. The 32-row floor would then fail, and the only strong single-success skew on record comes from a deliberately selected judge.
   - The design never states what happens if natural E₁ is about zero. In that case the S effect cannot be skew removal at all.

3. **The title's claim depends on a deferred extension.** "Which verified examples teach position bias" requires a direct manipulation of tie skew. The plan reserves that claim for X4, and defers X4 until the causal tests are resolved. The dependency is circular.

4. **The default comparator is wrong.**
   - S requires grading the unselected candidate to know whether a row is a single or a tie. B requires no extra grades.
   - Once those grades are paid for, V, A and U are the fair competitors, not L.
   - B is the plausibly routine practice. It should be the deployment default, and "S beats B net of grading cost" should be the deployment claim.

5. **The familiar-solver control is family-contaminated.**
   - The replacement proposer Qwen3-14B shares a family with the Qwen3-8B student.
   - The checker enforces only checkpoint disjointness, so it passes this overlap.
   - Same-family self-preference is exactly the "familiar solver" confound. Report replacement results excluding that pairing, or add a proposer outside every student family.

6. **Position is not spurious by nature.**
   - *Known:* GenSelect ties pass in the first slot 63.4% of the time versus 51.4% in the last.
   - Real candidate orderings can carry signal. Fair-coin evaluation defines the position cue as spurious by construction.
   - Any deployment claim must therefore name the serving-time ordering.

## 2. Discoveries I would advocate for

### Strongest candidate: verified demonstrations carrying a shortcut suppress learning of correctness

**Counterintuitive observation (hypothesis).** A cue that carries no information at test time reduces the student's ability to tell passing from failing solutions, in proportion to how predictive the cue was in training. The harm would appear on outcomes that contain no position at all. Shuffling would then be more than recalibration: the cue crowds out content learning.

**Why the outcome choice matters.** Under a pure offset model, order-averaged accuracy moves only second-order in the offset, and isolated scoring does not move at all. A first-order drop in isolated discrimination therefore cannot come from positional calibration.

**Best mundane explanation still standing.** Generic augmentation, or difficulty composition: displays that vary more regularize the student.

**Decisive experiment.**
- *Population:* Mistral-accepted singles in both domains, Qwen3-8B and OLMo-3-7B students, three seeds.
- *Contrast:* the accepted set, targets, batches and initialization are held fixed. Only the share of passer-first displays changes: 50%, 70%, 90% and 100%, assigned within strata by random ranks.
  - This promotes J2 and replaces J0/J1/Sd/Sr as the primary causal arms. That is 16 arms per bank against the current 12 in this block.
  - A matched augmentation control keeps 50% but swaps the same number of rows, so the amount of display variation is equal across doses.
- *Outcomes:*
  - isolated pass-ranking AUC on same-solver, minimal-edit pairs (see §3);
  - order-averaged C on the replacement panel.
- *Failure criteria:* no monotone decline in isolated AUC from 50% to 100% in either domain, or an equal decline under the augmentation control. That leaves a paper about offsets, not about learning.
- *If null:* this is still informative. Shuffling is a recalibration fix only, and the paper becomes a solid, bounded methods paper.

**The figure.** Isolated AUC and C plotted against realized training cue predictivity, one panel per domain, with lines for student families. Overlay rug marks at each natural teacher's measured E₁ and E₂, so readers can see where real collectors fall on the dose curve.

**What to replace.** Drop J0/J1, Sd/Sr and Sm/Tm as primary arms in favor of the dose arms. Keep U, V and A. Cut the full C1 to two teachers plus Gemma.

### Alternative: verified selection training teaches anchoring

**Hypothesis.** Because targets are always a displayed candidate, students learn to copy. On zero-pass displays they then fail problems they solve alone.

**Known evidence.** In the earlier exploratory study, 998 of 1,034 paired errors reproduce both wrong answers, and grades trade at the first differing token in 6,905 of 7,002 pairs.

**Mundane explanation.** The prompted base student is already distracted by candidates.

**Experiment.**
- Vary the fraction of training rows whose verified target is a fresh solution rather than a displayed candidate: 0%, 25% and 50%.
- Outcome: accuracy on zero-pass items relative to unaided, and on one-pass items.
- *Fails if* zero-pass harm does not exceed the prompted-base harm.

This alternative speaks directly to the question of whether students use information beyond copying.

## 3. Separating real errors, discrimination and use beyond copying

**(a) Wrong choices that change task success.** Measure per-item transitions on one-pass conflicts: correct adoption, wrong adoption, new solution, neither. Use order-averaged grades. Add zero-pass anchoring losses, because full-workload accuracy can hide them.

**(b) Learning to discriminate quality.**
- Isolated pass scoring removes position entirely.
- Removing source requires **same-solver conflicts**: two samples from the same proposer, one passing and one failing. X1 already draws two samples per solver, so this costs only extra evaluation decoding.
- Removing surface cues requires **minimal-edit pairs**:
  - Code: single-operator mutants of passing programs, confirmed to fail hidden tests.
  - Math: one altered intermediate value, propagated through the solution, with the corrupted version confirmed to fail.
- A content-aware copier keyed to completeness, length or style cannot separate a minimal-edit pair. Only correctness sensitivity can.

**(c) Use beyond copying.** Under the present data, copying dominates, so do not claim it. Test it only through F2-style complementary-ingredient items. That belongs to a separate paper.

**Is the strongest paper achievable if copying dominates?** Yes. Copying is the channel. The science is what governs the choice. A student that copies but chooses correctly on same-solver, minimal-edit pairs has learned discrimination.

**A decision that matters in practice.** Fix a deployed best-of-2 pipeline at equal compute, with a stated serving order (random, or proposer-ordered). Compare L, B, S net of grading cost, V, A and two-call averaging on full APPS and MATH test accuracy. The practical claim holds only if a collection choice changes deployed pass rate beyond what B, which is free, already delivers. Audit whether public pipelines already shuffle in D0. It costs nothing, and the novelty claim hinges on it.

## 4. Go/no-go

**Go now: D0, plus a teacher-only exposure audit on development stems.**

**The cheapest decisive check (no fits).** For all three development teachers, collect paired-order acceptances. From these, report:
- E₁ and E₂;
- the share of order-dependent rows;
- the number of J0/J1 differing rows per stratum;
- how concentrated passers are by solver;
- the yield of same-solver conflicts and minimal-edit pairs;
- base students' isolated AUC on minimal-edit pairs, as a headroom check.

**Then one 24-fit probe.** Mistral teacher, both students, both domains, three seeds, 50% versus 100% passer-first. Outcome: isolated AUC.

**Sufficient for me:**
- a monotone, position-free dose-response in both domains and both student families;
- the effect persists on same-solver minimal-edit pairs and on replacement proposers outside every student family;
- the augmentation control does not reproduce it;
- natural teachers fall at doses where the predicted harm is non-negligible;
- a deployed pass-rate difference that survives charging for grades.

**Insufficient:**
- G or W changes alone;
- C gains concentrated in one solver;
- gains only on the original proposers;
- Sd ≈ Sr;
- effects that appear only under the selected exploratory judge.

**Redirect the campaign if either holds:**
- natural |E₁| is about as small as GenSelect's roughly 1.5-point excess *and* tie exposure is small; or
- the 100% dose leaves isolated AUC unchanged.

The honest conclusion would then be that position cues in verified selection are learned as removable offsets and are minor at natural doses. That is publishable and useful, but not an award case. The anchoring direction becomes the better bet.

**Candidly:** the current v2.1 confirmation is unlikely to clear an Outstanding bar. The reason is not rigor. Its primary outcomes cannot separate learning from recalibration, and its central contrast may have no natural support.
