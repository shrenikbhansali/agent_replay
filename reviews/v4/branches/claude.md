# Decision memo: "When does a later token matter?"

**Decision: Revise.** Do not fund a later-split training campaign on GenSelect. Fund two small experiments first: one structural test and one split-versus-complement test on the archive. Nothing below is a manuscript score. Every result named here comes from your packet. Everything else is a prospective experiment.

## 1. Size of the advance and the case against

As stated, the advance over the protected paper is small. Under teacher forcing, each position's loss conditions on the gold prefix. Seen through a prefix tree, a later split with surviving alternatives is structurally a first split rooted deeper. The prediction that it matters if a competitor survives follows from the saved paper's framing plus the tree, which your related work already cites (\citet{calibration}). The two-program "one token later" null was always ambiguous for this reason. In that setting, no displayed alternative shares the prefix at j+1, so you cannot tell "no competitor" from "student already committed."

The strongest case against the direction is your own evidence:

- **Real-log learning signal is weak.** Redrawing the first-split label on GenSelect moved the gap only 0.5 and 0.6 points, with sign changes across seeds. Later splits carry less positional mass than the first split.
- **The 37.7% is not a learning estimate.** It is a rank identity on displayed positions.
- **The usable bank is tiny.** There are 196 later splits on 148 lists, and only 67 lists are clean at every split. Median depth is token 20 versus token 3.
- **A cheaper explanation exists.** A student that learns "copy slot k" from the first split or from whole-solution exposure would make later splits redundant. The projected gradient at a later split would then be near zero.

**Would I champion it for an ACL oral or Outstanding Paper?**

- **Today:** no.
- **On a clean controlled positive:** no. It would be a solid section that extends the mechanism to depth, not a new paper.
- **With a specific further finding:** I would argue for it if two things held. First, split-only credit must reproduce most of the real-log display effect while the complement does not. Second, a preprocessing reweighting at split tokens must deliver verified gains on unseen proposers in both families. That would connect mechanism to collection, which the current paper explicitly cannot do.

## 2. Most damaging confound and one decisive experiment

**Confound.** Depth is entangled with commitment. A later split differs from the first split in where it sits and whether the student has already fixed a slot. It also differs in surprisal and in how much loss it attracts. The adjacent-preceding control matches depth only roughly.

**A conceptual point to correct.** The student never sees pass labels. "A passing competitor survives" is therefore not observable. What the student can see is that a displayed candidate shares the prefix and differs at t. Passing status belongs to data accounting: it defines which teacher choices are arbitrary. It should not appear in the learning hypothesis.

**Experiment: same step, same bytes, competitor present versus already gone.** Use execution-verified code, where equivalent variants are cheap to build through renaming and equivalent expressions.

1. **Construct lists.** For each training list, fix the recorded answer A and a target step t > first split. Build two alternatives:
   - B_late shares A's prefix through t−1 and differs at t.
   - B_early differs from A at some s < t.
2. **Hold everything else fixed.** Both lists contain A at identical bytes, the same distractors and the same slot numbering.
3. **Intervene.** In both conditions, the only change is which display (A in slot i versus slot j) supplies the loss at t. Use your two-rendering runner with a common divisor and identical example order.
4. **Read out.** Use the order gap C_h on held-out conflicts and copy-direction errors.

**What to match:**

- B's slot, length and token frequency.
- Base-model surprisal of A_t in each context, reported with overlap.
- Per-slot total credited weight.
- Tokenization of t under both tokenizers.

**Negative controls:**

- B_early serves as the matched control.
- A format placebo swaps displays at a non-split token.
- A non-passing B_late should replicate the effect if the mechanism is local copy ambiguity. If it does not, something about pass status leaks.

**Falsification:**

- late ≈ early, both nonzero: depth or context explains the effect, so drop the surviving-competitor claim.
- Both ≈ 0: the student commits at the first split, so drop later-token relevance.
- **Support:** late − early with a paired lower bound above zero, the same sign in Qwen and OLMo, and the same sign in all seeds.

## 3. What would justify a real-data claim

**Keep three layers separate:**

- **Data accounting:** the existing prefix audit. It is descriptive only.
- **Inference effects:** position sensitivity of frozen models. No training involved.
- **Training effects:** trained students on unseen tasks. Only this layer licenses "learning" claims.

**Minimum viable pilot.**

- **Engineering check:** run the mask arms (first-only, later-only, matched non-split, both, complement) on the 148-list bank to confirm exact endpoint reproduction. This is an implementation check only.
- **Power simulation:** before any further fits, simulate power using the seed variance from your redraw and reversal fits.
- **Pilot outcome:** use the extreme-position gap on ≥3-candidate held-out lists, where reversal produced detectable 23–30 point shifts. Original-order accuracy is too noisy at OLMo's 0.8.
- **Uncertainty unit:** test problem crossed with independent fit. Cluster training lists by question stem. Training lists are not outcomes.

**Stop rule.** Declare it in advance. Stop the real-data line if either condition holds:
- The structural experiment's upper bound on late − early falls below a declared fraction of the same-setup first-split effect.
- The power simulation shows the minimum detectable effect exceeds anything the bank can deliver.

**Operational test.** Use one teacher-forced pass with split tokens reweighted to conditional-uniform credit. Compare against these baselines:
- unmodified credit
- full redraw
- shuffle
- the best ordinary repair, such as two-order inference

The outcome is execution-verified accuracy on an independent bank with new proposers. Keep your two-point bar, the paired lower bounds and the preservation margin.

**Avoid:**
- any confirmatory campaign on 148 or 67 lists
- reviving the lexical predictor
- mediation claims from 37.7%
- pooled switch endpoints
- touching the 1,536 development groups

## 4. A different bet

The stronger paper asks whether token-level split credit explains the real-log effect at all.

**Cheapest discriminating experiment.** On the archived GenSelect lists, swap displays only at all split tokens (first plus later), versus only the complement, versus full reversal. Use the identical runner and score the ≥3-candidate extreme-position gap.

- **If split-only recovers most of the full shift:** your mechanism governs a real collection. That is a major claim, and later splits become a natural sub-analysis.
- **If the complement carries it:** the real-data effect is a whole-solution position association. The token story stays a sensitivity result, and the later-split direction should stop.

**Run order:**
1. The split-versus-complement experiment, because it uses existing data and has a large detectable outcome.
2. The structural same-byte experiment in code.
3. Nothing at GenSelect scale until both are in.
