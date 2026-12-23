# Which parts of a tool call survive when the menu disappears?

**Interim decision · 22 December 2026 · 08:46 UTC · Development evidence only**

[Original decision criteria](CHECKIN1_SYNTHESIS.md) · [Campaign handoff](AGY_CHECKIN1.md) · [Proposed confirmation](notes/936_fresh_lock_proposal.md) · [Next experiments](#next-experiments-for-antigravity)

**Lead with learning from verified successes.** Keep controlled replay as the causal foundation. Make the public checkpoint study a boundary test. Keep the confirmation populations sealed. The most promising paper now asks a more specific question than the initial reviews did. *Which parts of a successful tool call does an agent learn to reproduce when the interface stops supplying the answers?*

The evidence so far favors a story about **remembering how to invoke a tool**. The original experiments showed that presentation changes which tool the model selects. The new runs suggest that presentation also changes whether the model recalls the tool's argument fields after the correct tool has already been selected. Supply only the missing schema information and see which advantage disappears.

For example, on APIGen item 81, both 7B continuations after `euclidean_distance` supplied the right coordinates. Recorded replay produced `{"point1":[1,2],"point2":[4,6]}`. Uniform replay produced the required `{"point_a":[1,2],"point_b":[4,6]}`. This is an actual paired result from seed 92102.

## Why this direction leads

I recomputed the following contrasts from the [921 APIGen](results/program/921_apigen/) generations, including the [corrected prefix runs](results/program/921_apigen_cross/). These are balanced parents only. The 7B rows use seeds 92102 and 92103. The 1B rows use 92101–92103. The same 256 development requests are shared across fits. Biased X1/Y1 histories are separate controls.

Each practice request gets four attempts. **T** trains on the presentations that succeeded. **I** independently recombines the two aids while preserving each record's list and example exposure. **U** divides each accepted record's credit equally across all four presentations. **D** has neither aid, **F** lists tools and argument signatures, **R** gives examples, and **L** gives both. All differences below are percentage points of exact tool-and-arguments accuracy.

| Paired comparison | 7B | 1B |
|---|---:|---:|
| First update, I − T, unaided | +2.54 [0.78, 4.69] | +6.90 [2.34, 12.50] |
| First update, U − T, unaided | +3.71 [0.98, 6.64] | +12.89 [6.38, 20.18] |
| First update, U − T, list retained | 0.00 [−1.56, 1.56] | +2.86 [−0.26, 6.64] |
| Two waves, T − frozen, unaided | +7.03 | +12.63 |
| Two waves, U − T, unaided | +4.69 [1.17, 9.18] | +13.54 [5.21, 22.40] |
| Two waves, U − T, unaided novel calls | +3.70 [0.29, 8.13] | +12.76 [3.84, 22.03] |
| Same novel calls with the calibrated parent selector held fixed | +3.70 [0.62, 7.94] | +9.47 [2.76, 17.88] |

**The first row is the strongest scientific comparison.** The same parent, accepted targets, record weights, step membership and number of updates produce different unaided accuracy, even keeping each aid's marginal exposure fixed. The number of nonzero presentations can differ. U also changes the marginals. The second wave follows each policy's own stream and measures total policy value. Both policies improve over frozen here.

**The recorded policy mostly preserves an existing preference.** Applying the wave-one practice signs to the same nonzero tools at every checkpoint gives mean aligned gaps of 6.33 → 6.37 → 5.16 pp for 7B parent → T1 → T2 and 11.73 → 10.68 → 9.83 at 1B. U2 ends at +0.35 and −0.60. The positive T1 − I1 contrast alone cannot establish that learning created or amplified the preference. The balanced STE parent-to-T1 shifts are negative for all three seeds at both sizes. Keep the original emergence criterion.

## The finding that changes the next experiment

Study [920](notes/920_results.md) traced 83% of the old STE executor gain to empty calls. APIGen removes that problem. Of 256 nonempty requests, 162 have a tool and full argument object absent from teaching and both practice waves. Only **74 of those 162** have at least two top-level fields. Novel objects can reuse individual values. These are graded calls, with no live API execution.

I held the calibrated parent selector fixed on D and compared U2 with T2 on those 162 requests. For each change between correct and incorrect, I classified the incorrect output. Net counts are fixes minus regressions, summed over the fitted seeds.

| Model | Fixes / regressions | Net exact calls | Wrong keys, same bag of values | Wrong keys and different values | Correct keys, wrong values | Other |
|---|---:|---:|---:|---:|---:|---:|
| 7B | 13 / 1 | +12 | +6 | +7 | −1 | 0 |
| 1B | 51 / 5 | +46 | +19 | +26 | +3 | −2 |

**The dominant change is getting the field set right.** At 7B the fixed-selector gain comes from five of 31 represented tools. In six net fixes, the wrong call already contained the right multiset of top-level JSON values. The two-wave 7B free-generation gain on the 74 multi-field cases is +3.38 pp [−2.05, 11.43]. This is a good reason to test schema recall directly before claiming general value reasoning. The categories are descriptive. An output can have multiple errors.

The same pattern appears without forcing a prefix. On novel D calls after the first update, 7B I gains ten net successes over T across the two fits. Three involve the tool name and seven involve the field set. At 1B the corresponding 32 net successes break down into 15 names, 14 field sets, two invalid calls and one value error with correct fields.

## What to do with the other results

**One-attempt STE gives a useful warning about selection.** Across the [three balanced 7B streams](notes/921_922_ste_results.md), T beats frozen by 2.00 pp on L and loses by 4.54 pp on D. The paired change is −6.54 [−9.83, −3.62]. U matches T on L and recovers 5.13 pp on D. But 297 empty calls account for 92 of the 123 net recoveries. The [worker](src/stream921.py) and bills show 103–104 U updates versus 27 T updates. Accepted D/F versus R/L totals under T were 185/221, 212/193 and 198/215. They do not establish consistent marginal starvation.

The original proposed comparison was **T versus fresh rendering when only examples disappear**. T leads fresh by 0.83 pp on L and 0.08 on F, with a change of −0.75 [−3.08, 1.71]. No mean ranking reversal there. The T versus frozen reversal under loss of *both* aids is a separate exploratory observation.

**There are two useful operating points.** In [928](results/program/928/olmo7/), balanced seeds 92801 and 92802, collecting only L successes and replaying them on D gives 82.81% D on each seed using 384 training checks. Four-attempt U gives 82.03% D on each using 1,536 checks, with higher mean L accuracy (86.52% versus 82.23%). The two D scores are only two requests apart per fit, a +0.78 pp difference [−1.95, 3.32]. Against recorded replay, L-to-D loses 3.32 pp on L and gains 4.30 pp on D. Both seeds reverse rank but the paired change is uncertain at +7.62 [−1.56, 15.23]. Frozen sampled best-of-16 averages 83.79% D with oracle verification. Compare the costs over a specified deployment horizon.

The [updated search results](notes/928_932_results.md) deserve an item-level comparison. On 7B balanced seeds, L-to-D solved 10 and 13 requests missed by all 16 frozen samples. The frozen samples solved 15 and 13 that L-to-D missed. At 1B balanced, those counts are 34 versus 11. A miss in 16 draws leaves the parent's underlying probability unknown. Compare first-pass success and the additional yield of search after training.

[927](results/program/927/) also favors aided collection and redistribution over ordinary replay on D in all four runs, but uses about twice the steps and lacks the corresponding static-memory distillation arm. Evidence for memory synergy is still missing. Swapping memory at evaluation on D provides a sanity check because D never retrieves examples.

**Released models are useful external evidence.** [923](notes/923_results.md) finds +15.10 pp excess order sensitivity for 7B OLMo SFT→DPO, zero at 13B and the opposite sign for Zephyr. [935](notes/935_toolace_results.md) finds neutral aliases help candidate scoring on all eight larger checkpoints and hurt all three 1B checkpoints. Native name accuracy improves on ten of eleven. [930](notes/930_results.md) shows trained agents sometimes keep emitting the old name after a rename. These studies motivate one matched test of learned names, token length and schema visibility. Candidate scores, generated names and successful tasks answer different questions.

**Drop graph repair from the proposed primary tests.** I added a missing comparison using the [923 scores and masks](src/analyze923_lineage.py). Both alternatives have the same full historical parent calibration. At 50% child coverage, partial child calibration scores 59.72%, reusing the parent alone 69.62%, and adding the graph 69.29%. The graph loses to parent-only on **seven of nine** transitions. At 75% the means are 69.62% and 69.66%. The two positive transitions share the 7B SFT parent. The nine rows overlap, so these averages summarize this panel. ToolACE's changing candidate sets also need a separate definition of historical coverage.

**Keep the controlled mechanism as the fallback paper.** [925b](notes/925b_7b_prospective_results.md) gives a monotone 7B greedy gap from 0.91 to 11.29 pp and a final-stage reversal from +6.47 to −2.60 pp. The 1B linear slope transfers to greedy accuracy (R² 0.864 on realized exposure). The [same scorer](results/program/925b/olmo7_prospective_eval.json) gives R² 0.235 for linear trie accuracy and −3.073 for the nonlinear logit forecast. Report the endpoint. [929](notes/929_results.md) shows persistence under full tuning at 1B. [933](src/policy933.py) estimates selective replay by mixing outcomes from two global fits. A real selectively trained model is still needed.

**Retries help both sides.** Reaggregating [924](results/program/924/rollout/olmo7/) with [889's orientation](src/effects889.py) on the same 120 ALFWorld games and six X/Y fits gives 44.58%, 47.57% and 53.23% wins at zero, two and full retries. Familiarity gaps are +2.92, +2.36 and +2.85 pp. Full versus zero raises wins by +8.65 [5.87, 11.75] while changing the gap by −0.07 [−1.78, 1.53]. Reducing error feedback at two retries changes the gap by −0.07 [−0.30, 0.16]. This weakens a retry-based explanation for the difference between the old single-plan and interactive settings. Other forms of feedback remain open.

## Next experiments for Antigravity

Continue active work and verification under [the existing handoff](AGY_CHECKIN1.md). Use fresh versioned outputs, H100/H200 preferred. My suggested split for new exploratory GPU time is **65% learning and diagnostic controls, 25% transfer and executable tasks, 10% targeted interface tests**. No queue changes were made for this memo.

1. **Protect the measurement first.** [STE 922](src/stream921.py) and [928](src/regime928.py) still force the tool name plus a space and opening brace. The archived generations include malformed continuations and some parent joint scores near zero. Quarantine those crossed metrics. Preserve the free generations and completed fits. Use the [corrected name-only procedure](src/recross_apigen.py), check token boundaries and regrade a small sample before scaling. Re-decode available weights first. Where a final adapter was discarded, reproduce it in a versioned run. Report fixed-selector differences separately from symmetric swap attribution.
2. **Run the decisive schema intervention.** On the same dev requests and existing parent/T2/U2 adapters, cross natural generation, a fixed tool prefix, the same tool with the correct signature supplied, and the tool plus a constrained key skeleton. Include names-only menus, types without names, shuffled irrelevant signatures of equal length, and consistent key renaming. Separate optional fields, malformed calls and value binding. The gold skeleton is diagnostic only. Use executable checks on disjoint new requests with unseen values and argument roles. If the U advantage mostly vanishes when keys are supplied, lead with schema recall. If it persists on values and execution, broaden the claim.
3. **Separate discovery from replay.** Cross one random attempt versus one L attempt with recorded, fresh, D-only and uniform replay in STE and APIGen. Within a collector, clone the same accepted set, optimizer and batch order. Include repeated recorded views and a single randomly redrawn view per update. Match updates, target credit and effective records per step, then compare a second set at fixed total tokens. Keep the four-attempt T/I/C/U experiment as the causal reference. Pair collectors on their shared accepted records as a diagnostic and retain full own-stream evaluations for utility. Include frozen, ordinary prompt dropout and a repeated T noise control. Save every intermediate adapter and failed proposal.
4. **Replicate the decision.** Prioritize more balanced 7B seeds, one independent model family, then a truly separate executable task population. Run the same checkpoint and tasks before and after training under randomized aliases with token length and slot assignment controlled. Finish the 924 branches and verify the order-dependent sign. Defer larger checkpoint sweeps and graph extensions. If transfer is weak, run the real 20% selective replay intervention against random allocation and simple fresh replay under equal cost.
5. **Revise [936](notes/936_fresh_lock_proposal.md) before any unlock.** Keep 878 assessment, 919, 265 confirmation and all proposed fresh outcomes out of development. Check historical overlap, templates, schema and tool counts, and power on development data. Specify one matched first-update causal comparison and one deployment comparison at a fixed budget against a strong simple baseline. Preserve F and D separately. Lock one policy per endpoint, thresholds, analysis, error handling and multiplicity. Five paired histories give a minimum one-sided exact sign-test p of 1/32, above 0.025. Plan independent replication and cluster inference accordingly. Return a revised proposal for review.

**Decision on the next readout.** Promote the learning story if the matched advantage survives on a separate family and delivers better calls or wins under a realistic deployment budget. If only D benefits, state that boundary and compare with simply serving the signature. If matched gains disappear, center the paper on predictable replay bias, its reversal and calibration. Reopen the public-model direction as a lead only if a controlled interface change moves verified task success across families.

### How to reproduce the interim comparisons

The additional analyses above are exploratory. Use the GPU IDs in each study's `checked.json` and the corresponding sealed files in `runs/`. For the balanced APIGen rows use `outputs.json` and `logp.npz` from [apigen921.py](src/apigen921.py), substituting `runs/recross_apigen_olmo7_7876991/cross.json` for 92102 B and 92103 B. Apply the worker's grader. Use the archived parent D calibration for both executors, score wrong routes zero and divide by all 162 requests per fit. Classify a wrong result by name, parse validity, top-level key set, then value equality. For matching bags, sort the canonical JSON encodings of top-level values with duplicates retained.

For intervals, average paired item differences across the indicated fits, resample the represented tools or ALFWorld rooms with replacement 10,000 times using NumPy default_rng(1222) multinomial counts in sorted cluster order, and recompute the request-weighted difference. Report percentile 2.5 and 97.5. These intervals condition on the fitted seeds and are unadjusted for exploration. For ALFWorld orient X toward D/L only when home is last, reverse otherwise, and orient Y oppositely. For the parent-only baseline, add `fit_prior(parent_rev[224:288, :32])[0]` to `child_rev[:192, :32]` before argmax. Use the same ten masks per coverage as 923 for the graph comparison.
