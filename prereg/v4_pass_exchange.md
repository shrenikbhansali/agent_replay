# Which part of a teacher's choice survives?

27 December 2026. Exploratory factorial adaptation of public OpenMathReasoning GenSelect lists. Prior exposure includes the three-shard census, early OLMo factorial pilots and the paired seed 140102 original, ties-shuffled and singles-shuffled outcomes. On that seed permuting only ties reduced first-minus-last accuracy by 14.75 pp on Qwen3-8B and 19.50 on OLMo 3 7B. The first OLMo seed had **increased** that gap by 5.25. This inconsistency and the many moving parts in a full permutation motivate a narrower experiment. It does not change the original pilot comparisons.

## A natural starting point and three interventions

Use the exact 2,000 lists from the [existing bank](../src/v4/public.py), 1,000 single winners and 1,000 with more than one match to the reference by the existing answer parser. List lengths 3–6. Use the released choice of the teacher. On a multi-match list let U denote this chosen solution and V another match with a distinct whitespace-normalized text. Choose V by a fixed hash of the record and solution body, independent of position and outside all training seeds. Resolve any duplicate V in favor of its first copy and report the count. Never shuffle other solutions. Do not change single-winner examples. A teacher might prefer U because it contains better reasoning. Do not describe U and V as equally good without that qualification.

| Cell | Display | Credited solution | Credited index |
|---|---|---|---|
| 00 or Original | Released | U | U's original index |
| 10 or Move | Exchange only U and V | U | V's original index |
| 01 or Change | Released | V | V's original index |
| 11 or Both | Exchange only U and V | V | U's original index |

Every candidate appears in every cell. There is **no change to correct positions** as a set, even on ties. The decision to retain a list, its training step, the set of passing digits and each single-winner label remain identical. Original and Both give the same index labels on every training example. Original and Move give credit to the same underlying solutions. Original and Change use identical prompts. The teacher's rationales are excluded in all cells. The model predicts only one displayed index. This is a controlled adaptation of a real selection log and differs from training an unrestricted reasoning selector.

Reconstruct the original training filter for both the released list and its ordinary random permutation (both within 3,840 tokens), trim to complete updates of eight, and require no truncation in the new paired swap, with a maximum prompt length of 4,096 tokens. Verify original metadata, retained input digests, initialization, all answer-index and validity masks, prompt order and exact label equalities. If a hash or token limit fails, stop that comparison and report the issue. No seed-dependent filtering after looking at test performance. Use the same load, LoRA and schedule as the Original arm. Primary clean pilot seed 140102. Expand to 140103 and 140104 if feasible. Do not reuse the recovered 140101 adapters in this comparison. Both Qwen3-8B and OLMo 3 7B. Original jobs with intact metadata can be reused.

## Estimands and panels

Let G be the difference in selection accuracy between moving the only passing solution to the first and to the last position, averaging the same 400 distinct test problems. Define three signed contrasts of the four potential training rules.

- **Index contrast** $D_I=(G_{00}+G_{11}-G_{01}-G_{10})/2$. A positive sign says that configurations preserving the original target indices learn a larger first-position advantage.
- **Credited solution** $D_C=(G_{00}+G_{10}-G_{01}-G_{11})/2$.
- **Display** $D_P=(G_{00}+G_{01}-G_{10}-G_{11})/2$.

These are orthogonal factorial contrasts. Target indices are a deterministic interaction of solution choice and display. It is impossible to independently manipulate all three. In particular an index contrast does not identify a natural teacher's intent. Also show the two simple differences changing only the target on the same prompt, and the two differences moving a credited target while keeping its identity. Evaluate whether the index contrast dominates both alternatives in absolute value, with all signs and uncertainty. The directional prediction is positive, motivated by the teacher's early-position association. A high gap in an original model alone does not count.

1. **Public lists.** The 400 single winners are an already-used development panel. Also report the gap in probability mass, released-order accuracy, the average of the two interventions, and the teacher match and passing rates on 200 held-out tied lists. Compare to the six earlier permutation and objective arms separately. Require consistent signs over paired seeds and exclude zero with paired 97.5% intervals over problems and training seed in each family to promote the index result.
2. **Public MATH.** Apply the same readers to the [frozen four-way panel](v4_math_choice.md) without tuning. For each pair of displays retain all other candidate order, moving the designated solver from first to last. Check the first-minus-last return from improving the designated solver over the incumbent with fixed partners. Average both planned replacements with equal weight. Report ordinary accuracy and cost against the best calibrated standalone solver, voting, masked selection where applicable, and earlier controls. The bank contains incorrect solver responses as well. This does not place a known winner in front.
3. **New GenSelect items.** If the [full census](../src/v4/public_census.py) yields enough length-compatible cross-fitted lists, also apply the specified single-position repair to the fresh lists. Compare first with last for this known repair. Keep the first two panels regardless of this outcome.

All paired intervals resample the unit of evaluation (problem or group) and training seed with replacement for 10,000 draws. One-seed intervals describe item variation alone. Replacements, swaps, and derived contrasts share subjects and do not multiply the sample size. Report all four cells and all benchmarks, even where order has no effect. Consider a public-pipeline claim only with robust attribution and transfer. Separately report the existing permutations including the original negative OLMo result.
