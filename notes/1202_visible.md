# 1202 · Visible replay on two published splits, first seed

24 December 2026 UTC. **Partial analysis** under the [fixed protocol](1202_design.md). [Outcome arrays](../results/program/1202/visible.json). These eight arms are a subset of the 144 in the protocol and must enter the final analysis unchanged. This interim look provides no decision on the two joint predictions.

Train a fresh student to imitate the assisted or solo successes of the *same* OLMo 3 7B collector. Match the training tasks and exposure count. Show advice in both fits, reconstructing what the collector would have seen on solo histories. Evaluate each fitted policy without and with the helper on the entire published task set. An arrow goes from solo to assisted **collection**. Differences are assisted minus solo collection in points.

| Population | Learner | Alone, wins | Change [95% interval] | With help, wins | Change [95% interval] |
|---|---|---:|---:|---:|---:|
| ALFWorld valid_unseen, 134 | OLMo 3 7B | 35 → 13 | −16.42 [−34.78, −6.82] | 35 → 70 | +26.12 [3.26, 36.36] |
| ALFWorld valid_unseen, 134 | Qwen3-8B | 46 → 11 | −26.12 [−67.39, −7.95] | 61 → 121 | +44.78 [7.89, 64.40] |
| WebShop test, 500 | OLMo 3 7B | 52 → 28 | −4.80 [−7.90, −1.83] | 57 → 57 | 0.00 [−3.54, 3.42] |
| WebShop test, 500 | Qwen3-8B | 168 → 76 | −18.40 [−22.89, −13.85] | 169 → 117 | −10.40 [−15.02, −5.89] |

At this seed both learners lose independent success after assisted collection, on both benchmarks. Assistance at deployment more than reverses this ordering in ALFWorld, while in WebShop one tie and one loss remain. This rules out a simple interpretation that a student trained on the assisted record always performs better when paired with the original helper.

The 10,000 paired bootstrap draws here resample just four unseen rooms in ALFWorld or 201 normalized queries in WebShop. In particular the room intervals are fragile. The third arm of a comparison, performance with no update, is outside this interim subset. No conclusion here about the benefit of hiding assistance at replay or updating rather than retaining the original policy. The collection comparison also varies aspects of the histories. See [Study 1207](1207_two.md) for a different intervention preserving inputs and actions within updates.

Analysis 7937506 used all checked jobs in bx193, bx194, bx198, bx203, bx204 and bx205. The remaining fits, scoring and decision rules are fixed.
