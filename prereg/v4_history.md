# Does a small asymmetry matter, and can a common training history undo it?

27 December 2026 · The first [shared SQL and Python](v4_dual.md) histories A and B are known to produce different allocations on development. The magnitudes below and the continuations have not been tried. This is a development extension. Use it to bound the scope of the historical mechanism. It is not a simulation of endogenous self-improvement.

## Weak conventions

Use the exact 112 two-winner and 88 single-winner questions per task with their two presentations. For every paired tie choose a bit. A one means first on SQL and last on Python. A zero reverses that priority. In either case the same candidate identities still receive the same total credit per question and the total digit counts match at every step. Keep the original mixed task and question order. Start with the original random control's 56 ones. By a fixed nested ordering flip exactly 6, 28 or 56 of the zeros (positive arm) or ones (negative arm). The endpoints and balanced midpoint reuse the existing one-block results. Verify the zero-flip control is exactly the original. Estimate the difference between positive and negative schedules at each dose for the same seed and reader.

The earliest-credit proportions on SQL are 0, 25%, 44.64%, 50%, 55.36%, 75%, 100%. Keep intervals for the paired contrasts and old accuracies. Compare the fractional response at 6 or 28 flips to the fraction of the full intervention. A linear scaling of the training objective does not entail a linear scaling of a learned decision. Report both behavioral differences and confidence, since argmax can exaggerate logit differences. Interpret ratios only if both extremes are well separated. A small effect with an interval crossing zero is informative about the sensitivity of this design, not proof of immunity.

## Same joint examples in different orders

Start from a verified 100-update A, B or Equal adapter. Reuse the same prompts and the same unique-winner answers. In each block reset AdamW, keep its schedule and hyperparameters, train for 100 updates, evaluate once and then continue. Evaluate these strings after both the second and third letters.

| History | Second block | Identical final block |
|---|---|---|
| ABE | reverse A | uniform mass over passers |
| BAE | reverse B | uniform mass over passers |
| AAE | repeat A | uniform mass over passers |
| BBE | repeat B | uniform mass over passers |
| EEE | repeat Equal | uniform mass over passers |

AB and BA contain the **same multiset of entire labeled examples** with the same per-example weight, optimization settings and starting point. This is stronger than matching target marginals. They differ in order. ABE and BAE additionally have the same last 100 updates' data and a fresh optimizer. Contrast AB with BA under the sign convention that positive favors A when it is most recent. Estimate what fraction of that difference remains after the common Equal block. AA versus BB gives a continued-exposure comparison and EEE is a reference for solution quality. Verify exact identity of the ordered prompt hashes, label hashes within each letter, initialization and block schedule. Record a state digest before and after each block. There is no new proposal generation or adaptive stopping.

## Decision and limits

Keep both original substitutions and both orders. The primary outcome is the difference in all-traffic accuracy between allocating the upgrade to SQL and allocating it to Python with the designated solver shown first. The opposite slot is a control. Report old per-task and combined reader accuracy and task-conditional tendency to select the first proposal on conflicts. Use the same paired cluster bootstrap by task with a common draw of seeds across studies. Report each of seeds 140401 through 140403 when replicated. Initially use the first seed in both models. Replicate complete schedules together if the pilot is promoted. Label the single-seed outcomes as such. Include weak, reversed or absent responses. Do not equate persistence after 100 steps with irreversibility. This extension does not use any new lockbox.
