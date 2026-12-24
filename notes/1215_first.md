# Editing solution form can increase compliance with erroneous numbers

24 December 2026 UTC · [Plan](1215_pre.md) · [Original solvers](1215_drafts.md) · [Checked data](../results/program/1215/first.json)

This single-draft experiment makes a negative contribution to the broader story. We changed the pairing between the original and Socratic versions of the **same** correct GSM8K solutions on half the training problems. The same statements, steps and final values are available in both. Generated questions sometimes introduce new text or hints. The predicted reduction in returning whatever answer is offered **fails** on the first seed. On an artificial error OLMo moves strongly in the other direction. Qwen starts near the ceiling. Neither model shows a comparable shift when tested on real solver mistakes.

## Fixed intervention, 768 GSM8K training questions

For each evaluation question we first offered a correct worked solution and then the same text with its final integer shifted by one. Following both means returning the corresponding number both times, in separate prompts, correct then wrong. All changes are half exchange minus original, in points with paired 95% intervals. One seed gives uncertainty over problems only.

| Test | Reader | Follow both before → after | Change [95%] | Change in accuracy on the altered draft | Change on the correct draft |
|---|---|---:|---:|---:|---:|
| GSM8K 1,319 | OLMo | 66.57 → 95.83 | +29.26 [26.76, 31.77] | −29.11 | 0.00 |
| GSM8K 1,319 | Qwen | 99.77 → 99.62 | −0.15 [−0.45, 0.15] | 0.00 | −0.08 |
| SVAMP 1,000 | OLMo | 75.80 → 99.50 | +23.70 [21.10, 26.40] | −23.50 | 0.00 |
| SVAMP 1,000 | Qwen | 100.00 → 100.00 | 0.00 [0.00, 0.00] | 0.00 | 0.00 |

Literal text and numeric outcomes diverge. On altered GSM8K proposals Qwen's verbatim copying falls from 99.55% to 88.40%, yet its success stays at zero. Its lower textual copying gives no evidence of better checking. Number-masked problem groups are unique in both evaluation splits.

## Separate real solver prompts

On 87 GSM8K and 42 SVAMP problems the two solvers offered readable, mutually inconsistent numbers and exactly one was correct. The change in following both numbers was 0.00 [0.00, 0.00] for OLMo and 0.00 [−3.45, 3.45] for Qwen on GSM8K. On SVAMP it was −2.38 [−7.14, 0.00] for each. Neither model solves both presentations on any of these questions under either fit. On the entire evaluation sets, the change in accuracy with one actual OLMo or Qwen draft ranges from −0.91 to +0.30 points. The one-number perturbation is a poor proxy for this behavior.

Removing advice altogether produces large differences in response length. After exchanging half of the solutions, 35.25% of OLMo and 62.77% of Qwen unaided generations hit the 384-token cap on GSM8K, up from 2.05% and 0.68%. SVAMP rises from 0.90% to 32.40% and from 0.10% to 70.30%. These failures remain in the score. The changes in unaided accuracy (+3.56, +8.26, −16.80, +15.00 respectively) cannot be attributed to improved or impaired arithmetic alone.

The planned three-seed tests remain separate. Do not merge this test of a single proposed solution with [1219](1219_pair.md) or [1220](1220_pre.md), where the reader sees two competing solutions together. The CPU analysis 7945447 combined separately verified runs from bx271, bx272, bx282, bx285, bx293, bx294, bx299 and bx300.
