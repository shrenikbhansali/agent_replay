# What can a cheap selector do with exactly these lists?

31 December 2026 UTC · Development diagnostic added after inspecting Mistral MATH aggregates and both proposal panels. The student transfer comparison and its release criteria stay fixed. These measurements use existing outputs. They cannot establish that any of these alternatives improves training.

## Freeze the comparisons

Use all incoming lists from [the teacher experiment](v4_teacher_replay.md) and all three displays from [the replacement comparison](v4_teacher_student.md). Use four deterministic rules without references or verifier calls. A complete answer requires a terminal token. In MATH also require a parseable boxed number under the existing parser. In TACO require nonempty code after stripping one outer fence. The selector sees termination metadata, which is an advantage over the reader. Report the first-entry rule separately.

1. Take the first proposal, including incomplete replies.
2. Take the first complete answer.
3. Among complete answers, pick the most frequent normalized number in MATH or exact stripped program in TACO. Resolve tied answer classes by a fixed hash of the question identifier and normalized answer. Return the earliest occurrence of that class.
4. Use exactly the same winning class as rule 3. Choose its shortest text with a stable content hash to settle equal lengths.

For rules 2–4 where no candidate qualifies, return the first entry for the two order-dependent rules and the shortest text for the symmetric rule. No grade information may inform selection. On programs, exact string matches offer a weak baseline. They supply no evidence of behavioral equivalence across different programs. Keep all execution grades including any discrepancies between duplicates.

## What to report

On training lists compare each rule to the teacher across both orders. Measure forward and reverse accuracy, the paired change, distinct passing exchanges, and agreement with the chosen text. Include the paired difference in accuracy relative to Mistral. Report the subset on which all four proposals pass. Bootstrap whole questions with all their draws 10,000 times. Report descriptive intervals. Near-zero accuracy change does not prove equivalence.

On both development workloads show accuracy on original, front and back, mean upgraded accuracy, its gain over the original and the gap between upgraded orders. Compare these values to candidate coverage and report the gap between the best fixed rule by observed mean and the selection ceiling, clearly labeled as a retrospective comparison. This ceiling applies only to selecting an existing answer. It cannot bound a generative reader. The comparison of rules 3 and 4 isolates a choice of text within an answer class when correctness is identical. Check this directly. No new fit, protected test access or score-based release.
