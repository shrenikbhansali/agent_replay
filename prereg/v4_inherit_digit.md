# How much can a single earlier number transmit between generations?

**29 December 2026, 02:32 UTC.** A follow-up to [inheritance](v4_inheritance.md). Both pairs of first-seed teachers have produced their 973 × 4 teaching replies. The actual filters kept 832 and 824 sets. We saw the teachers' grades, including an 18.9 and 19.7 percentage point contrast within the two retained populations. A preflight count at the character level found 364–421 pairs per teacher where the first differing character is a digit strictly before either calculation's last line. We have not evaluated the students. One ordinary student is in training. This is a new test of the transmission channel on the same benchmarks, conditional on a successful inheritance screen.

## Question

The predecessor’s training data deliberately varied credit at one intermediate position. Its new replies need not resemble that intervention. They change in length, reasoning, intermediate and final calculation values, and wording. A student can be taught using both natural replies to a problem, with both final boxes verified correct. How much of the pattern of later mistakes can we change by reassigning credit for **one digit token inside the initial calculation**, without changing any training text or any credit in the final calculation line, explanation or box?

## Intervention

Use the same kept problems, teacher replies and training schedules as F and L in the original study. Test both families. For each teacher separately compare the two accepted responses to different displays of each problem. Require two parseable calculation blocks, each with at least two numerical lines. Let $j$ be the first differing response token, including any headings in the count. Only if both tokens decode entirely to ASCII digits and each lies entirely before the newline introducing the last numerical result, interchange which display gets credit for those two tokens at $j$. Verify identical preceding response tokens and exact text prefix boundaries. Eligibility uses no test grade and no computation of which draft is better. Leave every other label and every teacher-forced input unchanged. A pair of repeated replies is unchanged.

Call these two students JF and JL. As a mathematical check, the change in the summed loss at a row is the original-token logit minus the alternative-token logit. The labels are swapped back-to-back within the same question and optimizer update. Count actual positions, eligible questions, total response labels and targeted fraction per fit. Compare every run with its own unaltered history and check equality of initialization digests, question order, input tokens, response prefixes and all denominators. Use the same AdamW, LoRA, rank, learning rate schedule, clipping, two epochs, batch size, microbatching, decoding, prompts, parser and benchmark masks. No edits to explanation wording, grade labels or model inputs.

## Analysis

Use GSM8K, SVAMP and TabMWP. For two students $a,b$ write $C(a,b)$ for one half of the first-minus-second accuracy gap of $a$ minus that of $b$, on the same 924 conflicts as the original study. Reverse the sign for the specified wrong result. Measure these on both the free draft and the final box. Report ordinary and edited $C$ as well as
$$
H = C(F,L)-C(JF,JL) = C(F,JF)+C(JL,L).
$$
The two summands compare training on **identical teacher replies from the same predecessor**, with only the conditional labels changed. This identity is exact before any sampling and can be verified per question. $H$ is in points and need not fall inside ±100. Positive $H$ need not mean that the phenomenon reverses. Compare $H$ with the corresponding difference using whole-reply reversal. Give absolute scores for all students on the unfiltered workloads and report the rate of producing a parseable calculation and final box.

Pair all conditions, displays and fits. Use the same crossed 10,000-draw question and fit resampling, with 95% and 99.167% intervals for each endpoint across six panels. Keep all signs, all paired seeds and both models. Require lower adjusted endpoints above zero for $H$ on draft accuracy and on the specified draft error, positive accuracy $H$ on every fit, and both within-teacher accuracy contrast means positive. For attenuation by at least half require the adjusted lower endpoints of $H-C(F,L)/2$ also positive for both endpoints. Require upper endpoints of both edited $C$ below zero for a reversal. For a claim of a small equivalent effect on the boxes, require the full adjusted intervals inside ±5 points. As before, broad claims require two of three benchmarks for each family.

## Continuation

Enroll both first-seed teacher pairs now. Fit JF and JL in both families if the original first-seed study advances to the whole-reply reversal. Run the remaining seeds if in either family both draft $H$ measures are positive and at least one exceeds three points on at least two tests. Keep the first trial in the aggregate. Otherwise report the screen. These results would isolate the effect of modified labels inside verified replies. They cannot by themselves identify a neural circuit, exclude selection followed by execution, or measure how often this happens outside the experiment.
