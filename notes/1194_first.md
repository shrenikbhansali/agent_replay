# 1194 · Perfect drafts in practice, fallible drafts at deployment

[Design](1193_pre.md) · [Target swap](1194_pre.md) · [Bank](../results/program/1194/checked.json) · [All execution outcomes](../results/program/1194/first.json) · [Textual copying](../results/program/1194/copy.json)

All questions are from Spider's training release. Of the eligible databases, 59 contribute 1,990 fitting questions and 30 different databases contribute 1,063 development questions. There is no train-to-probe overlap of normalized questions. The reference database supplies the comparison rows. The strict metric preserves column order, duplicate rows and ordering of results where the reference requires it. The native development split and test suite are outside this experiment.

Unmodified OLMo 3 7B Instruct and Qwen3-8B produce respectively 1,063 and 1,418 correct proposals on the fit pool. In the probe pool, the counts are **587 and 804** under strict execution or 612 and 830 with column permutations allowed. There are 948 fitting questions where both solvers succeed. In the separate 768-question sample for their comparison, 595 pairs of proposals differ as text. Verification on a single database can admit spurious solutions.

## Holding the draft and the demonstrated task fixed

The primary experiment uses 768 questions solved by OLMo, spread over 59 databases. A student's training target is either the OLMo proposal or the Spider author's reference. Just seven references match the proposal verbatim. There are 19 empty result sets in training and 28 on the probe. Both targets have the correct execution result. Showing the draft in practice supplies only successful suggestions. At deployment, every question receives the frozen OLMo draft, with **no filtering**. The prompt cautions that a draft may be wrong.

| Student | Target | See draft in practice | Correct alone | Correct with draft | Exact copies when shown | Errors copied out of 476 | Fixed / spoiled drafts |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen | OLMo | Yes | 797 | 587 | 1,056 | 470 | 0 / 0 |
| Qwen | OLMo | No | 807 | 705 | 677 | 191 | 124 / 6 |
| Qwen | Reference | Yes | 775 | 740 | 2 | 0 | 206 / 53 |
| Qwen | Reference | No | 809 | 758 | 57 | 7 | 193 / 22 |
| OLMo | OLMo | Yes | 616 | 590 | 1,048 | 463 | 3 / 0 |
| OLMo | OLMo | No | 611 | 632 | 517 | 138 | 78 / 33 |
| OLMo | Reference | Yes | 583 | 606 | 2 | 0 | 115 / 96 |
| OLMo | Reference | No | 608 | 616 | 23 | 5 | 98 / 69 |

Each accuracy count has denominator 1,063. Exact copy requires identical text after the program parser removes surrounding whitespace and an optional outer code fence. A fixed draft was originally wrong and the student is correct. A spoiled draft is the reverse. None of the drafts is missing. When Qwen both saw and imitated drafts during practice, there were 267 questions it could solve unaided for which the proposal was incorrect. It copied the wrong text on **265 of them** and submitted a wrong answer on all 267. Its unaided outputs matched the draft text only 62 times in total. OLMo copied on 135 of 139 such opportunities. The reference-trained students rarely reproduce literal text with drafts visible in practice. They can still produce a wrong answer similar to a draft. A textual mismatch alone is not a correction.

## Interpretation

Here there is **no clear additional loss when help is removed**. For Qwen the extra unaided gain from hiding proposals when learning the draft instead of the reference is −2.26 pp [−5.91, 1.28]. The equivalent OLMo contrast is −2.82 [−6.65, 1.13]. The analogous effects *with* drafts deployed are +9.41 [5.87, 13.22] and +3.01 [−0.41, 6.38]. Their difference, unaided minus assisted, is −11.67 [−16.61, −6.79] and −5.83 [−11.43, 0.00]. Modeling the home and shopping results as a universal loss of ability to perform alone would get the sign wrong on this problem. A whole proposed answer is an unusually easy shortcut, and the draft here is often worse than Qwen's own program.

These are one-seed development results (119301) with 10,000 paired resamples over databases. A student trained to reproduce its input has a strong reason to copy. Changing targets can change style, verbosity and difficulty. A stricter comparison should keep the program distributions balanced and change the fraction of agreements. Comparing unfiltered teaching tasks additionally addresses selection. The observed copying does not establish a general disadvantage of advice for code.

The first attempt at analysis (7930335) stopped when NumPy's advanced indexing exchanged the seed and request dimensions for the sensitivity analysis excluding empty returns. No result file was written. Job 7930372 used the corrected order and asserted the dimensions explicitly. Job 7930562 decoded the saved generations for the string comparison. The unmodified draft-only report (7929826) predates this correction. All counts above use checked generation jobs bx069 and bx082 through bx088.
