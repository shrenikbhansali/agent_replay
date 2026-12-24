# Evaluating proposed option text without explicit letters

[Shared plan for 1235 and 1236](1235_pre.md) · [Ranked response](../src/text1235.py) · [Free response](../src/textfree1236.py) · [Frozen solver selections](1225_drafts.md)

Preflight jobs 7949223 (OLMo) and 7949230 (Qwen) completed before student generation. Both tokenizers rendered both orders of every example. Removing the prefill from each ranked input recovered the corresponding free input exactly. The same fields and question appear as in 1225, with each proposed letter replaced by its option text.

| Test | Questions | Sole winner | Conservative subset | Max ranked tokens, OLMo / Qwen |
|---|---:|---:|---:|---:|
| ARC-Challenge | 1,172 | 210 | 190 | 336 / 340 |
| CommonsenseQA | 1,221 | 258 | 252 | 151 / 155 |
| MMLU-Pro | 12,032 | 3,822 | 3,441 | 1,494 / 1,824 |

The conservative subset retains 3,883 of the 4,290 original conflicts (90.5%). All options are unique after normalization. Neither proposed text contains either of the two corresponding letters as a standalone word, irrespective of case. The two preflights obtained matching membership digests. No prompt needed truncation under the 4,096 token limit including a 32-token free answer. This still permits lexical matching from a proposal to the option list.

All 14,425 problems remain in the main test. Use the subset only as a sensitivity analysis. Most conflicts belong to MMLU-Pro. Report each test separately.
