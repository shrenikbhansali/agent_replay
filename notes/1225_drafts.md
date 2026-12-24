# Letter proposals across three knowledge benchmarks

24 December 2026 UTC · [Plan](1225_pre.md) · [Fixed bank summary](../results/program/1225/solvers.json) · [Independent verification](../results/program/1225/solvers_checked.json) · [Digit comparison](1224_drafts.md)

For the same 14,425 questions, ask the two unadapted solvers for a letter. Prefill the assistant with `The answer is` and score each legal next token comprising a space and a capital letter. All questions and offered choices fit. No averaging over answer permutations, few-shot demonstrations or reasoning. These are local constrained choices from the full option list.

| Test | OLMo right | Qwen right | Both wrong | Only OLMo | Only Qwen | Conflicts |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 904 (77.13%) | 1,062 (90.61%) | 84 | 26 | 184 | 210 |
| CommonsenseQA | 895 (73.30%) | 973 (79.69%) | 158 | 90 | 168 | 258 |
| MMLU-Pro | 4,024 (33.44%) | 5,432 (45.15%) | 5,393 | 1,207 | 2,615 | 3,822 |

The 4,290 conflicts have exactly one winning proposal. At the top among legal letters, OLMo ties in 1, 8 and 175 cases, Qwen in 1, 9 and 303. The first tied option wins. Ordering the two proposals is a separate manipulation. Options retain their original order.

## Which disagreements persist across the two interfaces?

| Test | OLMo picks the same option | Qwen picks the same option | Conflict in both | Same conflict and proposals |
|---|---:|---:|---:|---:|
| ARC-Challenge | 944 | 1,022 | 128 | 84 |
| CommonsenseQA | 989 | 1,049 | 164 | 128 |
| MMLU-Pro | 5,456 | 5,698 | 1,731 | 879 |

Without restricting the next token, OLMo's most likely token was a legal option on just 76, 121 and 49 questions. Qwen's was never a legal option. In Qwen's first two tests, the most likely token was always a colon or a Markdown opening for boldface. On MMLU-Pro those two options account for 11,995/12,032 predictions. The prefixed choice probe consequently measures ranking among candidate letters. It does not describe which answer free generation would eventually give. This finding motivated [1229](1229_pre.md) using identical proposals and unprefilled, freely generated student answers. No claim of additional independent tasks follows from reusing the examples.

Jobs 7945669 and 7945728 generated the proposals, each with an independent CPU verification. Jobs 7945745 and 7945915 constructed the proposal bank twice. Analysis 7945922 checked the matched masks against the digit experiment. No identifying prompts, raw logits, answers or keys are included in the public files.
