# From suggestions to one-digit decisions

24 December 2026 UTC. [Protocol](1224_pre.md) · [Data preparation](../src/choices1224.py) · [Scoring](../src/decide1224.py) · [Paired estimates](../src/report1224.py) · [Enrollment](../results/program/1224/inventory.json) · [Recheck](../results/program/1224/verified.json)

The [protocol commit](https://github.com/shrenikbhansali/agent_replay/commit/abf3c68) preceded our download. We took all three labeled files at their pinned revisions. No answer or subject identifier enters a message. Checks 7944068 and 7944146 independently rebuilt the prompt fields and the separate answer keys. Every choice index maps back to the supplied answer. No option was dropped or shifted. There are no empty options.

| Public population | Questions | Unique IDs | Different normalized question texts | Number of options | Repeated option text within a question | Possible references to lettered options |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge test | 1,172 | 1,172 | 1,170 | 3–5 | 0 | 1 |
| CommonsenseQA validation | 1,221 | 1,221 | 1,221 | 5 | 24 | 0 |
| MMLU-Pro test, all 14 subjects | 12,032 | 12,032 | 11,630 | 3–10 | 1 | 147 |

Normalization retains word characters, folds case and joins words with one space, without including choices. There are zero matches across these three benchmark files. Repeated stems can have different choices. They remain distinct problems. Neither this test nor using new source files establishes independence from pretraining.

Following enrollment and before reading either solver's results, we added two sensitivity checks. One resamples whole groups with the same normalized question text. The other omits questions where at least two option texts are exactly the same. The primary unit remains the original question ID and the target is still the keyed index. The check for apparent references to lettered options uses a fixed expression and can miss references or flag ordinary prose.

The OLMo and Qwen preflights (7944233 and 7944229) checked all seven presentations using placeholder proposals at opposite ends of the legal range. All ten digits encode as distinct single tokens. Both models fit every question within the 4,096-token limit even in the longest presentation. Maximum lengths are 1,281 and 1,719, respectively. Each worker repeats the checks with the actual solvers. The reader's decision compares next-token logits on the option digits. The independent verifier checks the response against the legal choices, the prompt, the captured logits and reference outside generation.

The public cards omit the questions, option strings, keys, raw responses and logits. For compact storage of paired outcomes use the decoder in the analysis program. A normalized probability of the correct option is rounded to seven decimal places. Record whether the model's best unrestricted first token was a valid option, the frequency of tied maxima and whether a small fixed sample changes when scored one at a time. This is a local constrained choice experiment.
