# What happens when the proposals disappear?

31 December 2026 UTC · Paper 1 development experiment · [Original transfer plan](v4_teacher_student.md)

## Why this test

After the teacher replacement study missed its criteria on both domains, we noticed that a student often returned its own question verbatim when asked to solve alone. On 384 prior MATH development problems across three seeds, Qwen3-8B returned just the question or original user message 325 times aligned and 617 times crossed, compared with zero for the base. OLMo 3 7B did neither. These are post hoc counts. The MATH training targets occasionally contain the original instruction. Alignment changes the assignment of prompts to accepted targets, keeping those targets and the multiset of prompts fixed in each update. Both histories teach copying. This study cannot distinguish effects of imitation in general from training on tie decisions.

## Design before new generations

Use the frozen MATH readers from all six aligned and crossed fits per family and both base readers. Record adapter and prompt hashes. Check that the two arms use identical prompt and target multisets by step. No updates. Greedy decoding without thinking and the same 512 new token maximum. Use entire-question grouping. All reference material remains out of model prompts.

Take the first 128 of the remaining 418 numeric MATH development groups in the earlier hash order, disjoint from the 650 MATH training and 384 student evaluation problems. Earlier acquisition saw them for proposal collection. For a distinct benchmark take 128 GSM8K train questions in ascending hash order of ["absence-v1", question ID], removing normalized exact duplicates of the MATH pool and of each other. This split has been used in unrelated studies. This is new evaluation for these adapters, not independent confirmation. Use no protected training groups or official tests.

For the same questions and weights, compare four conditions with no proposal.

1. Original solo. The generator instruction requesting a concise answer followed by a blank line and the question, exactly as before.
2. Boundary. Add only the word Problem and a newline immediately before the question. This label occurs during training.
3. Empty list. Use the exact assisted-task instruction and problem header from training with the question but zero solution entries.
4. Starter. Keep the original solo user message unchanged. Supply the fixed answer-neutral prefix “To solve this problem,” on the assistant side, then decode a continuation. Report the extra prefix tokens. Never insert a solution, number or grade. Measure copying in the freely generated continuation too.

Each item is a short derivation task with an exact numeric final box. Count nontermination, missing numeric answer, and wrong answers as failures. Do not fix outputs or drop failures. Record exact question and exact user-message copies after whitespace trimming at the two ends. Report stem inclusion separately because restatement can be useful. Include the rate of answers with any well-formed numeric box at the end of generation using the existing last-box parser. Include caps separately even if a box is present.

## Primary question and interpretation

Predict a positive aligned minus crossed success difference under original solo in Qwen, accompanied by more exact copies in crossed. Treat GSM8K as a transfer test and OLMo as a boundary test. Primary diagnostic is whether the same fixed starter reduces the accuracy gap. For every model and panel report the absolute gains per history, the difference of the aligned-minus-crossed gaps before and after each change, the same contrasts for echoing and numeric answer availability, and the share of all questions where an original exact copy became correct. Compare starter gains to the base. Include the two user-only edits regardless of the starter result. Report every seed and 95% descriptive intervals via 10,000 joint bootstrap resamples of questions and paired seeds. Do not count prompts as new observations.

For a Qwen replication on a benchmark require the original accuracy difference ≥10 points with positive paired lower bound and more copies in crossed. To call it substantially reversible there, additionally require a crossed accuracy improvement ≥10 points exceeding the base gain by ≥5 points, a reduction in the original gap by at least half with a positive lower bound on reduction, and no more than a two-point loss in aligned. Evaluate that rule on the starter only. Claim cross-benchmark replication only on both. These decisions are development criteria for large effects. With 128 paired problems a difference with 25% discordance has roughly a ±9 point 95% sampling margin even before seed variation. Smaller findings remain uncertain.

A correction is evidence of elicitation sensitivity. Failure to recover under one starter cannot establish lost knowledge. If the problem is confined to one model or phrasing, keep it as a limitation. Do not use this as a substitute for the original full-traffic test, evidence of reasoning beyond copying, or a generally better training method.
