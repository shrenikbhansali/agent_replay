# Human instructions in the original text games

20 December 2026 • [Enrollment](589_pre.md) · [Control](591_pre.md) · [Action decoder](592_pre.md)

## Is the request new?

We recovered 2,537 high-level human descriptions from 816 ALFWorld training games. There are 136 games per family. The underlying data are from [ALFRED](https://arxiv.org/pdf/1912.01734), whose paired instructions have been studied in [ALFWorld](https://arxiv.org/pdf/2010.03768#page=6). See [description extractor](../src/descriptions589.py) and [receipt](../results/program/589/verified.json), CPU job 7848447. We extracted only the high-level description field in the human annotations. There are 775 games with three descriptions, 13 with four, eight with five and 20 with six. We chose one primary description per game by a seeded ordering of annotation indices before any trials.

| Training-source subset | Games | Annotations | Distinct templates | Distinct primary human descriptions | Distinct across all annotations |
|---|---:|---:|---:|---:|---:|
| Warm bank | 120 | 379 | 104 | 120 | 371 |
| Acquisition | 576 | 1,784 | 348 | 566 | 1,680 |
| Probes | 120 | 374 | 103 | 120 | 362 |
| Combined | 816 | 2,537 | 432 | 795 | 2,343 |

The first two sets contain 80 of the 120 probe templates by occurrence. Comparing primary descriptions finds only five repeated probe requests. All earlier annotations together contain 14 of the primary probe requests. For 40 of 120 probes at least one alternate or primary wording also appears among all earlier annotations. Comparison applies Unicode NFKC, lowercasing and whitespace normalization and retains punctuation.

Every probe room occurs earlier, 118 targets occur earlier, 111 target and destination pairs occur earlier and 99 of the 120 intended triples occur earlier. A triple comprises the operation, target object type and destination or lamp type. **This is mostly new wording for familiar operations.** Hold out entire rooms and triples to claim stronger generalization. Exposure here counts all requests even when an agent fails or never uses a record for training. It is not a count of approved demonstrations.

## Are the annotations equivalent?

In the combined collection 71 normalized descriptions are shared between different template strings, covering 176 annotations. Some templates express the same request. Counting distinct triples instead yields 13 such descriptions, covering 33 annotations on 29 games. A short reference to activating a lamp, for example, need not identify the object to hold. These counts only detect observed text collisions. They cannot prove that all other instructions are accurate or fully specified.

In 31 of 120 primary probe instructions, a loose substring screen after stripping non-alphanumerics finds both canonical object names. Requiring contiguous whole tokens, with adjacent words allowed to form a compound up to five tokens, gives 26 of 120. This literal criterion misses plurals, synonyms, and ordinary references that omit a redundant noun. Do not classify the other 94 as impossible. The two secondary choices give 28 and 27 with this stricter screen.

## Simulator check

[Check script](../src/wording590.py) · [Agreement receipt](../results/program/590/verified.json) · CPU job 7848475.

For the primary instruction on 816 games and two additional alternatives on the 120 probes, we paired a modified grammar with a public text substitution. All **1,056 pairs** matched at reset, including the initial observation, sorted legal choices and terminal indicator. All **4,224 pairs of subsequent commands** matched on observations, menus and terminal state. Commands were chosen by hash independently of the requested assignment. This checks the first four transitions of each pair. All human tests use the in-engine change. Each scored action sequence is replayed separately for verification.

## First check with an authored parser

[Hand procedure](../src/procedure519.py) · [Original tasks](../results/program/558/fixed/bank1/I/--T/000/graded.json) · [Changed tasks](../results/program/591/fixed/rule/-T/0/graded.json) · [Paired counts](../results/program/592/verified.json) · Jobs 7848604, 7848608 and 7848666.

| Wording | Triple recovered | Wins | Wins by step 15 | No command issued | Actions | Invalid actions |
|---|---:|---:|---:|---:|---:|---:|
| Original | 120 | 115 | 92 | 0 | 1,468 | 13 |
| Primary human | 6 | 7 | 5 | 28 | 1,313 | 8 |

All seven human wins are also template wins. The other 108 template wins are lost and five tasks fail in both conditions. Among the human descriptions the parser gets the operation correct 55 times, the object 70 times and the destination 31 times. All six fully matched parses succeed. One additional game succeeds despite a differing parse. The shortfall is specific to a brittle rule and motivates the unadapted LLM comparison. Lower command count includes immediate parser failures. The hand rule has a fixed stop condition and no retries. These are training episodes and an experimental language variant.

## A distinct training target

[Action decoder](../src/arguments592.py) · [Training audit](../results/program/592/verified.json) · CPU job 7848666.

Use only the sequence of legal commands in a verified success. The decoder requires evidence for a final interaction, taking account of transformations and the delivery of a second object. We compare the recovered triple to the template only **after** deciding which labels to release. In particular, a task finishing on a transformation may have no command revealing where to deliver the target. Abstentions are kept in the coverage count. All errors are retained as training targets.

| Source | Attempts | Wins | Decoded | Declined among wins | Errors among decoded | Distinct triples decoded |
|---|---:|---:|---:|---:|---:|---:|
| Warm procedure | 120 | 119 | 118 | 1 | 0 | 93 |
| Later procedure | 576 | 572 | 563 | 9 | 0 | 258 |
| 7B U | 576 | 399 | 386 | 13 | 0 | 201 |
| 7B G | 576 | 414 | 403 | 11 | 0 | 200 |
| 1B U | 576 | 267 | 224 | 43 | 1 | 132 |
| 1B G | 576 | 244 | 228 | 16 | 1 | 123 |

The two discrepancies are in the operation. Overlapping games and shared initial blocks make these rows dependent. Each is a separate source choice. The decoder is an authored abstraction for a particular command grammar. These measurements do not establish that a language model can select the right procedure, that the procedure will solve the task, or that self-training will improve the policy. Pairing the recovered label with the human description from a different rendering of the same game is additional supervision.
