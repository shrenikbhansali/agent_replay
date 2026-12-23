# 1181 · The AppWorld one-shot program screen has a low ceiling

[Protocol](1181_pre.md) · [Training programs](1180_results.md) · [Checked scores](../results/program/1181/first.json) · [Static diagnosis](../results/program/1181/format.json)

The model must write its own solution using the published simulated APIs. It can loop inside the program but cannot ask the interpreter for feedback and send a second program. The memory supplies a solved example from a different training scenario. All 57 development requests in 19 scenarios count, including rejected programs. In each cell below, the figures respectively give tasks passed, programs accepted for execution, and programs reporting an execution error. Neither syntactic acceptance nor reaching the completion API guarantees that the native state tests pass.

| Model | Practice | No example | With example |
|---|---|---:|---:|
| OLMo 3 7B | Unmodified | 0 / 16 / 0 | 0 / 26 / 11 |
| OLMo 3 7B | Independent | 0 / 38 / 29 | 0 / 14 / 10 |
| OLMo 3 7B | With example | 0 / 0 / 0 | 3 / 40 / 30 |
| Qwen3-8B | Unmodified | 0 / 0 / 0 | 3 / 38 / 27 |
| Qwen3-8B | Independent | 4 / 38 / 28 | 4 / 23 / 12 |
| Qwen3-8B | With example | 0 / 2 / 2 | 7 / 37 / 24 |

Only a single scenario is fully solved even for the best configuration. The Qwen independent student completes one scenario in each deployment. OLMo and Qwen students trained with an example each complete one scenario with the example. The remaining cases solve no entire scenario. We therefore treat this benchmark as a limitation on the evidence.

A [syntax audit](../src/diagnose1181.py) read the original predictions without executing them. Of the agents trained with an example then deprived of it, both returned 39 programs rejected for an unsupported method. All 39 in each case contained a call using a documented method name under a different access path. No static match to any documented API call occurred in 55 of 57 OLMo outputs and 43 of 57 Qwen outputs from that condition, counting unparsable programs. Qwen hit the token limit on 27 of 57. These counts overlap. There is no evidence the proposed programs would have solved the tasks under a different Python wrapper. The execution errors among accepted programs also put a ceiling on how much a format fix alone could accomplish. A more serious test here would provide an opportunity to inspect the simulated feedback and repair mistakes.

Two Qwen verification jobs (7926764 and 7926788) exhausted 45 minutes. The [replacement verifiers](../src/recheck1181.py) cached the tokenizer vocabulary size after asserting equality, retained per-token validity checks, and graded the original generated files on jobs 7929700 and 7930117. The report binds the original receipts and failure states to these replacement runs. Analysis jobs 7930140 and 7930254. This is the public development partition, with the restricted Python checker and both native safety checks enabled. Only numerical summaries and provenance digests leave the local workspace.
