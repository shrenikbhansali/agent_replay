# When a memory query includes future user turns

20 December 2026 • [Study plan](691_pre.md) · [Independent implementation](../src/visible691.py) · [Single-record reconstruction](../results/program/691/one.json) · [Batched check](../results/program/691/pack.json)

## Paper and protocol

[How Much Can Small Language Models Learn on the Job?](https://arxiv.org/pdf/2612.28037), a December 2026 preprint, compares three forms of learning on multi-turn tool use. This is close enough that a comparison of notes, retrieval and continual LoRA by itself would be a weak novelty claim. The authors generate 2,400 tasks against the BFCL v4 simulators. They use 1,200 as practice, 200 others as a recurring probe with learning disabled and the official benchmark as a separate transfer measure. They distinguish expected calls from success feedback on the model's own attempts. This distinction belongs in our main table too.

* **Rehearsal.** The [LoRA implementation](https://github.com/kratai-desci/research/blob/fd320fc459bd699fe41f8a2a7af8dbd0fa3bab9f/learning-potential/src/lab/e16/lora.py#L381-L411) accumulates prompt–answer pairs over ten tasks. It samples at most twice the new pair count uniformly without replacement from the full archive, shuffles old and new together, then appends new pairs to memory. The unit drawn is a pair. Multi-step tasks can contribute several. The archive grows and one optimizer update period can contain an uneven task mixture.
* **Retrieval.** The [query builder](https://github.com/kratai-desci/research/blob/fd320fc459bd699fe41f8a2a7af8dbd0fa3bab9f/learning-potential/src/lab/e17/rag.py#L53-L59) collects the user messages across all turns in a task file. The [selector](https://github.com/kratai-desci/research/blob/fd320fc459bd699fe41f8a2a7af8dbd0fa3bab9f/learning-potential/src/lab/e17/rag.py#L89-L119) requires identical tool classes, embeds those messages together and packs up to three older examples within a model-specific token limit. The [runner](https://github.com/kratai-desci/research/blob/fd320fc459bd699fe41f8a2a7af8dbd0fa3bab9f/learning-potential/src/lab/e17/rag.py#L173-L183) chooses the system message before solving the first turn. Demonstrations therefore depend on later user turns even though those turns are never copied directly into the system prompt. Complete-plan and turn-by-turn agents have different information.

## Is this distinction observable in the ranked examples?

We independently implemented the published ranker on [the generated practice data](https://github.com/kratai-desci/research/tree/fd320fc459bd699fe41f8a2a7af8dbd0fa3bab9f/learning-potential/data/pool), selecting the 1,200 practice keys from the fixed seed-15 split. We used the same [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) encoder family, mean pooling over valid tokens, L2 normalization, a 256-token limit and exact matching on sorted tool classes. The paper does not specify a model file revision. The independent implementation agrees on every top-three ranking when the encoder batch size changes from one to 32.

The first comparison uses the complete older demonstrations in both conditions, as they really are available in the teaching setting. Only the **current** request changes. We replaced its full sequence of user turns with just the first turn. Both views admit identical candidate IDs. This leaves the query tokens different on all 1,200 tasks, even under the embedding cap. There are 36 distinct tool class combinations. Earlier examples exist in 1,164 cases.

| Source generation in the interleaved stream | Practice tasks | Top choice changed / eligible | Top-three set changed / eligible | No common top-three example |
|---|---:|---:|---:|---:|
| v3 | 393 | 211 / 378 | 275 / 336 | 43 |
| v4 | 414 | 219 / 401 | 272 / 363 | 53 |
| v5 | 393 | 246 / 385 | 301 / 357 | 67 |
| **Total** | **1,200** | **676 / 1,164 (58.1%)** | **848 / 1,056 (80.3%)** | **163 / 1,056 (15.4%)** |

The top-three comparison requires at least four older candidates. Exactly 163, 283, 402 and 208 requests share zero, one, two and three members respectively under the two views. Restricting both the old and new embedding to first turns changes the first choice in 781 cases and the three-element set in 973, compared with full text on both sides. Earlier task requests depend on the practice order. These are exact counts on that fixed stream and do not describe sampling uncertainty for future agents.

**Scope.** This is a ranking audit before token-budget packing. It does not score answers, net benefit, or the official BFCL benchmark. We never ran the third-party code, used reference calls, executed a tool or evaluated a model on the authors' probes. Cases can change without increasing performance. The lesson for our agent is to enforce time-of-decision visibility for every dependency of the policy, including retrieved example selection. If an assistant knows a complete workflow in advance, report that as a different resource. For online replay use all earlier observed feedback while hiding later turns of the active request.

Source data by Sirisilp Kongsilp, released under [CC BY 4.0](https://github.com/kratai-desci/research/blob/fd320fc459bd699fe41f8a2a7af8dbd0fa3bab9f/learning-potential/LICENSE-DATA). The audit reduces requests to ordinal ranks and aggregate counts. Code and data are private local copies for research.
