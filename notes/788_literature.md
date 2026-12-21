# Is late use of demonstrations itself a substantial contribution?

20 December 2026 · [Action-specific supervision](782_literature.md) · [Observed allocation effects](775_results.md) · [Earlier and incoming skill copies](761_complete.md)

An obvious alternative after the token-credit result is to make model weights choose the tool and have the harness retrieve the right demonstrations only afterward. Several papers already use this order.

* [ToolkenGPT](https://arxiv.org/abs/2305.11554), §3, learns embeddings for tools. After selecting a tool, it can use demonstrations in another prompt to supply arguments. The [inference code](https://github.com/Ber666/ToolkenGPT/blob/5a5d4121bad0fd198f43d76320ddead091edf350/inference_modes.py#L25-L41) switches the generation mode and builds a prompt for the selected function. It includes numerical reasoning, knowledge and VirtualHome experiments.
* [ToolGen](https://arxiv.org/abs/2410.03439), ICLR 2025, uses generative retrieval on ToolBench. The [agent](https://github.com/Reason-Wang/ToolGen/blob/6839374a255810efe69deea4056eec5c55e25802/OpenAgent/agents/toolgen/toolgen.py#L489-L507) selects an action first, then its [call handler](https://github.com/Reason-Wang/ToolGen/blob/6839374a255810efe69deea4056eec5c55e25802/OpenAgent/agents/toolgen/toolgen.py#L427-L437) inserts the corresponding documentation to generate inputs. A two-stage interface remains useful as a baseline.
* [Toolken+](https://arxiv.org/abs/2410.12004) adds reranking and rejection on task families including MetaTool and VirtualHome. [ToolVerifier](https://arxiv.org/abs/2402.14158) studies generalization to new tools and verification of choices and arguments, including ToolBench. Comparing multiple candidates or attempting a correction requires reporting all additional model calls.
* [Towards Practical Tool Usage for Continually Learning LLMs](https://arxiv.org/abs/2404.09339) uses arithmetic tasks with a controlled environment where facts change. It provides a clean reason to separate fresh information from the capability to invoke a tool. Our problem concerns acquiring and practicing agent procedures under an evolving interface.
* [MetaAgent](https://arxiv.org/abs/2508.00271) studies self-evolving agents using tool meta-learning on GAIA, WebWalkerQA and BrowseComp. These tasks have real search and discovery challenges. Comparing aggregate agent scores alone does little to isolate which action dependencies were induced during learning.

All six PDFs were inspected. We retrieved the pinned ToolGen and ToolkenGPT sources for static review. No external model service, evaluation set or unaudited tool runtime is needed here.

## Decision

A stronger intervention should ask whether the *future role of the memory* can be chosen during rehearsal. A stage-wise prompt or a new name for a router does not answer that question. To justify any method all of the information at prediction time must be available without knowing the correct tool. If a new algorithm retrieves a skill and re-queries the model during argument generation, include the two-stage baseline and its cost. If it cannot beat ordinary mixed practice or the strongest specialist on new requests, present any effect as evidence about learning.
