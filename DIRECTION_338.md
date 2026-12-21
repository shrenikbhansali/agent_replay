# Can an agent teach its successor with successes alone?

*Working direction, December 17, 07:26 UTC. [Scope](SEPARATION.md) · [Experimental record](QUEUE.md) · [Earlier directions within agent learning](DIRECTION_324.md)*

An agent attempts each task once. It submits a workflow and gets back a single yes or no. On a failure it cannot retry, ask for a correction or inspect the missed steps. That failure can still matter twice. It changes the next version of the agent and it changes which useful successes that version discovers.

**Can we use the agent's failures while it learns, and pass on their value in the form of verified, reusable experience?** A good answer could let us train a smaller model for deployment, improve an agent over time without keeping every failed trace in its prompt, or train a successor with a different architecture. It also gives us an experimental handle on which parts of the agent are doing the learning.

### How the pieces fit

- **Weights** score possible actions. We currently have a fast learner that updates two output rows of OLMo and a separate learner that trains attention and MLP adapters.
- **Harness** is an executable decision procedure. It learns priorities for tools and their connections, edits weights on a fixed language of rules and changes how often it favors chains over other legal plans.
- **Memory** holds the outcome history and the verified examples it yielded. It can also store signed, request-specific corrections that the program retrieves. An archive used to teach a new learner and a memory read on the current task have different roles.

The first learner fits the likelihood of the observed answer to the **whole** plan. A rejection can lower the probability of that particular combination without treating every step as wrong. After each of four blocks, all three parts change what is attempted next. A new learner can start over from the verified archive. The [graph model](notes/335_structured_pre.md) is a constrained test of this idea. The [literature audit](notes/340_literature.md) identifies several precedents for the loss, the architecture and learning from successful corrections.

### What the strongest result shows

On 711 new TaskBench Hugging Face requests, a 7B collector using failures found **667** successful workflows during training. An otherwise identical collector fitting only successes found **601** with the same 1,970 opportunities. They shared 516. Each number in the table below is the performance of a fresh recipient on new tool combinations.

| Training data for a fresh 7B learner | Number of verified workflows | Exact success |
|---|---:|---:|
| Shared | 516 | 38.12% |
| Shared plus the 85 unique to the success-only collector | 601 | 38.40% |
| Shared plus 85 unique to the collector that used failures | 601 | **42.80%** |
| All successes from the collector that used failures | 667 | 44.30% |
| All outcomes including failures from that collector | 667 successes and 1,303 misses | 45.57% |

When the volume is fixed, the paired 7B difference is 4.40 points [2.51, 6.44]. The corresponding 1B difference is 5.10 [3.07, 7.21]. At matched volume, a 1B collector also improves the 7B recipient by 3.74 points, and a 7B collector improves the 1B recipient by 2.65 points. All use the same planner architecture. Cross-size transfer on multimedia is weak. These intervals bootstrap held-out tool sets conditional on these training histories and averaging 24 matched draws. The two domains have been used repeatedly for development.

[Learning](notes/336_results.md) · [Crossed collection and final fitting](notes/337_results.md) · [Replacing demonstrations at fixed volume](notes/338_results.md) · [Deep baseline](notes/334_results.md)

### What could change the paper

1. **What is doing the teaching?** Separate which part learns from failure from which part carries the final gain. Completed program changes explain much of the immediate effect. Directly reading keyed memory shows weak gains. A three-way synergy claim would be premature.
2. **How far does it travel?** [Transfer to deep weights](notes/339_deep_pre.md), independent stream orders and executed actions are more demanding than replacing the model inside the same planner. Prior [eight-attempt experiments](notes/317_results.md) found little benefit for deep recipients.
3. **Can we improve what gets discovered?** A collector can prefer an informative, plausible workflow when making its only commitment. The target is the next agent's success under a matched budget. Require gains over greedy proposal, ordinary positive practice, learning from both outcomes, and simple coverage rules. A useful method must do more than reproduce the effect above.
4. **Can the complete agent benefit from a stronger model?** In [WebShop](notes/322_results.md), added practice raised standalone reader success at both sizes. Combined success changed little. The reader, memory and program must be evaluated together.

### Limits

TaskBench here supplies a menu containing the correct tools, four distractors and the required number. We score exact chosen nodes and directed links. There is no API execution, argument synthesis or open-ended tool search in this task. WebShop is an offline simulator with constrained searches, placements and inspected options. The 415 multimedia, 705 Hugging Face and 369 WebShop reserve cases are still sealed. [Prior agent manuscript](paper/agents.pdf) and [earlier evidence](RESEARCH.md) record the investigations that led here.
