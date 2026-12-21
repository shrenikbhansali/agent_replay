# Should an agent believe the calls that agree with their own rehearsal?

21 December 2026 · [Deployment with remembered order](862_results.md) · [Confidence control](872_results.md) · [Joint exposure experiment](835_results.md)

If the agent issues four different calls on four presentations of one request, voting loses an important piece of information. Each proposed action names a tool. A system that stores *how it trained that tool* can look up whether that exact tool was practiced on that display. This proposal could be a useful signal, but there is a serious risk of looking at the wrong conditional probability. A familiar interface may cause both successful retrieval of the right tool and many unsupported guesses of that tool.

## Prior work

* [Wang et al., Self-Consistency](https://arxiv.org/abs/2203.11171) sample reasoning paths and pool by final answer. Our four calls are greedy outputs from distinct presentations, so the appropriate simple control is a vote on complete canonical calls.
* [Arora et al., Ask Me Anything](https://arxiv.org/pdf/2210.02441) obtain multiple votes from prompt chains and combine them with weak supervision, including correlations. They study 20 benchmarks. The [released implementation](https://github.com/HazyResearch/ama_prompting/blob/460843d93a9e4bf2115eb35e4a02e82b6b67feac/boosting/run_ws.py#L208-L240) joins vote matrices, supplies development labels from the training data and estimates dependencies. The [pinned code](../external/cl-code/HazyResearch--ama_prompting/boosting/) was read without running their task readers. Learned aggregation of differently prompted answers has substantial prior art.
* [Jiang et al., Representation Consistency](https://arxiv.org/pdf/2506.21590) group answers and use hidden-state consistency. Their studies use multiple-choice tasks including CommonsenseQA, MMLU, MedMCQA and HellaSwag. Tool calls include open argument payloads. Scoring the function name alone would sidestep part of the task.
* [Balasubramanian et al.](https://arxiv.org/pdf/2601.22336) analyze label aggregation for correlated binary judgments with matched individual marginals. The system predicting an action here does not receive an independent panel of judges. Every candidate is produced by the same model, and the error correlation is a consequence of training as well as the inputs.

## Decision

Treat a four-call policy as a mechanistic check. Count the full cost and compare with all the simple choices, including the balanced learner. Keep a one-call result separate. A weighted vote is insufficient novelty. The important question is whether a causal match effect based on the **correct** API extends to the precision of a suggestion when the API is the agent's own choice. The answer can have the opposite sign. Use both directions and prioritize correct *whole calls*. The no-vote case and a wrong sign are real failures of the method.
