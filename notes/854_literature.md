# How close is existing work on hint removal and context interference?

21 December 2026, 03:04 UTC · [Earlier literature](844_literature.md) · [Main comparison](835_results.md) · [Order-only comparison](843_results.md) · [Interactive test](855_pre.md)

## What a retrieval teacher can already do

[Ibrahim, Rozanov and Rei, ICLR 2026](https://arxiv.org/pdf/2510.01375), Sections 3–4, report a direct precedent for using memory to train actions that work without memory. They induce hints from failures, retrieve three at the start of a teacher episode, keep successful trajectories and strip the hint text before fine-tuning. Baselines include prompt-only, serving with retrieval and fitting successful unguided demonstrations. They run ReAct and StateAct. See our [local paper](../external/cl-papers/2510.01375.pdf).

They use the first 1,200 training episodes in each of ALFWorld and WebShop. Their evaluations use 134 unseen household games and the first 100 test requests for shopping. WebShop training retains scores of at least 67 on their 0–100 scale. These choices reinforce two earlier conclusions. A household split with familiar rooms answers a different question than generalization to unseen rooms. WebShop papers can report real simulator scores and success using different subsets of the same source. We must distinguish subsets, game caps, performance units and whether the agent or the controller issues intermediate actions. We have neither opened these test sets nor used their reported rates as baselines on our development panels.

The distinction for us is what happens to the **same** success when replayed alongside different combinations of help, including the case when each request's exposure to each aid is identical. In their data-generating process the hints can change which trajectories are collected. Claiming to be the first to turn memory into unaided skill or demonstrate the effect of removing guidance on ALFWorld would be untenable. A hint-stripped direct learner is a strong control for any method that changes the demonstrations it collects. Current trials with fixed targets answer a different question.

## Other near precedents

* [Lin et al., ICLR 2026](https://arxiv.org/pdf/2506.05154) train for robustness to incorrect, conflicting and partially irrelevant context. The [paper](../external/cl-papers/2506.05154.pdf) compares different evidence types with conditions that include HotpotQA, 2WikiMultiHopQA and MuSiQue. Our list order comparison keeps the correct names and examples and changes their pairing. It does not require misinformation.
* [LaBonte and Muthukumar](https://arxiv.org/pdf/2606.30444) analyze a two-layer classifier trained by minibatch SGD when the intended classification rule is a product of two features and the shortcut is linear. Here a product of two exposure indicators is itself a potential shortcut for the **training assignment**. Neither the statistical model nor their guarantee of prioritizing a linear cue carries over to the decoder. See the [theoretical paper](../external/cl-papers/2606.30444.pdf). Our exact decomposition of a two-by-two objective says what signal is left. By itself it establishes neither that the model computes a product nor which skill benefits.

## Implication for interpretation

In the matched-order experiment almost the entire difference comes from the two prompts **without** examples. The weaker explanation that the model simply learns a preference for one order on unsupported prompts is consistent with the evidence. The data show an effect of pairing on behavior. They cannot establish a neural implementation of an exclusive-or operation. A stronger test changes the answer at one particular skill while retaining common earlier states, then measures how much spreads to other skills (845). In interactive games we can separately ask whether the same rule follows a cohort across updates, with each skill changing from incoming to old just once (855).
