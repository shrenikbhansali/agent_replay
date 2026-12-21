# What would distinguish the next experiment?

20 December 2026 at 05:38 UTC. Addendum to [the earlier review](476_literature.md) and [schema work](484_literature.md). Screening of primary abstracts and venue records. This is a design guide, not an exhaustive priority claim.

### Learning with relevant records is established

[MetaICL](https://arxiv.org/abs/2110.15943) trains models to learn tasks from in-context examples. [Meta-training with Demonstration Retrieval](https://arxiv.org/abs/2307.00119) uses dense retrieval to supply labeled examples during training. [Dr.ICL](https://arxiv.org/abs/2305.14128) studies the benefits of demonstration retrieval even for models already instruction-tuned on the source data, including simple lexical matches. [Parameterizing Context](https://proceedings.neurips.cc/paper_files/paper/2023/hash/398b00a05b847ac65eb98c8e5e865fe8-Abstract-Conference.html) directly combines continual semantic parsing with in-context teaching and learned soft prompts. A system that trains with local neighbors and reuses them in context faces close precedent. Position [490](490_pre.md) as an assignment intervention that compares the same experiences in different pairings. The measured issue is what a fixed amount of practice teaches a policy about the usefulness of its **future** memory.

### A decision about which history to show is also crowded

- [Performance-Driven Demonstration Selection](https://ijcai.org/proceedings/2026/662) predicts downstream utility of a proposed demonstration set. Matching that setup with success predictions over our prompt bank would provide a useful baseline.
- [MemCon](https://arxiv.org/abs/2607.13591) already learns a memory policy using episode feedback, including plan injection. A contextual bandit over these actions coupled to a frozen policy would be insufficient.
- [MemComposer](https://arxiv.org/abs/2610.21091) optimizes composition and ordering through complete agent interactions on τ²-bench with frozen executors and evaluates transfer. A learned ordering on an interactive benchmark alone would be a weak distinction.
- [MemSkill](https://arxiv.org/abs/2602.02474) improves the routines that create and manage memories over repeated failures. Incremental changes to a hand-coded collection of tools need a more specific contribution.
- [Anchor](https://arxiv.org/abs/2611.10382) probes an agent's response to candidate memories on the source decision and admits selected memories for future tasks. Replaying decisions to see how a frozen actor responds is already an algorithmic idea.

### A sharper question

If the actor **changes as a consequence of the very same experiences** that generated a useful policy, does the best procedure for that actor change too? Can a learner anticipate the new value of reusing a skill after a weight update, using only earlier observations? Measure the *cost of keeping the old procedure* at the new actor, and compare changing the representation of past experience to ordinary fresh retrieval and to updating only the solver. A convincing method needs prospective utility after charging for discovery and negative transfers. Retain direct, well-trained, nearest-example, matched assignment, adaptive retrieval and deterministic translator controls. The 478 dictionary and 485 diagnostic make the last control mandatory for the scientific claim because side information can solve the binding problem by itself.

