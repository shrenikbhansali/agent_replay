# When should a learning agent practice without help?

**Working question** · Does teaching a model to succeed with a helper make it better at using the helper or worse at working without it? [Checked development results](../results/README.md) · [Research decisions](../NEXT.md)

**Opening example.** A household agent learns from the same successful games, sees the same 888 suggestions and practices the same 1,776 actions. If the suggestions tend to accompany the search moves they predict, OLMo later wins 42 of 120 games alone. If the student usually practices those moves on its own, it wins 107. Give both their helper back and they win 112 and 110. Show the three-seed summary alongside this first-seed example. The gap against random placement is much smaller. Training without any suggestions is competitive.

**Possible contributions.** First, a controlled account of what changes when the student learns from the same verified actions under a different pattern of help. Second, a test of which failures can be repaired by the deployed controller. Third, a prospective test of whether the practice strategy changes the teaching value of an agent's future behavior. Only the first two have direct evidence so far.

1. Start with the same agent, experiences and helper. Show how the decision to enable a deployed memory depends on which contexts received learning credit. Report end-to-end successes, costs, gained and lost tasks. Use an ordinary helpful memory, without inserting false advice.
2. Separate the choice of collector from the choice of teaching context. Faster collection can produce better examples. The student need not practice in the context that produced them. Distinguish success overlap from unchanged actions.
3. Show how trajectories fail. Replay at the same starts under a legal-action decoder and a fixed repetition guard. Test whether a content-free prompt in the expected format restores behavior. Examine errors at matched states before interpreting differences in states visited.
4. Ask if the agent can have both capabilities. Compare two specialized checkpoints, a fixed randomized mixture, equal-count targeted variants and an equal-budget procedure with no weight update. Report both the weakest deployment setting and the complete performance matrix. Evaluate the selected policy on new experience and a new environment before generalizing.
5. A stronger ending would show that the rule changes the value of *future* verified experience, including its value to a fresh learner. Reserve that claim for a disjoint second wave with real agent-collected successes.

## Figures to earn

1. The deployment matrix for each model family and the changes after a legal decoder or repetition guard. Use absolute goal outcomes. Distinguish behaviors observed under free generation from constrained decoding.
2. Same eight actions, three hint schedules, both deployment conditions. Include all-hints-omitted practice, shorter-horizon outcomes and a plot of paired seed effects on separate panels. Label the selection of search steps and the distribution of assistance over time.
3. Compare the same question across environments. Keep WebShop choice and purchase, ALFWorld free execution and any future whole-agent evaluation distinct. Show tasks gained and lost, including the models that copy but suffer little withdrawal loss.
4. If supported, cross the prior weights and the new experience. Show collection yield, common tasks, differing actions and recipient performance. Include cost and retention. A two-by-two deployment table by itself cannot establish a second wave of learning.

This is a proposal. The original manuscripts remain independent. The new work has no locked test result or submission draft.
