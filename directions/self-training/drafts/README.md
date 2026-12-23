# Self-training and distillation

[Direction guide](../README.md) · [Experiments](../experiments/README.md) · [Results](../results/README.md)

## What should an agent practice after it succeeds?

The reviewed self-training branch has a [research memo](../../../CHECKIN1_DIRECTION.md), [study synthesis](../../../CHECKIN1_RESULTS.md) and material in the [original ACL draft](../../replay-calibration/drafts/replay.pdf). The older [agent practice paper](../../earlier/drafts/agents.pdf) predates this set of experiments. No separate full ACL manuscript was produced for this branch.

**Possible paper.** Track a correct action from its first assisted execution to a later independent attempt. Separate learning to choose the tool, supplying its arguments and finishing the user task. Test the gain against stronger search and a growing archive. The decisive figure would plot end-task success across waves under memory retained and memory withdrawn, with equal verifier and serving budgets reported separately.
