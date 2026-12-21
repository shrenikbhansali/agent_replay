# A cold start gives almost no opportunity for practice

20 December 2026 at 05:40 UTC. [Protocol](489_pre.md) · [simulation](../src/duo489.py) · [replay](../src/seal489.py) · [scoring](../src/grade489.py). The models and every action are local. The exact same 28 training scenarios from nine simulated customers were used with a frozen OLMo 7B customer. Different model and batch arithmetic can change the role-played conversations. Only task IDs are paired.

| Quantity | [Zephyr 7B](../results/program/489/7844446/totals.csv) | [OLMo 13B](../results/program/489/7844498/totals.csv) |
|---|---:|---:|
| Native final state matched | 0/28 | 0/28 |
| Correct identity returned at any point | 3/28 | 3/28 |
| Final state changed incorrectly | 2/28 | 2/28 |
| Assistant actions | 193 | 118 |
| Truncated outputs | 95 | 2 |
| Invalid formats | 97 | 26 |
| Repeated actions | 73 | 17 |
| Transfers | 16 | 13 |
| Write attempts | 27 | 14 |
| Actual edits | 2 | 3 |
| Edits before successful identification | 2 | 3 |
| Edits without an observed affirmative prefix | 2 | 3 |

All 28 reference states change and none require a specific message fragment. Five of 57 reference writes return errors and have no effect in the local implementation. A state-only metric is therefore incomplete even with all actions replayed. An affirmative prefix is an imperfect check for consent. It does not determine whether the right proposed action was ever shown. Most assistant failures here precede any substantive action choice. Zero successes give no teacher signal for the planned success-only continual learning loop. **Do not scale this cold policy.**

The next feasibility test should separate customer fidelity, identity lookup, typed action validity, request interpretation and final execution. A system that supplies missing information from the hidden reference program would invalidate the experiment. Start from public tool responses and customer messages, use the same 28 training scripts and keep the other two partitions closed. Report changes to the controller and customer model as distinct interventions.

