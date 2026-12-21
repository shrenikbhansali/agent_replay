# A fixed typed procedure creates usable feedback, with substantial limits

20 December 2026. [Protocol](494_pre.md) · [controller](../src/interface494.py) · [runtime boundaries](../src/clerk494.py) · [replay](../src/replay494.py) · [grader](../src/grade494.py). The public action generator has no argument for a role script or reference answer. The simulator processes the role. A separate interpreter restricts reads to the account that was located and the products and orders disclosed by allowed tool calls. The numerical scores of the alternatives are committed before grading. Replay reconstructs the model inputs and output choices using saved logits. It does not rerun the neural networks.

| Measure | [OLMo 13B](../results/program/494/7844631/totals.csv) | [Zephyr 7B](../results/program/494/7844632/totals.csv) |
|---|---:|---:|
| Correct account | 26 | 26 |
| All relevant orders read | 12 | 12 |
| Nonempty plans | 11 | 13 |
| Plans shown with affirmative reply | 9 | 11 |
| Applied writes / real edits to the fixture | 11 / 10 | 16 / 15 |
| Final states correct, integrated dialogue | **4/28** | **6/28** |
| Changed to a wrong final state | 4 | 4 |
| Writes before correct identification | 0 | 0 |
| Final state correct if every plan were approved | 6/28 | 8/28 |
| Total outward messages and tool actions | 175 | 182 |
| Extra internal menu decisions | 70 | 74 |
| Assistant input tokens for those decisions | 28,693 | 37,918 |

The comparison to the two cold policies confounds elicitation, customer trajectory, action grammar, hand engineering and compute. This proof of feasibility establishes no causal effect of a particular component. The automatic-approval score is a diagnostic obtained from a detached copy of the mock state. It is unavailable to the learner, has no consent requirement, and must never replace the integrated result. A real deployment cannot infer permission from a keyword match. The affirmative-prefix indicator and state-matching reward remain limited even in simulation. Wrong changes include partial completion. Nothing reaches an external store.

The same 14 prematurely terminating conversations are present in both denominators. Among the other 14 there is measurable headroom in the execution stage, but this is a selected subset. Do not use it for the lead number. No address was generated in the live pilots. Testing the interpreter on fixture branches is insufficient to qualify all policies. A future experiment should constrain cross-customer access and changes throughout, permit clarification before declaring an action complete and include errors and failures in update costs. A new intake that removes premature stops also changes the population and should be reported separately.

