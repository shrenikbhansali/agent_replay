# Independent resets worked on the sampled training tasks

[Plan](463_pre.md) · [Runner](../src/reset463.py) · [Receipt](../results/program/463/7843220.json) · [Job](../logs/ed-reset463-7843220.log)

On 36 ALFWorld bootstrap tasks we ran four procedures each. Each of the 144 combinations was played twice independently, followed by a replay of the first command list in a third newly reconstructed environment. All action and observation sequences, termination states and policy summaries agreed. The original policy matched all 36 recorded success indicators and the full traces of all 21 previously released successes. Reversing the order produced 8 successes. The one-command budget exhausted on all 36 and the impossible destination led to no change on all 36. The wrapper rejected an expired call before stepping the simulator and disallowed another command after a win.

These 432 rollouts validate reset logic on this sample. The apparent 21 versus 8 difference is a functionality check against a deliberately reversed policy. No new learner was evaluated. The deadline test used an injected clock at the boundary. A simulator hang or host deadline was not induced. The result does not certify determinism on other environments or every game.
