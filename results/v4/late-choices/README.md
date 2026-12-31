# Position sensitivity at a later choice in a solution

31 December 2026 UTC · [Reviews](../../../reviews/v4/branches/README.md) · [Enrollment](../../../prereg/v4_late_bank.md) · [Scoring plan](../../../prereg/v4_late_local.md)

**On the same 256 questions, changing the order of displayed solutions had a larger effect on the next token when two proposed answers were still possible given the recorded prefix.** The contrast appeared in both frozen writers. This is a sensitivity measurement under a supplied prefix. There was no training, no independent generation of the prefix and no measurement of errors on new questions.

## What was held fixed?

Take a solution A and a specific token j in it. In one three-answer list, B agrees with A up to j, then offers a different next token. In the other list, D has already diverged at least two tokens before j. A third answer C has also diverged earlier. Compare the two orders A C B and B C A to the two orders A C D and D C A. For each, provide the identical prefix of A. The model sees the original math task and ordinary solution numbers. The decision and all earlier answer bytes are fixed across these conditions. Reversal within either condition preserves the prompt length in tokens. B and D can differ in length and content.

All four proposed solutions have a single boxed number that agrees with the historical key under both checks. They can still contain invalid reasoning. The models see no grades. A change in lexical copying opportunities can explain the effect. We cannot infer that models identified which solutions pass, that the same behavior arises at native rates, or that training on this token changes a student's answer.

## What happened?

For each token take the absolute difference in negative log probability of the recorded token between the two orders. Subtract that difference with D from the one with B. The prespecified contrast then subtracts the same difference at j−1. All values below are in nats using natural logs. Intervals are paired 95% bootstrap intervals over 256 registry groups, 10,000 draws. The same stems appear in both model runs.

| Frozen writer | Order sensitivity at j with B | With D | B minus D at j | B minus D at j−1 | **Interaction [95% interval]** |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 1.038 | 0.502 | +0.536 | −0.031 | **+0.567 [0.432, 0.720]** |
| OLMo 3 7B | 0.855 | 0.581 | +0.274 | −0.045 | **+0.319 [0.206, 0.430]** |

Both exceed the predeclared 0.05-nat screen with positive lower bounds. The controls at j−1 are slightly negative, so subtracting them increases the measured effect. The unadjusted contrasts at j alone also have positive intervals, [0.401, 0.692] for Qwen and [0.166, 0.384] for OLMo. The mean signed change in loss when A moves from first to last was +0.949 with B versus +0.388 with D for Qwen and +0.793 versus +0.295 for OLMo.

| Check | Qwen3-8B | OLMo 3 7B |
|---|---:|---:|
| Median depth j, starting at zero | 34 | 32 |
| Positive question-level interaction | 209/256 | 175/256 |
| Median interaction | +0.282 | +0.132 |
| 10% trimmed mean | +0.405 | +0.273 |
| B and D within 10% length | +0.583 (139) | +0.329 (145) |
| Mean token loss within 0.5 nats between B and D | +0.170 (155) | +0.202 (172) |
| Interaction for log odds against every other token | +0.928 [0.744, 1.128] | +0.456 [0.298, 0.615] |

The smaller estimate on loss-matched questions matters. The token is harder to predict with B, averaging 2.316 versus 1.791 nats for Qwen and 3.021 versus 2.722 for OLMo. Restricting the sample by this outcome is a descriptive sensitivity analysis. It does not identify an effect independent of difficulty. The log-odds measure checks sensitivity to a near-zero loss floor.

## Where the lists came from

The [source census](pool.json) reused only the 1,536 historical public GenSelect groups already excluded from future confirmation. Joining lists required the exact same problem text and numeric key. Of those groups, 1,218 had four different passing replies after screening. Under both tokenizers, 1,077 allowed the four-way comparison and 1,055 allowed B and D within a factor of 1.25 in length. **Only 27** had all four qualifying solutions together on any one historical list with A chosen. This last number is group eligibility before matching and sampling. We constructed the three-answer lists for the experiment. Do not describe them as the original displays.

The [support file](support.json) also counts 464 groups allowing an alternative with the **wrong** boxed answer to diverge at exactly j under both tokenizers and a B/D length match. This count is over possible configurations. The particular sampled configuration can differ. A natural wrong answer also changes other text. A test of correctness itself would need a specification change such as the one in the [Codex memo](../../../reviews/v4/branches/codex.md).

[Full aggregate estimates](local.json) · [Extraction](../../../src/v4/late_pool.py) · [Group matching](../../../src/v4/late_bank.py) · [Scoring](../../../src/v4/late_local.py) · [Analysis](../../../src/v4/late_report.py). Rerun these four modules in that order on ICE, using the pinned private archive. Pass reader `o37` or `qwen3` and part 0 through 3 to `v4.late_local`. The analysis checks receipts and both score representations. Eight GPU jobs produced 2,048 prompts and 4,096 token measurements. No problem text, solutions, model outputs or group identifiers are included here.
