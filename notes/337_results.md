# The collector can learn something its successor never has to see

[Plan](337_match_pre.md) · [Refitting](../src/structpairs.py) · [Independent crossing and verification](../src/paircheck.py) · [Bootstrap and attribution](../src/pairstats.py)

P fits approved plans only. B fits the binary outcome of the entire committed plan. A row corresponds to a fixed history from 336, including the proposals and one bit per proposal. We hold this log fixed while fitting each final agent. All 16 diagonal fits, including the extra exposure with reads disabled, match their original development decisions exactly. Study 338 will additionally remove rejected plans from the learner's input.

| Recipient and domain | P collecting, P fitting | P collecting, B fitting | B collecting, P fitting | B collecting, B fitting | Interaction in points [95%] |
|---|---:|---:|---:|---:|---:|
| [1B multimedia](../results/skills/graphs/pairs337_1_m_orig_effects.csv) | 57.04 | 59.58 | 59.12 | 59.12 | −2.54 [−5.56, 0.45] |
| [1B Hugging Face](../results/skills/graphs/pairs337_1_h_orig_effects.csv) | 31.36 | 40.08 | 37.97 | 40.65 | −6.05 [−9.47, −2.66] |
| [7B multimedia](../results/skills/graphs/pairs337_7_m_orig_effects.csv) | 62.12 | 67.90 | 63.97 | 66.74 | −3.00 [−5.96, −0.23] |
| [7B Hugging Face](../results/skills/graphs/pairs337_7_h_orig_effects.csv) | 38.40 | 45.15 | 44.30 | 45.57 | −5.49 [−8.79, −2.35] |

On the 7B Hugging Face history collected by P, the final fit gains 6.75 percentage points by using the failures. With B collecting, this shrinks to 1.27 points. P benefits 5.91 points from switching histories [3.57, 8.40]. B benefits 0.42 [−1.69, 2.40]. Thus credit depends on the order in which we change collection and fitting. Averaging the two orders gives 4.01 points for the final fit [1.98, 6.08] and 3.16 for collection [1.68, 4.67]. At 1B the corresponding averages are 5.70 and 3.59. This is accounting conditional on the observed trajectories. Interactions can arise from overlapping errors or saturation, without a common underlying learned rule.

Multimedia shows smaller changes. Giving each step an additional exposure without keyed memory reads produces interactions of +2.77, −4.22, −5.31 and −7.03 points respectively in table order. Bootstrap intervals condition on the histories and reuse development sets. There is no uncertainty estimate here for new streams or training orders.

## Where does the final difference sit?

For a fixed log, deploy all eight independently crossed combinations of the terminal states. Average each component's marginal change over all six swap orders. Values are percentage points and add to the change from P to B fitting, up to rounding.

| Model and domain | Log | Readout | Program | Retrieved values |
|---|---|---:|---:|---:|
| 1B multimedia | P | 0.62 | 1.31 | 0.62 |
| 1B multimedia | B | −0.12 | 0.12 | 0.00 |
| 1B Hugging Face | P | 2.04 | 6.12 | 0.56 |
| 1B Hugging Face | B | −0.05 | 2.06 | 0.66 |
| 7B multimedia | P | 0.96 | 4.43 | 0.38 |
| 7B multimedia | B | 0.23 | 2.31 | 0.23 |
| 7B Hugging Face | P | 2.39 | 4.08 | 0.28 |
| 7B Hugging Face | B | 1.34 | −0.14 | 0.07 |

The evolved program carries most of the gain on P logs. This describes the final deployment. It cannot tell us which component needed to learn from a failure, since all were optimized together. The [matched demonstrations](338_transfer_pre.md), [new recipients](339_deep_pre.md) and a separate intervention on the information available to each component address different mechanisms.
