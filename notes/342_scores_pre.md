# Is the result specific to the log score?

December 17, 07:31 UTC. The main comparison uses a lightly clipped log score. We have seen the 336 and 337 development scores. [CAPS](https://arxiv.org/abs/2611.15572) makes an important challenge to the comparison. What if choice of proper loss or simply changing the regularization of the successful examples explains the gain?

Keep all inputs, the optimizer, cap, order, three decision components and decoding unchanged. Fit the following agents in addition to 336. Assess the complete decisions and approvals in the stream. Replay all fit terms and query decisions at all four stages independently before development grading.

- Squared error of the reported probability of the chosen workflow against its binary outcome, as in CAPS-Brier. Report reference scale 1 plus 4 and 16 because the gradient of the squared loss can be small on long, low-probability actions. Use 1 as the direct comparison.
- The positive-only objective with one-quarter and four times the component variances, plus 1 from 336. This varies smoothing while keeping the source of examples endogenous. Report all, including gains of either sign.
- Positive log likelihood with an additive penalty p on a failed graph, the first-order approximation to minus log(1−p). It downweights high-confidence misses relative to the log score.
- A hybrid that observes both outcomes but uses the squared loss **only on failures**. This is an uncalibrated loss. It converts a high-confidence failure to an error but strongly downweights improbable misses.
- A log score with a smaller floor of 10⁻⁸ on the probability of a rejection as a numerical check of the original floor of 10⁻⁴.

Bootstrap 10,000 samples of tool sets on the same development splits, including success and node selection. Changing the collector changes on-policy calibration statistics. These diagnostics do not identify improvements in calibration on a common policy. Matched stream outcomes are the target. All models score the same menus and have one verifier call per request. No reserve calls.
