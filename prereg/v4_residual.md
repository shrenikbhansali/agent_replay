# When should we spend scarce reader evaluations?

27 December 2026. Follow-up analysis. One TabMWP seed has been scored and intermediate BIRD generation counts are visible. Those are development. The original [forecast study](v4_forecasts.md) stays unchanged. This extension is a pre-specified secondary comparison for readers and public SQL calls whose outcomes have not yet been analyzed.

## Information and estimand

A practitioner has a bank of N graded old and proposed solutions, and archived success indicators R of a particular deployed reader on that bank. They want to estimate the effect on these **same N items** of a replacement with a frozen decoding rule. The new reader successes Y are expensive. Grading a proposal is a real cost. This is useful only if proposal grades already exist or can be obtained cheaply relative to running all reader combinations. Show the number of calls saved and report separate costs of grading, making proposals, and generating reader answers.

Use a conventional survey difference estimator. For fixed item-level predictions M and a uniform sample S of m requests without replacement, estimate the new mean by the population mean of M plus the sample mean of Y minus M. The gain subtracts the known mean of R. This is design-unbiased for the finite population even when M is systematically biased. Its sampling variance is (1−m/N) times the finite-population variance of Y−M divided by m. Use the paired difference of residual vectors when comparing two choices sampled on the same requests. The choice of the best estimated action itself can have selection bias. Prohibit tuning a surrogate on the sampled responses for this comparison.

## Fixed surrogates

Use X for old solver correctness, Z for replacement correctness, and W for the fixed partner. For each position s, T is the [original four-cell predictor](v4_forecasts.md), pooling both order presentations on the incumbent. Map to the displayed order before looking up T. The target is the output of the entire reader including synthesis.

- **Primary**. If X equals Z, predict R. Otherwise predict T(Z,W). The intuition is that unchanged candidate grades preserve much of a reader's idiosyncratic response, but a newly created or removed conflict can require a different rule.
- **Ablations**. T(Z,W) everywhere. R + T(Z,W) − T(X,W) everywhere, without clipping. An equal choice between the two proposals. An accuracy-only lookup with old order averaged. The deterministic check that accepts the designated proposal when feasible and otherwise uses the fixed partner, with both feasible on TabMWP. The perfect-selection ceiling.
- **Comparators**. A direct trial of the new predictions with the proven incumbent mean (M=0). A trial of paired differences (M=R). The raw upgrade (M=Z). A choice-based proxy using the designated proposal with the old order-conditioned frequency implied by the two conflict rates. Preserve the original full-data forecasts and the original raw action trial that also re-estimates the old accuracy.

## Test

Use the four primary histories per task (OLMo and Qwen, First and Last) and their three paired seeds on BIRD and TabMWP. Repeat at the original and replacement pair on Spider and public BIRD under both orders, with the previously measured incumbent responses on that population as old data. Equal and base are robustness checks. Do not treat a second BIRD population as a distinct task family. Alongside the fixed surrogates, report how often the reader changes success with no change in either solver's correctness and how often these flips cancel. A model predicting *no changes* can give a good mean despite missing many switches.

Use shared nested samples of 32, 64 and 128, with 2,000 replicates per panel. Report mean absolute gain error, risk in choosing the best action including both incumbents, placement preference, regret at each fixed slot, and the exact finite-population squared-error ratio relative to raw and paired evaluation. Also estimate a 95% normal interval using sample residual variance and finite-population correction and measure coverage, including the incidence of zero-width intervals. If coverage is poor, give the observed coverage rather than recommending normal intervals. For a pure selector, separately report the number of requests that could be skipped because agreement in success fixes the outcome. Never use this shortcut on a free-text reader.

Advance an evaluation-savings claim only if 32 sampled residuals beat or match 128 paired and direct calls for both allocation and mean absolute accuracy error on two task families. If an easier check works just as well, report it. The design does not establish accuracy on future requests or an assumption-free ordering of unobserved solver families.
