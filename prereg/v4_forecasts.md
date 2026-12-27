# V4 · Predicting actual replacement returns on fixed development problems

27 December 2026 · Prospective about new **reader runs**, conditional on existing, graded proposals. Both sets of questions were used in v3 development. This exercise cannot establish transfer to unseen problems or zero-query prediction.

## Decision and scope

For a deployed reader, choose the replacement and position, with an option to retain the incumbent pair. Compare absolute final accuracy on every question. The primary panels are BIRD (934 development items from ten databases, replace Qwen3-8B next to OLMo 3 7B) and TabMWP (350 development items, replace Granite 8B next to Phi-4). These have different starting strengths. Both new improvements and regressions contribute. The reverse role for each task is an extension, scored separately. Keep the other proposal and the prompt recipe fixed. Use both slot assignments for every replacement.

Use [the complete forecast file](../results/v4/forecast_lock.json) and [generator](../src/v4/forecast.py). Omit Mistral on BIRD since v3 already tested that substitution. Include it on TabMWP. Include all other specified alternatives including Gemma and Qwen. Score the six BIRD and seven TabMWP alternatives for each primary reader. Use v3 First and Last (the corresponding TabMWP stress histories) as the common paired comparison with three seeds per reader. Evaluate unadapted, BIRD Equal, TabMWP Logged and Redraw with both full and restricted single winners as robustness panels. Distinguish pilot seeds and incomplete panels from completed fixed panels. Report both OLMo and Qwen. Forecasts use only archived incumbent behavior plus old and new standalone grades. A hash of each adapter and proposal file is fixed before requesting new reader generations.

## Forecast

For new answer correctness $X'$, old answer correctness $X$ and unchanged partner correctness $Y$, learn four conditional accuracies from the old reader in both orders. Index them by the correctness of the first and second displayed proposals. The **pooled** predictor applies these four numbers to the change in frequency of the four cells. In particular, seeing the partner win lets us make a forecast even when the incumbent never won alone. No new reader outputs are used to set these numbers. It may fail if reader behavior depends on proposal style or the identity of the correct solver.

For a pure selector, set the accuracies on two wrong and two right proposals to zero and one respectively. Let $d$ denote the standalone accuracy change, $c$ the change in frequency of exactly one passing answer, $w$ and $l$ old conflict accuracies with the winner first and last. Under stability of those conditional accuracies the **selection** forecast is

$$
\widehat G_{1,2} = \tfrac12 d \pm \tfrac12(w-l)d + \tfrac12(w+l-1)c .
$$

The pooled version adds deviations for changes in the frequencies of two wrong and two right proposals. The **position** ablation drops the conflict-frequency term. Other baselines predict no change, the whole solo change, half the solo change, change in perfect selection coverage and a separate four-cell model by winning identity with a pooled fallback for unsupported cells. Test the formula against a direct conditional sum. Publish empty cells. All forecasts in the file use percentage points.

## Scoring before looking

1. Primary decision score is loss in points against the best realized action among all (replacement, slot) choices and retaining either old order. Average over seeds within trained policy, then weight histories and readers equally within a domain. Show separate datasets. Also score choice at fixed original order to isolate scheduling from model selection. Break ties deterministically with retaining the incumbent first, then declared solver order, then slot 1.
2. Also report mean absolute error for paired gains and correct sign of placement (including the raw signed gap). Show predictions and outcomes by solver. Report failure if pooled transport loses to the best cheap rule. Include direct trials with 32, 64 and 128 problems using shared subsets and the same budget per action. For sample comparisons report both population estimation error and disjoint evaluation where possible. Report the number of additional reader generations and the cost of grading proposals. Avoid extrapolation from a single pool of correlated alternatives.
3. Diagnose residuals by pass status, newly solved and newly lost items, exact reproduction, order and family. Use paired cluster and seed resampling and leave-one-cluster checks. Readers, slots and reversed roles on the same problems are dependent. Any model fit to errors observed after this registration is exploratory and needs a different test bank.

Run independently verified reports. Preserve failure records, including generation errors, timeouts and truncation. Skip no examples because a model gets them wrong. Store only aggregate evidence and hashes in Git.
