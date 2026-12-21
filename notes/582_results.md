# An equal opportunity to acquire a skill

20 December 2026 · [Locked design](582_pre.md) · [Source construction](../src/lesson582.py) · [Source receipt](../results/program/582/closed.json) · [Fits](../src/practice583.py) · [Deployment](../src/placement584.py) · [Preflight](../src/smoke585.py) · [Preflight receipt](../results/program/585/check.json) · [Rank prediction](587_pre.md).

Source reconstruction 7848188. Each bundle has 28 dependent-source games D and 28 alternate-source games C. They share eight layouts. [The population](577_results.md) contains 112 layouts per bundle including 28 harder targets and 36 complementary missions. All 384 **distinct** source games were reproduced from sealed T actions and no trajectory from either evaluation group is in the training release. The agent can see the current observation and the response to a paid listing command. The seven levels in either curriculum are disjoint from all 16 target or complementary levels.

| Source | Attempts | Wins | Commands | External decisions | Eligible steps | Fitted rules across eight runs | Empty lists |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 224 | 195 | 1,279 | 2,558 | 629 | 7 | 2 |
| C | 224 | 186 | 1,531 | 3,062 | 635 | 16 | 2 |

The curricula supply almost the same total number of legal actions in successes. They differ in interaction cost and per-bundle opportunities. D supplies between 47 and 100 eligible commands per bundle. C supplies between 60 and 113. Every fit needs 128 slots before the second pass, so **all** positive examples of that source will be used. Repetition is greater for smaller pools. Equal update slots do not imply identical experience. Two lists per source are empty under the six-game support requirement. Five D lists include a rule for an open request that chooses a new toggle action. C has more pickup rules. Keep the empty lists and check actual delegation.

CPU audit 7848201 reconstructed the schedule and token encodings of all sixteen 7B fits. CPU preflight 7848226 issued and replayed 3,884 physical decisions with paid action queries across 320 controller checks. Each used one of 20 earlier tasks outside the chosen training curriculum in four source comparisons. The dummy reader chose a deterministic action from the displayed prompt. It made 3,515 decisions. Another 192 decisions came from procedures and 177 from memory. The simulator, parser, token and control checks passed with no invalid commands. None of these are learned performance estimates.

## Training receipt

[7B H200](../results/program/583/olmo7/7848208/verified.json) and [1B H100](../results/program/583/olmo1/7848209/verified.json) fits are complete. Both used the same 629 and 635 distinct commands, presented 2,048 times per curriculum over the eight resets. D used 440,710 prompt and 11,272 output tokens across the fits. C used 467,398 and 11,534. The measured sums of fit and adapter save time were 90.53 versus 100.35 seconds at 7B, and 27.83 versus 30.20 at 1B. These are observed timings on one set of jobs, conditional on hardware. Independent CPU processes reconstructed the source, sequence, step count, token counts and training receipt for all 32 adapters.

## Forecasts before deployment scoring

[Design](587_pre.md) · [Program](../src/forecast587.py) · [Predictions](../results/program/587/predictions.json) · [Seal](../results/program/587/sealed.json). Job 7848299. The instruction-only selector chooses D on 125 of 224 harder requests. When informed of the external state it changes its decision on 7 to 31 of 224 requests per nonempty configuration. With both external components trained on D the count is ten. For 188 harder and 210 complementary goals the exact instruction was absent in both source curricula in that bundle. These counts include the histories of failed demonstrations when checking exposure. The forecast has not used target returns. [Analysis](../src/source588.py) passed the interval and routing arithmetic check on known controls in CPU job 7848377.
