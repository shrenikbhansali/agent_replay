# Does the logged token matter if the rest of the solution changes too?

**28 December 2026, 13:43 UTC.** Follow-up to [the reviewer exchange](../reviews/v4/branch/codex-followup.md) and the [original-label test](v4_wild.md). This protocol was written after the first paired results on 640 public test problems, Qwen3 +4.219 pp and OLMo 3 +1.563 pp on the first-versus-last gap. The earlier enriched pilot had the opposite sign. We have not seen the remaining pairs or tested the new conditions. This is a further intervention on the same data. It cannot rescue a failed original criterion.

## Motivation and design

A one-token redraw against the logged history is an exact intervention. It also raises a legitimate question. Would redrawing a complete, coherent solution have a similar effect, and would a one-token change matter with that other continuation held fixed? The two possible histories in the program experiments motivated this cross. This time the teacher's index and the uniform random draw are real alternatives in the original list order. On each list, $j$ is the first nonunanimous token across all passing derivations, including EOS. The same passing index is drawn with the exact earlier seed and list identifier. When $j$ is undefined all targets agree. Every listed solution remains eligible regardless of the result on this comparison.

| Treatment | Token at $j$ | All other targets and every teacher-forced input | Status |
|---|---|---|---|
| Logged | Teacher | Teacher | Earlier study |
| Draw | Uniform draw | Teacher | Earlier study |
| Restore | Teacher | Drawn derivation | New |
| Whole | Uniform draw | Drawn derivation | New |
| Shared | Average cross-entropy over all passing indices | Teacher | New policy control |

The standard single-solution fits are Logged and Whole. Draw and Restore are interventions on one training label, with no input text spliced. Shared is deterministic given the passing set and keeps one term's total loss weight. If several derivations have the same token, their probabilities add. A change in index can leave the disputed token unchanged. Shared supplies the conditional expected unnormalized loss of Draw at fixed parameters. It need not lead to the same trained model.

Reuse the two pinned writers, 2,048 training lists, unique-pass evaluation set, order views, 512 optimizer steps, microbatches, LoRA targets and other settings. Match inputs, padding lengths and loss divisors strictly within the two comparisons of label source at fixed continuation. For a drawn continuation, divide by its actual number of target tokens in the batch. The coherent comparison includes token-count and suffix changes. Keep every draw, length and all. Report how often the draw crosses 8,192 prompt-plus-target tokens and the longest training sequence for each arm. Use full native training context in that event. Do not alter the test input or 1,536-token generation cap. Verify the eligibility, prompt, mask and draw digests before GPU evaluation. Train and score from the independent anonymous package, after checking it reproduces the first paired study from all public inputs and the archived free generations.

## Analyses

Define $g$ as the pass-rate difference in percentage points between placing the only passing proposal first versus last, as before. Require the original logging comparison to stand on its own.

1. **Primary extension.** Test whether $g_{\rm Restore}-g_{\rm Whole}$ is positive on all three paired seeds and has a positive two-sided 97.5% percentile lower bound separately for both models, using the same 10,000 paired problem and seed draws. This repeats the estimate of changing the label at a fixed suffix, now with the suffix chosen by the draw. If this fails, describe exactly where the identified effect depends on the continuation.
2. **Coherent training policies.** Estimate $g_{\rm Logged}-g_{\rm Whole}$ and both changes in suffix at fixed first credit. Report each seed, interactions, 95% intervals and the rational-grade check. A coherent gap can exist without either one-token effect. A zero coherent gap can coexist with opposite effects of token and continuation. Treat this decomposition as descriptive.
3. **Practical control.** Compare Shared with Logged, Draw and Whole. Report the gap, original-order accuracy, mean and worse endpoint separately, together with answer parse failures, copies and cap rates. Require a reduction of the absolute gap and a lower 95% bound no worse than −1.5 pp on both original and mean endpoint accuracy versus Logged in each family before suggesting a useful trade-off in this panel. This is an operational threshold. It does not establish general equivalence. A universal recommendation to share credit would also have to survive the program results.

Assess across families without pooling. Seeds and public problems are shared across arms. The percentage-point intervals use resampling of only three fits and cannot describe the full population of training runs. We will not tune on these outcomes or replace the locked comparisons by a better subgroup.
