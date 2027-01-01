# Historical assessment of E

*Scope: the first eight pages of each manuscript. This is an assessment of the main arguments, not a full-paper review.*

**The earlier idea with the largest stakes for NLP is R08’s:** a student can inherit the systematic mistakes of a teacher through entirely successful demonstrations, even when the answer strings are held fixed. This matters beyond particular agent interfaces because it bears directly on the reliability of successive generations of synthetic supervision (R08, pp. 5–8).

**The strongest earlier manuscript as written is R12.** Its opening question about upgrading a solver leads naturally to an identifiable intervention, a consequential outcome, an independent chronological test and unusually informative practical baselines. It distinguishes demonstrating a training effect from delivering a better system (R12, pp. 1–7). R08 is more ambitious but substantially more exposed to retrospective experimental selection (p. 8).

E advances the scientific explanation beyond both. It does not yet make as compelling a case as R12 for the practical importance of the particular effects it isolates.

## What to retain from each earlier manuscript

- **R01 — Can acquiring a default undermine responsiveness to future corrections?** Moving corrections from the last to the first training quarter costs 24.3 and 27.0 points on paired correction tests despite fixing the training multiset and correction count per step. Ordinary accuracy changes by less than two points. Recover the insistence on testing both appropriate responsiveness and resistance to irrelevant updates (pp. 2–5).

- **R02 — Can practice recover a private rule without identifying it?** At 7B, history-independent exercises restore exact execution across all 81 menus from 3.4% to 39.8%, above the 25% history-independent ceiling. The especially valuable comparison is between consistent rule inference and optimal additive calibration: 77.2% versus 49.9% on whole rules, but 84.8% versus 83.0% on individual decisions. Keep that distinction between evaluation objectives (pp. 2–5).

- **R03 — What must a returning user teach the agent again?** With an anonymous inventory of profiles, revised matching costs 0.097 corrections per 64 requests against an optimal anonymous comparator costing 1.680. Further practice improves direct generation but raises the matching agent’s cost to 0.193, an exploratory reversal. Recover the explicit accounting for what feedback alone could accomplish; do not generalize beyond the strong inventory assumptions (pp. 2–6).

- **R04 — How should search change as the learner acquires skills?** This is an important conceptual relative of E: matching individual exposures need not match useful combinations. On 1,321 held-out requests, collecting manuals together helps the 7B agent by 4.71 points with a random memory read but hurts by 3.24 with targeted retrieval. Retain the prediction of a reversal from the receiver’s capabilities, not the extensive search formalism (pp. 2–4, 7).

- **R05 — Can successful replay cease to teach the model?** An external program and store can eliminate the local learning signal. More importantly, the 7B multimedia agent gains 6.93 points while its standalone model loses 4.85. Recover the component-crossing experiment and the competitive sequential-fitting control. They prevent attributing system improvements to the wrong learner (pp. 2–3, 5–7).

- **R06 — What can a collector transmit exclusively through approvals?** Unlike R05, this explicitly separates collection from successor fitting. Its closest precursor to E is SQL: 2,110 of 3,016 successes admit alternative programs with identical ordered outputs. Retaining the longest hurts both recipients, but changes token exposure and potentially quality. E substantially improves this identification strategy (pp. 2–3, 5–6).

- **R07 — Can replay pairings create hidden reliance on assistance?** Complementary 7B histories differ by 26.9 points unaided despite essentially identical fully assisted accuracy. Recover the archive-calibration comparison under uneven held-out demand and the much smaller closed-loop effects. Discard the categorical claim of a purely additive, strictly local mechanism: the order-only variance decomposition and residual gap under oracle prefixes already qualify it (pp. 2–4, 6–8).

- **R08 — Can verified contexts transmit specific mistakes across learners?** The map example remains the most memorable exposition. Particularly valuable are the optimizer-state crossover, reproducing 36.39 of a selected intervention’s 36.86-point eventual copying reduction, and the dialogue result where a 34.36-point first-call gain becomes a 4.83-point loss after translation. Recover the specificity control: geographic reassignment preserves 46.09 of the 48.19 points of excess teacher-error reproduction. The later-generation experiment is suggestive but no longer fixes answers across histories (pp. 1–8).

- **R09 — Does successful assistance teach deference?** This introduces the especially clean within-update exchange and tests incompatible suggestions separately rather than jointly displaying two proposals. At one seed, 48 distinct household exchanges reduce Qwen’s responsiveness by 56.6 points while equal-mixture episode success changes by only +0.7. Recover the comparison with actual alternative advisers and unaided generation, including cases where consulting the adviser is inferior (pp. 2–6).

- **R10 — Which passing proposal receives credit?** The central two-proposal design establishes the 21–39-point SQL priority effects. Recover two unusually discriminating controls: case-only differences between passing programs produce negligible execution effects, and equal credit still reduces Qwen’s recovery when both BIRD proposals fail from 6.7% to 0.1%. Eliminating positional preference does not eliminate dependence on visible answers (pp. 2–4, 6–7).

- **R11 — Can the priority’s benchmark impact be predicted and prevented?** The main SQL experiment and reversal counts are the same as R10, not replication. R11 expands arithmetic training from one to three paired seeds, adds transfer to function calls, forecasts on new SQL benchmarks and distinguishes shuffling before selection from redrawing afterward. The four new-benchmark forecasts have 0.54-point mean absolute error. Recover this progression from controlled effect to prospective prediction to inexpensive intervention (pp. 3–7).

- **R12 — Where does a solver upgrade pay off?** The opening SQL and arithmetic results reuse R11’s measurements. The substantive advance is replacing a solver in place across the *entire* workload: 934 BIRD and 340 later Python questions. The favored-slot upgrade advantage is 4.80–5.60 points. Retain the decomposition into newly solved and newly failed questions, and the Python fallback scoring 33.24%, above the best trained reader’s 28.58% mean (pp. 3–7).

## Where E gains and loses

**E’s strongest advance is a genuinely discriminating prediction.** Earlier exchanges established that associations matter. E matches even output-position token marginals, then makes tag preference and aggregate program credit disagree. Moving the conditional boundary at \(\rho=1-q\) predicts the direction of all six panel means. The failed joint seed criterion and failure to establish matched-odds equivalence appropriately limit that explanation to direction rather than magnitude (E, pp. 1–4). This is more informative than another demonstration of positional copying.

The no-tie experiment is the more consequential extension of R08. Verification itself can select an association, and redrawing advice **after** selection preserves question difficulty and numerical targets. The opposite selection directions of the two teachers make the argument more credible, although only positive selection is tested in students. Requiring a specific wrong number absent from the prompt materially improves on measuring agreement or verbatim reproduction (E, pp. 5–7).

**The strongest counterexample to a broad transmission interpretation is E’s own Remove condition.** Without suggestions during training, Qwen’s sensitivity is 22.54 points, against 19.23 under Keep; neither family establishes a Keep–Remove difference. Redraw may actively teach students to discount advice rather than merely undo reliance acquired from filtering. The identified Keep–Redraw effect is compelling; the origin of all observed reliance is not (E, pp. 6–7).

Two historical qualifications deserve greater prominence:

- R12’s compulsory-transformation experiment gives effects near zero, although weak premise-following limits interpretation (pp. 7–8). E’s numeric-trace and operand interventions are important progress, but selecting and executing a proposed calculation still suffices. Moreover, equalizing first-divergence credit leaves substantial arithmetic sensitivity (E, p. 6). The impressive single-token program result is not a general account of contextual learning.
- R12’s capped TabMWP experiment reduces Qwen’s position gap from 54.97 to 3.32 points while **losing 16.17 points of overall accuracy**; retaining all single winners reduces that loss to 1.11 (p. 7). This concerns display randomization, not E’s suggestion randomization. Nevertheless, it is the clearest warning against equating reduced reliance with improvement.

E’s approximately offsetting gains and losses under helpful and misleading advice are well explained. But its 924 selected conflicts out of 8,029 problems and hypothetical reliability mixture do not establish deployment value. Recover R12’s emphasis on realistic alternatives: on E’s broader sample, even the better trained policy trails direct execution of the stronger proposer (E, pp. 5, 7–8).

## Checks for the full-paper session

**Resolve E’s headline count first.** Table 1 sums to 1,998 SQL and 108 APPS predicted flips, totaling 2,106. The prose instead reports 1,764 and 90, totaling 1,854—apparently the stricter exact-copy subset. Verify the event definitions and underlying counts. The 5,742 comparisons also represent 957 problems crossed with families and seeds, not independent problems (E, p. 2).

Finally, reconcile the 457 BIRD conflicts in R10–R12 with E’s 460 and document the changed training banks and fitting protocol before comparing effect sizes. Likewise, R12’s GenSelect permutation experiment and E’s reconstruction and token-level pilots use different populations, interventions and objectives; their apparently disparate effects are not a demonstrated regression (R12, pp. 2–4; E, pp. 2, 5).

My editorial recommendation is to preserve E’s conditional-credit argument and no-tie experiment as the core, while recovering R08’s error-specific controls and R12’s discipline about operational consequences. The strongest conclusion is about **what verified supervision can teach**, not that reducing any particular dependence makes a better model.
