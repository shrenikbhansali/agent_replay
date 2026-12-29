# How Two Letters Seen Only by a Judge Shape a Student’s Mistakes

[Read the third working draft](shuffles.pdf) · [Live manuscript](../) · [Earlier draft](../letters/letters.pdf)

This is a fixed reading copy from 29 December 2026, using the evidence available at 14:50 UTC. The main text fits in eight pages. Appendix A lists replication counts. This draft has no reviewer scores.

## What changed

- We now have [three fits of the original letter swap](../../../results/v4/judge_letters/summary/). Mistral Small as judge gives positive results in all six student and task comparisons. Four survive the stricter exchange that preserves the demonstrations in each update. Only one of the four is for Qwen. The OLMo judge gives one and zero successes, respectively.
- We vary [how three orders are assigned together](../../../prereg/v4_joint_order.md) while holding every pairwise table fixed. The first fit changes the sign of OLMo's average preference. Qwen still favors the first calculation in all three conditions. A collector can detect the dependence by logging the position of the chosen solution in the student's input.
- [Free explanations](../../../results/v4/judge_prose/results/) weaken the effect. [The public example](../../../results/v4/public_order/) and its [new follow-up](../../../prereg/v4_pass_length.md) show why a smaller order effect can have a cost in accuracy.

## What is still open

The order studies, forecasts, transfer to a second student and new public comparison include first runs. The planned repetitions, their checks against individual records and a separate review copy are still in progress. Some studies were expanded after seeing initial results. The previous snapshots remain available for comparison. All first-run statements in this copy stay fixed as new data arrive.

Rebuild with `bash make.sh verify` in this folder. It uses the project TeX setup and shared bibliography. The tables and plot here are frozen.
