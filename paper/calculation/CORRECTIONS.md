# Corrections to the paper reviewed on 29 December

The [original anonymous paper](anonymous.pdf) is preserved exactly as [reviewed](../../reviews/v4/calculation/). The [reading copy](calculation.pdf) and [extended record](record.pdf) incorporate the changes below. The first-read scores apply to the original. No numerical outcome or training run was changed.

## Appendix N, paired commands

The prose said no primary comparison passed. **Three of six pass, all on Qwen.** The six rows of Table 55 had the correct estimates. For Qwen the work-minus-direct contrasts in accuracy are positive in every fit and the adjusted intervals for both accuracy and producing the specified mistake are positive. For OLMo the error intervals span zero. The two-family criterion still fails. AddSub is evaluated separately. The corrected count comes from the same computation as the table.

Check the saved [Qwen](../../results/v4/active_instruction/qwen3_all.json) and [OLMo](../../results/v4/active_instruction/o37_all.json) outcomes against the [plan](../../prereg/v4_option_instructions.md). In `panels` use `asdiv`, `singleop` and `svamp`. Check `values.correct_interaction.fits`, both `correct_interaction` and `wrong_interaction` under `values` for the adjusted lower bound (`joint[0]`), and the corresponding `pass` field.

## Appendices H and J

In the reviewed copy the numerical results and complete-workload results floated away from their headings. We now identify the relevant tables explicitly in each section, describe the [operand edit selection](../../src/v4/calc_probe.py) and spell out the denominators and prompt differences in the full-workload comparison.

## Scope of the collection audit

The conclusion now calls for a check on single successes as well as ties. Under AB, 1,651 of 2,577 taught single successes have the correct proposal first. Under BA the count is 1,145 of 2,683. These counts were previously omitted from Table 34. They are recorded under `single_first` and `single_used` in the [12 final training receipts](../../results/v4/single_chain/bank/), files ending in `_Last.json`. A [separate follow-up](../../prereg/v4_relay_channels.md) tests the effect of changing the display on each group.

We also clarify the numerical-literal screen in the introduction. The expression that determines the answer is available and can be executed. The primary screen does not exclude every string occurrence of a number.
