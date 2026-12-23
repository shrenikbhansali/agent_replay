# Where does the effect of a single example persist?

[All directions](../README.md) · [Drafts](drafts/README.md) · [Experiments and code](experiments/README.md) · [Results](results/README.md) · [Proposed benchmark comparison](../BENCHMARK_PLAN.md)

**Question.** Can two identical sets of weights lead to different behavior after taking the same future steps? Start with the [single-change sample and census](../../notes/1107_pilot.md), [swap](../../notes/1119_pilot.md) and [restart](../../notes/1122_pilot.md).

## Evidence to retain

* In one map intervention, exchanging only AdamW moments at fixed weights after update 18 reproduces 36.39 of the 36.86 points of reduced copying after training continues. Restarting AdamW reduces the contrast to 8.57. No instantaneous inference difference is implied.
* The [banking intervention](../../notes/1123_pilot.md), [numerical correction](../../notes/1123_check.md), [state exchange](../../notes/1124_pilot.md) and [service analysis](../../notes/1133_pilot.md) extend the result to a dialogue adaptation. Use the deterministic controls for this comparison.
* [Rotating examples](../../notes/1109_pilot.md), [changing restart time](../../notes/1125_pilot.md) and [reshuffling](../../notes/1127_pilot.md) limit the claim. The first reshuffle gives only 7.84 points of reduced copying for the same intervention. [Device sensitivity](../../notes/1129_pilot.md) matters for exact replication.
* [Forecast from practice](../../notes/1108_pilot.md), [same-step comparisons](../../notes/1135_pilot.md), [numeric similarity](../../notes/1149_pilot.md) and [gradient similarity](../../notes/1150_pilot.md) measure predictability. Preserve the [1116 blind protocol](../../notes/1116_pre.md).

## Return if

A prespecified checkpoint exchange changes standard task completion at an ordinary resume boundary, across different schedules and model families. Report the entire intervention distribution, including accuracy losses and unsuccessful calls.
