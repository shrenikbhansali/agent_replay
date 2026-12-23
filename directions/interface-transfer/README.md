# Transfer across interfaces

[All directions](../README.md) · [Drafts](drafts/README.md) · [Experiments and code](experiments/README.md) · [Results](results/README.md) · [Proposed benchmark comparison](../BENCHMARK_PLAN.md)

**Question.** Does experience on one set of tools help an agent handle unfamiliar menus, updated fields and changing user requests? [Original review comparison](../../CHECKIN1_SYNTHESIS.md) · [Benchmark record](../../BENCHMARK_AUDIT.md).

## Evidence to retain

* [Released checkpoint comparison](../../notes/923_results.md) and [ToolACE](../../notes/935_toolace_results.md) measure sensitivity to presentations and menus. They cannot isolate which parts of provider training caused it.
* In [BFCL next-action transfer](../../notes/940_results.md) the equal-credit versus recorded-success contrast was +0.25 points [−0.90, 1.39] under typed lists. The 267 action opportunities came from 48 development scripts with reference histories. In the [interactive follow-up](../../notes/950_pilot.md), all six initial conditions had zero complete scripts, with and without feedback. A custom parser and a stopping problem made that comparison uninformative about learning. Preserve the [split](../../notes/940_split.md).
* [Schema changes](../../notes/945_pilot.md), [migration](../../notes/955_results.md), [SQL](../../notes/971_pilot.md) and [natural booking updates](../../notes/1018_pilot.md) tell different stories. In the booking test, copying stale values fell but full accuracy conditional on the correct method fell 3.38 points. A successful policy must retain unmentioned details.
* [Replaying a changed history](../../notes/985_pilot.md) and [deployment with retry or translation](../../notes/1053_pilot.md) link these tests to the memory and harness direction.

## Return if

A strong stock controller completes enough tasks to make a comparison informative. Test whether a change in learning survives that controller on the benchmark's standard task, before modifying its interface for diagnosis.
