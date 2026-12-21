# Household dispatch audit

[Protocol](477_pre.md) · [paired intervention](478_pre.md).

The [first pilot](../logs/ed-unit477-7843668.log) encountered an unhandled type error. The original solver only executed a lamp-search action on an actual lamp request. A deliberate misdispatch can ask that procedure to use a location such as a countertop as a second portable object. [Original runner](../logs/dispatch477_7843668.py.txt). In the [revised runner](../src/dispatch477.py), if the routine attempts to look up an unsupported object in the public object vocabulary, stop with an unbound argument at exactly that step. Charge all commands already used and record the simulator's actual success bit. The historical solver and density reference remain unmodified. Require exact trace equality on the original dispatch before completing any trial. No new action-selection result was opened prior to this change.


[Corrected pilot](../logs/ed-unit477b-7843687.log), job 7843687, passed all 24 control traces with 168 simulator executions. It took 167.46 seconds in the measured portion of the run on four CPUs. Each trial compared all six dispatches plus a fresh original-language execution. This tests reproducibility of the controlled intervention and counts issued commands. All 283 prior successful commands could be classified automatically into one of the six procedures. The separate [paired board](../logs/ed-board478-7843691.log) found 138 distinct supervised goals with full six-way grouping. 498 of the 667 deployment requests have goal strings outside the practice targets. 464 have strings absent from all successful bootstrap logs.

The native development runs have ten shards, numbered 0 through 9, jobs 7843710 through 7843719. The order is a strided partition of the registered 667 games. The only outputs released to the policy before prediction are counts, source integrity and wall-clock receipts. [Selection and readout](478_pre.md) · [costs and binder references](478_cost.md).

