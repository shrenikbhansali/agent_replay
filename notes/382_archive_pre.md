# What kind of skill does one-grade self-training select?

17 December at 10:55 UTC. We have seen aggregates of the candidate panels in [353](353_results.md), [368](368_results.md), five of the [373](373_overlap_pre.md) replication cells, and [372](372_results.md). We have not measured selection of singly covered tasks under the balanced admission rule in [381](381_simulation.md). This is a development diagnostic. It includes the first, fixed panel of all 5,747 stream questions and an analysis on the 1,244 development questions before and after training.

### Initial public alternatives

Use the typed D, plain G and illustrative example E calls, slots 1, 0 and 3 of [348](348_candidates_pre.md) in that order. The example is a fixed, unrelated music database demonstration. Analyze the alternative with all four greedy procedures D, G, E and the instruction to check filters, grouping and sort direction. Include unexecutable proposals in the costs. Select an incumbent by plurality of ordered answers, ties by procedure order. Keep a single ordered answer for each bag of rows, favoring the incumbent then the earliest valid slot. Members of each retained ordered class correspond to all procedures with that outcome. Thus at most one admitted class can be correct, even when an order-free answer passes. Measure the cost of this restriction against the original ceiling, including the number of dropped correct answers.

### Hypothetical collection laws

Given m surviving classes for k procedures, set α=1/k. The service-maximizing policy that can still simulate a balanced oracle assigns 1−(m−1)α to the incumbent, α to each other surviving class. The archive may keep every approval, or accept class j at rate α/p_j to give every covered request the same write probability. The harness can receive the incumbent grade on each incumbent submission. Compare choosing the incumbent always, drawing uniformly among valid *retained* proposals counting duplicates and drawing uniformly among distinct retained answer classes. Also compute stepped α on the three-procedure panel for service tradeoffs.

Report expected success, archive size, share of examples on which exactly one or multiple procedures found the answer, fraction where the incumbent was wrong or the direct typed call was wrong, and representation of tasks by database. Compare to the corresponding rates in the full-information oracle pool of covered requests. Verify the per-task and aggregate equality to the oracle under the balanced policy. These results concern the training archive. Only actual model and memory updates can establish what these changes do to future success.

