# What does an executable procedure learn from accepted actions?

20 December 2026 • [Design](594_pre.md) · [Induction](../src/library594.py) · [Audit](../results/program/594/verified.json) · [Native check](../src/bench595.py) · [Receipt](../results/program/595/verified.json)

## Compiling public command histories

A small interpreter implements navigation, searching a receptacle, taking an object, applying a tool, moving it and operating another object. It does not specify the sequence for a given request. We inferred each sequence, object bindings and fixed appliance from successful commands and required at least three distinct supporting games. The active vocabulary is public. Named object types, intended operation and the human annotation of a game did not determine whether a procedure was installed.

The warm library learned six sequences with support 20 for take → clean → move, 18 for take → cool → move, 20 for take → heat → move, 20 for take → move, 20 for two successive take → move sequences, and 20 for take → use. No commands were taken from a reference plan. The command history in this arm came from an authored demonstrator. In this sense the sequences are learned imitations of its behavior.

| Source | Wins | Forms installed | Calls supported by own forms | Disagreements | Calls supported by warm forms | Disagreements |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 119 | 6 | 118 | 0 | 118 | 0 |
| Acquisition demonstrator | 572 | 6 | 563 | 0 | 563 | 0 |
| 7B U | 399 | 6 | 348 | 0 | 348 | 0 |
| 7B G | 414 | 6 | 374 | 0 | 374 | 0 |
| 1B U | 267 | 6 | 183 | 10 | 176 | 1 |
| 1B G | 244 | 5 | 180 | 1 | 182 | 1 |

The interpreter requires consistent variable bindings, a stricter criterion than the [earlier decoder](589_results.md). The retrospective operation label for a multi-transformation sequence is the first transformation, so disagreement measures incompatibility with a simple one-operation account. We evaluated the agreement only after releasing the calls. It cannot diagnose whether a particular command was necessary. Under 1B U, a take → heat → cool → move sequence appeared in **nine distinct successes**, while the expected double pickup and delivery pattern missed the support criterion. A method that inspects only the number of programs would miss this difference. See the [interventions](596_results.md).

## Execution given the correct decomposition

On 120 development games supply the operation, object and destination or lamp from the template **only as an oracle**. Use the library learned on the 120 warm attempts. Compare search order with all other components fixed. Jobs 7848845, 7848854 and 7848855.

| Locator | Wins by 50 | By 15 | Commands | Invalid | Complete paths identical to 519 |
|---|---:|---:|---:|---:|---:|
| Authored | 115 | 92 | 1,468 | 13 | 120 |
| From 96 recent successful games | 119 | 100 | 1,345 | 5 | 39 |
| Deterministic hash | 116 | 65 | 2,198 | 10 | 5 |

The first row exactly reproduces all 120 old trajectories, including every action, state digest and failure. Earlier experience can improve **search efficiency** even when final success is almost saturated. Memory reduces commands by 123 against the authored order and 853 against hashing. This test covers familiar rooms and a controlled operation oracle. It gives no measure of a model's ability to infer the request from human language. [Next comparison](597_pre.md).
