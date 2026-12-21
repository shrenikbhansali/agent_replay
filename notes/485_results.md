# Which part of the answer depends on the right memory?

20 December 2026. [Definition](485_pre.md) · [two-table baseline](../src/align485.py) · [committed programs](../results/program/485/binder.json) · [60-way grader](../src/local485.py) · [complete contrasts](../results/program/485/local/effects.csv).

## A deliberately strong control solves the entire implicit task

The structural program aligns the three approved statements word by word and uses differences to recognize table names and identifiers. It assumes a two-table entity/event layout, knows the public column roles by position and reads the current schema. No hidden SQL or state is consulted. All 480 translated submissions from the implicit and verbally explained prompts were committed before execution. The 240 distinct queries solve **every version** across all 32 states. This is a purpose-built comparator for one template. It does not parse a new explicit instruction. The structured task is useful for diagnosing use of context, but solving it is not a sufficient method result.

All 28 actors including the program control were scored with 90,208 restricted SQL executions after deduplication. Each action has a binary reward profile over all 60 local definitions for one visible request. An action that satisfies any particular definition can match only one. “Independent” pairs the same actions and definitions independently. “Other rule” means the query is correct for a different member of the set. “Outside” counts executable results matching none of these 60. “Diversity” measures how often two independently drawn histories produce different success profiles. A result outside this set could still have a meaningful interpretation.

| Agent | Matched | Independent | Value | Other rule | Outside | Invalid | Diversity | SQL strings differ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 1B D | 22.22 | 0.48 | 21.74 | 6.67 | 45.69 | 25.42 | 47.56 | 94.86 |
| OLMo 1B M | 4.31 | 0.11 | 4.20 | 2.08 | 72.78 | 20.83 | 11.40 | 70.44 |
| OLMo 7B D | 42.64 | 1.09 | 41.54 | 23.06 | 15.97 | 18.33 | 83.62 | 96.97 |
| OLMo 7B M | 1.25 | 0.36 | 0.89 | 20.42 | 29.44 | 48.89 | 32.94 | 63.80 |
| Zephyr 7B D | 84.72 | 1.51 | 83.21 | 6.11 | 8.19 | 0.97 | 97.27 | 98.10 |
| Zephyr 7B M | 14.17 | 0.25 | 13.91 | 1.11 | 83.33 | 1.39 | 26.83 | 83.57 |
| Structural baseline | 100.00 | 1.67 | 98.33 | 0 | 0 | 0 | 98.33 | 98.33 |

The error patterns differ across models. OLMo M often fails to execute. In Zephyr M, the query text changes in over four-fifths of pairings, yet 83.33% of its queries give an executable result outside all 60 known definitions. A blanket claim that the model produces the same query after tuning would be wrong. These reward profiles collapse all unsuccessful actions into one vector, so a low diversity number cannot be used as a general measure of semantic homogeneity.

The [checked job](../logs/ed-recheck485-7844254.log) reads the model key from the field appropriate to each older CSV. A preceding CPU run (7844253) was stopped before reporting after noticing the different field names. Submission of 7844254 timed out at the client and was confirmed in scheduler accounting. Only one retry was used.

## Household procedures

[Crossed execution](../src/home485.py) · [results](../results/program/485/home/all.csv) · [per draw](../results/program/485/home/draw.csv). The complete action tape was checked against its parent. For each final key from each practice draw, all six local installations were evaluated. All diagonal native rewards agree with the earlier scorer, all independent rewards agree with the average of the six available procedures and the profile bound holds pointwise. Under P with all records, matched, independent and mismatched success are 69.21%, 15.52% and 4.78%. The final action changes in 82.10% of independent pairings. Its reward profile changes in 59.08%. The value of correct pairing is 53.69 pp.

For M with six records the corresponding value is 40.72 pp when the model is asked to interpret the new wiring. The same M on its usual fixed records with a deterministic final key lookup gets 53.55 pp, and P minus that baseline is **+0.14 [−1.61, +1.65] pp**. P minus the simpler D with a lookup is +3.34 [−0.21, +6.31]. The 12.97 pp P minus M difference under direct key generation is entirely in assignment value by construction. A difference in assignment value alone need not imply any improvement in the model's understanding of a request.

## Two installed fields, pilot

[Decomposition and all binary fixtures](../src/field485.py) · [OLMo](../results/program/485/field/olmo7/one/primary.csv) · [Zephyr](../results/program/485/field/zd/one/primary.csv). Comparing local approvals H with their absence N on 497 requests gives the following changes in points. Values are from the identical graded answers. Here V has half the scale of the alignment contrast reported elsewhere.

| Model and practice | Change in A | Change in B | Change in V |
|---|---:|---:|---:|
| OLMo D | 6.34 | 3.07 | 3.27 |
| OLMo M | 6.64 | 4.07 | 2.57 |
| Zephyr D | 13.08 | 4.68 | 8.40 |
| Zephyr M | 12.78 | 6.54 | 6.24 |

For Zephyr the near-zero difference in total gain between M and D comprises +1.86 pp [−1.65, 4.99] independent gain and −2.16 pp [−3.81, −0.80] assignment value. These are within-draw results subject to database, history and actor selection. The independent term includes schema, style and other effects of including a related example. It cannot be identified as learning a specific skill from the current experience.


### Physical deployments, all draws

[OLMo](../results/program/485/field/olmo7/all/primary.csv) · [Zephyr](../results/program/485/field/zd/all/primary.csv). Comparing M with D for H minus N gives +2.26 pp [−1.40, 5.37] in the independent term and −1.02 [−3.44, 0.96] in assignment value with OLMo. Zephyr gives +0.94 [−1.13, 3.02] and −1.81 [−3.67, −0.31] respectively. A small total change can mask opposing effects. This accounting holds conditional on this particular finite set of physical deployments. It does not show why an actor changed.

