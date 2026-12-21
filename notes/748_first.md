# Reordering the same tools can change which skills are accessible

20 December 2026 · [Enrollment and analysis before fitting](745_pre.md) · [Input checks](../src/token750.py) · [Scoring repairs](748_checks.md) · [Earlier panel](729_results.md)

**The first fresh-request replication keeps the entire catalogue visible.** The agent sees every tool during assessment. Both alphabetical and reverse alphabetical order are present when the model first learns a skill. Only the association between a skill and a display during its later replay changes across paired fits. Holding the display fixed at assessment and swapping the training association changes the relative success of the tools assigned each way. The assignment-aligned advantage at the first 7B seed is 15.07 points [8.82, 21.59]. On 1B it is 20.33 points [14.10, 27.03].

## Seed 17745

The study introduces 1,169 additional training-source questions after the original teaching and development panels. Exactly 833 concern the 36 paired earlier APIs. All 36 methods contribute equal weight even though some have fewer available requests. Each learner sees two presentations of each new request, one in each display. On replay each member of a pair gets a different display. Its complementary fit reverses this decision. Every corresponding optimizer batch retains the same requests, targets and counts for each display. For the order intervention each individual prompt has the same token multiset and length across both variants. Exact generation uses free text and strict typed arguments.

| Model | Display change | Matches replay | Conflicts | Difference in points | Balanced control |
|---|---|---:|---:|---:|---:|
| OLMo 2 7B | Presence of full list | 55.34 | 26.49 | +28.86 [19.58, 37.85] | 53.78 |
| OLMo 2 7B | Order only | 54.88 | 39.81 | +15.07 [8.82, 21.59] | 52.62 |
| OLMo 2 1B | Presence of full list | 50.14 | 18.70 | +31.43 [24.95, 37.94] | 46.14 |
| OLMo 2 1B | Order only | 49.38 | 29.05 | +20.33 [14.10, 27.03] | 46.37 |

Numbers come from unrounded estimates. The control rehearses each archived record both ways and averages the two deployment displays. Access minus order is +13.79 points [7.16, 20.85] at 7B and +11.10 [6.49, 15.98] at 1B. On 7B the three order assignments individually give +18.81, +11.23 and +15.16. Across 18 tool pairs the mean contrast is positive for 15. For 1B the corresponding numbers are +21.53, +17.36 and +22.11, positive for 17 pairs. These queries were excluded from the prior analyses but refer to familiar APIs with the original curriculum.

## How much is more than copying an answer?

For 176 questions across 24 of the paired APIs, the target has arguments and its full typed call is absent from teaching. Here the order-related advantage is +11.41 points at 7B and +13.71 at 1B. At 7B matching gives 27.58%, conflict gives 16.16%, and the balanced control gives 26.71%. This is an informative but small subgroup. The target may still share labels, values or argument templates with demonstrations.

At 7B, method selection changes by 26.50 points under the order intervention, while syntactic validity changes by −0.02 points. This separates the main effect from a simple failure to generate parsable text. We still need to separate the target's position from the order of the other tools.

## Interpretation

Matching is determined with the correct method after generation. It cannot be supplied by a real deployment policy. A practical baseline rehearses both views with the same display counts and budget. The 7B post hoc match advantage over that baseline is only 2.26 points [0.93, 3.74] for order and 1.56 [−0.68, 3.92] for access. The strongest evidence concerns a cause of dependence. The difference in accuracy between two answer-aware subsets is not a deployable improvement.

All intervals use 10,000 paired resamples of six method pairs within each of three introduction cohorts. This interim report uses one adapter initialization and three complementary assignments per intervention, and the same requests across displays and fits. The primary prespecified 7B aggregate uses **three** initializations. It will be reported separately, retaining this record of what was known beforehand. [7B estimates](../results/program/748/olmo7/1_AO/effects.csv) · [1B estimates](../results/program/748/olmo1/1_AO/effects.csv) · [7B validation](../results/program/748/olmo7/1_AO/checked.json) · [1B validation](../results/program/748/olmo1/1_AO/checked.json)

## Independent reconstruction from the optimizer traces

We repeated the directional calculation without using the assignment function or the signs in the scored table. The [audit](../src/recount766.py) reads actual prompt identifiers logged at each optimizer step, recovers which display was used for each earlier skill and reconstructs the assessment prompts from text. All 1,200 teaching examples appear once per view at introduction. Later, each treated skill receives one view and its complement in the twin fit. Actual training inputs sum to 976,718 tokens for each access fit and 1,580,750 for each order fit. The recomputed differences agree within 1e−12 with the first-seed results. The 7B order difference is positive for 25 of 36 individual APIs. Omitting a single API in turn gives a range of 13.45 to 15.63 points. At 1B the corresponding figures are 31 of 36 and 18.10 to 21.11. These ranges describe sensitivity to one skill and do not replace the paired intervals.

[7B recount](../results/program/766/olmo7/1/means.csv) · [1B recount](../results/program/766/olmo1/1/means.csv) · [Closest literature and next falsifier](767_literature.md)
