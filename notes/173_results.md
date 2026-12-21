# Learning choices for other clients improved old choices

[Plan](173_preferences_pre.md) and [controls](173_protocol.md). CPU 7780419 validated 36 OLMo 2 1B histories, 147,456 free generations and no truncations. [Old and new choices](../results/cl/travel_olmo1/choices_mean.csv), [split contrasts](../results/cl/travel_olmo1/paired.csv), [identification](../results/cl/travel_olmo1/identification_mean.csv), [per-client decisions](../results/cl/travel_olmo1/raw.csv). The agent sees rank badges derived from the displayed entries and must emit the exact selected name. A wrong or unavailable name is a failure. The official TravelPlanner benchmark is not evaluated.

|Continuation|Old per order|Old both orders|New per order|New both|Old priority from 16 calibration pairs|Same from greedy|
|---|---:|---:|---:|---:|---:|---:|
|Initial|51.48|35.48|49.67|33.40|78.13|67.71|
|New alone|65.37|56.84|88.48|83.92|76.04|72.92|
|Restricted|63.93|52.86|85.45|77.86|70.83|66.67|
|Alternating|63.95|54.62|84.05|77.34|72.92|72.92|
|Agreement|66.72|57.81|87.45|81.87|76.04|71.88|
|Historical replay|94.94|92.68|96.96|95.54|96.88|95.83|

Percent over 3 paired splits, 2 histories per split, 16 client–service preferences per cohort per history. Each selection has both orders of 32 test displays per service. The original forecast fails. Old clients are near chance on average per order at the first date despite high validity and 99.0% success with only one available option. The learner acquires new preferences after the update. Even under Restricted it improves 17.38 points on both orders for returning clients and is just 1.76 points below Alternating [−6.54, 1.76]. A nominal 70.83% recovery rate on 16 calibration menus beats the centered greedy score by 4.17 points, missing the expected eight. The ideal same-user free transcript limit is 98.96% there. No evidence of an information advantage over hard choices for this experiment. The 16 binary priorities in a run cost 16 bits to store given known identities and units. Program revision using one useful feedback bit per preference yields 4.67 mistakes in Restricted on average, vs 149.33 with the static inferred program, across the simulated sequence with 32 conflict opportunities each and one presentation. The historical record is sufficient if retained.

New alone provides **no old client demonstrations**. On the same old test, the mean single-presentation gain is 13.88 points [7.96, 23.34], and requiring both orders it is 21.35 [11.62, 39.45]. 32.0% of all old pairs switched from failure to both correct and 10.64% from both correct to failure. Neither aggregate stability nor improvement protects every item. Restaurant success rises from 51.7 to 71.9 while lodging goes from 51.3 to 58.9. The exact same later training data serve two opposing assignments, so a rule independent of the earlier history can get at most 50% over the pair. Centered name odds on the initial model already recover 78.13% on new inventories, versus 76.04% after New alone. These results motivate [181](181_clients_pre.md).

The task is limited. Historical replay outperforms every history-free method. Without the rank badges in the raw test, mean success is 50.1% initially, 49.8% on New alone and 52.9% even after replay. The result depends on structured tool outputs and does not establish numerical reasoning over raw search results or a natural population of users. The experiment shows an improvement in the expression of old priorities, not forgetting by an initially reliable preference model.
